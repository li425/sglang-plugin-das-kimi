// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// From lightop/csrc/kernels/topk/fuse_topk_transform.cu.
// Isolated instantiation for DSA verify, 2 requests of 6 rows per DP.
#include "adaptive_topk.h"
namespace at::native {
template<int N, int Target> __global__ __launch_bounds__(1024) void topk_compact_proposal(const float* dense,int64_t stride,int width,const int* lengths,uint32_t* pivots,int* counts,int* equal_counts,int min_length,int max_length) {
  using namespace adaptive_topk_detail;
  __shared__ Shared<2048> s;
  const int row=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if (tid == 0) {
    counts[row] = 0;
    pivots[row] = UINT_MAX;
    if (equal_counts) equal_counts[row] = 0;
  }
  if(n<min_length || n>width || n>max_length)return;
  if (gridDim.x >= 12 && gridDim.x != 18) {
    // Larger batches are more likely to have a row outside the candidate
    // bounds. Use a denser sample to reduce full-row retries.
    constexpr int Count = N, Items = Count / Threads;
    uint32_t sampled[Items];
    for (int j = 0; j < Items; ++j) {
      const int id = tid * Items + j;
      sampled[j] = key(dense[int64_t(row)*stride + int64_t(id)*n/Count]);
    }
    const int rank = int((int64_t(Target) * Count + n - 1) / n);
    sample_select(sampled, rank, s);
  } else {
    uint32_t sampled[SampleItems];
    for(int j=0;j<SampleItems;++j){const int id=tid*SampleItems+j;sampled[j]=key(dense[int64_t(row)*stride+int64_t(id)*n/Samples]);}
    const int proposed=int((int64_t(Target)*Samples+n-1)/n);
    const int rank=proposed < 1 ? 1 : (proposed > Samples ? Samples : proposed);
    sample_select(sampled,rank,s);
  }
  if(tid==0)pivots[row]=s.pivot;
}
__global__ __launch_bounds__(256) void topk_parallel_compact(const float* dense,int64_t stride,int width,const int* lengths,const uint32_t* pivots,uint32_t* keys,int* ids,int* counts,int* equal_counts,int min_length,int max_length) {
  using namespace adaptive_topk_detail;
  using LocalScan=hipcub::BlockScan<int,256>;
  __shared__ LocalScan::TempStorage temporary;
  using EqualReduce = hipcub::BlockReduce<int, 256>;
  __shared__ EqualReduce::TempStorage equal_temporary;
  __shared__ int global_offset;
  const int row=blockIdx.y,part=blockIdx.x,tid=threadIdx.x,n=lengths[row];
  if(n<min_length || n>width || n>max_length)return;
  const int parts = gridDim.x;
  const int segment = ((n + parts * 256 - 1) / (parts * 256)) * 256;
  const int start=part*segment,end=n < start+segment ? n : start+segment;
  if (start >= end) return;
  const uint32_t pivot=pivots[row];
  uint32_t values[32],keep_bits=0;
  int count=0, equal=0;
  #pragma unroll
  for(int i=0;i<32;++i) {
    const int at=start+i*256+tid;
    values[i]=at<end?key(dense[int64_t(row)*stride+at]):0;
    const bool keep=at<end && values[i]>pivot;
    keep_bits|=uint32_t(keep)<<i;count+=keep;
    equal += at < end && values[i] == pivot;
  }
  if (equal_counts) {
    const int equal_total = EqualReduce(equal_temporary).Sum(equal);
    if (tid == 0 && equal_total) atomicAdd(equal_counts + row, equal_total);
  }
  int prefix=0,total=0;
  LocalScan(temporary).ExclusiveSum(count,prefix,total);
  __syncthreads();
  if (tid == 0 && total) global_offset = atomicAdd(counts + row, total);
  if (!total) return;
  __syncthreads();
  int out=global_offset+prefix;
  #pragma unroll
  for(int i=0;i<32;++i) {
    if((keep_bits>>i)&1) {
      if(out<4096){keys[int64_t(row)*4096+out]=values[i];ids[int64_t(row)*4096+out]=start+i*256+tid;}
      ++out;
    }
  }
}

} // at::native
extern "C" hipError_t top12(const float* x,const int* lengths,const int* pages,const int* cu,int* y,
                           int* scratch,int* stats,int stride,int width,int page_stride,int page_width,
                           int batches,int mode,hipStream_t stream){
 if(stride<width || width<126976 || width>139264 || page_stride<page_width ||
    !(batches==2 || batches==12) || page_width<1)return hipErrorInvalidValue;
 constexpr int rows=12;
 uint32_t* keys=reinterpret_cast<uint32_t*>(scratch);
 int* ids=scratch+rows*4096;
 uint32_t* pivots=keys+rows*8192;
 int* counts=scratch+rows*8193;
 int* eq=counts+rows;
 int parts=(width+8191)/8192;
 switch(mode){
#define C(ID,S,T,F) case ID: at::native::topk_compact_proposal<S,T><<<rows,1024,0,stream>>>(x,stride,width,lengths,pivots,counts,eq,65536,139264); parts*=F;break
 C(2,8192,3072,1);
 C(3,4096,2950,1);
 C(4,2048,3000,1);
 C(5,4096,2950,2);
 C(6,8192,3000,2);
 C(7,2048,3072,2);
#undef C
 default: return hipErrorInvalidValue;
 }
 at::native::topk_parallel_compact<<<dim3(parts,rows),256,0,stream>>>(x,stride,width,lengths,pivots,keys,ids,counts,eq,65536,139264);
 at::native::adaptive_topk_kernel<2048,false,false,true><<<rows,1024,0,stream>>>(x,
     stride,width,lengths,nullptr,pages,page_stride,page_width,cu,batches,
     nullptr,y,stats,true,0,nullptr,nullptr,nullptr,keys,ids,counts,nullptr,false,pivots,eq);
 return hipPeekAtLastError();
}
