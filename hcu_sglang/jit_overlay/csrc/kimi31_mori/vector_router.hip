// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from lightop/csrc/kernels/gemm.cu and moe_gate_utils.cuh.
// Keep the original order within the four K parts (and FP32 reductions).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
using F4=float __attribute__((vector_size(16)));
using V4=short __attribute__((vector_size(8)));
struct alignas(16) B8 {V4 lo,hi;};
template<int Rows,int Waves,int Stages,bool CW>
__global__ __launch_bounds__(Waves*64) void gate_part4(const B8* __restrict__ x,
 const B8* __restrict__ w,float* __restrict__ p) {
 constexpr int K=7168,N=896;
 static_assert((N/16)%Waves==0 && K%(128*Stages)==0);
 const int tid=threadIdx.x,wave=tid/64,row=tid%16,off=(tid/16)&3;
 const int chunk=CW?blockIdx.x%4:blockIdx.x/(N/16/Waves);
 const int nb=CW?blockIdx.x/4:blockIdx.x%(N/16/Waves);
 const int n=(nb*Waves+wave)*16;
 const B8* xs=x+(row<Rows?row:0)*(K/8)+chunk*4+off;
 const B8* ws=w+(n+row)*(K/8)+chunk*4+off;
 F4 sum={};
#pragma unroll 1
 for(int j=0;j<K/128;j+=Stages){
  B8 a[Stages],b[Stages];
#pragma unroll
  for(int i=0;i<Stages;++i){
    a[i]=xs[(j+i)*16];
    b[i]=ws[(j+i)*16];
  }
#pragma unroll
  for(int i=0;i<Stages;++i){
    sum=__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a[i].lo,b[i].lo,sum,false,false);
    sum=__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a[i].hi,b[i].hi,sum,false,false);
  }
 }
 if(row<Rows){
#pragma unroll
   for(int i=0;i<4;++i)p[chunk*Rows*N+row*N+n+off+4*i]=sum[i];
 }
 return;
}
template<int R>
hipError_t start_part(int mode,const B8* x,const B8* w,float* part,hipStream_t s){
 switch(mode){
#define CFG(M,W,S,C) case M:gate_part4<R,W,S,C><<<224/W,64*W,0,s>>>(x,w,part);break
 CFG(1,1,2,true);
 CFG(2,1,4,true);
 CFG(3,1,8,true);
 CFG(4,2,4,true);
 CFG(5,2,8,true);
 CFG(6,4,4,true);
 CFG(7,1,4,false);
 CFG(8,1,8,false);
 CFG(9,2,4,false);
 CFG(10,1,7,true);
 CFG(11,1,14,true);
 CFG(12,1,1,true);
#undef CFG
 default:return hipErrorInvalidValue;
 }
 return hipPeekAtLastError();
}
extern "C" hipError_t split3(const B8* x,const B8* w,float* part,int rows,int mode,hipStream_t s){
 switch(rows){
 case 3:return start_part<3>(mode,x,w,part,s);
 case 6:return start_part<6>(mode,x,w,part,s);
 case 12:return start_part<12>(mode,x,w,part,s);
 default:return hipErrorInvalidValue;
 }
}
namespace {
using key_t64=unsigned long long;
__device__ __forceinline__ key_t64 merge_top(const key_t64 *src, int lane) {
  key_t64 x=src[lane & 16 ? lane^15 : lane];
#pragma unroll
  for(int d=16;d>0;d/=2) {
    const key_t64 y=__shfl_xor(x,d);
    const bool dir=((lane&32)==0)==((lane&d)==0);
    x=((x>y)==dir)?x:y;
  }
#pragma unroll
  for(int d=32;d>0;d/=2) {
    const key_t64 y=__shfl_xor(x,d);
    x=((x>y)==((lane&d)==0))?x:y;
  }
  return x;
}
__device__ __forceinline__ float sig(float x) {
  return 1.f / (1.f+__builtin_amdgcn_exp2f(-x*1.44269504089f));
}
template<int Width, bool Quant, bool Store>
__global__ __launch_bounds__(Width) void route_quant(
     const float* partial, const float* bias, const hip_bfloat16* x, int rows,
     float *weights, int *ids, float *logits, signed char* q, float* scales) {
  const int t=threadIdx.x,lane=t&63,wave=t>>6;
  if constexpr (Quant) {
    if (blockIdx.x>=rows) {
      int r=blockIdx.x-rows;
      constexpr int V=Width==1024?1:2;
      constexpr int Chunks=7168/Width/V;
      __shared__ float maximum[Width/64];
      float mx=1.e-10f,v[Chunks][V];
#pragma unroll
      for(int i=0;i<Chunks;i++) {
#pragma unroll
        for(int j=0;j<V;j++) {
          float a=float(x[r*7168+(t+i*Width)*V+j]);
          v[i][j]=a;
          mx=fmaxf(mx,fabsf(a));
        }
      }
#pragma unroll
      for(int d=32;d;d/=2)mx=fmaxf(mx,__shfl_xor(mx,d));
      if(!lane)maximum[wave]=mx;
      __syncthreads();
#pragma unroll
      for(int j=0;j<Width/64;j++)mx=fmaxf(mx,maximum[j]);
      const float inv=127.f/mx;
      if(!t)scales[r]=mx/127.f;
#pragma unroll
      for(int i=0;i<Chunks;i++){
#pragma unroll
        for(int j=0;j<V;j++)q[r*7168+(t+i*Width)*V+j]=static_cast<signed char>(rintf(v[i][j]*inv));
      }
      return;
    }
  }
  const int row=blockIdx.x;
  __shared__ float probabilities[896];
  __shared__ key_t64 leaders[256];
  __shared__ key_t64 merged[64];
  key_t64 key=0;
  if(t<896){
    const int p=row*896+t;
    const int stride=rows*896;
    float v[4];
#pragma unroll
    for(int i=0;i<4;i++)v[i]=partial[p+i*stride];
    float total=(v[0]+v[2])+(v[1]+v[3]);
    if constexpr (Store)logits[p]=total;
    float pr=sig(total);
    probabilities[t]=pr;
    float score=pr+bias[t];
    score=isnan(score)?-1.e30f:score;
    unsigned raw=__float_as_uint(score==0.f?0.f:score);
    unsigned ordered=raw&0x80000000u?~raw:raw^0x80000000u;
    key=(key_t64(ordered)<<10)|(1023-t);
  }
#pragma unroll
  for(int size=2;size<=64;size*=2){
#pragma unroll
    for(int step=size/2;step;step/=2){
      const key_t64 other=__shfl_xor(key,step);
      const bool dir=((lane&size)==0)==((lane&step)==0);
      key=(key>other)==dir?key:other;
    }
  }
  if(lane<16)leaders[wave*16+lane]=key;
  __syncthreads();
  if(wave<4){
    auto y=merge_top(leaders+wave*64,lane);
    if(lane<16)merged[wave*16+lane]=y;
  }
  __syncthreads();
  if(!wave){
    auto best=merge_top(merged,lane);
    if(lane<16){
      int expert=1023-int(best&1023);
      float prob=probabilities[expert];
      // Installed LightOp in this image uses the wave gate kernel.
      // Match the rank-ordered FP32 normalization of that exact build.
      float sum=0.f;
#pragma unroll
      for(int i=0;i<16;++i)sum+=__shfl(prob,i,16);
      ids[row*16+lane]=expert;
      weights[row*16+lane]=prob/(sum>0.f?sum:1.f);
    }
  }
}
}
extern "C" hipError_t top3(const float* partial,const float* bias,const hip_bfloat16* x,int rows,
                               float* weights,int* ids,float *logits,signed char* q,float *scales,int mode,hipStream_t stream){
  if(rows!=3 && rows!=6 && rows!=12)return hipErrorInvalidValue;
#define RUN(I,Q,S) case I:route_quant<1024,Q,S><<<rows*(Q?2:1),1024,0,stream>>>(partial,bias,x,rows,weights,ids,logits,q,scales);break
  switch(mode){
    RUN(0,true,true);
    RUN(1,true,false);
    RUN(2,false,true);
    RUN(3,false,false);
    default:return hipErrorInvalidValue;
  }
  return hipPeekAtLastError();
}
