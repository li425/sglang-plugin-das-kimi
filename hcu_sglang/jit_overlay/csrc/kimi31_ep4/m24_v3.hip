#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>


namespace {
using b16 = hip_bfloat16;
__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
  for(int d=32;d;d>>=1)x=fmaxf(x,__shfl_xor(x,d));
  return x;
}
template<int Width>
__device__ __forceinline__ void quantize(const b16* input, signed char* output, float* scale, const int t) {
  constexpr int Vec=Width==256 ? 2 : 4;
  constexpr int Chunks=3584/(Vec*Width);
  using V=typename std::conditional<Vec==2,unsigned int,uint2>::type;
  using Q=typename std::conditional<Vec==2,unsigned short,unsigned int>::type;
  __shared__ float local_max[4];
  V vec[Chunks];
  float v[Chunks][Vec];
#pragma unroll
  for(int i=0;i<Chunks;i++)vec[i]=reinterpret_cast<const V*>(input)[t+i*Width];
  float mx=1.e-10f;
#pragma unroll
  for(int i=0;i<Chunks;i++){
#pragma unroll
    for(int j=0;j<Vec;j++){
      v[i][j]=float(reinterpret_cast<b16*>(&vec[i])[j]);
      mx=fmaxf(mx,fabsf(v[i][j]));
    }
  }
  mx=wave_max(mx);
  if(t%64==0)local_max[t/64]=mx;
  __syncthreads();
#pragma unroll
  for(int i=0;i<Width/64;i++)mx=fmaxf(mx,local_max[i]);
  const float inv=127.0f/mx;
  if(!t)*scale=mx*(1.f/127.f);
#pragma unroll
  for(int i=0;i<Chunks;i++){
    Q q=0;
#pragma unroll
    for(int j=0;j<Vec;j++)reinterpret_cast<signed char*>(&q)[j]=static_cast<signed char>(rintf(v[i][j]*inv));
    reinterpret_cast<Q*>(output)[t+i*Width]=q;
  }
}

template<int Width,int Rows>
__device__ __forceinline__ void align_local(const int* ids, int* sorted, int* experts, int* padded, const int t) {
  __shared__ int counts[224];
  __shared__ int offsets[224];
  __shared__ int total;
  constexpr int Routes=Rows*16;
  constexpr int Capacity=Routes+3376;
  constexpr int Passes=(Routes+Width-1)/Width;
  int id[Passes],off[Passes];
  for(int i=t;i<224;i+=Width)counts[i]=0;
  if(t==0)total=0;
  for(int i=t;i<Capacity/4;i+=Width)reinterpret_cast<int4*>(sorted)[i]=make_int4(Routes,Routes,Routes,Routes);
#pragma unroll
  for(int i=0;i<Passes;i++)id[i]=i*Width+t<Routes?ids[i*Width+t]:-1;
  __syncthreads();
#pragma unroll
  for(int i=0;i<Passes;i++)off[i]=unsigned(id[i])<224?atomicAdd(counts+id[i],1):-1;
  __syncthreads();
  {
    for (int i=t;i<224;i+=Width){
      const int blocks=(counts[i]+15)/16;
      if(blocks){
        const int start=atomicAdd(&total,blocks);
        offsets[i]=start*16;
        for(int j=0;j<blocks;j++)experts[start+j]=i;
      }
    }
    __syncthreads();
    if(!t)*padded=total*16;
  }
#pragma unroll
  for(int i=0;i<Passes;i++)if(off[i]>=0)sorted[offsets[id[i]]+off[i]]=i*Width+t;
}
template<int Width,int Rows>
__global__ __launch_bounds__(Width) void prepare(const b16* input,const int* ids,signed char* out,float* scale,int* sorted,int* experts,int* padded) {
  const int t=threadIdx.x;
  if(blockIdx.x==0) {
    align_local<Width,Rows>(ids,sorted,experts,padded,t);
  } else {
    int row=blockIdx.x-1;
    quantize<Width>(input+row*3584,out+row*3584,scale+row,t);
  }
}
}
extern "C" hipError_t prepare_t6(const b16* x,const int* ids,signed char* out,float* scale,int* sorted,int* experts,int* padded,int rows,hipStream_t stream){
  if(rows==24)
    prepare<256,24><<<25,256,0,stream>>>(x,ids,out,scale,sorted,experts,padded);
  else if(rows==48)
    prepare<256,48><<<49,256,0,stream>>>(x,ids,out,scale,sorted,experts,padded);
  else
    return hipErrorInvalidValue;
  return hipPeekAtLastError();
}

namespace {
constexpr int kExperts = 224;
constexpr int kHidden = 3584;
template<int Vec, int Threads>
__global__ __launch_bounds__(Threads) void sum_local(
    const hip_bfloat16 *in, hip_bfloat16 *out, const int *ids, float scale){
  using Pack = typename std::conditional<Vec==8,uint4,typename std::conditional<Vec==4,uint2,unsigned int>::type>::type;
  int row = blockIdx.y;
  int idx = blockIdx.x*Threads+threadIdx.x;
  const Pack *base = reinterpret_cast<const Pack *>(in) + row*16*(kHidden/Vec)+idx;
  float accu[Vec] = {};
#pragma unroll
  for (int i=0;i<16;i++){
    if (unsigned(ids[row*16+i])<kExperts) {
      Pack v = base[i*(kHidden/Vec)];
#pragma unroll
      for (int j=0;j<Vec;j++) accu[j]+=float(reinterpret_cast<hip_bfloat16 *>(&v)[j]);
    }
  }
  Pack result;
#pragma unroll
  for (int j=0;j<Vec;j++) reinterpret_cast<hip_bfloat16 *>(&result)[j]=hip_bfloat16(accu[j]*scale);
  reinterpret_cast<Pack *>(out)[row*(kHidden/Vec)+idx] = result;
}
}
extern "C" hipError_t sum_local_t6(const hip_bfloat16 *input, hip_bfloat16 *output,
                                  const int *ids, float scale, int rows, hipStream_t stream) {
  if(rows!=24 && rows!=48 && (!((rows >= 32 && rows <= 1024 && rows % 32 == 0) || (rows >= 24 && rows <= 768 && rows % 24 == 0))))return hipErrorInvalidValue;
  sum_local<4,128><<<dim3(7,rows),128,0,stream>>>(input,output,ids,scale);
  return hipPeekAtLastError();
}

namespace {
template<bool Contract>
__device__ __forceinline__ float softcap(float gate, float up) {
  const float a = __builtin_amdgcn_exp2f(-0.7213475204444817f*gate);
  const float b = __builtin_amdgcn_exp2f(-0.11541560327111707f*up);
  float square;
  if constexpr (Contract) {
    square = fmaf(a, a, 1.f);
  } else {
    float product;
    asm volatile("v_mul_f32 %0, %1, %1" : "=v"(product) : "v"(a));
    square = 1.f + product;
  }
  const float g = (4.0f*(1.f-a))*__builtin_amdgcn_rcpf((1.f+a)*square);
  const float u = 25.f*((1.f-b)*__builtin_amdgcn_rcpf(1.f+b));
  return float(hip_bfloat16(g*u));
}
template<int Group,int Rows,bool Contract>
__global__ __launch_bounds__(Group*Rows) void situ_q(
    const hip_bfloat16 *input, const int *ids, signed char *output, float *scales) {
  constexpr int Vec = Group==64 ? 2 : 4;
  constexpr int Chunks = 384/Group/Vec;
  using Pack=typename std::conditional<Vec==4,uint2,unsigned int>::type;
  using Q=typename std::conditional<Vec==4,unsigned int,unsigned short>::type;
  const int row=blockIdx.x*Rows+threadIdx.x/Group;
  const int lane=threadIdx.x%Group;
  if(unsigned(ids[row])>=224) return;
  auto base=reinterpret_cast<const Pack *>(input+row*768);
  Pack g[Chunks],u[Chunks];
#pragma unroll
  for(int c=0;c<Chunks;c++) {
    g[c]=base[lane+c*Group];
    u[c]=base[lane+c*Group+384/Vec];
  }
  float y[Chunks][Vec];
  float mx=1.e-10f;
#pragma unroll
  for(int c=0;c<Chunks;c++){
#pragma unroll
    for(int j=0;j<Vec;j++){
      const float v=softcap<Contract>(float(reinterpret_cast<hip_bfloat16 *>(&g[c])[j]),float(reinterpret_cast<hip_bfloat16 *>(&u[c])[j]));
      y[c][j]=v;
      mx=fmaxf(mx,fabsf(v));
    }
  }
#pragma unroll
  for(int d=Group/2;d;d/=2)mx=fmaxf(mx,__shfl_xor(mx,d,Group));
  if(lane==0)scales[row]=mx*(1.f/127.f);
  const float inv=127.f/mx;
#pragma unroll
  for(int c=0;c<Chunks;c++){
    Q q=0;
#pragma unroll
    for(int j=0;j<Vec;j++)reinterpret_cast<signed char *>(&q)[j]=static_cast<signed char>(rintf(y[c][j]*inv));
    reinterpret_cast<Q *>(output+row*384)[lane+c*Group]=q;
  }
}
}
extern "C" hipError_t situ_q_t6(const hip_bfloat16 *input, const int *ids,
                               signed char *output, float *scales, int rows, hipStream_t stream) {
  if(rows!=24 && rows!=48 && (!((rows >= 32 && rows <= 1024 && rows % 32 == 0) || (rows >= 24 && rows <= 768 && rows % 24 == 0))))return hipErrorInvalidValue;
  if (rows >= 256 && rows < 1024)
    situ_q<64,2,false><<<rows*8,128,0,stream>>>(input,ids,output,scales);
  else
    situ_q<64,2,true><<<rows*8,128,0,stream>>>(input,ids,output,scales);
  return hipPeekAtLastError();
}
