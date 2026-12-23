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
__device__ __forceinline__ void align_local(const int* global, const int* map, int* ids, int* sorted, int* experts, int* padded, const int t) {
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
  for (int i = 0; i < Passes; ++i) {
    const int route = i * Width + t;
    int expert = route < Routes ? global[route] : -1;
    id[i] = unsigned(expert) < 896 ? map[expert] : -1;
    if (route < Routes) ids[route] = id[i];
  }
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
__global__ __launch_bounds__(Width) void prepare(const b16* input,const int* global,const int* map,int* ids,signed char* out,float* scale,int* sorted,int* experts,int* padded) {
  const int t=threadIdx.x;
  if(blockIdx.x==0) {
    align_local<Width,Rows>(global,map,ids,sorted,experts,padded,t);
  } else {
    int row=blockIdx.x-1;
    quantize<Width>(input+row*3584,out+row*3584,scale+row,t);
  }
}
}
extern "C" hipError_t remap_prepare_t6(const b16* x,const int* global,const int* map,int* ids,signed char* out,float* scale,int* sorted,int* experts,int* padded,int rows,hipStream_t stream){
  if(rows==24)
    prepare<256,24><<<25,256,0,stream>>>(x,global,map,ids,out,scale,sorted,experts,padded);
  else if(rows==48)
    prepare<256,48><<<49,256,0,stream>>>(x,global,map,ids,out,scale,sorted,experts,padded);
  else
    return hipErrorInvalidValue;
  return hipPeekAtLastError();
}
