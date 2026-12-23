// Local specialization of sglang_plugin/hcu_sglang/jit_overlay/csrc/kimi31_ep4/m24_v3.hip for 56 experts and T6
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>


namespace {
using b16 = hip_bfloat16;
__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
  for(int d=32;d;d>>=1)x=fmaxf(x,__shfl_xor(x,d));
  return x;
}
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
// M48 K31. Only lanes routed to a local expert produce a consumed
// output. Inactive routes stay outside the GEMM list and the final sum.
template<int Stripes>
__global__ __launch_bounds__(256) void situ_rows(
    const b16* input, const int* ids, signed char* output, float* scales) {
  constexpr int Capacity=256, Width=256;
  constexpr bool Contract=true;
  const int e=blockIdx.x%56;
  // Expert-major slots. Every valid row is covered even under extreme skew;
  // grid size does not grow with the worst-case fan-in.
  const int stop=ids[e];
  for(int token=blockIdx.x/56;token<stop;token+=Stripes) {
  constexpr int Vec=4, K=3072, Chunks=K/Width/Vec;
  using V=uint2;
  const int row=e*Capacity+token;
  const int lane=threadIdx.x;
  const V *base=reinterpret_cast<const V *>(input+row*2*K);
  float y[Chunks][Vec];
  float mx=1.e-10f;
  __shared__ float wave[Width/64];
#pragma unroll
  for(int c=0;c<Chunks;++c){
    V g=base[lane+c*Width], u=base[lane+c*Width+K/Vec];
#pragma unroll
    for(int j=0;j<Vec;++j) {
      float v=softcap<Contract>(float(reinterpret_cast<b16 *>(&g)[j]),float(reinterpret_cast<b16 *>(&u)[j]));
      y[c][j]=v;mx=fmaxf(mx,fabsf(v));
    }
  }
  mx=wave_max(mx);
  if(lane%64==0) wave[lane/64]=mx;
  __syncthreads();
#pragma unroll
  for(int i=0;i<Width/64;++i)mx=fmaxf(mx,wave[i]);
  if(lane==0)scales[row]=mx*(1.f/127.f);
  const float inv=127.f/mx;
#pragma unroll
  for(int c=0;c<Chunks;c++){
    unsigned q=0;
#pragma unroll
    for(int j=0;j<Vec;++j)reinterpret_cast<signed char *>(&q)[j]=static_cast<signed char>(rintf(y[c][j]*inv));
    reinterpret_cast<unsigned *>(output+row*K)[lane+c*Width]=q;
  }
  __syncthreads();
  }
  return;
}
}
extern "C" hipError_t situ_rows56(const b16* x,const int* counts,signed char* out,float* sc,int stripes,hipStream_t stream){
 switch(stripes){
#define CASE(C) case C: situ_rows<C><<<C*56,256,0,stream>>>(x,counts,out,sc);break
 CASE(1);
 CASE(2);
 CASE(4);
 CASE(8);
 CASE(16);
 CASE(32);
 CASE(64);
 CASE(256);
#undef CASE
 default: return hipErrorInvalidValue;
 }
 return hipPeekAtLastError();
}
