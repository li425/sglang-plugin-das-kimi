// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Adapted from lightop/csrc/kernels/gemm.cu and moe_gate_utils.cuh.
// Keep the original order within the four K parts (and FP32 reductions).
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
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
__global__ __launch_bounds__(Width) void route_mapped(
     const float* partial, const float* bias, const hip_bfloat16* x, int rows,
     float *weights, int *ids, float *logits, signed char* q, float* scales,
     const int* map, const int* valid, int fill, bool zero) {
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
      const bool active=!valid || row<valid[0];
      const int physical=map?map[expert]:expert;
      ids[row*16+lane]=active?physical:fill;
      weights[row*16+lane]=(!active && zero)?0.f:prob/(sum>0.f?sum:1.f);
    }
  }
}
}

extern "C" hipError_t map_top3(const float* partial,const float* bias,const hip_bfloat16* x,
  float* weights,int* ids,float *logits,signed char* q,float *scales,
  const int* map,const int* valid,int fill,int zero,hipStream_t stream){
  route_mapped<1024,true,true><<<6,1024,0,stream>>>(partial,bias,x,3,weights,ids,logits,q,scales,map,valid,fill,zero);
  return hipPeekAtLastError();
}
