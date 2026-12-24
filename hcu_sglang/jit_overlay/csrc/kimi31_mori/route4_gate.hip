// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Reorder only the 896x7168 router weights. Preserve the four FP32
// partitions and the original order of all BF16 products in each one.
#include <hip/hip_runtime.h>
using F=float __attribute__((ext_vector_type(4)));
using H=short __attribute__((ext_vector_type(4)));
struct alignas(16) V{H l,h;};

template<int R,int WS,int UNR,int GROUP,bool SWIZZLE>
__global__ __launch_bounds__(WS*64) void score4(const V* __restrict__ x,const V* __restrict__ w,float* __restrict__ p) {
    const int t=threadIdx.x;
    const int lane=t%64, row=lane%16, seg=lane/16;
    const int part=SWIZZLE?blockIdx.x%4:blockIdx.x/(56/WS);
    const int tile=(SWIZZLE?blockIdx.x/4:blockIdx.x%(56/WS))*WS+t/64;
    const V *xs=x+(row<R?row:0)*896+part*4+seg;
    const V *ws=w+(tile*4+part)*56*64+lane;
    F sum={};
    static_assert(56%WS==0 && 56%UNR==0);
    #pragma unroll GROUP
    for(int s=0;s<56;s+=UNR){
        V a[UNR], b[UNR];
        #pragma unroll
        for(int j=0;j<UNR;j++) {
            b[j]=ws[(s+j)*64];
            a[j]=xs[(s+j)*16];
        }
        #pragma unroll
        for(int j=0;j<UNR;j++){
            sum=__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a[j].l,b[j].l,sum,false,false);
            sum=__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a[j].h,b[j].h,sum,false,false);
        }
    }
    if(row<R){
        #pragma unroll
        for(int i=0;i<4;i++)p[(part*R+row)*896+tile*16+seg+4*i]=sum[i];
    }
    return;
}
extern "C" hipError_t score3(const V* x,const V* w,float* p,int mode,hipStream_t s){
 switch(mode){
#define CFG(M,W,S,G,C) case M: score4<3,W,S,G,C><<<224/W,64*W,0,s>>>(x,w,p);break
 CFG(1,4,4,1,true);
 CFG(2,4,7,1,true);
 CFG(3,4,8,1,true);
 CFG(4,4,14,1,true);
 CFG(5,2,4,1,true);
 CFG(6,2,8,1,true);
 CFG(7,1,4,1,true);
 CFG(8,1,8,1,true);
 CFG(9,4,7,2,false);
 CFG(10,4,14,2,false);
 CFG(11,4,8,7,true);
 CFG(12,2,8,7,true);
 CFG(13,1,8,7,true);
 CFG(14,4,4,14,false);
 CFG(15,2,7,2,false);
 CFG(16,1,7,2,false);
#undef CFG
 default:return hipErrorInvalidValue;
 }
 return hipPeekAtLastError();
}
