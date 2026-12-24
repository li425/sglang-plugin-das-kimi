// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <stdint.h>
using bf = uint16_t;
using vec = uint4;
using pairf = __attribute__((ext_vector_type(2))) float;
__device__ __forceinline__ float cast(bf x) { return __uint_as_float((unsigned)x << 16); }
__device__ __forceinline__ bf cvt(float x) {
    unsigned v=__float_as_uint(x);
    return (v+0x7fff+((v>>16)&1u))>>16;
}
__device__ __forceinline__ vec ld(const bf* p) {
    return *reinterpret_cast<const vec*>(p);
}
__device__ __forceinline__ float dot8(vec a, vec b, float acc) {
#pragma unroll
    for(int k=0;k<8;k++) {
        acc+=cast(reinterpret_cast<const bf*>(&a)[k])*cast(reinterpret_cast<const bf*>(&b)[k]);
    }
    return acc;
}
template<int N>
__device__ __forceinline__ float reduce(float v) {
#pragma unroll
    for(int i=N/2;i>0;i/=2) v+=__shfl_xor(v,i,N);
    return v;
}
using m4 = __attribute__((ext_vector_type(4))) short;
using a4 = __attribute__((ext_vector_type(4))) float;
struct alignas(16) Fragment {m4 lo,hi;};

__device__ __forceinline__ a4 madd(m4 a,m4 b,a4 c){
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a,b,c,false,false);
}
template<int M,int N,int K,int W,int UNR>
__device__ __forceinline__ void project(const bf* x,const Fragment* wt,bf* y,int tile){
    const int lane=threadIdx.x%64;
    const int wave=threadIdx.x/64;
    const int row=lane%16;
    const int group=lane/16;
    a4 sums{};
    __shared__ a4 partial[W-1][64];
    if(wave<W){
        #pragma unroll UNR
        for(int j=0;j<K/32/W;j++){
            int step=wave+j*W;
            Fragment a=reinterpret_cast<const Fragment*>(x)[step*64+lane];
            int wb=(step/8*(N/16)+tile)*8+step%8;
            Fragment b=wt[wb*64+lane];
            sums=madd(a.lo,b.lo,sums);
            sums=madd(a.hi,b.hi,sums);
        }
        if(wave!=0)partial[wave-1][lane]=sums;
    }
    __syncthreads();
    if(wave==0 && row<M){
        if constexpr(K==7168)sums=(sums+partial[0][lane])+(partial[1][lane]+partial[2][lane]);
        else for(int j=0;j<W-1;j++)sums+=partial[j][lane];
        #pragma unroll
        for(int i=0;i<4;i++)y[row*N+tile*16+group+i*4]=cvt(sums[i]);
    }
    return;
}
template<int M,int NT,int MT,int THREADS>
__device__ __forceinline__ void gate_stage(const bf* x,const bf* w,bf* out,int tile){
    const int tid=threadIdx.x;
    const int n=(tile%(152/NT))*NT;
    const int m=(tile/(152/NT))*MT;
    __shared__ float partial[14][MT*NT];
    #pragma unroll
    for(int k=0;k<(448+THREADS-1)/THREADS;k++){
        int off=tid+k*THREADS;
        if(off<448){
            vec lhs[MT][2],rhs[NT][2];
            #pragma unroll
            for(int i=0;i<MT;i++){
                lhs[i][0]=ld(x+(m+i)*7168+off*8);
                lhs[i][1]=ld(x+(m+i)*7168+off*8+3584);
            }
            #pragma unroll
            for(int j=0;j<NT;j++){
                rhs[j][0]=ld(w+(n+j)*7168+off*8);
                rhs[j][1]=ld(w+(n+j)*7168+off*8+3584);
            }
            #pragma unroll
            for(int i=0;i<MT;i++){
                #pragma unroll
                for(int j=0;j<NT;j++){
                    float val=dot8(lhs[i][1],rhs[j][1],dot8(lhs[i][0],rhs[j][0],0.f));
                    float sum=reduce<32>(val);
                    if(!(tid&31))partial[off>>5][i*NT+j]=sum;
                }
            }
        }
    }
    __syncthreads();
    if(tid<MT*NT){
        float acc=partial[0][tid];
        #pragma unroll
        for(int i=1;i<14;i++)acc+=partial[i][tid];
        out[(m+tid/NT)*152+n+tid%NT]=cvt(acc);
    }
    return;
}
template<int M,int NT,int MT>
__global__ __launch_bounds__(448) void front_pack(const bf*x,const bf*w,bf*ga,bf*packed){
    if(blockIdx.x<32){
        int id=blockIdx.x*448+threadIdx.x;
        int row=id%16;
        int col=(id/64)*32+(id/16%4)*8;
        reinterpret_cast<vec*>(packed)[id]=ld(x+(row%M)*7168+col);
    } else {
        gate_stage<M,NT,MT,448>(x,w,ga,blockIdx.x-32);
    }
    return;
}
template<int M,int NT,int MT>
__device__ __forceinline__ void fb_task(const bf* x,const bf* w,bf* out,int task){
    const int tid=threadIdx.x;
    const int n=(task%(3072/NT))*NT+tid/8;
    const int m=(task/(3072/NT))*MT;
    const int k=(tid%8)*8;
    vec w0=ld(w+n*128+k),w1=ld(w+n*128+k+64);
    vec a[MT][2];
#pragma unroll
    for(int t=0;t<MT;t++){
        a[t][0]=ld(x+(m+t)*152+k);
        a[t][1]=ld(x+(m+t)*152+k+64);
    }
#pragma unroll
    for(int t=0;t<MT;t++){
        float v=dot8(a[t][1],w1,dot8(a[t][0],w0,0.f));
        v=reduce<8>(v);
        if((tid&7)==(t&7))out[(m+t)*3072+n]=cvt(v);
    }
    return;
}
template<int M,int UNR,int MT,bool ORDER>
__global__ __launch_bounds__(256) void input_layer(const bf* packed,const Fragment* wt,const bf* ga,const bf* fb,bf* y,bf* forget){
    constexpr int count=96*(M/MT);
    int tile=blockIdx.x;
    if(ORDER?tile<count:tile>=768){
        fb_task<M,32,MT>(ga,fb,forget,tile-(ORDER?0:768));
    } else {
        project<M,12288,7168,4,UNR>(packed,wt,y,tile-(ORDER?count:0));
    }
    return;
}

template<int M> int dispatch_combined(const bf*x,const Fragment* wt,const bf*w,const bf*fb,bf*y,bf*ga,bf*forget,bf*packed,hipStream_t stream){
    front_pack<M,2,2><<<32+76*(M/2),448,0,stream>>>(x,w,ga,packed);
    input_layer<M,2,3,false><<<768+96*(M/3),256,0,stream>>>(packed,wt,ga,fb,y,forget);
    return hipGetLastError();
}
extern "C" int ep16_kda_merged(int m,int impl,const bf*x,const Fragment* wt,const bf*w,const bf*fb,bf*y,bf*ga,bf*forget,bf*packed,hipStream_t stream){
    if(m==6)return dispatch_combined<6>(x,wt,w,fb,y,ga,forget,packed,stream);
    if(m==12)return dispatch_combined<12>(x,wt,w,fb,y,ga,forget,packed,stream);
    return -1;
}
template<int I>
__device__ __forceinline__ float byte_as_float(uint32_t packed){
    float value;
    if constexpr(I==0)asm("v_cvt_f32_ubyte0 %0,%1":"=v"(value):"v"(packed));
    if constexpr(I==1)asm("v_cvt_f32_ubyte1 %0,%1":"=v"(value):"v"(packed));
    if constexpr(I==2)asm("v_cvt_f32_ubyte2 %0,%1":"=v"(value):"v"(packed));
    if constexpr(I==3)asm("v_cvt_f32_ubyte3 %0,%1":"=v"(value):"v"(packed));
    return value;
}
__device__ __forceinline__ m4 pairs(uint32_t q,float scale,float bias){
    float f0=fmaf(byte_as_float<0>(q),scale,bias);
    float f1=fmaf(byte_as_float<1>(q),scale,bias);
    float f2=fmaf(byte_as_float<2>(q),scale,bias);
    float f3=fmaf(byte_as_float<3>(q),scale,bias);
    auto lo=__builtin_hcu_cvt_pk_bf16_f32(0,f0,0,f1,false);
    auto hi=__builtin_hcu_cvt_pk_bf16_f32(0,f2,0,f3,false);
    uint2 vals={__builtin_bit_cast(uint32_t,lo),__builtin_bit_cast(uint32_t,hi)};
    return __builtin_bit_cast(m4,vals);
}
__device__ __forceinline__ Fragment expand(uint2 v,float scale){
    return {pairs(v.x,scale,-128.f*scale),pairs(v.y,scale,-128.f*scale)};
}
template<int M,int UNR,int W,bool Q,int GROUP>
__device__ __forceinline__ void project8(const bf* x,const Fragment* wt,const uint2* qw,const float* scale,bf* y,int tile){
    const int lane=threadIdx.x%64;
    const int wave=threadIdx.x/64;
    const int row=lane%16;
    const int group=lane/16;
    a4 sums{};
    __shared__ a4 partial[W-1][64];
    float sc=Q?scale[tile*16+row]:0.f;

    if constexpr(Q) {
        #pragma unroll UNR
        for(int j=0;j<224/(2*W);j++){
            int step=wave+j*W*2;
            Fragment a1=reinterpret_cast<const Fragment*>(x)[step*64+lane];
            Fragment a2=reinterpret_cast<const Fragment*>(x)[(step+W)*64+lane];
            int wb=(j/GROUP*576+tile)*(4*GROUP)+j%GROUP*4+wave;
            uint4 v=reinterpret_cast<const uint4*>(qw)[wb*64+lane];
            Fragment b1=expand(make_uint2(v.x,v.y),sc);
            Fragment b2=expand(make_uint2(v.z,v.w),sc);
            sums=madd(a1.lo,b1.lo,sums);
            sums=madd(a1.hi,b1.hi,sums);
            sums=madd(a2.lo,b2.lo,sums);
            sums=madd(a2.hi,b2.hi,sums);
        }
    } else {
        #pragma unroll 2
        for(int j=0;j<224/W;j++){
            int step=wave+j*W;
            Fragment a=reinterpret_cast<const Fragment*>(x)[step*64+lane];
            int wb=(step/8*192+(tile-576))*8+step%8;
            Fragment b=wt[wb*64+lane];
            sums=madd(a.lo,b.lo,sums);
            sums=madd(a.hi,b.hi,sums);
        }
    }
    if(wave!=0)partial[wave-1][lane]=sums;
    __syncthreads();
    if(wave==0 && row<M){
        if constexpr(W==4)sums=(sums+partial[0][lane])+(partial[1][lane]+partial[2][lane]);
        else for(int j=0;j<W-1;j++)sums+=partial[j][lane];
        #pragma unroll
        for(int i=0;i<4;i++)y[row*12288+tile*16+group+i*4]=cvt(sums[i]);
    }
    return;
}
template<int M,int UNR,int W,int MT,int GROUP>
__global__ __launch_bounds__(W*64) void input8(const bf*packed,const Fragment*wt,const uint2*qw,const float*scale,const bf*ga,const bf*fb,bf*y,bf*forget){
    int tile=blockIdx.x;
    if(tile<576)project8<M,UNR,W,true,GROUP>(packed,wt,qw,scale,y,tile);
    else if(tile<768)project8<M,UNR,W,false,GROUP>(packed,wt,qw,scale,y,tile);
    else fb_task<M,W*8,MT>(ga,fb,forget,tile-768);
    return;
}
template<int M> int dispatch8(const bf*x,const Fragment* wt,const uint2*qw,const float*scale,const bf*w,const bf*fb,bf*y,bf*ga,bf*forget,bf*packed,hipStream_t stream){
    front_pack<M,2,2><<<32+76*(M/2),448,0,stream>>>(x,w,ga,packed);
    input8<M,1,4,3,14><<<768+96*(M/3),256,0,stream>>>(packed,wt,qw,scale,ga,fb,y,forget);
    return hipGetLastError();
}
extern "C" int ep16_kda_q8(int m,int impl,const bf*x,const Fragment* wt,const uint2*qw,const float*scale,const bf*w,const bf*fb,bf*y,bf*ga,bf*forget,bf*packed,hipStream_t stream){
    if(m==6)return dispatch8<6>(x,wt,qw,scale,w,fb,y,ga,forget,packed,stream);
    if(m==12)return dispatch8<12>(x,wt,qw,scale,w,fb,y,ga,forget,packed,stream);
    return -1;
}
template<int M,int W,int UNR>
__global__ __launch_bounds__(W*64) void out_layer(const bf* packed,const Fragment* wt,bf* y) {
    project<M,7168,3072,W,UNR>(packed,wt,y,blockIdx.x);
    return;
}

template<int M> int dispatch_out(const bf*x,const Fragment* wt,const bf*g,const bf*norm,bf*y,bf*packed,float eps,hipStream_t stream) {
    out_layer<M,4,1><<<448,256,0,stream>>>(packed,wt,y);
    return hipGetLastError();
}
extern "C" int ep16_kda_out(int m,int impl,const bf*x,const Fragment* wt,const bf*g,const bf*norm,bf*y,bf*packed,float eps,hipStream_t stream) {
    if(m==6)return dispatch_out<6>(x,wt,g,norm,y,packed,eps,stream);
    if(m==12)return dispatch_out<12>(x,wt,g,norm,y,packed,eps,stream);
    return -1;
}

template<int M,int UNR>
__global__ __launch_bounds__(256) void only_wide(const bf* packed,const Fragment* wt,const uint2*qw,const float*scale,bf*y){
    int tile=blockIdx.x;
    if(tile<576)project8<M,UNR,4,true,14>(packed,wt,qw,scale,y,tile);
    else project8<M,UNR,4,false,14>(packed,wt,qw,scale,y,tile);
    return;
}
template<int M> __global__ __launch_bounds__(448) void ep16_pack(const bf* x,bf* p){
    const int id=blockIdx.x*448+threadIdx.x;
    const int row=id%16,col=(id/64)*32+(id/16%4)*8;
    reinterpret_cast<vec*>(p)[id]=ld(x+(row%M)*7168+col);
    return;
}
extern "C" int ep16_wide(int m,int impl,const bf*x,const Fragment* wt,const uint2*qw,const float*scale,bf*y,bf*packed,hipStream_t stream){
    if(m!=12)return int(hipErrorInvalidValue);
    ep16_pack<12><<<32,448,0,stream>>>(x,packed);
    switch(impl){
#define MODE(K) case K:only_wide<12,K><<<768,256,0,stream>>>(packed,wt,qw,scale,y);break
        MODE(1);MODE(2);MODE(4);MODE(7);
#undef MODE
        default:return int(hipErrorInvalidValue);
    }
    return int(hipPeekAtLastError());
}
