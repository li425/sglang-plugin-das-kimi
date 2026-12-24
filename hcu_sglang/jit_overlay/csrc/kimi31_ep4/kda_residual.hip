// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <stdint.h>
using bf = uint16_t;
__device__ __forceinline__ float cast(bf val) {return __uint_as_float(uint32_t(val)<<16);}
__device__ __forceinline__ bf cvt(float val) {uint32_t u=__float_as_uint(val);return (u+0x7fffu+((u>>16)&1u))>>16;}
template<int W> __device__ __forceinline__ float red(float x){
#pragma unroll
    for(int i=W/2;i>0;i/=2)x+=__shfl_xor(x,i,W);
    return x;
}
constexpr int D=7168;
struct R{
    const bf*p;
    bf*bank;
    const float*cw;
    const void*ow;
    bf*out;
    const bf*add;
    bf*write;
    float*sc;
    float eps,oeps;
    int ps,b0,b1,os,as,ws;
    bool wide;
};
template<int N,bool ADD,bool STORE>
__global__ __launch_bounds__(512) void score(R p){
    int t=blockIdx.x,n=blockIdx.y;
    int lane=threadIdx.x%64,wave=threadIdx.x/64;
    const bf*src=n==N?p.p+t*p.ps:p.bank+t*p.b0+n*p.b1;
    float dot=0.f,sq=0.f;
    __shared__ float dots[8],sqs[8];
    #pragma unroll
    for(int i=0;i<7;i++){
        int c=(i*512+threadIdx.x)*2;
        uint32_t v=*reinterpret_cast<const uint32_t*>(src+c);
        float2 w=*reinterpret_cast<const float2*>(p.cw+c);
        if(n==N){
            if constexpr(ADD){
                uint32_t b=*reinterpret_cast<const uint32_t*>(p.add+t*p.as+c);
                v=uint32_t(cvt(cast(v)+cast(b))) | (uint32_t(cvt(cast(v>>16)+cast(b>>16)))<<16);
                *reinterpret_cast<uint32_t*>(p.write+t*p.ws+c)=v;
            }
            if constexpr(STORE)*reinterpret_cast<uint32_t*>(p.bank+t*p.b0+N*p.b1+c)=v;
        }
        float x=cast(v),y=cast(v>>16);
        dot+=x*w.x;
        dot+=y*w.y;
        sq+=x*x;
        sq+=y*y;
    }
    float d=red<64>(dot),sum=red<64>(sq);
    if(lane==0){dots[wave]=d;sqs[wave]=sum;}
    __syncthreads();
    if(threadIdx.x==0){
        d=sum=0;
        #pragma unroll
        for(int j=0;j<8;j++){d+=dots[j];sum+=sqs[j];}
        p.sc[t*(N+1)+n]=d*rsqrtf(sum*(1.f/D)+p.eps);
    }
}
template<int N,int STYLE,bool WIDE,bool ADD>
__global__ __launch_bounds__(512) void mix(R p){
    int t=blockIdx.x,lane=threadIdx.x%64,wave=threadIdx.x/64;
    __shared__ float prob[N+1],sq[8],inv;
    const bf* prefix=ADD?p.write+t*p.ws:p.p+t*p.ps;
    uint32_t v[N+1][7];
    float2 w[7];
    #pragma unroll
    for(int j=0;j<7;j++){
        int c=(512*j+threadIdx.x)*2;
        if constexpr(WIDE) w[j]=*reinterpret_cast<const float2*>(static_cast<const float*>(p.ow)+c);
        else{
            uint32_t a=*reinterpret_cast<const uint32_t*>(static_cast<const bf*>(p.ow)+c);
            w[j]=make_float2(cast(a),cast(a>>16));
        }
    }
    #pragma unroll
    for(int row=0;row<=N;row++){
        const bf* src=row==N?prefix:p.bank+t*p.b0+row*p.b1;
        #pragma unroll
        for(int j=0;j<7;j++)v[row][j]=*reinterpret_cast<const uint32_t*>(src+(j*512+threadIdx.x)*2);
    }
    float weights[N+1];
    if(wave==0||STYLE){
        float q=lane<=N?p.sc[t*(N+1)+lane]:-INFINITY;
        float hi=q;
        #pragma unroll
        for(int i=8;i>=1;i/=2)hi=fmaxf(hi,__shfl_xor(hi,i,16));
        float exp=lane<=N?expf(q-hi):0.f;
        float pw=__fdividef(exp,red<16>(exp));
        if constexpr(STYLE){
            #pragma unroll
            for(int r=0;r<=N;r++)weights[r]=__shfl(pw,r);
        } else if(lane<=N)prob[lane]=pw;
    }
    if constexpr(!STYLE){
        __syncthreads();
        #pragma unroll
        for(int r=0;r<=N;r++)weights[r]=prob[r];
    }
    float2 vals[7];
    float sum=0;
    #pragma unroll
    for(int j=0;j<7;j++){
        float a=0.f,b=0.f;
        #pragma unroll
        for(int r=0;r<=N;r++){
            a+=cast(v[r][j])*weights[r];
            b+=cast(v[r][j]>>16)*weights[r];
        }
        vals[j]=make_float2(a,b);
        sum+=a*a;sum+=b*b;
    }
    float s=red<64>(sum);
    if(lane==0)sq[wave]=s;
    __syncthreads();
    if constexpr(STYLE){
        s=red<8>(sq[lane%8]);
        s=rsqrtf(s*(1.f/D)+p.oeps);
    } else{
        if(wave==0){
            s=red<8>(lane<8?sq[lane]:0.f);
            if(lane==0)inv=rsqrtf(s*(1.f/D)+p.oeps);
        }
        __syncthreads();
        s=inv;
    }
    #pragma unroll
    for(int j=0;j<7;j++){
        int c=(512*j+threadIdx.x)*2;
        uint32_t data=uint32_t(cvt(vals[j].x*s*w[j].x))|(uint32_t(cvt(vals[j].y*s*w[j].y))<<16);
        *reinterpret_cast<uint32_t*>(p.out+t*p.os+c)=data;
    }
}
template<int N>int launch(R p,int m,bool store,int style,hipStream_t stream){
    if(p.add){
        if(store)score<N,true,true><<<dim3(m,N+1),512,0,stream>>>(p);
        else score<N,true,false><<<dim3(m,N+1),512,0,stream>>>(p);
    } else score<N,false,false><<<dim3(m,N+1),512,0,stream>>>(p);
    if(p.add){
        if(p.wide)mix<N,0,true,true><<<m,512,0,stream>>>(p);
        else mix<N,0,false,true><<<m,512,0,stream>>>(p);
    } else {
        if(p.wide)mix<N,0,true,false><<<m,512,0,stream>>>(p);
        else mix<N,0,false,false><<<m,512,0,stream>>>(p);
    }
    return hipGetLastError();
}
extern "C" int attn_res(const R*p,int m,int n,bool store,int style,hipStream_t stream){
    if(!p->ow || (!p->add && store))return -1;
    if(n==5)return launch<5>(*p,m,store,style,stream);
    if(n==6)return launch<6>(*p,m,store,style,stream);
    return -1;
}
