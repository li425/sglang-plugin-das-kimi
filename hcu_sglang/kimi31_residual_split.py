import torch
import triton
import triton.language as tl

@triton.jit
def _score(P, B, CW, ADDEND, PREFIX_OUT, SCORES, eps,
           ps: tl.constexpr, b0: tl.constexpr, b1: tl.constexpr,
           a0: tl.constexpr, po: tl.constexpr, N: tl.constexpr,
           ADD: tl.constexpr, STORE: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1)
    h = tl.arange(0, 8192)
    cw = tl.load(CW + h, h < 7168, 0.)
    if n*2 >= N:
        x = tl.load(P + m*ps+h, h<7168, 0.)
        if ADD:
            y = tl.load(ADDEND + m * a0 + h, h < 7168, 0.)
            x = (x.to(tl.float32) + y.to(tl.float32)).to(tl.bfloat16)
            tl.store(PREFIX_OUT + m * po + h, x, h < 7168)
        if STORE:
            tl.store(B + m * b0 + N * b1 + h, x, h < 7168)
        v=x.to(tl.float32)
        dot=tl.sum(v*cw)
        norm=tl.sum(v*v)
        tl.store(SCORES+m*(N+1)+N,dot/tl.sqrt(norm/7168.+eps))
    else:
        rows = n*2 + tl.arange(0,2)
        a = tl.load(B+m*b0+rows[:,None]*b1+h[None,:],mask=(rows[:,None]<N)&(h[None,:]<7168),other=0.).to(tl.float32)
        blocked=tl.inline_asm_elementwise("v_mul_f32 $0,$1,$2",constraints="=v,v,v",args=[a,tl.broadcast_to(cw[None,:],(2,8192))],dtype=tl.float32,is_pure=True,pack=1)
        bdot = tl.sum(blocked,axis=1)
        bnorm = tl.sum(a*a,axis=1)
        tl.store(SCORES+m*(N+1)+rows,bdot/tl.sqrt(bnorm/7168.+eps),mask=rows<N)

@triton.jit
def _mix(P,B,OW,Y,S,eps,ps:tl.constexpr,b0:tl.constexpr,b1:tl.constexpr,ys:tl.constexpr,
         N:tl.constexpr,R:tl.constexpr):
    m=tl.program_id(0)
    h=tl.arange(0,8192)
    hh=h<7168
    q=tl.arange(0,R)
    valid=q<N
    v=tl.load(P+m*ps+h,hh,0.).to(tl.float32)
    tile=tl.load(B+m*b0+q[:,None]*b1+h[None,:],mask=valid[:,None]&hh[None,:],other=0.).to(tl.float32)
    cols=tl.arange(0,16)
    temp=tl.load(S+m*(N+1)+q[:,None]+cols[None,:],mask=(cols[None,:]==0)&valid[:,None],other=0.)
    scores=tl.sum(temp,1)
    p=tl.load(S+m*(N+1)+N)
    high=tl.maximum(tl.max(tl.where(valid,scores,-float("inf"))),p)
    bw=tl.where(valid,tl.exp(scores-high),0.)
    pw=tl.exp(p-high)
    if R==8:
        z=tl.reshape(bw,(2,2,2))
        q0,q1=tl.split(tl.permute(z,(0,2,1)))
        q2,q3=tl.split(tl.trans(q0+q1))
        den=tl.sum(q2+q3)
        inv=1.0/(den+pw)
    else:
        inv=1.0/(tl.sum(bw)+pw)
    acc=v*(pw*inv)+tl.sum(bw[:,None]*inv*tile,0)
    scale=1.0/tl.sqrt(tl.sum(acc*acc)/7168.+eps)
    ow=tl.load(OW+h,hh,0.).to(tl.float32)
    tl.store(Y+m*ys+h,acc*scale*ow,hh)

def residual(prefix_sum,bank,cw,ow,out,nvb,score_eps,out_eps,*,addend=None,prefix_out=None,write_prefix=False):
    m=prefix_sum.shape[0]
    a=addend if addend is not None else prefix_sum
    p=prefix_out if addend is not None else prefix_sum
    sc=torch.empty((m,nvb+1),device=p.device,dtype=torch.float32)
    _score[(m,(nvb+1)//2+1)](prefix_sum,bank,cw,a,p,sc,score_eps,prefix_sum.stride(0),bank.stride(0),bank.stride(1),a.stride(0),p.stride(0),nvb,addend is not None,write_prefix,num_warps=(8 if nvb>=7 else 4))
    _mix[(m,)](p,bank,ow,out,sc,out_eps,p.stride(0),bank.stride(0),bank.stride(1),out.stride(0),nvb,triton.next_power_of_2(nvb),num_warps=(8 if nvb>=7 else 4))
