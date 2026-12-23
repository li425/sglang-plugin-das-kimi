# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache
import logging
import torch
import triton
import triton.language as tl

@triton.jit
def _front(Q,G,Q8,W,K,Gamma,Beta,Loc,Cache,
            M:tl.constexpr, InStride:tl.constexpr,CacheStride:tl.constexpr,
            PageSize:tl.constexpr,Eps:tl.constexpr,
            GS:tl.constexpr,GateScale:tl.constexpr,SoftmaxScale:tl.constexpr,
            RoundScale:tl.constexpr, Block:tl.constexpr):
    pid=tl.program_id(0)
    if pid<M:
        row=pid
        col = tl.arange(0, 128)
        loc = tl.load(Loc + row)
        if loc >= 0:
            key = tl.load(K + row * InStride + col).to(tl.float32)
            lane = tl.arange(0, 32)
            mean_lanes = tl.load(K + row * InStride + lane * 4).to(tl.float32)
            m2_lanes = tl.full((32,), 0, tl.float32)
            for i in tl.static_range(1, 4):
                x = tl.load(K + row * InStride + lane * 4 + i).to(tl.float32)
                delta = x - mean_lanes
                mean_lanes = tl.fma(delta, 1.0 / (i + 1), mean_lanes)
                m2_lanes = tl.fma(delta, x - mean_lanes, m2_lanes)
            for level in tl.static_range(0, 5):
                peer_lane = lane ^ (16 >> level)
                other_mean = tl.gather(mean_lanes, peer_lane, axis=0)
                other_m2 = tl.gather(m2_lanes, peer_lane, axis=0)
                delta = mean_lanes - other_mean
                m2_lanes = tl.fma(delta * delta, 2.0 * (1 << level), other_m2 + m2_lanes)
                mean_lanes = (other_mean + mean_lanes) * 0.5
            mean = tl.sum(tl.where(lane == 0, mean_lanes, 0), axis=0)
            variance = tl.sum(tl.where(lane == 0, m2_lanes, 0), axis=0) * (1.0 / 128)
            centered = key - mean
            inv_std = tl.rsqrt(variance + Eps)
            gamma = tl.load(Gamma + col)
            beta = tl.load(Beta + col)
            normed = (centered * inv_std * gamma + beta).to(tl.bfloat16).to(tl.float32)
            scale = tl.div_rn(tl.maximum(tl.max(tl.abs(normed), 0), 1e-4), 448.0)
            inv_scale = tl.div_rn(1.0, scale)
            quantized = tl.maximum(tl.minimum(normed * inv_scale, 448.0), -448.0)
            page_base = Cache + loc // PageSize * CacheStride
            in_page = loc % PageSize
            values = (page_base + in_page * 128).to(tl.pointer_type(tl.float8e4nv))
            scales = (page_base + PageSize * 128 + in_page * 4).to(tl.pointer_type(tl.float32))
            tl.store(values + col, quantized)
            tl.store(scales, scale)
    else:
        ids=(pid-M)*Block+tl.arange(0,Block)
        col_q=tl.arange(0,128)
        q=tl.load(Q+ids[:,None]*128+col_q[None,:]).to(tl.float32)
        amax=tl.maximum(tl.max(tl.abs(q),1),1e-4)
        s=amax*(1.0/448.0)
        if RoundScale:
            s=tl.exp2(tl.ceil(tl.log2(s)))
        quant=tl.minimum(tl.maximum(q/s[:,None],-448.0),448.0)
        tl.store(Q8+ids[:,None]*128+col_q[None,:],quant)
        gate=tl.load(G+ids//32*GS+ids%32).to(tl.float32)
        gate=(gate*GateScale).to(tl.bfloat16).to(tl.float32)
        tl.store(W+ids,gate*s*SoftmaxScale)

def front(q,g,k,gamma,beta,loc,cache,eps,scale,round_scale,block=4):
    m=q.shape[0]
    q8=torch.empty_like(q,dtype=torch.float8_e4m3fn)
    w=torch.empty((m,32,1),device=q.device,dtype=torch.float32)
    _front[(m+m*32//block,)](q,g,q8,w,k,gamma,beta,loc,cache,
                      m,k.stride(0),cache.stride(0),64,eps,g.stride(0),
                      32**-0.5,scale,round_scale,block,num_warps=1,num_stages=1)
    return q8,w


@lru_cache(maxsize=16)
def _log(rows, selected):
    logging.getLogger(__name__).info("Kimi31 QK index front T6 rows=%s selected=%s",rows,selected)


def around_qk_prepare(original,self, x, q_lora,positions,forward_batch,layer_id,act_quant,*,num_tokens=None,enable_dual_stream=True):
    import torch
    import os
    rows = q_lora.shape[0] if isinstance(q_lora,torch.Tensor) else 0
    allowed = (6,12,24,48) if os.environ.get("HCU_KIMI31_EP4_HOST_HOOKS") == "1" else (12,24,48)
    if (rows not in allowed or num_tokens is not None
            or not forward_batch.forward_mode.is_target_verify()
            or not isinstance(x,torch.Tensor)
            or x.shape[0]!=rows
            or not getattr(self, "skip_rope", False)
            or not q_lora.is_cuda or torch.version.hip is None
            or getattr(getattr(forward_batch, "spec_info", None), "draft_token_num", None) != 6
            or not torch.cuda.is_current_stream_capturing()):
        return original(self, x, q_lora,positions,forward_batch,layer_id,act_quant,
                        num_tokens=num_tokens,enable_dual_stream=enable_dual_stream)
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
    key,gate=self._fused_k_weights(x)
    q=self.wq_b(q_lora)[0].view(-1,self.n_heads,self.head_dim)
    pool=get_token_to_kv_pool()
    loc=forward_batch.out_cache_loc
    cache=select_cache(self,key,loc,forward_batch,layer_id,pool)
    if (cache is None or q.shape!=(rows,32,128) or gate.shape!=(rows,32)
            or not q.is_contiguous() or gate.stride(1)!=1
            or q.dtype!=torch.bfloat16 or gate.dtype!=torch.bfloat16):
        _log(rows,False)
        self._fused_k_prepare_and_store(key,positions,forward_batch,layer_id,act_quant,out_cache_loc=loc)
        return self._fused_q_quant(q,gate,positions)
    if hasattr(pool,"invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    _log(rows,True)
    return front(q,gate,key,self.k_norm.weight,self.k_norm.bias,loc,cache,
                 self.k_norm.variance_epsilon,self.softmax_scale,self.scale_fmt is not None,
                 block=8 if rows==48 else 4)

def select_cache(self, key_raw, out_cache_loc, forward_batch, layer_id, pool):
    import torch
    from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
    from sglang.srt.runtime_context import get_parallel

    if (
        self.skip_rope
        and torch.version.hip is not None
        and forward_batch.forward_mode.is_target_verify()
        and getattr(forward_batch, "attn_cp_metadata", None) is None
        and get_parallel().attn_dcp_size == 1
        and self.head_dim == 128
        and self.n_heads == 32
        and self.index_topk == 2048
        and key_raw.is_cuda
        and key_raw.dtype == torch.bfloat16
        and key_raw.dim() == 2
        and key_raw.shape[0] in (6, 12, 24, 48)
        and key_raw.shape[1] == 128
        and key_raw.stride(1) == 1
        and out_cache_loc is not None
        and out_cache_loc.dtype == torch.int64
        and out_cache_loc.shape == (key_raw.shape[0],)
        and out_cache_loc.is_contiguous()
        and getattr(self.k_norm, "dtype", None) == torch.float32
        and self.k_norm.elementwise_affine
        and self.k_norm.use_bias
        and self.k_norm.weight.shape == (128,)
        and self.k_norm.bias.shape == (128,)
        and self.k_norm.weight.dtype == self.k_norm.bias.dtype == torch.float32
        and self.k_norm.weight.is_contiguous()
        and self.k_norm.bias.is_contiguous()
        and self.k_norm.variance_epsilon == 1e-5
    ):
        props = torch.cuda.get_device_properties(key_raw.device)
        storage = getattr(pool, "full_kv_pool", pool)
        if (
            props.gcnArchName.split(":")[0] == "gfx938"
            and props.multi_processor_count == 64
            and pool.index_page_size == 64
            and get_kv_shard_pool(pool) is None
            and get_kv_shard_pool(storage) is None
            and not hasattr(pool, "_is_layer_owned")
            and not hasattr(storage, "_is_layer_owned")
        ):
            cache = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            if (
                cache.dtype == torch.uint8
                and cache.dim() == 2
                and cache.shape[1] == 64 * 132
                and cache.stride(1) == 1
                and cache.stride(0) % 4 == 0
            ):
                return cache
    return None


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(
        "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._fused_q_prepare_and_store",
        around_qk_prepare, HookType.AROUND,
    )
