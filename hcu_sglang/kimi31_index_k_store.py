"""Fuse Kimi K3.1's no-RoPE LayerNorm and packed FP8 index-K write."""

import triton
import triton.language as tl


@triton.jit
def _norm_and_store(K, Gamma, Beta, Loc, Cache,
                    InStride: tl.constexpr, CacheStride: tl.constexpr,
                    PageSize: tl.constexpr, Eps: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    loc = tl.load(Loc + row)
    if loc >= 0:
        key = tl.load(K + row * InStride + col).to(tl.float32)
        # Match the vectorized LayerNorm reduction for 128 elements.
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
        # The FP32 normalization has a BF16 storage boundary in baseline.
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


def norm_and_store(key, cache, loc, gamma, beta, eps, *, page_size=64):
    if key.numel() == 0:
        return
    _norm_and_store[(key.shape[0],)](
        key, gamma, beta, loc, cache, key.stride(0), cache.stride(0), page_size,
        eps, num_warps=1,
    )


def try_store(self, key_raw, out_cache_loc, forward_batch, layer_id, pool):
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
        and key_raw.shape[0] in (6, 8, 12, 16, 24, 32, 48, 64)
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
                if hasattr(pool, "invalidate_index_buffer_for_layer"):
                    pool.invalidate_index_buffer_for_layer(layer_id)
                norm_and_store(
                    key_raw, cache, out_cache_loc,
                    self.k_norm.weight, self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                )
                return True
    return False


def around_fused_k_prepare_and_store(
    original, self, key_raw, positions, forward_batch, layer_id, act_quant, out_cache_loc=None,
):
    if getattr(self, "skip_rope", False):
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        loc = forward_batch.out_cache_loc if out_cache_loc is None else out_cache_loc
        if try_store(self, key_raw, loc, forward_batch, layer_id, get_token_to_kv_pool()):
            return None
    return original(self, key_raw, positions, forward_batch, layer_id, act_quant, out_cache_loc)


def register_hooks():
    import os

    if os.environ.get("HCU_KIMI31_FUSED_INDEX_K_STORE") != "1":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._fused_k_prepare_and_store",
        around_fused_k_prepare_and_store, HookType.AROUND,
    )
