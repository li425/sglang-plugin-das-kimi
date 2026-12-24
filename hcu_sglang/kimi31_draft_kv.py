import logging
from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _report(message):
    logging.getLogger(__name__).info("Kimi31 DSpark T6 KV %s", message)


def _plan(model, x):
    if (type(model).__name__ != "DSparkDraftModel" or len(model.layers) != 5
            or x.ndim != 2 or x.shape not in ((6, 35840), (12, 35840))
            or not x.is_cuda or torch.version.hip is None or x.dtype != torch.bfloat16
            or not x.is_contiguous() or torch.are_deterministic_algorithms_enabled()
            or not torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx938")):
        return None
    from sglang.srt.runtime_context import get_exec, get_spec
    spec = get_spec()
    if (get_exec().deterministic.enable_deterministic_inference
            or str(spec.speculative_algorithm).upper() != "DSPARK"
            or (spec.speculative_dspark_block_size, spec.speculative_num_draft_tokens) != (5, 6)):
        return None
    layers = [l.self_attn for l in model.layers]
    keys = []
    for a in layers:
        q = getattr(a, "qkv_proj", None)
        scheme = getattr(q, "scheme", None)
        w = getattr(q, "weight", None)
        s = getattr(q, "weight_scale", None)
        if (type(a).__name__ != "DFlashAttention" or a.q_size != 768 or a.kv_size != 128
                or a.head_dim != 64 or a.num_kv_heads != 2 or a.v_scale is not None
                or type(scheme).__name__ != "CompressedTensorsW8A8Int8"
                or getattr(scheme, "w8a8_strategy", None) != 3
                or getattr(scheme, "is_static_input_scheme", True)
                or not getattr(scheme, "input_symmetric", False)
                or q.bias is not None or w is None or s is None or w.shape != (1024, 7168)
                or not w.is_contiguous() or w.dtype != torch.int8 or w.device != x.device
                or s.shape != (1024, 1) or s.dtype != torch.float32 or not s.is_contiguous()
                or s.device != x.device):
            return None
        keys.append((w.data_ptr(), s.data_ptr()))
    state = getattr(model, "_kimi31_draft_kv_pack", None)
    if state is not None and state[0] == keys:
        return state[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    ws = torch.cat([a.qkv_proj.weight[768:] for a in layers], dim=0)
    ss = torch.cat([a.qkv_proj.weight_scale[768:] for a in layers], dim=0)
    model._kimi31_draft_kv_verified = False
    state = (keys, (ws, ss))
    model._kimi31_draft_kv_pack = state
    return state[1]


def try_write(model, *, target_hidden, pool, positions, cache_loc, cache_loc_2d=None,
              commit_lens=None, target_hidden_is_projected=False, swa_loc=None):
    if (target_hidden_is_projected or cache_loc_2d is None or commit_lens is None
            or cache_loc_2d.ndim != 2 or cache_loc_2d.shape[1] != 6
            or positions.numel() != target_hidden.shape[0] or cache_loc_2d.numel() != positions.numel()
            or not hasattr(pool, "layer_router")):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    plan = _plan(model, target_hidden)
    if plan is None:
        return False
    from lightop import gemm_ops
    from lightop.quant import per_token_quant_int8
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, layer_window_locs
    m = target_hidden.shape[0]
    x = model.project_target_hidden(target_hidden)
    q, scale = per_token_quant_int8(x)
    weights, scales = plan
    kv = gemm_ops.hipblaslt_w8a8_gemm(q, weights, scale, scales, m, 1280, 7168, "NT", torch.bfloat16)[1]
    kv = kv.view(m, 5, 2, 128)
    if not getattr(model, "_kimi31_draft_kv_verified", False):
        for i, layer in enumerate(model.layers):
            k, v = layer.self_attn.kv_proj_only(x)
            if not (torch.equal(kv[:, i, 0], k) and torch.equal(kv[:, i, 1], v)):
                _report("real projection mismatch, using layer projections")
                return False
        model._kimi31_draft_kv_verified = True
    _report(f"five INT8 KV slices selected M={m}")
    for i, layer in enumerate(model.layers):
        a = layer.self_attn
        k = a.apply_k_norm(kv[:, i, 0].contiguous())
        k = a.apply_k_rope(positions, k)
        v = kv[:, i, 1].contiguous()
        location = KVWriteLoc(cache_loc_2d, window_locs=layer_window_locs(
            pool, a.attn.layer_id, None if swa_loc is None else swa_loc.view_as(cache_loc_2d)), physical=True)
        pool.layer_router.layer(a.attn.layer_id).store_prefix(
            a.attn, location, commit_lens, k.view(m, 2, 64), v.view(m, 2, 64), a.attn.k_scale, a.attn.v_scale)
    return True

def around_write(original, model, **kwargs):
    if try_write(model, **kwargs):
        return None
    return original(model, **kwargs)
