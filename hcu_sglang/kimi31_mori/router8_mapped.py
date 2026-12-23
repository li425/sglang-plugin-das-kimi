"""Compose the current static map and the SGLang graph padding policy with router stores.
All valid scores, expert IDs, coefficient order, quantization and bookkeeping are unchanged.
"""

from contextvars import ContextVar
import ctypes as ct
from functools import lru_cache
import logging
import os
import torch

from hcu_sglang.kimi31_mori._native import resolve_library, trace_used
from hcu_sglang.kimi31_mori import route4_gate, route4_prepare

_LOG = logging.getLogger(__name__)

state = ContextVar("K31_mapped_route", default=None)
tables = {}


@lru_cache(None)
def fn():
    path = resolve_library("libmapped.so", "router8_mapped.hip")
    if path is None:
        return None
    try:
        v = ct.CDLL(str(path)).map_top3
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI libmapped.so unavailable at %s: %s", path, exc)
        return None
    v.argtypes = [ct.c_void_p] * 10 + [ct.c_int, ct.c_int, ct.c_void_p]
    v.restype = ct.c_int
    return v


def clear():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    tables.clear()


def launch(x, pk, bias, mode, idx_map, valid, fill, zero):
    assert x.shape == (3, 7168) and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
    assert bias.dtype == torch.float32 and bias.shape == (896,) and bias.is_contiguous()
    assert pk.shape == (56, 4, 56, 4, 16, 8) and pk.is_contiguous() and pk.dtype == x.dtype
    assert x.device == pk.device == bias.device
    assert idx_map is None or (idx_map.shape == (896,) and idx_map.dtype == torch.int32 and idx_map.is_contiguous() and idx_map.device == x.device)
    assert valid is None or (valid.numel() == 1 and valid.dtype == torch.int32 and valid.device == x.device)
    score_fn = route4_gate.op()
    map_fn = fn()
    if score_fn is None or map_fn is None:
        raise RuntimeError("router8 mapped native libraries unavailable")
    partial = x.new_empty((4, 3, 896), dtype=torch.float32)
    logits = partial.new_empty((3, 896))
    wt = partial.new_empty((3, 16))
    idx = wt.new_empty((3, 16), dtype=torch.int32)
    q = x.new_empty(x.shape, dtype=torch.int8)
    scale = wt.new_empty((3, 1))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if score_fn(x.data_ptr(), pk.data_ptr(), partial.data_ptr(), mode, stream):
        raise RuntimeError("score4")
    rc = map_fn(
        *[v.data_ptr() if v is not None else None for v in (partial, bias, x, wt, idx, logits, q, scale, idx_map, valid)],
        fill, zero, stream,
    )
    if rc:
        raise RuntimeError(("mapped Top16", rc))
    return logits, wt, idx, q, scale


def policy(mapping):
    from sglang.srt.layers.moe import topk as tk
    # SGLang can present ROCm via the CUDA semantic branch. The padding
    # value depends on whether the remap happens before or after masking.
    if tk._is_cuda:
        return -1, int(tk._is_hip and not tk._skip_hip_pad_mask)
    if tk._is_hip:
        return mapping[0] if mapping else 0, int(not tk._skip_hip_pad_mask)
    raise RuntimeError("requires HIP or HIP with CUDA semantics")


def pvalue(t):
    return None if t is None else t.data_ptr()


def prepare(runner, verify: bool | None = None) -> bool:
    if tables:
        return True
    if fn() is None or route4_gate.op() is None or not route4_gate.cache:
        return False
    from sglang.srt.layers.moe import topk as tk
    from sglang.srt.runtime_context import get_parallel, get_exec
    if tk.routing_simulation_enabled() or torch.cuda.is_current_stream_capturing():
        return False
    cfg = get_exec().moe
    if cfg.ep_dispatch_algorithm not in (None, "static") or cfg.enable_eplb or cfg.ep_num_redundant_experts:
        return False
    if verify is None:
        verify = os.environ.get("HCU_KIMI31_MORI_VERIFY") == "1"
    r = get_parallel().tp_rank
    selected = route4_prepare.modules(runner)
    if not selected:
        return False
    n = 0
    with torch.inference_mode():
        for m in selected:
            i = m.layer_idx
            if i not in route4_gate.cache:
                tables.clear()
                return False
            info = tk.ExpertLocationDispatchInfo.init_new(i)
            host = None
            mapping = None
            if info is not None:
                if info.ep_dispatch_algorithm != "static":
                    tables.clear()
                    return False
                mapping = info.partial_logical_to_rank_dispatch_physical_map
                host = mapping.tolist()
                if sorted(host) != list(range(896)):
                    tables.clear()
                    return False
            elif tk.is_expert_remapping_enabled():
                tables.clear()
                return False
            fill, zero = policy(host)
            im = None if mapping is None else mapping.to(torch.int32).contiguous()
            tables[i] = (pvalue(mapping), im, fill, zero)
            if verify:
                w = m.gate.weight
                b = m.gate.e_score_correction_bias
                gen = torch.Generator(device=w.device).manual_seed(4106 + 37 * r + i)
                for j in range(5):
                    x = torch.randn((3, 7168), device=w.device, dtype=w.dtype, generator=gen)
                    if j == 0:
                        x.zero_()
                    if j == 2:
                        x[1:] = x[0].expand(2, 7168)
                    valid = None if j == 4 else torch.tensor([j], dtype=torch.int32, device=w.device)
                    a = route4_gate.run(x, route4_gate.cache[i][1], b, 4)
                    ids, wt, rec = tk._post_process_topk_ids(a[2], a[1], m.topk.topk_config, a[0], i, valid, info)
                    z = launch(x, route4_gate.cache[i][1], b, 4, im, valid, fill, zero)
                    for k, (orig, candidate) in enumerate(zip((a[0], wt, ids, a[3], a[4]), z)):
                        if orig.dtype != candidate.dtype or not torch.equal(orig, candidate):
                            raise RuntimeError(("mapped mismatch", r, i, j, k, orig.dtype, candidate.dtype))
                    if rec is not None and not torch.equal(rec, z[2]):
                        raise RuntimeError("recorder mismatch")
                    n += 1
    _LOG.info("K31 fused map prepared rank=%d layers=%d verified=%d", r, len(tables), n)
    return True


def around_post_process_topk_ids(
    original,
    topk_ids,
    topk_weights,
    topk_config,
    router_logits,
    layer_id,
    num_token_non_padded=None,
    expert_location_dispatch_info=None,
    padded_rows_masked=False,
):
    s = state.get()
    if s is None:
        return original(
            topk_ids, topk_weights, topk_config, router_logits, layer_id,
            num_token_non_padded, expert_location_dispatch_info, padded_rows_masked,
        )
    info = expert_location_dispatch_info
    remap = None if info is None else pvalue(info.partial_logical_to_rank_dispatch_physical_map)
    if not (
        s[0] is topk_ids and s[1] is topk_weights and s[2] is router_logits and s[3] == layer_id
        and s[4] == pvalue(num_token_non_padded) and s[5] == remap and not topk_config.num_shared_topk_slots
        and not padded_rows_masked and not s[6]
    ):
        raise RuntimeError("router context changed")
    s[6] = True
    trace_used("route_mapped")
    # The downstream caller owns recorder.on_select_experts.
    return topk_ids, topk_weights, topk_ids


def can_route(m, x, mode) -> bool:
    if os.environ.get("HCU_KIMI31_ROUTER8_MAPPED", "1") == "0":
        return False
    if m.layer_idx not in tables or m.layer_idx not in route4_gate.cache or x.shape != (3, 7168) or mode != 4:
        return False
    if fn() is None or route4_gate.op() is None:
        return False
    from sglang.srt.layers.moe import topk as tk
    cfg = m.topk.topk_config
    if (
        cfg.num_shared_topk_slots
        or tk.routing_simulation_enabled()
        or tk.get_global_experts_capturer() is not None
        or tk.get_global_expert_distribution_recorder().get_current_pass_count_buffer() is not None
        or m.topk.enable_waterfill
        or not cfg.use_grouped_topk
        or cfg.top_k != 16
    ):
        return False
    valid, info = m.topk.routing_inputs()
    ptr, _, _, _ = tables[m.layer_idx]
    lookup = None if info is None else info.partial_logical_to_rank_dispatch_physical_map
    if ptr != pvalue(lookup) or (valid is not None and (valid.dtype != torch.int32 or valid.device != x.device or valid.numel() != 1)):
        return False
    return True


def routed(m, x, mode):
    from hcu_sglang.kimi31_mono_front import _routes
    from hcu_sglang.kimi31_fusions import _pending

    valid, info = m.topk.routing_inputs()
    ptr, idx_map, fill, zero = tables[m.layer_idx]
    ptrw, pk = route4_gate.cache[m.layer_idx]
    if m.gate.weight.data_ptr() != ptrw:
        raise RuntimeError("stale mapped router")
    b = m.gate.e_score_correction_bias
    logits, w, idx, q, s = launch(x, pk, b, mode, idx_map, valid, fill, zero)
    trace_used("route_pack")
    ctx = _routes()
    token = ctx.set((logits, b, (w, idx)))
    packet = [idx, w, logits, m.layer_idx, pvalue(valid), ptr, False]
    t2 = state.set(packet)
    try:
        top = m.topk(x, logits, num_token_non_padded=valid, expert_location_dispatch_info=info)
        if not packet[6]:
            raise RuntimeError("unexpected gate path")
    finally:
        state.reset(t2)
        ctx.reset(token)
    if _pending.get() is not None:
        raise RuntimeError("stale quantized input")
    k = _pending.set((m.routed_expert_down_proj, x, (q, s)))
    try:
        value, _ = m.routed_expert_down_proj(x)
        if _pending.get() is not None:
            raise RuntimeError("INT8 down did not consume packet")
    finally:
        _pending.reset(k)
    trace_used("gate3")
    return top, value
