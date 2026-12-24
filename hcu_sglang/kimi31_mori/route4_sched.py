"""Overlap TP4 gather/scatter with independent compute, keeping collective order."""

import os
import torch

from hcu_sglang.kimi31_mori._native import is_warming, trace_used
from hcu_sglang.kimi31_mori import route4_gate, router8_mapped, vector_route


def enable(x, m):
    if (
        not m._ep_a2a or not m._shared_experts_tp_comm or not m._sbo_shared_overlap or m.alt_stream is None
        or m.shared_experts is None or not m.use_latent_moe or m._use_mega_moe or m._ep_front_eligible
        or not getattr(m.experts.quant_method, "k31_mori", False)
        or x.shape != (3, 7168) or not x.is_cuda or x.dtype != torch.bfloat16
        or m._shared_experts_tp_group.world_size != 4
    ):
        return False
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    return is_warming() or get_is_capture_mode() or torch.cuda.is_current_stream_capturing()


def front_ok(x, m):
    if os.environ.get("K31_MORI_PLUGIN") != "1" or os.environ.get("HCU_KIMI31_ROUTE4", "1") == "0":
        return False
    from sglang.srt.runtime_context import get_exec
    from hcu_sglang.kimi31_dspark import _router_lightop_decode
    from hcu_sglang.kimi31_decode_lightop import _active
    if not enable(x, m) or not _router_lightop_decode.get() or not _active.get():
        return False
    if (
        get_exec().deterministic.enable_deterministic_inference
        or torch.are_deterministic_algorithms_enabled()
        or not x.is_contiguous() or x.data_ptr() % 16
    ):
        return False
    from hcu_sglang.kimi31_fusions import prequantized
    w = m.gate.weight
    b = m.gate.e_score_correction_bias
    p = m.routed_expert_down_proj
    if not (
        b is not None and w.shape == (896, 7168) and w.dtype == x.dtype and b.shape == (896,) and b.dtype == torch.float32
        and b.is_contiguous() and w.is_contiguous() and w.device == b.device == x.device
        and w.data_ptr() % 16 == b.data_ptr() % 16 == 0 and prequantized(p)
        and p.quant_method.w8a8_strategy == 3 and p.bias is None and p.weight.shape == (3584, 7168)
    ):
        return False
    has_packed = m.layer_idx in route4_gate.cache and route4_gate.op() is not None and vector_route.lib() is not None
    has_vector = vector_route.lib() is not None
    return has_packed or has_vector


def routed(m, x, mode):
    if router8_mapped.can_route(m, x, mode):
        return router8_mapped.routed(m, x, mode)
    from hcu_sglang.kimi31_mono_front import _routes
    from hcu_sglang.kimi31_fusions import _pending

    bias = m.gate.e_score_correction_bias
    if m.layer_idx in route4_gate.cache and route4_gate.op() is not None:
        ptr, pk = route4_gate.cache[m.layer_idx]
        if m.gate.weight.data_ptr() != ptr:
            raise RuntimeError("stale router weight")
        logits, w, idx, q, s = route4_gate.run(x, pk, bias, mode)
        trace_used("route_pack")
    else:
        logits, w, idx, q, s = vector_route.run(x, m.gate.weight, bias, 6)
    ctx = _routes()
    token = ctx.set((logits, bias, (w, idx)))
    try:
        top = m.topk(x, logits)
    finally:
        ctx.reset(token)
    # Invoke the normal topk object so graph padding and expert instrumentation remain intact.
    if _pending.get() is not None:
        raise RuntimeError("previous prequantized input not consumed")
    key = _pending.set((m.routed_expert_down_proj, x, (q, s)))
    try:
        value, _ = m.routed_expert_down_proj(x)
        if _pending.get() is not None:
            raise RuntimeError("INT8 down projection did not consume router input")
    finally:
        _pending.reset(key)
    trace_used("gate3")
    return top, value


def run(m, x, prefix_sum, start_early, end_early, mode):
    from sglang.srt.models.kimi_k3 import _add3
    current = torch.cuda.current_stream()
    side = m.alt_stream
    if start_early:
        side.wait_stream(current)
        x.record_stream(side)
        with torch.cuda.stream(side):
            gathered = m._gather_shared_expert_inputs(x)
            ready = side.record_event()
            shared = m.shared_experts(gathered)
            computed = side.record_event()
        if torch.cuda.is_current_stream_capturing():
            trace_used("async_ag")
    else:
        gathered = m._gather_shared_expert_inputs(x)
        gathered.record_stream(side)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            shared = m.shared_experts(gathered)
            computed = side.record_event()
    top, reduced = routed(m, x, mode)
    if start_early:
        # No inter-node collective runs concurrently with a TP4 collective.
        current.wait_event(ready)
    y = m.experts(reduced, top)
    if end_early:
        side.wait_stream(current)
        with torch.cuda.stream(side):
            partial = m._reduce_scatter_shared_experts(shared, x)
            finished = side.record_event()
        z, _ = m.routed_expert_up_proj(m._reduce_latent(y))
        current.wait_event(finished)
        partial.record_stream(current)
        trace_used("async_rs")
    else:
        z, _ = m.routed_expert_up_proj(m._reduce_latent(y))
        current.wait_event(computed)
        shared.record_stream(current)
        partial = m._reduce_scatter_shared_experts(shared, x)
    trace_used("overlap_shared")
    return _add3(z, partial, prefix_sum)


def around_forward_unfused(original, self, hidden_states, *, prefix_sum, valid_token_count=None):
    if front_ok(hidden_states, self):
        return run(self, hidden_states, prefix_sum, False, True, 4)
    return original(self, hidden_states, prefix_sum=prefix_sum, valid_token_count=valid_token_count)
