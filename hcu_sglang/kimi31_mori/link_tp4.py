"""Use a TP4 sum before the read-only FFN bank read.
The shared path takes the complete result and the routed path takes a view.
"""

from contextvars import ContextVar
import os
import torch

from hcu_sglang.kimi31_mori._native import is_warming, trace_used

state = ContextVar("k31_tp4_ar", default=None)


def attempt(h, res, fb, norm, scatter_res, read, update):
    if h.shape != (12, 7168) or not h.is_cuda or not h.is_contiguous() or h.dtype != torch.bfloat16 or not fb.forward_mode.is_target_verify():
        return None
    if res is not None and (not scatter_res or res.shape != h.shape or res.dtype != h.dtype or not res.is_contiguous()):
        return None
    if not getattr(update, "is_plain_add", False) or type(read).__name__ != "_FfnReadout":
        return None
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    if not (is_warming() or get_is_capture_mode() or torch.cuda.is_current_stream_capturing()):
        return None
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get() or torch.are_deterministic_algorithms_enabled():
        return None
    p = get_parallel()
    g = p.attn_tp_group
    if not (
        p.shared_experts_tp_group is g
        and (p.tp_size, p.attn_dp_size, p.attn_tp_size, p.moe_ep_size) == (16, 4, 4, 16)
        and g.rank_in_group == p.tp_rank % 4
        and g.world_size == 4
    ):
        return None
    ca = getattr(g, "ca_comm", None)
    if not ca or ca.disabled or getattr(ca, "transport", None) != "ipc" or not ca.should_custom_ar(h):
        return None
    bank = read.state.bank.require()
    if read.state.reads_slices or bank.written_on_slice or bank.block_residual.shape[0] != 12:
        return None
    # The FFN read never snapshots. The replicated prefix and all bank rows
    # were last written by the attention read with a complete TP batch.
    if state.get() is not None:
        raise RuntimeError("dangling TP4 read")
    ar = ca.all_reduce(h, registered_input=False)
    x, prefix = read.update_and_read(update, ar, res, norm)
    i = 3 * p.attn_tp_rank
    local = x.narrow(0, i, 3)
    state.set((local, x))
    trace_used("ar4")
    return local, prefix.narrow(0, i, 3)


def take(x):
    it = state.get()
    if it is None:
        return None
    state.set(None)
    if x.data_ptr() != it[0].data_ptr() or x.shape != it[0].shape or x.stride() != it[0].stride():
        raise RuntimeError("different TP4 read")
    trace_used("reuse4")
    return it[1]


def around_attn_tp_reduce_scatter_update_read(
    original,
    hidden_states,
    residual,
    forward_batch,
    norm,
    *,
    cache=None,
    scatters_residual,
    read_fusions=(),
    read_fusion_indices=(),
    read=None,
    update=None,
    quant_format="",
):
    from sglang.srt.layers.layer_boundary import prepare as lb_prepare
    if read is None:
        read = lb_prepare.NORM_READOUT
    if update is None:
        update = lb_prepare.PLAIN_ADD
    if os.environ.get("K31_MORI_PLUGIN") != "1" or os.environ.get("HCU_KIMI31_MORI_TP4", "1") == "0":
        return original(
            hidden_states, residual, forward_batch, norm,
            cache=cache, scatters_residual=scatters_residual,
            read_fusions=read_fusions, read_fusion_indices=read_fusion_indices,
            read=read, update=update, quant_format=quant_format,
        )
    lb_prepare._no_quantized_read(quant_format, "_attn_tp_reduce_scatter_update_read")
    if read_fusions:
        result = lb_prepare._run_read_fusions(
            read_fusions, hidden_states, residual, forward_batch, norm,
            read=read, read_fusion_indices=read_fusion_indices, update=update,
        )
        if result is not None:
            return result
    k31 = attempt(hidden_states, residual, forward_batch, norm, scatters_residual, read, update)
    if k31 is not None:
        return k31
    return original(
        hidden_states, residual, forward_batch, norm,
        cache=cache, scatters_residual=scatters_residual,
        read_fusions=(), read_fusion_indices=(),
        read=read, update=update, quant_format=quant_format,
    )


def around_gather_shared_expert_inputs(original, self, hidden_states):
    if os.environ.get("K31_MORI_PLUGIN") == "1" and os.environ.get("HCU_KIMI31_MORI_TP4", "1") != "0":
        cached = take(hidden_states)
        if cached is not None:
            return cached
    return original(self, hidden_states)
