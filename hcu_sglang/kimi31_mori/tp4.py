"""Graph-only Kimi T6 verify on an existing single-host TP4 group.
Always use AITER copy-in. Input-output aliasing must be handled before
calling AITER, which requires disjoint source and destination buffers.
"""

import os
import torch

from hcu_sglang.kimi31_mori._native import is_warming, trace_used


def suitable(group, x, y, rs):
    if group.world_size != 4 or x.ndim != 2 or y.ndim != 2 or x.dtype != torch.bfloat16 or x.dtype != y.dtype:
        return None
    if x.shape != ((12, 7168) if rs else (3, 7168)) or y.shape != ((3, 7168) if rs else (12, 7168)):
        return None
    if not x.is_contiguous() or not y.is_contiguous() or x.device != y.device or x.data_ptr() % 16 or y.data_ptr() % 16 or not x.is_cuda:
        return None
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    if not (is_warming() or get_is_capture_mode() or torch.cuda.is_current_stream_capturing()):
        return None
    p = get_parallel()
    if group is not p.attn_tp_group or (p.tp_size, p.attn_tp_size, p.attn_dp_size, p.moe_ep_size) != (16, 4, 4, 16):
        return None
    if p.tp_rank % 4 != group.rank_in_group:
        return None
    ca = getattr(group, "ca_comm", None)
    if ca is None or ca.disabled or getattr(ca, "transport", None) != "ipc":
        return None
    if x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr():
        return None
    return ca


def gather(group, y, x):
    ca = suitable(group, x, y, False)
    if ca is None or not callable(getattr(ca, "should_custom_ag", None)) or not ca.should_custom_ag(x):
        return False
    ca.all_gather_unreg(x.view(-1), out=y.view(-1))
    trace_used("ag4")
    return True


def scatter(group, y, x):
    ca = suitable(group, x, y, True)
    if ca is None or not callable(getattr(ca, "should_custom_rs", None)) or not ca.should_custom_rs(x):
        return False
    ca.reduce_scatter(x, y, registered=False)
    trace_used("rs4")
    return True


def around_reduce_scatter_tensor(original, self, output, input):
    if os.environ.get("K31_MORI_PLUGIN") == "1" and os.environ.get("HCU_KIMI31_MORI_TP4", "1") != "0":
        from sglang.srt.environ import envs
        if not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get() and scatter(self, output, input):
            return
    return original(self, output, input)


def around_all_gather_into_tensor(original, self, output, input):
    if os.environ.get("K31_MORI_PLUGIN") == "1" and os.environ.get("HCU_KIMI31_MORI_TP4", "1") != "0":
        if gather(self, output, input):
            return
    return original(self, output, input)
