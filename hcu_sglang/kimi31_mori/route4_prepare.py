"""Prepare packed BF16 router weights for KimiK3MoE layers."""

import logging
import torch

from hcu_sglang.kimi31_mori import route4_gate

_LOG = logging.getLogger(__name__)


def modules(runner):
    from sglang.srt.models.kimi_k3 import KimiK3MoE
    return [z for z in runner.model.modules() if isinstance(z, KimiK3MoE)]


def setup(runner) -> bool:
    if route4_gate.cache:
        return True
    if route4_gate.op() is None:
        _LOG.info("K31 route4 skipped: libgate4.so unavailable")
        return False
    selected = modules(runner)
    if not selected:
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if available <= 2.5 * (2**30):
        _LOG.warning("K31 route4 skipped: insufficient free memory (%d bytes)", available)
        return False
    with torch.inference_mode():
        for z in selected:
            w = z.gate.weight
            if w.device != device or w.shape != (896, 7168) or w.dtype != torch.bfloat16 or not w.is_contiguous():
                route4_gate.clear()
                return False
            q = route4_gate.pack(w)
            route4_gate.cache[z.layer_idx] = (w.data_ptr(), q)
        torch.cuda.synchronize()
    _LOG.info("K31 route4 packed weights prepared layers=%d", len(route4_gate.cache))
    return True
