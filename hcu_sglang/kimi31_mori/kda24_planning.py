"""Standalone KDA trial with automatic eligibility and consistency checks."""

import logging
import os
import torch

from hcu_sglang.kimi31_mori._native import resolve_kda24_scales_path, trace_used
from hcu_sglang.kimi31_mori.kda24_kernels import coupled, library, pack, pack8, wide

_LOG = logging.getLogger(__name__)
cache = {}


def clear():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cache.clear()


def prepare(runner) -> bool:
    if cache:
        return True
    if os.environ.get("HCU_KIMI31_KDA24", "1") == "0":
        return False
    if library() is None:
        _LOG.info("KDA24 skipped: libkda24b.so unavailable")
        return False
    scale_path = resolve_kda24_scales_path()
    if scale_path is None:
        _LOG.info("KDA24 skipped: scale4.npy not found")
        return False
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention
    from sglang.srt.runtime_context import get_parallel
    import torch.distributed as dist
    import numpy as np

    rank = get_parallel()
    local = rank.attn_tp_rank
    if (rank.tp_size, rank.attn_dp_size, rank.attn_tp_size, rank.moe_ep_size) != (16, 4, 4, 16):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    selected = [x for x in runner.model.modules() if isinstance(x, KimiK3DeltaAttention)]
    scale4 = np.load(str(scale_path), allow_pickle=False)
    if scale4.ndim != 3 or scale4.shape[0] != 4 or scale4.shape[2] != 9216:
        _LOG.warning("KDA24 skipped: unexpected scale4 shape %s", scale4.shape)
        return False

    def valid(m):
        return (
            m.use_full_rank_gate and m.head_tp_size == 4 and local == m.head_tp_rank
            and m._bfa_w is not None and m._bfa_f_b_w is not None
            and m._bfa_w.shape == (152, 7168) and m._bfa_f_b_w.shape == (3072, 128)
            and m.fused_qkvg_proj.weight.dtype == torch.bfloat16
            and m.fused_qkvg_proj.weight.shape == (12288, 7168) and m.fused_qkvg_proj.weight.is_contiguous()
            and m._bfa_fa_size == 128 and m._bfa_b_size == 24
            and type(m.fused_qkvg_proj.quant_method).__name__ == "UnquantizedLinearMethod"
            and m.layer_idx < scale4.shape[1] and np.all(scale4[local, m.layer_idx] > 0)
        )

    free, _ = torch.cuda.mem_get_info()
    ok = len(selected) == 69 and len(set(m.layer_idx for m in selected)) == 69 and all(valid(m) for m in selected)
    # 7.09 GiB packed read-only data plus temporary conversion and graph reserve.
    available = min(free, 143 * (2**30) - torch.cuda.memory_reserved())
    all_ok = torch.tensor([int(ok and available >= 9.5 * (2**30))])
    dist.all_reduce(all_ok, group=rank.tp_group.cpu_group)
    if all_ok.item() != 16:
        _LOG.warning("KDA24 skipped: insufficient memory or layout mismatch free=%d avail=%d layers=%d ok=%s", free, available, len(selected), ok)
        return False
    with torch.inference_mode():
        for m in selected:
            w = m.fused_qkvg_proj.weight
            scale = torch.from_numpy(scale4[local, m.layer_idx]).to(w.device)
            q = (w[:9216].float() / scale[:, None]).round().clamp_(-128, 127).to(torch.int8)
            if not torch.equal((q.float() * scale[:, None]).bfloat16(), w[:9216]):
                clear()
                raise RuntimeError(("cannot recover exact QKV", m.layer_idx))
            cache[m.layer_idx] = (w.data_ptr(), pack8(q), pack(w[9216:]), scale)
            del q
        torch.cuda.synchronize()
    _LOG.info("KDA24 exact packed weights layers=%d free=%d", len(cache), torch.cuda.mem_get_info()[0])
    return True


def trial(m, x, mode=7):
    if os.environ.get("K31_MORI_PLUGIN") != "1" or os.environ.get("HCU_KIMI31_KDA24", "1") == "0":
        return None
    from sglang.srt.runtime_context import get_exec
    if (
        m.layer_idx not in cache or x.shape != (12, 7168) or not x.is_contiguous() or x.dtype != torch.bfloat16
        or not x.is_cuda or torch.are_deterministic_algorithms_enabled()
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return None
    ptr, q, g, scale = cache[m.layer_idx]
    if m.fused_qkvg_proj.weight.data_ptr() != ptr:
        raise RuntimeError("KDA24 stale cached weights")
    if mode == "coupled":
        y, beta, forget = coupled(x, q, g, scale, m._bfa_w, m._bfa_f_b_w)
    else:
        from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm as gemm
        y = wide(x, q, g, scale, mode)
        tail = gemm(x, m._bfa_w)
        beta = tail[:, 128:]
        forget = gemm(tail[:, :128], m._bfa_f_b_w)
    trace_used("kda24")
    return y[:, :9216], beta, forget, y[:, 9216:]
