"""Split a 4-wave LightOp router across four blocks, keeping its sum order."""

import ctypes as ct
from functools import lru_cache
import logging
import torch

from hcu_sglang.kimi31_mori._native import resolve_library

_LOG = logging.getLogger(__name__)


@lru_cache(None)
def lib():
    path = resolve_library("router.so", "vector_router.hip")
    if path is None:
        return None
    try:
        dll = ct.CDLL(str(path))
        first, second = dll.split3, dll.top3
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI router.so unavailable at %s: %s", path, exc)
        return None
    first.restype = second.restype = ct.c_int
    first.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
    second.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 5 + [ct.c_int, ct.c_void_p]
    return first, second


def run(x, w, bias, mode=1):
    m = x.shape[0]
    assert m in (3, 6, 12) and x.shape == (m, 7168) and w.shape == (896, 7168) and bias.shape == (896,)
    assert x.dtype == w.dtype == torch.bfloat16 and bias.dtype == torch.float32
    assert x.is_cuda and all(t.device == x.device and t.is_contiguous() and not t.data_ptr() % 16 for t in (x, w, bias))
    fns = lib()
    if fns is None:
        raise RuntimeError("K31 router library unavailable")
    partial = x.new_empty((4, m, 896), dtype=torch.float32)
    logits = partial.new_empty((m, 896))
    weights = partial.new_empty((m, 16))
    indices = partial.new_empty((m, 16), dtype=torch.int32)
    q = x.new_empty(x.shape, dtype=torch.int8)
    s = partial.new_empty((m, 1))
    first, second = fns
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if first(x.data_ptr(), w.data_ptr(), partial.data_ptr(), m, mode, stream):
        raise RuntimeError("K31 router GEMM failed")
    if second(partial.data_ptr(), bias.data_ptr(), x.data_ptr(), m, weights.data_ptr(), indices.data_ptr(), logits.data_ptr(), q.data_ptr(), s.data_ptr(), 0, stream):
        raise RuntimeError("K31 route + quant failed")
    return logits, weights, indices, q, s
