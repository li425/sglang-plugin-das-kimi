"""Router BF16 weight transform. Keep exact FP32 scores, unchanged Top16 and quant."""

import ctypes as c
from functools import lru_cache
import logging
import torch

from hcu_sglang.kimi31_mori._native import resolve_library
from hcu_sglang.kimi31_mori import vector_route

_LOG = logging.getLogger(__name__)
cache = {}


def clear():
    cache.clear()


def pack(w):
    assert w.shape == (896, 7168) and w.is_contiguous() and w.dtype == torch.bfloat16
    return w.view(56, 16, 56, 4, 4, 8).permute(0, 3, 2, 4, 1, 5).contiguous()


@lru_cache(None)
def op():
    path = resolve_library("libgate4.so", "route4_gate.hip")
    if path is None:
        return None
    try:
        fn = c.CDLL(str(path)).score3
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI libgate4.so unavailable at %s: %s", path, exc)
        return None
    fn.restype = c.c_int
    fn.argtypes = [c.c_void_p] * 3 + [c.c_int, c.c_void_p]
    return fn


def run(x, w, bias, mode):
    assert x.shape == (3, 7168) and x.dtype == torch.bfloat16 and x.device == w.device == bias.device
    assert x.is_cuda and all(v.is_contiguous() and v.data_ptr() % 16 == 0 for v in (x, w, bias))
    assert w.shape == (56, 4, 56, 4, 16, 8) and w.dtype == x.dtype
    assert bias.shape == (896,) and bias.dtype == torch.float32
    score_fn = op()
    route_fns = vector_route.lib()
    if score_fn is None or route_fns is None:
        raise RuntimeError("gate4 native libraries unavailable")
    partial = x.new_empty((4, 3, 896), dtype=torch.float32)
    logits = partial.new_empty((3, 896))
    wt = partial.new_empty((3, 16))
    idx = wt.new_empty((3, 16), dtype=torch.int32)
    q = x.new_empty(x.shape, dtype=torch.int8)
    scale = wt.new_empty((3, 1))
    stream = torch.cuda.current_stream().cuda_stream
    if score_fn(x.data_ptr(), w.data_ptr(), partial.data_ptr(), mode, stream):
        raise RuntimeError("gate4 GEMM")
    if route_fns[1](partial.data_ptr(), bias.data_ptr(), x.data_ptr(), 3, wt.data_ptr(), idx.data_ptr(), logits.data_ptr(), q.data_ptr(), scale.data_ptr(), 0, stream):
        raise RuntimeError("gate4 Top16")
    return logits, wt, idx, q, scale
