import ctypes as ct
from functools import lru_cache
import torch

from hcu_sglang.kimi31_mori._native import resolve_library


@lru_cache(None)
def kernel():
    path = resolve_library("situ_rows_v2.so", "situ_rows_v2.hip")
    if path is None:
        raise RuntimeError("K31 MORI situ_rows_v2.so unavailable")
    lib = ct.CDLL(str(path))
    fn = lib.situ_rows56
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def compact(x, counts, stripes=4):
    e, c, h = x.shape
    assert (e, h) == (56, 6144) and c == 256
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
    assert counts.device == x.device and counts.dtype == torch.int32 and counts.is_contiguous() and counts.shape == (56,)
    assert stripes in (1, 2, 4, 8, 16, 32, 64, 256)
    q = x.new_empty((e, c, 3072), dtype=torch.int8)
    scale = x.new_empty((e, c, 1), dtype=torch.float32)
    if kernel()(
        x.data_ptr(), counts.data_ptr(), q.data_ptr(), scale.data_ptr(),
        stripes, torch.cuda.current_stream(x.device).cuda_stream,
    ):
        raise RuntimeError("E56 SiTU kernel launch failed")
    return q, scale
