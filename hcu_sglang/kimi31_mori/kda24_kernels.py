"""TP4/H24 local KDA projection kernels."""

import ctypes as ct
import functools
import logging
import torch

from hcu_sglang.kimi31_mori._native import resolve_library

_LOG = logging.getLogger(__name__)


@functools.lru_cache(None)
def library():
    path = resolve_library("libkda24b.so", "kda24.hip")
    if path is None:
        return None
    try:
        lib = ct.CDLL(str(path))
        for name, cnt in (("ep16_kda_q8", 11), ("ep16_kda_merged", 9), ("ep16_wide", 7)):
            f = getattr(lib, name)
            f.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * cnt
            f.restype = ct.c_int
        f = lib.ep16_kda_out
        f.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 6 + [ct.c_float, ct.c_void_p]
        f.restype = ct.c_int
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI libkda24b.so unavailable at %s: %s", path, exc)
        return None
    return lib


def pack(x):
    n, k = x.shape
    return x.view(n // 16, 16, k // 256, 8, 4, 8).permute(2, 0, 3, 4, 1, 5).contiguous()


def pack8(q):
    assert q.dtype == torch.int8 and q.shape == (9216, 7168) and q.is_contiguous()
    return pack(q).view(2, 14, 576, 2, 4, 4, 16, 8).permute(0, 2, 1, 4, 5, 6, 3, 7).contiguous().bitwise_xor_(-128)


def check(x, q, g, scale):
    assert x.is_cuda and x.shape == (12, 7168) and x.dtype == torch.bfloat16
    assert g.shape == (28, 192, 8, 4, 16, 8) and g.dtype == x.dtype
    assert q.shape == (2, 576, 14, 4, 4, 16, 2, 8) and q.dtype == torch.int8
    assert scale.dtype == torch.float32 and scale.shape == (9216,)
    assert all(v.device == x.device and v.is_contiguous() and v.data_ptr() % 16 == 0 for v in (x, q, g, scale))


def wide(x, q, g, scale, mode=1):
    check(x, q, g, scale)
    assert mode in (1, 2, 4, 7)
    lib = library()
    if lib is None:
        raise RuntimeError("KDA24 native library unavailable")
    buf = x.new_empty((16, 7168))
    y = x.new_empty((12, 12288))
    rc = lib.ep16_wide(
        12, mode, x.data_ptr(), g.data_ptr(), q.data_ptr(), scale.data_ptr(),
        y.data_ptr(), buf.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(("ep16_wide", rc))
    return y


def coupled(x, q, g, scale, w, fb):
    check(x, q, g, scale)
    assert w.shape == (152, 7168) and fb.shape == (3072, 128)
    assert all(t.dtype == x.dtype and t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (w, fb))
    lib = library()
    if lib is None:
        raise RuntimeError("KDA24 native library unavailable")
    y = x.new_empty((12, 12288))
    bfa = x.new_empty((12, 152))
    forget = x.new_empty((12, 3072))
    scratch = x.new_empty((16, 7168))
    rc = lib.ep16_kda_q8(
        12, 0, x.data_ptr(), g.data_ptr(), q.data_ptr(), scale.data_ptr(), w.data_ptr(),
        fb.data_ptr(), y.data_ptr(), bfa.data_ptr(), forget.data_ptr(), scratch.data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(("ep16_kda_q8", rc))
    return y, bfa[:, 128:], forget
