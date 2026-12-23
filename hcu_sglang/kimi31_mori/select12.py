"""Exact Top2048 with a sampled proposal and bounded multi-CTA compaction."""

import ctypes as ct
from functools import lru_cache
import logging
import torch

from hcu_sglang.kimi31_mori._native import CSRC_DIR, resolve_library

_LOG = logging.getLogger(__name__)


@lru_cache(None)
def op():
    path = resolve_library("libcompact12.so", "select12_compact.hip", include_dirs=(CSRC_DIR,))
    if path is None:
        return None
    try:
        f = ct.CDLL(str(path)).top12
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI libcompact12.so unavailable at %s: %s", path, exc)
        return None
    f.restype = ct.c_int
    f.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 6 + [ct.c_void_p]
    return f


def valid(x, lens, pages, cu):
    return (
        cu is not None and x.is_cuda and x.dtype == torch.float32 and x.ndim == 2 and x.shape[0] == 12
        and 126976 <= x.shape[1] <= 139264 and x.stride(1) == 1 and x.shape[1] <= x.stride(0) < (1 << 25)
        and lens.shape == (12,) and lens.is_contiguous() and pages.ndim == 2 and pages.shape[0] in (2, 12)
        and pages.stride(1) == 1 and 0 < pages.shape[1] <= pages.stride(0) < (1 << 25)
        and cu.shape == (pages.size(0) + 1,) and cu.is_contiguous()
        and all(v.device == x.device and v.dtype == torch.int32 for v in (lens, pages, cu))
    )


def run(x, lens, pages, cu, mode=4, stats=None):
    assert valid(x, lens, pages, cu)
    assert mode in range(2, 8)
    fn = op()
    if fn is None:
        raise RuntimeError("DSA compact12 native library unavailable")
    y = lens.new_empty((12, 2048))
    scratch = lens.new_empty((12, 8195))
    if stats is not None:
        assert stats.shape == (12, 4) and stats.device == x.device and stats.dtype == torch.int32 and stats.is_contiguous()
    rc = fn(
        x.data_ptr(), lens.data_ptr(), pages.data_ptr(), cu.data_ptr(), y.data_ptr(), scratch.data_ptr(),
        stats.data_ptr() if stats is not None else None, x.stride(0), x.size(1), pages.stride(0), pages.size(1),
        pages.size(0), mode, torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(("DSA compact12", rc))
    return y
