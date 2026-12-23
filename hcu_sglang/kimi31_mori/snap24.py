"""Specialized H24 T6 KDA snapshot verify kernel wrapper."""

import ctypes as ct
from functools import lru_cache
import logging
import statistics
import torch

from hcu_sglang.kimi31_mori._native import resolve_library, trace_used

_LOG = logging.getLogger(__name__)


@lru_cache(None)
def load():
    from hcu_sglang.kimi31_kda_snapshot import Params
    path = resolve_library("libsnap24b.so", "snap24_verify24b.hip")
    if path is None:
        return None
    try:
        so = ct.CDLL(str(path))
        so.h24_params_size.restype = ct.c_size_t
        if so.h24_params_size() != ct.sizeof(Params):
            raise RuntimeError("K31 snap24 parameter ABI mismatch")
        f = so.h24_launch_t6
    except (OSError, AttributeError) as exc:
        _LOG.warning("K31 MORI libsnap24b.so unavailable at %s: %s", path, exc)
        return None
    f.argtypes = [ct.POINTER(Params), ct.c_int, ct.c_int, ct.c_bool, ct.c_void_p]
    f.restype = ct.c_int
    return f


def try_run(
    x, weights, conv, cache_indices, window, window_indices, a, b, log, dt, state,
    snapshots, scale, *, rawv=None, rawk=None, decay=None, beta=None, ring_indices=None,
    bv=4,
):
    if (
        snapshots is None or rawv is not None or rawk is not None or decay is not None
        or beta is not None or ring_indices is not None
        or x.shape != (12, 9216) or x.stride() != (12288, 1) or a.stride() != (3072, 1)
        or b.stride() != (152, 1) or window.shape[1:] != (6, 3, 9216)
        or tuple(window.stride()[1:]) != (27648, 9216, 1) or snapshots.shape[1:] != (6, 24, 128, 128)
        or snapshots.stride()[1:] != (393216, 16384, 128, 1) or conv.stride()[1:] != (9216, 1)
        or cache_indices.shape != (2,) or window_indices.shape != (2,) or bv != 4
    ):
        return None
    fn = load()
    if fn is None:
        return None
    assert weights.shape == (9216, 4) and a.shape == (12, 3072) and b.shape == (12, 24)
    assert conv.shape[1:] == (3, 9216) and state.shape[1:] == (24, 128, 128) and state.stride()[1:] == (16384, 128, 1)
    assert log.numel() == 24 and dt.numel() == 3072 and all(t.dtype == torch.float32 and t.is_contiguous() for t in (weights, log, dt))
    assert all(t.dtype == torch.bfloat16 and t.device == x.device for t in (x, conv, window, a, b, state, snapshots))
    assert all(t.device == x.device for t in (weights, log, dt, cache_indices, window_indices)) and x.is_cuda
    assert all(t.dtype == torch.int32 and t.is_contiguous() for t in (cache_indices, window_indices))
    assert all(t.data_ptr() % 16 == 0 for t in (x, weights, conv, window, a, state, snapshots))
    from hcu_sglang.kimi31_kda_snapshot import Params
    y = x.new_empty(1, 12, 24, 128)
    ptrs = [x, weights, conv, cache_indices, window, None, window_indices, a, b, log, dt, state, None, None, None, None, snapshots, y]
    strides = [12288, conv.stride(0), 9216, window.stride(0), 27648, 9216, 3072, 152, state.stride(0), 0, 0, 0, 0, snapshots.stride(0), 393216]
    p = Params(*[None if t is None else t.data_ptr() for t in ptrs], *strides, scale, -5.0, 1.0, 20.0, 24, 0)
    status = fn(ct.byref(p), 2, 4, True, torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError("KDA specialized snapshot error")
    trace_used("snap24")
    return y


def verify():
    from hcu_sglang import kimi31_kda_snapshot as reference
    from sglang.srt.runtime_context import get_parallel
    r = get_parallel().tp_rank
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=dev).manual_seed(69213 + r)

    def rnd(*size, dtype=torch.bfloat16):
        return torch.randn(size, dtype=dtype, generator=gen, device=dev)

    with torch.inference_mode():
        log = rnd(24, dtype=torch.float)
        dt = rnd(24 * 128, dtype=torch.float)
        w = rnd(9216, 4, dtype=torch.float)
        conv = rnd(5, 3, 9216)
        state = rnd(5, 24, 128, 128)
        window = rnd(4, 6, 3, 9216)
        win = window.clone()
        snaps = rnd(4, 6, 24, 128, 128)
        scratch = snaps.clone()
        for j in range(16):
            x = rnd(12, 12288)[:, :9216]
            a = rnd(12, 3072)
            b = rnd(12, 152)[:, 128:]
            if j == 0:
                x.zero_()
            if j == 1:
                x[:, :32] *= 32.0
            if j == 2:
                a *= 10.0
            idx = torch.tensor([4 if j % 3 else -1, 0 if j % 7 else -1], dtype=torch.int32, device=dev)
            it = torch.tensor([2, 3] if j % 2 else [3, 1], dtype=torch.int32, device=dev)
            base = reference.run(x, w, conv, idx, window, it, a, b, log, dt, state, snaps, 128**-0.5)
            test = try_run(x, w, conv, idx, win, it, a, b, log, dt, state, scratch, 128**-0.5)
            assert test is not None
            for actual, expect in ((test, base), (win, window), (scratch, snaps)):
                if not torch.equal(actual, expect):
                    raise RuntimeError(("H24 snapshot differs", r, j, tuple(expect.shape), int((expect != actual).sum())))
        values = []
        for j in range(20):
            a0 = torch.cuda.Event(enable_timing=True)
            b0 = torch.cuda.Event(enable_timing=True)
            a0.record()
            for _ in range(8):
                try_run(x, w, conv, idx, win, it, a, b, log, dt, state, scratch, 128**-0.5)
            b0.record()
            b0.synchronize()
            if j >= 4:
                values.append(a0.elapsed_time(b0) * 125)
    _LOG.info("K31 exact T6 snapshots verified rank=%d median_us=%.2f", r, statistics.median(values))
