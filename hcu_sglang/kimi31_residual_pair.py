import ctypes as ct
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch


class _Params(ct.Structure):
    _fields_ = (
        [(name, ct.c_void_p) for name in "p bank cw ow out add write sc".split()]
        + [(name, ct.c_float) for name in ("eps", "oeps")]
        + [(name, ct.c_int) for name in "ps b0 b1 os aa ws".split()]
        + [("wide", ct.c_bool)]
    )


@lru_cache(maxsize=1)
def _load():
    root = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not root:
        return None
    try:
        lib = ct.CDLL(str(Path(root) / "libkda_residual.so"))
        fn = lib.attn_res
    except (OSError, AttributeError) as exc:
        logging.getLogger(__name__).warning("Attention residual provider unavailable %s", exc)
        return None
    fn.argtypes = [ct.POINTER(_Params), ct.c_int, ct.c_int, ct.c_bool, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def available():
    return _load() is not None


def residual(p, bank, cw, ow, out, n, se, oe, *, addend=None, prefix_out=None, write_prefix=False):
    scores = torch.empty((len(p), n + 1), device=p.device, dtype=torch.float32)
    params = _Params(
        *[t.data_ptr() if t is not None else None for t in (
            p, bank, cw, ow, out, addend, prefix_out, scores,
        )],
        se, oe, p.stride(0), bank.stride(0), bank.stride(1), out.stride(0),
        0 if addend is None else addend.stride(0),
        0 if prefix_out is None else prefix_out.stride(0),
        ow.dtype == torch.float32,
    )
    with torch.cuda.device(p.device):
        code = _load()(ct.byref(params), len(p), n, write_prefix, 0,
                       torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"Attention residual HIP status {code}")
