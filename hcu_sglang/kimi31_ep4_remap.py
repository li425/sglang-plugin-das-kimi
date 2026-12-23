"""Graph-safe HCU expert-ID remapping for the Kimi K3.1 EP4 decode shapes."""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from contextvars import ContextVar
import logging
import os
from pathlib import Path

import torch


_LOG = logging.getLogger(__name__)
_LOGGED = set()
_WIDTH = {torch.int32: 32, torch.int64: 64}


@lru_cache(maxsize=None)
def _native(device, extended=False):
    directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not directory:
        return None
    if torch.version.hip is None:
        return None
    properties = torch.cuda.get_device_properties(device)
    if properties.gcnArchName.split(":", 1)[0] != "gfx938" or properties.multi_processor_count != 64:
        return None
    try:
        name = "libep4_decode.so" if extended else "libremap896.so"
        native = CDLL(str(Path(directory) / name)).ep4_remap_896
    except (OSError, AttributeError) as error:
        _LOG.warning("Kimi31 EP4 fused remap provider unavailable %s", error)
        return None
    native.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_int, c_void_p, c_int, c_void_p]
    native.restype = c_int
    return native


@lru_cache(maxsize=1)
def front_context():
    return ContextVar("kimi31_ep4_remap_prepare", default=None)


@lru_cache(maxsize=None)
def _front_kernel(device):
    try:
        lib = CDLL(str(Path(os.environ["HCU_KIMI31_EP4_NATIVE_DIR"]) / "libremap_prepare.so"))
        fn = lib.remap_prepare_t6
        fn.argtypes = [c_void_p] * 9 + [c_int, c_void_p]
        fn.restype = c_int
        return fn
    except (AttributeError, OSError) as exc:
        _LOG.warning("Kimi31 remap+prepare unavailable %s", exc)
        return None


def _prepare(ids, mapping):
    pending = front_context().get()
    if pending is None or pending[1] is not None:
        return None
    x = pending[0]
    rows = ids.shape[0]
    if (rows != 24 or ids.dtype != torch.int32 or x.shape != (rows, 3584)
            or x.device != ids.device or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.data_ptr() % 4 or torch.are_deterministic_algorithms_enabled()):
        return None
    native = _front_kernel(ids.device)
    if native is None:
        return None
    capacity = rows * 16 + 3376
    local = torch.empty_like(ids)
    aq = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    sorted_ids, experts, padded = (
        torch.empty(n, device=x.device, dtype=torch.int32) for n in (capacity, capacity // 16, 1)
    )
    stream = torch.cuda.current_stream(x.device).cuda_stream
    status = native(x.data_ptr(), ids.data_ptr(), mapping.data_ptr(), local.data_ptr(),
                    aq.data_ptr(), scale.data_ptr(), sorted_ids.data_ptr(), experts.data_ptr(),
                    padded.data_ptr(), rows, stream)
    if status:
        raise RuntimeError(f"Kimi31 EP4 remap+prepare failed with HIP status {status}")
    pending[1] = (local, stream, aq, scale, sorted_ids, experts, padded)
    return local


def prepared(x, ids, stream):
    pending = front_context().get()
    if pending is None or pending[0] is not x or pending[1] is None:
        return None
    local, producer, *values = pending[1]
    if local is not ids or producer != stream:
        return None
    pending[1] = None
    key = ("remap_prepare", x.shape[0])
    if key not in _LOGGED:
        _LOG.info("Kimi31 EP4 remap896 + align + quantize hit M%d", x.shape[0])
        _LOGGED.add(key)
    return values


def run(ids, mapping, counts=None, max_len=0, source="probe"):
    if (
        torch.compiler.is_compiling()
        or ids.ndim != 2 or ids.shape[1] != 16
        or (ids.shape[0] not in (24, 48) and not (32 <= ids.shape[0] <= 1024 and ids.shape[0] % 32 == 0 or 72 <= ids.shape[0] <= 768 and ids.shape[0] % 24 == 0))
        or ids.dtype not in _WIDTH
        or not ids.is_contiguous()
        or not ids.is_cuda
        or mapping.shape != (896,)
        or mapping.dtype != torch.int32
        or mapping.device != ids.device
        or not mapping.is_contiguous()
    ):
        return None
    row_count = ids.shape[0]
    count_ptr = None
    count_bits = 0
    if counts is not None and max_len > 0 and row_count == counts.shape[0] * max_len:
        # A mismatch in row geometry ordinarily disables the pad mask.
        # Preserve the installed mask path when its geometry is valid but foreign to this kernel.
        if (
            counts.shape != (4,)
            or max_len != row_count // 4
            or counts.device != ids.device
            or counts.dtype not in _WIDTH
            or not counts.is_contiguous()
        ):
            return None
        count_ptr = counts.data_ptr()
        count_bits = _WIDTH[counts.dtype]
    native = _native(ids.device, row_count > 64)
    if native is None:
        return None

    if counts is None and source in ("hcu", "upstream"):
        prepared_ids = _prepare(ids, mapping)
        if prepared_ids is not None:
            return prepared_ids
    output = torch.empty(ids.shape, device=ids.device, dtype=torch.int32)
    status = native(ids.data_ptr(), _WIDTH[ids.dtype], mapping.data_ptr(),
                    count_ptr, count_bits, output.data_ptr(), row_count,
                    torch.cuda.current_stream(ids.device).cuda_stream)
    if status == 1 and row_count in (24, 48):
        return None
    if status:
        raise RuntimeError(f"Kimi31 EP4 fused remap launch failed with HIP status {status}")
    key = source, row_count, ids.dtype, count_bits
    if key not in _LOGGED:
        _LOG.info("Kimi31 EP4 fused remap896 hit source=%s rows=%d ids=%s DP_count_bits=%d", *key)
        _LOGGED.add(key)
    return output
