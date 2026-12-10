"""Graph-safe HCU expert-ID remapping for the Kimi K3.1 EP4 decode shapes."""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
import logging
import os
from pathlib import Path

import torch


_LOG = logging.getLogger(__name__)
_LOGGED = set()
_WIDTH = {torch.int32: 32, torch.int64: 64}


@lru_cache(maxsize=None)
def _native(device):
    directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not directory:
        return None
    if torch.version.hip is None:
        return None
    properties = torch.cuda.get_device_properties(device)
    if properties.gcnArchName.split(":", 1)[0] != "gfx938" or properties.multi_processor_count != 64:
        return None
    try:
        native = CDLL(str(Path(directory) / "libremap896.so")).ep4_remap_896
    except (OSError, AttributeError) as error:
        _LOG.warning("Kimi31 EP4 fused remap provider unavailable %s", error)
        return None
    native.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_int, c_void_p, c_int, c_void_p]
    native.restype = c_int
    return native


def run(ids, mapping, counts=None, max_len=0, source="probe"):
    if (
        torch.compiler.is_compiling()
        or ids.shape not in ((32, 16), (64, 16))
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
    native = _native(ids.device)
    if native is None:
        return None

    output = torch.empty(ids.shape, device=ids.device, dtype=torch.int32)
    status = native(ids.data_ptr(), _WIDTH[ids.dtype], mapping.data_ptr(),
                    count_ptr, count_bits, output.data_ptr(), row_count,
                    torch.cuda.current_stream(ids.device).cuda_stream)
    if status:
        raise RuntimeError(f"Kimi31 EP4 fused remap launch failed with HIP status {status}")
    key = source, row_count, ids.dtype, count_bits
    if key not in _LOGGED:
        _LOG.info("Kimi31 EP4 fused remap896 hit source=%s rows=%d ids=%s DP_count_bits=%d", *key)
        _LOGGED.add(key)
    return output
