import os
from contextvars import ContextVar
import logging
from pathlib import Path
import ctypes as ct
from functools import cache
import torch

scope = ContextVar("kimi31_paired_mqa", default=False)


def _resolve_pair_path():
    for env_name in ("HCU_KIMI31_EP4_NATIVE_DIR", "HCU_KIMI31_MORI_NATIVE_DIR"):
        root = os.environ.get(env_name)
        if root:
            candidate = Path(root) / "dsa_pair.so"
            if candidate.is_file():
                return candidate
    if os.environ.get("K31_MORI_PLUGIN") == "1":
        from hcu_sglang.kimi31_mori._native import resolve_ep4_library
        return resolve_ep4_library("dsa_pair.so", "dsa_pair.hip")
    root = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    return Path(root) / "dsa_pair.so" if root else None


@cache
def native(rows):
    path = _resolve_pair_path()
    if path is None:
        return None
    try:
        fn = ct.CDLL(str(path)).score
    except (OSError, AttributeError) as exc:
        logging.getLogger(__name__).warning(
            "Kimi31 MQA pair unavailable at %s, retaining DeepGEMM: %s", path, exc
        )
        return None
    fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4 + [ct.c_void_p]
    fn.restype = ct.c_int
    logging.getLogger(__name__).info("Kimi31 MQA pair selected H32 T6 rows=%d", rows)
    return fn


def run(q, cache, weights, lens, table, width):
    rows = q.shape[0]
    logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    fn = native(rows)
    rc = fn(
        q.data_ptr(), cache.data_ptr(), weights.data_ptr(), lens.data_ptr(), table.data_ptr(),
        logits.data_ptr(), rows // 6, width, table.stride(0), max(64, 3072 // rows),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f"MQA pair HIP status {rc}")
    return logits
