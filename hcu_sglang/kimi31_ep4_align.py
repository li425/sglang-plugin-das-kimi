"""Shape-qualified fused routing provider for Kimi K3.1 EP4 decode."""

from ctypes import CDLL, c_int, c_void_p
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from types import FunctionType

import logging
import os

import torch


_EXPERTS = 225
_BLOCK = 16
_ENGINE_HASH = "2bea149fefc2971330e56b55accd95851a6c2d7ce69b14639df49a364eae803a"
_ENGINE_MODE = {24: 11201102, 32: 11201103, 48: 11201103}
_LOG = logging.getLogger(__name__)
_logged = set()


@lru_cache(maxsize=None)
def provider(device, rows=32):
    directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not directory:
        return None
    from aiter import fused_moe_c

    if torch.version.hip is None or os.environ.get("WHICH_TO_TEST"):
        return None
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":", 1)[0] != "gfx938" or props.multi_processor_count != 64:
        return None
    installed = fused_moe_c.fused_experts_impl_marlin
    try:
        engine_hash = sha256(getsource(installed).encode()).hexdigest()
        if engine_hash != _ENGINE_HASH:
            _LOG.warning("Kimi31 EP4 fused align falls back for AITER source %s", engine_hash)
            return None
        library = CDLL(str(Path(directory) / "libalign225.so"))
        native = library.align_ep4_225 if rows == 32 else library.align_ep4_225_t6
    except (AttributeError, OSError, TypeError, ValueError) as error:
        _LOG.warning("Kimi31 EP4 fused align provider unavailable %s", error)
        return None
    native.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_void_p]
    native.restype = c_int

    capacity = (rows * 16 + _EXPERTS * (_BLOCK - 1) + 3) // 4 * 4

    def align(ids, block, experts, expert_map):
        if block != _BLOCK or experts != _EXPERTS or ids.shape != (rows, 16):
            clipped = ids.masked_fill((ids < 0) | (ids >= _EXPERTS - 1), _EXPERTS - 1)
            return fused_moe_c.moe_align_block_size(clipped, block, experts, expert_map)
        kwargs = {"device": ids.device, "dtype": torch.int32}
        output = (
            torch.empty(capacity, **kwargs),
            torch.empty(capacity // _BLOCK, **kwargs),
            torch.empty(1, **kwargs),
        )
        pointers = (tensor.data_ptr() for tensor in (ids, *output))
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        status = native(*pointers, block if rows == 32 else rows, stream)
        if status:
            raise RuntimeError(f"Kimi31 EP4 fused align launch failed with HIP status {status}")
        if rows not in _logged:
            _LOG.info("Kimi31 EP4 fused align225 hit M%d Top16 E224 BM16 gfx938", rows)
            _logged.add(rows)
        return output

    scoped_globals = dict(installed.__globals__, moe_align_block_size=align)
    invoke = FunctionType(installed.__code__, scoped_globals, installed.__name__,
                          installed.__defaults__, installed.__closure__)
    invoke.__kwdefaults__ = installed.__kwdefaults__
    return invoke


@lru_cache(maxsize=None)
def _t6_kernels(device):
    from ctypes import c_float
    try:
        runtime = CDLL(str(Path(os.environ["HCU_KIMI31_EP4_NATIVE_DIR"]) / "libm24_v3.so"))
        align = runtime.prepare_t6
        activate = runtime.situ_q_t6
        combine = runtime.sum_local_t6
        align.argtypes = [c_void_p] * 7 + [c_int, c_void_p]
        activate.argtypes = [c_void_p] * 4 + [c_int, c_void_p]
        combine.argtypes = [c_void_p, c_void_p, c_void_p, c_float, c_int, c_void_p]
        align.restype = activate.restype = combine.restype = c_int
        return align, activate, combine
    except (OSError, AttributeError) as error:
        _LOG.warning("Kimi31 T6 local MoE unavailable %s", error)
        return None


@lru_cache(maxsize=1)
def pair_context():
    return ContextVar("kimi31_moe_stage", default=None)


@lru_cache(maxsize=None)
def _stage_kernel(device):
    from ctypes import c_float
    try:
        library = CDLL(str(Path(os.environ["HCU_KIMI31_EP4_NATIVE_DIR"]) / "libstage_sum.so"))
        stage = library.stage_sum
        stage.argtypes = [c_void_p] * 5 + [c_int, c_float, c_int, c_void_p]
        stage.restype = c_int
        return stage
    except (OSError, AttributeError) as error:
        _LOG.warning("Kimi31 fused combine staging unavailable %s", error)
        return None


@lru_cache(maxsize=None)
def _decode_plan(device, rows):
    if not (32 <= rows <= 1024 and rows % 32 == 0 or 72 <= rows <= 768 and rows % 24 == 0) or not os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR"):
        return None
    if torch.version.hip is None or os.environ.get("WHICH_TO_TEST"):
        return None
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":", 1)[0] != "gfx938" or props.multi_processor_count != 64:
        return None
    from ctypes import c_float
    from aiter import fused_moe_c

    try:
        if sha256(getsource(fused_moe_c.fused_experts_impl_marlin).encode()).hexdigest() != _ENGINE_HASH:
            return None
        configs = [
            fused_moe_c.try_get_optimal_moe_config_marlin(
                (224, 768, 1792), (224, 3584, 192), 16, "int8_w4a8", rows,
                is_bottom=bottom, use_moe_wna16_cuda=True, indtype=str(torch.bfloat16),
            )
            for bottom in (False, True)
        ]
        first, second = configs
        block = first["BLOCK_SIZE_M"]
        if (first["MODE"], second["MODE"], block) not in (
            (11201103, 21201102, 16), (11201102, 21201102, 16),
            (11201101, 21201102, 16), (11202102, 21202102, 32),
            (11203102, 21203102, 48),
        ) or second["BLOCK_SIZE_M"] != block:
            return None
        key = first["selected_m_key"]
        if second["selected_m_key"] != key or key not in (32, 64, 128, 256, 512, 1024):
            return None
        library = CDLL(str(Path(os.environ["HCU_KIMI31_EP4_NATIVE_DIR"]) / "libep4_decode.so"))
        align, activate, combine = library.prepare_decode, library.situ_q_t6, library.sum_local_t6
        stage = library.stage_sum
        align.argtypes = [c_void_p] * 7 + [c_int, c_int, c_void_p]
        activate.argtypes = [c_void_p] * 4 + [c_int, c_void_p]
        combine.argtypes = [c_void_p, c_void_p, c_void_p, c_float, c_int, c_void_p]
        stage.argtypes = [c_void_p] * 5 + [c_int, c_float, c_int, c_void_p]
        align.restype = activate.restype = combine.restype = stage.restype = c_int
        return (align, activate, combine), stage, block, first["MODE"], second["MODE"], key
    except (AttributeError, KeyError, OSError, TypeError, ValueError, AssertionError) as error:
        _LOG.warning("Kimi31 local decode fallback M%d %s", rows, error)
        return None


def _local_t6(x, w1, w2, ids, weights, w1_scale, w2_scale, factor, plan=None):
    if ((plan is None and x.shape[0] not in (24, 48)) or not weights.is_contiguous()
            or weights.device != x.device
            or not isinstance(factor, (float, int))
            or w1_scale is None or w2_scale is None
            or w1_scale.shape != (224, 768, 1) or w2_scale.shape != (224, 3584, 1)
            or w1_scale.dtype != torch.float32 or w2_scale.dtype != torch.float32
            or any(not v.is_contiguous() or v.device != x.device
                   for v in (w1, w2, w1_scale, w2_scale))
            or os.environ.get("AITER_PTQ_I8_BACKEND", "auto") not in ("auto", "hip")
            or int(os.environ.get("AITER_PTQ_I8_HIP_MAX_ELEMS", "25000000")) < x.shape[0] * 16 * 384 + 1):
        return None
    rows = x.shape[0]
    if plan is None:
        capacity = rows * 16 + 3376
        kernels = _t6_kernels(x.device)
        block, mode1, mode2, key = 16, _ENGINE_MODE[rows], 21201102, 16 if rows == 24 else 32
    else:
        kernels, stage, block, mode1, mode2, key = plan
        capacity = (rows * 16 + 224 * (block - 1) + block - 1) // block * block
    if kernels is None:
        return None
    import aiter

    align, activate, combine = kernels
    stream = torch.cuda.current_stream(x.device).cuda_stream
    from hcu_sglang import kimi31_ep4_remap

    prepared = getattr(kimi31_ep4_remap, "prepared", None)
    front = prepared(x, ids, stream) if prepared is not None else None
    if front is not None:
        aq, scale, sorted_ids, experts, padded = front
    else:
        sorted_ids, experts, padded = (
            torch.empty(n, device=x.device, dtype=torch.int32) for n in (capacity, capacity // block, 1)
        )
        aq = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        tail = (stream,) if plan is None else (block, stream)
        if align(x.data_ptr(), ids.data_ptr(), aq.data_ptr(), scale.data_ptr(),
                 sorted_ids.data_ptr(), experts.data_ptr(), padded.data_ptr(), rows, *tail):
            raise RuntimeError("Kimi31 T6 local routing failed")
    tmp1 = torch.empty((rows, 16, 768), device=x.device, dtype=x.dtype)
    aiter.moe_c_moe_gemm_marlin_w4a8(
        aq, w1, tmp1, scale, w1_scale, None, sorted_ids, experts, padded, 16, mode1, 16, key
    )
    mid = torch.empty((rows * 16, 384), device=x.device, dtype=torch.int8)
    mid_scale = torch.empty((rows * 16, 1), device=x.device, dtype=torch.float32)
    if activate(tmp1.data_ptr(), ids.data_ptr(), mid.data_ptr(), mid_scale.data_ptr(), rows, stream):
        raise RuntimeError("Kimi31 T6 SiTU quantization failed")
    tmp3 = torch.empty((rows, 16, 3584), device=x.device, dtype=x.dtype)
    projected = False
    if rows == 24 and mode2 == 21201102 and block == 16:
        try:
            from lightop.moe.kimi31_project import project_local_down
        except ImportError:
            project_local_down = None
        if project_local_down is not None:
            projected = project_local_down(
                mid, w2, tmp3, mid_scale, w2_scale, weights, sorted_ids, experts, padded,
                os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR"),
            )
    if not projected:
        aiter.moe_c_moe_gemm_marlin_w4a8(
            mid, w2, tmp3, mid_scale, w2_scale, weights, sorted_ids, experts, padded, 1, mode2, 16, key
        )
    elif "mono_down" not in _logged:
        _LOG.info("Kimi31 mono expert down M24 hit mode=110")
        _logged.add("mono_down")
    out = torch.empty_like(x)
    pair = pair_context().get()
    if (pair is not None and pair[0] is x and pair[1].shape == (rows, 7168)
            and pair[1].device == x.device and pair[1].is_contiguous()
            and pair[1].dtype == x.dtype and pair[1].data_ptr() % 16 == 0
            and pair[2].max_size >= rows * 21504 and pair[2].data_ptr % 16 == 0
            and pair[3] == stream and pair[4] is None and (plan is not None or _stage_kernel(x.device) is not None)):
        if plan is None:
            stage = _stage_kernel(x.device)
        if stage(tmp3.data_ptr(), out.data_ptr(), ids.data_ptr(), pair[1].data_ptr(),
                 pair[2].data_ptr, rows, factor, 2, stream):
            raise RuntimeError("Kimi31 fused combine staging failed")
        pair[4] = out.data_ptr()
    elif combine(tmp3.data_ptr(), out.data_ptr(), ids.data_ptr(), factor, rows, stream):
        raise RuntimeError("Kimi31 T6 local combine failed")
    if ("local", rows) not in _logged:
        _LOG.info("Kimi31 M%d local MoE v3 fused quantize + align + SiTU INT8 hit", rows)
        _logged.add(("local", rows))
    return out


def run(x, w1, w2, ids, weights, w1_scale, w2_scale, mapping, *,
        moe_config, activation, gemm1_alpha, gemm1_limit, routed_scaling_factor):
    if (
        torch.compiler.is_compiling()
        or x.ndim != 2 or x.shape[1] != 3584
        or w1.shape != (224, 768, 1792)
        or w2.shape != (224, 3584, 192)
        or ids.shape != (x.shape[0], 16)
        or ids.dtype != torch.int32
        or weights.shape != ids.shape
        or weights.dtype != torch.float32
        or x.dtype != torch.bfloat16
        or w1.dtype != torch.int8
        or w2.dtype != torch.int8
        or not x.is_cuda
        or not ids.is_contiguous()
        or ids.device != x.device
        or mapping.shape != (225,)
        or not x.is_contiguous()
        or activation != "situ"
        or torch.are_deterministic_algorithms_enabled()
        or moe_config.quant_type != "w4a8"
        or moe_config.solution_type != "moe_c"
        or moe_config.dtype != x.dtype
    ):
        return None

    rows = x.shape[0]
    mode = moe_config.config.get("MODE")
    block = moe_config.config.get("BLOCK_SIZE_M")
    if rows != 24 and rows != 48:
        plan = _decode_plan(x.device, rows)
        if plan is not None and block == plan[2] and mode == plan[3] and x.data_ptr() % 4 == 0:
            candidate = _local_t6(x, w1, w2, ids, weights, w1_scale, w2_scale,
                                  1.0 if routed_scaling_factor is None else routed_scaling_factor,
                                  plan=plan)
            if candidate is not None:
                return candidate
    if rows not in _ENGINE_MODE or mode != _ENGINE_MODE[rows] or block != _BLOCK:
        return None
    invoke = provider(x.device, x.shape[0])
    if invoke is None:
        return None
    candidate = _local_t6(x, w1, w2, ids, weights, w1_scale, w2_scale,
                           1.0 if routed_scaling_factor is None else routed_scaling_factor)
    if candidate is not None:
        return candidate
    return invoke(
        x, w1, w2, weights, ids, MODE1=1, MODE2=1, BM=1,
        activation=activation, use_int8_w4a8=True,
        global_num_experts=_EXPERTS, expert_map=mapping,
        w1_scale=w1_scale, w2_scale=w2_scale,
        routed_scaling_factor=1.0 if routed_scaling_factor is None else routed_scaling_factor,
        gemm1_alpha=gemm1_alpha, gemm1_limit=gemm1_limit,
        compute_dtype=x.dtype,
    )
