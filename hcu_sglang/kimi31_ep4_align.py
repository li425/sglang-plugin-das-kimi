"""Shape-qualified fused routing provider for Kimi K3.1 EP4 decode."""

from ctypes import CDLL, c_int, c_void_p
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
_CAPACITY = 3888
_ENGINE_HASH = "2bea149fefc2971330e56b55accd95851a6c2d7ce69b14639df49a364eae803a"
_ENGINE_MODE = 11201103
_LOG = logging.getLogger(__name__)
_logged = False


@lru_cache(maxsize=None)
def provider(device):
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
        native = CDLL(str(Path(directory) / "libalign225.so")).align_ep4_225
    except (AttributeError, OSError, TypeError, ValueError) as error:
        _LOG.warning("Kimi31 EP4 fused align provider unavailable %s", error)
        return None
    native.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_void_p]
    native.restype = c_int

    def align(ids, block, experts, expert_map):
        global _logged
        if block != _BLOCK or experts != _EXPERTS or ids.shape != (32, 16):
            clipped = ids.masked_fill((ids < 0) | (ids >= _EXPERTS - 1), _EXPERTS - 1)
            return fused_moe_c.moe_align_block_size(clipped, block, experts, expert_map)
        kwargs = {"device": ids.device, "dtype": torch.int32}
        output = (
            torch.empty(_CAPACITY, **kwargs),
            torch.empty(_CAPACITY // _BLOCK, **kwargs),
            torch.empty(1, **kwargs),
        )
        pointers = (tensor.data_ptr() for tensor in (ids, *output))
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        status = native(*pointers, block, stream)
        if status:
            raise RuntimeError(f"Kimi31 EP4 fused align launch failed with HIP status {status}")
        if not _logged:
            _LOG.info("Kimi31 EP4 fused align225 hit M32 Top16 E224 BM16 gfx938")
            _logged = True
        return output

    scoped_globals = dict(installed.__globals__, moe_align_block_size=align)
    invoke = FunctionType(installed.__code__, scoped_globals, installed.__name__,
                          installed.__defaults__, installed.__closure__)
    invoke.__kwdefaults__ = installed.__kwdefaults__
    return invoke


def run(x, w1, w2, ids, weights, w1_scale, w2_scale, mapping, *,
        moe_config, activation, gemm1_alpha, gemm1_limit, routed_scaling_factor):
    if (
        torch.compiler.is_compiling()
        or x.shape != (32, 3584)
        or w1.shape != (224, 768, 1792)
        or w2.shape != (224, 3584, 192)
        or ids.shape != (32, 16)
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
        or moe_config.config.get("MODE") != _ENGINE_MODE
        or moe_config.config.get("BLOCK_SIZE_M") != _BLOCK
    ):
        return None

    invoke = provider(x.device)
    if invoke is None:
        return None
    return invoke(
        x, w1, w2, weights, ids, MODE1=1, MODE2=1, BM=1,
        activation=activation, use_int8_w4a8=True,
        global_num_experts=_EXPERTS, expert_map=mapping,
        w1_scale=w1_scale, w2_scale=w2_scale,
        routed_scaling_factor=1.0 if routed_scaling_factor is None else routed_scaling_factor,
        gemm1_alpha=gemm1_alpha, gemm1_limit=gemm1_limit,
        compute_dtype=x.dtype,
    )
