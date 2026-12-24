import ctypes as ct
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _native():
    directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not directory:
        return None
    try:
        lib = ct.CDLL(str(Path(directory) / "libkda_mono.so"))
    except OSError as error:
        logging.getLogger(__name__).warning("KDA projection library unavailable %s", error)
        return None
    lib.kda_merged.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 9
    lib.kda_merged.restype = ct.c_int
    lib.kda_q8.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 11
    lib.kda_q8.restype = ct.c_int
    lib.kda_out.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 6 + [ct.c_float, ct.c_void_p]
    lib.kda_out.restype = ct.c_int
    return lib


@lru_cache(maxsize=2)
def _scales(root, rank, device):
    import numpy as np

    path = Path(root) / "kda_scales.npy"
    try:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return {}
    if (data.ndim != 3 or data.dtype != np.float32 or data.shape[0] != 8
            or data.shape[2] != 4608 or not 0 < data.shape[1] <= 128):
        return {}
    host = data[rank].copy()
    valid = np.isfinite(host).all(axis=1) & (host > 0).all(axis=1)
    return {idx: row for idx, row in enumerate(torch.from_numpy(host).to(device)) if valid[idx]}


def bf_inputs(x, packed, gate, fb):
    m = x.shape[0]
    qkvg = x.new_empty((m, 6144))
    bfa = x.new_empty((m, 144))
    forget = x.new_empty((m, 1536))
    scratch = x.new_empty((16, 7168))
    with torch.cuda.device(x.device):
        code = _native().kda_merged(m, 2, x.data_ptr(), packed.data_ptr(), gate.data_ptr(), fb.data_ptr(),
                       qkvg.data_ptr(), bfa.data_ptr(), forget.data_ptr(), scratch.data_ptr(),
                       torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"KDA in-projection HIP status {code}")
    qkv, g = qkvg.split((4608, 1536), dim=-1)
    return qkv, bfa[:, 128:140], forget, g


def _prepare(model, packed):
    pointer = packed.data_ptr()
    cache = getattr(model, "_kda_mono_grouped", None)
    if cache is not None and cache[0] == pointer:
        return cache[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    root = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if not root or model.head_tp_size != 8 or model.head_tp_rank not in range(8):
        return None
    try:
        scales = _scales(root, model.head_tp_rank, packed.device)[model.layer_idx]
    except (OSError, KeyError, ValueError, RuntimeError):
        return None
    if scales.shape != (4608,):
        return None
    src = packed[:, :288]
    sc = scales.view(1, 288, 1, 1, 16, 1)
    coeff = (src.float() / sc).round().clamp_(-128., 127.).to(torch.int8)
    if not torch.equal((coeff.float() * sc).bfloat16(), src):
        logging.getLogger(__name__).warning("KDA Q8 skipped non-representable layer %s", model.layer_idx)
        cache = (pointer, None)
    else:
        q8 = coeff.view(2, 14, 288, 2, 4, 4, 16, 8)
        q8 = q8.permute(0, 2, 1, 4, 5, 6, 3, 7).contiguous().bitwise_xor_(-128)
        cache = (pointer, (q8, scales))
    setattr(model, "_kda_mono_grouped", cache)
    return cache[1]


def inputs(x, packed, gate, fb, q, scale):
    m = x.shape[0]
    qkvg = x.new_empty((m, 6144))
    bfa = x.new_empty((m, 144))
    forget = x.new_empty((m, 1536))
    scratch = x.new_empty((16, 7168))
    with torch.cuda.device(x.device):
        code = _native().kda_q8(m, 24, x.data_ptr(), packed.data_ptr(), q.data_ptr(), scale.data_ptr(),
                       gate.data_ptr(), fb.data_ptr(), qkvg.data_ptr(), bfa.data_ptr(),
                       forget.data_ptr(), scratch.data_ptr(), torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"KDA W8A16 in-projection HIP status {code}")
    qkv, g = qkvg.split((4608, 1536), dim=-1)
    return qkv, bfa[:, 128:140], forget, g


def try_merged(model, x, defer_f_b):
    if (defer_f_b or not model.use_full_rank_gate or model._bfa_w is None
            or x.shape not in ((6, 7168), (12, 7168)) or not x.is_cuda or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or torch.version.hip is None
            or torch.are_deterministic_algorithms_enabled()
            or not torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx938")):
        return None
    from hcu_sglang.kimi31_decode_lightop import _active, _hit, _packed
    if not _active.get():
        return None
    from sglang.srt.runtime_context import get_exec
    if get_exec().deterministic.enable_deterministic_inference:
        return None
    data = getattr(model.fused_qkvg_proj, _packed, None)
    if (data is None or data[2] != "kimi_qkvg_decode" or data[0].shape != (28, 384, 8, 4, 16, 8)
            or model._bfa_w.shape != (144, 7168) or model._bfa_f_b_w is None
            or model._bfa_f_b_w.shape != (1536, 128)
            or model._bfa_fa_size != 128 or model._bfa_b_size != 12
            or any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
                   or t.data_ptr() % 16 for t in (x, data[0], model._bfa_w, model._bfa_f_b_w))):
        return None
    if _native() is None:
        return None
    pair = _prepare(model, data[0])
    if pair is None:
        _hit("kda_front_bf16_fallback", x.shape[0])
        return bf_inputs(x, data[0], model._bfa_w, model._bfa_f_b_w)
    _hit("kda_group_q8", x.shape[0])
    return inputs(x, data[0], model._bfa_w, model._bfa_f_b_w, *pair)




@triton.jit
def _gate_pack(X, G, W, Y, eps, stride_g: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.arange(0, 128)
    idx = rows[:, None] * 128 + h[None, :]
    x = tl.load(X + idx).to(tl.float32)
    g = tl.load(G + (rows[:, None] // 12) * stride_g + (rows[:, None] % 12) * 128 + h[None, :]).to(tl.float32)
    w = tl.load(W + h).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x*x, 1) / 128.0 + eps)
    y = x * inv[:, None] * w[None, :] * tl.sigmoid(g)
    offset = (rows[:, None] % 12) * 2048 + (h[None, :] // 8) * 128 + (rows[:, None] // 12) * 8 + h[None, :] % 8
    tl.store(Y + offset, y)


def project(core, gate, norm, packed, eps):
    m = gate.shape[0]
    scratch = core.new_empty((16, 1536))
    output = core.new_empty((m, 7168))
    with torch.cuda.device(core.device):
        _gate_pack[(m * 3,)](core, gate, norm, scratch, eps, 6144, 4, num_warps=4)
        code = _native().kda_out(m, 40, core.data_ptr(), packed.data_ptr(), gate.data_ptr(),
                       norm.data_ptr(), output.data_ptr(), scratch.data_ptr(), eps,
                       torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"KDA output HIP status {code}")
    return output


def try_chain(model, hidden_states, forward_batch):
    m = hidden_states.shape[0]
    if (hidden_states.shape not in ((6, 7168), (12, 7168)) or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous()
            or not model.use_full_rank_gate or model.all_reduce_fusion
            or torch.version.hip is None or not forward_batch.forward_mode.is_target_verify()
            or getattr(getattr(forward_batch, "spec_info", None), "draft_token_num", None) != 6
            or getattr(forward_batch, "ragged_verify_layout", None) is not None
            or model.head_dim != 128
            or model.o_norm.activation != "sigmoid" or model.o_norm.weight is None
            or model.o_norm.weight.dtype not in (torch.bfloat16, torch.float32)
            or model.o_norm.weight.shape != (128,) or not model.o_norm.weight.is_contiguous()
            or model.o_norm.weight.device != hidden_states.device
            or torch.are_deterministic_algorithms_enabled()
            or not torch.cuda.get_device_properties(hidden_states.device).gcnArchName.startswith("gfx938")):
        return None
    from hcu_sglang.kimi31_decode_lightop import _active, _hit, _packed
    from sglang.srt.runtime_context import get_exec, get_parallel
    packed = getattr(model.o_proj, _packed, None)
    if (not _active.get() or get_exec().deterministic.enable_deterministic_inference
            or get_parallel().attn_cp_size != 1 or get_parallel().attn_dcp_size != 1
            or packed is None or packed[2] != "kimi_kda_output_decode" or m not in packed[1]
            or packed[0].shape != (6, 448, 8, 4, 16, 8) or packed[0].dtype != hidden_states.dtype
            or packed[0].device != hidden_states.device or not packed[0].is_contiguous()
            or packed[0].data_ptr() % 16 or model.o_proj.bias is not None
            or model.o_proj.reduce_results or _native() is None):
        return None
    qkv, beta, a, g = model.forward_qkvbfg_fused(hidden_states, defer_f_b=False)
    if not forward_batch.logical_forward_mode.is_decode():
        a = a.unflatten(-1, (-1, 128)).unsqueeze(0)
    core = model.attn(forward_batch, mixed_qkv=qkv, a=a, b=beta.unsqueeze(0))
    if (core.shape == (1, m, 12, 128) and core.is_contiguous() and core.dtype == hidden_states.dtype
            and g.shape == (m, 1536) and g.stride() == (6144, 1)
            and g.dtype == hidden_states.dtype and core.device == g.device == hidden_states.device):
        _hit("kda_exact_tail_v2", m)
        return project(core, g, model.o_norm.weight, packed[0], model.o_norm.eps)
    gated = model.o_norm(core, g.unflatten(-1, (-1, 128)))
    return model.o_proj(gated.squeeze(0).flatten(-2))[0]
