import ctypes as ct
from functools import lru_cache
import logging
import os
from pathlib import Path
import torch

_POINTERS = (
    "x conv_w conv_state cache_indices window ring_indices window_indices a b A_log "
    "dt_bias state rawv rawk ring_g ring_beta snap o"
).split()
_STRIDES = (
    "stride_x_tok stride_cs_line stride_cs_win stride_iw_line stride_iw_step "
    "stride_iw_win stride_a_tok stride_b_tok stride_state_slot stride_rawv_slot "
    "stride_rawk_slot stride_g_slot stride_beta_slot stride_snap_row stride_snap_step"
).split()


class Params(ct.Structure):
    _fields_ = (
        [(name, ct.c_void_p) for name in _POINTERS]
        + [(name, ct.c_int64) for name in _STRIDES]
        + [(name, ct.c_float) for name in ("scale","lower_bound","softplus_beta","softplus_threshold")]
        + [(name, ct.c_int32) for name in ("num_heads","ring_len")]
    )


def _resolve_library_path():
    for env_name in ("HCU_KIMI31_EP4_NATIVE_DIR", "HCU_KIMI31_MORI_NATIVE_DIR"):
        directory = os.environ.get(env_name)
        if directory:
            candidate = Path(directory) / "kda_verify_gfx938.so"
            if candidate.is_file():
                return candidate
    if os.environ.get("K31_MORI_PLUGIN") == "1":
        from hcu_sglang.kimi31_mori._native import resolve_ep4_library
        return resolve_ep4_library("kda_verify_gfx938.so", "kda_verify_gfx938.cu")
    directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    return Path(directory) / "kda_verify_gfx938.so" if directory else None


@lru_cache(maxsize=1)
def _native():
    path = _resolve_library_path()
    if path is None:
        return None
    try:
        lib = ct.CDLL(str(path))
    except OSError as error:
        _LOGGER.warning("Kimi31 KDA snapshot provider unavailable %s", error)
        return None
    lib.kda_verify_params_size.restype = ct.c_size_t
    if lib.kda_verify_params_size() != ct.sizeof(Params):
        raise RuntimeError("Kimi31 KDA snapshot parameter ABI mismatch")
    lib.kda_verify_launch.argtypes = [ct.POINTER(Params), ct.c_int, ct.c_int, ct.c_bool, ct.c_void_p]
    lib.kda_verify_launch.restype = ct.c_int
    if hasattr(lib, "kda_verify_launch_t6"):
        lib.kda_verify_launch_t6.argtypes = lib.kda_verify_launch.argtypes
        lib.kda_verify_launch_t6.restype = ct.c_int
    return lib


def run(x, weights, conv, cache_indices, window, window_indices, a, b, log, dt, state,
        snapshots, scale, *, rawv=None, rawk=None, decay=None, beta=None, ring_indices=None,
        bv=4):
    """Launch the gfx938 BF16-state KDA chain using dense six- or eight-token groups."""
    seq = x.shape[0]
    heads = state.shape[1]
    dims = 3 * heads * 128
    steps = window.shape[1]
    assert steps in (6, 8) and seq % steps == 0
    assert steps == 8 or snapshots is not None
    assert x.shape == (seq, dims) and x.stride(1) == 1
    assert weights.shape == (dims, 4) and weights.is_contiguous()
    assert weights.dtype == log.dtype == dt.dtype == torch.float32
    assert a.shape == (seq, heads * 128) and a.stride(1) == 1
    assert b.shape == (seq, heads) and b.stride(1) == 1
    assert a.dtype == b.dtype == x.dtype == conv.dtype == window.dtype == torch.bfloat16
    assert conv.shape[1:] == (3, dims) and conv.stride(2) == 1
    assert window.shape[1:] == (steps, 3, dims) and window.stride(3) == 1
    assert state.dtype == torch.bfloat16 and state.shape[1:] == (heads, 128, 128)
    assert state.stride()[1:] == (16384,128,1)
    assert cache_indices.shape == window_indices.shape == (seq // steps,)
    assert cache_indices.dtype == window_indices.dtype == torch.int32
    assert cache_indices.is_contiguous() and window_indices.is_contiguous()
    assert (rawv is None) != (snapshots is None)
    assert all(t is None or t.is_cuda and t.device == x.device for t in (
        weights,conv,cache_indices,window,window_indices,a,b,log,dt,state,
        snapshots,rawv,rawk,decay,beta,ring_indices))
    if snapshots is not None:
        assert snapshots.dtype == torch.bfloat16 and snapshots.shape[1:] == (steps,heads,128,128)
        assert snapshots.stride()[2:] == (16384,128,1)
    else:
        assert rawk is not None and decay is not None and beta is not None
        assert rawv.dtype == rawk.dtype == torch.bfloat16 and decay.dtype == beta.dtype == torch.float32
        ring_len = rawv.shape[2]
        for t in (rawv,rawk,decay):
            assert t.shape[1:] == (heads,ring_len,128)
            assert t.stride()[1:] == (ring_len*128,128,1)
        assert beta.shape[1:] == (heads,ring_len) and beta.stride()[1:] == (ring_len,1)
        if ring_indices is not None:
            assert ring_indices.shape == cache_indices.shape and ring_indices.dtype == torch.int32
            assert ring_indices.is_contiguous()
    assert all(t.data_ptr() % 16 == 0 for t in (x, weights, conv, window, a, state))
    assert all(stride % 8 == 0 for stride in (x.stride(0), conv.stride(0),
                                             conv.stride(1), window.stride(0),
                                             window.stride(1), window.stride(2),
                                             a.stride(0), state.stride(0)))
    if (
        heads == 24 and steps == 6 and seq == 12
        and os.environ.get("K31_MORI_PLUGIN") == "1"
        and os.environ.get("HCU_KIMI31_SNAP24", "1") != "0"
    ):
        from hcu_sglang.kimi31_mori.snap24 import try_run as try_snap24
        fast = try_snap24(
            x, weights, conv, cache_indices, window, window_indices,
            a, b, log, dt, state, snapshots, scale,
            rawv=rawv, rawk=rawk, decay=decay, beta=beta,
            ring_indices=ring_indices, bv=bv,
        )
        if fast is not None:
            return fast
    output = x.new_empty(1, seq, heads, 128)
    pointers = [
        x, weights, conv, cache_indices, window, ring_indices, window_indices,
        a,b,log,dt,state,rawv,rawk,decay,beta,snapshots,output
    ]
    pitches = [
        x.stride(0), conv.stride(0), conv.stride(1), window.stride(0),
        window.stride(1), window.stride(2), a.stride(0), b.stride(0), state.stride(0),
        *[0 if t is None else t.stride(0) for t in (rawv,rawk,decay,beta)],
        0 if snapshots is None else snapshots.stride(0),
        0 if snapshots is None else snapshots.stride(1),
    ]
    params = Params(*[None if t is None else t.data_ptr() for t in pointers],
                    *pitches, scale,-5.0,1.0,20.0,heads,0 if rawv is None else rawv.shape[2])
    stream = torch.cuda.current_stream(device=x.device).cuda_stream
    lib = _native()
    launch = lib.kda_verify_launch_t6 if steps == 6 else lib.kda_verify_launch
    code = launch(ct.byref(params),seq // steps,bv,snapshots is not None,stream)
    if code:
        raise RuntimeError(f"KDA gfx938 kernel launch failed: HIP status {code}")
    return output


_LOGGER = logging.getLogger(__name__)
_SELECTED = set()
_REJECTED = set()


@lru_cache(maxsize=4)
def _is_gfx938(index):
    return torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx938")


def try_snapshot_verify(x, weights, conv, cache, window, scratch_indices, a, b, alog, dt,
                        state, snapshots):
    heads = state.shape[1]
    dims = heads * 384
    rows = x.shape[0]
    steps = window.shape[1] if window.ndim == 4 else 0
    batch = cache.numel()
    if (
        heads not in (12, 24)
        or not x.is_cuda or torch.version.hip is None
        or not _is_gfx938(x.device.index)
        or steps not in (6, 8) or rows != steps * batch
        or batch not in ((1, 2, 3, 4, 5, 6, 7, 8) if steps == 6 else (1, 2, 3, 4, 5, 6, 7, 8, 11))
        or x.shape != (rows, dims)
        or x.stride(1) != 1
        or weights.shape != (dims, 4)
        or weights.stride() != (4, 1)
        or conv.shape[1:] != (3, dims)
        or conv.stride(2) != 1
        or window.shape[1:] != (steps, 3, dims)
        or window.stride(3) != 1
        or state.shape[1:] != (heads, 128, 128)
        or state.stride()[1:] != (16384, 128, 1)
        or snapshots.shape[1:] != (steps, heads, 128, 128)
        or snapshots.stride()[2:] != (16384, 128, 1)
        or cache.shape != (batch,)
        or scratch_indices.shape != (batch,)
        or cache.dtype != torch.int32
        or scratch_indices.dtype != torch.int32
        or not cache.is_contiguous()
        or not scratch_indices.is_contiguous()
        or any(t.dtype != torch.bfloat16 for t in (x, conv, window, state, snapshots, a, b))
        or any(t.dtype != torch.float32 for t in (weights, alog, dt))
        or alog.numel() != heads
        or dt.numel() != heads * 128
        or not alog.is_contiguous()
        or not dt.is_contiguous()
        or a.numel() != rows * heads * 128
        or b.numel() != rows * heads
        or a.stride(-1) != 1
        or (a.ndim >= 2 and a.stride(-2) % 8)
        or b.stride(-1) != 1
        or (a.ndim == 4 and a.stride(-2) != 128)
        or any(t.device != x.device for t in (
            weights, conv, window, state, snapshots, a, b, alog, dt, cache, scratch_indices
        ))
        or any(t.data_ptr() % 16 for t in (x, weights, conv, window, a, state, snapshots))
        or any(stride % 8 for stride in (
            x.stride(0), conv.stride(0), conv.stride(1),
            window.stride(0), window.stride(1), window.stride(2),
            state.stride(0), snapshots.stride(0), snapshots.stride(1)
        ))
    ):
        if (steps, batch) not in _REJECTED:
            _REJECTED.add((steps, batch))
            tensors = dict(x=x, w=weights, conv=conv, cache=cache, window=window,
                           scratch=scratch_indices, a=a, b=b, alog=alog, dt=dt,
                           state=state, snapshots=snapshots)
            _LOGGER.info(
                "KDA gfx938 verify tensor guard fallback batch=%s shapes=%s", batch,
                {name: (tuple(t.shape), str(t.dtype), tuple(t.stride())) for name,t in tensors.items()},
            )
        return None
    has_snap24 = (
        heads == 24 and steps == 6 and rows == 12
        and os.environ.get("K31_MORI_PLUGIN") == "1"
        and os.environ.get("HCU_KIMI31_SNAP24", "1") != "0"
    )
    if has_snap24:
        from hcu_sglang.kimi31_mori.snap24 import load as load_snap24
        has_snap24 = load_snap24() is not None
    lib = _native()
    if not has_snap24 and (lib is None or (steps == 6 and not hasattr(lib, "kda_verify_launch_t6"))):
        return None
    if (steps, batch) not in _SELECTED:
        _SELECTED.add((steps, batch))
        _LOGGER.info("KDA gfx938 BF16 snapshot verify selected H%d T%s batch=%s", heads, steps, batch)
    return run(x, weights, conv, cache, window, scratch_indices, a.reshape(rows, heads * 128),
               b.reshape(rows, heads), alog, dt, state, snapshots, 128**-0.5)



def around_target_verify(original, self, layer, forward_batch, mixed_qkv, a, b):
    steps = forward_batch.spec_info.draft_token_num
    if (
        not mixed_qkv.is_cuda
        or torch.version.hip is None
        or steps not in (6, 8)
        or mixed_qkv.shape[0] % steps != 0
        or mixed_qkv.shape[0] // steps not in ((1, 2, 3, 4, 5, 6, 7, 8) if steps == 6 else (1, 2, 3, 4, 5, 6, 7, 8, 11))
        or getattr(forward_batch, "ragged_verify_layout", None) is not None
        or not (self.kernel_dispatcher.verify_backend.is_triton() or self.kernel_dispatcher.verify_backend.is_nv_cutedsl())
        or layer.num_q_heads not in (12, 24)
        or layer.num_k_heads != layer.num_q_heads or layer.num_v_heads != layer.num_q_heads
        or (layer.num_q_heads == 24 and steps == 6 and mixed_qkv.shape[0] < 12)
        or layer.head_q_dim != 128 or layer.head_k_dim != 128 or layer.head_v_dim != 128
        or layer.lower_bound != -5.0 or layer.bias is not None
        or getattr(self, "accept_lens_pool", None) is not None
    ):
        return original(self, layer, forward_batch, mixed_qkv, a, b)
    fm = self.forward_metadata
    if any(getattr(fm, name) is not None for name in (
        "retrieve_next_token", "retrieve_next_sibling", "retrieve_parent_token",
    )):
        return original(self, layer, forward_batch, mixed_qkv, a, b)
    state = self.state_layer_cache(layer.layer_id)
    snapshots = getattr(state, "intermediate_ssm", None)
    if snapshots is None or getattr(state, "replayssm_rawv", None) is not None:
        return original(self, layer, forward_batch, mixed_qkv, a, b)
    if _native() is None:
        if not (
            layer.num_q_heads == 24 and steps == 6 and mixed_qkv.shape[0] == 12
            and os.environ.get("K31_MORI_PLUGIN") == "1"
            and os.environ.get("HCU_KIMI31_SNAP24", "1") != "0"
        ):
            return original(self, layer, forward_batch, mixed_qkv, a, b)
        from hcu_sglang.kimi31_mori.snap24 import load as load_snap24
        if load_snap24() is None:
            return original(self, layer, forward_batch, mixed_qkv, a, b)
    from sglang.srt.layers.attention.linear.utils import select_verify_intermediate_state_indices

    cache_indices = fm.mamba_cache_indices
    scratch = select_verify_intermediate_state_indices(
        self.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[: fm.query_start_loc.shape[0] - 1] >= 0,
        self.req_to_token_pool.size,
    )
    batch = mixed_qkv.shape[0] // steps
    result = try_snapshot_verify(
        mixed_qkv, layer.conv_weights, state.conv[0], cache_indices[:batch],
        state.intermediate_conv_window[0], scratch[:batch], a, b,
        layer.A_log, layer.dt_bias, state.temporal, snapshots,
    )
    if result is None:
        return original(self, layer, forward_batch, mixed_qkv, a, b)
    return result


def register_hooks():
    if not (
        os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
        or os.environ.get("HCU_KIMI31_MORI_NATIVE_DIR")
        or os.environ.get("K31_MORI_PLUGIN") == "1"
    ):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend._forward_target_verify",
        around_target_verify, HookType.AROUND,
    )
