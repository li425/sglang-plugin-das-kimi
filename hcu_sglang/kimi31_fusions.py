import logging
import os
from contextvars import ContextVar


_logged = set()


def status(feature, reason):
    key = (feature, reason)
    if key not in _logged:
        _logged.add(key)
        logging.getLogger(__name__).info("Kimi31 fusion %s: %s", feature, reason)


_mla_front = ContextVar("kimi31_mla_front", default=None)


_pending = ContextVar("kimi31_fusion_pending", default=None)


def enabled(name):
    return os.environ.get(name, "0").lower() in ("1", "true")


def supported(x):
    import torch
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[0] > 0 and x.stride(-1) == 1)


def prequantized(layer):
    method = getattr(layer, "quant_method", None)
    return (type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
            and getattr(method, "supports_prequantized_input", False))


def around_apply(original, self, layer, x, *args, **kwargs):
    pending = _pending.get()
    if pending is not None and pending[0] is layer and pending[1] is x:
        _pending.set(None)
        kwargs["input_quant_args"] = pending[2]
        if (getattr(x, "ndim", None) == 2 and x.shape[1] == 192 and getattr(self, "w8a8_strategy", None) == 3
                and layer.weight.shape == (7168, 192)
                and (not args or args == (None,)) and kwargs.get("bias") is None
                and not kwargs.get("silu_quant_args")):
            import torch
            from hcu_sglang.kimi31_dense_kernels import shared_down
            if x.dtype == torch.bfloat16 and not torch.are_deterministic_algorithms_enabled():
                result = shared_down(pending[2][0], layer.weight, pending[2][1], layer.weight_scale)
                if result is not None:
                    status("shared_down", f"hit M={x.shape[0]} N=7168 K=192")
                    return result
    return original(self, layer, x, *args, **kwargs)


def around_mlp(original, self, hidden_states, *args, **kwargs):
    if (args or kwargs or not enabled("SGLANG_K3_FUSED_SITU_INT8")
            or not prequantized(self.down_proj)
            or not self.down_proj.input_is_parallel
            or type(self.act_fn).__name__ != "SituAndMul"
            or not supported(hidden_states)):
        if enabled("SGLANG_K3_FUSED_SITU_INT8"):
            status("situ_int8", "skip: INT8 projection, input, or activation contract")
        return original(self, hidden_states, *args, **kwargs)
    status("situ_int8", "eligible INT8 projection")
    width = self.down_proj.input_size_per_partition
    beta = self.act_fn.beta
    linear_beta = self.act_fn.linear_beta
    if not (0 < width <= 8192 and width % 16 == 0
            and beta > 0 and linear_beta is not None and linear_beta > 0):
        return original(self, hidden_states, *args, **kwargs)
    try:
        from lightop import fuse_situ_mul_quant_contiguous
    except ImportError:
        return original(self, hidden_states, *args, **kwargs)
    gate_up, _ = self.gate_up_proj(hidden_states)
    if not supported(gate_up):
        output, _ = self.down_proj(self.act_fn(gate_up))
        return output
    status("situ_int8", "hit LightOp")
    x_q, x_scale = fuse_situ_mul_quant_contiguous(gate_up, beta, linear_beta)
    placeholder = gate_up[:, :gate_up.shape[1] // 2]
    token = _pending.set((self.down_proj, placeholder, (x_q, x_scale)))
    try:
        output, _ = self.down_proj(placeholder)
        if _pending.get() is not None:
            raise RuntimeError("Kimi31 SiTU prequantized consumer was not invoked")
        return output
    finally:
        _pending.reset(token)


def _pair_rows(rows):
    return ((24 <= rows <= 768 and rows % 24 == 0)
            or (32 <= rows <= 1024 and rows % 32 == 0))


def around_moe(original, self, *args, **kwargs):
    local_slice = kwargs.get("dp_local_slice")
    if (local_slice is not None and args and args[0].ndim == 2 and args[0].shape[1] == 7168
            and _pair_rows(args[0].shape[0])):
        import torch
        import importlib.util
        from importlib.machinery import EXTENSION_SUFFIXES
        from pathlib import Path
        from sglang.srt.runtime_context import get_parallel
        x = args[0]
        p = get_parallel()
        comm = getattr(p.tp_group, "ca_comm", None)
        directory = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
        if (directory and x.is_cuda and torch.version.hip is not None and x.dtype == torch.bfloat16
                and x.is_contiguous() and p.tp_size == 32 and p.attn_dp_size == 4
                and p.moe_ep_size == 4 and p.moe_tp_size == 8 and p.attn_tp_size == 8
                and not self._ep_a2a and not self._sbo_shared_overlap and self.use_latent_moe
                and self.shared_experts is not None and not self._shared_experts_tp_comm
                and not self._shared_experts_tp1 and not self.shared_experts.down_proj.reduce_results
                and not self._ep_front_eligible and kwargs.get("prefix_sum") is None
                and not self._use_mega_moe and not self._eligible_for_fused_front
                and not torch.are_deterministic_algorithms_enabled()
                and not getattr(comm, "disabled", True) and comm.transport == "fabric"
                and comm.world_size == 32 and comm.rank == p.tp_rank
                and local_slice == (comm.rank // 8 * (x.shape[0] // 4), x.shape[0] // 4)
                and comm._pool["input"].max_size >= x.shape[0] * 21504
                and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx938"):
            if not hasattr(comm, "_kimi31_pair32") and not torch.cuda.is_current_stream_capturing():
                path = Path(directory) / ("kimi_pair32" + EXTENSION_SUFFIXES[0])
                if path.is_file():
                    spec = importlib.util.spec_from_file_location("kimi_pair32", path)
                    native = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(native)
                    native.inspect_handle(comm._ptr, comm._pool["input"].data_ptr, comm.rank)
                    comm._kimi31_pair32 = native
            if (hasattr(comm, "_kimi31_pair32") and not hasattr(comm, "_kimi31_pair32_staged")
                    and not torch.cuda.is_current_stream_capturing()):
                path = Path(directory) / ("kimi_pair32_staged" + EXTENSION_SUFFIXES[0])
                if path.is_file():
                    spec = importlib.util.spec_from_file_location("kimi_pair32_staged", path)
                    native = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(native)
                    native.inspect_handle(comm._ptr, comm._pool["input"].data_ptr, comm.rank)
                    comm._kimi31_pair32_staged = native
            if (hasattr(comm, "_kimi31_pair32")
                    and (x.shape[0] in (24, 48)
                         or (getattr(comm._kimi31_pair32, "max_rows", 0) >= x.shape[0]
                             and getattr(getattr(comm, "_kimi31_pair32_staged", None),
                                         "max_rows", 0) >= x.shape[0]))):
                token = _pending.set(None)
                try:
                    rows = x.shape[0]
                    prepared = None
                    if (rows == 24 and enabled("SGLANG_K3_FUSED_SITU_INT8")
                            and (Path(directory) / ("kimi31_front_ag_mlp" + EXTENSION_SUFFIXES[0])).is_file()
                            and (Path(directory) / "libfinish_shard.so").is_file()):
                        from hcu_sglang.kimi31_sharded_front import sharded_front
                        prepared = sharded_front(self, x, comm, directory)
                        status("mono_shard_shared", f"rank={comm.rank} rows={rows}")
                    elif x.shape[0] in (24, 48) and enabled("SGLANG_K3_FUSED_SITU_INT8"):
                        from hcu_sglang.kimi31_mono_front import routed_front
                        prepared = routed_front(self, x)
                    if prepared is None:
                        logits = self.gate(x)
                        topk = self.topk(x, logits)
                        shared = self.shared_experts(x)
                        routed, _ = self.routed_expert_down_proj(x)
                    else:
                        shared, routed, topk = prepared
                        if rows == 48:
                            status("mono_front_v3", f"hit rows={rows} capture={torch.cuda.is_current_stream_capturing()}")
                    from hcu_sglang import kimi31_ep4_remap

                    front = kimi31_ep4_remap.front_context()
                    if front is not None:
                        front_token = front.set([routed, None])
                    try:
                        from hcu_sglang import kimi31_ep4_align

                        stage_context = kimi31_ep4_align.pair_context()
                        stage = None
                        if (stage_context is not None and hasattr(comm, "_kimi31_pair32_staged")
                                and not getattr(self.experts, "reduce_results", True)):
                            stage = [routed, shared, comm._pool["input"],
                                     torch.cuda.current_stream(x.device).cuda_stream, None]
                            stage_token = stage_context.set(stage)
                            try:
                                expert = self.experts(routed, topk)
                            finally:
                                stage_context.reset(stage_token)
                        else:
                            expert = self.experts(routed, topk)
                    finally:
                        if front is not None:
                            front.reset(front_token)
                    if (expert.shape != (rows, 3584) or shared.shape != (rows, 7168)
                            or not expert.is_contiguous() or not shared.is_contiguous()
                            or expert.dtype != x.dtype or shared.dtype != x.dtype
                            or expert.device != x.device or shared.device != x.device):
                        raise RuntimeError("Invalid Kimi31 TP32 pair data contract")
                    a = x.new_empty((rows // 4, 3584))
                    b = x.new_empty((rows // 4, 7168))
                    reg = comm._pool["input"]
                    stream = torch.cuda.current_stream(x.device).cuda_stream
                    if (stage is not None and stage[4] == expert.data_ptr()
                            and stage[2].data_ptr == reg.data_ptr and stage[3] == stream):
                        comm._kimi31_pair32_staged.pair32_staged(
                            comm._ptr, a.data_ptr(), b.data_ptr(), rows, reg.data_ptr,
                            reg.max_size, stream, comm.rank, 64 if rows == 24 else 80, 8,
                        )
                        status("pair32_staged", f"hit rows={rows} capture={torch.cuda.is_current_stream_capturing()}")
                    else:
                        comm._kimi31_pair32.pair32(
                            comm._ptr, expert.data_ptr(), shared.data_ptr(), a.data_ptr(), b.data_ptr(),
                            rows, reg.data_ptr, reg.max_size, torch.cuda.current_stream(x.device).cuda_stream,
                            comm.rank, 64 if rows == 24 else 80, 8,
                        )
                    latent = self._latent_norm(a)
                    pending = _pending.get()
                    if rows in (24, 48) and pending is not None and pending[0] is self.routed_expert_up_proj and pending[1] is latent:
                        from hcu_sglang.kimi31_mono_tail import try_project
                        result = try_project(pending[0], pending[2][0], pending[2][1], b)
                        if result is not None:
                            _pending.set(None)
                            status("mono_tail", f"hit rows={rows} capture={torch.cuda.is_current_stream_capturing()}")
                            return result
                    out, _ = self.routed_expert_up_proj(latent)
                    if _pending.get() is not None:
                        raise RuntimeError("Kimi31 latent quantization was not consumed")
                    status("pair32", f"hit rows={rows} capture={torch.cuda.is_current_stream_capturing()}")
                    return out + b
                finally:
                    _pending.reset(token)
    token = _pending.set(None)
    try:
        result = original(self, *args, **kwargs)
        if _pending.get() is not None:
            raise RuntimeError("Kimi31 latent prequantized consumer was not invoked")
        return result
    finally:
        _pending.reset(token)


def around_latent_norm(original, self, latent):
    import torch
    norm = self.routed_expert_norm
    layer = self.routed_expert_up_proj
    if (not enabled("SGLANG_K3_FUSED_LATENT_RMS_INT8") or norm is None
            or not prequantized(layer) or not supported(latent)
            or not 0 < latent.shape[-1] <= 8192 or latent.shape[-1] % 16
            or norm.weight.dtype != latent.dtype):
        if enabled("SGLANG_K3_FUSED_LATENT_RMS_INT8"):
            status("latent_rms_int8", "skip: INT8 projection or input contract")
        return original(self, latent)
    try:
        from lightop import rms_norm_dynamic_per_token_quant_sglang
    except ImportError:
        return original(self, latent)
    status("latent_rms_int8", "hit LightOp")
    quant = rms_norm_dynamic_per_token_quant_sglang(
        latent, norm.weight, epsilon=norm.variance_epsilon,
        quant_dtype=torch.int8, residual=None, update_input=False,
    )
    if _pending.get() is not None:
        raise RuntimeError("Kimi31 latent prequantized input was not consumed")
    _pending.set((layer, latent, quant))
    return latent


def around_attn_res(original, *args, **kwargs):
    if not enabled("SGLANG_K3_FUSED_ATTN_RES"):
        return original(*args, **kwargs)
    status("attention_residual", "hit HCU Triton")
    from hcu_sglang.kernels.kimi31.attn_res_hip import attn_res_hip
    return attn_res_hip(*args, **kwargs)


def around_mla_prepare(original, self, *args, **kwargs):
    if enabled("SGLANG_K3_FUSED_MLA_POST") and getattr(self, "use_dsa", False):
        status("mla_post", "skip: DSA structured/scaled cache is incompatible with plain 576-element MLA cache")
    if (not enabled("SGLANG_K3_FUSED_MLA_FRONT")
            or self.q_lora_rank is None or self.alt_stream is not None
            or not prequantized(self.q_b_proj)
            or getattr(self, "dcp_size", 1) != 1):
        if enabled("SGLANG_K3_FUSED_MLA_FRONT"):
            status("mla_front", "skip: INT8 q_b projection, stream, or DCP contract")
        return original(self, *args, **kwargs)
    state = {"owner": self, "packed": None}
    front_token = _mla_front.set(state)
    quant_token = _pending.set(None)
    try:
        result = original(self, *args, **kwargs)
        if _pending.get() is not None:
            raise RuntimeError("Kimi31 MLA prequantized consumer was not invoked")
        return result
    finally:
        _pending.reset(quant_token)
        _mla_front.reset(front_token)


def around_rms_norm(original, self, x, *args, **kwargs):
    state = _mla_front.get()
    if state is None or args or kwargs:
        return original(self, x, *args, **kwargs)
    owner = state["owner"]
    packed = state["packed"]
    if self is owner.kv_a_layernorm and packed is not None:
        expected = packed[:, owner.q_lora_rank:owner.q_lora_rank + owner.kv_lora_rank]
        if x.shape == expected.shape and x.data_ptr() == expected.data_ptr():
            return x
    if self is not owner.q_a_layernorm:
        return original(self, x, *args, **kwargs)
    packed = getattr(x, "_base", None)
    if packed is None or packed.ndim != 2 or packed.shape != (
        x.shape[0], owner.q_lora_rank + owner.kv_lora_rank + owner.qk_rope_head_dim
    ) or x.data_ptr() != packed.data_ptr():
        return original(self, x, *args, **kwargs)
    from hcu_sglang.layers.fused_rms_quant import (
        supports_fused_mla_qkv_a_rms_quant_input,
        fused_mla_qkv_a_rms_norm_per_token_quant,
    )
    if not supports_fused_mla_qkv_a_rms_quant_input(
        packed, owner.q_a_layernorm.weight, owner.kv_a_layernorm.weight
    ):
        return original(self, x, *args, **kwargs)
    quant = fused_mla_qkv_a_rms_norm_per_token_quant(
        packed_input=packed, q_weight=owner.q_a_layernorm.weight,
        kv_weight=owner.kv_a_layernorm.weight,
        q_epsilon=owner.q_a_layernorm.variance_epsilon,
        kv_epsilon=owner.kv_a_layernorm.variance_epsilon,
    )
    status("mla_front", "hit LightOp packed Q/KV RMS+INT8")
    state["packed"] = packed
    _pending.set((owner.q_b_proj, x, quant))
    return x


def around_hip_gate(original, hidden_size, nvb):
    if not enabled("SGLANG_K3_FUSED_ATTN_RES"):
        return original(hidden_size, nvb)
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return original(hidden_size, nvb)
    tile_h = 1 << (max(hidden_size, 1) - 1).bit_length()
    tile_r = 1 << (max(nvb, 1) - 1).bit_length()
    result = tile_h * tile_r <= 8 * 8192
    status("attention_residual_gate", "enabled" if result else "skip: register tile budget")
    return result


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    bindings = (
        ("sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.DeepseekMLAForwardMixin.forward_absorb_prepare", around_mla_prepare),
        ("sglang.srt.layers.attn_residual._use_hip_fused", around_hip_gate),
        ("sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare", around_mla_prepare),
        ("sglang.srt.layers.layernorm.RMSNorm.forward", around_rms_norm),
        ("sglang.srt.models.kimi_k3.KimiK3MLP.forward", around_mlp),
        ("sglang.srt.models.kimi_k3.KimiK3MoE.forward", around_moe),
        ("sglang.srt.models.kimi_k3.KimiK3MoE._latent_norm", around_latent_norm),
        ("hcu_sglang.layers.quantization.slimquant_w4a8.SlimQuantW4A8Int8LinearMethod.apply", around_apply),
        ("sglang.kernels.ops.attention.attn_res_hip.attn_res_hip", around_attn_res),
    )
    for target, callback in bindings:
        HookRegistry.register(target, callback, HookType.AROUND)
