from contextvars import ContextVar
from functools import lru_cache
import os

import torch


@lru_cache(maxsize=1)
def _routes():
    return ContextVar("kimi31_mono_front", default=None)


def select(logits, bias, routed_scaling_factor, scale):
    state = _routes().get()
    if (state is not None and state[0] is logits and state[1] is bias
            and (not scale or routed_scaling_factor in (None, 1.0))):
        return state[2]
    return None


def _qualified(layer, device, n, k):
    method = getattr(layer, "quant_method", None)
    return (type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
            and getattr(method, "supports_prequantized_input", False)
            and method.w8a8_strategy == 3 and layer.bias is None
            and layer.weight.shape == (n, k) and layer.weight_scale.shape == (n, 1)
            and layer.weight.dtype == torch.int8 and layer.weight_scale.dtype == torch.float32
            and layer.weight.device == layer.weight_scale.device == device
            and layer.weight.is_contiguous() and layer.weight_scale.is_contiguous()
            and layer.weight.data_ptr() % 16 == layer.weight_scale.data_ptr() % 16 == 0)


def routed_front(model, x):
    from hcu_sglang.kimi31_dense_kernels import _router_partial, shared_down

    try:
        from lightop.moe.kimi31_mono import route_and_quantize, shared_and_latent
    except ImportError:
        return None
    root = os.environ.get("HCU_KIMI31_EP4_NATIVE_DIR")
    if (not root or x.shape not in ((24, 7168), (48, 7168)) or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or not x.is_cuda or torch.version.hip is None
            or torch.are_deterministic_algorithms_enabled()
            or not torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx938")):
        return None
    weight = model.gate.weight
    bias = model.gate.e_score_correction_bias
    shared = model.shared_experts
    g, l, d = shared.gate_up_proj, model.routed_expert_down_proj, shared.down_proj
    act = shared.act_fn
    if (weight.shape != (896, 7168) or weight.dtype != torch.bfloat16
            or not weight.is_contiguous() or weight.device != x.device
            or bias is None or bias.shape != (896,) or not bias.is_contiguous()
            or bias.device != x.device or bias.dtype != torch.float32
            or not d.input_is_parallel or type(act).__name__ != "SituAndMul"
            or act.beta != 4.0 or act.linear_beta != 25.0
            or not _qualified(g, x.device, 384, 7168)
            or not _qualified(l, x.device, 3584, 7168)
            or not _qualified(d, x.device, 7168, 192)):
        return None
    m = x.shape[0]
    tmp = torch.empty((8, m, 896), dtype=torch.float32, device=x.device)
    _router_partial[(14, 1, 8)](
        x, weight, tmp, m, 32 if m == 24 else 64, 64, 128, 8, num_warps=4, num_stages=2
    )
    front = route_and_quantize(tmp, bias, x, root)
    if front is None:
        return None
    logits, weights, ids, q, scale = front
    projected = shared_and_latent(q, scale, g.weight, g.weight_scale, l.weight, l.weight_scale, root)
    if projected is None:
        return None
    qa, sa, latent = projected
    down = shared_down(qa, d.weight, sa, d.weight_scale)
    if down is None:
        return None
    context = _routes()
    token = context.set((logits, bias, (weights, ids)))
    try:
        topk = model.topk(x, logits)
    finally:
        context.reset(token)
    return down, latent, topk
