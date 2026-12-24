import importlib.util
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import torch


@lru_cache(maxsize=4)
def _load(directory):
    path = Path(directory) / ("kimi31_front_ag_mlp" + EXTENSION_SUFFIXES[0])
    spec = importlib.util.spec_from_file_location("kimi31_front_ag_mlp", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def sharded_front(model, x, comm, directory):
    from hcu_sglang.kimi31_mono_front import _qualified, _routes
    from lightop.moe.kimi31_shard import project_front_shard

    rank = comm.rank
    reg = comm._pool["input"]
    native = _load(directory)
    if not getattr(comm, "_mono_shard_checked", False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the sharded MoE before graph capture")
        native.inspect_handle(comm._ptr, reg.data_ptr, rank)
        comm._mono_shard_checked = True
    gate = model.shared_experts.gate_up_proj
    down = model.shared_experts.down_proj
    latent = model.routed_expert_down_proj
    act = model.shared_experts.act_fn
    if (x.shape != (24, 7168) or model.gate.weight.shape != (896, 7168)
            or comm.world_size != 32 or comm.transport != "fabric" or comm.disabled
            or model.gate.weight.dtype != torch.bfloat16 or not model.gate.weight.is_contiguous()
            or model.gate.weight.device != x.device or not x.is_contiguous()
            or not 0 <= rank < 32 or torch.are_deterministic_algorithms_enabled()
            or not down.input_is_parallel or type(act).__name__ != "SituAndMul"
            or act.beta != 4.0 or act.linear_beta != 25.0
            or not _qualified(gate, x.device, 384, 7168)
            or not _qualified(latent, x.device, 3584, 7168)
            or not _qualified(down, x.device, 7168, 192)):
        raise RuntimeError("Unsupported Kimi31 TP32 sharded MoE configuration")
    start = rank * 112
    qa, sa = project_front_shard(
        x, model.gate.weight.narrow(0, rank * 28, 28), gate.weight, gate.weight_scale,
        latent.weight.narrow(0, start, 112), latent.weight_scale.narrow(0, start, 112),
        reg.data_ptr, reg.max_size, directory,
    )
    logits = torch.empty((24, 896), device=x.device, dtype=torch.float32)
    routed = torch.empty((24, 3584), device=x.device, dtype=x.dtype)
    bias = model.gate.e_score_correction_bias
    if (bias.shape != (896,) or bias.dtype != torch.float32 or bias.device != x.device
            or not bias.is_contiguous()):
        raise RuntimeError("Invalid sharded gate bias")
    weights = torch.empty((24, 16), device=x.device, dtype=torch.float32)
    ids = torch.empty((24, 16), device=x.device, dtype=torch.int32)
    shared = torch.empty_like(x)
    native.exchange_mlp(
        comm._ptr, logits.data_ptr(), routed.data_ptr(), 24, reg.data_ptr,
        reg.max_size, torch.cuda.current_stream(x.device).cuda_stream, rank, 40, 2,
        bias.data_ptr(), weights.data_ptr(), ids.data_ptr(), qa.data_ptr(), down.weight.data_ptr(),
        sa.data_ptr(), down.weight_scale.data_ptr(), shared.data_ptr(), 16,
    )
    context = _routes()
    token = context.set((logits, bias, (weights, ids)))
    try:
        routes = model.topk(x, logits)
    finally:
        context.reset(token)
    return shared, routed, routes
