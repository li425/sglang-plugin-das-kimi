"""MORI standard MoE adapter for SP rows. One communicator and registered buffer per process."""

import logging
import os
from functools import lru_cache
from typing import NamedTuple
import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.token_dispatcher.moriep import MoriEPLLCombineInput
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import SlimQuantW4A8Int8MarlinMoEMethod
from hcu_sglang.kimi31_mori import runtime
from hcu_sglang.kimi31_mori._native import trace_used
from hcu_sglang.kimi31_mori.activation_rows import compact
from hcu_sglang.kimi31_mori.padding import shape_inputs

log = logging.getLogger(__name__)


class Packed(NamedTuple):
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    masked_m: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    expected_m: int

    @property
    def format(self):
        return DispatchOutputFormat.DEEPEP_LL


@lru_cache(maxsize=1)
def shared(group):
    p = get_parallel()
    if (p.tp_size, p.attn_dp_size, p.attn_tp_size, p.moe_ep_size, p.moe_tp_size) != (16, 4, 4, 16, 1):
        raise ValueError("requires DP4 TP4 EP16")
    if dist.get_rank() != p.tp_rank or p.tp_rank != p.moe_ep_rank:
        raise ValueError("rank order differs")
    if (os.environ.get("MORI_CHUNKED_SYNC_IMPL"), os.environ.get("MORI_CHUNKED_SYNC_COMBINE_MODE")) != ("1", "uncached"):
        raise RuntimeError("Unexpected MORI combine mode or dispatch implementation")
    runtime.initialize(group)
    op, out = runtime.new_op(group, 16)
    log.info(
        "K31 MORI initialized impl=1 mode=uncached ep=%d tp=%d rank=%d registered=%s",
        p.moe_ep_size, p.attn_tp_size, p.tp_rank, tuple(out.shape),
    )
    return op, out


class K31MoriDispatcher(BaseDispatcher):
    def __init__(self, cfg):
        super().__init__()
        if (cfg.num_experts, cfg.num_local_experts, cfg.hidden_size, cfg.top_k) != (896, 56, 3584, 16):
            raise ValueError("K31 MORI expert shape mismatch")
        if cfg.activation != "situ" or cfg.apply_router_weight_on_input:
            raise ValueError("K31 MORI requires SiTU and output weighting")
        self.op, self.buf = shared(get_parallel().tp_group.cpu_group)
        self.busy = False
        self.expert_mask_gpu = None
        self.runner_backend = cfg.runner_backend

    def dispatch(self, hidden_states, topk_output):
        if self.busy:
            raise RuntimeError("MORI dispatch and combine must be paired")
        x = hidden_states
        ids = topk_output.topk_ids.int().contiguous()
        w = topk_output.topk_weights.float().contiguous()
        n = x.shape[0]
        graph = torch.cuda.is_current_stream_capturing()
        x, ids, w = shape_inputs(x, ids, w, graph)
        trace_used("pad_geometry")
        self.n = n
        rec, cnt, _ = runtime.dispatch(self.op, x.contiguous(), ids, w)
        self.busy = True
        return Packed(rec[0], rec[1], cnt, ids, w, (x.shape[0] * 16 * 16 + 895) // 896)

    def combine(self, combine_input):
        if not self.busy or self.buf.data_ptr() != combine_input.hidden_states.data_ptr():
            raise RuntimeError("MORI registered output does not match active dispatch")
        y = runtime.combine(self.op, self.buf, combine_input.topk_ids, combine_input.topk_weights)
        self.busy = False
        # For this verify shape the sole consumer is RMSNorm on the same
        # stream, before any later layer can reuse the single MORI output.
        if self.n == 3 and torch.cuda.is_current_stream_capturing():
            trace_used("consume_direct")
            return y[:3]
        return y[: self.n].clone()


_seen = set()


class K31MoriW4A8(FusedMoEMethodBase):
    k31_mori = True
    create_weights = SlimQuantW4A8Int8MarlinMoEMethod.create_weights

    def __init__(self, quant_config):
        self.quant_config = quant_config

    def create_moe_runner(self, layer, moe_runner_config):
        if moe_runner_config.activation != "situ" or moe_runner_config.apply_router_weight_on_input:
            raise ValueError("K31 MORI requires SiTU and output router weighting")
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def process_weights_after_loading(self, layer):
        from deepgemm import pack_w4a8_moe_hipc_weight

        self.quant_config.normalize_checkpoint_weights(layer)
        for prefix, shape in (("w13", (56, 6144, 1792)), ("w2", (56, 3584, 1536))):
            key = prefix + "_weight"
            orig = getattr(layer, key).data
            s = getattr(layer, key + "_scale")
            if tuple(orig.shape) != shape or orig.dtype != torch.int8 or orig.device.type != "cuda" or tuple(s.shape) != (*shape[:2], 1) or s.dtype != torch.float32:
                raise RuntimeError(f"MORI weight layout mismatch {key} {orig.shape} {s.shape}")
            setattr(layer, key, torch.nn.Parameter(pack_w4a8_moe_hipc_weight(orig), requires_grad=False))
        if layer.layer_id in (1, 92):
            log.info("K31 MORI HIPC prepared layer=%s", layer.layer_id)

    def apply(self, layer, dispatch_output):
        from deepgemm import m_grouped_w4a8_gemm_nt_masked_hipc as gemm

        if not isinstance(dispatch_output, Packed):
            raise TypeError("K31 MORI expected packed experts")
        d = dispatch_output
        c = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 7} if d.topk_ids.shape[0] == 3 else None
        mid = d.hidden_states.new_empty((56, 256, 6144), dtype=torch.bfloat16)
        gemm((d.hidden_states, d.hidden_states_scale), (layer.w13_weight, layer.w13_weight_scale), mid, d.masked_m, d.expected_m, config=c)
        q = compact(mid, d.masked_m, 16)
        trace_used("situ_rows")
        if c is not None:
            trace_used("gemm3")
        out = layer.dispatcher.buf
        gemm(q, (layer.w2_weight, layer.w2_weight_scale), out, d.masked_m, d.expected_m, config=c)
        key = (int(layer.layer_id), int(d.topk_ids.shape[0]), bool(torch.cuda.is_current_stream_capturing()))
        if key not in _seen:
            _seen.add(key)
            if key[0] in (1, 92):
                log.info("K31 MORI hit layer=%d rows=%d capture=%s", *key)
        return MoriEPLLCombineInput(out, d.topk_ids, d.topk_weights)
