"""SGLang plugin hooks for Kimi K3.1 MORI-EP and TP4 decode optimizations."""

import logging
import os

log = logging.getLogger(__name__)
_REGISTERED = False


def get_method(original, config, layer, prefix):
    from hcu_sglang.kimi31_ep_moe import around_get_quant_method
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    if isinstance(layer, DeepEPMoE):
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_deepep_mode
        if get_moe_a2a_backend().is_mori():
            if not get_deepep_mode().enable_low_latency():
                raise RuntimeError("K31 MORI requires low_latency mode")
            from hcu_sglang.kimi31_mori.experts import K31MoriW4A8
            return K31MoriW4A8(config)
    return around_get_quant_method(original, config, layer, prefix)


def dispatcher(original, moe_runner_config, quant_method):
    if not getattr(quant_method, "k31_mori", False):
        return original(moe_runner_config, quant_method)
    from hcu_sglang.kimi31_mori.experts import K31MoriDispatcher
    return K31MoriDispatcher(moe_runner_config)


def layer_init(original, self, *args, **kw):
    value = original(self, *args, **kw)
    if getattr(self.quant_method, "k31_mori", False):
        self.deprecate_flag = False
    return value


def run_core(original, self, dispatch_output, *args, **kwargs):
    if not getattr(self.quant_method, "k31_mori", False):
        return original(self, dispatch_output, *args, **kwargs)
    return self.quant_method.apply(self, dispatch_output)


def clear_caches() -> None:
    from hcu_sglang.kimi31_mori import flash24, kda24_planning, route4_gate, router8_mapped
    kda24_planning.clear()
    route4_gate.clear()
    router8_mapped.clear()
    flash24.clear()


def prepare_model_runner(model_runner) -> None:
    if os.environ.get("K31_MORI_PLUGIN") != "1" or os.environ.get("HCU_KIMI31_MORI_PREPARE", "1") == "0":
        return
    if getattr(model_runner, "is_draft_worker", False):
        return
    archs = getattr(getattr(getattr(model_runner, "model_config", None), "hf_config", None), "architectures", None) or ()
    if not any("KimiK3" in str(a) for a in archs):
        return
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    if (p.tp_size, p.attn_dp_size, p.attn_tp_size, p.moe_ep_size) != (16, 4, 4, 16):
        return
    from hcu_sglang.kimi31_mori import kda24_planning, route4_prepare, router8_mapped, select12, snap24
    kda24_planning.prepare(model_runner)
    if route4_prepare.setup(model_runner):
        router8_mapped.prepare(model_runner)
    select12.op()
    snap24.load()


def _after_load_model(result, self, *args, **kwargs):
    prepare_model_runner(self)
    return result


def register_hooks() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("K31_MORI_PLUGIN") != "1":
        return
    if os.environ.get("HCU_KIMI31_DEEPEP") == "1" or os.environ.get("HCU_KIMI31_ETP") == "1":
        raise RuntimeError("K31 MORI requires exclusive ownership of the checkpoint and expert hooks")

    from hcu_sglang.kimi31_mori._native import hip3_config_path
    if os.environ.get("HCU_KIMI31_MORI_HIP3_CONFIG", "1") != "0":
        cfg_path = hip3_config_path()
        if cfg_path.is_file():
            os.environ.setdefault("HIPBLASLT_TUNING_OVERRIDE_FILE", str(cfg_path))

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.kimi31_checkpoint import install_checkpoint_loader
    from hcu_sglang.kimi31_mori import flash24, link_tp4, route4_sched, router8_mapped, tp4

    install_checkpoint_loader()

    moe_base = "sglang.srt.layers.moe."
    around_hooks = [
        ("hcu_sglang.layers.quantization.slimquant_w4a8_marlin.SlimQuantW4A8Int8MarlinConfig.get_quant_method", get_method),
        (moe_base + "fused_moe_triton.layer.create_moe_dispatcher", dispatcher),
        (moe_base + "ep_moe.layer.DeepEPMoE.__init__", layer_init),
        (moe_base + "ep_moe.layer.DeepEPMoE.run_moe_core", run_core),
        ("sglang.srt.distributed.parallel_state.GroupCoordinator.reduce_scatter_tensor", tp4.around_reduce_scatter_tensor),
        ("sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather_into_tensor", tp4.around_all_gather_into_tensor),
        ("sglang.srt.layers.layer_boundary.prepare._attn_tp_reduce_scatter_update_read", link_tp4.around_attn_tp_reduce_scatter_update_read),
        ("sglang.srt.models.kimi_k3.KimiK3MoE._gather_shared_expert_inputs", link_tp4.around_gather_shared_expert_inputs),
        ("sglang.srt.models.kimi_k3.KimiK3MoE._forward_unfused", route4_sched.around_forward_unfused),
        ("sglang.srt.layers.moe.topk._post_process_topk_ids", router8_mapped.around_post_process_topk_ids),
        ("sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._call_flash_mla_with_kvcache", flash24.around_flash_mla_with_kvcache),
    ]
    for target, fn in around_hooks:
        HookRegistry.register(target, fn, HookType.AROUND)

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
        _after_load_model,
        HookType.AFTER,
    )

    _REGISTERED = True
    log.info("K31 MORI plugin registration complete")
