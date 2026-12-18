"""Use SGLang's pipelined CPU offloader for Kimi's routed experts."""
import os


def around_wrap_modules(original, offloader, modules, submodule_accessor=None,
                        whitelist_param_names_creator=None):
    from sglang.srt.models.kimi_k3 import KimiK3DecoderLayer, KimiK3MoE

    if offloader.mode != "cpu" or submodule_accessor is not None or whitelist_param_names_creator is not None:
        return original(offloader, modules, submodule_accessor, whitelist_param_names_creator)

    def expert_submodule(layer):
        if not isinstance(layer, KimiK3DecoderLayer) or not isinstance(layer.mlp, KimiK3MoE):
            raise ValueError("Kimi expert prefetch selected a layer without routed experts")
        return layer.mlp.experts

    def expert_parameter_names(experts):
        return [name for name, _ in experts.named_parameters(recurse=False)]

    if os.environ.get("HCU_KIMI31_EXPERT_PREFETCH_STAGGER") == "1":
        from hcu_sglang.kimi31_staggered_expert_prefetch import wrap_staggered

        return wrap_staggered(offloader, modules, expert_submodule, expert_parameter_names)
    return original(offloader, modules, expert_submodule, expert_parameter_names)


def after_wait_for_weights(tensors, offloader):
    if offloader.mode != "cpu":
        return
    import torch

    if not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream()
        for tensor in tensors.values():
            # Async copies allocate on the transfer stream. The expert GEMMs
            # can still read them after the forward drops its Python references.
            tensor.record_stream(stream)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    prefix = "sglang.srt.layers.offloader"
    HookRegistry.register(
        f"{prefix}.OffloaderV2.wrap_modules", around_wrap_modules, HookType.AROUND,
    )
    HookRegistry.register(
        f"{prefix}._ModuleOffloader.wait_and_get_device_tensors",
        after_wait_for_weights, HookType.AFTER,
    )
