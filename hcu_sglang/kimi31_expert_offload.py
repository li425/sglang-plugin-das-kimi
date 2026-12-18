"""Keep Kimi's post-load dense projections resident during CPU offload."""


def around_resident_parameter_ids(original, module):
    from sglang.srt.models.kimi_k3 import KimiK3DecoderLayer, KimiK3MoE

    resident = original(module)
    if not isinstance(module, KimiK3DecoderLayer):
        return resident

    if isinstance(module.mlp, KimiK3MoE):
        expert_ids = {id(parameter) for parameter in module.mlp.experts.parameters()}
    else:
        expert_ids = set()

    # Kimi builds merged projection views after the offloader chooses weights.
    # functional_call replaces parameters but cannot replace those cached views.
    resident.update(
        id(parameter) for parameter in module.parameters()
        if id(parameter) not in expert_ids
    )
    return resident


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.offloader._get_resident_parameter_ids",
        around_resident_parameter_ids,
        HookType.AROUND,
    )
