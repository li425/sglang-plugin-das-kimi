"""Experimental packing of routed-expert DMA windows for Kimi Prefill."""
import logging
import os

logger = logging.getLogger(__name__)


def wrap_staggered(offloader, modules, expert_submodule, expert_parameter_names):
    """Distribute the same two offloaded layers in every five local layers."""
    from sglang.srt.layers.offloader import (
        _get_resident_parameter_ids,
        _hook_module_forward_for_offloader,
        _ModuleOffloader,
        get_stream,
    )

    if (offloader.group_size, offloader.num_in_group) != (5, 2):
        raise ValueError("Staggered Kimi expert prefetch requires two offloaded layers per five")
    if offloader.offloaders:
        raise ValueError("Expert offloaders are already configured")

    layer_offloader = _ModuleOffloader
    if os.getenv("HCU_KIMI31_EXPERT_PREFETCH_INDEPENDENT_COPY") == "1":
        import torch

        class IndependentCopyOffloader(_ModuleOffloader):
            def start_onload(self):
                # Keep the first DMA and graph-capture behavior on the SGLang path.
                if (not getattr(self, "_kimi_prefetch_started", False)
                        or torch.cuda.is_current_stream_capturing()):
                    self._kimi_prefetch_started = True
                    return super().start_onload()
                # The CPU source is immutable after load. The consumer still waits
                # for this copy event and records the compute stream before reading
                # the device buffer, so allocator reuse does not require the copy
                # stream to wait for all previously enqueued compute.
                with torch.cuda.stream(self.alt_stream):
                    self._device_tensors = self._create_device_tensors()
                    self._load_event = torch.cuda.Event()
                    self._load_event.record()

        layer_offloader = IndependentCopyOffloader
        logger.info("Kimi staggered expert prefetch permits independent steady-state DMA")

    layers, expert_layers = [], []
    copy_stream = get_stream("offload")
    for index, layer in enumerate(modules):
        layers.append(layer)
        if index % 5 not in (2, 4):
            continue
        experts = expert_submodule(layer)
        offloader.offloaders.append(layer_offloader(
            mode=offloader.mode,
            module=experts,
            alt_stream=copy_stream,
            whitelist_param_names=expert_parameter_names(experts),
            resident_parameter_ids=_get_resident_parameter_ids(layer),
        ))
        expert_layers.append((index, experts))

    if not expert_layers:
        raise ValueError("No Kimi expert layers were selected for offload")
    for offload_index, (_, experts) in enumerate(expert_layers):
        _hook_module_forward_for_offloader(
            index=offload_index, module=experts, offloaders=offloader.offloaders,
            prefetch_step=offloader.prefetch_step,
        )
    logger.info("Kimi staggered expert prefetch local layers=%s",
                [index for index, _ in expert_layers])
    return layers
