import logging
import os
from contextvars import ContextVar


_flat_ag_scope = ContextVar("kimi31_flat_dp_rccl_ag", default=False)
_target_validated = False
_logged_rows = set()


def _enabled():
    return os.environ.get("HCU_KIMI31_FLAT_DP_GATHER", "0") == "1"


def _is_target(model_runner):
    if getattr(model_runner, "is_draft_worker", False):
        return False
    config = getattr(getattr(model_runner, "model_config", None), "hf_config", None)
    return "KimiK31ForConditionalGeneration" in (getattr(config, "architectures", None) or ())


def _validate_runtime():
    import torch
    from sglang.srt.runtime_context import get_exec, get_flags, get_parallel, get_spec
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    parallel, execution, spec = get_parallel(), get_exec(), get_spec()
    checks = (
        (torch.version.hip is not None, "HIP runtime"),
        ((parallel.tp_size,parallel.attn_tp_size,parallel.moe_ep_size) in ((32,8,4),(16,4,16)), "Kimi TP/attention TP/EP"),
        (parallel.attn_dp_size == 4, "attention DP4"),
        (parallel.attn_cp_size == 1, "CP1"),
        (parallel.attn_dp_enabled, "attention DP enabled"),
        (get_moe_a2a_backend().is_none(), "public MoE A2A none"),
        (execution.comm.boundary_reduction == "ar", "boundary_reduction=ar"),
        (not parallel.enable_layernorm_sp, "LayerNorm SP disabled"),
        (not parallel.enable_attn_tp_input_scattered, "input-scattered disabled"),
        (parallel.enable_dp_lm_head, "DP LM head enabled"),
        (not execution.overlap.enable_two_batch_overlap, "two-batch overlap disabled"),
        (not get_flags().capture.enable_torch_compile, "torch compile disabled"),
        (str(spec.speculative_algorithm).upper() == "DSPARK", "DSpark"),
        ((spec.speculative_dspark_block_size, spec.speculative_num_draft_tokens)
         in ((5, 6), (7, 8)), "DSpark 5/6 or 7/8"),
        (os.environ.get("SGLANG_RAGGED_VERIFY_MODE", "static") == "static", "static verify"),
    )
    failed = [name for valid, name in checks if not valid]
    if failed:
        raise RuntimeError("Unqualified Kimi flat DP configuration: " + ", ".join(failed))
    return parallel


def _qualify_target(model_runner):
    global _target_validated
    if not _enabled() or not _is_target(model_runner):
        return False
    if not model_runner.spec_algorithm.is_dspark():
        raise RuntimeError("Kimi flat DP requires the target DSpark runner")
    _validate_runtime()
    _target_validated = True
    return True


def around_batch_sizes(original, model_runner, captured_req_width=1, *, gathered_buffer_required=None):
    if not _qualify_target(model_runner):
        return original(model_runner, captured_req_width, gathered_buffer_required=gathered_buffer_required)
    from sglang.srt.runtime_context import get_spec
    if captured_req_width != get_spec().speculative_num_draft_tokens:
        raise RuntimeError("Kimi flat DP capture width differs from the verifier")
    captures, compiles = original(model_runner, captured_req_width, gathered_buffer_required=False)
    minimum = int(os.environ.get("HCU_KIMI31_FLAT_DP_MIN_BS", "1"))
    if minimum not in (1,2):
        raise RuntimeError("Unqualified Kimi target minimum graph batch")
    captures = [size for size in captures if size >= minimum]
    compiles = [size for size in compiles if size >= minimum]
    if not captures:
        raise RuntimeError("No qualified Kimi target graph batch")
    return captures, compiles


def around_sequence_sharded(original, model_runner, num_tokens):
    if _qualify_target(model_runner):
        return False
    return original(model_runner, num_tokens)


def around_dp_gather(original, global_tokens, local_tokens, forward_batch, is_partial):
    if not _enabled() or not forward_batch.forward_mode.is_target_verify():
        return original(global_tokens, local_tokens, forward_batch, is_partial)
    from sglang.srt.runtime_context import get_spec
    width = get_spec().speculative_num_draft_tokens
    rows = local_tokens.shape[0]
    from sglang.srt.runtime_context import get_parallel
    aligned = rows % get_parallel().attn_tp_size == 0
    if aligned and (is_partial or rows <= 0 or rows > 32 * width or rows % width
                    or not _target_validated or forward_batch.attn_tp_sequence_sharded
                    or forward_batch.dp_padding_mode is None
                    or not forward_batch.dp_padding_mode.is_max_len()):
        return original(global_tokens, local_tokens, forward_batch, is_partial)
    if not _target_validated:
        raise RuntimeError("Kimi flat DP target must be validated before gather")
    parallel = _validate_runtime()
    if (local_tokens.ndim != 2 or global_tokens.ndim != 2
            or rows <= 0 or rows % width != 0
            or local_tokens.shape[1] != 7168
            or global_tokens.shape != (local_tokens.shape[0] * 4, 7168)
            or not local_tokens.is_cuda or not global_tokens.is_cuda
            or not local_tokens.is_contiguous() or not global_tokens.is_contiguous()
            or local_tokens.dtype != global_tokens.dtype or local_tokens.device != global_tokens.device
            or local_tokens.numel() % 8 != 0
            or forward_batch.attn_tp_sequence_sharded
            or not forward_batch.dp_padding_mode.is_max_len()):
        if aligned:
            return original(global_tokens, local_tokens, forward_batch, is_partial)
        raise RuntimeError("Unqualified Kimi flat DP tensor/metadata contract")
    counts = getattr(forward_batch, "global_num_tokens_padded_cpu", None)
    if counts is None:
        counts = forward_batch.global_num_tokens_cpu
    if counts != [rows] * 4 or forward_batch.global_dp_buffer_len != rows * 4:
        if aligned:
            return original(global_tokens, local_tokens, forward_batch, is_partial)
        raise RuntimeError("Kimi flat DP requires four equal padded DP slots")
    if rows not in _logged_rows:
        logging.getLogger(__name__).info(
            "Kimi31 flat DP gather rows=%d hidden=7168 chunk_elements=%d",
            rows, local_tokens.numel() // parallel.attn_tp_size,
        )
        _logged_rows.add(rows)
    if not is_partial and rows <= 32 * width and os.environ.get('HCU_KIMI31_EP4_NATIVE_DIR'):
        import torch
        import importlib.util
        from importlib.machinery import EXTENSION_SUFFIXES
        from pathlib import Path
        comm = getattr(parallel.tp_group, 'ca_comm', None)
        path = Path(os.environ['HCU_KIMI31_EP4_NATIVE_DIR']) / ('kimi_spread32' + EXTENSION_SUFFIXES[0])
        if (not getattr(comm, 'disabled', True) and comm.transport == 'fabric' and comm.world_size == 32
                and comm.rank == parallel.tp_rank
                and comm.rank % 8 == parallel.attn_tp_rank and local_tokens.dtype == torch.bfloat16
                and local_tokens.data_ptr() % 16 == global_tokens.data_ptr() % 16 == 0
                and torch.cuda.get_device_properties(local_tokens.device).gcnArchName.startswith("gfx938")
                and comm._pool["input"].max_size >= local_tokens.numel() * 2
                and path.is_file()
                and local_tokens.untyped_storage().data_ptr() != global_tokens.untyped_storage().data_ptr()):
            if not hasattr(comm, '_kimi_spread32'):
                spec = importlib.util.spec_from_file_location('kimi_spread32', path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.inspect_handle(comm._ptr, comm._pool['input'].data_ptr, comm.rank)
                comm._kimi_spread32 = module
            if rows not in (6, 12) and getattr(comm._kimi_spread32, "max_local_rows", 0) < rows:
                if aligned:
                    return original(global_tokens, local_tokens, forward_batch, is_partial)
            else:
                return _spread(comm, local_tokens, global_tokens, rows)
    if aligned:
        return original(global_tokens, local_tokens, forward_batch, is_partial)
    return _flat_scatter(parallel, global_tokens, local_tokens, is_partial)


def _spread(comm, local_tokens, global_tokens, rows):
    import torch
    staging = comm._pool['input']
    if rows in (6, 12):
        if not hasattr(comm, "_kimi_push32"):
            from pathlib import Path
            from importlib.machinery import EXTENSION_SUFFIXES
            from importlib import util
            path = Path(os.environ["HCU_KIMI31_EP4_NATIVE_DIR"]) / ("kimi_push32" + EXTENSION_SUFFIXES[0])
            if path.is_file() and not torch.cuda.is_current_stream_capturing():
                spec = util.spec_from_file_location("kimi_push32", path)
                native = util.module_from_spec(spec)
                spec.loader.exec_module(native)
                native.inspect_handle(comm._ptr, staging.data_ptr, comm.rank)
                comm._kimi_push32 = native
        if hasattr(comm, "_kimi_push32"):
            comm._kimi_push32.push32(
                comm._ptr, local_tokens.data_ptr(), global_tokens.data_ptr(), local_tokens.numel(),
                staging.data_ptr, staging.max_size, torch.cuda.current_stream(local_tokens.device).cuda_stream,
                comm.rank, 24, 1024,
            )
            if ("push", rows) not in _logged_rows:
                logging.getLogger(__name__).info("Kimi31 TP32 push gather rows=%d", rows)
                _logged_rows.add(("push", rows))
            return
    blocks = 32 if rows <= 8 else 24 if rows <= 12 else 64
    comm._kimi_spread32.spread32(
        comm._ptr, local_tokens.data_ptr(), global_tokens.data_ptr(), local_tokens.numel(),
        staging.data_ptr, staging.max_size, torch.cuda.current_stream(local_tokens.device).cuda_stream,
        comm.rank, blocks, 512,
    )
    if ("spread", rows) not in _logged_rows:
        logging.getLogger(__name__).info("Kimi31 TP32 spread gather rows=%d", rows)
        _logged_rows.add(("spread", rows))


def _flat_scatter(parallel, global_tokens, local_tokens, is_partial):
    if not is_partial and parallel.attn_tp_rank != 0:
        local_tokens.fill_(0)
    flat_local = local_tokens.view(-1)
    shard = flat_local.tensor_split(parallel.attn_tp_size)[parallel.attn_tp_rank]
    if os.environ.get('HCU_KIMI31_FLAT_NATIVE_RS', '0') == '1':
        import torch
        shard = torch.empty_like(shard)
    parallel.attn_tp_group.reduce_scatter_tensor(shard, flat_local)
    token = _flat_ag_scope.set(True)
    try:
        parallel.tp_group.all_gather_into_tensor(global_tokens.view(-1), shard)
    finally:
        _flat_ag_scope.reset(token)


def around_flat_ag(original, group, output, input):
    if not _flat_ag_scope.get():
        return original(group, output, input)
    parallel = _validate_runtime()
    if parallel.tp_size == 16:
        return original(group, output, input)
    if (group is not parallel.tp_group or group.world_size != 32
            or input.ndim != 1 or output.ndim != 1
            or output.numel() != input.numel() * 32
            or not input.is_contiguous() or not output.is_contiguous()):
        raise RuntimeError("Unqualified Kimi flat DP RCCL all-gather")
    from hcu_sglang.private_fractional_ag32 import try_all_gather
    if try_all_gather(group, output, input):
        return None
    communicator = group.get_available_pynccl_comm()
    if communicator is not None:
        with communicator.change_state(enable=True):
            communicator.all_gather(output, input)
    else:
        from sglang.srt.distributed.utils import all_gather_single
        all_gather_single(output, input, group=group.device_group)


def register_hooks():
    if not _enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.runner.base_cuda_graph_runner.get_batch_sizes_to_capture",
        around_batch_sizes, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.attn_tp_sequence_sharded",
        around_sequence_sharded, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.dp_attention._dp_gather_via_all_gather",
        around_dp_gather, HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.GroupCoordinator._all_gather_into_tensor",
        around_flat_ag, HookType.AROUND,
    )
