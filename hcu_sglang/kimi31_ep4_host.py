from __future__ import annotations

import os
from importlib import import_module
from types import FunctionType


def enabled():
    return os.environ.get("HCU_KIMI31_EP4_HOST_HOOKS") == "1"


def Indexer__fused_k_prepare_and_store(
    self,
    key_raw: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    layer_id: int,
    act_quant,
    out_cache_loc: Optional[torch.Tensor] = None,
) -> None:
    if out_cache_loc is None:
        out_cache_loc = forward_batch.out_cache_loc
    if self.skip_rope:
        if (
            torch.version.hip is not None
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.attn_cp_metadata is None
            and get_parallel().attn_dcp_size == 1
            and self.head_dim == 128
            and self.n_heads == 32
            and self.index_topk == 2048
            and key_raw.is_cuda
            and key_raw.dtype == torch.bfloat16
            and key_raw.dim() == 2
            and key_raw.shape[0] in (6, 8, 12, 16, 24, 32, 48, 64)
            and key_raw.shape[1] == 128
            and key_raw.stride(1) == 1
            and out_cache_loc is not None
            and out_cache_loc.dtype == torch.int64
            and out_cache_loc.shape == (key_raw.shape[0],)
            and out_cache_loc.is_contiguous()
            and getattr(self.k_norm, "dtype", None) == torch.float32
            and self.k_norm.elementwise_affine
            and self.k_norm.use_bias
            and self.k_norm.weight.shape == (128,)
            and self.k_norm.bias.shape == (128,)
            and self.k_norm.weight.dtype == self.k_norm.bias.dtype == torch.float32
            and self.k_norm.weight.is_contiguous()
            and self.k_norm.bias.is_contiguous()
            and self.k_norm.variance_epsilon == 1e-5
        ):
            props = torch.cuda.get_device_properties(key_raw.device)
            pool = get_token_to_kv_pool()
            storage = getattr(pool, "full_kv_pool", pool)
            if (
                props.gcnArchName.split(":")[0] == "gfx938"
                and props.multi_processor_count == 64
                and pool.index_page_size == 64
                and get_kv_shard_pool(pool) is None
                and get_kv_shard_pool(storage) is None
                and not hasattr(pool, "_is_layer_owned")
                and not hasattr(storage, "_is_layer_owned")
            ):
                cache = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                if (
                    cache.dtype == torch.uint8
                    and cache.dim() == 2
                    and cache.shape[1] == 64 * 132
                    and cache.stride(1) == 1
                    and cache.stride(0) % 4 == 0
                ):
                    from hcu_sglang import kimi31_index_k_store as sidecar

                    if hasattr(pool, "invalidate_index_buffer_for_layer"):
                        pool.invalidate_index_buffer_for_layer(layer_id)
                    sidecar.norm_and_store(
                        key_raw, cache, out_cache_loc,
                        self.k_norm.weight, self.k_norm.bias,
                        self.k_norm.variance_epsilon,
                    )
                    return
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=self.k_norm(key_raw),
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )
        return
    pool = get_token_to_kv_pool()
    page_size = pool.index_page_size
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
        return
    if (
        not _is_fp8_fnuz
        and out_cache_loc is not None
        and not dsa_shards_index_k()
        and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
    ):
        for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
            fused_k_indexer_norm_rope_store(
                key_raw if rows is None else key_raw.index_select(0, rows),
                buf,
                loc,
                self.k_norm.weight,
                self.k_norm.bias,
                self.k_norm.variance_epsilon,
                self._indexer_cos_sin_cache,
                positions if rows is None else positions.index_select(0, rows),
                page_size,
                hadamard=self.fused_indexer_hadamard,
                neox_style=self.is_neox_style,
            )
        return

    # Fallback: separate K kernel + store kernel.
    key = fused_k_indexer_norm_rope(
        key_raw,
        self.k_norm.weight,
        self.k_norm.bias,
        self.k_norm.variance_epsilon,
        self._indexer_cos_sin_cache,
        positions,
        hadamard=self.fused_indexer_hadamard,
        neox_style=self.is_neox_style,
    )
    self._store_index_k_cache(
        forward_batch=forward_batch,
        layer_id=layer_id,
        key=key,
        act_quant=act_quant,
        out_cache_loc=out_cache_loc,
    )



def _flashmla_kv_padded_heads(num_heads: int) -> int:
    """Use native heads on validated sparse MLA backends."""
    if num_heads == 12 and torch.version.hip is not None and get_parallel().attn_dcp_size == 1:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if props.gcnArchName.split(":")[0] == "gfx938" and props.multi_processor_count == 64:
            return num_heads
    if _is_cuda and get_platform().is_sm100 and 1 <= num_heads <= 128:
        from sglang.kernels.ops.attention import flash_mla_interface

        if flash_mla_interface.supports_native_heads():
            return num_heads
    if num_heads <= 64:
        return 64
    if num_heads <= 128:
        return 128
    # Keep original head count if it exceeds current padded variants.
    return num_heads



def DeepseekSparseAttnBackend__forward_flashmla_kv(
    self,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    v_head_dim: int,
    sm_scale: float,
    layer,
    metadata: DSAMetadata,
    page_table_1,
    forward_batch: ForwardBatch,
    dcp_partial: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    # dcp_partial: DCP decode, q gathered from the group attends over this
    # rank's KV shard; returns (o, lse) for the merge instead of o.
    cache_seqlens = metadata.dsa_cache_seqlens_int32
    assert metadata.flashmla_metadata is not None

    # TODO the 2nd dim is seq_len_q, need to be >1 when MTP
    num_q_heads = layer.tp_q_head_num
    target_q_heads = _flashmla_kv_padded_heads(num_q_heads)
    # q from _flashmla_kv_q may already carry the padded heads
    prepadded = q_all.dim() == 3 and q_all.shape[1] == target_q_heads
    q_all = q_all.view(
        -1, 1, target_q_heads if prepadded else num_q_heads, layer.head_dim
    )
    if prepadded:
        q_input = q_all
    elif target_q_heads != num_q_heads:
        # Pad q heads to match FlashMLA decode supported head-count variants.
        q_input = q_all.new_zeros(
            q_all.shape[0], q_all.shape[1], target_q_heads, q_all.shape[3]
        )
        q_input[:, :, :num_q_heads, :] = q_all
    else:
        q_input = q_all

    kv_cache = kv_cache.view(-1, self.physical_page_size, 1, self.kv_cache_dim)
    assert self.physical_page_size == 64, "only page size 64 is supported"

    if not self.dsa_kv_cache_store_fp8:
        # inefficiently quantize the whole cache
        kv_cache = quantize_k_cache(kv_cache, scale_ue8m0=self.kv_scale_ue8m0)

    topk_length = None
    tile_scheduler_metadata = metadata.flashmla_metadata.flashmla_metadata
    num_splits = metadata.flashmla_metadata.num_splits
    if dcp_partial:
        # the indexer's local slots and their counts
        topk_length = metadata.dcp_topk_length
        pad = page_table_1.shape[0] - topk_length.shape[0]
        if pad > 0:  # padded rows (DP / attention-TP padding) select nothing
            topk_length = torch.nn.functional.pad(topk_length, (0, pad))
        if get_platform().is_sm90:
            # SM90 needs static top-k; -1 padding masks nonlocal keys.
            topk_length = None
        num_splits = None
    indices = page_table_1.unsqueeze(1)
    assert (
        indices.shape[-1] == self.dsa_index_topk
    )  # requirement of FlashMLA decode kernel
    if dcp_partial:
        tile_scheduler_metadata = self._dcp_flashmla_sched_meta(
            q_input, indices, topk_length
        )

    plan = None
    if not dcp_partial:
        plan = _plan_live_rows(
            q_input.shape[0], cache_seqlens.shape[0], forward_batch
        )
        q_input, indices = _apply_q_row_plan(plan, q_input, indices)

    if target_q_heads == 12 and torch.version.hip is not None:
        # Keep H64 metadata usable by a graph rollback. FlashMLA scheduler
        # metadata is mutable and captures the first call's input shape.
        native_schedules = getattr(tile_scheduler_metadata, "_hcu_native_schedules", None)
        if native_schedules is None:
            native_schedules = {}
            tile_scheduler_metadata._hcu_native_schedules = native_schedules
        geometry = (tuple(q_input.shape), tuple(kv_cache.shape), indices.shape[-1], v_head_dim)
        native_schedule = native_schedules.get(geometry)
        if native_schedule is None:
            native_schedule = self._call_get_mla_metadata()[0]
            native_schedules[geometry] = native_schedule
        tile_scheduler_metadata = native_schedule
        num_splits = None

    o, lse = self._call_flash_mla_with_kvcache(
        q=q_input,
        k_cache=kv_cache,
        cache_seqlens=cache_seqlens,
        head_dim_v=v_head_dim,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=num_splits,
        topk_length=topk_length,
        softmax_scale=sm_scale,
        indices=indices,
        # doc says it is not used, but if pass in None then error
        block_table=torch.empty(
            (q_input.shape[0], 0), dtype=torch.int32, device=q_all.device
        ),
        is_fp8_kvcache=True,
        kv_format=self.flashmla_kv_format,
    )
    if target_q_heads != num_q_heads:
        o = o[:, :, :num_q_heads, :]
    if not dcp_partial:
        return _restore_live_rows(o, plan)

    # Partial result for the DCP merge: [T, H, D] and its natural-log LSE
    # [T, H], both views into the padded kernel output. A row with no local
    # key gets an LSE of +inf, which the DCP combine kernels treat as -inf.
    o = o.view(-1, num_q_heads, v_head_dim)
    lse = lse.view(-1, lse.shape[1])[:, :num_q_heads]
    return o, lse



def KDAAttnBackend__forward_target_verify(
    self,
    layer: RadixLinearAttention,
    forward_batch: ForwardBatch,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
):
    """MTP / speculative-decode verify (topk=1), mirroring the GDN backend.

    Conv1d runs per draft token with intermediate-window checkpointing; the
    SSM verify kernel writes each draft token's post-state into the
    speculative `intermediate_ssm` scratch so the central post-verify rollback
    (update_mamba_state_after_mtp_verify) can commit the accepted-length state.
    """
    if mixed_qkv.shape[0] == 0:
        return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))
    fm = self.forward_metadata
    seq_len = mixed_qkv.shape[0]
    query_start_loc = fm.query_start_loc
    cache_indices = fm.mamba_cache_indices
    retrieve_next_token = fm.retrieve_next_token
    retrieve_next_sibling = fm.retrieve_next_sibling
    retrieve_parent_token = fm.retrieve_parent_token

    mamba_cache_params = self.state_layer_cache(layer.layer_id)
    conv_states = mamba_cache_params.conv[0]
    ssm_states = mamba_cache_params.temporal
    intermediate_state_cache = getattr(mamba_cache_params, "intermediate_ssm", None)
    # ReplaySSM: intermediate_ssm is intentionally None (the ring + commit-time
    # fold replace the per-step snapshots). Pass None to the verify kernel so it
    # skips the write (CACHE_INTERMEDIATE_STATES=False); the output is unaffected.
    replayssm_rawv = getattr(mamba_cache_params, "replayssm_rawv", None)
    replayssm_on = replayssm_rawv is not None
    if intermediate_state_cache is None and not replayssm_on:
        raise RuntimeError(
            "KDA target_verify requires a speculative mamba cache "
            "(MambaPool.SpeculativeState); none found."
        )
    # ReplaySSM: the verify kernel writes the ring (CACHE_RING) and skips
    # per-step snapshots; commit folds the ring. Under a ragged layout, row i
    # writes ring steps [0, verify_lens[i]) and commit folds at most commit_lens.
    replayssm_rawk = replayssm_g = replayssm_beta = None
    ring_kwargs = {}
    if replayssm_on:
        replayssm_rawk = mamba_cache_params.replayssm_rawk
        replayssm_g = mamba_cache_params.replayssm_g
        replayssm_beta = mamba_cache_params.replayssm_beta
        ring_kwargs = dict(
            cache_ring=True,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
        )
        # A request-scoped ring (unified memory, or host-only checkpoints)
        # has rows of its own, resolved with the forward's metadata; a slot
        # ring keeps writing at h0_indices.
        if self.state_pool is not None and self.state_pool.replayssm_request_ring:
            ring_indices = fm.replayssm_ring_indices
            assert ring_indices is not None, "request-scoped ring without rows"
            ring_kwargs["ring_indices"] = ring_indices
    intermediate_conv_window_cache = mamba_cache_params.intermediate_conv_window[0]
    intermediate_state_indices = select_verify_intermediate_state_indices(
        self.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
        self.req_to_token_pool.size,
    )

    draft_token_num = forward_batch.spec_info.draft_token_num
    ragged_layout = forward_batch.ragged_verify_layout
    if self._can_run_dspark_cutedsl_mtp(
        layer=layer,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        draft_token_num=draft_token_num,
        ragged_layout=ragged_layout,
        conv_states=conv_states,
        ssm_states=ssm_states,
        intermediate_state_cache=intermediate_state_cache,
        intermediate_conv_window_cache=intermediate_conv_window_cache,
        retrieve_parent_token=retrieve_parent_token,
        replayssm_rawv=replayssm_rawv,
    ):
        return self._run_dspark_cutedsl_mtp(
            layer=layer,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            conv_states=conv_states,
            ssm_states=ssm_states,
            intermediate_state_cache=intermediate_state_cache,
            intermediate_conv_window_cache=intermediate_conv_window_cache,
            intermediate_state_indices=intermediate_state_indices,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=mamba_cache_params.replayssm_rawk,
            replayssm_g=mamba_cache_params.replayssm_g,
            replayssm_beta=mamba_cache_params.replayssm_beta,
            replayssm_ring_indices=ring_kwargs.get("ring_indices"),
        )
    if ragged_layout is None:
        batch_size = seq_len // draft_token_num
        conv_state_indices = cache_indices[:batch_size]
        # Kimi K3.1 HCU H12/BF16 target verify experimental fusion.
        # The existing acceptance epilogue consumes complete BF16 snapshots.
        if (
            draft_token_num in (6, 8)
            and batch_size in (
                (1, 2, 3, 4, 6) if draft_token_num == 6
                else (1, 2, 3, 4, 5, 6, 7, 8, 11)
            )
            and layer.num_q_heads == layer.num_k_heads == layer.num_v_heads == 12
            and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim == 128
            and layer.lower_bound == -5.0
            and layer.bias is None
            and self.accept_lens_pool is None
            and not replayssm_on
            and retrieve_next_token is None
            and retrieve_next_sibling is None
            and retrieve_parent_token is None
            and mixed_qkv.is_cuda
            and torch.version.hip is not None
            and intermediate_state_cache is not None
        ):
            from hcu_sglang import kimi31_kda_snapshot as port

            output = port.try_snapshot_verify(
                mixed_qkv,
                layer.conv_weights,
                conv_states,
                conv_state_indices,
                intermediate_conv_window_cache,
                intermediate_state_indices[:batch_size],
                a,
                b,
                layer.A_log,
                layer.dt_bias,
                ssm_states,
                intermediate_state_cache,
            )
            if output is not None:
                return output

        # Fused chain-verify fast path: one kernel replaces the transpose-copy +
        # conv1d + transpose-copy + recurrence sequence. Chain (topk==1) only --
        # retrieve_* are None there; the tree path and any unsupported shape keep
        # the reference kernels.
        if self._can_run_fused_chain_verify(
            layer=layer,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            draft_token_num=draft_token_num,
            conv_states=conv_states,
            ssm_states=ssm_states,
            intermediate_state_cache=intermediate_state_cache,
            intermediate_conv_window_cache=intermediate_conv_window_cache,
            cache_indices=conv_state_indices,
            intermediate_state_indices=intermediate_state_indices[:batch_size],
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_parent_token=retrieve_parent_token,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
        ):
            return self._fused_chain_verify_fn(
                mixed_qkv=mixed_qkv,
                conv_weight=layer.conv_weights,
                conv_bias=layer.bias,
                # Same [.., dim, width] view the reference causal_conv1d_update
                # call below takes: upstream stores the persistent conv state
                # width-major, and the kernel asserts the dim axis is
                # contiguous. (intermediate_conv_window is transposed on both
                # the fork and upstream, so it needs no extra adjustment.)
                conv_state=conv_states.transpose(-1, -2),
                conv_state_indices=conv_state_indices,
                intermediate_conv_window=(
                    intermediate_conv_window_cache.transpose(-1, -2)
                ),
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                cache_indices=conv_state_indices,
                intermediate_states_buffer=intermediate_state_cache,
                scale=layer.head_k_dim**-0.5,
                T=draft_token_num,
                num_q_heads=layer.num_q_heads,
                num_v_heads=layer.num_v_heads,
                head_k_dim=layer.head_k_dim,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                **ring_kwargs,
            )
        dense_token_indices = None
        mixed_qkv_dense = mixed_qkv.view(batch_size, draft_token_num, -1)
    else:
        # Conv update and its per-step scratch want the dense
        # [bs, draft_token_num] layout: scatter ragged tokens to their
        # step slots, gather back after (pad steps are never committed).
        # Uncovered tier-leftover tokens land in the ghost row (see
        # ragged_verify_dense_scatter_indices); their values are pad
        # garbage, discarded downstream (ghost collisions are
        # value-irrelevant).
        batch_size = query_start_loc.shape[0] - 1
        num_dense_tokens = batch_size * draft_token_num
        dense_token_indices = ragged_verify_dense_scatter_indices(
            query_start_loc=query_start_loc,
            seq_len=seq_len,
            draft_token_num=draft_token_num,
        )
        dense = mixed_qkv.new_zeros(num_dense_tokens + 1, mixed_qkv.shape[-1])
        dense.index_copy_(0, dense_token_indices, mixed_qkv)
        mixed_qkv_dense = dense[:num_dense_tokens].view(
            batch_size, draft_token_num, -1
        )

    # causal_conv1d_update expects [.., dim, width]. KDA keeps dense conv-window
    # scratch because the deduplicated overlapping layout cannot be transposed.
    mixed_qkv_reshaped = mixed_qkv_dense.transpose(1, 2)
    mixed_qkv_processed = causal_conv1d_update(
        mixed_qkv_reshaped,
        conv_states.transpose(-1, -2),
        layer.conv_weights,
        layer.bias,
        activation="silu",
        conv_state_indices=cache_indices[:batch_size],
        intermediate_conv_window=intermediate_conv_window_cache.transpose(-1, -2),
        intermediate_state_indices=intermediate_state_indices[:batch_size],
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        retrieve_parent_token=retrieve_parent_token,
    )
    mixed_qkv_flat = mixed_qkv_processed.transpose(1, 2).reshape(
        batch_size * draft_token_num, -1
    )
    if dense_token_indices is None:
        mixed_qkv = mixed_qkv_flat
    else:
        # Ghost row (zeros) so uncovered tail tokens gather finite values.
        padded_flat = mixed_qkv_flat.new_zeros(
            batch_size * draft_token_num + 1, mixed_qkv_flat.shape[-1]
        )
        padded_flat[: batch_size * draft_token_num] = mixed_qkv_flat
        mixed_qkv = padded_flat[dense_token_indices]

    q, k, v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
    q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
    k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
    v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

    core_attn_out = self.kernel_dispatcher.target_verify(
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        intermediate_states_buffer=intermediate_state_cache,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=draft_token_num,
        retrieve_parent_token=retrieve_parent_token,
        lower_bound=layer.lower_bound,
        **ring_kwargs,
        **(
            dict(
                zip(
                    ("fused_accept_state_indices", "fused_accept_num_accepted"),
                    self._fused_accept_indices(
                        cache_indices=cache_indices,
                        query_start_loc=query_start_loc,
                        intermediate_state_cache=intermediate_state_cache,
                        draft_token_num=draft_token_num,
                    ),
                )
            )
            if self.accept_lens_pool is not None
            else {}
        ),
    )
    if dense_token_indices is not None:
        # Kernel output is empty-allocated and the capped qsl skips the
        # uncovered tail rows; zero them so discarded pad hidden states
        # stay finite. Uncovered == clamped-to-ghost.
        covered = dense_token_indices < (batch_size * draft_token_num)
        core_attn_out = torch.where(covered.view(1, -1, 1, 1), core_attn_out, 0.0)
    return core_attn_out



def _dp_gather_via_all_gather(
    global_tokens: torch.Tensor,
    local_tokens: torch.Tensor,
    forward_batch: ForwardBatch,
    is_partial: bool,
):
    use_world = world_dp_gather_enabled()

    if get_parallel().attn_tp_size == 1:
        if use_world:
            all_gather_single(
                global_tokens,
                local_tokens,
                group=torch.distributed.group.WORLD,
            )
        else:
            get_parallel().tp_group.all_gather_into_tensor(global_tokens, local_tokens)
        return

    if not is_partial:
        if get_parallel().attn_tp_rank != 0:
            local_tokens.fill_(0)
    scattered_local_tokens = local_tokens.tensor_split(get_parallel().attn_tp_size)[
        get_parallel().attn_tp_rank
    ]
    parallel = get_parallel()
    group = parallel.attn_tp_group
    communicator = getattr(group, "ca_comm", None)
    if (
        not use_world
        and not is_partial
        and parallel.tp_size == 32 and parallel.ep_size == 4 and parallel.moe_tp_size == 8
        and get_exec().moe.moe_a2a_backend == "none"
        and parallel.attn_dp_size == 4 and parallel.attn_tp_size == 8
        and parallel.attn_cp_size == parallel.attn_dcp_size == parallel.pp_size == 1
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.spec_algorithm is not None
        and forward_batch.spec_algorithm.is_dspark()
        and forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
        and local_tokens.shape == (8, 7168)
        and global_tokens.shape == (32, 7168)
        and local_tokens.is_cuda and local_tokens.dtype == torch.bfloat16
        and local_tokens.is_contiguous()
        and torch.version.hip is not None
        and torch.cuda.is_current_stream_capturing()
        and communicator is not None
        and getattr(communicator, "transport", None) == "fabric"
        and not communicator.disabled
        and communicator.should_custom_rs(local_tokens, 0)
    ):
        reduced = torch.empty_like(scattered_local_tokens)
        communicator.reduce_scatter(local_tokens, reduced, registered=False)
        if getattr(forward_batch, "_kimi31_disposable_ffn_gather_input", None) is local_tokens:
            scattered_local_tokens = reduced
            if parallel.tp_rank == 0 and not getattr(communicator, "_kimi31_ep4_dp_direct_rs_logged", False):
                import logging

                logging.getLogger(__name__).info(
                    "Kimi K3.1 EP4 DP replicate gather sends AITER TP8 output directly to TP32 AG"
                )
                communicator._kimi31_ep4_dp_direct_rs_logged = True
        else:
            scattered_local_tokens.copy_(reduced)
        if parallel.tp_rank == 0 and not getattr(communicator, "_kimi31_ep4_dp_replicate_rs_logged", False):
            import logging

            logging.getLogger(__name__).info(
                "Kimi K3.1 EP4 DP replicate gather uses AITER TP8 reduce-scatter M=8"
            )
            communicator._kimi31_ep4_dp_replicate_rs_logged = True
    else:
        group.reduce_scatter_tensor(scattered_local_tokens, local_tokens)
    if use_world:
        all_gather_single(
            global_tokens,
            scattered_local_tokens,
            group=torch.distributed.group.WORLD,
        )
    else:
        get_parallel().tp_group.all_gather_into_tensor(
            global_tokens, scattered_local_tokens
        )



def _reduce_update_read_dp_gather(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    forward_batch: ForwardBatch,
    norm: torch.nn.Module,
    *,
    cache=None,
    gathers_residual: bool,
    reduces_attention_tp: bool,
    places_cp_shards: bool = False,
    group: SumGroup = None,
    read: ResidualReadout = None,
    update: ResidualUpdate = None,
    quant_format: str = "",
):
    """Attention DP: complete the attention-TP sum if it is owed, write the
    output into the residual and read the FFN input locally, then gather. With
    ``places_cp_shards`` each CP rank puts its shard of the DP group's tokens
    beside the others' in the group's slot."""
    _no_quantized_read(quant_format, "_reduce_update_read_dp_gather")
    if gathers_residual:
        residual = update.gather_residual_attn_tp(residual)
    if hidden_states.shape[0] != 0:
        if reduces_attention_tp:
            hidden_states = (
                attention_tensor_model_parallel_all_reduce(hidden_states)
                if group is SumGroup.ATTN_TP
                else _sum_group(group).all_reduce(hidden_states)
            )
        with use_symmetric_memory(
            get_parallel().tp_group,
            disabled=not is_allocation_symmetric(),
        ):
            hidden_states, residual = read.update_and_read(
                update, hidden_states, residual, norm
            )
    else:
        hidden_states, residual = read.update_and_read(
            update, hidden_states, residual, norm
        )
    cp_shard_counts = _cp_shard_token_rows(forward_batch) if places_cp_shards else None
    if (
        cp_shard_counts is None
        and hidden_states.shape == (8, 7168)
        and hidden_states.is_cuda
        and torch.version.hip is not None
        and torch.cuda.is_current_stream_capturing()
        and forward_batch.forward_mode.is_target_verify()
    ):
        from sglang.srt.layers.layer_boundary.residual.attn_bank import _FfnReadout

        if isinstance(read, _FfnReadout):
            # AttnBank's normalized FFN input is consumed by the gather.
            # Its prefix and snapshot bank remain live and must be disjoint.
            input_storage = hidden_states.untyped_storage().data_ptr()
            bank_storage = read.state.bank.require().block_residual.untyped_storage()
            if (
                input_storage != bank_storage.data_ptr()
                and (
                    residual is None
                    or input_storage != residual.untyped_storage().data_ptr()
                )
                and not hasattr(forward_batch, "_kimi31_disposable_ffn_gather_input")
            ):
                forward_batch._kimi31_disposable_ffn_gather_input = hidden_states
                try:
                    return dp_gather(hidden_states, forward_batch, cp_shard_counts), residual
                finally:
                    del forward_batch._kimi31_disposable_ffn_gather_input
    return (
        dp_gather(hidden_states, forward_batch, cp_shard_counts),
        residual,
    )



def StandardDispatcher_dispatch(
    self, hidden_states: torch.Tensor, topk_output: TopKOutput
) -> StandardDispatchOutput:

    needs_dp_allgather = should_use_flashinfer_cutlass_moe_fp4_allgather()
    use_fp4_payload = (
        needs_dp_allgather
        and self.enable_flashinfer_cutlass_moe
        and self.quant_config.get("input_global_scale") is not None
    )
    if needs_dp_allgather and not use_fp4_payload:
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        topk_weights, topk_ids, hidden_states = get_parallel().tp_group.all_gatherv(
            [topk_output.topk_weights, topk_output.topk_ids, hidden_states],
            sizes=get_dp_global_num_tokens(),
        )
        topk_output = StandardTopKOutput(
            topk_weights, topk_ids, topk_output.router_logits
        )
        hidden_states_scale = None
    elif needs_dp_allgather:
        # all-gather fp4 hidden states
        if (
            fp4_quantize_flashinfer is None
            or nvfp4_block_scale_interleave_flashinfer is None
        ):
            raise RuntimeError(
                "FlashInfer fp4_quantize and nvfp4_block_scale_interleave "
                "are required for the flashinfer_cutlass FP4 all-gather "
                "path."
            )
        global_scale = self.quant_config.get("input_global_scale", None)
        assert global_scale is not None, "input_global_scale is not set"
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

        # Quantize before comm, swizzle after.
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            if hidden_states.shape[0] > 0:
                x, x_sf = fp4_quantize_flashinfer(
                    hidden_states, global_scale, is_sf_swizzled_layout=False
                )
            else:
                x_col = hidden_states.shape[1]
                x = torch.zeros(
                    0, x_col // 2, dtype=torch.uint8, device=hidden_states.device
                )
                x_sf = torch.zeros(
                    0, x_col // 16, dtype=torch.uint8, device=hidden_states.device
                )
        topk_weights, topk_ids, x, x_sf = get_parallel().tp_group.all_gatherv(
            [topk_weights, topk_ids, x, x_sf], sizes=get_dp_global_num_tokens()
        )
        # TODO: fuse into cutlass moe
        x_sf = nvfp4_block_scale_interleave_flashinfer(x_sf)

        hidden_states = x
        hidden_states_scale = x_sf
        topk_output = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=topk_output.router_logits,  # never tested
        )
    else:
        hidden_states = hidden_states
        hidden_states_scale = None

    if (
        self.moe_ep_size > 1
        and not self.skip_local_expert_mapping
        and TopKOutputChecker.format_is_standard(topk_output)
    ):
        if self.local_expert_mapping is None:
            device = get_device()
            self.local_expert_mapping = torch.full(
                (self.num_experts,), -1, dtype=torch.int32, device=device
            )
            self.local_expert_mapping[
                self.moe_ep_rank * self.num_local_routed_experts : (
                    self.moe_ep_rank + 1
                )
                * self.num_local_routed_experts
            ] = torch.arange(
                0, self.num_local_routed_experts, dtype=torch.int32, device=device
            )

            if self.num_local_shared_experts > 0:
                self.local_expert_mapping[-self.num_local_shared_experts :] = (
                    torch.arange(
                        self.num_local_routed_experts,
                        self.num_local_routed_experts
                        + self.num_local_shared_experts,
                        dtype=torch.int32,
                        device="cpu",
                    )
                )

    if self.local_expert_mapping is not None and not self.skip_local_expert_mapping:
        if self.use_aiter_moe_runner and self.expert_mask_gpu is None:
            self.expert_mask_gpu = (
                (
                    (self.local_expert_mapping >= 0)
                    & (self.local_expert_mapping < self.num_local_experts)
                )
                .to(torch.int32)
                .to(device="cuda")
            )
        elif not self.use_aiter_moe_runner:
            if TopKOutputChecker.format_is_standard(topk_output):
                topk_ids_local = None
                parallel = get_parallel()
                if (
                    self.moe_ep_size == 4
                    and self.num_experts == 896
                    and self.num_local_routed_experts == self.num_local_experts == 224
                    and self.num_local_shared_experts == 0
                    and parallel.tp_size == 32
                    and parallel.attn_dp_size == 4
                    and parallel.attn_tp_size == 8
                    and parallel.moe_tp_size == 8
                    and hidden_states.ndim == 2 and hidden_states.shape[1] == 3584
                    and hidden_states.dtype == torch.bfloat16
                    and topk_output.topk_ids.shape == (hidden_states.shape[0], 16)
                ):
                    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

                    if get_moe_a2a_backend().is_none():
                        from hcu_sglang import kimi31_ep4_remap as provider

                        counts, max_len = None, 0
                        if _MASK_DP_PAD_MOE and is_dp_max_padding():
                            from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper

                            counts = _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu()
                            max_len = _DpGatheredBufferWrapper.get_local_dp_buffer_len()
                        topk_ids_local = provider.run(
                            topk_output.topk_ids, self.local_expert_mapping, counts, max_len,
                            'upstream',
                        )
                if topk_ids_local is None:
                    topk_ids_local = _map_topk_ids_to_local_experts(
                        topk_output.topk_ids, self.local_expert_mapping
                    )
                    # Drop dp-attention MAX_LEN pad rows from the dispatch:
                    # pad rows carry stale hidden through the router and
                    # their expert outputs are discarded downstream — pure
                    # wasted compute (and a masked-grouped-GEMM workspace
                    # blow-up when they collide on the same top-k). -1 is the
                    # drop sentinel both the triton and deep_gemm runners honor.
                    if _MASK_DP_PAD_MOE and is_dp_max_padding():
                        mask_dp_pad_moe_topk_ids(topk_ids_local)
                topk_output = topk_output._replace(topk_ids=topk_ids_local)

    return StandardDispatchOutput(
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        topk_output=topk_output,
    )



def MLPSyncBatchInfo_all_gather(
    self,
    device,
    group: torch.distributed.ProcessGroup,
    use_all_reduce: bool = False,
):
    sync_start = time.perf_counter()
    local_info_tensor = self._get_local_tensor(device=device)
    fallback_tensor = self._get_fallback_tensor(device=device)
    info_width = local_info_tensor.numel()
    # Inactive max_world_size slots must decode as IDLE. repeat() (not
    # expand().contiguous()) so the buffer never aliases fallback_tensor:
    # at world size 1 the expanded view is already contiguous, contiguous()
    # is a no-op, and the masked fallback writes below would then read and
    # write the same storage.
    global_info_tensor = fallback_tensor.repeat(
        self.num_dp_ranks, self.tp_size * self.cp_size, 1
    )

    if use_all_reduce:
        # Admission can expose different WORLD sizes; use fixed global slots.
        global_info_tensor.zero_()
        flat_info = global_info_tensor.view(-1, info_width)
        rank = torch.distributed.get_rank(group)
        if 0 <= rank < flat_info.shape[0]:
            flat_info[rank] = local_info_tensor
        torch.distributed.all_reduce(
            global_info_tensor,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        missing = flat_info.abs().sum(dim=1) == 0
        flat_info[missing] = fallback_tensor
    else:
        exchange_sync_rows(
            global_info_tensor.flatten(),
            local_info_tensor,
            group=group,
        )

    tp_info = global_info_tensor.view(
        self.num_dp_ranks * self.tp_size * self.cp_size, info_width
    )
    num_ranks_in_tp_info = tp_info.shape[0]
    if device == "cpu":
        tp_active_ranks = get_parallel().tp_group.active_ranks_cpu
    else:
        tp_active_ranks = get_parallel().tp_group.active_ranks
    if tp_active_ranks.shape[0] < num_ranks_in_tp_info:
        tp_active_ranks = torch.ones(
            num_ranks_in_tp_info,
            dtype=tp_active_ranks.dtype,
            device=tp_active_ranks.device,
        )
    inactive_ranks = tp_active_ranks[:num_ranks_in_tp_info] == 0
    if _FIXED_SHAPE_DP_SYNC_MASK and device != "cpu":
        torch.where(inactive_ranks.unsqueeze(1), fallback_tensor, tp_info, out=tp_info)
    else:
        tp_info[inactive_ranks] = fallback_tensor

    # One D2H for every field: each `.item()` / `.tolist()` on a device
    # tensor is its own stream sync. Copy the whole tensor, not the
    # `[:, 0, :]` slice -- that slice is non-contiguous once
    # attn_tp * attn_cp > 1, adding a gather kernel inside the wait.
    tp0_info_cpu = global_info_tensor.cpu()[:, 0, :]
    self.tp0_info_cpu = tp0_info_cpu
    self.global_num_tokens = tp0_info_cpu[:, 0].tolist()
    self.global_num_tokens_for_logprob = tp0_info_cpu[:, 1].tolist()
    self.can_run_decode_cuda_graph = bool(tp0_info_cpu[:, 2].min())
    self.is_extend_in_batch = bool(tp0_info_cpu[:, 3].max())
    self.can_run_prefill_cuda_graph = bool(tp0_info_cpu[:, 6].min())
    self.prefill_cuda_graph_max_prefix_len = int(tp0_info_cpu[:, 7].max())
    self.can_run_draft_cuda_graph = bool(tp0_info_cpu[:, 8].min())
    self.any_health_check = bool(tp0_info_cpu[:, 9].max())
    self.global_attention_pairs = tp0_info_cpu[:, 10].tolist()
    self.any_shutting_down = bool(tp0_info_cpu[:, 11].max())
    self.sync_wait_seconds = time.perf_counter() - sync_start
    if _ENABLE_METRICS_DP_ATTENTION:
        self.dp_cooperation_info = DPCooperationInfo.create(
            tp0_info_cpu[:, 5].tolist()
        )



def prepare_mlp_sync_batch_raw(
    local_batch: ScheduleBatch,
    model_runner: ModelRunner,
    get_idle_batch: Callable[[], ScheduleBatch],
    disable_cuda_graph: bool,
    require_mlp_tp_gather: bool,
    disable_overlap_schedule: bool,
    offload_tags: set[str],
    draft_require_mlp_tp_gather: Optional[bool] = None,
    dwdp: bool = False,
    sync_wait_carry: Optional[DPSyncWaitCarry] = None,
    shutdown_vote: Optional[DPShutdownVote] = None,
    drain_column: Optional[DPDrainColumn] = None,
):
    parallel = get_parallel()
    num_dp_ranks = parallel.num_dp_ranks
    attn_tp_size = parallel.attn_tp_size
    tp_group = parallel.tp_group
    # Check if other DP workers have running batches
    if (
        local_batch is None
        or local_batch.forward_mode.is_prebuilt()
        or local_batch.forward_mode.is_idle()
    ):
        num_tokens = 0
        num_tokens_for_logprob = 0
    elif local_batch.forward_mode.is_decode():
        num_tokens = local_batch.batch_size()
        num_tokens_for_logprob = num_tokens
    else:
        num_tokens = local_batch.extend_num_tokens
        if (
            local_batch.encoder_swa_reset is not None
            and model_runner.attn_backend.folds_encoder_swa_replay
        ):
            num_tokens += folded_replay_rows(local_batch)
        num_tokens_for_logprob = sum(
            # We should have at least 1 token for sample in every case.
            max(extend_len - logprob_start_len, 1)
            for logprob_start_len, extend_len in zip(
                local_batch.extend_logprob_start_lens,
                local_batch.extend_lens,
            )
        )
        assert (
            local_batch.return_logprob
            or num_tokens_for_logprob == local_batch.batch_size()
        )

    can_run_decode_cuda_graph = _local_decode_cuda_graph_vote(
        local_batch=local_batch, disable_cuda_graph=disable_cuda_graph
    )
    can_run_draft_cuda_graph = _spec_input_cuda_graph_compatible(local_batch)
    breakable_prefill = check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
    full_prefill = check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
    coordinated_prefill = breakable_prefill or full_prefill
    prefill_graph_runner = (
        model_runner.prefill_cuda_graph_runner if coordinated_prefill else None
    )
    prefill_cuda_graph_max_prefix_len = (
        max(local_batch.prefix_lens, default=0)
        if full_prefill
        and local_batch is not None
        and local_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        else 0
    )
    can_run_prefill_cuda_graph = _local_prefill_cuda_graph_vote(
        local_batch=local_batch,
        num_tokens=num_tokens,
        prefill_graph_runner=prefill_graph_runner,
        coordinated_prefill=coordinated_prefill,
        breakable_prefill=breakable_prefill,
        spec_algorithm=model_runner.spec_algorithm,
        model_config=model_runner.model_config,
    )

    is_extend_in_batch = local_batch.forward_mode.is_extend() if local_batch else False
    is_health_check = bool(
        local_batch is not None
        and local_batch.reqs
        and all(is_health_check_generate_req(req) for req in local_batch.reqs)
    )
    if local_batch is not None:
        local_batch.is_extend_in_batch = is_extend_in_batch

    tbo_preparer = TboDPAttentionPreparer()
    use_world_group = world_dp_gather_enabled()
    if use_world_group:
        world = parallel.world_group
        group = torch.distributed.group.WORLD
        device = world.device
    elif not _CPU_DP_SYNC and len(offload_tags) == 0 and (
        disable_overlap_schedule
        or envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
    ):
        group = tp_group.device_group
        device = tp_group.device
    else:
        group = tp_group.cpu_group
        device = "cpu"

    local_can_run_tbo, local_forward_mode = tbo_preparer.prepare_all_gather(local_batch)
    if use_world_group:
        num_dp_ranks = _resolve_elastic_world_num_dp_ranks(
            num_dp_ranks,
            group=group,
            local_num_tokens=num_tokens,
            local_forward_mode=local_forward_mode,
        )
    skip_all_gather = should_skip_scheduler_all_gather(num_dp_ranks)

    mlp_sync_info = MLPSyncBatchInfo(
        num_dp_ranks=num_dp_ranks,
        tp_size=attn_tp_size,
        cp_size=parallel.attn_cp_size,
        num_tokens=num_tokens,
        num_tokens_for_logprob=num_tokens_for_logprob,
        can_run_decode_cuda_graph=can_run_decode_cuda_graph,
        can_run_draft_cuda_graph=can_run_draft_cuda_graph,
        can_run_prefill_cuda_graph=can_run_prefill_cuda_graph,
        is_extend_in_batch=is_extend_in_batch,
        local_can_run_tbo=local_can_run_tbo,
        local_forward_mode=local_forward_mode,
        prefill_cuda_graph_max_prefix_len=prefill_cuda_graph_max_prefix_len,
        is_health_check=is_health_check,
        # Gathered unconditionally like the other columns, so a per-process
        # metrics flag cannot make ranks disagree on what the tensor holds.
        attention_pairs=_local_attention_pairs(local_batch),
        is_shutting_down=shutdown_vote is not None and shutdown_vote.local,
        drain_state=drain_column.local if drain_column is not None else 0,
    )

    if num_dp_ranks == 1:
        mlp_sync_info.finalize_local()
    elif not skip_all_gather:
        mlp_sync_info.all_gather(
            device=device,
            group=group,
            use_all_reduce=use_world_group,
        )

    metadata_ready = mlp_sync_info.tp0_info_cpu is not None
    if shutdown_vote is not None and metadata_ready:
        shutdown_vote.any = mlp_sync_info.any_shutting_down
    if drain_column is not None and metadata_ready:
        drain_column.rows = mlp_sync_info.tp0_info_cpu[:, 12].tolist()
    if metadata_ready:
        mlp_sync_info.tbo_split_seq_index, mlp_sync_info.global_forward_mode = (
            tbo_preparer.compute_output(
                mlp_sync_info.tp0_info_cpu[:, 4:6],
            )
        )
    # Decide whether to emit idle batch
    if skip_all_gather:
        # Skip idle batch when attn-dp=1 (and always under DWDP: ranks run independently)
        need_idle_batch = not dwdp and num_dp_ranks > 1
    else:
        need_idle_batch = max(mlp_sync_info.global_num_tokens) > 0

    batch_to_gather = local_batch
    if need_idle_batch:
        if local_batch is None:
            batch_to_gather = local_batch = get_idle_batch()
        elif local_batch.forward_mode.is_prebuilt():
            # NOTE: for prebuilt batch, we add an inner idle batch to run MLP sync
            batch_to_gather = local_batch.inner_idle_batch = get_idle_batch()

    if batch_to_gather is not None:
        _update_gather_batch(
            batch_to_gather,
            mlp_sync_info,
            require_mlp_tp_gather,
            draft_require_mlp_tp_gather,
            skip_global_metadata=not metadata_ready,
        )

    # Set on `local_batch`, not `batch_to_gather`: for PREBUILT batches the
    # scheduler's `last_batch` is the prebuilt batch, not its inner idle batch.
    if local_batch is not None and metadata_ready:
        local_batch.recv_skipper_forward_mode = (
            SchedulerRecvSkipper.derive_forward_mode(
                mlp_sync_info.tp0_info_cpu[:, 5].tolist()
            )
        )

    if _ENABLE_METRICS_DP_ATTENTION and local_batch is not None:
        local_batch.dp_cooperation_info = mlp_sync_info.dp_cooperation_info
        local_batch.dp_balance_stats = None
    if _ENABLE_METRICS_DP_ATTENTION and num_dp_ranks > 1 and not skip_all_gather:
        sync_wait_seconds = mlp_sync_info.sync_wait_seconds
        if sync_wait_carry is not None:
            sync_wait_seconds += sync_wait_carry.seconds
            sync_wait_carry.seconds = 0.0
        # Health-check probes run on an otherwise idle engine; recording them
        # would show maximal imbalance where there is no load.
        if need_idle_batch and not mlp_sync_info.any_health_check:
            local_batch.dp_balance_stats = DPBalanceStats.create(
                local_tokens=num_tokens,
                global_num_tokens=mlp_sync_info.global_num_tokens,
                local_attention_pairs=mlp_sync_info.attention_pairs,
                global_attention_pairs=mlp_sync_info.global_attention_pairs,
                sync_wait_seconds=sync_wait_seconds,
            )
        elif local_batch is None and sync_wait_carry is not None:
            # No batch yet: this iteration may gather again, or end in on_idle.
            sync_wait_carry.seconds = sync_wait_seconds

    return local_batch



def SchedulerRequestReceiver__broadcast_reqs_across_ranks(
    self, recv_reqs: Optional[List], local_reqs: Optional[List] = None
) -> List:
    """local_reqs ride the work channel, which is scoped to the ranks
    sharing one waiting queue; the control channel fans out from global
    rank 0 and would overwrite every DP group's aborts but the first.
    """
    local_reqs = local_reqs or []
    if get_parallel().attn_dp_enabled:
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
            work_reqs.extend(local_reqs)
        else:
            work_reqs = None
            control_reqs = None

        local_control = (
            get_parallel().enable_dp_attention_local_control_broadcast
            or get_exec().moe.is_ep_scale_joiner
        )
        if local_control:
            merged = work_reqs + control_reqs if work_reqs is not None else None
            return attn_cp_tp_broadcast_pyobj(merged)

        work_reqs = attn_cp_tp_broadcast_pyobj(work_reqs)
        if get_parallel().tp_size != 1:
            tp_group = get_parallel().tp_group
            control_reqs = broadcast_pyobj(
                control_reqs,
                tp_group.rank,
                tp_group.cpu_group,
                src=tp_group.ranks[0],
            )
        recv_reqs = work_reqs + control_reqs
    else:
        if recv_reqs is not None:
            recv_reqs = [*recv_reqs, *local_reqs]
        if get_parallel().tp_size != 1:
            tp_group = get_parallel().tp_group
            exchange = get_shm_exchange(
                group=tp_group.cpu_group,
                kind="recv",
                multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
            )
            if exchange is not None:
                recv_reqs = _broadcast_via_exchange(
                    recv_reqs, exchange=exchange, tp_group=tp_group
                )
            else:
                recv_reqs = broadcast_pyobj(
                    recv_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                )
    return recv_reqs



class _KimiK3MoEMethods:
    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_idx: int = 0,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ):
        super().__init__()
        moe_config = get_exec().moe
        redundant_experts = moe_config.ep_num_redundant_experts
        if moe_config.enable_eplb:
            raise ValueError("Kimi-K3 does not support online EPLB.")
        if redundant_experts and (
            config.dsa_config is None
            or get_parallel().moe_ep_size != 5
            or get_parallel().moe_tp_size != 8
            or redundant_experts not in (4, 14)
            or not get_moe_a2a_backend().is_none()
            or moe_config.ep_dispatch_algorithm != "dynamic"
            or moe_config.init_expert_location == "trivial"
        ):
            raise ValueError(
                "Kimi-K3.1 expert replicas require EP5/ETP8, +4 or +14 slots, "
                "A2A backend none, dynamic replica dispatch and explicit placement."
            )
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        moe_renormalize = config.moe_renormalize
        self.tp_size = get_parallel().tp_size
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        self.alt_stream = alt_stream

        self.use_latent_moe = _uses_latent_moe(config)
        # Merged front weight ([H, gate_up + E + latent]), built after weight
        # loading by _merge_front_weights().
        self._front_w: Optional[torch.Tensor] = None
        self._front_sizes: Optional[List[int]] = None
        # [this rank's router + latent rows (a copy) | shared gate_up], the
        # leading view of _front_w's buffer.
        self._front_block_w: Optional[torch.Tensor] = None
        # Read by the online weight updater; set while _front_block_w holds a copy.
        self._derived_weight_cache_error: Optional[str] = None
        # True when _front_w merges only [gate, routed_expert_down_proj] (the EP
        # a2a pair) rather than the three-way fused-front weight.
        self._front_is_ep_pair = False
        self.moe_hidden_size = (
            config.routed_expert_hidden_size if self.use_latent_moe else hidden_size
        )

        # Gate — fp32 output so routing (sigmoid, bias add, top-k) runs in
        # full precision (matches GateLinear in mke). codespell:ignore mke
        self.gate = MoEGate(config, quant_config=None, prefix=f"{prefix}.gate")

        # For MXFP4 compressed-tensors on non-NPU, replace quant_config with
        # Mxfp4Config so FusedMoE's weight_loader uses the MXFP4 fast path. On
        # NPU the compressed-tensors config is kept so the scheme-based path
        # selects NPUCompressedTensorsW4A8mxfp4MoE (see get_moe_scheme).
        moe_quant_config = quant_config
        if (
            quant_config is not None
            and getattr(quant_config, "quant_format", None)
            and "mxfp4" in quant_config.quant_format
            and not _is_npu
        ):
            from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

            moe_quant_config = Mxfp4Config(is_checkpoint_mxfp4_serialized=True)

        # Routed experts (operate in moe_hidden_size space)
        # gate_up_interleaved=False: K3 loads per-expert w1/w3 into non-interleaved layout
        self.experts = get_moe_impl_class(moe_quant_config)(
            num_experts=(
                getattr(config, "n_routed_experts", config.num_experts)
                + redundant_experts
            ),
            top_k=config.num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=self.layer_idx,
            quant_config=moe_quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            activation=config.hidden_act,
            gemm1_alpha=config.activation_situ_beta,
            gemm1_clamp_limit=config.activation_situ_linear_beta,
            gate_up_interleaved=False,
            # trtllm fused-routing MoE backends (e.g. nvfp4 w4a4) route inside
            # the kernel and require the routing method; K3 uses DSv3-style
            # grouped topk with e_score_correction_bias.
            routing_method_type=getattr(
                config, "routing_method_type", RoutingMethodType.DeepSeekV3
            ),
            prefix=add_prefix("experts", prefix),
        )

        self.topk = TopK(
            top_k=config.num_experts_per_token,
            layer_id=self.layer_idx,
            renormalize=moe_renormalize,
            use_grouped_topk=True,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            scoring_func=config.moe_router_activation_func,
            correction_bias=self.gate.e_score_correction_bias,
            quant_config=quant_config,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=self.experts.should_fuse_routed_scaling_factor_in_topk,
            # TRT-LLM cannot consume fused-front's row-strided router logits;
            # keep K3's FP32 router and pass precomputed top-k instead.
            output_format=(
                TopKOutputFormat.STANDARD
                if quant_config is None
                or (
                    config.hidden_act == "situ"
                    and (
                        get_moe_runner_backend().is_flashinfer_mxfp4()
                        or get_moe_runner_backend().is_flashinfer_trtllm()
                    )
                )
                # mega pre-dispatch consumes raw topk_ids/topk_weights
                or get_moe_a2a_backend().is_megamoe()
                or get_moe_a2a_backend().is_flashinfer_megamoe()
                else None
            ),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

        # MegaMoE (deep_gemm fused a2a+GEMM over the EP symm buffer) replaces
        # the routed experts call below. K3 routes ALL batches through it when
        # enabled -- its non-mega fallback is a StandardDispatcher without a2a,
        # wrong for scattered tokens -- so
        # SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK must cover the
        # per-rank prefill chunk.
        self._use_mega_moe = get_moe_a2a_backend().is_megamoe()
        self._mega_intermediate_size = moe_intermediate_size
        self._mega_top_k = config.num_experts_per_token
        if self._use_mega_moe:
            assert self.use_latent_moe and config.hidden_act == "situ"
            assert (
                config.activation_situ_beta,
                config.activation_situ_linear_beta,
            ) == (4.0, 25.0), (
                "MegaMoE SiTU kernel bakes beta=4.0/linear_beta=25.0; "
                "got a checkpoint with different constants"
            )

        self._ep_a2a = _uses_ep_a2a()

        # Defer the trtllm-gen finalize (top-k weighted unpermute) into the
        # push all-reduce's staging pass (k3_ar_fusion.finalize_all_reduce_push_norm)
        # so the rank-local latent never materializes. Sizes beyond the push
        # window fall back to the in-op finalize at runtime.
        self._defer_moe_finalize = (
            get_moe_runner_backend().is_flashinfer_mxfp4()
            and config.hidden_act == "situ"
        )

        # Shared experts operate on original hidden states. EP a2a gives each
        # rank a token shard: either replicate the weights, or gather within
        # the shared-expert TP subgroup and reduce-scatter back to those rows.
        parallel = get_parallel()
        requested_shared_tp = parallel.shared_experts_tp_size
        shared_tp = requested_shared_tp
        if shared_tp is None and parallel.enable_shared_experts_attn_tp:
            shared_tp = parallel.attn_tp_size
        if requested_shared_tp is not None and not self._ep_a2a:
            raise ValueError("Independent shared-expert TP requires an EP a2a backend.")
        self._shared_experts_tp1 = self._ep_a2a and shared_tp in (None, 1)
        self._shared_experts_tp_comm = (
            self._ep_a2a and shared_tp is not None and shared_tp > 1
        )
        self._shared_experts_tp_group = None
        shared_experts_parallel_group = None
        if self._shared_experts_tp1:
            shared_experts_parallel_group = "replicated"
        elif self._shared_experts_tp_comm:
            group = (
                parallel.shared_experts_tp_group
                if requested_shared_tp is not None
                else parallel.attn_tp_group
            )
            assert group.world_size == shared_tp
            self._shared_experts_tp_group = group
            shared_experts_parallel_group = (
                "shared_experts_tp" if requested_shared_tp is not None else "attn_tp"
            )
        else:
            # The full TP group, which _reduce_shared sums over, whatever the
            # dense MLP's sharding.
            shared_experts_parallel_group = "tp"
        if self.num_shared_experts is not None and self.num_shared_experts > 0:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            if shared_tp is not None and shared_intermediate_size % shared_tp != 0:
                raise ValueError(
                    f"Shared-expert intermediate size ({shared_intermediate_size}) "
                    f"must be divisible by shared-expert TP size ({shared_tp})."
                )
            self.shared_experts = KimiK3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
                parallel_group=shared_experts_parallel_group,
            )
        else:
            self.shared_experts = None

        # SBO (single batch overlap): shared experts are bf16 + tp1-replicated
        # (~264 MB/layer/rank), the routed path is a2a-latency bound in decode
        # with HBM idle; issue shared on the side stream, join before the tail
        # add. NPU shared-expert TP can instead overlap the shared collectives
        # with SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM.
        self._sbo_shared_overlap = (
            self._ep_a2a
            and self.shared_experts is not None
            and self.alt_stream is not None
        )

        if self.use_latent_moe:
            latent_quant_config = (
                quant_config
                if getattr(
                    quant_config,
                    "supports_kimi_k3_quantized_latent_projections",
                    False,
                )
                else None
            )
            self.routed_expert_down_proj = ReplicatedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if config.latent_moe_use_norm
                else None
            )
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=latent_quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None

        # Static eligibility for fusing the latent all-reduce with the RMSNorm
        # epilogue (SGLANG_K3_AR_FUSION): kernel needs latent == NORM_DIM and
        # shared == 2*NORM_DIM (3584 / 7168). Decided once so the hot path
        # reads a bool.
        self.fuse_ar_norm = (
            self.routed_expert_norm is not None
            and self.moe_hidden_size == k3_ar_fusion.NORM_DIM
            and hidden_size == 2 * k3_ar_fusion.NORM_DIM
        )
        # Static eligibility for the column-parallel up_proj tail (gemm_ag).
        # Dims fixed to fuse_ar_norm's over TP8; per-batch checks in
        # k3_ar_fusion.gemm_ag_up_fits.
        self._gemm_ag_up_eligible = (
            self.fuse_ar_norm
            and self.tp_size == 8
            and self.routed_expert_up_proj is not None
            and isinstance(
                getattr(self.routed_expert_up_proj, "weight", None), torch.Tensor
            )
            and self.routed_expert_up_proj.weight.dtype == torch.bfloat16
            and self.routed_expert_up_proj.weight.is_contiguous()
        )



def KimiK3MoE__forward_unfused(
    self,
    hidden_states: torch.Tensor,
    *,
    prefix_sum: Optional[torch.Tensor],
    valid_token_count: Optional[torch.Tensor] = None,
    dp_local_slice: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Front section with three separate GEMMs, each reading
    hidden_states: shared-expert MLP, router gate, latent down-proj."""
    # Shared experts on original hidden_states; under SBO they go to the
    # side stream, joined at the tail. CUDA issues this after the front so
    # they overlap the routed a2a rather than the front GEMMs; NPU starts
    # before the front. Fine-grained NPU overlap splits at the dispatch
    # boundaries:
    #   current: front ---------- dispatch ---------- routed GEMMs -- tail
    #   alt:     all-gather ----- shared MLP -------- reduce-scatter
    fine_grained_overlap = self._can_overlap_shared_experts_npu(hidden_states)
    shared_input = None
    shared_output = None
    shared_event = None
    shared_compute_event = None

    def issue_shared():
        nonlocal shared_input, shared_output, shared_event
        if self.shared_experts is None or hidden_states.shape[0] == 0:
            return
        if fine_grained_overlap:
            # Fork before the routed front so HCCL's completion wait is
            # queued on the side stream, leaving the front free to run.
            self.alt_stream.wait_stream(torch.cuda.current_stream())
            hidden_states.record_stream(self.alt_stream)
            with torch.cuda.stream(self.alt_stream):
                shared_input = self._gather_shared_expert_inputs(hidden_states)
                shared_input.record_stream(self.alt_stream)
            return
        if self._sbo_shared_overlap:
            current_stream = torch.cuda.current_stream()
            # Keep HCCL collectives on the current stream. The alternate
            # stream only executes the shared-expert MLP.
            shared_input = hidden_states
            if self._shared_experts_tp_comm:
                shared_input = self._gather_shared_expert_inputs(hidden_states)
            shared_input.record_stream(self.alt_stream)
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                shared_output = self.shared_experts(shared_input)
                shared_event = self.alt_stream.record_event()
        else:
            shared_output = self._forward_shared_experts(hidden_states)

    def run_experts(expert_input, topk_output):
        if not fine_grained_overlap:
            return (
                self._forward_mega_experts(
                    expert_input, topk_output, valid_token_count=valid_token_count
                )
                if self._use_mega_moe
                else self.experts(expert_input, topk_output)
            )

        def pre_dispatch(dispatcher, dispatch_input, dispatch_topk):
            nonlocal shared_output, shared_compute_event
            # AllGather is already queued. Delay shared GEMMs until the
            # gate, TopK and latent down projection finish on current.
            self.alt_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.alt_stream):
                shared_output = self.shared_experts(shared_input)
                shared_compute_event = self.alt_stream.record_event()

        def post_dispatch(dispatcher, dispatch_output):
            nonlocal shared_output, shared_event
            current_stream = torch.cuda.current_stream()
            # Dispatch has queued its receive wait. RS waits for that
            # communication and the shared MLP, while routed GEMMs wait
            # only for the MLP (not for RS).
            self.alt_stream.wait_stream(current_stream)
            with torch.cuda.stream(self.alt_stream):
                shared_output = self._reduce_scatter_shared_experts(
                    shared_output, hidden_states
                )
                shared_event = self.alt_stream.record_event()
            current_stream.wait_event(shared_compute_event)

        dispatcher = self.experts.dispatcher
        pre_handle = dispatcher.register_pre_dispatch_hook(pre_dispatch)
        try:
            post_handle = dispatcher.register_post_dispatch_hook(post_dispatch)
            try:
                return self.experts(expert_input, topk_output)
            finally:
                post_handle.remove()
        finally:
            # Remove outside hook iteration, including on dispatch/GEMM
            # failures, so closures cannot leak into the next forward.
            pre_handle.remove()

    def wait_and_finalize_shared_experts():
        nonlocal shared_output
        if shared_event is None:
            return
        # Join just before consuming the shared result. The legacy path
        # still needs to reduce-scatter its TP-partial MLP output here.
        current_stream = torch.cuda.current_stream()
        current_stream.wait_event(shared_event)
        shared_output.record_stream(current_stream)
        if self._shared_experts_tp_comm and not fine_grained_overlap:
            shared_output = self._reduce_scatter_shared_experts(
                shared_output, hidden_states
            )

    # Give the NPU shared-expert branch a head start. At this point
    # hidden_states is the decoder layer's post-attention RMSNorm output.
    if _is_npu and self._sbo_shared_overlap:
        issue_shared()

    # Front: gate + TopK (+ latent down-proj when merged). Strategy table:
    # kernels/ops/moe/moe_front.py.
    routed_input = self._ep_front(hidden_states)
    if routed_input is None and not fine_grained_overlap:
        routed_input = self._ep_front_overlap(hidden_states)
    topk_output = None
    if routed_input is not None:
        topk_output, routed_input = routed_input
    elif hidden_states.shape[0] == 0:
        # An idle DP-attention rank routes nothing but still enters the EP dispatch.
        topk_output = self.topk.empty_topk_output(hidden_states.device)
    else:
        # MoEGate produces fp32 router logits on CUDA (via linear_bf16_fp32
        # or tiny_gemm_bf16); non-CUDA falls back to F.linear (bf16). The
        # fp32 logits reach the radix router from moe_fused_gate.
        router_logits = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
    if not (_is_npu and self._sbo_shared_overlap):
        issue_shared()

    if not self.use_latent_moe:
        expert_output = self.experts(hidden_states, topk_output)
        wait_and_finalize_shared_experts()
        if shared_output is not None:
            expert_output = expert_output + shared_output
        return expert_output

    # Latent MoE: compress after routing, before experts
    if TYPE_CHECKING:
        assert (
            self.routed_expert_down_proj is not None
            and self.routed_expert_up_proj is not None
        )

    if routed_input is None:
        if hidden_states.shape[0] == 0:
            # Idle DP ranks must still enter the EP dispatch below so the
            # active replicas can exchange routed tokens.  Ascend's
            # quantized matmul does not accept an empty activation, so
            # materialize its shape-only result without launching GEMM.
            routed_input = hidden_states.new_empty((0, self.moe_hidden_size))
        else:
            routed_input, _ = self.routed_expert_down_proj(hidden_states)
    expert_output = run_experts(routed_input, topk_output)
    if expert_output.shape[0] == 0:
        # The EP combine returns one row per source token.  Keep the
        # source-side empty result while avoiding empty RMSNorm/up-proj
        # launches; the collective itself has already completed above.
        out = hidden_states.new_empty((0, hidden_states.shape[1]))
    else:
        if dp_local_slice is None:
            latent = self._reduce_latent(expert_output)
        else:
            latent = self._latent_norm(
                tensor_model_parallel_all_reduce(expert_output).narrow(0, *dp_local_slice)
            )
        # up_proj is replicated, so the routed output is now fully reduced.
        out, _ = self.routed_expert_up_proj(latent)
    wait_and_finalize_shared_experts()
    if shared_output is not None:
        # tp1 shared experts (SP-MoE) are complete per-rank; TP-sharded
        # ones need the partial-sum reduction.
        if (
            self.tp_size > 1
            and not self._shared_experts_tp1
            and not self._shared_experts_tp_comm
        ):
            shared_output = self._reduce_shared(shared_output)
        if dp_local_slice is not None:
            shared_output = shared_output.narrow(0, *dp_local_slice)
        out = _add3(out, shared_output, prefix_sum)
        return out
    out = out if prefix_sum is None else out + prefix_sum
    return out



def KimiK3DecoderLayer_forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    zero_allocator: BumpAllocator,
    capture_gathered: Optional[AuxHiddenStateAccumulator] = None,
) -> torch.Tensor:
    hidden_states = self.attn_boundary.prepare(
        hidden_states, forward_batch, capture_gathered=capture_gathered
    )
    hidden_states = self._run_self_attn(
        hidden_states, positions, forward_batch, zero_allocator
    )
    hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
    hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
    parallel = get_parallel()
    if (
        parallel.tp_size == 32 and parallel.ep_size == 4
        and parallel.moe_tp_size == 8 and parallel.moe_dp_size == 1
        and parallel.attn_dp_size == 4 and parallel.attn_tp_size == 8
        and parallel.attn_cp_size == parallel.attn_dcp_size == parallel.pp_size == 1
        and isinstance(self.mlp, KimiK3MoE)
        and self.mlp.use_latent_moe and self.mlp._routed_needs_reduce
        and self.mlp.shared_experts is not None
        and not self.mlp._shared_experts_tp1 and not self.mlp._shared_experts_tp_comm
        and not self.mlp._sbo_shared_overlap and not self._ffn_writes_stream
        and not self.mlp._use_mega_moe and not self.mlp._eligible_for_fused_front
        and forward_batch.forward_mode.is_target_verify()
        and forward_batch.spec_algorithm is not None
        and forward_batch.spec_algorithm.is_dspark()
        and forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
        and forward_batch.global_num_tokens_padded_cpu is None
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        from sglang.srt.layers.dp_attention import dp_gather_slot, world_dp_gather_enabled
        from sglang.srt.runtime_context import get_forward

        sizes = forward_batch.global_num_tokens_cpu
        if (
            not world_dp_gather_enabled()
            and not get_forward().attn_tp_sequence_sharded
            and sizes is not None and len(sizes) == 4 and sizes[0] > 0
            and all(size == sizes[0] for size in sizes)
            and hidden_states.shape[0] == 4 * sizes[0]
        ):
            plan = self.ffn_boundary.plan
            steps = plan.path_for(forward_batch)
            if (
                self.ffn_boundary.declaration.row_transport is None
                and plan.fusions is None and steps.returns_over_dp
                and steps.output.group is None and steps.output.transform is None
                and steps.output.sum_impl is None and not steps.output.may_reduce_scatter
                and not steps.exit.reduce_scatterv and steps.exit.sum_left_to_next_input is None
                and not steps.output.update.applied_at_exit and not steps.writes_at_handoff
            ):
                from hcu_sglang.kimi31_fusions import around_moe

                slot = dp_gather_slot()
                assert slot == parallel.tp_rank // 8
                if self.layer_idx == 1 and parallel.tp_rank == 0:
                    logger.info("Kimi K3.1 EP4 DP-local latent-up projection rows=%d", sizes[0])
                with self.ffn_boundary.exit(forward_batch) as ffn_exit:
                    local = around_moe(
                        type(self.mlp)._forward_unfused, self.mlp, hidden_states,
                        prefix_sum=None, dp_local_slice=(slot * sizes[0], sizes[0]),
                    )
                    return ffn_exit.boundary._record_output(
                        local, ffn_exit._stream.residual, ffn_exit._stream,
                        ffn_exit._update, ffn_exit._declared_sum,
                    )
    if isinstance(self.mlp, KimiK3MoE) and self.mlp._use_mega_moe:
        if is_interleave_extend(forward_batch):
            from sglang.srt.layers.cp.base import get_cp_strategy

            valid_token_count = get_cp_strategy().moe_num_token_non_padded(
                forward_batch
            )
        else:
            # Padded rows (a graph bucket, or SP rows rounded up to attention TP)
            # would route stale contents onto a few experts every rank waits on.
            valid_token_count = forward_batch.moe_num_token_non_padded()
        hidden_states = self.mlp(
            hidden_states,
            prefix_sum=(
                residual_batch.written_residual(forward_batch)
                if self._ffn_writes_stream
                else None
            ),
            valid_token_count=valid_token_count,
        )
    elif self._ffn_writes_stream:
        hidden_states = self.mlp(
            hidden_states,
            prefix_sum=residual_batch.written_residual(forward_batch),
        )
    elif self.ffn_boundary.outputs_on_cp_shards(forward_batch):
        hidden_states = self.mlp(hidden_states, cp_shard_rows=True)
    else:
        hidden_states = self.mlp(hidden_states)
    return self.ffn_boundary.finish(hidden_states, forward_batch)



_HOOKS = (
    ("sglang.srt.layers.attention.dsa.dsa_indexer", "Indexer._fused_k_prepare_and_store", Indexer__fused_k_prepare_and_store),
    ("sglang.srt.layers.attention.dsa_backend", "_flashmla_kv_padded_heads", _flashmla_kv_padded_heads),
    ("sglang.srt.layers.attention.dsa_backend", "DeepseekSparseAttnBackend._forward_flashmla_kv", DeepseekSparseAttnBackend__forward_flashmla_kv),
    ("sglang.srt.layers.attention.linear.kda_backend", "KDAAttnBackend._forward_target_verify", KDAAttnBackend__forward_target_verify),
    ("sglang.srt.layers.dp_attention", "_dp_gather_via_all_gather", _dp_gather_via_all_gather),
    ("sglang.srt.layers.layer_boundary.prepare", "_reduce_update_read_dp_gather", _reduce_update_read_dp_gather),
    ("sglang.srt.layers.moe.token_dispatcher.standard", "StandardDispatcher.dispatch", StandardDispatcher_dispatch),
    ("sglang.srt.managers.scheduler_components.dp_attn", "MLPSyncBatchInfo.all_gather", MLPSyncBatchInfo_all_gather),
    ("sglang.srt.managers.scheduler_components.dp_attn", "prepare_mlp_sync_batch_raw", prepare_mlp_sync_batch_raw),
    ("sglang.srt.managers.scheduler_components.request_receiver", "SchedulerRequestReceiver._broadcast_reqs_across_ranks", SchedulerRequestReceiver__broadcast_reqs_across_ranks),
    ("sglang.srt.models.kimi_k3", "KimiK3MoE.__init__", _KimiK3MoEMethods.__init__),
    ("sglang.srt.models.kimi_k3", "KimiK3MoE._forward_unfused", KimiK3MoE__forward_unfused),
    ("sglang.srt.models.kimi_k3", "KimiK3DecoderLayer.forward", KimiK3DecoderLayer_forward),
)


def _bind(fn, host, owner, original):
    closure = fn.__closure__
    if fn.__code__.co_freevars == ("__class__",):
        closure = ((lambda: owner).__closure__[0],)
    bound = FunctionType(fn.__code__, vars(host), fn.__name__, original.__defaults__, closure)
    bound.__kwdefaults__ = {**(fn.__kwdefaults__ or {}), **(original.__kwdefaults__ or {})}
    return bound


def register_hooks():
    if not enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    scheduler = import_module("sglang.srt.managers.scheduler_components.dp_attn")
    scheduler._FIXED_SHAPE_DP_SYNC_MASK = os.environ.get("HCU_FIXED_SHAPE_DP_SYNC_MASK") == "1"
    scheduler._CPU_DP_SYNC = os.environ.get("HCU_CPU_DP_SYNC") == "1"
    for module, name, fn in _HOOKS:
        host = import_module(module)
        owner_name, _, attr = name.rpartition(".")
        owner = getattr(host, owner_name) if owner_name else host
        original = getattr(owner, attr)
        HookRegistry.register(f"{module}.{name}", _bind(fn, host, owner, original), HookType.REPLACE)
