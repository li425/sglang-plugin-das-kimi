"""MORI-EP StandardMoE adapter for Kimi K3.1, 2x8, expert-major INT8 and BF16 output."""

import torch
import torch.distributed as dist


def initialize(group):
    import mori

    if not hasattr(mori, "shmem") or not hasattr(mori.shmem, "shmem_torch_process_group_init"):
        raise RuntimeError("MORI package lacks shmem_torch_process_group_init")
    assert group.size() == 16 and dist.get_rank() == group.rank() and torch.cuda.current_device() == group.rank() % 8
    assert not torch.cuda.is_current_stream_capturing()
    name = dist.distributed_c10d._get_process_group_name(group)
    if str(name) == "None":
        name = "k31_mori_16"
        dist.distributed_c10d._register_process_group(name, group)
    rc = mori.shmem.shmem_torch_process_group_init(name)
    if rc not in (None, 0):
        raise RuntimeError(("MORI initialization failed", rc))
    dist.barrier(group=group)


def new_op(group, cap=16, blocks=32, rdma=16):
    import mori

    cfg = mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16,
        rank=group.rank(),
        world_size=16,
        hidden_dim=3584,
        scale_dim=1,
        scale_type_size=4,
        max_token_type_size=2,
        max_num_inp_token_per_rank=cap,
        num_experts_per_rank=56,
        num_experts_per_token=16,
        block_num=blocks,
        rdma_block_num=rdma,
        warp_num_per_block=8,
        num_qp_per_pe=4,
        gpu_per_node=8,
        kernel_type=mori.ops.EpDispatchCombineKernelType.InterNodeV1LLChunkedSync,
        dispatch_quant_type="int8",
        chunk_size=32,
        combine_zero_copy=False,
    )
    op = mori.ops.EpDispatchCombineOp(cfg)
    buf = op.get_standard_moe_combine_input_buffer(dtype=torch.bfloat16, hidden_dim=3584)
    assert buf.is_contiguous() and buf.is_cuda and buf.shape == (56, 16 * cap, 3584)
    dist.barrier(group=group)
    return op, buf


def dispatch(op, x, ids, weights):
    assert x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == 3584 and x.is_cuda
    assert x.is_contiguous() and ids.shape == weights.shape == (x.shape[0], 16)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert ids.is_contiguous() and weights.is_contiguous() and ids.device == x.device == weights.device
    packed, count, sources, _ = op.dispatch_standard_moe(
        input=x, scales=None, weights=weights, indices=ids
    )
    assert packed[0].dtype == torch.int8 and packed[1].dtype == torch.float32 and packed[0].is_contiguous()
    assert count.dtype == torch.int32 and count.shape == (56,)
    return packed, count, sources


def combine(op, buf, ids, w):
    return op.combine_standard_moe(input=buf, indices=ids, weights=w)[: ids.shape[0]]
