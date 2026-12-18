"""Validate MOE TP and async TP memory usage for Hy4-preview-FP8.

Usage:
    torchrun --standalone --nproc-per-node=2 tests/test_tp_symmetric_memory_usage.py
    mpirun -n 2 env SYMM_TOKENS_PER_RANK=1024 SYMM_MEMORY_ITERATIONS=10 \
        python -u tests/test_tp_symmetric_memory_usage.py
"""

import os

os.environ.setdefault("DEEP_SYMM_DEBUG", "1")

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as _init_torch_distributed

import deep_symm.async_tp as async_tp
from deep_symm.moe_tp import SymmBuffer

# https://huggingface.co/tencent/Hy4-preview-FP8/blob/main/config.json
HIDDEN = 6144
TOPK = 8
ROUTED_EXPERTS = 256
DISPATCH_GROUP_SIZE = 32
TOKENS_PER_RANK = int(os.getenv("SYMM_TOKENS_PER_RANK", "256"))
ASYNC_OUT_FEATURES = 256
ITERATIONS = int(os.getenv("SYMM_MEMORY_ITERATIONS", "10"))
RING_SIGNAL_PAD_SLOTS_PER_RANK = 1024


def init_distributed() -> tuple[int, int, dist.ProcessGroup]:
    rank, world_size, _ = _init_torch_distributed("29618")
    if world_size < 2:
        raise RuntimeError("symmetric-memory usage test requires at least two ranks")

    group = dist.new_group(list(range(world_size)))
    return rank, world_size, group


def expected_moe_workspace_size(world_size: int) -> int:
    scale_cols = (HIDDEN + DISPATCH_GROUP_SIZE - 1) // DISPATCH_GROUP_SIZE
    data_bytes = (
        TOKENS_PER_RANK
        * world_size
        * (
            HIDDEN * torch.bfloat16.itemsize
            + TOPK * torch.int16.itemsize
            + TOPK * torch.float32.itemsize
            + scale_cols * torch.float8_e8m0fnu.itemsize
        )
    )
    aligned_data_bytes = (data_bytes + 127) // 128 * 128
    signal_bytes = world_size * RING_SIGNAL_PAD_SLOTS_PER_RANK * torch.int32.itemsize
    return aligned_data_bytes + signal_bytes


def get_xpu_memory_usage() -> tuple[int, int]:
    torch.xpu.synchronize()
    return torch.xpu.memory_allocated(), torch.xpu.memory_reserved()


def memory_delta(before: tuple[int, int], after: tuple[int, int]) -> tuple[int, int]:
    return after[0] - before[0], after[1] - before[1]


def main() -> None:
    if ITERATIONS <= 0:
        raise ValueError("SYMM_MEMORY_ITERATIONS must be positive")

    rank, world_size, group = init_distributed()
    try:
        device = torch.device("xpu", torch.xpu.current_device())
        group_name = group.group_name
        async_tp._group_name_to_workspace_tensor.pop(group_name, None)

        scale_cols = (HIDDEN + DISPATCH_GROUP_SIZE - 1) // DISPATCH_GROUP_SIZE
        num_tokens = TOKENS_PER_RANK * world_size
        hidden_shard = torch.rand(TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        local_scale = torch.full(
            (TOKENS_PER_RANK, scale_cols),
            1.0,
            device=device,
            dtype=torch.float8_e8m0fnu,
        )
        topk_idx = torch.randint(
            ROUTED_EXPERTS,
            (TOKENS_PER_RANK, TOPK),
            device=device,
            dtype=torch.int32,
        )
        topk_weights = torch.rand(TOKENS_PER_RANK, TOPK, device=device, dtype=torch.float32)
        topk_weights /= topk_weights.sum(dim=1, keepdim=True)
        remap_hidden_states = torch.empty(
            num_tokens * TOPK,
            HIDDEN,
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        permuted_scale_out = torch.empty(
            num_tokens * TOPK,
            scale_cols,
            device=device,
            dtype=torch.float8_e8m0fnu,
        )
        weight = (
            torch.rand(
                ASYNC_OUT_FEATURES,
                HIDDEN,
                device=device,
                dtype=torch.bfloat16,
            )
            .to(torch.float8_e4m3fn)
            .T
        )
        weight_scale = torch.full(
            (ASYNC_OUT_FEATURES, scale_cols),
            1.0,
            device=device,
            dtype=torch.float8_e8m0fnu,
        )

        expected_moe_bytes = expected_moe_workspace_size(world_size)
        moe_buffer = None
        moe_memory_records = []
        for _ in range(ITERATIONS):
            memory_before = get_xpu_memory_usage()
            if moe_buffer is None:
                moe_buffer = SymmBuffer(
                    group,
                    num_max_tokens_per_rank=TOKENS_PER_RANK,
                    hidden=HIDDEN,
                    num_topk=TOPK,
                    combine_reduce_type=torch.bfloat16,
                    dispatch_scale_dtype=torch.float8_e8m0fnu,
                    dispatch_group_size=DISPATCH_GROUP_SIZE,
                )
                assert moe_buffer.workspace_size_bytes == expected_moe_bytes
            remap_hidden_states_result, permuted_scale, handle = moe_buffer.allgather_local_permute_fusion_with_scale(
                hidden_shard=hidden_shard,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=ROUTED_EXPERTS,
                remap_hidden_states=remap_hidden_states,
                scale=local_scale,
                permuted_scale_out=permuted_scale_out,
            )
            assert remap_hidden_states_result.data_ptr() == remap_hidden_states.data_ptr()
            assert permuted_scale.data_ptr() == permuted_scale_out.data_ptr()
            assert handle.global_scale.shape == (num_tokens, scale_cols)
            memory_after = get_xpu_memory_usage()
            moe_memory_records.append((*memory_before, *memory_after))

        os.environ["DEEP_SYMM_NO_NATIVE"] = "1"
        os.environ["ASYNC_TP_RING_AG"] = "1"
        async_memory_records = []
        for _ in range(ITERATIONS):
            memory_before = get_xpu_memory_usage()
            async_output = async_tp.fused_all_gather_scaled_matmul_v2(
                hidden_shard,
                weight,
                local_scale,
                weight_scale,
                async_tp.ScalingType.BlockWise1x32,
                async_tp.ScalingType.BlockWise1x32,
                0,
                group_name,
                out_dtype=torch.bfloat16,
            )
            assert async_output.shape == (num_tokens, ASYNC_OUT_FEATURES)
            memory_after = get_xpu_memory_usage()
            async_memory_records.append((*memory_before, *memory_after))
            del async_output

        async_return_a_memory_records = []
        for _ in range(ITERATIONS):
            memory_before = get_xpu_memory_usage()
            gathered_a, gathered_scale, async_output = async_tp.fused_all_gather_scaled_matmul_v2(
                hidden_shard,
                weight,
                local_scale,
                weight_scale,
                async_tp.ScalingType.BlockWise1x32,
                async_tp.ScalingType.BlockWise1x32,
                0,
                group_name,
                out_dtype=torch.bfloat16,
                return_A=True,
            )
            assert gathered_a.shape == (num_tokens, HIDDEN)
            assert gathered_scale.shape == (num_tokens, scale_cols)
            assert async_output.shape == (num_tokens, ASYNC_OUT_FEATURES)
            memory_after = get_xpu_memory_usage()
            async_return_a_memory_records.append((*memory_before, *memory_after))
            del gathered_a, gathered_scale, async_output

        slot_bytes = TOKENS_PER_RANK * (
            HIDDEN * torch.float8_e4m3fn.itemsize + scale_cols * torch.float8_e8m0fnu.itemsize
        )
        slot_bytes = (slot_bytes + 15) // 16 * 16
        expected_async_bytes = slot_bytes * world_size
        async_tensor = async_tp._group_name_to_workspace_tensor[group_name]
        assert async_tensor is not None
        actual_async_bytes = async_tensor.numel() * async_tensor.element_size()
        assert actual_async_bytes == expected_async_bytes

        moe_local_buffer = moe_buffer.workspace.get_buffer(rank, (1,), torch.uint8, storage_offset=0)
        assert moe_local_buffer.data_ptr() != async_tensor.data_ptr()

        api_records = (
            ("moe_tp", moe_memory_records),
            ("async_tp", async_memory_records),
            ("async_tp_return_a", async_return_a_memory_records),
        )

        mib = 1024 * 1024
        for printing_rank in range(world_size):
            if rank == printing_rank:
                print(f"PyTorch XPU memory for rank {rank} per iteration (MiB):", flush=True)
                print(
                    "| API | iter | allocated before | allocated after | allocated delta | "
                    "reserved before | reserved after | reserved delta |",
                    flush=True,
                )
                print("|:---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
                for api_name, records in api_records:
                    for iteration, (before_alloc, before_reserved, after_alloc, after_reserved) in enumerate(
                        records, start=1
                    ):
                        print(
                            f"| {api_name} | {iteration} | {before_alloc / mib:.3f} | "
                            f"{after_alloc / mib:.3f} | {(after_alloc - before_alloc) / mib:.3f} | "
                            f"{before_reserved / mib:.3f} | {after_reserved / mib:.3f} | "
                            f"{(after_reserved - before_reserved) / mib:.3f} |",
                            flush=True,
                        )

                print(f"PyTorch XPU memory delta summary for rank {rank} (MiB):", flush=True)
                print(
                    "| API | first allocated | steady avg allocated | first reserved | steady avg reserved |",
                    flush=True,
                )
                print("|:---|---:|---:|---:|---:|", flush=True)
                for api_name, records in api_records:
                    deltas = [memory_delta(record[:2], record[2:]) for record in records]
                    steady_deltas = deltas[1:] or deltas
                    print(
                        f"| {api_name} | {deltas[0][0] / mib:.3f} | "
                        f"{sum(delta[0] for delta in steady_deltas) / len(steady_deltas) / mib:.3f} | "
                        f"{deltas[0][1] / mib:.3f} | "
                        f"{sum(delta[1] for delta in steady_deltas) / len(steady_deltas) / mib:.3f} |",
                        flush=True,
                    )
                print(
                    f"symmetric memory on rank {rank}: "
                    f"moe_tp={expected_moe_bytes / mib:.3f} MiB, "
                    f"async_tp={actual_async_bytes / mib:.3f} MiB, "
                    f"total={(expected_moe_bytes + actual_async_bytes) / mib:.3f} MiB",
                    flush=True,
                )
            dist.barrier(group=group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
