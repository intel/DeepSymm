import argparse
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import _plain_all_gather_matmul, fused_all_gather_matmul  # usort: skip

parser = argparse.ArgumentParser(description="test_symm")
parser.add_argument("M", type=int, nargs="?", default=4096, help="M value")
parser.add_argument("N", type=int, nargs="?", default=2048, help="N value")
parser.add_argument("K", type=int, nargs="?", default=4096, help="K value")
parser.add_argument(
    "--return_A",
    "--return-a",
    dest="return_a",
    action="store_true",
    help="Include returning the gathered A tensor in performance measurements",
)

args = parser.parse_args()

print("M = ", args.M)
print("N = ", args.N)
print("K = ", args.K)
print("return_A = ", args.return_a)

BATCH = 1
M = args.M  # 512 #4096
N = args.N  # 128 #1792
K = args.K  # 128 #4096
perf_return_a = args.return_a
Loop = 20
enable_profile = False

rank, world_size, _ = init_distributed("29513")


def test_allgather_matmul(rank, world_size):
    # todo: only need for accuracy check, otherwise performance loss
    # torch.use_deterministic_algorithms(True, warn_only=True)

    group = dist.group.WORLD

    torch.manual_seed(42 + rank)
    A_shard = torch.rand(M, K, device="xpu", dtype=torch.bfloat16)
    B = torch.rand(K, N, device="xpu", dtype=torch.bfloat16)

    begin_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(Loop - 5)]
    end_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(Loop - 5)]

    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(Loop - 5)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(Loop - 5)]

    if enable_profile:
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        )
    else:
        prof = nullcontext()

    with prof:
        # warm up fallback aten ops
        for _ in range(10):
            _ = _plain_all_gather_matmul(
                A_shard,
                B,
                gather_dim=0,
                group_name=group.group_name,
                return_A=perf_return_a,
            )
        torch.xpu.synchronize()
        for i in range(Loop):
            if i >= 5:
                begin_events_ref[i - 5].record()
            _plain_all_gather_matmul(
                A_shard,
                B,
                gather_dim=0,
                group_name=group.group_name,
                return_A=perf_return_a,
            )
            if i >= 5:
                end_events_ref[i - 5].record()
        torch.xpu.synchronize()

        # warm up symmetric ops
        for _ in range(10):
            _ = fused_all_gather_matmul(
                A_shard,
                B,
                gather_dim=0,
                group_name=group.group_name,
                return_A=perf_return_a,
            )
        torch.xpu.synchronize()
        print("Start to call symm memory ", flush=True)
        for i in range(Loop):
            if i >= 5:
                begin_events[i - 5].record()
            fused_all_gather_matmul(
                A_shard,
                B,
                gather_dim=0,
                group_name=group.group_name,
                return_A=perf_return_a,
            )
            if i >= 5:
                end_events[i - 5].record()
        torch.xpu.synchronize()

    gathered_A_0, mm_output_with_A_0 = _plain_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )
    gathered_A_1, mm_output_with_A_1 = fused_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )

    # -------- Accuracy check --------
    gathered_A_0, mm_output_with_A_0 = _plain_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )
    gathered_A_1, mm_output_with_A_1 = fused_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        return_A=True,
    )
    torch.xpu.synchronize()

    atol = 1e-2
    rtol = 1e-2
    max_diff = (mm_output_with_A_0 - mm_output_with_A_1).abs().max().item()
    mean_diff = (mm_output_with_A_0 - mm_output_with_A_1).abs().mean().item()
    gathered_A_match = torch.equal(gathered_A_0, gathered_A_1)
    print(
        f"[Rank {rank}] Accuracy: gathered_A_match={gathered_A_match}, max_diff={max_diff}, mean_diff={mean_diff}",
        flush=True,
    )
    assert gathered_A_match, f"[Rank {rank}] Gathered A accuracy check FAILED"
    assert torch.allclose(mm_output_with_A_0, mm_output_with_A_1, atol=atol, rtol=rtol), (
        f"[Rank {rank}] Accuracy check FAILED: max_diff={max_diff}, mean_diff={mean_diff} (atol={atol}, rtol={rtol})"
    )

    # -------- Accuracy check with explicit fp32 output --------
    gathered_A_fp32_ref, mm_output_fp32_ref = _plain_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        out_dtype=torch.float32,
        return_A=True,
    )
    gathered_A_fp32, mm_output_fp32 = fused_all_gather_matmul(
        A_shard,
        B,
        gather_dim=0,
        group_name=group.group_name,
        out_dtype=torch.float32,
        return_A=True,
    )
    torch.xpu.synchronize()

    fp32_max_diff = (mm_output_fp32_ref - mm_output_fp32).abs().max().item()
    fp32_mean_diff = (mm_output_fp32_ref - mm_output_fp32).abs().mean().item()
    fp32_gathered_A_match = torch.equal(gathered_A_fp32_ref, gathered_A_fp32)
    print(
        f"[Rank {rank}] FP32 out_dtype accuracy: gathered_A_match={fp32_gathered_A_match}, "
        f"max_diff={fp32_max_diff}, mean_diff={fp32_mean_diff}",
        flush=True,
    )
    assert fp32_gathered_A_match, f"[Rank {rank}] FP32 out_dtype gathered A accuracy check FAILED"
    assert mm_output_fp32.dtype == torch.float32, (
        f"[Rank {rank}] FP32 out_dtype check FAILED: output dtype is {mm_output_fp32.dtype}"
    )
    assert torch.allclose(mm_output_fp32_ref, mm_output_fp32, atol=atol, rtol=rtol), (
        f"[Rank {rank}] FP32 out_dtype accuracy check FAILED: max_diff={fp32_max_diff}, "
        f"mean_diff={fp32_mean_diff} (atol={atol}, rtol={rtol})"
    )

    # Queue changing inputs without synchronizing between fused calls.
    cases = []
    for _ in range(3):
        next_A = torch.randn_like(A_shard)
        next_B = torch.randn_like(B)
        expected = _plain_all_gather_matmul(next_A, next_B, 0, group.group_name, return_A=True)
        cases.append((next_A, next_B, expected))
    outputs = [
        fused_all_gather_matmul(next_A, next_B, 0, group.group_name, return_A=index % 2 == 0)
        for index, (next_A, next_B, _) in enumerate(cases)
    ]
    for index, ((_, _, expected), result) in enumerate(zip(cases, outputs)):
        if index % 2 == 0:
            gathered, actual = result
            assert torch.equal(gathered, expected[0]), f"[Rank {rank}] Changing-input gathered A failed: case={index}"
        else:
            actual = result
        relative_error = (actual.float() - expected[1].float()).norm() / expected[1].float().norm()
        dist.all_reduce(relative_error, op=dist.ReduceOp.MAX)
        error = relative_error.item()
        print(f"[Rank {rank}] Changing-input case={index}: relative_error={error:.4g}", flush=True)
        assert error < 2e-2, f"[Rank {rank}] Changing-input allgather matmul failed: case={index}, error={error}"

    latencies_ref = [b.elapsed_time(e) for b, e in zip(begin_events_ref, end_events_ref)]
    latencies = [b.elapsed_time(e) for b, e in zip(begin_events, end_events)]

    if enable_profile:
        prof.export_chrome_trace("./profile_kineto_trace_" + str(rank) + ".json")

    dist.destroy_process_group()
    print(
        f"[Fallback time in rank {rank}]: average time = {sum(latencies_ref) / len(latencies_ref)} detail lists = {latencies_ref} ms"
    )
    print(
        f"[Symm ops time in rank {rank}]: average time = {sum(latencies) / len(latencies)} detail lists =  {latencies} ms"
    )


test_allgather_matmul(rank, world_size)
