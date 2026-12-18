import argparse
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import _plain_matmul_reduce_scatter, fused_matmul_reduce_scatter  # usort: skip

parser = argparse.ArgumentParser(description="test_symm")
parser.add_argument("M", type=int, nargs="?", default=8192, help="M value")
parser.add_argument("N", type=int, nargs="?", default=4096, help="N value")
parser.add_argument("K", type=int, nargs="?", default=8192, help="K value")
args = parser.parse_args()

print("M = ", args.M, flush=True)
print("N = ", args.N, flush=True)
print("K = ", args.K, flush=True)

BATCH = 1
M = args.M
N = args.N
K = args.K
Loop = 10
enable_profile = False

rank, world_size, _ = init_distributed("29823")


def test_matmul_reducescatter(rank, world_size):
    # todo: only need for accuracy check, otherwise performance loss
    # torch.use_deterministic_algorithms(True, warn_only=True)

    group = dist.group.WORLD

    torch.manual_seed(42 + rank)
    A = torch.rand(M, K, device="xpu", dtype=torch.bfloat16)
    B = torch.rand(K, N, device="xpu", dtype=torch.bfloat16)
    scatter_dim = 0

    begin_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(Loop)]
    end_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(Loop)]

    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(Loop)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(Loop)]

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
        for _ in range(Loop):
            output_0 = _plain_matmul_reduce_scatter(A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name)
        torch.xpu.synchronize()
        for i in range(Loop):
            begin_events_ref[i].record()
            output_0 = _plain_matmul_reduce_scatter(A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name)
            end_events_ref[i].record()
        torch.xpu.synchronize()
        print("Start to call fused_matmul_reduce_scatter", flush=True)
        # warm up symmetric ops
        for _ in range(Loop):
            output_1 = fused_matmul_reduce_scatter(A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name)
        torch.xpu.synchronize()
        for i in range(Loop):
            begin_events[i].record()
            output_1 = fused_matmul_reduce_scatter(A, B, "avg", scatter_dim=scatter_dim, group_name=group.group_name)
            end_events[i].record()
        torch.xpu.synchronize()

    latencies_ref = [b.elapsed_time(e) for b, e in zip(begin_events_ref, end_events_ref)]
    latencies = [b.elapsed_time(e) for b, e in zip(begin_events, end_events)]

    if enable_profile:
        prof.export_chrome_trace("./profile_kineto_trace_" + str(rank) + ".json")

    # -------- Accuracy check --------
    # bf16 reduce-scatter accumulates O(group_size*K) products of magnitude ~K,
    # so the hierarchical grouping rounds in a different order than the reference
    # reduce_scatter. At K=8192 the output magnitude (~2048) has a bf16 ulp of
    # ~8-16, which exceeds a 1e-2 tolerance even for a numerically-correct result.
    # Use a bf16-appropriate relative tolerance.
    atol = 2e-2
    rtol = 2e-2
    max_diff = (output_0 - output_1).abs().max().item()
    mean_diff = (output_0 - output_1).abs().mean().item()
    print(f"[Rank {rank}] Accuracy: max_diff={max_diff}, mean_diff={mean_diff}", flush=True)
    assert torch.allclose(output_0, output_1, atol=atol, rtol=rtol), (
        f"[Rank {rank}] Accuracy check FAILED: max_diff={max_diff}, mean_diff={mean_diff} (atol={atol}, rtol={rtol})"
    )

    # Identical inputs can hide stale partial sums when the workspace is reused.
    for _ in range(3):
        next_A = torch.randn_like(A)
        expected = _plain_matmul_reduce_scatter(next_A, B, "sum", scatter_dim, group.group_name)
        actual = fused_matmul_reduce_scatter(next_A, B, "sum", scatter_dim, group.group_name)
        relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
        dist.all_reduce(relative_error, op=dist.ReduceOp.MAX)
        assert relative_error.item() < 2e-2, f"Changing-input reduce-scatter failed: {relative_error.item()}"

    dist.destroy_process_group()
    print(
        f"[Fallback time in rank {rank}]: average time = {sum(latencies_ref) / len(latencies_ref)} detail lists = {latencies_ref} ms"
    )
    print(
        f"[Symm ops time in rank {rank}]: average time = {sum(latencies) / len(latencies)} detail lists =  {latencies} ms"
    )


test_matmul_reducescatter(rank, world_size)
