import argparse
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import (  # usort: skip
    _plain_scaled_matmul_reduce_scatter,
    fused_scaled_matmul_v2_reduce_scatter,
    ScalingType,
)

scale_mode_choices = ["tensor-wise", "row-wise", "block-fp8", "mxfp8", "mxfp4"]

parser = argparse.ArgumentParser(description="test_fused_scaled_matmul_v2_reducescatter")
parser.add_argument("M", type=int, nargs="?", default=8192, help="M value")
parser.add_argument("N", type=int, nargs="?", default=4096, help="N value")
parser.add_argument("K", type=int, nargs="?", default=8192, help="K value")
parser.add_argument(
    "--scale_mode",
    choices=scale_mode_choices,
    default="tensor-wise",
    help="Scale recipe (v2 API)",
)

args = parser.parse_args()

print("M = ", args.M, flush=True)
print("N = ", args.N, flush=True)
print("K = ", args.K, flush=True)
print("scale_mode = ", args.scale_mode, flush=True)

M = args.M
N = args.N
K = args.K
scale_mode = args.scale_mode
Loop = 20
WARMUP = 10
enable_profile = False

rank, world_size, _ = init_distributed("29824")


group_name = dist.group.WORLD.group_name

# Determine FP8 type
e4m3_type = torch.float8_e4m3fn


def make_scales():
    if scale_mode == "tensor-wise":
        return (
            torch.tensor(0.1, device="xpu"),
            torch.tensor(0.1, device="xpu"),
            ScalingType.TensorWise.value,
            ScalingType.TensorWise.value,
        )
    if scale_mode == "row-wise":
        return (
            torch.full((M, 1), 0.1, device="xpu"),
            torch.full((1, N), 0.1, device="xpu"),
            ScalingType.RowWise.value,
            ScalingType.RowWise.value,
        )
    if scale_mode == "block-fp8":
        return (
            torch.full((M, (K + 127) // 128), 0.125, dtype=torch.float32, device="xpu"),
            torch.full(((K + 127) // 128, (N + 127) // 128), 0.125, dtype=torch.float32, device="xpu"),
            ScalingType.BlockWise1x128.value,
            ScalingType.BlockWise128x128.value,
        )
    if scale_mode == "mxfp4":
        # Logical K; A/B carry packed K/2 float4_e2m1fn_x2 elements.
        return (
            torch.full((M, K // 32), 0.125, dtype=torch.float8_e8m0fnu, device="xpu"),
            torch.full((N, K // 32), 0.125, dtype=torch.float8_e8m0fnu, device="xpu"),
            ScalingType.BlockWise1x32.value,
            ScalingType.BlockWise1x32.value,
        )
    # mxfp8
    return (
        torch.full((M, (K + 31) // 32), 0.125, dtype=torch.float8_e8m0fnu, device="xpu"),
        torch.full((N, (K + 31) // 32), 0.125, dtype=torch.float8_e8m0fnu, device="xpu"),
        ScalingType.BlockWise1x32.value,
        ScalingType.BlockWise1x32.value,
    )


def test_scaled_matmul_v2_reduce_scatter(rank, world_size):
    # todo: only need for accuracy check, otherwise performance loss
    # torch.use_deterministic_algorithms(True, warn_only=True)

    group = dist.group.WORLD
    scatter_dim = 0

    torch.manual_seed(42 + rank)
    if scale_mode == "mxfp4":
        assert K % 32 == 0
        A = torch.randint(0, 256, (M, K // 2), device="xpu", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        B = torch.randint(0, 256, (N, K // 2), device="xpu", dtype=torch.uint8).view(torch.float4_e2m1fn_x2).T
    else:
        A = torch.rand(M, K, device="xpu", dtype=torch.bfloat16).to(e4m3_type)
        B = torch.rand(N, K, device="xpu", dtype=torch.bfloat16).to(e4m3_type).T
    A_scale, B_scale, recipe_a, recipe_b = make_scales()

    output_shape = [*A.shape[:-1], B.shape[1]]

    print(
        f"[Rank {rank}] Initialized, A.shape={A.shape}, B.shape={B.shape}, scale_mode={scale_mode}",
        flush=True,
    )

    common = {
        "reduce_op": "sum",
        "orig_scatter_dim": scatter_dim,
        "scatter_dim_after_maybe_reshape": scatter_dim,
        "group_name": group.group_name,
        "output_shape": output_shape,
        "out_dtype": torch.bfloat16,
    }

    TIMED = Loop - WARMUP

    begin_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(TIMED)]
    end_events_ref = [torch.xpu.Event(enable_timing=True) for _ in range(TIMED)]
    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(TIMED)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(TIMED)]

    if enable_profile:
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        )
    else:
        prof = nullcontext()

    # -------- Fallback (scaled_gemm + reduce_scatter) --------
    for _ in range(WARMUP):
        output_0 = _plain_scaled_matmul_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
            **common,
        )
    torch.xpu.synchronize()
    for i in range(TIMED):
        begin_events_ref[i].record()
        output_0 = _plain_scaled_matmul_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
            **common,
        )
        end_events_ref[i].record()
    torch.xpu.synchronize()
    print("Start to call fused_scaled_matmul_v2_reduce_scatter", flush=True)

    # -------- Symm ops (fused_scaled_matmul_v2_reduce_scatter) --------
    for _ in range(WARMUP):
        output_1 = fused_scaled_matmul_v2_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            recipe_a,
            recipe_b,
            **common,
        )
    torch.xpu.synchronize()
    with prof:
        for i in range(TIMED):
            begin_events[i].record()
            output_1 = fused_scaled_matmul_v2_reduce_scatter(
                A,
                B,
                A_scale,
                B_scale,
                recipe_a,
                recipe_b,
                **common,
            )
            end_events[i].record()
        torch.xpu.synchronize()

    # -------- Print results --------
    latencies_ref = [b.elapsed_time(e) for b, e in zip(begin_events_ref, end_events_ref)]
    latencies = [b.elapsed_time(e) for b, e in zip(begin_events, end_events)]

    # -------- Accuracy check --------
    atol = 5e-1
    rtol = 1e-1
    max_diff = (output_0 - output_1).abs().max().item()
    mean_diff = (output_0 - output_1).abs().mean().item()
    print(f"[Rank {rank}] Accuracy: max_diff={max_diff}, mean_diff={mean_diff}", flush=True)
    assert torch.allclose(output_0, output_1, atol=atol, rtol=rtol), (
        f"[Rank {rank}] Accuracy check FAILED: max_diff={max_diff}, mean_diff={mean_diff} (atol={atol}, rtol={rtol})"
    )

    # Identical inputs can hide stale partial sums when the workspace is reused.
    for _ in range(3):
        if scale_mode == "mxfp4":
            next_A = torch.randint_like(A.view(torch.uint8), 0, 256).view(A.dtype)
        else:
            next_A = torch.randn(A.shape, device=A.device).to(A.dtype)
        expected = _plain_scaled_matmul_reduce_scatter(
            next_A,
            B,
            A_scale,
            B_scale,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
            **common,
        )
        actual = fused_scaled_matmul_v2_reduce_scatter(next_A, B, A_scale, B_scale, recipe_a, recipe_b, **common)
        relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
        dist.all_reduce(relative_error, op=dist.ReduceOp.MAX)
        assert relative_error.item() < 2e-2, f"Changing-input scaled reduce-scatter failed: {relative_error.item()}"

    if enable_profile:
        if rank == 0:
            print(prof.key_averages().table(sort_by="self_xpu_time_total"))
        prof.export_chrome_trace(
            "./profile_kineto_trace_scaled_v2_reduce_scatter_M"
            + str(M)
            + "_N"
            + str(N)
            + "_K"
            + str(K)
            + "_rank"
            + str(rank)
            + ".json"
        )

    dist.destroy_process_group()
    print(
        f"[Fallback time in rank {rank}]: average time = {sum(latencies_ref) / len(latencies_ref)} detail lists = {latencies_ref} ms"
    )
    print(
        f"[Symm ops time in rank {rank}]: average time = {sum(latencies) / len(latencies)} detail lists =  {latencies} ms"
    )


test_scaled_matmul_v2_reduce_scatter(rank, world_size)
