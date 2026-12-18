import argparse
import time
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import (  # usort: skip
    _plain_all_gather_scaled_matmul,
    fused_all_gather_scaled_matmul_v2,
    ScalingType,
)

parser = argparse.ArgumentParser(description="test_allgather_scaled_matmul_v2")
parser.add_argument("M", type=int, nargs="?", default=4096)
parser.add_argument("N", type=int, nargs="?", default=2048)
parser.add_argument("K", type=int, nargs="?", default=4096)
parser.add_argument(
    "--scale_mode",
    default="tensor-wise",
    choices=[
        "tensor-wise",
        "row-wise-replicated",
        "row-wise-sharded",
        "block-wise-replicated",
        "block-wise-sharded",
        "mxfp8-replicated",
        "mxfp8-sharded",
        "mxfp4-replicated",
        "mxfp4-sharded",
    ],
)
parser.add_argument(
    "--return_A",
    "--return-a",
    dest="return_a",
    action="store_true",
    help="Include returning the gathered A tensor in performance measurements",
)
args = parser.parse_args()

print("M = ", args.M, flush=True)
print("N = ", args.N, flush=True)
print("K = ", args.K, flush=True)
print("scale_mode = ", args.scale_mode, flush=True)
print("return_A = ", args.return_a, flush=True)

Loop = 20
perf_return_a = args.return_a
enable_profile = False

rank, world_size, _ = init_distributed("29823")


def make_scales(rank: int, world_size: int):
    if args.scale_mode == "tensor-wise":
        return (
            torch.tensor(0.1, device="xpu"),
            torch.tensor(0.1, device="xpu"),
            ScalingType.TensorWise.value,
            ScalingType.TensorWise.value,
        )
    if args.scale_mode == "row-wise-sharded":
        return (
            torch.full((args.M, 1), 0.1 + rank * 0.01, device="xpu"),
            torch.full((1, args.N), 0.1, device="xpu"),
            ScalingType.RowWise.value,
            ScalingType.RowWise.value,
        )
    if args.scale_mode == "row-wise-replicated":
        return (
            torch.full((args.M * world_size, 1), 0.1, device="xpu"),
            torch.full((1, args.N), 0.1, device="xpu"),
            ScalingType.RowWise.value,
            ScalingType.RowWise.value,
        )
    if args.scale_mode.startswith("block-wise"):
        rows = args.M if args.scale_mode.endswith("sharded") else args.M * world_size
        return (
            torch.full((rows, (args.K + 127) // 128), 0.125, dtype=torch.float32, device="xpu"),
            torch.full(
                ((args.K + 127) // 128, (args.N + 127) // 128),
                0.125,
                dtype=torch.float32,
                device="xpu",
            ),
            ScalingType.BlockWise1x128.value,
            ScalingType.BlockWise128x128.value,
        )
    rows = args.M if args.scale_mode.endswith("sharded") else args.M * world_size
    if args.scale_mode.startswith("mxfp4"):
        # Logical K; the FP4 operands carry K/2 packed bytes.
        assert args.K % 32 == 0, "MXFP4 needs K divisible by 32"
    return (
        torch.full(
            (rows, (args.K + 31) // 32),
            0.125,
            dtype=torch.float8_e8m0fnu,
            device="xpu",
        ),
        torch.full(
            (args.N, (args.K + 31) // 32),
            0.125,
            dtype=torch.float8_e8m0fnu,
            device="xpu",
        ),
        ScalingType.BlockWise1x32.value,
        ScalingType.BlockWise1x32.value,
    )


def test_allgather_scaled_matmul_v2(rank: int, world_size: int):
    group = dist.group.WORLD
    gather_dim = 0
    torch.manual_seed(42 + rank)
    if args.scale_mode.startswith("mxfp4"):
        # Random packed E2M1 (two values per byte) as float4_e2m1fn_x2.
        A_shard = torch.randint(0, 256, (args.M, args.K // 2), device="xpu", dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        B = torch.randint(0, 256, (args.N, args.K // 2), device="xpu", dtype=torch.uint8).view(torch.float4_e2m1fn_x2).T
    else:
        A_shard = torch.rand(args.M, args.K, device="xpu", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        B = torch.rand(args.N, args.K, device="xpu", dtype=torch.bfloat16).to(torch.float8_e4m3fn).T
    A_scale, B_scale, recipe_a, recipe_b = make_scales(rank, world_size)
    common = {
        "bias": None,
        "result_scale": None,
        "out_dtype": torch.bfloat16,
        "use_fast_accum": False,
    }

    print(
        f"[Rank {rank}] Initialized, A_shard.shape={A_shard.shape}, B.shape={B.shape}, scale_mode={args.scale_mode}",
        flush=True,
    )

    TIMED = Loop - 5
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

    with prof:
        # -------- Fallback (allgather + scaled_gemm) --------
        for _ in range(10):
            _plain_all_gather_scaled_matmul(
                A_shard,
                B,
                A_scale,
                B_scale,
                gather_dim,
                group.group_name,
                return_A=perf_return_a,
                recipe_a=recipe_a,
                recipe_b=recipe_b,
                **common,
            )
        torch.xpu.synchronize()
        call_times_ref = []
        for i in range(Loop):
            if i >= 5:
                begin_events_ref[i - 5].record()
            t0 = time.perf_counter()
            _plain_all_gather_scaled_matmul(
                A_shard,
                B,
                A_scale,
                B_scale,
                gather_dim,
                group.group_name,
                return_A=perf_return_a,
                recipe_a=recipe_a,
                recipe_b=recipe_b,
                **common,
            )
            if i >= 5:
                call_times_ref.append((time.perf_counter() - t0) * 1000)
                end_events_ref[i - 5].record()
        torch.xpu.synchronize()

        # -------- Symm ops (allgather + scaled_gemm v2) --------
        try:
            for _ in range(10):
                fused_all_gather_scaled_matmul_v2(
                    A_shard,
                    B,
                    A_scale,
                    B_scale,
                    recipe_a,
                    recipe_b,
                    gather_dim,
                    group.group_name,
                    return_A=perf_return_a,
                    **common,
                )
        except Exception as e:
            print(f"[Rank {rank}] ERROR during warm-up: {e}", flush=True)
            import traceback

            traceback.print_exc()
            raise

        torch.xpu.synchronize()
        print(f"[Rank {rank}] Warm-up completed, starting timed runs...", flush=True)
        for i in range(Loop):
            if i >= 5:
                begin_events[i - 5].record()
            fused_all_gather_scaled_matmul_v2(
                A_shard,
                B,
                A_scale,
                B_scale,
                recipe_a,
                recipe_b,
                gather_dim,
                group.group_name,
                return_A=perf_return_a,
                **common,
            )
            if i >= 5:
                end_events[i - 5].record()
        torch.xpu.synchronize()

    # -------- Accuracy check --------
    gathered_ref, gathered_scale_ref, output_ref = _plain_all_gather_scaled_matmul(
        A_shard,
        B,
        A_scale,
        B_scale,
        gather_dim,
        group.group_name,
        return_A=True,
        recipe_a=recipe_a,
        recipe_b=recipe_b,
        **common,
    )
    gathered, gathered_scale, output = fused_all_gather_scaled_matmul_v2(
        A_shard,
        B,
        A_scale,
        B_scale,
        recipe_a,
        recipe_b,
        gather_dim,
        group.group_name,
        return_A=True,
        **common,
    )
    torch.xpu.synchronize()

    atol = 1e-1 if args.scale_mode == "tensor-wise" else 5e-1
    rtol = 1e-1
    max_diff = (output_ref - output).abs().max().item()
    mean_diff = (output_ref - output).abs().mean().item()
    gathered_match = torch.equal(gathered_ref, gathered)
    gathered_scale_match = torch.equal(gathered_scale_ref, gathered_scale)
    print(
        f"[Rank {rank}] Accuracy: gathered_A_match={gathered_match}, "
        f"gathered_A_scale_match={gathered_scale_match}, "
        f"max_diff={max_diff}, mean_diff={mean_diff}",
        flush=True,
    )
    assert gathered_match, f"[Rank {rank}] Gathered A accuracy check FAILED"
    assert gathered_scale_match, f"[Rank {rank}] Gathered A_scale accuracy check FAILED"
    assert torch.allclose(output_ref, output, atol=atol, rtol=rtol), (
        f"[Rank {rank}] Accuracy check FAILED: max_diff={max_diff}, mean_diff={mean_diff} (atol={atol}, rtol={rtol})"
    )

    def random_scale(scale: torch.Tensor) -> torch.Tensor:
        if scale.dtype == torch.float8_e8m0fnu:
            return torch.randint_like(scale.view(torch.uint8), 122, 129).view(scale.dtype)
        return torch.rand_like(scale) * 0.125 + 0.0625

    # Queue changing inputs and scales without synchronizing between fused calls.
    cases = []
    for _ in range(3):
        if args.scale_mode.startswith("mxfp4"):
            next_A = torch.randint_like(A_shard.view(torch.uint8), 0, 256).view(A_shard.dtype)
            next_B = torch.randint_like(B.view(torch.uint8), 0, 256).view(B.dtype)
        else:
            next_A = torch.randn_like(A_shard, dtype=torch.float32).to(A_shard.dtype)
            next_B = torch.randn_like(B, dtype=torch.float32).to(B.dtype)
        next_A_scale = random_scale(A_scale)
        next_B_scale = random_scale(B_scale)
        inputs = (next_A, next_B, next_A_scale, next_B_scale)
        expected = _plain_all_gather_scaled_matmul(
            *inputs, gather_dim, group.group_name, recipe_a=recipe_a, recipe_b=recipe_b, return_A=True, **common
        )
        cases.append((inputs, expected))
    outputs = [
        fused_all_gather_scaled_matmul_v2(
            *inputs, recipe_a, recipe_b, gather_dim, group.group_name, return_A=index % 2 == 0, **common
        )
        for index, (inputs, _) in enumerate(cases)
    ]
    for index, ((_, expected), result) in enumerate(zip(cases, outputs)):
        if index % 2 == 0:
            gathered, gathered_scale, actual = result
            assert torch.equal(gathered.view(torch.uint8), expected[0].view(torch.uint8)), (
                f"[Rank {rank}] Changing-input gathered A failed: case={index}"
            )
            assert torch.equal(
                gathered_scale.reshape(-1).view(torch.uint8), expected[1].reshape(-1).view(torch.uint8)
            ), f"[Rank {rank}] Changing-input gathered scale failed: case={index}"
        else:
            actual = result
        relative_error = (actual.float() - expected[2].float()).norm() / expected[2].float().norm()
        dist.all_reduce(relative_error, op=dist.ReduceOp.MAX)
        error = relative_error.item()
        print(f"[Rank {rank}] Changing-input case={index}: relative_error={error:.4g}", flush=True)
        assert error < 2e-2, f"[Rank {rank}] Changing-input scaled allgather matmul failed: case={index}, error={error}"

    # -------- Print results --------
    latencies_ref = [b.elapsed_time(e) for b, e in zip(begin_events_ref, end_events_ref)]
    latencies = [b.elapsed_time(e) for b, e in zip(begin_events, end_events)]

    if enable_profile:
        print(f"[Rank {rank}] Exporting profile...", flush=True)
        prof.export_chrome_trace(
            "./profile_kineto_trace_allgather_scaled_matmul_v2_M"
            + str(args.M)
            + "_N"
            + str(args.N)
            + "_K"
            + str(args.K)
            + "_rank"
            + str(rank)
            + ".json"
        )
        print(f"[Rank {rank}] Profile exported", flush=True)

    dist.destroy_process_group()
    print(
        f"[Fallback time in rank {rank}]: average time = {sum(latencies_ref) / len(latencies_ref)} "
        f"detail lists = {latencies_ref} ms"
    )
    print(
        f"[Symm ops time in rank {rank}]: average time = {sum(latencies) / len(latencies)} "
        f"detail lists =  {latencies} ms"
    )


test_allgather_scaled_matmul_v2(rank, world_size)
