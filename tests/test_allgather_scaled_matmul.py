import argparse
import time
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import (  # usort: skip
    _plain_all_gather_scaled_matmul,
    fused_all_gather_scaled_matmul,
)

scale_mode_choices = [
    "tensor-wise",
    "row-wise-replicated",
    "row-wise-sharded",
]

parser = argparse.ArgumentParser(description="test_allgather_scaled_matmul")
parser.add_argument("M", type=int, nargs="?", default=4096, help="M value")
parser.add_argument("N", type=int, nargs="?", default=2048, help="N value")
parser.add_argument("K", type=int, nargs="?", default=4096, help="K value")
parser.add_argument(
    "--scale_mode",
    type=str,
    default="tensor-wise",
    choices=scale_mode_choices,
    help="Scale mode for FP8 scaling",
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

BATCH = 1
M = args.M
N = args.N
K = args.K
scale_mode = args.scale_mode
perf_return_a = args.return_a
Loop = 20
enable_profile = False

rank, world_size, _ = init_distributed("29823")

group_name = dist.group.WORLD.group_name

# Determine FP8 type
e4m3_type = torch.float8_e4m3fn


def test_allgather_scaled_matmul(rank, world_size):
    # todo: only need for accuracy check, otherwise performance loss
    # torch.use_deterministic_algorithms(True, warn_only=True)

    group = dist.group.WORLD
    gather_dim = 0

    torch.manual_seed(42 + rank)
    A_shard = torch.rand(M, K, device="xpu", dtype=torch.bfloat16).to(e4m3_type)
    B = torch.rand(N, K, device="xpu", dtype=torch.bfloat16).to(e4m3_type).T

    if scale_mode == "tensor-wise":
        A_scale = torch.tensor(0.1, device="xpu")
        B_scale = torch.tensor(0.1, device="xpu")
        out_dtype = torch.bfloat16
    elif scale_mode == "row-wise-sharded":
        A_scale = torch.full((M, 1), 0.1 + rank * 0.01, device="xpu")
        B_scale = torch.full((1, N), 0.1, device="xpu")
        out_dtype = torch.bfloat16
    elif scale_mode == "row-wise-replicated":
        A_scale = torch.full((M * world_size, 1), 0.1, device="xpu")
        B_scale = torch.full((1, N), 0.1, device="xpu")
        out_dtype = torch.bfloat16
    else:
        raise ValueError(f"Invalid scale_mode: {scale_mode}")

    print(
        f"[Rank {rank}] Initialized, A_shard.shape={A_shard.shape}, B.shape={B.shape}, scale_mode={scale_mode}",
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
                bias=None,
                result_scale=None,
                out_dtype=out_dtype,
                use_fast_accum=False,
                return_A=perf_return_a,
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
                bias=None,
                result_scale=None,
                out_dtype=out_dtype,
                use_fast_accum=False,
                return_A=perf_return_a,
            )
            if i >= 5:
                call_times_ref.append((time.perf_counter() - t0) * 1000)
                end_events_ref[i - 5].record()
        torch.xpu.synchronize()

        # -------- Symm ops (allgather + scaled_gemm) --------
        try:
            for _ in range(10):
                fused_all_gather_scaled_matmul(
                    A_shard,
                    B,
                    A_scale,
                    B_scale,
                    gather_dim=gather_dim,
                    group_name=group.group_name,
                    bias=None,
                    result_scale=None,
                    out_dtype=out_dtype,
                    use_fast_accum=False,
                    return_A=perf_return_a,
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
            fused_all_gather_scaled_matmul(
                A_shard,
                B,
                A_scale,
                B_scale,
                gather_dim=gather_dim,
                group_name=group.group_name,
                bias=None,
                result_scale=None,
                out_dtype=out_dtype,
                use_fast_accum=False,
                return_A=perf_return_a,
            )
            if i >= 5:
                end_events[i - 5].record()

        torch.xpu.synchronize()

    # -------- Accuracy check --------
    gathered_A_0, gathered_A_scale_0, accuracy_output_0 = _plain_all_gather_scaled_matmul(
        A_shard,
        B,
        A_scale,
        B_scale,
        gather_dim,
        group.group_name,
        bias=None,
        result_scale=None,
        out_dtype=out_dtype,
        use_fast_accum=False,
        return_A=True,
    )
    gathered_A_1, gathered_A_scale_1, accuracy_output_1 = fused_all_gather_scaled_matmul(
        A_shard,
        B,
        A_scale,
        B_scale,
        gather_dim=gather_dim,
        group_name=group.group_name,
        bias=None,
        result_scale=None,
        out_dtype=out_dtype,
        use_fast_accum=False,
        return_A=True,
    )
    torch.xpu.synchronize()

    atol = 1e-1 if scale_mode != "tensor-wise" else 5e-1
    rtol = 1e-1
    max_diff = (accuracy_output_0 - accuracy_output_1).abs().max().item()
    mean_diff = (accuracy_output_0 - accuracy_output_1).abs().mean().item()
    gathered_A_match = torch.equal(gathered_A_0, gathered_A_1)
    gathered_A_scale_match = torch.equal(gathered_A_scale_0, gathered_A_scale_1)
    print(
        f"[Rank {rank}] Accuracy: gathered_A_match={gathered_A_match}, "
        f"gathered_A_scale_match={gathered_A_scale_match}, "
        f"max_diff={max_diff}, mean_diff={mean_diff}",
        flush=True,
    )
    assert gathered_A_match, f"[Rank {rank}] Gathered A accuracy check FAILED"
    assert torch.allclose(accuracy_output_0, accuracy_output_1, atol=atol, rtol=rtol), (
        f"[Rank {rank}] Accuracy check FAILED: max_diff={max_diff}, mean_diff={mean_diff} (atol={atol}, rtol={rtol})"
    )

    # Queue changing inputs and scales without synchronizing between fused calls.
    common = {
        "gather_dim": gather_dim,
        "group_name": group.group_name,
        "bias": None,
        "result_scale": None,
        "out_dtype": out_dtype,
        "use_fast_accum": False,
    }
    cases = []
    for _ in range(3):
        next_A = torch.randn_like(A_shard, dtype=torch.float32).to(A_shard.dtype)
        next_B = torch.randn_like(B, dtype=torch.float32).to(B.dtype)
        next_A_scale = torch.rand_like(A_scale) * 0.125 + 0.0625
        next_B_scale = torch.rand_like(B_scale) * 0.125 + 0.0625
        inputs = (next_A, next_B, next_A_scale, next_B_scale)
        expected = _plain_all_gather_scaled_matmul(*inputs, return_A=True, **common)
        cases.append((inputs, expected))
    outputs = [
        fused_all_gather_scaled_matmul(*inputs, return_A=index % 2 == 0, **common)
        for index, (inputs, _) in enumerate(cases)
    ]
    for index, ((_, expected), result) in enumerate(zip(cases, outputs)):
        if index % 2 == 0:
            gathered, gathered_scale, actual = result
            assert torch.equal(gathered, expected[0]), f"[Rank {rank}] Changing-input gathered A failed: case={index}"
            assert torch.equal(gathered_scale, expected[1]), (
                f"[Rank {rank}] Changing-input gathered scale failed: case={index}"
            )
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
            "./profile_kineto_trace_allgather_scaled_matmul_M"
            + str(M)
            + "_N"
            + str(N)
            + "_K"
            + str(K)
            + "_rank"
            + str(rank)
            + ".json"
        )
        print(f"[Rank {rank}] Profile exported", flush=True)

    dist.destroy_process_group()
    print(
        f"[Fallback time in rank {rank}]: average time = {sum(latencies_ref) / len(latencies_ref)} detail lists = {latencies_ref} ms"
    )
    print(
        f"[Symm ops time in rank {rank}]: average time = {sum(latencies) / len(latencies)} detail lists =  {latencies} ms"
    )


test_allgather_scaled_matmul(rank, world_size)
