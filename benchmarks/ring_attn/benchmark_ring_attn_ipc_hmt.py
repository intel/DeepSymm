"""Compare DeepSymm MX quantization modes and SP Ring attention.

The benchmark retains the existing FP8-mixed and FP8-mixed-HMT modes and
adds the current pure-MXFP4 path without HMT as its baseline. It reports:

1. producer only: BF16 Q/K/V -> prepared MX payloads;
2. prepared first round: attention only, excluding quantization;
3. standalone end-to-end: producer + prepared attention;
4. multi-card Ring end-to-end: producer + IPC transport + all rounds/merges.

Use identical arguments and environment when comparing ``mxfp4`` and
``mxfp4_hmt``.

Examples:
    ZE_AFFINITY_MASK=0,1 python3 \
        benchmarks/ring_attn/benchmark_ring_attn_ipc_hmt.py

    ZE_AFFINITY_MASK=0,1 python3 \
        benchmarks/ring_attn/benchmark_ring_attn_ipc_hmt.py \
        --precision mxfp4 --warmup 10 --iterations 50

    ZE_AFFINITY_MASK=0,1 python3 \
        benchmarks/ring_attn/benchmark_ring_attn_ipc_hmt.py \
        --precision fp8 --warmup 10 --iterations 50
"""

from __future__ import annotations

import argparse
import os
import socket
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from deep_symm import _C, ring_attn as ring_api


@dataclass(frozen=True)
class Timing:
    median_ms: float
    minimum_ms: float
    maximum_ms: float


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def event_samples(fn: Callable[[], object], warmup: int, iterations: int) -> Timing:
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return Timing(statistics.median(samples), min(samples), max(samples))


def wall_samples(fn: Callable[[], object], warmup: int, iterations: int) -> Timing:
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        dist.barrier()
        start = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        elapsed = (time.perf_counter() - start) * 1e3
        value = torch.tensor(elapsed, dtype=torch.float64, device="xpu")
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        samples.append(float(value.cpu()))
    return Timing(statistics.median(samples), min(samples), max(samples))


def format_timing(timing: Timing) -> str:
    return f"median={timing.median_ms:.3f} ms  " f"min={timing.minimum_ms:.3f}  max={timing.maximum_ms:.3f}"


def requested_precisions(requested: str) -> tuple[str, ...]:
    if requested == "all":
        return "mxfp4", "mxfp4_hmt", "fp8_mixed", "fp8_mixed_hmt"
    if requested in ("fp8", "both"):
        return "fp8_mixed", "fp8_mixed_hmt"
    return (requested,)


def available_precisions(requested: str) -> tuple[str, ...]:
    aggregate = requested in ("all", "fp8", "both")
    available: list[str] = []
    for precision in requested_precisions(requested):
        producer = f"quantize_{precision}"
        if hasattr(_C, producer):
            available.append(precision)
        elif not aggregate:
            raise RuntimeError(
                f"{producer} is unavailable in this build; rebuild DeepSymm " f"before benchmarking {precision}"
            )
        else:
            print(f"skip {precision}: native symbol {producer} is unavailable")
    if not available:
        raise RuntimeError("none of the requested precisions is available")
    return tuple(available)


def worker(
    rank: int,
    world_size: int,
    port: int,
    global_seq_len: int,
    heads: int,
    head_dim: int,
    warmup: int,
    iterations: int,
    requested_precision: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.xpu.set_device(rank)
    device = torch.device("xpu", rank)
    dist.init_process_group(
        backend="xccl",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )

    if global_seq_len % world_size:
        raise ValueError("global sequence length must be divisible by world size")
    local_seq_len = global_seq_len // world_size
    shape = (1, local_seq_len, heads, head_dim)
    torch.manual_seed(1234 + rank)
    q = torch.randn(shape, dtype=torch.bfloat16, device=device)
    k = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(shape, dtype=torch.bfloat16, device=device)
    softmax_scale = head_dim**-0.5

    try:
        precisions = available_precisions(requested_precision)
        if rank == 0:
            print(f"global S={global_seq_len}, world-size={world_size}, " f"per-rank Q/K/V={list(shape)}")
            print(f"warmup={warmup}, iterations={iterations}")

        from deep_symm.ring_attn import fp8_mixed as fp8_consumer
        from deep_symm.ring_attn import mxfp4 as mxfp4_consumer
        from deep_symm.ring_attn import quantization as quant_module

        for precision in precisions:
            quantize = getattr(quant_module, f"quantize_{precision}")
            from_prepared = (
                mxfp4_consumer.attn_mxfp4_from_prepared
                if precision in ("mxfp4", "mxfp4_hmt")
                else fp8_consumer.attn_fp8_mixed_from_prepared
            )

            def producer(quantize=quantize):
                return quantize(
                    q,
                    k,
                    v,
                    tensor_layout="NHD",
                    valid_kv_len=local_seq_len,
                )

            query, kv = producer()
            torch.xpu.synchronize()

            def prepared_first(from_prepared=from_prepared, query=query, kv=kv):
                return from_prepared(
                    query,
                    kv,
                    return_lse=True,
                    valid_kv_len=local_seq_len,
                )

            def standalone_e2e(from_prepared=from_prepared):
                current_query, current_kv = producer()
                return from_prepared(
                    current_query,
                    current_kv,
                    return_lse=False,
                    valid_kv_len=local_seq_len,
                )

            def ring_e2e(precision=precision):
                return ring_api.ring_attn_ipc_forward(
                    process_group=dist.group.WORLD,
                    q=q,
                    k=k,
                    v=v,
                    softmax_scale=softmax_scale,
                    causal=False,
                    return_softmax_lse=False,
                    precision=precision,
                )

            local_results = (
                event_samples(producer, warmup, iterations),
                event_samples(prepared_first, warmup, iterations),
                event_samples(standalone_e2e, warmup, iterations),
            )
            flat = torch.tensor(
                [
                    value
                    for result in local_results
                    for value in (
                        result.median_ms,
                        result.minimum_ms,
                        result.maximum_ms,
                    )
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(flat, op=dist.ReduceOp.MAX)
            reduced = flat.cpu().tolist()
            producer_timing = Timing(*reduced[0:3])
            prepared_timing = Timing(*reduced[3:6])
            standalone_timing = Timing(*reduced[6:9])

            dist.barrier()
            ring_timing = wall_samples(ring_e2e, warmup, iterations)
            output = ring_e2e()
            torch.xpu.synchronize()

            if rank == 0:
                label = "mxfp4 (no HMT)" if precision == "mxfp4" else precision
                print(f"\n{label}")
                print(f"  producer only:       {format_timing(producer_timing)}")
                print(f"  prepared first:      {format_timing(prepared_timing)}")
                print(f"  standalone E2E:      {format_timing(standalone_timing)}")
                print(f"  {world_size}-card Ring E2E: {format_timing(ring_timing)}")
                print(f"  output checksum:     {output.float().mean().item():.6f}")

            ring_api.ring_attn_ipc_clear_cache()
            dist.barrier()
    finally:
        ring_api.ring_attn_ipc_clear_cache()
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--global-seq-len", type=int, default=75600)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-dim", type=int, choices=(128,), default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--precision",
        choices=("all", "fp8", "both", "mxfp4", "mxfp4_hmt", "fp8_mixed", "fp8_mixed_hmt"),
        default="all",
        help="'all' runs both MXFP4 and FP8 variants; 'fp8'/'both' run the two FP8 modes",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.world_size < 2:
        raise ValueError("--world-size must be at least 2")
    if args.global_seq_len < 1 or args.global_seq_len % args.world_size:
        raise ValueError("--global-seq-len must be positive and divisible by world size")
    if args.heads < 1 or args.warmup < 0 or args.iterations < 1:
        raise ValueError("heads/iterations must be positive and warmup non-negative")
    if not torch.xpu.is_available() or torch.xpu.device_count() < args.world_size:
        raise RuntimeError(
            f"this benchmark requires {args.world_size} XPU devices; " f"found {torch.xpu.device_count()}"
        )
    mp.spawn(
        worker,
        args=(
            args.world_size,
            free_port(),
            args.global_seq_len,
            args.heads,
            args.head_dim,
            args.warmup,
            args.iterations,
            args.precision,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
