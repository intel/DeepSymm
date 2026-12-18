#!/usr/bin/env python3
"""Accuracy and performance test for topology-aware iSHMEM ring collectives.

Sweeps a *range* of per-rank shard sizes (in MiB), mirroring the style of
``test_ring_collectives_perf.py``: xpu.Event-based timing, a
``collective/ring`` speedup comparison, and an optional PTI/Kineto XPU trace.

Usage:
    mpirun -n 4 python -u tests/test_ring_ishmem.py

    mpirun -n 4 python -u tests/test_ring_ishmem.py \
        --sizes-mb 1,2,4,8,16,32,64 --warmup 10 --repeat 30

    mpirun -n 4 python -u tests/test_ring_ishmem.py \
        --sizes-mb 1,4,16 --pti-profile --profile-dir ./pti-traces

Environment:
    RING_SIZES_MB=1,2,4,8,16,32,64
    RING_WARMUP=10
    RING_REPEAT=30
    RING_DTYPE=bfloat16
    RING_PTI_PROFILE=0
"""

from __future__ import annotations

import argparse
import json
import os
import re
from functools import partial
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as init_torch_distributed

from deep_symm.collectives import (
    finalize_ring_ishmem,
    ring_allgather_ishmem,
    ring_reduce_scatter_ishmem,
    RingTopology,
)

# Per-rank shard sizes (MiB). Kept modest by default so that the ring/all-gather
# output (world_size * size_mb) stays well within the default 512 MiB
# ISHMEM_SYMMETRIC_SIZE heap; pass --sizes-mb / RING_SIZES_MB to sweep further.
DEFAULT_SIZES_MB = "1,2,4,8,16,32,64"
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
PROFILE_LABEL_PATTERN = re.compile(r"^(ring|dist)\.(allgather|reduce_scatter)\.([\d.]+MB)$")


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return parsed


def parse_sizes_mb(value: str) -> tuple[float, ...]:
    try:
        sizes = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("--sizes-mb must be a comma-separated list of numbers") from error
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("--sizes-mb values must all be positive")
    return sizes


def format_size_label(size_mb: float) -> str:
    if size_mb == int(size_mb):
        return f"{int(size_mb)}MB"
    return f"{size_mb:g}MB"


def tokens_for_size(size_mb: float, hidden: int, element_size: int) -> int:
    """Per-rank token count so that tokens * hidden * element_size ~= size_mb."""
    numel = int(size_mb * 1024 * 1024 / element_size)
    return max(1, numel // hidden)


def init_distributed(port: int):
    rank, world_size, local_rank = init_torch_distributed(str(port))
    affinity = [device.strip() for device in os.getenv("ZE_AFFINITY_MASK", "").split(",") if device.strip()]
    if os.getenv("ISHMEM_IBGDA_DIRECT_DOORBELL") == "1" and local_rank < len(affinity):
        physical_device = int(affinity[local_rank])
        os.environ.setdefault("ISHMEM_IBGDA_NIC", f"mlx5_{physical_device // 2 * 2}")
    if torch.xpu.device_count() == 1:
        torch.xpu.set_device(0)
    else:
        torch.xpu.set_device(local_rank)
    device = torch.device("xpu", torch.xpu.current_device())
    print(f"[rank {rank}] distributed initialized on {device}", flush=True)
    return rank, world_size


def topology_for_world_size(world_size: int) -> RingTopology:
    if world_size == 4:
        return RingTopology.from_rdma_pairs(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    if world_size == 8:
        return RingTopology.from_rdma_pairs(8, [(3, 4), (7, 0)])
    raise ValueError("this test requires exactly 4 or 8 ranks")


def timed_loop(fn, warmup: int, repeat: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    dist.barrier()

    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(repeat)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(repeat)]
    for index in range(repeat):
        begin_events[index].record()
        fn()
        end_events[index].record()
    torch.xpu.synchronize()
    dist.barrier()
    return [begin.elapsed_time(end) for begin, end in zip(begin_events, end_events)]


def max_rank_average(latencies: list[float], device: torch.device) -> float:
    value = torch.tensor(sum(latencies) / len(latencies), dtype=torch.float64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def print_comparison(name: str, ring_latencies: list[float], dist_latencies: list[float], device, rank: int) -> None:
    ring_avg = max_rank_average(ring_latencies, device)
    dist_avg = max_rank_average(dist_latencies, device)
    if rank == 0:
        print(
            f"{name}: ring={ring_avg:.3f} ms  dist={dist_avg:.3f} ms  dist/ring={dist_avg / ring_avg:.3f}x",
            flush=True,
        )


def check_correctness(
    size_mb: float,
    rank: int,
    world_size: int,
    topology: RingTopology,
    dtype: torch.dtype,
    hidden: int,
    device: torch.device,
) -> None:
    element_size = torch.empty((), dtype=dtype).element_size()
    tokens = tokens_for_size(size_mb, hidden, element_size)

    generator = torch.Generator(device=device)
    generator.manual_seed(20260909 + rank)
    shard = torch.randn(tokens, hidden, dtype=dtype, device=device, generator=generator)

    gathered = ring_allgather_ishmem(shard, rank=rank, topology=topology)
    reference_gather = [torch.empty_like(shard) for _ in range(world_size)]
    dist.all_gather(reference_gather, shard)
    torch.testing.assert_close(gathered, torch.stack(reference_gather), rtol=0, atol=0)

    rs_input = torch.randn(world_size, tokens, hidden, dtype=dtype, device=device, generator=generator)
    reduced = ring_reduce_scatter_ishmem(rs_input, rank=rank, topology=topology)
    reference_reduced = torch.empty_like(reduced)
    dist.reduce_scatter(reference_reduced, list(rs_input.unbind(0)), op=dist.ReduceOp.SUM)
    torch.testing.assert_close(
        reduced,
        reference_reduced,
        rtol=1e-2 if dtype == torch.bfloat16 else 1e-5,
        atol=1e-2 if dtype == torch.bfloat16 else 1e-5,
    )
    if rank == 0:
        print(f"correctness size={format_size_label(size_mb)} tokens={tokens}: PASS", flush=True)


def run_benchmarks(
    size_mb: float,
    rank: int,
    world_size: int,
    topology: RingTopology,
    dtype: torch.dtype,
    hidden: int,
    device: torch.device,
    warmup: int,
    repeat: int,
) -> None:
    element_size = torch.empty((), dtype=dtype).element_size()
    tokens = tokens_for_size(size_mb, hidden, element_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(30000 + rank)

    shard = torch.randn(tokens, hidden, dtype=dtype, device=device, generator=generator)
    gathered_out = torch.empty((world_size, tokens, hidden), dtype=dtype, device=device)
    reference_gather_flat = [torch.empty_like(shard) for _ in range(world_size)]

    rs_input = torch.randn(world_size, tokens, hidden, dtype=dtype, device=device, generator=generator)
    reduced_out = torch.empty((tokens, hidden), dtype=dtype, device=device)
    reference_reduced = torch.empty_like(reduced_out)
    reference_rs_inputs = list(rs_input.unbind(0))

    if rank == 0:
        print(
            f"\n=== size={format_size_label(size_mb)} tokens={tokens} hidden={hidden} "
            f"dtype={dtype} world_size={world_size} ===",
            flush=True,
        )

    ring_allgather_fn = partial(ring_allgather_ishmem, shard, rank=rank, topology=topology, output=gathered_out)
    dist_allgather_fn = partial(dist.all_gather, reference_gather_flat, shard)
    print_comparison(
        "allgather",
        timed_loop(ring_allgather_fn, warmup, repeat),
        timed_loop(dist_allgather_fn, warmup, repeat),
        device,
        rank,
    )

    ring_reduce_scatter_fn = partial(
        ring_reduce_scatter_ishmem, rs_input, rank=rank, topology=topology, output=reduced_out
    )
    dist_reduce_scatter_fn = partial(dist.reduce_scatter, reference_reduced, reference_rs_inputs, op=dist.ReduceOp.SUM)
    print_comparison(
        "reduce_scatter",
        timed_loop(ring_reduce_scatter_fn, warmup, repeat),
        timed_loop(dist_reduce_scatter_fn, warmup, repeat),
        device,
        rank,
    )


def parse_xpu_kernel_stats(trace_path: Path) -> dict[str, dict]:
    trace = json.loads(trace_path.read_text())
    events = trace.get("traceEvents")
    if not isinstance(events, list):
        raise RuntimeError(f"{trace_path}: missing traceEvents list")

    annotations = [
        event
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") == "user_annotation"
        and PROFILE_LABEL_PATTERN.fullmatch(event.get("name", ""))
    ]
    kernels = [
        event
        for event in events
        if event.get("ph") == "X" and event.get("cat") == "kernel" and isinstance(event.get("dur"), (int, float))
    ]

    stats = {}
    for annotation in annotations:
        start = annotation["ts"]
        end = start + annotation["dur"]
        matching = [
            kernel for kernel in kernels if kernel["ts"] >= start and kernel["ts"] + kernel["dur"] <= end + 1e-3
        ]
        stats[annotation["name"]] = {
            "count": len(matching),
            "total_us": sum(kernel["dur"] for kernel in matching),
            "kernel_names": sorted({kernel["name"] for kernel in matching}),
        }
    return stats


def short_kernel_names(kernel_names: list[str]) -> str:
    names = []
    for name in kernel_names:
        short_name = name.split("<", 1)[0].split("::")[-1]
        if short_name not in names:
            names.append(short_name)
    return ",".join(names) if names else "-"


def print_xpu_kernel_comparison(stats: dict[str, dict], sizes_mb: tuple[float, ...], rank: int) -> None:
    if rank != 0:
        return
    print("\nPTI XPU kernel comparison", flush=True)
    print("| Size | Collective | Ring kernel | Ring us | Dist kernel | Dist us | Dist/ring |", flush=True)
    print("|---:|---|---|---:|---|---:|---:|", flush=True)
    for size_mb in sizes_mb:
        label = format_size_label(size_mb)
        for collective in ("allgather", "reduce_scatter"):
            ring_stat = stats.get(f"ring.{collective}.{label}")
            dist_stat = stats.get(f"dist.{collective}.{label}")
            ring_us = ring_stat["total_us"] if ring_stat else None
            dist_us = dist_stat["total_us"] if dist_stat else None
            speedup = f"{dist_us / ring_us:.3f}x" if ring_us and dist_us else "-"
            ring_us_text = f"{ring_us:.3f}" if ring_us is not None else "-"
            dist_us_text = f"{dist_us:.3f}" if dist_us is not None else "-"
            print(
                f"| {label} | {collective} | "
                f"{short_kernel_names(ring_stat['kernel_names']) if ring_stat else '-'} | "
                f"{ring_us_text} | "
                f"{short_kernel_names(dist_stat['kernel_names']) if dist_stat else '-'} | "
                f"{dist_us_text} | {speedup} |",
                flush=True,
            )


def profile_benchmark(
    sizes_mb: tuple[float, ...],
    rank: int,
    world_size: int,
    topology: RingTopology,
    dtype: torch.dtype,
    hidden: int,
    device: torch.device,
    profile_dir: Path,
    profile_warmup: int,
    profile_iterations: int,
) -> None:
    profile_dir.mkdir(parents=True, exist_ok=True)
    trace_path = profile_dir / f"pti_ring_ishmem_rank{rank}.json"
    element_size = torch.empty((), dtype=dtype).element_size()

    dist.barrier()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ],
        record_shapes=True,
    ) as profiler:
        for size_mb in sizes_mb:
            label = format_size_label(size_mb)
            tokens = tokens_for_size(size_mb, hidden, element_size)
            generator = torch.Generator(device=device)
            generator.manual_seed(40000 + rank + int(size_mb * 1000))

            shard = torch.randn(tokens, hidden, dtype=dtype, device=device, generator=generator)
            gathered_out = torch.empty((world_size, tokens, hidden), dtype=dtype, device=device)
            reference_gather_flat = [torch.empty_like(shard) for _ in range(world_size)]

            rs_input = torch.randn(world_size, tokens, hidden, dtype=dtype, device=device, generator=generator)
            reduced_out = torch.empty((tokens, hidden), dtype=dtype, device=device)
            reference_reduced = torch.empty_like(reduced_out)
            reference_rs_inputs = list(rs_input.unbind(0))

            profile_functions = {
                "allgather": (
                    partial(ring_allgather_ishmem, shard, rank=rank, topology=topology, output=gathered_out),
                    partial(dist.all_gather, reference_gather_flat, shard),
                ),
                "reduce_scatter": (
                    partial(
                        ring_reduce_scatter_ishmem,
                        rs_input,
                        rank=rank,
                        topology=topology,
                        output=reduced_out,
                    ),
                    partial(dist.reduce_scatter, reference_reduced, reference_rs_inputs, op=dist.ReduceOp.SUM),
                ),
            }
            for collective, (ring_fn, dist_fn) in profile_functions.items():
                for _ in range(profile_warmup):
                    ring_fn()
                torch.xpu.synchronize()
                with torch.profiler.record_function(f"ring.{collective}.{label}"):
                    for _ in range(profile_iterations):
                        ring_fn()
                    torch.xpu.synchronize()

                for _ in range(profile_warmup):
                    dist_fn()
                torch.xpu.synchronize()
                with torch.profiler.record_function(f"dist.{collective}.{label}"):
                    for _ in range(profile_iterations):
                        dist_fn()
                    torch.xpu.synchronize()

    dist.barrier()
    profiler.export_chrome_trace(str(trace_path))
    print(f"[PTI rank {rank}] exported {trace_path}", flush=True)
    stats = parse_xpu_kernel_stats(trace_path)
    print_xpu_kernel_comparison(stats, sizes_mb, rank)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes-mb",
        type=parse_sizes_mb,
        default=parse_sizes_mb(os.getenv("RING_SIZES_MB", DEFAULT_SIZES_MB)),
        help="comma-separated per-rank shard sizes in MiB (default: %(default)s)",
    )
    parser.add_argument("--hidden", type=positive_int, default=4096)
    parser.add_argument("--warmup", type=positive_int, default=int(os.getenv("RING_WARMUP", "10")))
    parser.add_argument("--repeat", type=positive_int, default=int(os.getenv("RING_REPEAT", "30")))
    parser.add_argument("--port", type=positive_int, default=29611)
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPES),
        default=os.getenv("RING_DTYPE", "bfloat16"),
    )
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument(
        "--pti-profile",
        action="store_true",
        default=env_flag("RING_PTI_PROFILE"),
        help="capture separate PTI/Kineto XPU traces after each timed benchmark",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=Path(os.getenv("RING_PROFILE_DIR", "pti-traces")),
        help="directory for PTI Chrome traces (default: %(default)s)",
    )
    parser.add_argument(
        "--profile-iterations",
        type=positive_int,
        default=int(os.getenv("RING_PROFILE_ITERATIONS", "10")),
        help="iterations captured in each PTI trace (default: %(default)s)",
    )
    parser.add_argument(
        "--profile-warmup",
        type=positive_int,
        default=int(os.getenv("RING_PROFILE_WARMUP", "5")),
        help="warmup iterations before each PTI annotation (default: %(default)s)",
    )
    args = parser.parse_args()

    rank, world_size = init_distributed(args.port)
    topology = topology_for_world_size(world_size)
    dtype = DTYPES[args.dtype]
    device = torch.device("xpu", torch.xpu.current_device())

    if not args.skip_correctness:
        for size_mb in args.sizes_mb:
            check_correctness(size_mb, rank, world_size, topology, dtype, args.hidden, device)

    for size_mb in args.sizes_mb:
        run_benchmarks(
            size_mb,
            rank,
            world_size,
            topology,
            dtype,
            args.hidden,
            device,
            args.warmup,
            args.repeat,
        )

    if args.pti_profile:
        profile_benchmark(
            args.sizes_mb,
            rank,
            world_size,
            topology,
            dtype,
            args.hidden,
            device,
            args.profile_dir,
            args.profile_warmup,
            args.profile_iterations,
        )

    dist.destroy_process_group()
    finalize_ring_ishmem()


if __name__ == "__main__":
    main()
