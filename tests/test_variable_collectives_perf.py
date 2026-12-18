"""Variable collective latency and bus bandwidth (GB/s per rank).

ZE_AFFINITY_MASK=4,5,6,7 mpirun -n 4 python tests/test_variable_collectives_perf.py
"""

from __future__ import annotations

import argparse
import os
from functools import partial

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from test_deepsymm_collectives import (
    DTYPES,
    init_distributed,
    max_rank_average,
    positive_int,
    timed_loop,
)

from deep_symm.collectives import (
    all_gather_into_tensor,
    all_gatherv,
    reduce_scatter_tensor,
    reduce_scatterv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--sizes-mb", help="total allgather output / reduce-scatter input size in MiB")
    sizes.add_argument("--sizes-kb", help="total allgather output / reduce-scatter input size in KiB")
    parser.add_argument("--weights", help="comma-separated non-negative integer split weights; default: all equal")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--iterations", type=positive_int, default=30)
    parser.add_argument("--master-port", type=positive_int, default=29643)
    parser.add_argument("--baseline", action="store_true", help="also measure equal-size torch.distributed collectives")
    parser.add_argument(
        "--queued", action="store_true", help="queue ahead of GPU execution to exclude Python submission gaps"
    )
    args = parser.parse_args()
    size_text = args.sizes_kb if args.sizes_kb is not None else (args.sizes_mb or "1,4,16,64,256")
    multiplier = 1024 if args.sizes_kb is not None else 1024**2
    sizes_bytes = tuple(int(value) * multiplier for value in size_text.split(","))
    if not sizes_bytes or any(size <= 0 for size in sizes_bytes):
        parser.error("message sizes must contain positive integers")
    rank, world, device = init_distributed(args.master_port)
    weights = tuple(int(value) for value in args.weights.split(",")) if args.weights else (1,) * world
    if len(weights) != world or any(weight < 0 for weight in weights) or sum(weights) == 0:
        parser.error("--weights must contain world_size non-negative integers with a positive sum")
    if args.baseline and len(set(weights)) != 1:
        parser.error("--baseline requires equal weights")
    dtype = DTYPES[args.dtype]
    element_size = torch.empty((), dtype=dtype).element_size()
    vector_elements = 16 // element_size
    if rank == 0:
        print(f"dtype={dtype}, ranks={world}, weights={weights}, ZE_AFFINITY_MASK={os.getenv('ZE_AFFINITY_MASK', '')}")
        print(f"timing={'queued device execution' if args.queued else 'eager XPU events (includes submission gaps)'}")
        print("bus BW = total bytes * (ranks - 1) / ranks / max-rank mean latency; decimal GB/s")
        print(f"{'KiB':>8} {'operation':>22} {'us':>12} {'bus GB/s':>12}", flush=True)
    for size_bytes in sizes_bytes:
        units = max(world, size_bytes // 16)
        cumulative = [0]
        for weight in weights:
            cumulative.append(cumulative[-1] + weight)
        splits = tuple(
            (end * units // sum(weights) - begin * units // sum(weights)) * vector_elements
            for begin, end in zip(cumulative, cumulative[1:])
        )
        total = sum(splits)
        shard = torch.full((splits[rank],), float(rank + 1), dtype=dtype, device=device)
        gathered = torch.empty((total,), dtype=dtype, device=device)
        reduce_input = torch.full((total,), float(rank + 1), dtype=dtype, device=device)
        reduced = torch.empty((splits[rank],), dtype=dtype, device=device)
        expected = torch.cat(
            [torch.full((size,), float(peer + 1), dtype=dtype, device=device) for peer, size in enumerate(splits)]
        )
        operations = [
            ("allgatherv", partial(all_gatherv, shard, splits, out=gathered)),
            ("reduce_scatterv", partial(reduce_scatterv, reduce_input, splits, out=reduced)),
        ]
        if args.baseline:
            operations.extend(
                [
                    ("equal.all_gather", partial(all_gather_into_tensor, shard, out=gathered)),
                    ("equal.reduce_scatter", partial(reduce_scatter_tensor, reduce_input, out=reduced)),
                    ("dist.all_gather", partial(dist.all_gather_into_tensor, gathered, shard)),
                    ("dist.reduce_scatter", partial(dist.reduce_scatter_tensor, reduced, reduce_input)),
                ]
            )
        for name, run in operations:
            run()
            torch.xpu.synchronize()
            if "gather" in name:
                torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
            else:
                torch.testing.assert_close(reduced, torch.full_like(reduced, world * (world + 1) // 2), rtol=0, atol=0)
            latencies = timed_loop(run, args.warmup, args.iterations, queued=args.queued)
            ms = max_rank_average(latencies, device)
            total_bytes = total * element_size
            bus_bw = total_bytes * (world - 1) / world / (ms * 1e6)
            if rank == 0:
                print(f"{total_bytes / 1024:8.2f} {name:>22} {ms * 1000:12.3f} {bus_bw:12.3f}", flush=True)
    torch.xpu.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
