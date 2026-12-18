"""Latency of a two-rank all-reduce of [rows, hidden] bf16 captured in an XPU graph: the in-place mailbox
all-reduce vs. all_reduce_out_of_place (the kernel DeepSymm picks for the size; out of place, and with the
copy back an in-place caller needs) vs. torch.distributed (oneCCL). Each variant runs CALLS calls captured in one graph; the time per call
is the replay time / CALLS, median over --reps replays.

    torchrun --standalone --nproc-per-node=2 benchmarks/collectives/benchmark_mailbox_all_reduce.py --hidden 2560
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import _bootstrap  # noqa: E402,F401
from distributed_utils import init_distributed  # noqa: E402

from deep_symm.collectives import all_reduce_out_of_place  # noqa: E402
from deep_symm.collectives.experimental import MailboxWorkspace, mailbox_all_reduce_  # noqa: E402


def _variants(x: torch.Tensor, y: torch.Tensor, ws: MailboxWorkspace) -> dict:
    return {
        "mailbox": lambda: mailbox_all_reduce_(x, ws),
        "out_of_place": lambda: all_reduce_out_of_place(x, y),
        "out_of_place_copy_back": lambda: x.copy_(all_reduce_out_of_place(x, y)),
        "oneccl": lambda: dist.all_reduce(x),
    }


def _time_us(fn, calls: int, reps: int) -> float:
    """Median time per call of ``calls`` calls of ``fn`` captured in one graph."""
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    dist.barrier()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        for _ in range(calls):
            fn()
    torch.xpu.synchronize()
    samples = []
    for _ in range(reps):
        dist.barrier()
        start = time.perf_counter()
        graph.replay()
        torch.xpu.synchronize()
        samples.append((time.perf_counter() - start) / calls * 1e6)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=2560)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    rank, world_size, local_rank = init_distributed(os.environ.get("MASTER_PORT", "29832"))
    assert world_size == 2, "launch with torchrun --nproc-per-node=2"
    device = torch.device("xpu", local_rank)
    ws = MailboxWorkspace(max(args.rows), args.hidden)
    results = []
    for rows in args.rows:
        x = torch.randn(rows, args.hidden, device=device).to(torch.bfloat16)
        variants = _variants(x, torch.empty_like(x), ws)
        results.append((rows, {name: _time_us(fn, args.calls, args.reps) for name, fn in variants.items()}))
    if rank == 0:
        print(f"hidden {args.hidden}, {args.calls} calls a graph, us per call (median of {args.reps} replays)")
        print("| rows | KiB | mailbox (in place) | all_reduce_out_of_place | + copy back | oneCCL |")
        print("|---|---|---|---|---|---|")
        for rows, t in results:
            kib = rows * args.hidden * 2 / 1024
            print(
                f"| {rows} | {kib:.0f} | {t['mailbox']:.2f} | {t['out_of_place']:.2f} | "
                f"{t['out_of_place_copy_back']:.2f} | {t['oneccl']:.2f} |"
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
