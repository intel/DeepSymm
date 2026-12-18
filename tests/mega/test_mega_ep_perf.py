"""Performance and accuracy test of the mega EP LL dispatch / combine through `deep_symm.mega.ep.EPBuffer`.

Structured like tests/ep_v2/test_ep.py: one process per XPU, kernel time from the PTI/kineto trace with L2 flush
and a barrier before each call, and per-rank bandwidth computed from the actual routing. Every rank profiles and
exports its trace json; rank 0 alone parses all the traces and prints the table.

    python tests/mega/test_mega_ep_perf.py --num-processes 8 --num-tokens 32 128 512 --formats bf16 mxfp8 mxfp4

Dispatch runs with `do_expand=True` and combine takes the expanded BF16 rows, as in EP v2. The timed kernels are
`EpDispatchLLKernel` and `EpCombineLLKernel` only: the CPU count sync, local permute / unpermute and the other helper
kernels of one call are not included. Pass --no-use-pti to time with Python wall-clock (perf_counter around one
call + device sync) instead; that includes launch overhead and the helper kernels.
Set DEEPSYMM_MEGA_EP_DIRECT_THRESHOLD=<tokens> to skip the 8-rank relay (send straight to the destination) when tokens <= that value (default 2); larger sizes relay.

Bandwidth counts the payload (and scales) a rank pushes to the other ranks; combine rows flow back along the
dispatch routes. The 8-rank partner relay and the combine marks are not counted.
"""

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ep_v2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.gate import get_unbalanced_scores  # noqa: E402
from utils.testing import flush_l2_cache  # noqa: E402

from deep_symm.mega.ep import EPBuffer  # noqa: E402

DISPATCH_KERNEL, COMBINE_KERNEL = "EpDispatchLLKernel", "EpCombineLLKernel"
FORMATS = ("bf16", "mxfp8", "mxfp4")


def make_x(fmt, num_tokens, hidden):
    """BF16 `x`, or the pre-quantized (data, UE8M0 scales) of the MX formats."""
    if fmt == "bf16":
        return torch.randn((num_tokens, hidden), device="xpu").to(torch.bfloat16)
    scales = torch.randint(118, 126, (num_tokens, hidden // 32), dtype=torch.uint8, device="xpu")
    if fmt == "mxfp8":
        return torch.randn((num_tokens, hidden), device="xpu").to(torch.float8_e4m3fn), scales
    return torch.randint(0, 256, (num_tokens, hidden // 2), dtype=torch.uint8, device="xpu"), scales


def bench_wall(fn, num_tests, barrier):
    """Python wall-clock time per call: barrier, then time one call up to the device sync; the faster half is
    averaged. It spans the whole call, so it includes launch overhead and the helper kernels of `EPBuffer`."""
    for _ in range(3):
        fn()
    times = []
    for _ in range(num_tests):
        torch.xpu.synchronize()
        barrier()
        start = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        times.append(time.perf_counter() - start)
    times.sort()
    keep = max(1, len(times) // 2)
    return sum(times[:keep]) / keep


def profile_to_json(fn, num_tests, barrier, path):
    """The profiled call sequence of `bench_kineto` (warmup period + active period, L2 flush and barrier before each
    call); the trace is exported to `path` and parsed later by rank 0."""
    fn()
    torch.xpu.synchronize()
    schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU], schedule=schedule, acc_events=True
    )
    dummy = torch.ones(1, dtype=torch.float, device="xpu")
    with profiler:
        for _ in range(2):
            for _ in range(num_tests):
                flush_l2_cache(True)
                (dummy * 2).sum()
                barrier()
                fn()
            torch.xpu.synchronize()
            profiler.step()
    profiler.export_chrome_trace(path)


def kernel_time(path, kernel):
    """Mean of the faster half of the `kernel` durations in a Chrome trace (seconds), as in `bench_kineto`."""
    events = json.loads(Path(path).read_text())["traceEvents"]
    durations = sorted(
        e["dur"] / 1e6
        for e in events
        if e.get("ph") == "X" and kernel in e.get("name", "") and e.get("cat") in ("kernel", "gpu_op")
    )
    assert durations, f"kernel {kernel} not found in {path}"
    kept = durations[: max(1, len(durations) // 2)]
    return sum(kept) / len(kept)


def bench(fn, kernel, args, group, prefix):
    """Per-rank seconds per call, returned on rank 0 only (None on the other ranks). With PTI every rank profiles and
    exports its trace; rank 0 alone loads and parses all the traces. No result is sent back to the other ranks."""
    rank, num_ranks = group.rank(), group.size()
    barrier = lambda: dist.barrier(group)  # noqa: E731
    if not args.use_pti:
        t = torch.tensor([bench_wall(fn, args.num_tests, barrier)], dtype=torch.float64, device="xpu")
        times = torch.empty(num_ranks, dtype=torch.float64, device="xpu")
        dist.all_gather_into_tensor(times, t, group=group)
        return times.cpu().tolist() if rank == 0 else None
    trace_dir = args.dump_profile_traces or args.trace_dir
    paths = [f"{trace_dir}/{prefix}_rank{r}.json" for r in range(num_ranks)]
    profile_to_json(fn, args.num_tests, barrier, paths[rank])
    barrier()
    if rank != 0:
        return None
    times = [kernel_time(p, kernel) for p in paths]
    if not args.dump_profile_traces:
        for p in paths:
            os.remove(p)
    return times


def row_bytes(fmt, hidden):
    return {"bf16": 2 * hidden, "mxfp8": hidden + hidden // 32, "mxfp4": hidden // 2 + hidden // 32}[fmt]


def traffic_rows(all_topk, rank, num_experts, num_ranks):
    """(rows rank pushes in dispatch, rows rank receives in dispatch = pushes in combine)."""
    local = num_experts // num_ranks

    def dest_rows(topk, dest):
        hit = (topk >= dest * local) & (topk < (dest + 1) * local)
        return int(hit.any(dim=-1).sum())

    sent = sum(dest_rows(all_topk[rank], d) for d in range(num_ranks) if d != rank)
    received = sum(dest_rows(all_topk[s], rank) for s in range(num_ranks) if s != rank)
    return sent, received


def make_buffer(group, args, num_tokens, hidden):
    return EPBuffer(
        group,
        num_max_tokens_per_rank=num_tokens,
        hidden=hidden,
        num_topk=args.num_topk,
        num_sms=args.num_sms,
        explicitly_destroy=True,
    )


def make_routing(args, num_tokens, num_ranks):
    scores = get_unbalanced_scores(
        num_tokens, args.num_experts, num_ranks, args.num_topk, args.unbalanced_ratio, False
    ).to("xpu")
    topk_idx = torch.topk(scores, args.num_topk, dim=-1, largest=True, sorted=False).indices.to(torch.int64)
    if args.masked_ratio > 0:
        topk_idx.masked_fill_(torch.rand_like(topk_idx, dtype=torch.float) < args.masked_ratio, -1)
    topk_weights = torch.rand(topk_idx.shape, device="xpu", dtype=torch.float32)
    return topk_idx, topk_weights


def row_keys(parts, count):
    """One hashable byte string per row, joining the rows of all `parts` (data and scales)."""
    parts = [p.view(torch.uint8).reshape(count, -1).cpu() for p in parts]
    return [b"".join(p[i].numpy().tobytes() for p in parts) for i in range(count)]


def check_accuracy(group, args, fmt, num_tokens=16, hidden=256):
    """Expanded dispatch rows equal, as a multiset, the source rows of every (token, local expert) selection;
    combine of ones counts the selections of each token, even when input length changes on a reused buffer."""
    rank, num_ranks = group.rank(), group.size()
    num_experts = args.num_experts
    buffer = make_buffer(group, args, num_tokens + 8, hidden)
    for count in (num_tokens, rank + 1, num_tokens):
        topk_idx, topk_weights = make_routing(args, count, num_ranks)
        x = make_x(fmt, count, hidden)
        parts = x if isinstance(x, tuple) else (x,)
        mine = (row_keys(parts, count), topk_idx.cpu())
        gathered = [None] * num_ranks
        dist.all_gather_object(gathered, mine, group=group)
        local = num_experts // num_ranks
        want = []
        for keys, idx in gathered:
            for token in range(len(idx)):
                selected = idx[token]
                want.extend([keys[token]] * int(((selected >= rank * local) & (selected < (rank + 1) * local)).sum()))
        recv, _, _, handle, _ = buffer.dispatch(x, topk_idx, topk_weights, num_experts=num_experts, do_expand=True)
        recv = recv if isinstance(recv, tuple) else (recv,)
        got = row_keys(recv, handle.num_expanded_tokens)
        assert sorted(got) == sorted(want), f"dispatch mismatch {fmt} rank={rank}"
        ones = torch.ones((handle.num_expanded_tokens, hidden), dtype=torch.bfloat16, device="xpu")
        out, _, _ = buffer.combine(ones, handle)
        expect = (topk_idx.cpu() >= 0).sum(-1).to(torch.bfloat16).view(count, 1).expand(count, hidden)
        assert torch.equal(out.cpu(), expect), f"combine mismatch {fmt} rank={rank}"
    torch.xpu.synchronize()
    dist.barrier(group)
    buffer.destroy()


def log(rank, message):
    print(f"[rank{rank}] {message}", flush=True)


def run_case(group, args, num_tokens, fmt):
    rank, num_ranks = group.rank(), group.size()
    log(rank, f"case {fmt} tokens={num_tokens}: allocate")
    hidden, num_experts = args.hidden, args.num_experts
    buffer = make_buffer(group, args, num_tokens, hidden)
    topk_idx, topk_weights = make_routing(args, num_tokens, num_ranks)
    x = make_x(fmt, num_tokens, hidden)
    dispatch_args = {
        "x": x,
        "topk_idx": topk_idx,
        "topk_weights": topk_weights,
        "num_experts": num_experts,
        "do_expand": True,
    }
    log(rank, "warmup dispatch")
    _, _, _, handle, _ = buffer.dispatch(**dispatch_args)
    torch.xpu.synchronize()
    log(rank, "warmup dispatch done; bench dispatch")
    y = torch.randn((handle.num_expanded_tokens, hidden), device="xpu").to(torch.bfloat16)
    tag = f"{fmt}_t{num_tokens}"
    t_dispatch = bench(lambda: buffer.dispatch(**dispatch_args), DISPATCH_KERNEL, args, group, f"dispatch_{tag}")
    log(rank, "bench dispatch done; bench combine")
    # Dispatch is re-run so that `handle` matches the buffer state of this rank's last dispatch
    _, _, _, handle, _ = buffer.dispatch(**dispatch_args)
    t_combine = bench(lambda: buffer.combine(y, handle), COMBINE_KERNEL, args, group, f"combine_{tag}")
    log(rank, "bench combine done")
    gathered = torch.empty((num_ranks, *topk_idx.shape), dtype=topk_idx.dtype, device="xpu")
    dist.all_gather_into_tensor(gathered, topk_idx, group=group)
    result = None
    if rank == 0:
        gathered = gathered.cpu()
        result = {"dispatch": [], "combine": []}
        for r in range(num_ranks):
            sent, received = traffic_rows(gathered, r, num_experts, num_ranks)
            result["dispatch"].append((t_dispatch[r], sent * row_bytes(fmt, hidden)))
            result["combine"].append((t_combine[r], received * row_bytes("bf16", hidden)))
    torch.xpu.synchronize()
    buffer.destroy()
    return result


def worker(rank, args):
    torch.xpu.set_device(rank)
    dist.init_process_group(
        "xccl",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=rank,
        world_size=args.num_processes,
        device_id=torch.device("xpu", rank),
    )
    group = dist.group.WORLD
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        print(
            f"mega EP LL perf: ranks={args.num_processes}, hidden={args.hidden}, experts={args.num_experts}, "
            f"top-{args.num_topk}, num_sms={args.num_sms}, unbalanced={args.unbalanced_ratio}, masked={args.masked_ratio}",
            flush=True,
        )
    for fmt in args.formats:
        if not args.skip_accuracy:
            check_accuracy(group, args, fmt)
            if rank == 0:
                print(f"accuracy {fmt}: OK", flush=True)
        if rank == 0:
            print(f"\ndispatch={fmt}, combine=bf16 (mean over ranks)", flush=True)
            print(
                "  BW = logical bytes / kernel time per rank, then averaged over ranks (not bus BW):\n"
                f"    dispatch MB = rows sent to other ranks x {row_bytes(fmt, args.hidden)} B ({fmt} data + scales)\n"
                f"    combine  MB = rows received in dispatch (pushed back) x {row_bytes('bf16', args.hidden)} B (bf16)\n"
                "    a row is one (token, remote rank) pair, counted once however many of that rank's experts it hits;\n"
                "    own-rank rows, partner relay hops, hier8 partial sums, topk ids/weights and flags are not counted",
                flush=True,
            )
            header = f"{'tokens':>8}" + "".join(
                f"{op + ' ' + c:>18}" for op in ("dispatch", "combine") for c in ("us", "MB", "GB/s")
            )
            print(header, flush=True)
        for num_tokens in args.num_tokens:
            result = run_case(group, args, num_tokens, fmt)
            if rank == 0:
                cells = ""
                for op in ("dispatch", "combine"):
                    times = [t for t, _ in result[op]]
                    sizes = [s for _, s in result[op]]
                    us = sum(times) / len(times) * 1e6
                    mb = sum(sizes) / len(sizes) / 1e6
                    gbps = sum(s / t for s, t in zip(sizes, times)) / len(times) / 1e9
                    cells += f"{us:>18.1f}{mb:>18.2f}{gbps:>18.2f}"
                print(f"{num_tokens:>8}" + cells, flush=True)
    dist.barrier()
    dist.destroy_process_group()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mega EP LL performance test")
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--num-sms", type=int, default=8, help="work-groups per rank (Xe cores)")
    parser.add_argument(
        "--num-tokens", type=int, nargs="+", default=[16, 64, 256, 1024, 4096, 8192], help="tokens per rank"
    )
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--num-topk", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=288)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=["mxfp8"], help="dispatch formats")
    parser.add_argument("--num-tests", type=int, default=30, help="calls per kineto period")
    parser.add_argument("--unbalanced-ratio", type=float, default=1.0)
    parser.add_argument("--masked-ratio", type=float, default=0.0, help="mask some expert selections")
    parser.add_argument("--dump-profile-traces", type=str, default="")
    parser.add_argument(
        "--use-pti",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="kernel time from the PTI/kineto trace (default); --no-use-pti times one call with Python wall-clock",
    )
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert args.num_experts % args.num_processes == 0, "experts must divide across ranks"
    args.port = free_port()
    if args.dump_profile_traces:
        os.makedirs(args.dump_profile_traces, exist_ok=True)
    args.trace_dir = tempfile.mkdtemp(prefix="mega_ep_perf_")
    try:
        torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.num_processes)
    finally:
        shutil.rmtree(args.trace_dir, ignore_errors=True)
