"""Low-latency (small token count) variant of tests/mega/test_mega_moe.py.

Same multirank correctness check (default) and same random-input benchmark (--skip-check), but the token count is
limited to MAX_LL_TOKENS per rank and the time of one call comes from the PTI/kineto trace (profiled like `bench_kineto`
of tests/ep_v2) instead of wall-clock events: each kernel of the call is timed on the device with an L2 flush and a
barrier before the call, so launch overhead and the gaps between kernels are excluded. One "[MEGA_LL]" table per
mma type is printed on rank 0: mean and max over ranks of each kernel time, their sum, the standalone stages, and the
dispatch / combine time left in the fused kernels (fused kernel minus its standalone compute, per rank).

    torchrun --nproc-per-node 4 tests/mega/test_mega_moe_ll.py --mma-type fp8xfp4 --skip-check --tokens 32 \
        --hidden 5120 --intermediate 2304 --experts 384 --topk 6
"""

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/ holds _bootstrap and distributed_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import _bootstrap  # noqa: F401,E402
import torch
import torch.distributed as dist
from test_mega_moe import (
    check_accuracy,
    quantized_weights,
    random_quantized_weights,
    ue8m0_bytes,
)

# tests/utils.py shadows the `utils` package of tests/ep_v2, so load its testing module by path
_spec = importlib.util.spec_from_file_location(
    "ep_v2_testing", Path(__file__).resolve().parents[1] / "ep_v2/utils/testing.py"
)
_testing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_testing)

MAX_LL_TOKENS = 128  # rows an expert may hold on the decode launches (kFastDecodeMaxRows)

# (label, substring of the kernel symbol) of what one call runs: routing, fused dispatch + L1 + SiLU, quantize, and
# either the one fused L2 + unpermute + push + combine kernel or, with DEEPSYMM_MEGA_FUSED_L2=0, L2 and combine apart
COMMON_KERNELS = (
    ("routing_count", "CountKernel"),
    ("routing_rows", "RowsKernel"),
    ("dispatch_l1", "launch_fused"),
    ("quantize", "per_token_group_quant"),
)
FUSED_KERNELS = (*COMMON_KERNELS, ("fused_l2_combine", "GreedyFuseKernel"))
UNFUSED_KERNELS = (*COMMON_KERNELS, ("l2", "GreedyKernel"), ("combine", "EpCombine"))
# Stages launched alone on the buffers the e2e call left behind: L1 + SiLU after the dispatch, quantize, and the plain
# L2 GEMM (no unpermute / push / combine; the fused one is GreedyFuseKernel)
ALONE_SYMBOLS = {"l1_silu_alone": "GateUpKernel", "quantize_alone": "per_token_group_quant", "l2_alone": "GreedyKernel"}


def bench_call(fn, symbols, args, group):
    """Seconds per call of each kernel symbol, from the PTI trace of every call profiled as in `bench_kineto` (warmup
    period + active period of `iters` calls, L2 flush and barrier before each). A call may launch several kernels of one
    symbol (a tiny planning kernel next to the GEMM), so the durations of one call are summed; like `bench_kineto`, the
    faster half of the calls is averaged."""
    fn()
    torch.xpu.synchronize()
    schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU], schedule=schedule, acc_events=True
    )
    dummy = torch.ones(1, dtype=torch.float, device="xpu")
    with profiler:
        for _ in range(2):
            for _ in range(args.iters):
                _testing.flush_l2_cache(True)
                (dummy * 2).sum()
                dist.barrier(group=group)
                fn()
            torch.xpu.synchronize()
            profiler.step()
    with tempfile.NamedTemporaryFile(suffix=".json") as trace:
        profiler.export_chrome_trace(trace.name)
        events = json.loads(Path(trace.name).read_text())["traceEvents"]
    calls = args.iters  # the trace holds the active period only
    seconds = []
    for symbol in symbols:
        events_of = sorted(
            (
                e
                for e in events
                if e.get("ph") == "X" and symbol in e.get("name", "") and e.get("cat") in ("kernel", "gpu_op")
            ),
            key=lambda e: e["ts"],
        )
        assert events_of and len(events_of) % calls == 0, f"kernel {symbol}: {len(events_of)} events for {calls} calls"
        per_call = len(events_of) // calls
        sums = sorted(
            sum(e["dur"] for e in events_of[i : i + per_call]) / 1e6 for i in range(0, len(events_of), per_call)
        )
        kept = sums[: max(1, len(sums) // 2)]
        seconds.append(sum(kept) / len(kept))
    return seconds


def benchmark(moe, l1, l2, buffer, args, mma_type, group):
    """Per-kernel device time of one call on random inputs/routing, from the PTI trace of every rank."""
    from deep_symm import mega

    rank, ranks = group.rank(), group.size()
    device, tokens = buffer.device, args.tokens
    torch.manual_seed(rank)
    if mma_type == "fp4xfp4":
        buffer.x[:tokens].copy_(torch.randint(0, 256, (tokens, args.hidden // 2), dtype=torch.uint8, device=device))
    else:
        buffer.x[:tokens].copy_(torch.randn(tokens, args.hidden, device=device).clamp(-8, 8).to(torch.float8_e4m3fn))
    buffer.x_sf[:tokens].fill_(0x7F7F7F7F)  # UE8M0 127 = scale 1.0
    routes = torch.randn((tokens, args.experts), device=device).topk(args.topk, dim=-1).indices.int()
    buffer.topk_idx[:tokens].copy_(routes)
    buffer.topk_weights[:tokens].copy_(torch.rand((tokens, args.topk), device=device))
    output = torch.empty((tokens, args.hidden), dtype=torch.bfloat16, device=device)

    def call():
        moe(output, l1, l2, buffer)

    call()
    torch.xpu.synchronize()
    kernels = FUSED_KERNELS if mega._use_fused_l2(buffer, tokens) else UNFUSED_KERNELS
    labels = [label for label, _ in kernels]
    seconds = bench_call(call, tuple(symbol for _, symbol in kernels), args, group)
    fp4 = mma_type == "fp4xfp4"
    scratch = mega._l2_scratch(buffer)
    routing = mega._alloc_routing(buffer)
    operands = mega._alloc_dispatch(buffer)
    post_tokens, post_sf, workspace, l1_acts = operands
    dispatch_l1 = mega.fp4_fp4_mega_dispatch_l1_silu if fp4 else mega.fp8_fp4_mega_dispatch_l1_silu
    # Populate routing, L1 output and the quantized L2 operands the standalone kernels read.
    dispatch_l1(l1_acts, l1, post_tokens, post_sf, workspace, buffer, routing)
    mega._quantize_l2_acts(l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4)
    torch.xpu.synchronize()
    alone = {
        "l1_silu_alone": lambda: (mega._fp4_fp4_l1_silu if fp4 else mega._fp8_fp4_l1_silu)(
            l1_acts, l1, post_tokens, post_sf, workspace, buffer, routing
        ),
        "quantize_alone": lambda: mega._quantize_l2_acts(
            l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4
        ),
        "l2_alone": lambda: mega._native().l2_forward_quant(
            scratch.l2_q, scratch.l2_sf, *l2, routing["counts"], scratch.l2_out, fp4, tokens * ranks
        ),
    }
    alone_seconds = [bench_call(fn, (ALONE_SYMBOLS[name],), args, group)[0] for name, fn in alone.items()]
    times = torch.tensor([t * 1e6 for t in seconds], dtype=torch.float64, device=device)
    total = times.sum().reshape(1)
    alone_us = dict(zip(alone, (t * 1e6 for t in alone_seconds)))
    stage_us = dict(zip(labels, times.tolist()))
    # Communication left once the standalone compute is taken out of each fused kernel (per rank, before the reduce)
    derived = {"dispatch": stage_us["dispatch_l1"] - alone_us["l1_silu_alone"]}
    if "fused_l2_combine" in stage_us:
        derived["combine"] = stage_us["fused_l2_combine"] - alone_us["l2_alone"]
    mean = torch.tensor(
        [*times.tolist(), total.item(), *alone_us.values(), *derived.values()], dtype=torch.float64, device=device
    )
    peak = mean.clone()
    dist.all_reduce(mean, group=group)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=group)
    mean /= ranks
    finite = bool(torch.isfinite(output.float()).all())
    if rank == 0:
        names = [*labels, "sum", *alone, *(f"{name} (fused - alone)" for name in derived)]
        width = max(len(name) for name in names)
        lines = [
            f"[MEGA_LL] {mma_type} tokens={tokens} ranks={ranks} hidden={args.hidden} intermediate={args.intermediate} "
            f"experts={args.experts} topk={args.topk} finite={finite}",
            f"| {'stage':<{width}} | mean_us | max_us |",
            f"|{'-' * (width + 2)}|--------:|-------:|",
        ]
        for i, (name, avg, top) in enumerate(zip(names, mean.tolist(), peak.tolist())):
            if i in (len(labels) + 1, len(labels) + 1 + len(alone)):
                section = "(alone)" if i == len(labels) + 1 else "(derived)"
                lines.append(f"| {section:<{width}} |         |        |")
            lines.append(f"| {name:<{width}} | {avg:7.1f} | {top:6.1f} |")
        print("\n".join(lines), flush=True)
    dist.barrier(group=group)
    if not finite:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mma-type", default="all", choices=("all", "fp8xfp4", "fp4xfp4"))
    parser.add_argument("--tokens", type=int, default=32, help=f"tokens per rank, at most {MAX_LL_TOKENS}")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--skip-check", action="store_true", help="skip the reference check; time random inputs")
    parser.add_argument("--iters", type=int, default=50, help="profiled calls with --skip-check")
    parser.add_argument("--activation-clamp", type=float, default=None)
    args = parser.parse_args()
    assert 0 < args.tokens <= MAX_LL_TOKENS, f"--tokens must be in [1, {MAX_LL_TOKENS}]"
    from deep_symm.mega import (
        fp4_fp4_mega_moe,
        fp8_fp4_mega_moe,
        SymmBuffer,
        transform_weights_for_mega_moe_l1,
        transform_weights_for_mega_moe_l2,
    )

    torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("xccl")
    group = dist.group.WORLD
    rank, ranks = group.rank(), group.size()
    for mma_type in ("fp8xfp4", "fp4xfp4") if args.mma_type == "all" else (args.mma_type,):
        buffer = SymmBuffer(
            group, args.experts, args.tokens, args.topk, args.hidden, args.intermediate, mma_type=mma_type
        )
        device = buffer.device
        local = args.experts // ranks
        moe = fp4_fp4_mega_moe if mma_type == "fp4xfp4" else fp8_fp4_mega_moe
        if args.skip_check:
            l1 = transform_weights_for_mega_moe_l1(
                random_quantized_weights(local, 2 * args.intermediate, args.hidden, device), mma_type=mma_type
            )
            l2 = transform_weights_for_mega_moe_l2(
                random_quantized_weights(local, args.hidden, args.intermediate, device), mma_type=mma_type
            )
            benchmark(moe, l1, l2, buffer, args, mma_type, group)
            buffer.destroy()
            continue
        q1, s1 = quantized_weights(args.experts, 2 * args.intermediate, args.hidden, 7_000, device)
        q2, s2 = quantized_weights(args.experts, args.hidden, args.intermediate, 9_000, device)
        begin = rank * local
        l1 = transform_weights_for_mega_moe_l1(
            (q1[begin : begin + local], ue8m0_bytes(s1[begin : begin + local])), mma_type=mma_type
        )
        l2 = transform_weights_for_mega_moe_l2(
            (q2[begin : begin + local], ue8m0_bytes(s2[begin : begin + local])), mma_type=mma_type
        )
        check_accuracy(moe, l1, l2, ((q1, s1), (q2, s2)), buffer, args, mma_type, group)
        buffer.destroy()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # releasing the XCCL symmetric memory at interpreter teardown segfaults
