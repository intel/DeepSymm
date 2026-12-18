"""Correctness + perf of the L2 fused-unpermute experiment (deep_symm.mega._C.l2x) on one XPU.

    python tests/mega/test_l2x.py [--rows-per-expert 64 --experts 96 --n 5120 --k 2304 --slots 4096]

Compares the fused L2 + local unpermute against the unfused L2 followed by the standalone
unpermute (torch.ops.symm_mem.moe_gather) on the same data.
"""

import argparse

import torch

from deep_symm.mega import _C, _C_l2x_w4a8

import deep_symm_cpp  # noqa: F401  # usort: skip  registers torch.ops.symm_mem.moe_gather


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.xpu.synchronize()
    return start.elapsed_time(end) / iters * 1000


def bench_kernel(pre, fn, warmup=10, iters=50):
    """Mean time of fn alone; pre (counter zeroing) runs outside the events."""
    for _ in range(warmup):
        pre()
        fn()
    total = 0.0
    for _ in range(iters):
        pre()
        torch.xpu.synchronize()
        start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.xpu.synchronize()
        total += start.elapsed_time(end)
    return total / iters * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experts", type=int, default=96)
    p.add_argument("--rows-per-expert", type=int, default=64)
    p.add_argument("--n", type=int, default=5120)
    p.add_argument("--k", type=int, default=2304)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--slots", type=int, default=4096)
    p.add_argument("--stride", type=int, default=128, help="int32 words a slot owns in counters/last_marks (padding)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fp8", action="store_true", help="fp8 (e4m3) activations x fp4 weights (W4A8) instead of fp4 x fp4"
    )
    args = p.parse_args()
    dev = torch.device("xpu:0")
    torch.manual_seed(args.seed)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    E, N, K = args.experts, args.n, args.k
    counts = torch.randint(
        args.rows_per_expert // 2, args.rows_per_expert * 3 // 2, (E,), dtype=torch.int32, device=dev, generator=g
    )
    rows = int(counts.sum())
    kb = K // 32

    def rbytes(*shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    fp4 = not args.fp8
    l2x = _C.l2x if fp4 else _C_l2x_w4a8
    # e4m3 bytes below 0x70 stay finite
    a = rbytes(rows, K // 2) if fp4 else rbytes(rows, K, lo=0, hi=0x70)
    a_scale = rbytes((rows + 3 * E) * kb, lo=118, hi=128)
    b = rbytes(E, N, K // 2)
    b_scale = rbytes(E, kb, N, lo=118, hi=128).transpose(1, 2)  # logical [E, N, K/32], N-major
    ref = torch.empty(rows, N, dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(ref)
    l2x.forward(a, a_scale, b, b_scale, counts, out, args.tokens, fp4=fp4)
    if fp4:
        _C.dispatch_gemm.l2_forward_quant(a, a_scale, b, b_scale, counts, ref, True, args.tokens)
        torch.xpu.synchronize()
        print(f"rows={rows} no-scatter: bitwise equal to baseline = {torch.equal(out, ref)}")

    slots, topk, stride = args.slots, 8, args.stride
    dest = torch.randint(-1, slots, (rows,), dtype=torch.int32, device=dev, generator=g)
    hits = torch.bincount(dest[dest >= 0].long(), minlength=slots).int()
    over = hits > topk  # keep at most topk hits a slot
    while bool(over.any()):
        drop = over[dest.clamp(min=0).long()] & (dest >= 0)
        dest[drop.nonzero()[0]] = -1
        hits = torch.bincount(dest[dest >= 0].long(), minlength=slots).int()
        over = hits > topk
    w = torch.rand(rows, dtype=torch.float32, device=dev, generator=g) + 0.5
    order = torch.argsort(torch.where(dest >= 0, dest, slots).long(), stable=True)
    sorted_dest = dest[order].long()
    first = torch.zeros(slots + 1, dtype=torch.long, device=dev)
    first[1:] = torch.cumsum(torch.bincount(sorted_dest[sorted_dest >= 0], minlength=slots), 0)
    valid = sorted_dest >= 0
    pos = torch.arange(order.numel(), device=dev) - first[sorted_dest.clamp(min=0)]
    table = torch.full((slots, topk), -1, dtype=torch.int32, device=dev)
    table[sorted_dest[valid], pos[valid]] = order[valid].int()
    counters = torch.zeros(slots, stride, dtype=torch.int32, device=dev)
    marks = torch.zeros_like(counters)
    fused = torch.zeros(slots, N, dtype=torch.bfloat16, device=dev)
    d_out = torch.empty_like(ref)
    used = hits > 0

    def zero():
        counters.zero_()
        marks.zero_()

    def run():
        l2x.forward(
            a,
            a_scale,
            b,
            b_scale,
            counts,
            d_out,
            args.tokens,
            True,
            dest,
            hits,
            table,
            w,
            counters,
            marks,
            fused,
            fp4=fp4,
        )

    zero()
    run()
    torch.xpu.synchronize()
    expect = torch.zeros(slots, N, device=dev).index_add_(
        0, dest[dest >= 0].long(), w[dest >= 0, None] * d_out.float()[dest >= 0]
    )
    rel = (fused.float()[used] - expect[used]).abs().max().item() / expect[used].abs().max().item()
    ok_count = bool((counters[used][:, 0] == hits[used] * N).all().item())
    once = bool((marks[used][:, 0] == 1).all().item()) and bool((marks[~used][:, 0] == 2).all().item())
    ok = rel < 1e-2 and ok_count and once
    print(f"fused: rel {rel:.3g}, arrivals==target {ok_count}, one gather each {once} -> {'PASS' if ok else 'FAIL'}")

    # Standalone path: unfused L2, then moe_gather over the same table (weights per (slot, k), 0 on padding).
    gather_w = torch.where(table >= 0, w[table.clamp(min=0).long()], torch.zeros((), device=dev))
    gathered = torch.empty(slots, N, dtype=torch.bfloat16, device=dev)

    def unpermute():
        torch.ops.symm_mem.moe_gather(gathered, d_out, gather_w, table, E)

    unpermute()
    torch.xpu.synchronize()
    rel_g = (gathered.float()[used] - expect[used]).abs().max().item() / expect[used].abs().max().item()
    print(
        f"standalone moe_gather: rel {rel_g:.3g}, bitwise equal to fused = {torch.equal(gathered[used], fused[used])}"
    )

    def nop():
        pass

    t_base = (
        bench_kernel(
            nop, lambda: _C.dispatch_gemm.l2_forward_quant(a, a_scale, b, b_scale, counts, ref, True, args.tokens)
        )
        if fp4
        else float("nan")
    )
    t_plain = bench_kernel(nop, lambda: l2x.forward(a, a_scale, b, b_scale, counts, d_out, args.tokens, fp4=fp4))
    t_fused = bench_kernel(zero, run)
    t_gather = bench_kernel(nop, unpermute)
    t_split = bench_kernel(
        nop, lambda: (l2x.forward(a, a_scale, b, b_scale, counts, d_out, args.tokens, fp4=fp4), unpermute())
    )
    t_fused_all = bench_kernel(nop, lambda: (zero(), run()))
    t_zero = bench(zero)
    print(f"baseline L2 (_C xe_3)          : {t_base:8.1f} us")
    print(f"l2x L2, no fusion              : {t_plain:8.1f} us")
    print(f"l2x L2, fused unpermute        : {t_fused:8.1f} us  (+{t_fused - t_plain:.1f})")
    print(f"standalone moe_gather          : {t_gather:8.1f} us")
    print(f"(fused time is the kernel alone; zeroing, {t_zero:.1f} us, is excluded)")
    print(f"end to end, unfused L2 + moe_gather   : {t_split:8.1f} us")
    print(f"end to end, zeroing + fused L2        : {t_fused_all:8.1f} us  ({t_fused_all - t_split:+.1f})")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
