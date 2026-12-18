"""Fused L2 + local unpermute + push back to the source ranks + combine (deep_symm.mega._C.l2x), multi-XPU.

    ZE_AFFINITY_MASK=4,5 torchrun --nproc-per-node 2 tests/mega/test_l2x_push.py

Each rank runs its own L2 over random packed rows whose slots are (source rank, token) pairs. The fused kernel
writes every gathered slot straight into the source rank's combine inbox (ep_combine_ll layout: uint32 flags, BF16
inbox[2][ranks][tokens][N], uint32 marks[2][ranks][tokens]), marks it and sets one flag a workgroup on every rank.
With combined it then waits for every rank and sums the received rows (the full combine). Checks: landed rows,
marks, flags, and the combine output bitwise against the reference and ep_combine_ll. Baseline: unfused L2,
moe_gather, then ep_combine_ll (compact rows); the plain copy of each source's slice gives the P2P bandwidth.
"""

import argparse
import ctypes
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from deep_symm.mega import _C, _C_ep_ll, _C_l2x_w4a8

import deep_symm_cpp  # noqa: F401  # usort: skip  registers torch.ops.symm_mem.moe_gather


def bench_kernel(pre, fn, group, warmup=10, iters=50):
    """Mean time of fn alone, all ranks starting each iteration together; pre runs outside the events."""
    for _ in range(warmup):
        pre()
        fn()
    total = 0.0
    for _ in range(iters):
        pre()
        torch.xpu.synchronize()
        dist.barrier(group)
        start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.xpu.synchronize()
        total += start.elapsed_time(end)
    return total / iters * 1000


class Region:
    """ep_combine_ll's symmetric region: uint32 flags[ranks][groups], then at data_offset BF16
    inbox[2][ranks][tokens][N], then uint32 marks[2][ranks][tokens]."""

    def __init__(self, group, dev, ranks, groups, tokens, n):
        self.data_offset = (ranks * groups * 4 + 4095) // 4096 * 4096
        inbox_bytes = 2 * ranks * tokens * n * 2
        size = self.data_offset + inbox_bytes + 2 * ranks * tokens * 4
        self.buffer = symm_mem._SymmetricMemory.empty_strided_p2p((size,), (1,), torch.uint8, dev, group.group_name)
        self.handle = symm_mem._SymmetricMemory.rendezvous(self.buffer)
        self.peers = torch.tensor(
            [ctypes.c_int64(p).value for p in self.handle.buffer_ptrs], dtype=torch.int64, device=dev
        )
        self.buffer.zero_()
        self.flags = self.buffer[: ranks * groups * 4].view(torch.int32).view(ranks, groups)
        self.inbox = (
            self.buffer[self.data_offset : self.data_offset + inbox_bytes]
            .view(torch.bfloat16)
            .view(2, ranks, tokens, n)
        )
        self.marks = self.buffer[self.data_offset + inbox_bytes :].view(torch.int32).view(2, ranks, tokens)
        self.tag = 0

    def next_tag(self):
        self.tag += 1
        return self.tag


def make_routing(rows, slots, topk, dev, g):
    dest = torch.randint(-1, slots, (rows,), dtype=torch.int32, device=dev, generator=g)
    hits = torch.bincount(dest[dest >= 0].long(), minlength=slots).int()
    over = hits > topk
    while bool(over.any()):
        drop = over[dest.clamp(min=0).long()] & (dest >= 0)
        dest[drop.nonzero()[0]] = -1
        hits = torch.bincount(dest[dest >= 0].long(), minlength=slots).int()
        over = hits > topk
    order = torch.argsort(torch.where(dest >= 0, dest, slots).long(), stable=True)
    sorted_dest = dest[order].long()
    first = torch.zeros(slots + 1, dtype=torch.long, device=dev)
    first[1:] = torch.cumsum(torch.bincount(sorted_dest[sorted_dest >= 0], minlength=slots), 0)
    valid = sorted_dest >= 0
    pos = torch.arange(order.numel(), device=dev) - first[sorted_dest.clamp(min=0)]
    table = torch.full((slots, topk), -1, dtype=torch.int32, device=dev)
    table[sorted_dest[valid], pos[valid]] = order[valid].int()
    return dest, hits, table


def _skewed_counts(E, total, skew, dev, g):
    """Zipf per-expert row counts summing to ~total, each >= 1, experts in random order."""
    w = torch.arange(1, E + 1, dtype=torch.float64) ** -skew
    counts = (w / w.sum() * total).round().clamp(min=1).to(torch.int32).to(dev)
    return counts[torch.randperm(E, device=dev, generator=g)]


def _load_dump_routing(dump_dir, call_id, rank, ranks, dev):
    path = os.path.join(dump_dir, f"call{call_id:04d}_rank{rank}.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing dump file for rank {rank}: {path}")
    d = torch.load(path, map_location="cpu", weights_only=True)
    if int(d["ranks"]) != ranks or int(d["rank"]) != rank:
        raise ValueError(
            f"Dump rank mismatch in {path}: dump has rank={d['rank']}/{d['ranks']}, running rank={rank}/{ranks}"
        )
    return d


def _summarize_distribution(rank, ranks, tokens, counts, hits, N, group):
    mine = slice(rank * tokens, (rank + 1) * tokens)
    c = counts.float()
    used = hits > 0
    stats = {
        "rows": int(counts.sum().item()),
        "active_e": int((counts > 0).sum().item()),
        "total_e": int(counts.numel()),
        "c_min": int(counts.min().item()),
        "c_med": float(c.median().item()),
        "c_p90": float(torch.quantile(c, 0.90).item()),
        "c_max": int(counts.max().item()),
        "c_std": float(c.std(unbiased=False).item()),
        "used_slots": int(used.sum().item()),
        "local_slots": int(used[mine].sum().item()),
        "remote_slots": int(used.sum().item()) - int(used[mine].sum().item()),
        "max_hits": int(hits.max().item()),
        "remote_mb": (int(used.sum().item()) - int(used[mine].sum().item())) * N * 2 / 1e6,
    }
    all_stats = [None] * ranks
    dist.all_gather_object(all_stats, stats, group=group)
    if rank == 0:
        print("--- routing distribution ---")
        for r, s in enumerate(all_stats):
            print(
                f"  r{r}: rows={s['rows']:6d}  experts={s['active_e']}/{s['total_e']} "
                f"(min={s['c_min']} med={s['c_med']:.0f} p90={s['c_p90']:.0f} max={s['c_max']} std={s['c_std']:.1f})  "
                f"slots={s['used_slots']} (local={s['local_slots']} remote={s['remote_slots']}, {s['remote_mb']:.1f} MB) "
                f"max_hits={s['max_hits']}"
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experts", type=int, default=96)
    p.add_argument("--rows-per-expert", type=int, default=64)
    p.add_argument("--n", type=int, default=5120)
    p.add_argument("--k", type=int, default=2304)
    p.add_argument(
        "--tokens",
        type=int,
        default=0,
        help="tokens a source rank sends (slots = ranks * tokens <= 8192); default min(2048, 8192 / ranks)",
    )
    p.add_argument(
        "--skew",
        type=float,
        default=0.0,
        help="synthetic mode: zipf exponent for per-expert row counts (count ~ rank^-skew, same total rows); 0 = uniform",
    )
    p.add_argument("--topk", type=int, default=8, help="max local expert hits per slot (synthetic mode)")
    p.add_argument(
        "--stride",
        type=int,
        default=None,
        help="counter/mark row stride in int32s (default: 128 synthetic, dump's counter_stride with --load-dump)",
    )
    p.add_argument(
        "--m-hint",
        type=int,
        default=None,
        help="m_hint passed to l2x.forward (default: tokens synthetic, dump's m_hint with --load-dump)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fp8", action="store_true", help="fp8 (e4m3) activations x fp4 weights (W4A8) instead of fp4 x fp4"
    )
    p.add_argument(
        "--load-dump",
        type=str,
        default=None,
        help="directory written by DEEPSYMM_DUMP_L2_COMBINE_DIR to replay real workload routing & shapes",
    )
    p.add_argument("--call", type=int, default=0, help="dump call index to load with --load-dump (default 0)")
    p.add_argument(
        "--match-capacity",
        action="store_true",
        help="with --load-dump, pad activation/output buffers to dump's row_capacity (matching _full_mega_moe)",
    )
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.xpu.set_device(local_rank)
    dev = torch.device("xpu", local_rank)
    dist.init_process_group(backend="xccl", device_id=dev)
    rank, ranks = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD

    g = torch.Generator(device=dev).manual_seed(args.seed + rank)
    dump = _load_dump_routing(args.load_dump, args.call, rank, ranks, dev) if args.load_dump else None

    if dump is not None:
        E = int(dump["local_experts"])
        N = int(dump["hidden"])
        K = int(dump["intermediate_hidden"])
        tokens = int(dump["tokens"])
        fp4 = bool(dump["fp4"])
        counts = dump["counts"].to(dev)
        rows = int(dump["rows"])
        buf_rows = int(dump["row_capacity"]) if args.match_capacity else rows
        slots = int(dump["slots"])
        dest = dump["dest"].to(dev)
        hits = dump["hits"].to(dev)
        table = dump["table"].to(dev)
        topk = int(table.shape[1])
        w = dump["row_weights"].to(dev)
        if buf_rows > rows:
            dest = torch.nn.functional.pad(dest, (0, buf_rows - rows), value=-1)
            w = torch.nn.functional.pad(w, (0, buf_rows - rows), value=0.0)
        stride = args.stride if args.stride is not None else int(dump["counter_stride"])
        m_hint = args.m_hint if args.m_hint is not None else int(dump["m_hint"])
        if rank == 0:
            print(
                f"Loaded dump {args.load_dump}/call{args.call:04d}_rank*.pt: "
                f"mma_type={dump['mma_type']} E_local={E} N={N} K={K} tokens={tokens} "
                f"max_tokens={dump['num_max_tokens_per_rank']} topk={dump['topk']} fuse_hits={topk} "
                f"stride={stride} m_hint={m_hint} buf_rows={buf_rows} (active_rows={rows}, cap={dump['row_capacity']})"
            )
    else:
        E, N, K = args.experts, args.n, args.k
        tokens = args.tokens or min(2048, 8192 // ranks)
        fp4 = not args.fp8
        if args.skew > 0:
            counts = _skewed_counts(E, args.rows_per_expert * E, args.skew, dev, g)
        else:
            counts = torch.randint(
                args.rows_per_expert // 2,
                args.rows_per_expert * 3 // 2,
                (E,),
                dtype=torch.int32,
                device=dev,
                generator=g,
            )
        rows = int(counts.sum())
        buf_rows = rows
        slots, topk = ranks * tokens, args.topk
        stride = args.stride if args.stride is not None else 128
        m_hint = args.m_hint if args.m_hint is not None else tokens
        dest, hits, table = make_routing(rows, slots, topk, dev, g)
        w = torch.rand(rows, dtype=torch.float32, device=dev, generator=g) + 0.5

    kb = K // 32

    def rbytes(*shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    l2x = _C.l2x if fp4 else _C_l2x_w4a8
    # e4m3 bytes below 0x70 stay finite, so the bitwise checks hold
    a = rbytes(buf_rows, K // 2) if fp4 else torch.cat([rbytes(buf_rows, K, lo=0, hi=0x70)], 0)
    a_scale = rbytes((buf_rows + 3 * E) * kb, lo=118, hi=128)
    b = rbytes(E, N, K // 2)
    b_scale = rbytes(E, kb, N, lo=118, hi=128).transpose(1, 2)  # logical [E, N, K/32], N-major
    used = hits > 0
    _summarize_distribution(rank, ranks, tokens, counts, hits, N, group)

    groups = l2x.max_workers()
    row_bytes = N * 2
    fused_region = Region(group, dev, ranks, groups, tokens, N)
    combine_region = Region(group, dev, ranks, groups, tokens, N)  # for ep_combine_ll, the baseline

    counters = torch.zeros(slots, stride, dtype=torch.int32, device=dev)
    marks = torch.zeros_like(counters)
    fused = torch.zeros(slots, N, dtype=torch.bfloat16, device=dev)
    d_out = torch.empty(buf_rows, N, dtype=torch.bfloat16, device=dev)
    combined = torch.empty(tokens, N, dtype=torch.bfloat16, device=dev)

    def zero():
        counters.zero_()
        marks.zero_()

    def run_local():
        l2x.forward(
            a, a_scale, b, b_scale, counts, d_out, m_hint, True, dest, hits, table, w, counters, marks, fused, fp4=fp4
        )

    def run_push(every=0, out=None):
        r = fused_region
        l2x.forward(
            a,
            a_scale,
            b,
            b_scale,
            counts,
            d_out,
            m_hint,
            True,
            dest,
            hits,
            table,
            w,
            counters,
            marks,
            fused,
            r.peers,
            rank,
            r.data_offset,
            groups,
            tokens,
            r.next_tag(),
            out,
            every,
            fp4=fp4,
        )

    # Reference: the local fused result (bitwise equal to moe_gather, see test_l2x.py), gathered from every rank.
    zero()
    run_local()
    ref = fused.clone()
    all_ref = torch.empty(ranks, slots, N, dtype=torch.bfloat16, device=dev)
    dist.all_gather_into_tensor(all_ref, ref, group=group)
    all_hits = torch.empty(ranks, slots, dtype=torch.int32, device=dev)
    dist.all_gather_into_tensor(all_hits, hits, group=group)
    mine = slice(rank * tokens, (rank + 1) * tokens)
    sent = all_hits[:, mine] > 0  # [source, token]: source pushes a row of this rank's token
    # Combine reference: fp32 sum of the sent rows, sources in rank order (as ep_combine_ll).
    expect = torch.zeros(tokens, N, dtype=torch.float32, device=dev)
    for src in range(ranks):
        expect += torch.where(sent[src, :, None], all_ref[src, mine].float(), 0.0)
    expect = expect.to(torch.bfloat16)
    # 8-rank ep_combine_ll reduces hierarchically: a BF16 sum per socket (sources in order), own socket + the other.
    expect_base = expect
    if ranks == 8:
        socket = []
        for base in (rank & 4, (rank & 4) ^ 4):
            s = torch.zeros(tokens, N, dtype=torch.float32, device=dev)
            for src in range(base, base + 4):
                s += torch.where(sent[src, :, None], all_ref[src, mine].float(), 0.0)
            socket.append(s.to(torch.bfloat16).float())
        expect_base = (socket[0] + socket[1]).to(torch.bfloat16)

    def check(every, with_combine):
        r = fused_region
        r.buffer[r.data_offset :].zero_()
        combined.fill_(float("nan"))
        torch.xpu.synchronize()
        dist.barrier(group)
        zero()
        run_push(every, combined if with_combine else None)
        torch.xpu.synchronize()
        dist.barrier(group)
        ok = True
        parity = r.tag & 1
        for src in range(ranks):
            equal = torch.equal(r.inbox[parity, src][sent[src]], all_ref[src, mine][sent[src]])
            marked = torch.equal(r.marks[parity, src] == r.tag, sent[src])
            landed = int((r.flags[src] == r.tag).sum())
            good = equal and marked and landed == groups
            ok &= good
            if not good:
                print(
                    f"[rank {rank}] check_every {every} from rank {src}: rows equal {equal}, marks {marked}, flags {landed}/{groups}"
                )
        if with_combine:
            equal = torch.equal(combined, expect)
            ok &= equal
            if not equal:
                print(f"[rank {rank}] check_every {every}: combined equal {equal}")
        return ok

    ok = all([check(0, False), check(64, False), check(0, True)])

    gather_w = torch.where(table >= 0, w[table.clamp(min=0).long()], torch.zeros((), device=dev))
    gathered = torch.empty(slots, N, dtype=torch.bfloat16, device=dev)
    # ep_combine_ll's compact rows: [dest, token] -> row of gathered, -1 if this rank has no contribution.
    compact_rows = (
        torch.where(used, torch.arange(slots, dtype=torch.int32, device=dev), -1).int().view(ranks, tokens).contiguous()
    )
    recv_idx = torch.full((ranks, tokens, topk), -1, dtype=torch.int64, device=dev)  # unused with compact rows
    routes = torch.full((tokens, topk), -1, dtype=torch.int32, device=dev)
    combine_out = torch.empty(tokens, N, dtype=torch.bfloat16, device=dev)

    def ep_combine():
        r = combine_region
        _C_ep_ll.ep_combine.combine_ll(
            r.peers,
            gathered,
            combine_out,
            rank,
            groups,
            r.data_offset,
            r.next_tag(),
            recv_idx,
            routes,
            E,
            False,
            compact_rows,
            None,
            None,
        )

    remote = [
        combine_region.handle.get_buffer(
            src, (tokens, N), torch.bfloat16, (combine_region.data_offset + (ranks + rank) * tokens * row_bytes) // 2
        )
        for src in range(ranks)
    ]

    def split_local():
        l2x.forward(a, a_scale, b, b_scale, counts, d_out, m_hint, fp4=fp4)
        torch.ops.symm_mem.moe_gather(gathered, d_out, gather_w, table, E)

    def split_combine():
        split_local()
        ep_combine()

    def copies():
        for src in range(ranks):
            remote[src].copy_(gathered[src * tokens : (src + 1) * tokens])

    def copy_remote():
        for src in range(ranks):
            if src != rank:
                remote[src].copy_(gathered[src * tokens : (src + 1) * tokens])

    split_combine()
    torch.xpu.synchronize()
    dist.barrier(group)
    base_ok = torch.equal(combine_out, expect_base)
    ok &= base_ok
    if not base_ok:
        print(f"[rank {rank}] ep_combine_ll baseline differs from the reference")

    def nop():
        pass

    times = {
        "l2x L2, no fusion": bench_kernel(
            nop, lambda: l2x.forward(a, a_scale, b, b_scale, counts, d_out, m_hint, fp4=fp4), group
        ),
        "fused unpermute (local out)": bench_kernel(zero, run_local, group),
        "fused + push (check every tile)": bench_kernel(zero, run_push, group),
        "fused + push, check every 64 tiles": bench_kernel(zero, lambda: run_push(64), group),
        "fused + push + combine": bench_kernel(zero, lambda: run_push(0, combined), group),
        "unfused L2 + moe_gather": bench_kernel(nop, split_local, group),
        "ep_combine_ll alone": bench_kernel(nop, ep_combine, group),
        "unfused L2 + moe_gather + ep_combine_ll": bench_kernel(nop, split_combine, group),
        "push copies alone": bench_kernel(nop, copies, group),
        "  remote slices copy": bench_kernel(nop, copy_remote, group),
    }
    all_times = [None] * ranks
    dist.all_gather_object(all_times, times, group=group)
    all_ok = [None] * ranks
    dist.all_gather_object(all_ok, ok, group=group)
    # Bytes the fused kernel pushes to other ranks: one N row per slot with hits there.
    remote_bytes = (int(used.sum()) - int(used[mine].sum())) * N * 2
    all_bytes = [None] * ranks
    dist.all_gather_object(all_bytes, remote_bytes, group=group)
    if rank == 0:
        print(
            f"rows/rank {rows}, slots {slots} ({ranks} ranks x {tokens} tokens), N {N}, K {K}; kernel times, zeroing excluded"
        )
        for name in times:
            print(f"{name:40s}: " + "  ".join(f"r{r} {all_times[r][name]:7.1f}" for r in range(ranks)) + " us")
        # Whole [tokens, N] slices (empty slots included); every rank copies at the same time.
        gb = (ranks - 1) * tokens * N * 2 / 1e9
        name = "  remote slices copy"
        print(
            f"{name:40s}: " + "  ".join(f"r{r} {gb / (all_times[r][name] * 1e-6):6.1f}" for r in range(ranks)) + " GB/s"
        )
        # Push time not hidden behind the GEMM, and the bus bandwidth it implies.
        exposed = [
            all_times[r]["fused + push (check every tile)"] - all_times[r]["fused unpermute (local out)"]
            for r in range(ranks)
        ]
        name = "push exposed (push - local out)"
        print(f"{name:40s}: " + "  ".join(f"r{r} {exposed[r]:7.1f}" for r in range(ranks)) + " us")
        name = "push bus BW (remote bytes / exposed)"
        print(
            f"{name:40s}: "
            + "  ".join(
                f"r{r} {all_bytes[r] / 1e9 / (exposed[r] * 1e-6):6.1f}" if exposed[r] > 0 else f"r{r}    n/a"
                for r in range(ranks)
            )
            + f" GB/s ({all_bytes[rank] / 1e6:.1f} MB pushed by r0)"
        )
        print("PASS" if all(all_ok) else "FAIL", flush=True)
    torch.xpu.synchronize()
    dist.barrier(group)
    return all(all_ok)


if __name__ == "__main__":
    # Skips interpreter teardown: releasing the XCCL symmetric memory there segfaults.
    os._exit(0 if main() else 1)
