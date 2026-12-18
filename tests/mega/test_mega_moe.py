"""Multirank correctness and latency of fp8_fp4_mega_moe / fp4_fp4_mega_moe (dispatch+L1+SiLU, quantize, L2, combine).

The bf16 counterpart is tests/mega/test_mega_bf16_moe.py.

Correctness (default): torch reference over four routing steps (only the routed experts are dequantized).
Benchmark (--skip-check --iters N): random weights/inputs/routing, reports the mean wall time of
one call (dispatch + L1 + SiLU + L2 + combine) as a "[MEGA]" line; used by benchmarks/mega/run.sh.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/ holds _bootstrap and distributed_utils
import _bootstrap  # noqa: F401,E402
import torch
import torch.distributed as dist
import torch.nn.functional as F
from test_mega_dispatch_l1_silu import (
    dequant_fp4,
    dequant_fp8,
    per_token_cast_to_fp4,
    per_token_cast_to_fp8,
    remote_bytes,
)

FP4_GRID = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))


def qdq_activation(x, fp4):
    """Mirror of quantize_l2_acts: UE8M0 scale 2^ceil(log2(max / format max)), saturating cast, dequantized."""
    rows, width = x.shape
    view = x.float().view(rows, width // 32, 32)
    max_abs = view.abs().amax(dim=2)
    limit, floor = (6.0, 1e-10) if fp4 else (448.0, 1.0 / (448.0 * 512.0))
    exponent = torch.ceil(torch.log2((max_abs / limit).clamp_min(floor)))
    scale = torch.exp2(exponent).unsqueeze(2)
    scaled = view / scale
    if fp4:
        magnitude = scaled.abs().clamp(max=6.0)
        code = torch.zeros_like(magnitude, dtype=torch.long)
        for boundary, round_up in zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (0, 1, 0, 1, 0, 1, 0)):
            code += (magnitude >= boundary if round_up else magnitude > boundary).long()
        quantized = FP4_GRID.to(x.device)[code] * torch.where(scaled < 0, -1.0, 1.0)
    else:
        quantized = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (quantized * scale).view(rows, width)


def quantized_weights(experts, n, k, seed, device):
    """Per-expert seeded bf16 [N, K] weights quantized to (packed e2m1 int8 [E, N, K/2], fp32 UE8M0 sf [E, N, K/32]).

    Each expert is generated on its own, so every rank gets the same weights without materializing [E, N, K].
    """
    packed = torch.empty((experts, n, k // 2), dtype=torch.int8, device=device)
    sf = torch.empty((experts, n, k // 32), dtype=torch.float32, device=device)
    for expert in range(experts):
        generator = torch.Generator(device=device).manual_seed(seed + expert)
        w = (torch.randn((n, k), generator=generator, device=device) / k**0.5).bfloat16()
        packed[expert], sf[expert] = per_token_cast_to_fp4(w)
    return packed, sf


def reference(x, routes, topk_weights, l1, l2, fp4, activation_clamp=None):
    """Float32 MoE; x [T,H] (already dequantized), l1/l2 packed (q, sf) for all experts.

    Only the experts this rank routes to are dequantized, one at a time, to bound memory.
    """
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for expert in routes[routes >= 0].unique().tolist():
        token, slot = (routes == expert).nonzero(as_tuple=True)
        w1 = dequant_fp4(l1[0][expert], l1[1][expert])
        gate, up = (x[token] @ w1.t()).chunk(2, dim=-1)
        del w1
        if activation_clamp:
            gate = gate.clamp(max=activation_clamp)
            up = up.clamp(min=-activation_clamp, max=activation_clamp)
        act = qdq_activation((F.silu(gate) * up).bfloat16(), fp4)
        w2 = dequant_fp4(l2[0][expert], l2[1][expert])
        out.index_add_(0, token, (act @ w2.t()) * topk_weights[token, slot, None])
    return out


def benchmark(moe, l1, l2, buffer, args, mma_type, group):
    """Time the whole call and each stage on random inputs/routing; print one [MEGA] line on rank 0.

    Stages are timed standalone (loop of one stage, after a warmup): fused dispatch+L1+SiLU
    (``dispatch_l1``), its unfused form (separate ``dispatch`` and ``l1_silu`` kernels, and both
    back to back as ``dispatch_then_l1``), quantize_l2_acts, L2 grouped GEMM and weighted combine.
    ``e2e`` is the full moe() call.
    """
    from deep_symm import mega

    rank, ranks = group.rank(), group.size()
    device, tokens = buffer.device, args.tokens
    fp4 = mma_type == "fp4xfp4"
    torch.manual_seed(rank)
    if fp4:
        buffer.x[:tokens].copy_(torch.randint(0, 256, (tokens, args.hidden // 2), dtype=torch.uint8, device=device))
    else:
        buffer.x[:tokens].copy_(torch.randn(tokens, args.hidden, device=device).clamp(-8, 8).to(torch.float8_e4m3fn))
    buffer.x_sf[:tokens].fill_(0x7F7F7F7F)  # UE8M0 127 = scale 1.0
    routes = torch.randn((tokens, args.experts), device=device).topk(args.topk, dim=-1).indices.int()
    buffer.topk_idx[:tokens].copy_(routes)
    buffer.topk_weights[:tokens].copy_(torch.rand((tokens, args.topk), device=device))
    output = torch.empty((tokens, args.hidden), dtype=torch.bfloat16, device=device)

    context = buffer._moe
    scratch = mega._l2_scratch(buffer)
    native = mega._native()
    routing = mega._alloc_routing(buffer, tokens)
    post_tokens, post_sf, workspace, l1_acts = mega._alloc_dispatch(buffer)
    operands = (post_tokens, post_sf, workspace)
    dispatch_l1 = mega.fp4_fp4_mega_dispatch_l1_silu if fp4 else mega.fp8_fp4_mega_dispatch_l1_silu
    l1_only = mega._fp4_fp4_l1_silu if fp4 else mega._fp8_fp4_l1_silu

    def quantize():
        mega._quantize_l2_acts(l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4)

    # Populate routing, L1 output and the quantized L2 operands that the stage closures reuse.
    dispatch_l1(l1_acts, l1, *operands, buffer, routing, activation_clamp=args.activation_clamp)
    quantize()
    torch.xpu.synchronize()

    pushed = (routing["slot_hits"][: ranks * tokens] > 0).view(ranks, tokens)

    stages = {
        "e2e": lambda: moe(output, l1, l2, buffer, activation_clamp=args.activation_clamp),
        "route": lambda: mega._route(buffer, routing),
        "dispatch_l1": lambda: dispatch_l1(
            l1_acts, l1, *operands, buffer, routing, activation_clamp=args.activation_clamp
        ),
        "l1_silu": lambda: l1_only(l1_acts, l1, *operands, buffer, routing),
        "quantize": quantize,
        "l2": lambda: native.l2_forward_quant(
            scratch.l2_q, scratch.l2_sf, *l2, routing["counts"], scratch.l2_out, fp4, tokens * ranks
        ),
    }
    if mega._use_fused_l2(buffer, tokens):
        # L2 + unpermute + combine as one kernel, what e2e runs instead of l2 + combine.
        stages["fused_l2_combine"] = lambda: mega._fused_l2_combine(
            buffer, context, routing, scratch, l2, output, tokens
        )
    times = {}
    for name, fn in stages.items():
        for _ in range(args.warmup):
            fn()
        torch.xpu.synchronize()
        dist.barrier(group=group)
        start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            fn()
        end.record()
        torch.xpu.synchronize()
        times[name] = start.elapsed_time(end) * 1e3 / args.iters
    # Remote bytes moved by this rank: unique tokens read by dispatch (payload + UE8M0 scales) and
    # combine rows pushed to other ranks (BF16 hidden each; rows without contribution are skipped).
    token_bytes = (args.hidden // 2 if fp4 else args.hidden) + args.hidden // 32
    dispatch_bytes = remote_bytes(routing, group, token_bytes)
    combine_bytes = (pushed.sum() - pushed[rank].sum()).item() * args.hidden * 2
    values = torch.tensor(list(times.values()) + [dispatch_bytes, combine_bytes], dtype=torch.float64, device=device)
    mean, peak = values.clone(), values.clone()
    dist.all_reduce(mean, group=group)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=group)
    mean /= ranks
    avg = dict(zip([*times, "dispatch_bytes", "combine_bytes"], mean.tolist()))
    # Equivalent BW = mean remote bytes per rank / extra time the fused kernel adds over its compute-only part:
    # dispatch = (dispatch+L1+SiLU) - L1+SiLU; combine = (L2+unpermute+combine) - L2. The extra time also contains
    # the local permute (dispatch) / local unpermute (combine), whose bytes are not counted, so it underestimates
    # the link BW. Without the fused L2 kernel,
    # there is no combine timing and the BW is NaN.
    dispatch_extra = avg["dispatch_l1"] - avg["l1_silu"]
    combine_extra = avg["fused_l2_combine"] - avg["l2"] if "fused_l2_combine" in avg else float("nan")
    bw = {
        "dispatch_eq_bw": avg["dispatch_bytes"] / dispatch_extra / 1e3 if dispatch_extra > 0 else float("nan"),
        "combine_eq_bw": avg["combine_bytes"] / combine_extra / 1e3 if combine_extra > 0 else float("nan"),
    }
    finite = bool(torch.isfinite(output.float()).all())
    if rank == 0:
        fields = " ".join(f"{name}_us={avg[name]:.1f}" for name in times)
        fields += f" dispatch_mb={avg['dispatch_bytes'] / 1e6:.3f} combine_mb={avg['combine_bytes'] / 1e6:.3f} "
        fields += " ".join(f"{name}={value:.2f}" for name, value in bw.items())
        print(
            f"[MEGA] {mma_type} tokens={tokens} ranks={ranks} hidden={args.hidden} intermediate={args.intermediate} "
            f"experts={args.experts} topk={args.topk} | {fields} e2e_max_us={peak[0].item():.1f} finite={finite}",
            flush=True,
        )
        # Human-readable table; BW only where it is defined (see the equivalent BW comment above).
        extra = {
            "dispatch_l1": (avg["dispatch_bytes"] / 1e6, bw["dispatch_eq_bw"]),
            "fused_l2_combine": (avg["combine_bytes"] / 1e6, bw["combine_eq_bw"]),
        }
        print(
            f"\n{mma_type} tokens={tokens} ranks={ranks} hidden={args.hidden} intermediate={args.intermediate} "
            f"experts={args.experts} topk={args.topk} finite={finite}"
        )
        print("| stage | time (us) | remote MB | equiv BW (GB/s, incl. local permute/unpermute time) |")
        print("|---|---:|---:|---:|")
        for name in times:
            mb, eq = extra.get(name, (None, None))
            print(
                f"| {name} | {avg[name]:.1f} | {'' if mb is None else f'{mb:.3f}'} | "
                f"{'' if eq is None else f'{eq:.2f}'} |"
            )
        print(f"| e2e_max (slowest rank) | {peak[0].item():.1f} | | |", flush=True)
    dist.barrier(group=group)
    if not finite:
        raise SystemExit(1)


def ue8m0_bytes(sf):
    """Power-of-two fp32 scales -> UE8M0 bytes (the dtype transform_weights_for_mega_moe_* accepts)."""
    return (sf.view(torch.int32) >> 23).to(torch.uint8)


def random_quantized_weights(local, n, k, device):
    """Random packed e2m1 [local, n, k/2] and UE8M0 scales [local, n, k/32] (timing only)."""
    weight = torch.randint(0, 256, (local, n, k // 2), dtype=torch.uint8, device=device)
    scale = torch.randint(120, 128, (local, n, k // 32), dtype=torch.uint8, device=device)
    return weight, scale


def combine_map_matches(routing, ranks, tokens):
    """Routing's row_slot / slot_hits / slot_row_indices against the mapping rebuilt from ``indices`` on the host:
    slot = source rank * tokens + token, rows of a slot ascending, -1 padded, nothing for source tokens >= tokens."""
    total = int(routing["counts"].sum())
    capacity = routing["row_slot"].numel()
    slots = ranks * tokens
    indices = routing["indices"][:total].long().cpu()
    row_slot = routing["row_slot"].cpu()
    hits = routing["slot_hits"][:slots].cpu()
    table = routing["slot_row_indices"][:slots].cpu()
    expected_slot = torch.full((capacity,), -1, dtype=torch.int32)
    rows = [[] for _ in range(slots)]
    for row, (peer, token) in enumerate(indices.tolist()):
        if token < tokens:
            expected_slot[row] = peer * tokens + token
            rows[peer * tokens + token].append(row)
    expected_table = torch.full(table.shape, -1, dtype=torch.int32)
    for slot, slot_rows in enumerate(rows):
        expected_table[slot, : len(slot_rows)] = torch.tensor(slot_rows, dtype=torch.int32)
    return (
        torch.equal(row_slot, expected_slot)
        and torch.equal(hits, torch.tensor([len(r) for r in rows], dtype=torch.int32))
        and torch.equal(table, expected_table)
    )


def check_accuracy(moe, l1, l2, quantized, buffer, args, mma_type, group):
    """Four routing steps (random, random, some tokens unrouted, nothing routed) against the torch reference; with the
    fused L2 + combine it must also match the separate L2 + ep_combine_ll on the same quantized acts."""
    from deep_symm import mega

    (q1, s1), (q2, s2) = quantized
    fp4 = mma_type == "fp4xfp4"
    rank, ranks = group.rank(), group.size()
    device = buffer.device
    output = torch.empty((args.tokens, args.hidden), dtype=torch.bfloat16, device=device)
    for step in range(4):
        torch.manual_seed(100 * step + rank)
        x = torch.randn((args.tokens, args.hidden), device=device)
        if args.activation_clamp:
            x *= 2 * args.activation_clamp
        routes = torch.randn((args.tokens, args.experts), device=device).topk(args.topk, dim=-1).indices.int()
        weights = torch.rand((args.tokens, args.topk), device=device)
        if step == 2:
            routes[::3] = -1
        if step == 3:
            routes.fill_(-1)
        if fp4:
            x_q, x_sf = per_token_cast_to_fp4(x)
            x_ref = dequant_fp4(x_q, x_sf)
            buffer.x[: args.tokens].copy_(x_q.view(torch.uint8))
        else:
            x_q, x_sf = per_token_cast_to_fp8(x)
            x_ref = dequant_fp8(x_q, x_sf)
            buffer.x[: args.tokens].copy_(x_q)
        if fp4:
            x_sf = (x_sf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)
        buffer.x_sf[: args.tokens].copy_(x_sf)
        buffer.topk_idx[: args.tokens].copy_(routes)
        buffer.topk_weights[: args.tokens].copy_(weights)
        torch.xpu.synchronize()
        dist.barrier(group=group)
        moe(output, l1, l2, buffer, activation_clamp=args.activation_clamp)
        torch.xpu.synchronize()
        expected = reference(x_ref, routes, weights, (q1, s1), (q2, s2), fp4, args.activation_clamp)
        error = (output.float() - expected).norm() / expected.norm().clamp_min(1e-6)
        ok = error.item() < 5e-2
        context = buffer._moe
        scratch = mega._l2_scratch(buffer)
        routing = mega._alloc_routing(buffer, args.tokens)
        post_tokens, post_sf, workspace, l1_acts = mega._alloc_dispatch(buffer)
        (mega.fp4_fp4_mega_dispatch_l1_silu if fp4 else mega.fp8_fp4_mega_dispatch_l1_silu)(
            l1_acts, l1, post_tokens, post_sf, workspace, buffer, routing, activation_clamp=args.activation_clamp
        )
        torch.xpu.synchronize()
        map_ok = combine_map_matches(routing, ranks, args.tokens)
        ok &= map_ok
        fused = f" combine_map={map_ok}"
        if mega._use_fused_l2(buffer, args.tokens):
            # The fused L2 + combine must match the separate L2 + ep_combine_ll on the same quantized acts.
            split = torch.empty_like(output)
            mega._quantize_l2_acts(l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4)
            mega._native().l2_forward_quant(
                scratch.l2_q, scratch.l2_sf, *l2, routing["counts"], scratch.l2_out, fp4, args.tokens * ranks
            )
            mega._l2_combine(buffer, context, routing, scratch.l2_out, split, args.tokens)
            torch.xpu.synchronize()
            diff = (output.float() - split.float()).norm() / split.float().norm().clamp_min(1e-6)
            ok &= diff.item() < 1e-2
            fused += f" fused_vs_split={diff.item():.3e} bitwise={torch.equal(output, split)}"
        print(
            f"{'PASS' if ok else 'FAIL'} {mma_type} rank={rank} step={step} rel_err={error.item():.3e}{fused}",
            flush=True,
        )
        dist.barrier(group=group)
        if not ok:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mma-type", default="all", choices=("all", "fp8xfp4", "fp4xfp4"))
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, help="num_max_tokens_per_rank of the buffer (default: --tokens)")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--activation-clamp", type=float)
    parser.add_argument("--skip-check", action="store_true", help="skip the reference check; time random inputs")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50, help="timed iterations with --skip-check")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
        fp4 = mma_type == "fp4xfp4"
        buffer = SymmBuffer(
            group,
            args.experts,
            args.max_tokens or args.tokens,
            args.topk,
            args.hidden,
            args.intermediate,
            mma_type=mma_type,
        )
        device = buffer.device
        local = args.experts // ranks
        moe = fp4_fp4_mega_moe if fp4 else fp8_fp4_mega_moe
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
