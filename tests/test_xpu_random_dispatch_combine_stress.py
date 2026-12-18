#!/usr/bin/env python
"""
XPU random-routing dispatch/combine stress test.

This is similar to test_xpu_combine_stress.py, but the routing is not the
hand-balanced pattern. Each rank first builds random top-k expert assignments,
then measures the real three-stage DeepEP HT path:

  1. buffer.get_dispatch_layout(topk_idx, num_experts)
  2. buffer.dispatch(... layout tensors ...)
  3. buffer.combine(... handle ...)

The default random routing uses unique experts per token, matching real top-k
semantics. Use --allow-duplicate-experts for independent random draws.
"""

import argparse
import os
import sys
import time
from contextlib import suppress

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist

DTYPE_MAP = {
    "int32": torch.int32,
    "bfloat16": torch.bfloat16,
}


def init_dist_torchrun():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.xpu.set_device(local_rank)
    device = f"xpu:{local_rank}"

    dist.init_process_group(backend="xccl")
    group = dist.new_group(list(range(world_size)))
    return rank, world_size, group, device


def build_random_routing(num_tokens, num_topk, num_experts, rank, device, seed, allow_duplicate_experts):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + rank)

    if allow_duplicate_experts:
        topk_idx = torch.randint(
            low=0,
            high=num_experts,
            size=(num_tokens, num_topk),
            generator=generator,
            dtype=torch.int64,
            device=device,
        )
    else:
        scores = torch.rand(
            (num_tokens, num_experts),
            generator=generator,
            dtype=torch.float32,
            device=device,
        )
        topk_idx = torch.topk(scores, k=num_topk, dim=1).indices.to(torch.int64)

    topk_weights = torch.ones((num_tokens, num_topk), dtype=torch.float32, device=device)
    return topk_idx.contiguous(), topk_weights


def build_input_tensor(num_tokens, hidden, rank, device, dtype, rank_stride):
    if dtype == torch.int32:
        assert num_tokens < rank_stride, f"num_tokens must be < rank_stride, got {num_tokens} >= {rank_stride}"
        values = rank * rank_stride + torch.arange(num_tokens, dtype=dtype, device=device)
    else:
        values = ((torch.arange(num_tokens, device=device) % 32) + 1).to(dtype)
    return values.unsqueeze(1).expand(num_tokens, hidden).contiguous()


def summarize_random_layout(topk_idx, num_experts, num_ranks):
    experts_per_rank = num_experts // num_ranks
    rank_idx = torch.div(topk_idx, experts_per_rank, rounding_mode="floor")
    is_token_in_rank = torch.zeros((topk_idx.size(0), num_ranks), dtype=torch.bool, device=topk_idx.device)
    is_token_in_rank.scatter_(1, rank_idx.clamp(0, num_ranks - 1), True)
    tokens_per_rank = is_token_in_rank.sum(dim=0).to(torch.int64).cpu().tolist()
    copies_per_token = is_token_in_rank.sum(dim=1).to(torch.int64)
    return tokens_per_rank, copies_per_token.float().mean().item(), copies_per_token.max().item()


def print_communication_matrix(tokens_per_rank, rank, num_ranks, group, device, hidden, dtype):
    local_counts = torch.tensor(tokens_per_rank, dtype=torch.int32, device=device)
    gathered_counts = [torch.empty_like(local_counts) for _ in range(num_ranks)]
    dist.all_gather(gathered_counts, local_counts, group=group)

    if rank != 0:
        return

    matrix = torch.stack(gathered_counts).cpu().tolist()
    per_token_bytes = hidden * torch.empty((), dtype=dtype).element_size()
    print("\n[comm] token send matrix, rows=source rank, cols=destination rank", flush=True)
    print(f"[comm] one token payload = hidden({hidden}) * element_size = {per_token_bytes} bytes", flush=True)
    for src_rank, counts in enumerate(matrix):
        row_total = sum(counts)
        row_text = ", ".join(f"to_rank{dst_rank}={count}" for dst_rank, count in enumerate(counts))
        row_mib = row_total * per_token_bytes / 1024 / 1024
        print(f"[comm] rank{src_rank}: {row_text}; total={row_total} tokens ({row_mib:.2f} MiB)", flush=True)

    recv_totals = [sum(matrix[src_rank][dst_rank] for src_rank in range(num_ranks)) for dst_rank in range(num_ranks)]
    total_tokens = sum(recv_totals)
    total_mib = total_tokens * per_token_bytes / 1024 / 1024
    recv_text = ", ".join(f"rank{dst_rank}={count}" for dst_rank, count in enumerate(recv_totals))
    print(
        f"[comm] recv totals by destination: {recv_text}; all={total_tokens} tokens ({total_mib:.2f} MiB)\n", flush=True
    )

    def _fmt_row(vals):
        width = max((len(str(v)) for v in vals), default=1)
        return "[ " + ", ".join(f"{v:>{width}}" for v in vals) + " ]"

    dispatch_tokens = [[matrix[i][j] if i != j else 0 for j in range(num_ranks)] for i in range(num_ranks)]
    combine_tokens = [[dispatch_tokens[j][i] for j in range(num_ranks)] for i in range(num_ranks)]
    roundtrip_tokens = [
        [dispatch_tokens[i][j] + combine_tokens[i][j] for j in range(num_ranks)] for i in range(num_ranks)
    ]

    def _print_matrix(title, mat, include_bytes=False):
        print(f"[matrix] {title} (rows=src rank, cols=dst rank, tokens, diagonal=0):", flush=True)
        for i, row in enumerate(mat):
            print(f"[matrix]   row{i}: {_fmt_row(row)}", flush=True)
        total_tok = sum(sum(r) for r in mat)
        byte_text = ""
        if include_bytes:
            total_b = total_tok * per_token_bytes
            byte_text = f" ({total_b} bytes, {total_b / 1024 / 1024:.2f} MiB)"
        print(f"[matrix]   total={total_tok} tokens{byte_text}\n", flush=True)

    _print_matrix("dispatch tokens M[i][j] = tokens rank i -> rank j", dispatch_tokens, include_bytes=True)
    _print_matrix("combine  tokens M[i][j] = tokens rank i -> rank j (= dispatch^T)", combine_tokens)
    _print_matrix("round-trip tokens M[i][j] = dispatch + combine", roundtrip_tokens)
    return matrix


def verify_combine(
    combined_x, is_token_in_rank, rank, num_tokens, hidden, dtype, rank_stride, verbose=False, max_errors=20
):
    errors = []
    if combined_x.shape[0] != num_tokens:
        return [f"Shape mismatch: expected {num_tokens} tokens, got {combined_x.shape[0]}"]

    num_copies = is_token_in_rank.sum(dim=1)
    for token_idx in range(num_tokens):
        num_copies_for_token = num_copies[token_idx].item()
        if dtype == torch.int32:
            original_val = rank * rank_stride + token_idx
            expected_val = original_val * num_copies_for_token
            tol = 0
        else:
            original_val = float(token_idx % 32 + 1)
            expected_val = original_val * num_copies_for_token
            tol = 1e-2

        actual_val = combined_x[token_idx, 0].item()
        if abs(actual_val - expected_val) > tol:
            errors.append(
                f"Token {token_idx}: expected {expected_val} (={original_val}*{num_copies_for_token}), got {actual_val}"
            )
        else:
            row = combined_x[token_idx, :].float()
            mismatch = (row - expected_val).abs() > tol
            if mismatch.any().item():
                errors.append(
                    f"Token {token_idx}: {mismatch.sum().item()}/{hidden} elements differ (expected {expected_val})"
                )

        if verbose and token_idx < 3:
            print(
                f"  [rank {rank}] token {token_idx}: val={actual_val} "
                f"(original={original_val} * {num_copies_for_token} copies)",
                flush=True,
            )

        if len(errors) >= max_errors:
            break

    return errors


def run_iteration(args, dtype, buffer, topk_idx, topk_weights, rank, device):
    import deep_symm.moe_ep as deep_ep

    config = deep_ep.Config(args.num_sms, args.send_tokens, args.recv_tokens)
    x = build_input_tensor(args.num_tokens, args.hidden, rank, device, dtype, args.rank_stride)

    round_trip = getattr(args, "measure_mode", "stages") == "round-trip"

    torch.xpu.synchronize()
    t0 = time.perf_counter()
    num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, layout_event = (
        buffer.get_dispatch_layout(
            topk_idx=topk_idx,
            num_experts=args.num_experts,
            async_finish=False,
        )
    )
    if not round_trip:
        torch.xpu.synchronize()
    t1 = time.perf_counter()

    recv_x, recv_topk_idx, recv_topk_weights, recv_expert_list, handle, event = buffer.dispatch(
        x=x,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
        is_token_in_rank=is_token_in_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        config=config,
    )
    if not round_trip:
        torch.xpu.synchronize()
    t2 = time.perf_counter()

    combine_x = recv_x
    combined_x, combined_topk_weights, combine_event = buffer.combine(
        x=combine_x,
        handle=handle,
        topk_weights=recv_topk_weights,
        config=config,
    )
    torch.xpu.synchronize()
    t3 = time.perf_counter()

    layout_ms = (t1 - t0) * 1000
    dispatch_ms = (t2 - t1) * 1000
    combine_ms = (t3 - t2) * 1000
    dispatch_token_bytes = x.size(1) * x.element_size()
    combine_token_bytes = combine_x.size(1) * combine_x.element_size()
    return combined_x, is_token_in_rank, layout_ms, dispatch_ms, combine_ms, dispatch_token_bytes, combine_token_bytes


def summarize_times(name, times):
    return f"{name}: avg={sum(times) / len(times):.3f}ms min={min(times):.3f}ms max={max(times):.3f}ms"


def print_bandwidth_summary(matrix, rank_times, num_tokens, dispatch_token_bytes, combine_token_bytes, measure_mode):
    num_ranks = len(matrix)
    alg_bytes_per_rank = num_tokens * (dispatch_token_bytes + combine_token_bytes)
    bus_bytes_per_rank = [
        sum(
            matrix[src][dst] * dispatch_token_bytes + matrix[dst][src] * combine_token_bytes
            for dst in range(num_ranks)
            if dst != src
        )
        for src in range(num_ranks)
    ]
    print(
        f"\n[bw] round-trip (layout + dispatch + combine), measure_mode={measure_mode}, GB/s=1e9 bytes/s\n"
        f"[bw] dispatch_token_bytes={dispatch_token_bytes} combine_token_bytes={combine_token_bytes} "
        "(from each stage's input tensor)\n"
        "[bw] alg_bytes/rank = num_tokens * (dispatch_token_bytes + combine_token_bytes)\n"
        "[bw] bus_bytes/rank = off-diagonal dispatch sends * dispatch_token_bytes "
        "+ combine sends (dispatch transpose) * combine_token_bytes; "
        "excludes local copies, metadata and protocol overhead\n"
        "[bw] @avg = bytes / mean(time); @min = bytes / min(time)\n"
        "[bw] system bytes = sum of all ranks' bytes; "
        "system time = max rank time per iteration, then mean/min",
        flush=True,
    )

    def print_row(label, alg_bytes, bus_bytes, times):
        avg_ms = sum(times) / len(times)
        min_ms = min(times)
        print(
            f"[bw] {label}: alg_bytes={alg_bytes} bus_bytes={bus_bytes}; "
            f"round_trip_avg={avg_ms:.3f}ms round_trip_min={min_ms:.3f}ms; "
            f"alg_bw@avg={alg_bytes / avg_ms / 1e6:.3f}GB/s "
            f"alg_bw@min={alg_bytes / min_ms / 1e6:.3f}GB/s; "
            f"bus_bw@avg={bus_bytes / avg_ms / 1e6:.3f}GB/s "
            f"bus_bw@min={bus_bytes / min_ms / 1e6:.3f}GB/s",
            flush=True,
        )

    for rank, times in enumerate(rank_times):
        print_row(f"rank {rank}", alg_bytes_per_rank, bus_bytes_per_rank[rank], times)
    collective_times = [max(times) for times in zip(*rank_times)]
    print_row("system", alg_bytes_per_rank * num_ranks, sum(bus_bytes_per_rank), collective_times)


def main():
    parser = argparse.ArgumentParser(description="Random routing get-layout/dispatch/combine stress test")
    parser.add_argument("--num-tokens", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--num-topk", type=int, default=2)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--num-sms", type=int, default=4)
    parser.add_argument("--send-tokens", type=int, default=256, help="Max PCIe chunked send tokens in DeepEP Config")
    parser.add_argument(
        "--recv-tokens", type=int, default=512, help="Max PCIe chunked receive-buffer tokens in DeepEP Config"
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--allow-duplicate-experts",
        action="store_true",
        help="Draw each top-k expert independently instead of unique top-k experts",
    )
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--max-errors", type=int, default=20)
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="int32")
    parser.add_argument(
        "--rank-stride", type=int, default=100000, help="Per-rank INT32 value stride; keep reduced values below 2^24"
    )
    parser.add_argument("--mode", choices=["verify", "perf"], default="verify")
    parser.add_argument("--pcie-bytes", type=int, default=int(1e9), help="num_pcie_bytes for deep_ep.Buffer")
    parser.add_argument("--enable-shrink", action="store_true", help="Enable shrink mode in deep_ep.Buffer")
    parser.add_argument("--low-latency-mode", action="store_true", help="Enable low-latency mode in deep_ep.Buffer")
    parser.add_argument(
        "--measure-mode",
        choices=["stages", "round-trip"],
        default="stages",
        help="stages: time each stage with inner syncs; round-trip: one sync at start and end only",
    )
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if args.dtype == "bfloat16" and args.mode == "verify":
        parser.error("bfloat16 does not support verify mode; use --mode perf")
    if args.num_topk > args.num_experts and not args.allow_duplicate_experts:
        parser.error("--num-topk cannot exceed --num-experts without --allow-duplicate-experts")

    import deep_symm.moe_ep as deep_ep

    dtype = DTYPE_MAP[args.dtype]
    rank, num_ranks, group, device = init_dist_torchrun()

    assert args.num_experts % num_ranks == 0

    topk_idx, topk_weights = build_random_routing(
        args.num_tokens,
        args.num_topk,
        args.num_experts,
        rank,
        device,
        args.seed,
        args.allow_duplicate_experts,
    )
    tokens_per_rank, avg_copies, max_copies = summarize_random_layout(topk_idx, args.num_experts, num_ranks)

    if rank == 0:
        print(f"[init] {num_ranks} ranks, device={device}", flush=True)
        print(
            f"[config] num_tokens={args.num_tokens}, hidden={args.hidden}, "
            f"num_topk={args.num_topk}, num_experts={args.num_experts}, "
            f"num_sms={args.num_sms}, repeat={args.repeat}, warmup={args.warmup}, "
            f"send_tokens={args.send_tokens}, recv_tokens={args.recv_tokens}, "
            f"dtype={args.dtype}, mode={args.mode}, seed={args.seed}, "
            f"allow_duplicate_experts={args.allow_duplicate_experts}, "
            f"pcie_bytes={args.pcie_bytes}, enable_shrink={args.enable_shrink}, "
            f"low_latency_mode={args.low_latency_mode}",
            flush=True,
        )
    print(
        f"[rank {rank}] random layout preview: tokens_per_rank={tokens_per_rank} "
        f"avg_unique_ranks_per_token={avg_copies:.3f} max_unique_ranks_per_token={max_copies}",
        flush=True,
    )
    communication_matrix = print_communication_matrix(
        tokens_per_rank,
        rank,
        num_ranks,
        group,
        device,
        args.hidden,
        dtype,
    )

    buffer = deep_ep.Buffer(
        group,
        num_pcie_bytes=args.pcie_bytes,
        num_rdma_bytes=0,
        low_latency_mode=args.low_latency_mode,
        enable_shrink=args.enable_shrink,
    )

    if args.warmup > 0:
        if rank == 0:
            print(f"\n[warmup] {args.warmup} iterations...", flush=True)
        for _ in range(args.warmup):
            run_iteration(args, dtype, buffer, topk_idx, topk_weights, rank, device)
        if rank == 0:
            print("[warmup] done", flush=True)

    layout_times = []
    dispatch_times = []
    combine_times = []
    all_passed_local = True
    total_errors = 0

    for iteration in range(args.repeat):
        (
            combined_x,
            is_token_in_rank,
            layout_ms,
            dispatch_ms,
            combine_ms,
            dispatch_token_bytes,
            combine_token_bytes,
        ) = run_iteration(args, dtype, buffer, topk_idx, topk_weights, rank, device)
        layout_times.append(layout_ms)
        dispatch_times.append(dispatch_ms)
        combine_times.append(combine_ms)

        if args.mode == "verify":
            errors = verify_combine(
                combined_x,
                is_token_in_rank,
                rank,
                args.num_tokens,
                args.hidden,
                dtype,
                args.rank_stride,
                verbose=(iteration == 0 and rank == 0),
                max_errors=args.max_errors,
            )
            if errors:
                all_passed_local = False
                total_errors += len(errors)
                for error in errors[: args.max_errors]:
                    print(f"[rank {rank}] iter {iteration} ERROR: {error}", flush=True)
            else:
                pass
                # print(f'[rank {rank}] iter {iteration} OK '
                #      f'(layout={layout_ms:.3f}ms dispatch={dispatch_ms:.3f}ms '
                #      f'combine={combine_ms:.3f}ms)', flush=True)
        else:
            print(
                f"[rank {rank}] iter {iteration} layout={layout_ms:.3f}ms "
                f"dispatch={dispatch_ms:.3f}ms combine={combine_ms:.3f}ms",
                flush=True,
            )

    torch.xpu.synchronize()
    dist.barrier(group=group)

    round_trip_times = [
        layout + dispatch + combine for layout, dispatch, combine in zip(layout_times, dispatch_times, combine_times)
    ]
    print(
        f"[rank {rank}] summary: "
        f"{summarize_times('layout', layout_times)}; "
        f"{summarize_times('dispatch', dispatch_times)}; "
        f"{summarize_times('combine', combine_times)}; "
        f"{summarize_times('round_trip', round_trip_times)}; "
        f"errors={total_errors}",
        flush=True,
    )

    if args.mode == "verify":
        passed_tensor = torch.tensor([int(all_passed_local)], dtype=torch.int32, device=device)
        dist.all_reduce(passed_tensor, op=dist.ReduceOp.MIN)
        all_passed = bool(passed_tensor.item())
        if rank == 0:
            print("\n========== ALL PASSED ==========" if all_passed else "\n========== FAILED ==========", flush=True)
    else:
        all_passed = True

    local_times = torch.tensor(round_trip_times, dtype=torch.float32, device=device)
    gathered_times = [torch.empty_like(local_times) for _ in range(num_ranks)]
    dist.all_gather(gathered_times, local_times, group=group)
    if rank == 0:
        print_bandwidth_summary(
            communication_matrix,
            [times.cpu().tolist() for times in gathered_times],
            args.num_tokens,
            dispatch_token_bytes,
            combine_token_bytes,
            args.measure_mode,
        )

    with suppress(Exception):
        dist.destroy_process_group()

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
