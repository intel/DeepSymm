"""Multirank correctness and benchmark for Mega fused L2 + unpermute + combine vs EP V2 combine.

Compares:
1. ``mega l2``: standalone quantized L2 grouped GEMM (``l2_forward_quant``).
2. ``mega combine``: standalone Mega LL combine (``_l2_combine``).
3. ``mega l2 + combine (two kernels)``: ``l2_forward_quant`` followed by ``_l2_combine``.
4. ``mega fused l2 + combine``: fused L2 + local unpermute + push + combine (``_fused_l2_combine``).
5. ``ep_v2 combine``: EP V2 expanded combine (``EPBuffer.combine``).
6. ``l2 + ep_v2 combine (two kernels)``: ``l2_forward_quant`` followed by ``EPBuffer.combine``.

Example::

    ZE_AFFINITY_MASK=0,1,2,3 torchrun --nproc-per-node 4 tests/mega/test_mega_l2_combine.py \
        --mma-type fp4xfp4 --tokens 2048 --hidden 5120 --intermediate 2304 --experts 384 --topk 6 --skip-check
"""

import argparse
import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(TESTS_DIR / "mega"))

import _bootstrap  # noqa: F401,E402
import test_mega_dispatch_l1_silu as l1_silu_test  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def random_quantized_weights(local, n, k, device):
    weight = torch.randint(0, 256, (local, n, k // 2), dtype=torch.uint8, device=device)
    scale = torch.randint(120, 128, (local, n, k // 32), dtype=torch.uint8, device=device)
    return weight, scale


def bench_stage(fn, group, device, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    dist.barrier(group=group)
    start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.xpu.synchronize()
    return start.elapsed_time(end) * 1e3 / iters


def run(args, mma_type, xccl_group, gloo_group):
    from deep_symm import mega
    from deep_symm.mega import SymmBuffer, transform_weights_for_mega_moe_l2

    rank, ranks = xccl_group.rank(), xccl_group.size()
    fp4 = mma_type == "fp4xfp4"
    tokens, hidden, intermediate = args.tokens, args.hidden, args.intermediate
    experts, topk = args.experts, args.topk
    local = experts // ranks
    assert experts % ranks == 0 and hidden % 512 == 0 and intermediate % 64 == 0

    buffer = SymmBuffer(xccl_group, experts, tokens, topk, hidden, intermediate, mma_type=mma_type)
    device = buffer.device
    context = buffer._moe
    scratch = mega._l2_scratch(buffer)
    native = mega._native()
    routing = mega._alloc_routing(buffer, tokens)

    torch.manual_seed(100 + rank)
    l2 = transform_weights_for_mega_moe_l2(
        random_quantized_weights(local, hidden, intermediate, device), mma_type=mma_type
    )
    routes = torch.randn((tokens, experts), device=device).topk(topk, dim=-1).indices.int()
    weights = torch.rand((tokens, topk), device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    buffer.topk_idx[:tokens].copy_(routes)
    buffer.topk_weights[:tokens].copy_(weights)
    mega._route(buffer, routing)

    rows = int(routing["counts"].sum())
    l1_acts = torch.randn((mega._row_capacity(buffer), intermediate), dtype=torch.bfloat16, device=device) * 0.5
    mega._quantize_l2_acts(l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4)

    out_fused = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_split = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    torch.xpu.synchronize()
    dist.barrier(group=xccl_group)

    def run_l2():
        native.l2_forward_quant(
            scratch.l2_q, scratch.l2_sf, *l2, routing["counts"], scratch.l2_out, fp4, tokens * ranks
        )

    def run_mega_combine():
        mega._l2_combine(buffer, context, routing, scratch.l2_out, out_split, tokens)

    def run_mega_l2_then_combine():
        run_l2()
        run_mega_combine()

    def run_fused_l2_combine():
        mega._fused_l2_combine(buffer, context, routing, scratch, l2, out_fused, tokens)

    # Correctness check: fused L2 + combine must match split L2 + mega combine.
    run_mega_l2_then_combine()
    run_fused_l2_combine()
    torch.xpu.synchronize()
    dist.barrier(group=xccl_group)
    finite_ok = bool(torch.isfinite(out_fused.float()).all())
    if not args.skip_check:
        diff = (out_fused.float() - out_split.float()).norm() / out_split.float().norm().clamp_min(1e-6)
        ok = finite_ok and diff.item() < 1e-2
        print(
            f"{'PASS' if ok else 'FAIL'} {mma_type} rank={rank} rows={rows} "
            f"fused_vs_split={diff.item():.3e} bitwise={torch.equal(out_fused, out_split)} finite={finite_ok}",
            flush=True,
        )
        dist.barrier(group=xccl_group)
        if not ok:
            buffer.destroy()
            raise SystemExit(1)

    # Optional EP V2 combine setup on the same routes/weights.
    ep_buffer = None
    ep_benchmarks = []
    try:
        import deep_ep_v2_cpp

        from deep_symm.ep_v2.buffers.ep import EPBuffer

        ep_buffer = EPBuffer(
            gloo_group,
            num_max_tokens_per_rank=tokens,
            hidden=hidden,
            num_topk=topk,
            use_fp8_dispatch=not fp4,
            use_mxfp4_dispatch=fp4,
            allow_hybrid_mode=False,
            explicitly_destroy=True,
        )
        x_dummy = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
        if fp4:
            xq, xsf = l1_silu_test.per_token_cast_to_fp4(x_dummy)
            xsf = (xsf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)
            ep_x = (xq.view(torch.float4_e2m1fn_x2), xsf)
        else:
            xq, xsf = l1_silu_test.per_token_cast_to_fp8(x_dummy)
            ep_x = (xq, xsf.view(torch.int32))
        recv_x, _, recv_topk_weights, handle, _ = ep_buffer.dispatch(
            x=ep_x,
            topk_idx=routes.to(deep_ep_v2_cpp.topk_idx_t),
            topk_weights=weights,
            num_max_tokens_per_rank=tokens,
            num_experts=experts,
            expert_alignment=1,
            do_cpu_sync=False,
            do_expand=True,
        )
        ep_rows = recv_x[0].shape[0]
        ep_combine_in = scratch.l2_out[:ep_rows].contiguous()
        combine_args = {"x": ep_combine_in, "topk_weights": recv_topk_weights, "handle": handle}
        ep_out, _, _ = ep_buffer.combine(**combine_args)
        torch.xpu.synchronize()
        assert torch.isfinite(ep_out.float()).all(), f"rank {rank}: ep_v2 combine produced non-finite values"

        def run_ep_combine():
            ep_buffer.combine(**combine_args)

        def run_l2_then_ep_combine():
            run_l2()
            ep_buffer.combine(**combine_args)

        ep_benchmarks = [
            ("ep_v2 combine", run_ep_combine),
            ("l2 + ep_v2 combine (two kernels)", run_l2_then_ep_combine),
        ]
    except ImportError as e:
        if rank == 0:
            print(f"Skipping EP V2 comparison ({e})", flush=True)

    benchmarks = [
        ("mega l2", run_l2),
        ("mega combine", run_mega_combine),
        ("mega l2 + combine (two kernels)", run_mega_l2_then_combine),
        ("mega fused l2 + combine", run_fused_l2_combine),
        *ep_benchmarks,
    ]
    timings = [bench_stage(fn, xccl_group, device, args.warmup, args.iters) for _, fn in benchmarks]

    pushed = (routing["slot_hits"][: ranks * tokens] > 0).view(ranks, tokens)
    combine_bytes = float((pushed.sum() - pushed[rank].sum()).item() * hidden * 2)
    local_vec = torch.tensor([*timings, combine_bytes], dtype=torch.float64, device=device)
    all_vecs = [torch.empty_like(local_vec) for _ in range(ranks)]
    dist.all_gather(all_vecs, local_vec, group=xccl_group)
    values = torch.stack(all_vecs).cpu().tolist()

    if rank == 0:
        headers = ["Operation", *[f"Rank {r}" for r in range(ranks)], "Mean", "Max"]
        rows_tbl = []
        for idx, (label, _) in enumerate(benchmarks):
            per_rank = [v[idx] for v in values]
            rows_tbl.append(
                [
                    label,
                    *[f"{t:.1f}" for t in per_rank],
                    f"{sum(per_rank) / ranks:.1f}",
                    f"{max(per_rank):.1f}",
                ]
            )
        print(
            f"\n[L2_COMBINE] {mma_type} ranks={ranks} tokens={tokens} hidden={hidden} "
            f"intermediate={intermediate} experts={experts} topk={topk} finite={finite_ok} "
            f"(warmup={args.warmup}, iters={args.iters}, us)",
            flush=True,
        )
        print(l1_silu_test.format_table(headers, rows_tbl), flush=True)

        idx_map = {label: i for i, (label, _) in enumerate(benchmarks)}
        avg_mb = sum(v[-1] for v in values) / ranks / 1e6
        l2_max = max(v[idx_map["mega l2"]] for v in values)
        fused_max = max(v[idx_map["mega fused l2 + combine"]] for v in values)
        mega_resid = fused_max - l2_max
        mega_bw = f"{avg_mb * 1e3 / mega_resid:.2f} GB/s" if mega_resid > 0 else "N/A"
        summary = f"  remote combine {avg_mb:.3f} MB/rank | mega fused residual {mega_resid:.1f} us ({mega_bw})"
        if "ep_v2 combine" in idx_map:
            ep_comb_max = max(v[idx_map["ep_v2 combine"]] for v in values)
            ep_two_max = max(v[idx_map["l2 + ep_v2 combine (two kernels)"]] for v in values)
            ep_bw = f"{avg_mb * 1e3 / ep_comb_max:.2f} GB/s" if ep_comb_max > 0 else "N/A"
            summary += (
                f" | ep_v2 combine {ep_comb_max:.1f} us ({ep_bw})"
                f" | speedup vs (l2 + ep_v2 combine): {ep_two_max / fused_max:.2f}x"
            )
        print(summary, flush=True)

    dist.barrier(group=xccl_group)
    if ep_buffer is not None:
        ep_buffer.destroy()
    buffer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mma-type", default="fp4xfp4", choices=("all", "fp8xfp4", "fp4xfp4"))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=2304)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-check", action="store_true", help="Skip split-vs-fused numerical comparison")
    args = parser.parse_args()

    torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("xccl")
    xccl_group = dist.group.WORLD
    gloo_group = dist.new_group(backend="gloo")
    for mma_type in ("fp8xfp4", "fp4xfp4") if args.mma_type == "all" else (args.mma_type,):
        run(args, mma_type, xccl_group, gloo_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
