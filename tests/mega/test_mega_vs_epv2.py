"""Mega MoE vs the EP V2 pipeline: EP V2 dispatch + vLLM ``XpuFusedMoe.apply_experts`` + EP V2 combine.

Both sides use the same experts, quantized activations and routes. Reported per mma type:

1. end-to-end speedup: ``(ep_v2 dispatch + vllm compute + ep_v2 combine) / mega``. The EP V2 stages are timed one by
   one, so the sum has no overlap; mega is the whole ``*_mega_moe`` call.
2. equivalent dispatch + combine bandwidth: this rank's remote traffic (as in test_mega_moe_vllm.py) divided by the
   communication time: ``ep_v2 dispatch + ep_v2 combine`` and ``mega - vllm compute`` (what mega adds over the same
   expert compute).

EP V2 runs expanded (per-expert rows, like mega's local permute / unpermute) without CPU sync, and ``apply_experts``
runs only the expert compute (L1 + activation + quant + L2) on the already-permuted rows so permute/unpermute are not
double-counted. Results are not checked here; test_mega_moe_vllm.py checks mega.

    PYTHONPATH=. torchrun --nproc-per-node 8 tests/mega/test_mega_vs_epv2.py --mma-type fp4xfp4 \
        --num-tokens 128 --hidden 5120 --intermediate-hidden 2304 --num-experts 128 --num-topk 2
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
import test_mega_moe_vllm as vllm_test  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

try:
    import deep_ep_v2_cpp
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

    from deep_symm.ep_v2.buffers.ep import EPBuffer
except ImportError as e:
    print(f"Skipping: failed to import EP V2 / vllm_xpu_kernels ({e})", flush=True)
    sys.exit(0)


def run(args, mma_type, xccl_group, gloo_group):
    from deep_symm.mega import (
        fp4_fp4_mega_moe,
        fp8_fp4_mega_moe,
        SymmBuffer,
        transform_weights_for_mega_moe_l1,
        transform_weights_for_mega_moe_l2,
    )

    rank, ranks = xccl_group.rank(), xccl_group.size()
    device = torch.device("xpu", torch.xpu.current_device())
    fp4 = mma_type == "fp4xfp4"
    torch.manual_seed(rank)
    tokens, hidden, intermediate = args.num_tokens, args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    local = num_experts // ranks
    assert num_experts % ranks == 0 and hidden % 128 == 0 and intermediate % 128 == 0

    mega_buffer = SymmBuffer(xccl_group, num_experts, tokens, num_topk, hidden, intermediate, mma_type=mma_type)
    moe = fp4_fp4_mega_moe if fp4 else fp8_fp4_mega_moe
    w13, w13_sf = vllm_test.quantized_weights(rank * local, local, 2 * intermediate, hidden, 7_000, device)
    w2, w2_sf = vllm_test.quantized_weights(rank * local, local, hidden, intermediate, 9_000, device)
    l1 = transform_weights_for_mega_moe_l1((w13.clone(), w13_sf.clone()), mma_type=mma_type)
    l2 = transform_weights_for_mega_moe_l2((w2.clone(), w2_sf.clone()), mma_type=mma_type)
    if not fp4:
        os.environ[vllm_test.VLLM_W4A8_ENV] = "1"
    try:
        reference = XpuFusedMoe(
            w13=w13.view(torch.float4_e2m1fn_x2),
            w13_scales=w13_sf.view(torch.float8_e8m0fnu),
            w13_bias=None,
            w2=w2.view(torch.float4_e2m1fn_x2),
            w2_scales=w2_sf.view(torch.float8_e8m0fnu),
            w2_bias=None,
            n_experts_per_token=num_topk,
            activation="silu",
            num_experts=local,
            ep_rank=0,
            ep_size=1,
            act_dtype=None if fp4 else torch.float8_e4m3fn,
        )
        if hasattr(reference, "prepack_weights"):
            reference.prepack_weights()
    finally:
        os.environ.pop(vllm_test.VLLM_W4A8_ENV, None)

    ep_buffer = EPBuffer(
        gloo_group,
        num_max_tokens_per_rank=tokens,
        hidden=hidden,
        num_topk=num_topk,
        use_fp8_dispatch=not fp4,
        use_mxfp4_dispatch=fp4,
        allow_hybrid_mode=False,
        explicitly_destroy=True,
    )

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    scores = torch.randn((tokens, num_experts), dtype=torch.float, device=device)
    if args.route_skew or args.hot_rank_bias:
        g = torch.Generator().manual_seed(1234)
        bias = args.route_skew * torch.randn(num_experts, generator=g)
        bias[: num_experts // dist.get_world_size()] += args.hot_rank_bias
        scores = scores + bias.to(device)
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_weights = topk_weights.softmax(dim=-1)
    topk_idx = topk_idx.int()
    if fp4:
        x_q, x_sf = l1_silu_test.per_token_cast_to_fp4(x)
        x_sf = vllm_test.ue8m0_bytes(x_sf)
        ep_x = (x_q.view(torch.float4_e2m1fn_x2), x_sf.view(torch.int32))
    else:
        x_q, x_sf = l1_silu_test.per_token_cast_to_fp8(x)
        x_sf = x_sf.view(torch.uint8)
        ep_x = (x_q, x_sf.view(torch.int32))

    def run_mega():
        mega_buffer.x[:tokens].copy_(x_q.view(mega_buffer.x.dtype))
        mega_buffer.x_sf[:tokens].copy_(x_sf.view(torch.int32))
        mega_buffer.topk_idx[:tokens].copy_(topk_idx)
        mega_buffer.topk_weights[:tokens].copy_(topk_weights)
        y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        moe(y, l1, l2, mega_buffer)
        return y

    dispatch_args = {
        "x": ep_x,
        "topk_idx": topk_idx.to(deep_ep_v2_cpp.topk_idx_t),
        "topk_weights": topk_weights,
        "num_max_tokens_per_rank": tokens,
        "num_experts": num_experts,
        "expert_alignment": 1,
        "do_cpu_sync": False,
        "do_expand": True,
    }
    recv_x, _, recv_topk_weights, handle, _ = ep_buffer.dispatch(**dispatch_args)
    rows = recv_x[0].shape[0]
    combine_input = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    combine_args = {"x": combine_input, "topk_weights": recv_topk_weights, "handle": handle}

    def run_vllm_compute():
        reference.apply_experts(
            output=combine_input,
            remapped_hidden_states=recv_x[0],
            rows_per_expert=handle.num_unaligned_recv_tokens_per_expert,
            num_tokens=ranks * tokens,
            a1q_scale=recv_x[1].view(torch.float8_e8m0fnu),
        )

    run_vllm_compute()
    torch.xpu.synchronize()

    def run_ep_dispatch():
        ep_buffer.dispatch(**dispatch_args)

    def run_ep_combine():
        ep_buffer.combine(**combine_args)

    warmup, iters = args.num_warmup_iters, args.num_bench_iters
    t_mega = vllm_test.bench(run_mega, xccl_group, warmup, iters)
    t_compute = vllm_test.bench(run_vllm_compute, xccl_group, warmup, iters)
    t_dispatch = vllm_test.bench(run_ep_dispatch, xccl_group, warmup, iters)
    t_combine = vllm_test.bench(run_ep_combine, xccl_group, warmup, iters)

    dest = torch.where(topk_idx >= 0, topk_idx // local, rank).long()
    hit = torch.zeros((tokens, ranks), dtype=torch.bool, device=device)
    hit.scatter_(1, dest, True)
    hit[:, rank] = False
    pairs = int(hit.sum())
    token_bytes = x_q[0].numel() * x_q.element_size() + x_sf[0].numel() * x_sf.element_size()
    ep_token_bytes = ep_x[0][0].numel() * ep_x[0].element_size() + ep_x[1][0].numel() * ep_x[1].element_size()
    stats = torch.tensor(
        [
            t_mega,
            t_compute,
            t_dispatch,
            t_combine,
            pairs * (token_bytes + hidden * 2),
            pairs * (ep_token_bytes + hidden * 2),
        ],
        dtype=torch.float64,
        device=device,
    )
    all_stats = torch.empty((ranks, 6), dtype=torch.float64, device=device)
    dist.all_gather_into_tensor(all_stats, stats, group=xccl_group)
    if rank == 0:
        mega, compute, dispatch, combine = (all_stats[:, i].max().item() for i in range(4))
        mega_mb, ep_mb = all_stats[:, 4].mean().item() / 1e6, all_stats[:, 5].mean().item() / 1e6
        ep_comm, mega_comm = dispatch + combine, mega - compute
        ep_e2e = ep_comm + compute

        def bw(mb, t):
            return f"{mb * 1e3 / t:.1f} GB/s" if t > 0 else "n/a"

        print(
            f"[VS_EPV2] {mma_type} ranks={ranks} tokens={tokens} hidden={hidden} experts={num_topk}/{num_experts} "
            f"(slowest rank, us)\n"
            f"  mega e2e {mega:.1f} | ep_v2 e2e {ep_e2e:.1f} (dispatch {dispatch:.1f} + vllm compute {compute:.1f} "
            f"+ combine {combine:.1f}) | e2e speedup {ep_e2e / mega:.2f}x\n"
            f"  ep_v2 ({mma_type}) {ep_mb:.2f} MB/rank, dispatch+combine {ep_comm:.1f} us = {bw(ep_mb, ep_comm)} | "
            f"mega ({mma_type}) {mega_mb:.2f} MB/rank, e2e - vllm compute {mega_comm:.1f} us = {bw(mega_mb, mega_comm)}",
            flush=True,
        )
    dist.barrier(group=xccl_group)
    ep_buffer.destroy()
    mega_buffer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-tokens", type=int, default=128, help="tokens per rank (also the buffer capacity)")
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate-hidden", type=int, default=2304)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--num-topk", type=int, default=2)
    parser.add_argument("--mma-type", default="fp4xfp4", choices=("all", "fp8xfp4", "fp4xfp4"))
    parser.add_argument("--route-skew", type=float, default=0.0, help="stddev of a per-expert routing score bias")
    parser.add_argument("--hot-rank-bias", type=float, default=0.0, help="score bias added to all experts of rank 0")
    parser.add_argument("--num-warmup-iters", type=int, default=10)
    parser.add_argument("--num-bench-iters", type=int, default=50)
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
