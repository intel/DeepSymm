"""fp8_fp4_mega_moe / fp4_fp4_mega_moe against the vLLM XPU fused MoE (``XpuFusedMoe``).

Modeled on DeepGEMM's tests/test_mega_moe.py. The reference runs the same EP layout through vLLM: every rank
holds the same experts as the mega kernel, the quantized activations (the same bits handed to the mega kernel)
and routes are all-gathered, ``XpuFusedMoe.apply`` (``ep_rank`` / ``ep_size``) computes this rank's partial
sums for every source token, and a reduce-scatter returns each rank's output. Dispatch and combine are not
tested on their own; only the end-to-end output of the mega call is compared.

Benchmark: ``mega_us`` is the whole mega MoE call (dispatch + GEMMs + combine); ``vllm_us`` is only
``XpuFusedMoe.apply`` over the gathered (unpadded) tokens, i.e. the same expert compute without communication.
``overhead_us = mega_us - vllm_us`` is the extra cost of communication, and ``bus_bw`` divides this rank's
remote traffic by it: dispatch sends each token's FP8/FP4 row + UE8M0 scales once per remote destination rank,
and combine returns one BF16 hidden row per such (token, rank) pair. The summary uses the slowest rank's
times and the mean per-rank traffic.

    ZE_AFFINITY_MASK=0,1,2,3 torchrun --nproc-per-node 4 tests/mega/test_mega_moe_vllm.py \
        --num-max-tokens-per-rank 1024 --hidden 5120 --intermediate-hidden 2304 --num-experts 384 --num-topk 6
"""

import argparse
import os
import random
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS_DIR))

import _bootstrap  # noqa: F401,E402
import test_mega_dispatch_l1_silu as l1_silu_test  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

try:
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
except ImportError as e:
    print(f"Skipping: failed to import vllm_xpu_kernels ({e})", flush=True)
    sys.exit(0)

# vLLM picks W4A8 (mxfp8 activations x mxfp4 weights) only through this env var, read when XpuFusedMoe is built.
VLLM_W4A8_ENV = "VLLM_XPU_FUSED_MOE_USE_MXFP4_FP8"


def dist_print(*values, once=False):
    if not once or dist.get_rank() == 0:
        print(*values, flush=True)


def calc_diff(x, y):
    """DeepGEMM's similarity metric: 1 - cosine-like similarity, 0 when equal."""
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    return 0.0 if denominator == 0 else (1 - 2 * (x * y).sum() / denominator).item()


def ue8m0_bytes(sf):
    """fp32 power-of-two scales -> their UE8M0 exponent bytes."""
    return (sf.view(torch.int32) >> 23).to(torch.uint8)


def quantized_weights(begin, experts, n, k, seed, device):
    """Experts [begin, begin + experts) of per-expert seeded bf16 [N, K] weights
    -> (packed e2m1 int8 [experts, N, K/2], UE8M0 bytes [experts, N, K/32]).

    Each expert depends only on its global id, so ranks generate just their own slice.
    """
    packed = torch.empty((experts, n, k // 2), dtype=torch.int8, device=device)
    sf = torch.empty((experts, n, k // 32), dtype=torch.uint8, device=device)
    for i in range(experts):
        generator = torch.Generator(device=device).manual_seed(seed + begin + i)
        w = (torch.randn((n, k), generator=generator, device=device) / k**0.5).bfloat16()
        q, s = l1_silu_test.per_token_cast_to_fp4(w)
        packed[i], sf[i] = q, ue8m0_bytes(s)
    return packed, sf


def bench(fn, group, warmup, iters):
    """Mean wall time (us) of fn over iters, after warmup; ranks start each timed loop together."""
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


def test(args, mma_type, group):
    from deep_symm.mega import (
        fp4_fp4_mega_moe,
        fp8_fp4_mega_moe,
        SymmBuffer,
        transform_weights_for_mega_moe_l1,
        transform_weights_for_mega_moe_l2,
    )

    rank, ranks = group.rank(), group.size()
    device = torch.device("xpu", torch.xpu.current_device())
    fp4 = mma_type == "fp4xfp4"
    torch.manual_seed(rank)
    random.seed(rank)

    num_max_tokens = args.num_max_tokens_per_rank
    hidden, intermediate = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    local = num_experts // ranks
    assert num_experts % ranks == 0 and hidden % 128 == 0 and intermediate % 128 == 0

    buffer = SymmBuffer(group, num_experts, num_max_tokens, num_topk, hidden, intermediate, mma_type=mma_type)
    moe = fp4_fp4_mega_moe if fp4 else fp8_fp4_mega_moe

    # Both sides hold this rank's experts [rank * local, (rank + 1) * local), like vLLM's default expert_map.
    w13, w13_sf = quantized_weights(rank * local, local, 2 * intermediate, hidden, 7_000, device)
    w2, w2_sf = quantized_weights(rank * local, local, hidden, intermediate, 9_000, device)
    # vLLM's dtypes go in directly: float4_e2m1fn_x2 weights and float8_e8m0fnu scales
    l1 = transform_weights_for_mega_moe_l1(
        (w13.view(torch.float4_e2m1fn_x2).clone(), w13_sf.view(torch.float8_e8m0fnu).clone()), mma_type=mma_type
    )
    l2 = transform_weights_for_mega_moe_l2(
        (w2.view(torch.float4_e2m1fn_x2).clone(), w2_sf.view(torch.float8_e8m0fnu).clone()), mma_type=mma_type
    )

    # XpuFusedMoe rewrites its weight tensors in place into the kernel layout.
    if not fp4:
        os.environ[VLLM_W4A8_ENV] = "1"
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
            ep_rank=rank,
            ep_size=ranks,
            is_mxfp4=True,
        )
    finally:
        os.environ.pop(VLLM_W4A8_ENV, None)
    assert reference.recipe == ("mxfp4" if fp4 else "mxfp4_fp8"), reference.recipe

    def create_inputs(num_tokens):
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device=device)
        topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
        topk_weights = topk_weights.softmax(dim=-1)
        topk_idx = topk_idx.int()
        if args.masked_ratio > 0:
            mask = torch.rand(topk_idx.shape, device=device) < args.masked_ratio
            topk_idx.masked_fill_(mask, -1)
            topk_weights.masked_fill_(mask, 0)
        if fp4:
            x_q, x_sf = l1_silu_test.per_token_cast_to_fp4(x)
            x_sf = ue8m0_bytes(x_sf)
            vllm_x = x_q.view(torch.float4_e2m1fn_x2)
        else:
            x_q, x_sf = l1_silu_test.per_token_cast_to_fp8(x)  # UE8M0 bytes packed four per int32
            x_sf = x_sf.view(torch.uint8)
            vllm_x = x_q
        return x_q, x_sf, vllm_x, topk_idx, topk_weights

    def run_mega(num_tokens, inputs):
        x_q, x_sf, _, topk_idx, topk_weights = inputs
        buffer.x[:num_tokens].copy_(x_q.view(buffer.x.dtype))
        buffer.x_sf[:num_tokens].copy_(x_sf.view(torch.int32))
        buffer.topk_idx[:num_tokens].copy_(topk_idx)
        buffer.topk_weights[:num_tokens].copy_(topk_weights)
        y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
        moe(y, l1, l2, buffer)
        return y

    def all_gather_padded(t, num_tokens, fill=0):
        """Pad rows to num_max_tokens and all-gather -> [ranks * num_max_tokens, ...]."""
        padded = torch.full((num_max_tokens, *t.shape[1:]), fill, dtype=t.dtype, device=device)
        padded[:num_tokens].copy_(t)
        gathered = torch.empty((ranks * num_max_tokens, *t.shape[1:]), dtype=t.dtype, device=device)
        dist.all_gather_into_tensor(gathered, padded, group=group)
        return gathered

    def gather_vllm_inputs(num_tokens, inputs):
        """All-gather every rank's tokens and drop the padding rows -> compact vLLM inputs + row mask."""
        _, x_sf, vllm_x, topk_idx, topk_weights = inputs
        counts = torch.empty(ranks, dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(counts, torch.tensor([num_tokens], device=device), group=group)
        valid = (torch.arange(num_max_tokens, device=device) < counts[:, None]).flatten()
        x = all_gather_padded(vllm_x.view(torch.uint8), num_tokens)[valid].view(vllm_x.dtype)
        sf = all_gather_padded(x_sf, num_tokens)[valid]
        # vLLM has no masked route: masked routes go to expert 0 with weight 0.
        idx = all_gather_padded(topk_idx, num_tokens)[valid].clamp_min(0)
        weights = all_gather_padded(topk_weights, num_tokens)[valid]
        partial = torch.empty((x.size(0), hidden), dtype=torch.bfloat16, device=device)
        return (x, sf, idx, weights, partial), valid

    def run_vllm_local(gathered):
        """This rank's experts over every rank's tokens -> weighted partial sums (no communication)."""
        x, sf, idx, weights, partial = gathered
        reference.apply(
            output=partial,
            hidden_states=x,
            topk_weights=weights,
            topk_ids=idx,
            a1q_scale=sf.view(torch.float8_e8m0fnu),
        )
        return partial

    def run_vllm(num_tokens, inputs):
        gathered, valid = gather_vllm_inputs(num_tokens, inputs)
        partial = torch.zeros((ranks * num_max_tokens, hidden), dtype=torch.bfloat16, device=device)
        partial[valid] = run_vllm_local(gathered)
        y = torch.empty((num_max_tokens, hidden), dtype=torch.bfloat16, device=device)
        dist.reduce_scatter_tensor(y, partial, group=group)
        return y[:num_tokens]

    def remote_traffic_bytes(inputs):
        """(dispatch, combine) bytes for this rank's tokens: one push per remote destination rank each way."""
        x_q, x_sf, _, topk_idx, _ = inputs
        dest = torch.where(topk_idx >= 0, topk_idx // local, rank).long()
        hit = torch.zeros((topk_idx.size(0), ranks), dtype=torch.bool, device=device)
        hit.scatter_(1, dest, True)
        hit[:, rank] = False
        pairs = int(hit.sum())
        token_bytes = x_q[0].numel() * x_q.element_size() + x_sf[0].numel() * x_sf.element_size()
        return pairs * token_bytes, pairs * hidden * 2

    def pick_num_tokens():
        if args.num_tokens:
            return args.num_tokens
        return max(1, num_max_tokens - random.randint(0, args.num_max_removed_tokens))

    dist_print(
        f"Config: mma={mma_type} ranks={ranks} tokens<={num_max_tokens} hidden={hidden} "
        f"intermediate={intermediate} experts={num_topk}/{num_experts}",
        once=True,
    )

    for test_idx in range(args.num_correctness_tests):
        num_tokens = pick_num_tokens()
        inputs = create_inputs(num_tokens)
        torch.xpu.synchronize()
        dist.barrier(group=group)
        mega_y = run_mega(num_tokens, inputs)
        vllm_y = run_vllm(num_tokens, inputs)
        torch.xpu.synchronize()
        dist.barrier(group=group)
        diff = calc_diff(mega_y, vllm_y)
        finite = bool(torch.isfinite(mega_y).all())
        ok = finite and diff < args.max_diff
        print(
            f"{'PASS' if ok else 'FAIL'} {mma_type} rank={rank} test={test_idx} tokens={num_tokens} "
            f"diff={diff:.3e} bitwise={torch.equal(mega_y, vllm_y)}",
            flush=True,
        )
        failed = torch.tensor([0 if ok else 1], device=device)
        dist.all_reduce(failed, group=group)
        if failed.item():
            raise SystemExit(1)

    if args.num_bench_iters > 0:
        num_tokens = pick_num_tokens()
        inputs = create_inputs(num_tokens)
        gathered, _ = gather_vllm_inputs(num_tokens, inputs)
        t_mega = bench(lambda: run_mega(num_tokens, inputs), group, args.num_warmup_iters, args.num_bench_iters)
        t_vllm = bench(lambda: run_vllm_local(gathered), group, args.num_warmup_iters, args.num_bench_iters)
        dispatch_bytes, combine_bytes = remote_traffic_bytes(inputs)
        comm_bytes = dispatch_bytes + combine_bytes

        def report(tag, t_mega, t_vllm, comm_bytes):
            overhead = t_mega - t_vllm
            bus_bw = f"{comm_bytes / overhead / 1e3:.1f} GB/s" if overhead > 0 else "n/a"
            print(
                f"[PERF] {mma_type} {tag} tokens={num_tokens} mega_us={t_mega:.1f} vllm_us={t_vllm:.1f} "
                f"overhead_us={overhead:.1f} comm={comm_bytes / 1e6:.2f} MB bus_bw={bus_bw}",
                flush=True,
            )

        report(
            f"rank={rank} (dispatch {dispatch_bytes / 1e6:.2f} MB + combine {combine_bytes / 1e6:.2f} MB)",
            t_mega,
            t_vllm,
            comm_bytes,
        )
        stats = torch.tensor([t_mega, t_vllm, comm_bytes], dtype=torch.float64, device=device)
        all_stats = torch.empty((ranks, 3), dtype=torch.float64, device=device)
        dist.all_gather_into_tensor(all_stats, stats, group=group)
        if rank == 0:
            t_mega_max, t_vllm_max = all_stats[:, 0].max().item(), all_stats[:, 1].max().item()
            report(
                f"summary(ranks={ranks}, max time, mean traffic)", t_mega_max, t_vllm_max, all_stats[:, 2].mean().item()
            )

    dist.barrier(group=group)
    buffer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-max-tokens-per-rank", type=int, default=128)
    parser.add_argument("--num-tokens", type=int, default=0, help="tokens per rank (0: max minus a random removal)")
    parser.add_argument("--num-max-removed-tokens", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate-hidden", type=int, default=1536)
    parser.add_argument("--num-experts", type=int, default=32)
    parser.add_argument("--num-topk", type=int, default=6)
    parser.add_argument("--masked-ratio", type=float, default=0.0, help="fraction of routes set to -1")
    parser.add_argument("--mma-type", default="all", choices=("all", "fp8xfp4", "fp4xfp4"))
    parser.add_argument("--num-correctness-tests", type=int, default=3)
    parser.add_argument("--max-diff", type=float, default=1e-3, help="calc_diff threshold")
    parser.add_argument("--num-warmup-iters", type=int, default=5)
    parser.add_argument("--num-bench-iters", type=int, default=20, help="0 skips the benchmark")
    args = parser.parse_args()
    assert args.num_tokens <= args.num_max_tokens_per_rank

    torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("xccl")
    group = dist.group.WORLD
    for mma_type in ("fp8xfp4", "fp4xfp4") if args.mma_type == "all" else (args.mma_type,):
        test(args, mma_type, group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
