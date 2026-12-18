"""Benchmark multi-card per-head hybrid (BF16 outlier heads + quantized main heads) attention over the DeepSymm IPC ring.

Example:
    ZE_AFFINITY_MASK=0,1,2,3 python3 benchmarks/ring_attn/benchmark_ring_attn_ipc_phhybrid.py \
        --world-size 4 --global-seq-len 75600 --heads 40 --head-dim 128 --main-head-method all
"""

import argparse
import os
import socket
import sys
import time
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from deep_symm import _C, ring_attn as ring_api

DEFAULT_WORLD_SIZE = 2
METHODS = ("fp8", "v3_pure", "v3_hybrid")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def benchmark(
    fn: Callable[[], torch.Tensor], iterations: int
) -> tuple[float, float, torch.Tensor]:
    torch.xpu.synchronize()
    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    for _ in range(iterations):
        out = fn()
    end.record()
    end.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1e3 / iterations
    return start.elapsed_time(end) / iterations, wall_ms, out


def worker(
    rank: int,
    world_size: int,
    port: int,
    global_seq_len: int,
    heads: int,
    head_dim: int,
    outlier_heads: int,
    main_head_method: str,
    fp8_scale_mode: str,
    fallback_backend: str,
    fallback_qk_rotation: str,
    warmup: int,
    iterations: int,
    verify: bool,
    verify_rows: int,
    verify_chunk: int,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.xpu.set_device(rank)
    device = torch.device("xpu", rank)
    dist.init_process_group(backend="xccl", rank=rank, world_size=world_size)

    if global_seq_len % world_size:
        raise ValueError("global sequence length must be divisible by world size")
    local_seq_len = global_seq_len // world_size
    shape = (1, local_seq_len, heads, head_dim)
    scale = head_dim**-0.5

    methods = METHODS if main_head_method == "all" else (main_head_method,)

    try:
        if not hasattr(_C, "attn_phhybrid") or not hasattr(_C, "attn_phhybrid_ring_round"):
            raise RuntimeError(
                "Per-head hybrid ring attention is unavailable; "
                "rebuild with DEEPSYMM_ENABLE_RING_ATTN=1"
            )

        if verify:
            torch.manual_seed(42)
            q_all = torch.randn((1, global_seq_len, heads, head_dim), dtype=torch.bfloat16, device=device)
            k_all = torch.randn((1, global_seq_len, heads, head_dim), dtype=torch.bfloat16, device=device)
            v_all = torch.randn((1, global_seq_len, heads, head_dim), dtype=torch.bfloat16, device=device)
            for r in range(world_size):
                k_all[:, r * local_seq_len : (r + 1) * local_seq_len, r % heads, :] *= 4.0
            q = q_all[:, rank * local_seq_len : (rank + 1) * local_seq_len].clone()
            k = k_all[:, rank * local_seq_len : (rank + 1) * local_seq_len].clone()
            v = v_all[:, rank * local_seq_len : (rank + 1) * local_seq_len].clone()
            # The FP32 oracle must never materialize the full score matrix: at the
            # default shape that is [1, 40, local_seq, global_seq], ~426 GiB. Score a
            # bounded sample of query rows against all K/V in chunks instead, the
            # same approach benchmark_phhybrid.py's single-card oracle uses. The
            # row indices are identical on every rank, so the comparison is
            # deterministic and rank-independent.
            qq = q.float().permute(0, 2, 1, 3)
            kk = k_all.float().permute(0, 2, 1, 3)
            vv = v_all.float().permute(0, 2, 1, 3)
            local_rows = qq.shape[2]
            probe = max(1, min(verify_rows, local_rows))
            row_idx = torch.linspace(
                0, local_rows - 1, probe, device=device
            ).round().long().unique()
            q_probe = qq[:, :, row_idx]
            ref_probe = torch.empty(
                (1, qq.shape[1], row_idx.numel(), vv.shape[-1]),
                dtype=torch.float32,
                device=device,
            )
            chunk = max(1, verify_chunk)
            # Online (streaming) softmax over the whole K/V range. Softmaxing each
            # K/V tile on its own and summing the partial products is NOT global
            # attention: every tile would be normalized by its own denominator.
            # Keep a running max/sum instead so the accumulated numerator is
            # always relative to the max seen so far.
            running_max = torch.full(
                (1, qq.shape[1], row_idx.numel()),
                float("-inf"),
                dtype=torch.float32,
                device=device,
            )
            running_sum = torch.zeros_like(running_max)
            for start in range(0, kk.shape[2], chunk):
                k_blk = kk[:, :, start : start + chunk]
                v_blk = vv[:, :, start : start + chunk]
                scores = torch.matmul(q_probe, k_blk.transpose(-1, -2)) * scale
                tile_max = scores.amax(dim=-1)
                new_max = torch.maximum(running_max, tile_max)
                # A tile can be entirely -inf only for an empty head; guard the
                # rescale so 0 * inf does not produce NaN.
                alpha = torch.where(
                    torch.isfinite(running_max),
                    torch.exp(running_max - new_max),
                    torch.zeros_like(running_max),
                )
                probs = torch.exp(scores - new_max.unsqueeze(-1))
                running_sum = running_sum * alpha + probs.sum(dim=-1)
                ref_probe = ref_probe * alpha.unsqueeze(-1) + torch.matmul(
                    probs, v_blk
                )
                running_max = new_max
            ref_probe = ref_probe / running_sum.unsqueeze(-1)
            # Stored as [B, rows, H, D] to match the permute the full version used.
            ref = ref_probe.permute(0, 2, 1, 3)
        else:
            q = torch.randn(shape, dtype=torch.bfloat16, device=device)
            k = torch.randn(shape, dtype=torch.bfloat16, device=device)
            v = torch.randn(shape, dtype=torch.bfloat16, device=device)
            ref = None

        for method in methods:
            def standalone(m: str = method) -> torch.Tensor:
                return ring_api.phhybrid(
                    q,
                    k,
                    v,
                    tensor_layout="NHD",
                    outlier_heads=outlier_heads,
                    main_head_method=m,
                    fp8_scale_mode=fp8_scale_mode,
                    fallback_backend=fallback_backend,
                    fallback_qk_rotation=fallback_qk_rotation,
                )

            def ring_pass(m: str = method) -> torch.Tensor:
                return ring_api.ring_attn_ipc_forward(
                    process_group=dist.group.WORLD,
                    q=q,
                    k=k,
                    v=v,
                    softmax_scale=scale,
                    causal=False,
                    return_softmax_lse=False,
                    precision="phhybrid",
                    outlier_heads=outlier_heads,
                    main_head_method=m,
                    fp8_scale_mode=fp8_scale_mode,
                    fallback_backend=fallback_backend,
                    fallback_qk_rotation=fallback_qk_rotation,
                )

            for _ in range(warmup):
                standalone()
            torch.xpu.synchronize()
            standalone_event_ms, standalone_ms, _ = benchmark(standalone, iterations)

            dist.barrier()
            for _ in range(warmup):
                ring_pass()
            torch.xpu.synchronize()
            dist.barrier()
            ring_event_ms, ring_ms, out = benchmark(ring_pass, iterations)
            torch.xpu.synchronize()

            timings = torch.tensor(
                [standalone_ms, ring_ms], dtype=torch.float32, device=device
            )
            dist.all_reduce(timings, op=dist.ReduceOp.MAX)
            standalone_ms, ring_ms = timings.cpu().tolist()

            local_flops = 4.0 * local_seq_len**2 * heads * head_dim
            global_flops = 4.0 * local_seq_len * global_seq_len * heads * head_dim
            standalone_tflops = local_flops / (standalone_ms * 1e-3) / 1e12
            ring_tflops = global_flops / (ring_ms * 1e-3) / 1e12
            if rank == 0:
                print(
                    f"shape per rank: Q/K/V=[1, {local_seq_len}, {heads}, {head_dim}], "
                    f"phhybrid method={method}, outlier_heads={outlier_heads}, "
                    f"fallback={fallback_backend} ({fallback_qk_rotation})"
                )
                print(
                    f"standalone block: {standalone_ms:.3f} ms max-rank wall, "
                    f"{standalone_event_ms:.3f} ms event, {standalone_tflops:.2f} TFLOPS"
                )
                print(
                    f"{world_size}-card ring: {ring_ms:.3f} ms max-rank wall, "
                    f"{ring_event_ms:.3f} ms event, {ring_tflops:.2f} TFLOPS "
                    f"(aggregate {ring_tflops * world_size:.2f} TFLOPS)"
                )
                print(f"ring efficiency: {100.0 * ring_tflops / standalone_tflops:.1f}%")
                if ref is not None:
                    # ref already covers only the sampled query rows and is in
                    # NHD [B, rows, H, D], matching the NHD output's [B, Sq, H, D].
                    # Re-select the same rows (ref.shape[1] is the row count, not
                    # the head count) and keep both in NHD so the flattened
                    # element order agrees.
                    row_idx = torch.linspace(
                        0, out.shape[1] - 1, ref.shape[1], device=out.device
                    ).round().long().unique()
                    a = out.float()[:, row_idx].flatten()
                    b = ref.flatten()
                    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
                    rel = ((a - b).norm() / b.norm()).item()
                    print(
                        f"accuracy vs FP32 ({row_idx.numel()} sampled rows): "
                        f"cos={cos:.6f}, rel_l2={rel:.5f}"
                    )
                print(f"output checksum: {out.float().mean().item():.6f}")
    finally:
        ring_api.ring_attn_ipc_clear_cache()
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=DEFAULT_WORLD_SIZE)
    parser.add_argument("--global-seq-len", type=int, default=75600)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-dim", type=int, choices=(128,), default=128)
    parser.add_argument("--outlier-heads", type=int, default=1)
    parser.add_argument(
        "--main-head-method",
        choices=(*METHODS, "all"),
        default="all",
    )
    parser.add_argument(
        "--fp8-scale-mode",
        choices=("per_head", "per_tensor"),
        default="per_head",
    )
    parser.add_argument(
        "--fallback-backend",
        choices=("mxfp8", "bf16"),
        default="mxfp8",
    )
    parser.add_argument(
        "--fallback-qk-rotation",
        choices=("rh128", "none"),
        default="rh128",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--verify-rows",
        type=int,
        default=64,
        help="evenly spaced query rows scored against FP32 (keeps the oracle "
        "from materializing [H, Sq, Skv]); all K/V rows are always used",
    )
    parser.add_argument(
        "--verify-chunk",
        type=int,
        default=4096,
        help="K/V rows per FP32 oracle tile",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.world_size < 2:
        raise ValueError("--world-size must be at least 2")
    if not torch.xpu.is_available() or torch.xpu.device_count() < args.world_size:
        raise RuntimeError(
            f"this benchmark requires at least {args.world_size} XPU devices; "
            f"found {torch.xpu.device_count()}"
        )
    port = free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    mp.spawn(
        worker,
        args=(
            args.world_size,
            port,
            args.global_seq_len,
            args.heads,
            args.head_dim,
            args.outlier_heads,
            args.main_head_method,
            args.fp8_scale_mode,
            args.fallback_backend,
            args.fallback_qk_rotation,
            args.warmup,
            args.iterations,
            args.verify,
            args.verify_rows,
            args.verify_chunk,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
