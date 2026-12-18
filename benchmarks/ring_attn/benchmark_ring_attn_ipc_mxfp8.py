"""Benchmark SageAttention V2 MXFP8 attention over the DeepSymm IPC ring.

Example:
    ZE_AFFINITY_MASK=6,7 python3 benchmarks/ring_attn/benchmark_ring_attn_ipc_mxfp8.py \
        --world-size 2 --global-seq-len 75600 --heads 40 --head-dim 128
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
    warmup: int,
    iterations: int,
    smooth_v: bool,
    qk_rotation: str | None,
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
    q = torch.randn(shape, dtype=torch.bfloat16, device=device)
    k = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(shape, dtype=torch.bfloat16, device=device)
    scale = head_dim**-0.5

    def standalone() -> torch.Tensor:
        return ring_api.sage_v2(
            q,
            k,
            v,
            tensor_layout="NHD",
            return_lse=False,
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
        )

    def ring_pass() -> torch.Tensor:
        return ring_api.ring_attn_ipc_forward(
            process_group=dist.group.WORLD,
            q=q,
            k=k,
            v=v,
            softmax_scale=scale,
            causal=False,
            return_softmax_lse=False,
            precision="mxfp8",
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
        )

    try:
        required_symbols = (
            "sage_v2",
            "quantize_mxfp8_into",
            "sage_v2_from_prepared",
        )
        missing = [name for name in required_symbols if not hasattr(_C, name)]
        if missing:
            raise RuntimeError(
                f"MXFP8 attention is unavailable ({', '.join(missing)}); "
                "rebuild with DEEPSYMM_ENABLE_RING_ATTN=1"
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
            print(f"shape per rank: Q/K/V=[1, {local_seq_len}, {heads}, {head_dim}]")
            print(
                "SageAttention V2 MXFP8 "
                f"(smooth_v={smooth_v}, qk_rotation={qk_rotation!r})"
            )
            print(
                f"standalone block: {standalone_ms:.3f} ms max-rank wall, "
                f"{standalone_event_ms:.3f} ms event, {standalone_tflops:.2f} TFLOPS"
            )
            print(
                f"{world_size}-card ring: {ring_ms:.3f} ms max-rank wall, "
                f"{ring_event_ms:.3f} ms event, {ring_tflops:.2f} TFLOPS"
            )
            transport_mode = ring_api.ring_attn_ipc_transport_mode()
            transfer_style = "push" if transport_mode == "write" else "pull"
            print(
                f"transport: dedicated Level-Zero CE "
                f"{transport_mode.upper()} ({transfer_style})"
            )
            print("event time: rank-0 compute-stream span, not native CE duration")
            print(f"ring efficiency: {100.0 * ring_tflops / standalone_tflops:.1f}%")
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
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--no-smooth-v", action="store_true")
    parser.add_argument("--no-rotation", action="store_true")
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
            args.warmup,
            args.iterations,
            not args.no_smooth_v,
            None if args.no_rotation else "auto",
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
