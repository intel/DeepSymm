"""Benchmark multi-card pure FP8 and FP8 mixed attention over the SYCL IPC ring.

Example:
    ZE_AFFINITY_MASK=6,7 python3 benchmarks/ring_attn/benchmark_ring_attn_ipc_fp8.py \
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
from deep_symm.ring_attn.ring_attn import ring_attn_fp8_round


DEFAULT_WORLD_SIZE = 8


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

    def standalone_fp8() -> torch.Tensor:
        q_fp8, k_fp8, v_fp8, scale_q, scale_k, scale_v = _C.attn_fp8_prepare(
            q, k, v
        )
        return ring_attn_fp8_round(
            q_fp8,
            k_fp8,
            v_fp8,
            scale_q,
            scale_k,
            scale_v,
            softmax_scale=scale,
        )[0]

    def quantize_fp8() -> torch.Tensor:
        return _C.attn_fp8_prepare(q, k, v)[0]

    def fp8_kernel() -> torch.Tensor:
        return ring_attn_fp8_round(
            q_fp8,
            k_fp8,
            v_fp8,
            scale_q,
            scale_k,
            scale_v,
            softmax_scale=scale,
        )[0]

    def standalone_fp8_mixed() -> torch.Tensor:
        return ring_api.attn_fp8_mixed(
            q,
            k,
            v,
            tensor_layout="NHD",
            return_lse=True,
        )[0]

    def ring_pass(precision: str) -> torch.Tensor:
        return ring_api.ring_attn_ipc_forward(
            process_group=dist.group.WORLD,
            q=q,
            k=k,
            v=v,
            softmax_scale=scale,
            causal=False,
            return_softmax_lse=False,
            precision=precision,
        )

    def run_case(
        label: str,
        standalone: Callable[[], torch.Tensor],
        ring: Callable[[], torch.Tensor],
        components: tuple[tuple[str, Callable[[], torch.Tensor]], ...] = (),
    ) -> None:
        component_timings = []
        for component_label, component in components:
            for _ in range(warmup):
                component()
            torch.xpu.synchronize()
            event_ms, wall_ms, _ = benchmark(component, iterations)
            component_timings.append((component_label, event_ms, wall_ms))

        for _ in range(warmup):
            standalone()
        torch.xpu.synchronize()
        standalone_event_ms, standalone_ms, _ = benchmark(standalone, iterations)

        dist.barrier()
        for _ in range(warmup):
            ring()
        torch.xpu.synchronize()
        dist.barrier()
        ring_event_ms, ring_ms, out = benchmark(ring, iterations)
        torch.xpu.synchronize()

        timings = torch.tensor(
            [standalone_ms, ring_ms]
            + [wall_ms for _, _, wall_ms in component_timings],
            dtype=torch.float32,
            device=device,
        )
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        max_timings = timings.cpu().tolist()
        standalone_ms, ring_ms = max_timings[:2]
        component_timings = [
            (label, event_ms, max_wall_ms)
            for (label, event_ms, _), max_wall_ms in zip(
                component_timings, max_timings[2:]
            )
        ]

        local_flops = 4.0 * local_seq_len**2 * heads * head_dim
        global_flops = 4.0 * local_seq_len * global_seq_len * heads * head_dim
        standalone_tflops = local_flops / (standalone_ms * 1e-3) / 1e12
        ring_tflops = global_flops / (ring_ms * 1e-3) / 1e12
        if rank == 0:
            print(f"\n{label}")
            for component_label, event_ms, wall_ms in component_timings:
                throughput = ""
                if component_label == "FMHA kernel":
                    kernel_tflops = local_flops / (wall_ms * 1e-3) / 1e12
                    throughput = f", {kernel_tflops:.2f} TFLOPS"
                print(
                    f"{component_label}: {wall_ms:.3f} ms max-rank wall, "
                    f"{event_ms:.3f} ms event{throughput}"
                )
            print(
                f"standalone block (end-to-end): "
                f"{standalone_ms:.3f} ms max-rank wall, "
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

    try:
        if not hasattr(_C, "attn_fp8_prepare"):
            raise RuntimeError(
                "Pure FP8 attention is unavailable; rebuild with "
                "DEEPSYMM_ENABLE_RING_ATTN=1"
            )
        if not hasattr(_C, "attn_fp8_mixed"):
            raise RuntimeError(
                "FP8 mixed attention is unavailable; rebuild with "
                "DEEPSYMM_ENABLE_RING_ATTN=1"
            )
        q_fp8, k_fp8, v_fp8, scale_q, scale_k, scale_v = _C.attn_fp8_prepare(
            q, k, v
        )
        if rank == 0:
            print(f"shape per rank: Q/K/V=[1, {local_seq_len}, {heads}, {head_dim}]")
        run_case(
            "pure FP8 E4M3",
            standalone_fp8,
            lambda: ring_pass("fp8"),
            (
                ("quantize Q/K/V", quantize_fp8),
                ("FMHA kernel", fp8_kernel),
            ),
        )
        run_case(
            "FP8 mixed (MXFP4 Q/K + MXFP8 V)",
            standalone_fp8_mixed,
            lambda: ring_pass("fp8_mixed"),
        )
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
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
