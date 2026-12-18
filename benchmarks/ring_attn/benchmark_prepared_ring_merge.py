"""Benchmark the prepared-attention calls used by ring_attn_ipc_forward.

No distributed process group or IPC: time the first-round overwrite kernel
and the later-round fused O/LSE merge kernel on one XPU.

Example:
    ZE_AFFINITY_MASK=6 python3 benchmarks/ring_attn/benchmark_prepared_ring_merge.py \
        --world-size 4 --seq-len 75600 --heads 40 --head-dim 128
"""

import argparse
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from deep_symm.ring_attn.fp8_mixed import (
    attn_fp8_mixed_from_prepared,
)
from deep_symm.ring_attn.mxfp4 import (
    attn_mxfp4_from_prepared,
)
from deep_symm.ring_attn.mxfp8 import (
    sage_v2_from_prepared,
)
from deep_symm.ring_attn.quantization import (
    quantize_fp8_mixed,
    quantize_mxfp4,
    quantize_mxfp8,
)


def measure(fn, iterations: int) -> tuple[float, float, float]:
    """Return median/min/max device-event milliseconds per call."""
    samples = []
    torch.xpu.synchronize()
    for _ in range(iterations):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples), max(samples)


def run_precision(
    precision: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_seq_len: int,
    warmup: int,
    iterations: int,
) -> None:
    if precision == "fp8_mixed":
        prepare = quantize_fp8_mixed
        from_prepared = attn_fp8_mixed_from_prepared
        query, kv = prepare(q, k, v, tensor_layout="NHD")
    elif precision == "mxfp4":
        prepare = quantize_mxfp4
        from_prepared = attn_mxfp4_from_prepared
        query, kv = prepare(
            q, k, v, tensor_layout="NHD", valid_kv_len=local_seq_len
        )
    elif precision == "mxfp8":
        prepare = quantize_mxfp8
        from_prepared = sage_v2_from_prepared
        query, kv = prepare(
            q,
            k,
            v,
            tensor_layout="NHD",
            valid_kv_len=local_seq_len,
            smooth_v=True,
            qk_rotation="auto",
        )
    else:
        raise ValueError(precision)

    torch.xpu.synchronize()  # Preparation is NOT part of either measurement.
    round_kwargs = {"smooth_v": True} if precision == "mxfp8" else {}

    # Exactly the first prepared-MX branch in ring_attn_ipc_forward:
    # out is None -> BF16 O overwrite + float32 LSE store.
    def first_round():
        return from_prepared(
            query,
            kv,
            return_lse=True,
            valid_kv_len=local_seq_len,
            **round_kwargs,
        )

    # Create a fixed, valid running state for every later-round measurement.
    seed_out, seed_lse = first_round()
    torch.xpu.synchronize()
    out = seed_out.clone()
    lse = seed_lse.clone()
    torch.xpu.synchronize()

    # Exactly the later prepared-MX branch in ring_attn_ipc_forward:
    # existing O/LSE -> fused in-place O/LSE update.
    def later_round():
        from_prepared(
            query,
            kv,
            merge_out=out,
            merge_lse=lse,
            valid_kv_len=local_seq_len,
            **round_kwargs,
        )

    for _ in range(warmup):
        first_round()
    torch.xpu.synchronize()
    overwrite = measure(first_round, iterations)

    for _ in range(warmup):
        out.copy_(seed_out)
        lse.copy_(seed_lse)
        later_round()
    torch.xpu.synchronize()

    # Reset outside the event interval so each merge consumes the same O/LSE.
    # The copies and subsequent kernel are ordered on the current XPU stream.
    def measured_merge():
        out.copy_(seed_out)
        lse.copy_(seed_lse)
        # Synchronize so reset time cannot leak into the measured event span.
        torch.xpu.synchronize()
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        later_round()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    merge_samples = [measured_merge() for _ in range(iterations)]
    merge = (
        statistics.median(merge_samples),
        min(merge_samples),
        max(merge_samples),
    )

    print(f"\n{precision}, NHD, local S={local_seq_len}, H={q.shape[2]}, D={q.shape[3]}")
    print(
        f"  first  (overwrite O + write LSE): "
        f"median={overwrite[0]:.3f} ms  "
        f"min={overwrite[1]:.3f}  max={overwrite[2]:.3f}"
    )
    print(
        f"  later  (merge O + update LSE):  "
        f"median={merge[0]:.3f} ms  "
        f"min={merge[1]:.3f}  max={merge[2]:.3f}"
    )
    print(f"  later - first: {merge[0] - overwrite[0]:+.3f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=75600,
                        help="Global sequence length; per-block S = seq-len / world-size")
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-dim", type=int, choices=(128,), default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument(
        "--precision",
        choices=("all", "fp8_mixed", "mxfp4", "mxfp8"),
        default="all",
    )
    parser.add_argument("--device", type=int, default=0,
                        help="XPU index within ZE_AFFINITY_MASK")
    args = parser.parse_args()

    if args.world_size < 1 or args.seq_len < 1 or args.heads < 1:
        parser.error("world-size, seq-len and heads must be positive")
    if args.seq_len % args.world_size:
        parser.error("seq-len must be divisible by world-size")
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be >= 1 and warmup >= 0")
    if not torch.xpu.is_available():
        raise RuntimeError("XPU is unavailable")

    torch.xpu.set_device(args.device)
    device = torch.device("xpu", args.device)
    local_s = args.seq_len // args.world_size
    shape = (1, local_s, args.heads, args.head_dim)

    print(
        f"Global S={args.seq_len}, world-size={args.world_size}, "
        f"per-block shape={shape}, device={device}",
        flush=True,
    )
    torch.manual_seed(1234)
    q = torch.randn(shape, dtype=torch.bfloat16, device=device)
    k = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(shape, dtype=torch.bfloat16, device=device)

    precisions = (
        ("fp8_mixed", "mxfp4", "mxfp8")
        if args.precision == "all"
        else (args.precision,)
    )
    for precision in precisions:
        run_precision(
            precision, q, k, v, local_s, args.warmup, args.iterations
        )


if __name__ == "__main__":
    main()
