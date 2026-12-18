"""End-to-end benchmark for per-head hybrid attention (``phhybrid``).

What the benchmark measures
---------------------------
One ``phhybrid`` call from Python: outlier selection (the K amax scan and the
host-side partition), main-head quantization, and the main-head and outlier
FMHA launches. Latency uses XPU events around the call, after an optional L2
eviction, so it measures device time rather than host wall time.

Effective TOPS counts every head over the entire call, not just the main-head
kernel. When comparing runs, keep the shape, fallback backend, HMT setting,
and cache settings the same, and record the hardware and toolchain.

Run configuration
-----------------
* ``--use-hmt`` and ``--no-hmt`` override the per-method default (on for
    ``fp8``/``v3_pure``, off for ``v3_hybrid``). The header prints the effective
    value.
* Cross-attention (``Sq != Skv``) is not supported by phhybrid. Keep
  ``--kv-seq-length`` equal to ``--seq-length``; the benchmark rejects a
  mismatch.

Usage
-----
::

    ZE_AFFINITY_MASK=0 python3 benchmarks/ring_attn/benchmark_phhybrid.py \\
        --heads 40 --seq-length 75600 --tensor-layout NHD \\
        --main-head-method v3_hybrid --fallback-backend bf16 --breakdown

    ZE_AFFINITY_MASK=0 python3 benchmarks/ring_attn/benchmark_phhybrid.py \\
        --heads 40 --seq-length 18000 --main-head-method fp8 \\
        --compare-sdpa --compare-fallbacks --check-accuracy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deep_symm import _C
from deep_symm.ring_attn import phhybrid

# --- capability probes ------------------------------------------------------
# A build may have the driver without one of the main-head engines, so each
# requirement is checked separately instead of assuming an all-or-nothing build.
_HAS_PHYBRID = hasattr(_C, "attn_phhybrid")
_HAS_MXFP4 = hasattr(_C, "attn_mxfp4")
_HAS_FP8_MIXED = hasattr(_C, "attn_fp8_mixed")
_HAS_MXFP8 = hasattr(_C, "sage_v2")

_MAIN_METHODS = ("fp8", "v3_pure", "v3_hybrid")
_LAYOUTS = ("HND", "NHD")

# Channels whose amplitude is scaled first. This triple
# gives the quantizers a plausible dynamic range without changing which heads
# the selector picks.
_CHANNEL_OUTLIERS = (0, 37, 91)

# L2 eviction bytes. Larger than the device's L2 so a call always starts from
# cold inputs; the read happens outside the timed region.
_L2_CLEAN_BYTES = 512 << 20
_L2_CLEAN: dict[int, torch.Tensor] = {}


def clean_l2() -> None:
    """Read ~L2_CLEAN_BYTES of device memory to evict the previous call's data.

    Enqueued, not synchronized: the read lands before the timed region, and
    because a float32 sum writes only its one-element result it does not leave
    the cache dirty with a large buffer.
    """
    index = torch.xpu.current_device()
    if index not in _L2_CLEAN:
        _L2_CLEAN[index] = torch.zeros(
            _L2_CLEAN_BYTES // 4,
            dtype=torch.float32,
            device=torch.device("xpu", index),
        )
    _L2_CLEAN[index].sum()


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def _measure(calls, device, warmup, iterations, seed, clean):
    """Interleaved timings, one shuffled pass per iteration.

    Interleaving keeps slow drift (clock, power, thermal) from landing on one
    backend, which matters when variants differ by only a few percent.
    """
    rng = random.Random(seed)
    order = list(calls)
    for _ in range(warmup):
        rng.shuffle(order)
        for _, fn in order:
            fn()
    torch.xpu.synchronize(device)

    samples_ms = {name: [] for name, _ in calls}
    for _ in range(iterations):
        rng.shuffle(order)
        for name, fn in order:
            if clean:
                clean_l2()
            torch.xpu.synchronize(device)
            start = torch.xpu.Event(enable_timing=True)
            end = torch.xpu.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples_ms[name].append(start.elapsed_time(end))
    return samples_ms


# ---------------------------------------------------------------------------
# Accuracy oracle
# ---------------------------------------------------------------------------
def _hnd(tensor, layout):
    return tensor if layout == "HND" else tensor.permute(0, 2, 1, 3)


def _accuracy(q, k, v, outputs, layout, selected, rows, chunk, fallback_pairs=()):
    """Independent CPU FP32 softmax over sampled query rows, all K/V rows.

    Deliberately not a re-use of any DeepSymm kernel: an independent
    matmul/softmax/matmul is the only reference that can catch a systematic
    error shared by the implementations under test.
    """
    original_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, original_threads))
    try:
        q_hnd, k_hnd, v_hnd = [
            tensor.to("cpu", torch.float32) for tensor in (_hnd(t, layout) for t in (q, k, v))
        ]
        heads = q_hnd.shape[1]
        sequence = q_hnd.shape[2]
        query_rows = torch.linspace(0, sequence - 1, min(rows, sequence)).long()
        references = []
        for head in range(heads):
            pieces = []
            for indices in query_rows.split(chunk):
                scores = (
                    q_hnd[0, head, indices]
                    @ k_hnd[0, head].transpose(0, 1)
                    * q_hnd.shape[-1] ** -0.5
                )
                pieces.append(scores.softmax(dim=-1) @ v_hnd[0, head])
            references.append(torch.cat(pieces))
        reference = torch.stack(references)

        ordinary = [h for h in range(heads) if h not in selected]
        cpu_outputs = {
            name: _hnd(out, layout).to("cpu") for name, out in outputs.items()
        }
        result = {
            "reference": "independent CPU FP32 matmul/softmax/matmul",
            "query_rows": query_rows.tolist(),
            "full_query_rows": len(query_rows) == sequence,
            "query_chunk": chunk,
            "backends": {},
        }
        zero = torch.tensor(1e-12)
        for name, output in cpu_outputs.items():
            finite = bool(output.isfinite().all())
            if not finite:
                raise RuntimeError(f"{name} produced non-finite output")
            sampled = output[0, :, query_rows].float()
            groups = {}
            for group, group_heads in (
                ("all", list(range(heads))),
                ("selected", list(selected)),
                ("ordinary", ordinary),
            ):
                if not group_heads:
                    groups[group] = None
                    continue
                actual = sampled[group_heads].flatten(1)
                expected = reference[group_heads].flatten(1)
                per_head_l2 = (actual - expected).norm(dim=1) / expected.norm(
                    dim=1
                ).clamp_min(zero)
                groups[group] = {
                    "relative_l2": float(
                        (actual - expected).norm() / expected.norm().clamp_min(zero)
                    ),
                    "cosine": float(
                        F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
                    ),
                    "max_head_relative_l2": float(per_head_l2.max()),
                    "min_head_cosine": float(
                        F.cosine_similarity(actual, expected, dim=1).min()
                    ),
                }
            result["backends"][name] = {"finite": finite, **groups}

        # Changing the outlier backend must not perturb the main heads: they are
        # computed by a different launch whose inputs never see the fallback.
        if fallback_pairs:
            unchanged = {}
            for bf16_name, mxfp8_name in fallback_pairs:
                same = torch.equal(
                    cpu_outputs[bf16_name][:, ordinary],
                    cpu_outputs[mxfp8_name][:, ordinary],
                )
                unchanged[f"{bf16_name}/{mxfp8_name}"] = same
                if not same:
                    raise RuntimeError(
                        f"changing the fallback to MXFP8 altered the ordinary "
                        f"heads ({bf16_name} vs {mxfp8_name})"
                    )
            result["ordinary_heads_bitwise_equal"] = (
                next(iter(unchanged.values()))
                if len(unchanged) == 1
                else unchanged
            )
        return result
    finally:
        torch.set_num_threads(original_threads)


# ---------------------------------------------------------------------------
# Per-phase breakdown
# ---------------------------------------------------------------------------
# Match kernel names to the benchmark stages:
#   partition : the head-amax scan and the amax copy back to the host
#   quant     : the MX quantizers (v3_pure / v3_hybrid) or the FP8 QuantMain
#   main FMHA : the main-head attention launch
#   outlier   : the BF16 attention launch
#
# The FP8 main path and the BF16 outlier path share one kernel template
# (cutlass::fmha::kernel::XeFMHAFwdKernel), so they are told apart by the
# element type in the instantiation name.
_PARTITION_MATCHERS = ("HeadAmax", "HeadAmaxKTag")
_QUANT_MATCHERS = (
    "QuantMainFp8",
    "QuantMainFp8Tag",
    "QuantizeMxKernel",
    "QuantizeMxPairKernel",
    "QuantizePrepackedVKernel",
)
_MX_MAIN_FMHA = ("PureXeFMHAFwdKernel", "HybridXeFMHAFwdKernel")
_MXFP8_OUTLIER = (
    "XeSageMXFwdKernel",
    "Mxfp8MeanPartial",
    "Mxfp8MeanReduce",
    "Mxfp8QKQuant",
    "Mxfp8VQuant",
)


def _classify(name, main_head_method):
    """Bucket one profiler event into a phase, or None to ignore it."""
    if any(token in name for token in _PARTITION_MATCHERS):
        return "partition"
    if any(token in name for token in _QUANT_MATCHERS):
        return "quant"
    if any(token in name for token in _MX_MAIN_FMHA):
        return "main"
    if any(token in name for token in _MXFP8_OUTLIER):
        return "outlier"
    if "XeFMHAFwdKernel" in name:
        # fp8 main heads are E4M3; BF16 outlier heads are bfloat16.
        if main_head_method == "fp8" and "float_e4m3_t" in name:
            return "main"
        return "outlier"
    return None


def _profile_breakdown(
    fn,
    device,
    heads,
    outlier_heads,
    seq_q,
    seq_kv,
    head_dim,
    main_head_method,
    iterations=3,
):
    """Per-phase XPU kernel time (ms) for one phhybrid callable."""
    from torch.profiler import ProfilerActivity, profile

    phases = ("partition", "quant", "main", "outlier")
    samples = {phase: [] for phase in phases}
    for _ in range(iterations):
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            fn()
            torch.xpu.synchronize(device)
        totals = dict.fromkeys(phases, 0.0)
        for event in prof.events():
            microseconds = event.self_device_time_total
            if microseconds <= 0:
                continue
            phase = _classify(event.name, main_head_method)
            if phase is not None:
                totals[phase] += microseconds
        for phase in phases:
            samples[phase].append(totals[phase] / 1000.0)

    part_ms, quant_ms, main_ms, outlier_ms = (
        statistics.median(samples[phase]) for phase in phases
    )
    total_ms = part_ms + quant_ms + main_ms + outlier_ms

    main_heads = heads - outlier_heads
    flops_per_head = 4.0 * seq_q * seq_kv * head_dim
    main_tops = (
        main_heads * flops_per_head / (main_ms / 1000.0) / 1e12 if main_ms > 0 else 0.0
    )
    outlier_tops = (
        outlier_heads * flops_per_head / (outlier_ms / 1000.0) / 1e12
        if outlier_ms > 0 and outlier_heads > 0
        else 0.0
    )

    # Partition reads K only; Q/QK selectors were removed.
    selector_rows = seq_kv
    selector_bytes = heads * selector_rows * head_dim * 2.0
    part_gbps = selector_bytes / (part_ms / 1000.0) / 1e9 if part_ms > 0 else 0.0

    # Main-head quantization DRAM read + write traffic.
    #   read : 2.0 B/elem of BF16 for Q, K and V
    #   write: fp8       1.0 B/elem for Q, K, V
    #          v3_pure   0.5 B/elem E2M1 + 1/32 B/elem UE8M0, for Q, K, V
    #          v3_hybrid 0.5 B/elem + 1/32 B for Q/K, 1.0 B/elem + 1/32 B for V
    q_elems = main_heads * seq_q * head_dim
    kv_elems = main_heads * seq_kv * head_dim
    if main_head_method == "fp8":
        qkv_main_bytes = (q_elems + 2 * kv_elems) * 3.0
    elif main_head_method == "v3_pure":
        qkv_main_bytes = (q_elems + 2 * kv_elems) * (2.0 + 0.5 + 1.0 / 32.0)
    else:
        qkv_main_bytes = (q_elems + kv_elems) * (2.0 + 0.5 + 1.0 / 32.0) + kv_elems * (
            2.0 + 1.0 + 1.0 / 32.0
        )
    quant_gbps = qkv_main_bytes / (quant_ms / 1000.0) / 1e9 if quant_ms > 0 else 0.0

    print(
        f"  breakdown (XPU profiler median over {iterations} calls, "
        f"H_main={main_heads}, K={outlier_heads}):\n"
        f"    1. Partition (K-amax) : {part_ms:7.3f} ms "
        f"({part_gbps:6.1f} GB/s)\n"
        f"    2. Main Quantization  : {quant_ms:7.3f} ms ({quant_gbps:6.1f} GB/s R+W)\n"
        f"    3. Main FMHA ({main_heads:2d}H)    : {main_ms:7.3f} ms ({main_tops:6.1f} TOPS)\n"
        f"    4. Outlier FMHA ({outlier_heads:2d}H) : {outlier_ms:7.3f} ms ({outlier_tops:6.1f} TOPS)\n"
        f"    Phase Sum             : {total_ms:7.3f} ms"
    )
    return {
        "partition_ms": part_ms,
        "quant_ms": quant_ms,
        "main_fmha_ms": main_ms,
        "outlier_fmha_ms": outlier_ms,
        "phase_sum_ms": total_ms,
        "partition_gbps": part_gbps,
        "quant_gbps": quant_gbps,
        "main_tops": main_tops,
        "outlier_tops": outlier_tops,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _engine_available(method):
    return {
        "fp8": _HAS_FP8_MIXED or _HAS_PHYBRID,
        "v3_pure": _HAS_MXFP4,
        "v3_hybrid": _HAS_FP8_MIXED,
    }[method]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--seq-length", type=int, default=75600)
    parser.add_argument(
        "--kv-seq-length",
        type=int,
        default=None,
        help="K/V sequence length (default: --seq-length)",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--outlier-heads", type=int, default=1)
    parser.add_argument("--outlier-mode", choices=("K",), default="K")
    parser.add_argument("--tensor-layout", choices=_LAYOUTS, default="HND")
    parser.add_argument("--main-head-method", choices=_MAIN_METHODS, default="fp8")
    parser.add_argument(
        "--fp8-scale-mode", choices=("per_head", "per_tensor"), default="per_head"
    )
    parser.add_argument("--fallback-backend", choices=("bf16", "mxfp8"), default="mxfp8")
    parser.add_argument("--compare-fallbacks", action="store_true")
    parser.add_argument(
        "--fallback-qk-rotation", choices=("rh128", "none"), default="rh128"
    )
    parser.add_argument("--fallback-rotation-seed", type=int, default=42)
    parser.add_argument("--fallback-smooth-v", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--use-hmt",
        dest="hmt",
        action="store_true",
        default=None,
        help="force the Q/K Hadamard rotation on (main-head engines fp8/v3_pure)",
    )
    parser.add_argument(
        "--no-hmt",
        dest="hmt",
        action="store_false",
        help="force the Q/K Hadamard rotation off",
    )
    parser.add_argument(
        "--outlier-indices",
        type=int,
        nargs="+",
        help="heads whose amplitude is raised so the selector picks them",
    )
    parser.add_argument("--outlier-amplitude", type=float, default=8.0)
    parser.add_argument(
        "--channel-outlier-gain",
        type=float,
        default=1.0,
        help=f"multiply Q/K channels {_CHANNEL_OUTLIERS} before the selected heads are amplified",
    )
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--repeats", type=int, default=1, help="randomized backend order per repeat"
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--no-l2-clean",
        dest="l2_clean",
        action="store_false",
        help="skip the pre-call L2 eviction (timed with warm cache)",
    )
    parser.add_argument("--compare-sdpa", action="store_true")
    parser.add_argument("--check-accuracy", action="store_true")
    parser.add_argument(
        "--reference-rows",
        type=int,
        default=128,
        help="evenly spaced Q rows to check; all K/V rows are used",
    )
    parser.add_argument(
        "--reference-chunk", type=int, default=32, help="Q rows per reference tile"
    )
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    seq_q = args.seq_length
    seq_kv = args.kv_seq_length if args.kv_seq_length is not None else seq_q

    # ---- argument validation ----
    if not 1 <= args.heads <= 128:
        raise SystemExit("require 1 <= heads <= 128")
    if seq_q <= 0 or seq_kv <= 0:
        raise SystemExit("require seq-length > 0 and kv-seq-length > 0")
    if args.head_dim != 128:
        raise SystemExit("require head-dim=128")
    if not 0 <= args.outlier_heads < args.heads:
        raise SystemExit("outlier-heads must be in [0, heads)")
    if args.warmup_iterations < 0 or args.iterations <= 0:
        raise SystemExit("require warmup-iterations >= 0 and iterations > 0")
    if args.repeats <= 0 or args.reference_rows <= 0 or args.reference_chunk <= 0:
        raise SystemExit("repeats, reference-rows and reference-chunk must be positive")
    if not math.isfinite(args.outlier_amplitude) or args.outlier_amplitude <= 0:
        raise SystemExit("outlier-amplitude must be finite and positive")
    if not math.isfinite(args.channel_outlier_gain) or args.channel_outlier_gain <= 0:
        raise SystemExit("--channel-outlier-gain must be finite and positive")

    uses_mxfp8 = args.compare_fallbacks or args.fallback_backend == "mxfp8"
    if seq_q != seq_kv:
        raise SystemExit(
            "phhybrid supports self-attention only (Sq must equal Skv); "
            "cross-attention is not supported"
        )

    # A dynamic outlier threshold would change the head count per call and make
    # the comparison meaningless.
    dynamic = os.environ.get("DEEPSYMM_PHYBRID_DYNAMIC_RATIO", "").strip()
    if dynamic not in ("", "0"):
        raise SystemExit(
            "unset DEEPSYMM_PHYBRID_DYNAMIC_RATIO for fixed-K comparisons "
            f"(currently {dynamic!r})"
        )
    scale_env = os.environ.get("DEEPSYMM_PHYBRID_FP8_SCALE_MODE")
    scale_mode = (
        args.fp8_scale_mode if scale_env is None else scale_env.strip().lower()
    )
    if scale_mode not in ("per_head", "per_tensor"):
        raise SystemExit("DEEPSYMM_PHYBRID_FP8_SCALE_MODE must be per_head or per_tensor")

    # ---- selected heads ----
    selected = args.outlier_indices
    if selected is None:
        selected = list(range(args.heads - args.outlier_heads, args.heads))
    if (
        len(selected) != args.outlier_heads
        or len(set(selected)) != len(selected)
        or any(head < 0 or head >= args.heads for head in selected)
    ):
        raise SystemExit("outlier-indices must contain K distinct head indices in [0,H)")

    # ---- capability check ----
    reason = None
    if not torch.xpu.is_available():
        reason = "benchmark requires an available XPU"
    elif not _HAS_PHYBRID:
        reason = "attn_phhybrid is missing; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1"
    elif not _engine_available(args.main_head_method):
        reason = (
            f"--main-head-method {args.main_head_method} requires its engine "
            "in the extension"
        )
    elif uses_mxfp8 and not _HAS_MXFP8:
        reason = "the MXFP8 fallback requires the SageAttention V2 MXFP8 engine"
    if reason is not None:
        print(reason)
        return 2

    device = torch.device("xpu:0")
    layout = args.tensor_layout

    # The Q/K Hadamard rotation is on by default for fp8 and v3_pure,
    # and off for v3_hybrid because its quantizers do not implement it. An
    # explicit --use-hmt/--no-hmt overrides that default; the env var still wins
    # inside phhybrid, so report what the call will actually do.
    if args.hmt is not None:
        hmt: bool | None = args.hmt
    else:
        hmt = args.main_head_method in ("fp8", "v3_pure")
    if args.hmt is not None and args.main_head_method == "v3_hybrid" and args.hmt:
        print("--use-hmt has no effect for main_head_method=v3_hybrid")

    # ---- synthetic inputs (CPU, reproducible) ----
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    q_cpu = torch.randn(
        (1, args.heads, seq_q, args.head_dim), dtype=torch.bfloat16, generator=generator
    )
    k_cpu = torch.randn(
        (1, args.heads, seq_kv, args.head_dim), dtype=torch.bfloat16, generator=generator
    )
    v_cpu = torch.randn(
        (1, args.heads, seq_kv, args.head_dim), dtype=torch.bfloat16, generator=generator
    )
    q_cpu[..., list(_CHANNEL_OUTLIERS)] *= args.channel_outlier_gain
    k_cpu[..., list(_CHANNEL_OUTLIERS)] *= args.channel_outlier_gain
    for head in selected:
        k_cpu[:, head] *= args.outlier_amplitude

    # The benchmark is only meaningful if the driver really picks these heads,
    # so verify the K-amax ranking before timing anything.
    k_amax = k_cpu.float().abs().amax(dim=(0, 2, 3))
    actual_selected = k_amax.topk(args.outlier_heads).indices.tolist()
    if set(actual_selected) != set(selected):
        raise SystemExit(
            f"the synthetic amplitude did not select the requested heads: "
            f"got {actual_selected}, wanted {sorted(selected)}. Raise "
            "--outlier-amplitude or lower --channel-outlier-gain."
        )

    def to_device(tensor):
        if layout == "HND":
            return tensor.to(device)
        return tensor.transpose(1, 2).contiguous().to(device)

    q, k, v = (to_device(t) for t in (q_cpu, k_cpu, v_cpu))
    del q_cpu, k_cpu, v_cpu

    total_flops = 4 * args.heads * seq_q * seq_kv * args.head_dim
    props = torch.xpu.get_device_properties(device)
    seq_desc = f"S={seq_q}" if seq_q == seq_kv else f"Sq={seq_q} Skv={seq_kv}"
    seq_case = f"S{seq_q}" if seq_q == seq_kv else f"Sq{seq_q}_Skv{seq_kv}"
    case = (
        f"B1_H{args.heads}_{seq_case}_D{args.head_dim}_K{args.outlier_heads}"
        f"_{layout}_{args.main_head_method}"
    )

    print(
        f"device={props.name} B=1 H={args.heads} {seq_desc} D={args.head_dim} "
        f"K={args.outlier_heads} layout={layout} "
        f"main_head_method={args.main_head_method} fp8_scale_mode={scale_mode} "
        f"hmt={hmt} seed={args.seed} "
        f"channel_outlier_gain={args.channel_outlier_gain:g}"
    )
    if scale_env is not None:
        print(
            f"DEEPSYMM_PHYBRID_FP8_SCALE_MODE overrides --fp8-scale-mode="
            f"{args.fp8_scale_mode}; effective={scale_mode}"
        )
    print(
        f"warmup={args.warmup_iterations} iterations={args.iterations} "
        f"repeats={args.repeats} attention_flops={total_flops / 1e12:.3f} TF"
    )
    print(
        f"synthetic Gaussian BF16 seed={args.seed} selected={sorted(selected)} "
        f"outlier_mode={args.outlier_mode} amplitude={args.outlier_amplitude:g}"
    )
    print(
        "timing=XPU events around the Python call, "
        f"{'cold cache (L2 evicted)' if args.l2_clean else 'warm cache'}; "
        "covers partition/quantize/main+outlier attention; not host wall time"
    )

    # ---- callables ----
    def call(backend):
        return phhybrid(
            q,
            k,
            v,
            tensor_layout=layout,
            outlier_heads=args.outlier_heads,
            main_head_method=args.main_head_method,
            fp8_scale_mode=scale_mode,
            outlier_mode=args.outlier_mode.lower(),
            fallback_backend=backend,
            fallback_qk_rotation=args.fallback_qk_rotation,
            fallback_rotation_seed=args.fallback_rotation_seed,
            fallback_smooth_v=args.fallback_smooth_v,
            hmt=hmt,
        )

    backends = ("bf16", "mxfp8") if args.compare_fallbacks else (args.fallback_backend,)
    calls = [(backend, lambda backend=backend: call(backend)) for backend in backends]

    sdpa_into_caller_layout = False
    if args.compare_sdpa:
        # SDPA is a baseline, not a phhybrid variant. torch's SDPA wants both
        # operands in the same [B, H, S, D] shape, so an NHD case is presented as
        # HND. The result is therefore HND; for an NHD case it is permuted back
        # so accuracy compares like with like (the permute is O(1) metadata).
        if layout == "NHD":
            q_sdpa = q.transpose(1, 2)
            k_sdpa = k.transpose(1, 2)
            v_sdpa = v.transpose(1, 2)
            sdpa_into_caller_layout = True
        else:
            q_sdpa, k_sdpa, v_sdpa = q, k, v

        if sdpa_into_caller_layout:
            calls.append(
                (
                    "XPU SDPA",
                    lambda: F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa
                    ).permute(0, 2, 1, 3),
                )
            )
        else:
            calls.append(
                (
                    "XPU SDPA",
                    lambda: F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa),
                )
            )

    # ---- timing ----
    rng = random.Random(args.seed)
    report = {
        "options": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "device": props.name,
        "torch": torch.__version__,
        "case": case,
        "selected_heads": sorted(selected),
        "effective_fp8_scale_mode": scale_mode,
        "l2_clean": args.l2_clean,
        "timing": "XPU events around the Python call",
        "repeat_order": [],
        "latency": {
            name: {"samples_ms": [], "repeat_medians_ms": []} for name, _ in calls
        },
    }

    for _ in range(args.repeats):
        order = list(calls)
        rng.shuffle(order)
        report["repeat_order"].append([name for name, _ in order])
        samples_by_name = _measure(
            order,
            device,
            args.warmup_iterations,
            args.iterations,
            rng.randrange(2**32),
            args.l2_clean,
        )
        for name, samples in samples_by_name.items():
            report["latency"][name]["samples_ms"].extend(samples)
            report["latency"][name]["repeat_medians_ms"].append(
                statistics.median(samples)
            )

    for name, result in report["latency"].items():
        medians = result["repeat_medians_ms"]
        samples = sorted(result["samples_ms"])
        median_ms = statistics.median(medians)
        result.update(
            median_ms=median_ms,
            repeat_min_ms=min(medians),
            repeat_max_ms=max(medians),
            sample_min_ms=samples[0],
            sample_max_ms=samples[-1],
            p90_ms=samples[math.ceil(0.9 * len(samples)) - 1],
            effective_tops=total_flops / (median_ms / 1000.0) / 1e12,
        )
        print(
            f"{name}: median={median_ms:.4f} ms "
            f"repeat_range=[{min(medians):.4f}, {max(medians):.4f}] ms "
            f"p90={result['p90_ms']:.4f} ms "
            f"effective={result['effective_tops']:.1f} TOPS"
        )

    if args.compare_fallbacks:
        bf16_ms = report["latency"]["bf16"]["median_ms"]
        mxfp8_ms = report["latency"]["mxfp8"]["median_ms"]
        report["bf16_over_mxfp8"] = bf16_ms / mxfp8_ms
        print(
            f"bf16/MXFP8={report['bf16_over_mxfp8']:.4f}x "
            "(>1 means the MXFP8 fallback is faster)"
        )

    # ---- accuracy ----
    if args.check_accuracy:
        outputs = {name: fn() for name, fn in calls}
        torch.xpu.synchronize(device)
        # Every entry is in the caller's layout: the phhybrid calls return the
        # input layout, and the SDPA baseline is permuted back above.
        report["accuracy"] = _accuracy(
            q,
            k,
            v,
            outputs,
            layout,
            sorted(selected),
            args.reference_rows,
            args.reference_chunk,
            [("bf16", "mxfp8")] if args.compare_fallbacks else [],
        )
        print("accuracy=" + json.dumps(report["accuracy"]))

    # ---- breakdown ----
    if args.breakdown:
        report["breakdown"] = {}
        for name, fn in calls:
            if name == "XPU SDPA":
                continue
            print(f"{name}:")
            report["breakdown"][name] = _profile_breakdown(
                fn,
                device,
                args.heads,
                args.outlier_heads,
                seq_q,
                seq_kv,
                args.head_dim,
                args.main_head_method,
            )

    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
