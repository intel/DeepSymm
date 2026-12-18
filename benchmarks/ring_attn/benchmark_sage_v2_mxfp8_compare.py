"""Compare SageAttention V2 MXFP8 output and latency on one XPU.

DeepKlox is optional and must be importable to run the paired comparison:

    PYTHONPATH=/path/to/deepklox:/path/to/deep_symm/build-lib:/path/to/deep_symm \\
        ZE_AFFINITY_MASK=3 python3 benchmarks/ring_attn/benchmark_sage_v2_mxfp8_compare.py
"""

import argparse
import statistics

import torch

from deep_symm.ring_attn import attn_mxfp4, sage_v2


def measure(fn, warmup: int, iterations: int):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()

    samples = []
    out = None
    for _ in range(iterations):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), min(samples), max(samples), out


def measure_with_peak(fn, warmup: int, iterations: int):
    """Measure latency and additional peak allocation over the live baseline."""
    torch.xpu.synchronize()
    torch.xpu.empty_cache()
    baseline = torch.xpu.memory_allocated()
    torch.xpu.reset_peak_memory_stats()
    median, minimum, maximum, out = measure(fn, warmup, iterations)
    peak = (torch.xpu.max_memory_allocated() - baseline) / 2**20
    return median, minimum, maximum, out, max(0.0, peak)


def run_case(
    sequence: int,
    heads: int,
    head_dim: int,
    layout: str,
    warmup: int,
    iterations: int,
    deepklox_sageattn,
) -> None:
    shape = (
        (1, heads, sequence, head_dim)
        if layout == "HND"
        else (1, sequence, heads, head_dim)
    )
    torch.manual_seed(20261102)
    q = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    def deepsymm():
        return sage_v2(
            q,
            k,
            v,
            tensor_layout=layout,
            smooth_v=True,
            qk_rotation="auto",
        )

    def deepsymm_mxfp4():
        return attn_mxfp4(
            q,
            k,
            v,
            tensor_layout=layout,
        )

    def deepklox():
        return deepklox_sageattn(
            q,
            k,
            v,
            tensor_layout=layout,
            precision="mxfp8",
            smooth_v=True,
            qk_rotation="auto",
        )

    sym_med, sym_min, sym_max, sym_out, sym_peak = measure_with_peak(
        deepsymm, warmup, iterations
    )
    mxfp4_med, _, _, mxfp4_out, mxfp4_peak = measure_with_peak(
        deepsymm_mxfp4, warmup, iterations
    )
    ref_med, ref_min, ref_max, ref_out, ref_peak = measure_with_peak(
        deepklox, warmup, iterations
    )

    diff = (sym_out.float() - ref_out.float()).abs()
    exact = (sym_out == ref_out).float().mean().item()
    reference_oracle = sequence % 16 == 0
    tflops = 4.0 * sequence * sequence * heads * head_dim / (sym_med * 1e-3) / 1e12
    print(
        f"S={sequence} H={heads} D={head_dim} layout={layout} "
        f"deepsymm_ms={sym_med:.3f} [{sym_min:.3f},{sym_max:.3f}] "
        f"deepklox_ms={ref_med:.3f} [{ref_min:.3f},{ref_max:.3f}] "
        f"deepsymm_mxfp4_ms={mxfp4_med:.3f} "
        f"deepsymm_tflops={tflops:.2f} "
        f"max_abs_diff={diff.max().item():.7g} exact_fraction={exact:.6f} "
        f"reference_oracle={reference_oracle} "
        f"deepsymm_peak_delta_mib={sym_peak:.1f} "
        f"deepklox_peak_delta_mib={ref_peak:.1f} "
        f"deepsymm_mxfp4_peak_delta_mib={mxfp4_peak:.1f} "
        f"finite={bool(torch.isfinite(sym_out).all())} "
        f"mxfp4_finite={bool(torch.isfinite(mxfp4_out).all())}",
        flush=True,
    )

    del sym_out, ref_out, mxfp4_out, diff
    q = k = v = None
    torch.xpu.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=int, nargs="+", default=[9450, 75600])
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--head-dim", type=int, choices=(128,), default=128)
    parser.add_argument("--layout", nargs="+", choices=("HND", "NHD"), default=["HND", "NHD"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=7)
    args = parser.parse_args()

    if not torch.xpu.is_available():
        raise RuntimeError("XPU is unavailable")
    try:
        from deepklox import sageattn as deepklox_sageattn
    except ImportError as error:
        raise RuntimeError(
            "DeepKlox is not importable; add its runtime to PYTHONPATH for a paired run"
        ) from error

    print(
        f"device={torch.xpu.get_device_name(0)} "
        f"world_size=1 smooth_v=True qk_rotation='auto'",
        flush=True,
    )
    for sequence in args.sequence:
        for layout in args.layout:
            run_case(
                sequence,
                args.heads,
                args.head_dim,
                layout,
                args.warmup,
                args.iterations,
                deepklox_sageattn,
            )


if __name__ == "__main__":
    main()
