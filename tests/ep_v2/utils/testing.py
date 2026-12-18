# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License (ported from upstream DeepEP deep_ep/utils/testing.py).
# Modifications Copyright (c) 2026 Intel Corporation.

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional, Union

import torch
import torch.distributed as dist


def flush_l2_cache(enabled: bool = True):
    """Flush the GPU cache by zeroing a large tensor."""
    if enabled:
        torch.empty(int(256e6 // 4), dtype=torch.int, device="xpu").zero_()


@contextmanager
def _empty_suppress():
    yield


# DeepJIT kernels are profiled under their `extern "C"` entry names (exact match: `dispatch` is a prefix of
# `dispatch_copy_epilogue`)
_JIT_KERNEL_NAMES = {
    "dispatch_impl": "__sycl_kernel_dispatch",
    "dispatch_copy_epilogue_impl": "__sycl_kernel_dispatch_copy_epilogue",
    "combine_impl": "__sycl_kernel_combine",
    "combine_reduce_epilogue_impl": "__sycl_kernel_combine_reduce_epilogue",
    "direct_ll_dispatch": "__sycl_kernel_direct_ll_dispatch",
    "direct_ll_dispatch_expanded": "__sycl_kernel_direct_ll_dispatch_expanded",
    "direct_ll_combine": "__sycl_kernel_direct_ll_combine",
    "direct_ll_combine_expanded": "__sycl_kernel_direct_ll_combine_expanded",
}


def _kernel_matches(name: str, event_name: str) -> bool:
    if name in _JIT_KERNEL_NAMES:
        return event_name == _JIT_KERNEL_NAMES[name] or name in event_name
    return name in event_name


def bench_kineto(
    fn,
    kernel_names: Union[str, tuple],
    num_tests: int = 30,
    suppress_kineto_output: bool = False,
    trace_path: Optional[str] = None,
    flush_l2: bool = True,
    barrier_comm_profiling: bool = False,
    num_kernels_per_period: int = 1,
    barrier: Optional[Callable] = None,
):
    """
    Benchmark a function with the PyTorch profiler (kineto) to get the per-kernel XPU time, aligning upstream's
    `deep_ep.utils.testing.bench_kineto`. `kernel_names` are matched as substrings of the SYCL kernel symbols
    (e.g. `dispatch_impl`).

    Returns:
        durations: the average kernel duration(s) in seconds.
    """
    assert isinstance(kernel_names, (str, tuple))
    is_tuple = isinstance(kernel_names, tuple)

    # For some kernels with prints
    fn()
    torch.xpu.synchronize()

    barrier_comm_profiling &= int(os.environ.get("EP_DISABLE_BARRIER_PROFILING", 0)) == 0
    with _empty_suppress():
        schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.XPU], schedule=schedule, acc_events=True
        )
        dummy = torch.ones(1, dtype=torch.float, device="xpu")
        with profiler:
            for _ in range(2):
                for _ in range(num_tests):
                    flush_l2_cache(flush_l2)
                    if barrier_comm_profiling:
                        # A large kernel plus a barrier evens out the unbalanced CPU launch overhead
                        (dummy * 2).sum()
                        if barrier is None:
                            dist.all_reduce(dummy)
                        else:
                            barrier()
                    fn()
                torch.xpu.synchronize()
                profiler.step()

    # Per-kernel XPU time from the Chrome trace (the text table's kernel names are truncated).
    # `export_chrome_trace` can only be called once per profiler instance ("Trace is already saved").
    if trace_path is not None:
        profiler.export_chrome_trace(trace_path)
        profile_data = json.loads(Path(trace_path).read_text())
    else:
        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            profiler.export_chrome_trace(tmp.name)
            profile_data = json.loads(Path(tmp.name).read_text())

    names = (kernel_names,) if isinstance(kernel_names, str) else kernel_names
    kernel_durations = []
    for name in names:
        events = [
            e
            for e in profile_data["traceEvents"]
            if e.get("ph") == "X" and _kernel_matches(name, e.get("name", "")) and e.get("cat") in ("kernel", "gpu_op")
        ]
        durations = sorted(e["dur"] / 1e6 for e in events)
        assert durations, f"kernel {name} not found in the profile"
        if num_kernels_per_period > 1:
            assert len(durations) % num_kernels_per_period == 0
            patterns = len(durations) // num_kernels_per_period
            kernel_durations.append(
                [sum(durations[j::num_kernels_per_period]) / patterns for j in range(num_kernels_per_period)]
            )
        else:
            # Drop the warmup period: keep the faster half
            kept = durations[: max(1, len(durations) // 2)]
            kernel_durations.append(sum(kept) / len(kept))

    return kernel_durations if is_tuple else kernel_durations[0]
