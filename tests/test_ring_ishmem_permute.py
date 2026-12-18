#!/usr/bin/env python3
"""
Accuracy and performance benchmark for the fused iSHMEM-ring MoE
permute/unpermute kernels:

  * torch.ops.symm_mem.ring_allgather_ishmem_permute
      (csrc/modules/moe_tp/RingAllgatherISHMEMPermute.cpp)
  * torch.ops.symm_mem.ring_reduce_scatter_ishmem_unpermute
      (csrc/modules/moe_tp/RingReduceScatterISHMEMUnpermute.cpp)

Both ops are compiled into deep_symm_ishmem's shared library alongside the
plain ring_allgather_ishmem / ring_reduce_scatter_ishmem kernels exercised by
test_ring_ishmem.py (see setup.py's ishmem_collectives_sources). This test
mirrors that script's init (distributed_utils-based, the same RDMA-edge ring
topologies, IBGDA/iSHMEM env vars via test_ring_ishmem_permute.sh) and reuses
deep_symm.collectives' lazy loader (_load_ishmem_collectives_ops) to register
the ops, then calls torch.ops.symm_mem directly since this op pair has no
dedicated Python wrapper in deep_symm.collectives.

Note: unlike tests/test_ring_ishmem.py's ring_allgather_ishmem /
ring_reduce_scatter_ishmem, this repo's ring_allgather_ishmem_permute /
ring_reduce_scatter_ishmem_unpermute have no nic_fraction/measure_kernel
knobs -- each ring edge is either fully NIC (RDMA) or fully P2P/IPC per
RingTopology, with no per-work-group split. Because tests/test_ishmem.sh
disables the P2P/IPC transport entirely (ISHMEM_ENABLE_GPU_IPC=0), every ring
edge must be marked RDMA here, unlike test_ring_ishmem.py's partial
topologies.

The performance benchmarking style below (combined warmup+timed xpu.Event
loop, optional PTI/kineto trace export via PROFILE=1, per-iteration latency
printout + avg/min/max summary banner comparing the fused kernel against an
unfused "Fallback" built from plain torch.distributed collectives plus the
same permute/unpermute math, and a communication-only "Collective" baseline)
mirrors tests/test_symm_buffer_fusion_perf.py's bench_allgather_permute_fusion
/ bench_unpermute_reducescatter_fusion.

Usage:
    mpirun -n 4 python -u tests/test_ring_ishmem_permute.py

    mpirun -n 4 python -u tests/test_ring_ishmem_permute.py \
        --tokens-per-rank 512 --hidden 4096 --topk 8 --warmup 20 --repeat 40

    PROFILE=1 mpirun -n 4 python -u tests/test_ring_ishmem_permute.py

Environment:
    RING_WARMUP=10
    RING_REPEAT=30
    PROFILE=0
"""

from __future__ import annotations

import argparse
import os
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as init_torch_distributed

from deep_symm.collectives import (
    _ensure_ishmem_runtime,
    _load_ishmem_collectives_ops,
    finalize_ring_ishmem,
    RingTopology,
)

# PTI / kineto profiling. Enable with PROFILE=1 to emit a per-rank Chrome
# trace for each benchmark (viewable in chrome://tracing or Perfetto).
ENABLE_PROFILE = os.getenv("PROFILE", "0").strip().lower() not in ("0", "false", "no", "off")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return parsed


def init_distributed(port: int):
    rank, world_size, local_rank = init_torch_distributed(str(port))
    device = torch.device("xpu", torch.xpu.current_device())
    print(f"[rank {rank}] distributed initialized on {device} (local_rank={local_rank})", flush=True)
    return rank, world_size


def topology_for_world_size(world_size: int) -> RingTopology:
    if world_size not in (4, 8):
        raise ValueError("this test requires exactly 4 or 8 ranks")
    # tests/test_ishmem.sh sets ISHMEM_ENABLE_GPU_IPC=0, which disables the
    # local P2P/IPC transport entirely; every ring edge therefore must go
    # through the IBGDA/NIC path (all-RDMA).
    all_edges = [(rank, (rank + 1) % world_size) for rank in range(world_size)]
    return RingTopology.from_rdma_pairs(world_size, all_edges)


def reference_permute(gathered: torch.Tensor, abs_scatter_idx: torch.Tensor, remap_rows: int) -> torch.Tensor:
    """Byte-copy scatter: ref[abs_scatter_idx[t, k]] = gathered[t] (exact)."""
    num_tokens, hidden = gathered.shape
    topk = abs_scatter_idx.shape[1]
    token_repeated = gathered.unsqueeze(1).expand(num_tokens, topk, hidden).reshape(-1, hidden)
    ref = torch.zeros(remap_rows, hidden, device=gathered.device, dtype=gathered.dtype)
    flat_dst = abs_scatter_idx.reshape(-1)
    valid = flat_dst >= 0
    ref[flat_dst[valid].long()] = token_repeated[valid]
    return ref


def reference_unpermute_reduce_scatter(
    expert_output: torch.Tensor,
    abs_scatter_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    world_size: int,
) -> torch.Tensor:
    """local_contribution[t] = sum_k expert_output[idx[t,k]] * w[t,k], then reduce-scatter."""
    num_tokens, topk = abs_scatter_idx.shape
    hidden = expert_output.shape[1]
    num_tokens_per_rank = num_tokens // world_size
    local_contribution = torch.zeros(num_tokens, hidden, device=expert_output.device, dtype=torch.float32)
    for k in range(topk):
        slot = abs_scatter_idx[:, k].long()
        valid = slot >= 0
        local_contribution[valid] += expert_output[slot[valid]].float() * topk_weights[valid, k].unsqueeze(1)
    ref_output = torch.empty(num_tokens_per_rank, hidden, device=expert_output.device, dtype=expert_output.dtype)
    dist.reduce_scatter_tensor(ref_output, local_contribution.to(expert_output.dtype))
    return ref_output


def make_abs_scatter_idx(num_tokens: int, topk: int, remap_rows: int, device, seed: int) -> torch.Tensor:
    """A simple, globally-consistent (same on every rank) bijective permutation
    from [num_tokens, topk] "expert slots" into [remap_rows] destination rows --
    enough to exercise the kernels' gather/scatter and unpermute/reduce paths
    without needing the full notify_dispatch routing machinery."""
    assert remap_rows >= num_tokens * topk
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    perm = torch.randperm(remap_rows, generator=generator)[: num_tokens * topk]
    return perm.to(device=device, dtype=torch.int32).reshape(num_tokens, topk)


def run_permute_accuracy(rank, world_size, topology, tokens_per_rank, hidden, topk, dtype, device):
    num_tokens = tokens_per_rank * world_size
    remap_rows = num_tokens * topk

    generator = torch.Generator(device=device)
    generator.manual_seed(20261014 + rank)
    hidden_shard = torch.randn(tokens_per_rank, hidden, dtype=dtype, device=device, generator=generator)
    abs_scatter_idx = make_abs_scatter_idx(num_tokens, topk, remap_rows, device, seed=20261014)

    gather_output = torch.empty(num_tokens * hidden, dtype=dtype, device=device)
    remap_output = torch.zeros(remap_rows, hidden, dtype=dtype, device=device)
    torch.ops.symm_mem.ring_allgather_ishmem_permute(
        hidden_shard,
        gather_output,
        remap_output,
        abs_scatter_idx,
        rank,
        world_size,
        topology.as_ints(),
        None,  # weights_rank_ptrs
        None,  # global_topk_weights
        0,  # topk_storage_stride
        None,  # scale_rank_ptrs
        None,  # global_scale
        None,  # permuted_scale
        0,  # scale_cols
        None,  # local_weights
    )
    torch.xpu.synchronize()

    gathered_ref = torch.empty(num_tokens, hidden, dtype=dtype, device=device)
    dist.all_gather_into_tensor(gathered_ref, hidden_shard)
    ref_remap = reference_permute(gathered_ref, abs_scatter_idx, remap_rows)

    torch.testing.assert_close(gather_output.view(num_tokens, hidden), gathered_ref, rtol=0, atol=0)
    torch.testing.assert_close(remap_output, ref_remap, rtol=0, atol=0)
    if rank == 0:
        print("ring_allgather_ishmem_permute: accuracy PASS", flush=True)

    return abs_scatter_idx, remap_rows


def run_unpermute_reduce_scatter_accuracy(
    rank, world_size, topology, tokens_per_rank, hidden, topk, dtype, abs_scatter_idx, remap_rows, device
):
    num_tokens = tokens_per_rank * world_size

    generator = torch.Generator(device=device)
    generator.manual_seed(820261014 + rank)
    expert_output = torch.randn(remap_rows, hidden, dtype=dtype, device=device, generator=generator)

    weight_generator = torch.Generator(device=device)
    weight_generator.manual_seed(30261014)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32, device=device, generator=weight_generator)
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)

    output = torch.zeros(tokens_per_rank, hidden, dtype=dtype, device=device)
    torch.ops.symm_mem.ring_reduce_scatter_ishmem_unpermute(
        expert_output,
        output,
        abs_scatter_idx,
        topk_weights,
        rank,
        world_size,
        topology.as_ints(),
        -1,  # num_wg_hint
    )
    torch.xpu.synchronize()

    ref_output = reference_unpermute_reduce_scatter(expert_output, abs_scatter_idx, topk_weights, world_size)

    rtol = 0.02 if dtype == torch.bfloat16 else 1e-5
    atol = 0.05 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(output.float(), ref_output.float(), rtol=rtol, atol=atol)
    if rank == 0:
        print("ring_reduce_scatter_ishmem_unpermute: accuracy PASS", flush=True)


# ---------------------------------------------------------------------------
# Performance benchmarking helpers (mirrors test_symm_buffer_fusion_perf.py)
# ---------------------------------------------------------------------------


def make_profiler():
    """Return a torch.profiler context (CPU+XPU) when PROFILE=1, else a no-op."""
    if ENABLE_PROFILE:
        return torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        )
    return nullcontext()


def timed_loop(fn, loop: int, warmup: int, profile_tag: str | None = None, rank: int = 0) -> list[float]:
    """Run fn in a combined warmup+timed loop, return per-iteration latencies (ms).

    When PROFILE=1 the timed loop runs under a kineto profiler and the trace is
    exported to ./profile_kineto_trace_<profile_tag>_rank<rank>.json.
    """
    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    prof = make_profiler()
    with prof:
        for i in range(loop):
            if i >= warmup:
                begin_events[i].record()
            fn()
            if i >= warmup:
                end_events[i].record()
        torch.xpu.synchronize()
    dist.barrier()

    if ENABLE_PROFILE and profile_tag is not None:
        trace_path = f"./profile_kineto_trace_{profile_tag}_rank{rank}.json"
        prof.export_chrome_trace(trace_path)
        print(f"[Rank {rank}] exported kineto trace -> {trace_path}", flush=True)

    return [begin_events[i].elapsed_time(end_events[i]) for i in range(warmup, loop)]


def print_latency_summary(label: str, latencies: list[float], rank: int) -> float:
    avg = sum(latencies) / len(latencies)
    print(f"[{label} latency rank {rank}] {[f'{latency:.3f}' for latency in latencies]} ms")
    return avg


def bench_allgather_permute(rank, world_size, topology, tokens_per_rank, hidden, topk, dtype, device, loop, warmup):
    """Benchmark ring_allgather_ishmem_permute against:
    * Fallback: dist.all_gather_into_tensor + a manual scatter (same math as
      reference_permute), reusing preallocated buffers for fair timing.
    * Collective: dist.all_gather_into_tensor alone (communication-only, no
      permute), isolating the raw collective cost.
    """
    num_tokens = tokens_per_rank * world_size
    remap_rows = num_tokens * topk

    generator = torch.Generator(device=device)
    generator.manual_seed(50261014 + rank)
    hidden_shard = torch.randn(tokens_per_rank, hidden, dtype=dtype, device=device, generator=generator)
    abs_scatter_idx = make_abs_scatter_idx(num_tokens, topk, remap_rows, device, seed=50261014)

    ring_gather_output = torch.empty(num_tokens * hidden, dtype=dtype, device=device)
    ring_remap_output = torch.zeros(remap_rows, hidden, dtype=dtype, device=device)

    def run_ring() -> None:
        torch.ops.symm_mem.ring_allgather_ishmem_permute(
            hidden_shard,
            ring_gather_output,
            ring_remap_output,
            abs_scatter_idx,
            rank,
            world_size,
            topology.as_ints(),
            None,  # weights_rank_ptrs
            None,  # global_topk_weights
            0,  # topk_storage_stride
            None,  # scale_rank_ptrs
            None,  # global_scale
            None,  # permuted_scale
            0,  # scale_cols
            None,  # local_weights
        )

    ring_latencies = timed_loop(run_ring, loop, warmup, profile_tag="allgather_permute", rank=rank)

    # --- Accuracy check: ring vs all_gather + manual permute ---
    run_ring()
    torch.xpu.synchronize()
    gathered_ref = torch.empty(num_tokens, hidden, dtype=dtype, device=device)
    dist.all_gather_into_tensor(gathered_ref, hidden_shard)
    ref_remap = reference_permute(gathered_ref, abs_scatter_idx, remap_rows)
    match = torch.equal(ring_gather_output.view(num_tokens, hidden), gathered_ref) and torch.equal(
        ring_remap_output, ref_remap
    )
    print(f"[Rank {rank}] ring_allgather_ishmem_permute accuracy: match={match}", flush=True)
    assert match, f"ring_allgather_ishmem_permute mismatch on rank {rank}"

    fallback_gathered = torch.empty(num_tokens, hidden, dtype=dtype, device=device)
    fallback_remap = torch.zeros(remap_rows, hidden, dtype=dtype, device=device)

    def run_fallback() -> None:
        dist.all_gather_into_tensor(fallback_gathered, hidden_shard)
        token_repeated = fallback_gathered.unsqueeze(1).expand(num_tokens, topk, hidden).reshape(-1, hidden)
        flat_dst = abs_scatter_idx.reshape(-1)
        valid = flat_dst >= 0
        fallback_remap[flat_dst[valid].long()] = token_repeated[valid]

    fallback_latencies = timed_loop(run_fallback, loop, warmup, rank=rank)
    fallback_avg = print_latency_summary("fallback_allgather_permute", fallback_latencies, rank)

    def run_collective() -> None:
        dist.all_gather_into_tensor(fallback_gathered, hidden_shard)

    collective_latencies = timed_loop(run_collective, loop, warmup, rank=rank)
    collective_avg = print_latency_summary("collective_allgather", collective_latencies, rank)

    ring_avg = print_latency_summary("ring_allgather_ishmem_permute", ring_latencies, rank)

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Allgather + Permute Fusion]")
        print(
            f"  Hidden: dtype={hidden_shard.dtype} "
            f"element_size={hidden_shard.numel()} elements "
            f"size={hidden_shard.numel() * hidden_shard.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  Ring:       avg={ring_avg:.3f} ms  min={min(ring_latencies):.3f} ms  max={max(ring_latencies):.3f} ms"
        )
        print(
            f"  Fallback:   avg={fallback_avg:.3f} ms  "
            f"min={min(fallback_latencies):.3f} ms  max={max(fallback_latencies):.3f} ms"
        )
        print(
            f"  Collective: avg={collective_avg:.3f} ms  "
            f"min={min(collective_latencies):.3f} ms  max={max(collective_latencies):.3f} ms"
        )
        print(
            f"  Speedup: fallback/ring={fallback_avg / ring_avg:.3f}x  collective/ring={collective_avg / ring_avg:.3f}x"
        )
        print(f"{'=' * 70}\n")

    return abs_scatter_idx, remap_rows


def bench_reduce_scatter_unpermute(
    rank, world_size, topology, tokens_per_rank, hidden, topk, dtype, abs_scatter_idx, remap_rows, device, loop, warmup
):
    """Benchmark ring_reduce_scatter_ishmem_unpermute against:
    * Fallback: a manual gather/weighted-sum (same math as
      reference_unpermute_reduce_scatter) + dist.reduce_scatter_tensor.
    * Collective: dist.reduce_scatter_tensor alone (communication-only, no
      unpermute), isolating the raw collective cost.
    """
    num_tokens = tokens_per_rank * world_size

    generator = torch.Generator(device=device)
    generator.manual_seed(60261014 + rank)
    expert_output = torch.randn(remap_rows, hidden, dtype=dtype, device=device, generator=generator)

    weight_generator = torch.Generator(device=device)
    weight_generator.manual_seed(70261014)
    topk_weights = torch.rand(num_tokens, topk, dtype=torch.float32, device=device, generator=weight_generator)
    topk_weights /= topk_weights.sum(dim=1, keepdim=True)

    ring_output = torch.zeros(tokens_per_rank, hidden, dtype=dtype, device=device)

    def run_ring() -> None:
        torch.ops.symm_mem.ring_reduce_scatter_ishmem_unpermute(
            expert_output,
            ring_output,
            abs_scatter_idx,
            topk_weights,
            rank,
            world_size,
            topology.as_ints(),
            -1,  # num_wg_hint
        )

    ring_latencies = timed_loop(run_ring, loop, warmup, profile_tag="unpermute_rs", rank=rank)

    # --- Accuracy check: ring vs manual unpermute + reduce-scatter ---
    run_ring()
    torch.xpu.synchronize()
    ref_output = reference_unpermute_reduce_scatter(expert_output, abs_scatter_idx, topk_weights, world_size)
    max_diff = (ring_output.float() - ref_output.float()).abs().max().item()
    match = torch.allclose(ring_output, ref_output, atol=0.05, rtol=0.02)
    print(
        f"[Rank {rank}] ring_reduce_scatter_ishmem_unpermute accuracy: match={match} max_diff={max_diff:.6f}",
        flush=True,
    )
    assert match, f"ring_reduce_scatter_ishmem_unpermute mismatch on rank {rank}: max_diff={max_diff:.6f}"

    fallback_contribution = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=device)
    fallback_output = torch.zeros(tokens_per_rank, hidden, dtype=dtype, device=device)

    def run_fallback() -> None:
        fallback_contribution.zero_()
        for k in range(topk):
            slot = abs_scatter_idx[:, k].long()
            valid = slot >= 0
            fallback_contribution[valid] += expert_output[slot[valid]].float() * topk_weights[valid, k].unsqueeze(1)
        dist.reduce_scatter_tensor(fallback_output, fallback_contribution.to(dtype))

    fallback_latencies = timed_loop(run_fallback, loop, warmup, rank=rank)
    fallback_avg = print_latency_summary("fallback_unpermute_rs", fallback_latencies, rank)

    def run_collective() -> None:
        dist.reduce_scatter_tensor(fallback_output, fallback_contribution.to(dtype))

    collective_latencies = timed_loop(run_collective, loop, warmup, rank=rank)
    collective_avg = print_latency_summary("collective_reduce_scatter", collective_latencies, rank)

    ring_avg = print_latency_summary("ring_reduce_scatter_ishmem_unpermute", ring_latencies, rank)

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Unpermute + Reduce-Scatter Fusion]")
        print(
            f"  Expert output: dtype={expert_output.dtype} "
            f"element_size={expert_output.numel()} elements "
            f"size={expert_output.numel() * expert_output.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  Ring:       avg={ring_avg:.3f} ms  min={min(ring_latencies):.3f} ms  max={max(ring_latencies):.3f} ms"
        )
        print(
            f"  Fallback:   avg={fallback_avg:.3f} ms  "
            f"min={min(fallback_latencies):.3f} ms  max={max(fallback_latencies):.3f} ms"
        )
        print(
            f"  Collective: avg={collective_avg:.3f} ms  "
            f"min={min(collective_latencies):.3f} ms  max={max(collective_latencies):.3f} ms"
        )
        print(
            f"  Speedup: fallback/ring={fallback_avg / ring_avg:.3f}x  collective/ring={collective_avg / ring_avg:.3f}x"
        )
        print(f"{'=' * 70}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens-per-rank", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--port", type=int, default=29613)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--warmup", type=positive_int, default=int(os.getenv("RING_WARMUP", "10")))
    parser.add_argument("--repeat", type=positive_int, default=int(os.getenv("RING_REPEAT", "30")))
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="skip the dedicated accuracy checks (the benchmarks still assert accuracy inline)",
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="skip the performance benchmarks and only run the accuracy checks",
    )
    args = parser.parse_args()

    rank, world_size = init_distributed(args.port)
    topology = topology_for_world_size(world_size)
    _load_ishmem_collectives_ops()
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device("xpu", torch.xpu.current_device())
    loop = args.warmup + args.repeat

    # ring_allgather_ishmem_permute/ring_reduce_scatter_ishmem_unpermute are
    # dispatched directly via torch.ops.symm_mem (not through the
    # deep_symm.collectives wrappers), so the iSHMEM runtime must be
    # explicitly initialized with the process-group-wide unique ID here
    # (mirrors what ring_allgather_ishmem's wrapper does internally).
    _ensure_ishmem_runtime(dist.group.WORLD, torch.empty(1, dtype=dtype, device=device))

    try:
        abs_scatter_idx, remap_rows = None, None
        if not args.skip_correctness:
            abs_scatter_idx, remap_rows = run_permute_accuracy(
                rank, world_size, topology, args.tokens_per_rank, args.hidden, args.topk, dtype, device
            )
            dist.barrier()
            run_unpermute_reduce_scatter_accuracy(
                rank,
                world_size,
                topology,
                args.tokens_per_rank,
                args.hidden,
                args.topk,
                dtype,
                abs_scatter_idx,
                remap_rows,
                device,
            )
            dist.barrier()
            if rank == 0:
                print("test_ring_ishmem_permute PASSED", flush=True)

        if not args.skip_benchmarks:
            torch.xpu.synchronize()
            dist.barrier()
            torch.xpu.empty_cache()

            abs_scatter_idx, remap_rows = bench_allgather_permute(
                rank,
                world_size,
                topology,
                args.tokens_per_rank,
                args.hidden,
                args.topk,
                dtype,
                device,
                loop,
                args.warmup,
            )

            torch.xpu.synchronize()
            dist.barrier()
            torch.xpu.empty_cache()

            bench_reduce_scatter_unpermute(
                rank,
                world_size,
                topology,
                args.tokens_per_rank,
                args.hidden,
                args.topk,
                dtype,
                abs_scatter_idx,
                remap_rows,
                device,
                loop,
                args.warmup,
            )
    finally:
        dist.destroy_process_group()
        finalize_ring_ishmem()


if __name__ == "__main__":
    main()
