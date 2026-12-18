"""
Performance benchmark for SymmBuffer fusion APIs on XPU.

Benchmarks two SymmBuffer APIs:
1. SymmBuffer.allgather_local_permute_fusion (dispatch)
2. SymmBuffer.unpermute_reducescatter_fusion (combine)

Usage:
    torchrun --standalone --nproc-per-node=8 tests/test_symm_buffer_fusion_perf.py
    SYMM_TOKENS_PER_RANK=4096 SYMM_HIDDEN_SIZE=4096 SYMM_TOPK=8 SYMM_NUM_EXPERTS=192 \
        torchrun --standalone --nproc-per-node=2 tests/test_symm_buffer_fusion_perf.py
"""

import os
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as _init_torch_distributed
from test_ring_collectives_perf import make_ring_resources as _make_ring_resources

from deep_symm import env  # usort: skip
from deep_symm.moe_tp import SymmBuffer

# PIT / kineto profiling. Enable with PROFILE=1 to emit a per-rank Chrome trace
# for each benchmark (viewable in chrome://tracing or Perfetto).
ENABLE_PROFILE = os.getenv("PROFILE", "0").lower() not in (
    "0",
    "false",
    "no",
    "off",
)

TOKENS_PER_RANK = int(os.getenv("SYMM_TOKENS_PER_RANK", str(env.tokens_per_rank())))
HIDDEN_SIZE = int(os.getenv("SYMM_HIDDEN_SIZE", "2048"))
TOPK = int(os.getenv("SYMM_TOPK", "8"))
NUM_EXPERTS = int(os.getenv("SYMM_NUM_EXPERTS", "128"))
LOOP = int(os.getenv("SYMM_LOOP", "40"))
WARMUP = int(os.getenv("SYMM_WARMUP", "20"))
_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e4m3": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
}
HIDDEN_DTYPE = _DTYPE_MAP[os.getenv("SYMM_DTYPE", "bfloat16")]
RUN_RING_COLLECTIVES = os.getenv("RUN_RING_COLLECTIVES", "0") == "1"
RING_COLLECTIVE_ALGORITHM = os.getenv("RING_COLLECTIVE_ALGORITHM", "push").lower()
NATIVE_ONLY = os.getenv("SYMM_NATIVE_ONLY", "0") == "1"
if RING_COLLECTIVE_ALGORITHM not in ("push", "pull"):
    raise ValueError(f"RING_COLLECTIVE_ALGORITHM must be 'push' or 'pull'; got {RING_COLLECTIVE_ALGORITHM!r}")


def build_consistent_expert_output(canonical_src, abs_scatter_idx):
    flat_cpu = abs_scatter_idx.reshape(-1).long().cpu()
    if (
        flat_cpu.numel() != canonical_src.shape[0]
        or flat_cpu.min().item() != 0
        or flat_cpu.max().item() != flat_cpu.numel() - 1
        or torch.unique(flat_cpu).numel() != flat_cpu.numel()
    ):
        raise ValueError("abs_scatter_idx must be a permutation of the expert output rows")

    inverse_cpu = torch.empty_like(flat_cpu)
    inverse_cpu[flat_cpu] = torch.arange(flat_cpu.numel())
    return canonical_src.index_select(0, inverse_cpu.to(canonical_src.device))


def init_distributed():
    rank, world_size, _ = _init_torch_distributed("29525")
    return rank, world_size


def make_inputs(rank, world_size, device):
    num_tokens_per_rank = TOKENS_PER_RANK
    num_tokens = num_tokens_per_rank * world_size

    torch.manual_seed(1234 + rank)
    hidden_shard = torch.randn(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.bfloat16).to(HIDDEN_DTYPE)

    torch.manual_seed(42)
    global_topk_idx = torch.randint(0, NUM_EXPERTS, (num_tokens, TOPK), device=device, dtype=torch.int32)
    topk_idx = global_topk_idx[rank * num_tokens_per_rank : (rank + 1) * num_tokens_per_rank].clone()

    torch.manual_seed(777)
    global_topk_weights = torch.rand(num_tokens, TOPK, device=device, dtype=torch.float32)
    global_topk_weights = global_topk_weights / global_topk_weights.sum(dim=1, keepdim=True)
    topk_weights = global_topk_weights[rank * num_tokens_per_rank : (rank + 1) * num_tokens_per_rank].clone()

    return hidden_shard, topk_idx, global_topk_idx, topk_weights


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


def timed_loop(fn, loop, warmup, profile_tag=None, rank=0):
    """Run fn in a warmup+timed loop, return per-iteration latencies (ms).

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


def print_latency_summary(label, latencies, rank):
    avg = sum(latencies) / len(latencies)
    print(f"[{label} latency rank {rank}] {[f'{latency:.3f}' for latency in latencies]} ms")
    return avg


_RING_ALLGATHER_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)


def _ring_view(t):
    """Reinterpret a tensor to a dtype supported by ring_allgather (byte-preserving)."""
    if t.dtype in _RING_ALLGATHER_DTYPES:
        return t
    if t.element_size() == 1:
        return t.view(torch.uint8).view(torch.float8_e4m3fn)
    if t.element_size() == 2:
        return t.view(torch.bfloat16)
    if t.element_size() == 4:
        return t.view(torch.float32)
    raise ValueError(f"Unsupported ring dtype: {t.dtype}")


def _bench_ring_allgather(input_shard, reference, rank, world_size, group, device, label):
    """Benchmark ring_allgather vs a collective-populated `reference`; assert byte-equality."""
    label = f"{label}_{RING_COLLECTIVE_ALGORITHM}"
    input_1d = _ring_view(input_shard).contiguous().view(-1)
    ref_1d = _ring_view(reference).contiguous().view(-1)
    data_numel = input_1d.numel() * world_size
    workspace, ring_out, local_pad, rank_buffers_ptr, signal_pads_ptr = _make_ring_resources(
        group, rank, world_size, data_numel, input_1d.dtype, device
    )
    local_pad.zero_()
    workspace.barrier()

    iteration = [0]

    def run_ring():
        iteration[0] += 1
        torch.ops.deep_symm.ring_allgather(
            input_1d,
            rank_buffers_ptr,
            signal_pads_ptr,
            ring_out,
            rank,
            world_size,
            iteration[0],
            RING_COLLECTIVE_ALGORITHM,
        )

    latencies = timed_loop(run_ring, LOOP, WARMUP, rank=rank)

    run_ring()
    torch.xpu.synchronize()
    match = torch.equal(ring_out.view(torch.uint8), ref_1d.view(torch.uint8))
    print(f"[Rank {rank}] {label} accuracy: match={match}")
    assert match, f"{label} mismatch on rank {rank}"

    avg = print_latency_summary(label, latencies, rank)
    return latencies, avg


def _bench_ring_reduce_scatter(input_tensor, reference, rank, world_size, group, device, label):
    """Benchmark ring_reduce_scatter vs bf16 `reference`; assert allclose."""
    label = f"{label}_{RING_COLLECTIVE_ALGORITHM}"
    input_1d = input_tensor.contiguous().view(-1)
    chunk = input_1d.numel() // world_size
    workspace, acc, local_pad, rank_buffers_ptr, signal_pads_ptr = _make_ring_resources(
        group, rank, world_size, input_1d.numel(), input_1d.dtype, device
    )
    local_pad.zero_()
    workspace.barrier()
    output = torch.empty(chunk, dtype=input_1d.dtype, device=device)

    iteration = [0]

    def run_ring():
        iteration[0] += 1
        torch.ops.deep_symm.ring_reduce_scatter(
            input_1d,
            rank_buffers_ptr,
            signal_pads_ptr,
            acc,
            output,
            rank,
            world_size,
            iteration[0],
            RING_COLLECTIVE_ALGORITHM,
        )

    latencies = timed_loop(run_ring, LOOP, WARMUP, rank=rank)

    run_ring()
    torch.xpu.synchronize()
    ring_out = output.view(reference.shape)
    max_diff = (ring_out.float() - reference.float()).abs().max().item()
    match = torch.allclose(ring_out, reference, atol=1e-2, rtol=5e-2)
    print(f"[Rank {rank}] {label} accuracy: match={match} max_diff={max_diff:.6f}")
    assert match, f"{label} mismatch on rank {rank}: max_diff={max_diff:.6f}"

    avg = print_latency_summary(label, latencies, rank)
    return latencies, avg


def _bench_native_allgather_permute(
    sbuf,
    hidden_shard,
    topk_weights,
    gathered,
    scatter_idx,
    reference,
    weights_reference,
    rank,
    world_size,
):
    data_numel = hidden_shard.numel() * world_size
    if sbuf._ring_local_data is None:
        ring_workspace, gather_out, local_pad, rank_buffers_ptr, signal_pads_ptr = _make_ring_resources(
            sbuf.group,
            rank,
            world_size,
            data_numel,
            hidden_shard.dtype,
            hidden_shard.device,
        )
    else:
        ring_workspace = sbuf.workspace
        local_pad = sbuf._ring_local_pad
        if hidden_shard.dtype == sbuf.combine_reduce_type:
            gather_out = sbuf._ring_local_data[:data_numel]
        else:
            gather_out = sbuf.workspace.get_buffer(
                sbuf.rank_idx,
                (data_numel,),
                hidden_shard.dtype,
                storage_offset=0,
            )
        rank_buffers_ptr = sbuf._ring_rank_buffers_ptr
        signal_pads_ptr = sbuf._ring_signal_pads_ptr
    local_pad.zero_()
    ring_workspace.barrier()
    push_out = torch.empty_like(reference)
    pull_out = torch.empty_like(reference)
    push_weights = torch.empty_like(weights_reference)
    pull_weights = torch.empty_like(weights_reference)
    push_iteration = [2_000_000]
    pull_iteration = [3_000_000]

    def run(remap, gathered_weights, counter, algorithm):
        counter[0] += 1
        torch.ops.symm_mem.ring_allgather_permute(
            hidden_shard,
            rank_buffers_ptr,
            signal_pads_ptr,
            gather_out,
            remap,
            scatter_idx,
            rank,
            world_size,
            counter[0],
            sbuf._weights_rank_ptrs,
            gathered_weights,
            sbuf.num_topk,
            None,
            None,
            None,
            0,
            topk_weights,
            algorithm,
        )

    push_latencies = timed_loop(
        lambda: run(push_out, push_weights, push_iteration, "push"),
        LOOP,
        WARMUP,
        rank=rank,
    )
    pull_latencies = timed_loop(
        lambda: run(pull_out, pull_weights, pull_iteration, "pull"),
        LOOP,
        WARMUP,
        rank=rank,
    )

    run(push_out, push_weights, push_iteration, "push")
    torch.xpu.synchronize()
    dist.barrier()
    push_match = torch.equal(push_out, reference) and torch.equal(push_weights, weights_reference)
    run(pull_out, pull_weights, pull_iteration, "pull")
    torch.xpu.synchronize()
    dist.barrier()
    pull_match = (
        torch.equal(pull_out, reference)
        and torch.equal(pull_weights, weights_reference)
        and torch.equal(gather_out.view_as(gathered), gathered)
    )
    ok = torch.tensor(int(push_match and pull_match), dtype=torch.int32, device=hidden_shard.device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    print(f"[Rank {rank}] native allgather_permute: push_match={push_match} pull_match={pull_match}")
    assert ok.item(), "native allgather_permute push/pull mismatch"
    return (
        print_latency_summary("ring_allgather_permute_push", push_latencies, rank),
        print_latency_summary("ring_allgather_permute_pull", pull_latencies, rank),
    )


def _bench_native_reduce_scatter_unpermute(
    expert_output, scatter_idx, weights, reference, rank, world_size, group, device
):
    data_numel = reference.numel() * world_size
    workspace, acc, local_pad, rank_buffers_ptr, signal_pads_ptr = _make_ring_resources(
        group, rank, world_size, data_numel, expert_output.dtype, device
    )
    local_pad.zero_()
    workspace.barrier()
    push_out = torch.empty_like(reference)
    pull_out = torch.empty_like(reference)
    push_iteration = [4_000_000]
    pull_iteration = [5_000_000]

    def run(output, counter, algorithm):
        counter[0] += 1
        torch.ops.symm_mem.ring_reduce_scatter_unpermute(
            expert_output,
            rank_buffers_ptr,
            signal_pads_ptr,
            acc,
            output,
            scatter_idx,
            weights,
            rank,
            world_size,
            counter[0],
            -1,
            algorithm,
        )

    push_latencies = timed_loop(
        lambda: run(push_out, push_iteration, "push"),
        LOOP,
        WARMUP,
        rank=rank,
    )
    pull_latencies = timed_loop(
        lambda: run(pull_out, pull_iteration, "pull"),
        LOOP,
        WARMUP,
        rank=rank,
    )
    run(push_out, push_iteration, "push")
    torch.xpu.synchronize()
    dist.barrier()
    run(pull_out, pull_iteration, "pull")
    torch.xpu.synchronize()
    dist.barrier()
    push_diff = (push_out.float() - reference.float()).abs().max().item()
    pull_diff = (pull_out.float() - reference.float()).abs().max().item()
    push_match = torch.allclose(push_out, reference, atol=1e-2, rtol=5e-2)
    pull_match = torch.allclose(pull_out, reference, atol=1e-2, rtol=5e-2)
    ok = torch.tensor(int(push_match and pull_match), dtype=torch.int32, device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    print(
        f"[Rank {rank}] native reduce_scatter_unpermute: push_match={push_match} pull_match={pull_match} "
        f"push_max_diff={push_diff:.6f} pull_max_diff={pull_diff:.6f}"
    )
    assert ok.item(), "native reduce_scatter_unpermute push/pull mismatch"
    return (
        print_latency_summary("ring_reduce_scatter_unpermute_push", push_latencies, rank),
        print_latency_summary("ring_reduce_scatter_unpermute_pull", pull_latencies, rank),
    )


# ---------------------------------------------------------------------------
# Allgather + local permute fusion benchmark
# ---------------------------------------------------------------------------


def bench_allgather_permute_fusion(
    sbuf, hidden_shard, topk_idx, topk_weights, global_topk_idx, rank, world_size, device
):
    num_tokens_per_rank = TOKENS_PER_RANK
    num_tokens = num_tokens_per_rank * world_size
    group = dist.group.WORLD

    # Pre-allocate SymmBuffer outputs
    remap_symm = torch.empty((num_tokens * TOPK, HIDDEN_SIZE), device=device, dtype=hidden_shard.dtype)

    # --- SymmBuffer API ---
    symm_handle = None

    def run_symm():
        nonlocal symm_handle
        _, symm_handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_shard,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap_symm,
        )

    symm_latencies = timed_loop(run_symm, LOOP, WARMUP, profile_tag="allgather_permute", rank=rank)

    # --- Accuracy check: SymmBuffer vs all_gather + local_permute_copy_ ---
    run_symm()
    torch.xpu.synchronize()
    gathered = torch.empty(num_tokens, HIDDEN_SIZE, device=hidden_shard.device, dtype=hidden_shard.dtype)
    dist.all_gather_into_tensor(gathered, hidden_shard, group=group)
    ref_dispatch = torch.empty_like(remap_symm)
    torch.ops.symm_mem.local_permute_copy_(gathered, symm_handle.abs_scatter_idx.contiguous(), 0, ref_dispatch)
    dispatch_match = torch.equal(remap_symm, ref_dispatch)
    print(
        f"[Rank {rank}] allgather_permute accuracy: "
        f"match={dispatch_match}"
        + (
            f" max_diff={(remap_symm.float() - ref_dispatch.float()).abs().max().item():.6f}"
            if not dispatch_match
            else ""
        )
    )
    assert dispatch_match, (
        f"allgather_permute mismatch on rank {rank}: "
        f"max_diff={(remap_symm.float() - ref_dispatch.float()).abs().max().item():.6f}"
    )
    native_push_avg, native_pull_avg = _bench_native_allgather_permute(
        sbuf,
        hidden_shard,
        topk_weights,
        gathered,
        symm_handle.abs_scatter_idx.contiguous(),
        ref_dispatch,
        symm_handle.global_topk_weights.clone(),
        rank,
        world_size,
    )
    if NATIVE_ONLY:
        return symm_handle

    fallback_gathered = torch.empty(num_tokens, HIDDEN_SIZE, device=device, dtype=hidden_shard.dtype)
    fallback_remap = torch.empty_like(remap_symm)

    def run_fallback():
        dist.all_gather_into_tensor(fallback_gathered, hidden_shard, group=group)
        torch.ops.symm_mem.local_permute_copy_(
            fallback_gathered,
            symm_handle.abs_scatter_idx.contiguous(),
            0,
            fallback_remap,
        )

    fallback_latencies = timed_loop(run_fallback, LOOP, WARMUP, rank=rank)
    fallback_avg = print_latency_summary("fallback_allgather_permute", fallback_latencies, rank)

    def run_collective_allgather():
        dist.all_gather_into_tensor(fallback_gathered, hidden_shard, group=group)

    collective_allgather_latencies = timed_loop(run_collective_allgather, LOOP, WARMUP, rank=rank)
    collective_allgather_avg = print_latency_summary(
        "collective_allgather",
        collective_allgather_latencies,
        rank,
    )

    ring_latencies, ring_avg = None, None
    if RUN_RING_COLLECTIVES:
        dist.all_gather_into_tensor(fallback_gathered, hidden_shard, group=group)
        ring_latencies, ring_avg = _bench_ring_allgather(
            hidden_shard, fallback_gathered, rank, world_size, group, device, "ring_allgather"
        )

    avg_symm = print_latency_summary("SymmBuffer.allgather_permute", symm_latencies, rank)

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Allgather + Permute Fusion]")
        print(
            f"  Hidden: dtype={hidden_shard.dtype} "
            f"element_size={hidden_shard.numel()} elements "
            f"size={hidden_shard.numel() * hidden_shard.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  SymmBuffer:  avg={avg_symm:.3f} ms  min={min(symm_latencies):.3f} ms  max={max(symm_latencies):.3f} ms"
        )
        print(
            f"  Fallback:    avg={fallback_avg:.3f} ms  "
            f"min={min(fallback_latencies):.3f} ms  max={max(fallback_latencies):.3f} ms"
        )
        print(
            f"  Collective:  avg={collective_allgather_avg:.3f} ms  "
            f"min={min(collective_allgather_latencies):.3f} ms  "
            f"max={max(collective_allgather_latencies):.3f} ms"
        )
        if ring_latencies is not None:
            print(
                f"  Ring ({RING_COLLECTIVE_ALGORITHM}): avg={ring_avg:.3f} ms  "
                f"min={min(ring_latencies):.3f} ms  max={max(ring_latencies):.3f} ms"
            )
        print(
            f"  Native fused push/pull: {native_push_avg:.3f}/{native_pull_avg:.3f} ms  "
            f"push/pull={native_push_avg / native_pull_avg:.3f}x"
        )
        print(f"{'=' * 70}\n")

    return symm_handle


# ---------------------------------------------------------------------------
# Unpermute + reduce-scatter fusion benchmark
# ---------------------------------------------------------------------------


def bench_unpermute_reducescatter_fusion(sbuf, global_topk_weights, symm_handle, rank, world_size, device):
    num_tokens_per_rank = TOKENS_PER_RANK
    num_tokens = num_tokens_per_rank * world_size

    torch.manual_seed(2026)
    canonical_src = torch.randn(num_tokens * TOPK, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)
    expert_output_symm = build_consistent_expert_output(canonical_src, symm_handle.abs_scatter_idx)

    # --- SymmBuffer API ---
    output_symm = torch.zeros(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)

    def run_symm():
        sbuf.unpermute_reducescatter_fusion(
            expert_output=expert_output_symm,
            handle=symm_handle,
            output=output_symm,
        )

    symm_latencies = timed_loop(run_symm, LOOP, WARMUP, profile_tag="unpermute_rs", rank=rank)

    # --- Accuracy check: reference unpermute + reduce-scatter (+ shared) ---
    run_symm()
    torch.xpu.synchronize()

    gt_start = rank * num_tokens_per_rank
    gt_end = (rank + 1) * num_tokens_per_rank
    scatter_local = symm_handle.abs_scatter_idx[gt_start:gt_end].long()
    weights_local = symm_handle.global_topk_weights[gt_start:gt_end].float()

    ref = torch.zeros(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.float32)
    eo_f = expert_output_symm.float()
    for k in range(TOPK):
        rows = scatter_local[:, k]
        w = weights_local[:, k].unsqueeze(1)
        valid = (rows >= 0).unsqueeze(1)
        gathered = eo_f[rows.clamp(min=0)]
        ref += torch.where(valid, w * gathered, torch.zeros_like(gathered))
    # expert_output is identical across ranks (shared seed) -> summed world_size times.
    ref *= world_size
    ref = ref.to(output_symm.dtype)

    max_diff = (output_symm.float() - ref.float()).abs().max().item()
    # bfloat16-appropriate tolerance: the fused ring kernel stores intermediate
    # partial sums and the final result in bf16, so it differs from the fp32
    # reference by up to ~1 bf16 ULP. That error is purely *relative* (bf16 keeps
    # ~8 mantissa bits), and here it appears on large-magnitude elements, so it is
    # covered by rtol. Keep atol tight (fp32-ish floor) so near-zero elements are
    # still checked strictly and real logic bugs (O(1)+ errors) remain caught.
    combine_match = torch.allclose(output_symm, ref, atol=1e-2, rtol=5e-2)
    print(f"[Rank {rank}] unpermute_rs accuracy: match={combine_match} max_diff={max_diff:.6f}")
    assert combine_match, f"unpermute_rs mismatch on rank {rank}: max_diff={max_diff:.6f}"
    native_push_avg, native_pull_avg = _bench_native_reduce_scatter_unpermute(
        expert_output_symm,
        symm_handle.abs_scatter_idx.contiguous(),
        symm_handle.global_topk_weights.contiguous(),
        ref,
        rank,
        world_size,
        dist.group.WORLD,
        device,
    )
    if NATIVE_ONLY:
        return

    fallback_contribution = torch.empty(num_tokens, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)
    fallback_output = torch.empty(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)

    def run_fallback():
        torch.ops.symm_mem.local_unpermute_copy_(
            expert_output_symm,
            symm_handle.abs_scatter_idx.contiguous(),
            symm_handle.global_topk_weights.contiguous(),
            0,
            num_tokens,
            fallback_contribution,
        )
        dist.reduce_scatter_tensor(
            fallback_output,
            fallback_contribution,
            group=dist.group.WORLD,
        )

    fallback_latencies = timed_loop(run_fallback, LOOP, WARMUP, rank=rank)
    fallback_avg = print_latency_summary("fallback_unpermute_rs", fallback_latencies, rank)

    def run_collective_reduce_scatter():
        dist.reduce_scatter_tensor(
            fallback_output,
            fallback_contribution,
            group=dist.group.WORLD,
        )

    collective_reduce_scatter_latencies = timed_loop(run_collective_reduce_scatter, LOOP, WARMUP, rank=rank)
    collective_reduce_scatter_avg = print_latency_summary(
        "collective_reduce_scatter",
        collective_reduce_scatter_latencies,
        rank,
    )

    ring_latencies, ring_avg = None, None
    if RUN_RING_COLLECTIVES:
        dist.reduce_scatter_tensor(fallback_output, fallback_contribution, group=dist.group.WORLD)
        ring_latencies, ring_avg = _bench_ring_reduce_scatter(
            fallback_contribution, fallback_output, rank, world_size, dist.group.WORLD, device, "ring_reduce_scatter"
        )

    avg_symm = print_latency_summary("SymmBuffer.unpermute_rs", symm_latencies, rank)

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Unpermute + Reduce-Scatter Fusion]")
        print(
            f"  Expert output: dtype={expert_output_symm.dtype} "
            f"element_size={expert_output_symm.numel()} elements "
            f"size={expert_output_symm.numel() * expert_output_symm.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  SymmBuffer:  avg={avg_symm:.3f} ms  min={min(symm_latencies):.3f} ms  max={max(symm_latencies):.3f} ms"
        )
        print(
            f"  Fallback:    avg={fallback_avg:.3f} ms  "
            f"min={min(fallback_latencies):.3f} ms  max={max(fallback_latencies):.3f} ms"
        )
        print(
            f"  Collective:  avg={collective_reduce_scatter_avg:.3f} ms  "
            f"min={min(collective_reduce_scatter_latencies):.3f} ms  "
            f"max={max(collective_reduce_scatter_latencies):.3f} ms"
        )
        if ring_latencies is not None:
            print(
                f"  Ring ({RING_COLLECTIVE_ALGORITHM}): avg={ring_avg:.3f} ms  "
                f"min={min(ring_latencies):.3f} ms  max={max(ring_latencies):.3f} ms"
            )
        print(
            f"  Native fused push/pull: {native_push_avg:.3f}/{native_pull_avg:.3f} ms  "
            f"push/pull={native_push_avg / native_pull_avg:.3f}x"
        )
        print(f"{'=' * 70}\n")


# ---------------------------------------------------------------------------
# FP8 dispatch (no scale) + BF16 reduce-scatter combine benchmark
# ---------------------------------------------------------------------------


def bench_fp8_dispatch_bf16_combine(
    sbuf,
    hidden_shard_fp8,
    topk_idx,
    topk_weights,
    rank,
    world_size,
    device,
):
    """Benchmark allgather fusion with FP8 dispatch (no scale) + BF16 combine.

    Covers the case where the MoE dispatch path allgathers fp8 hidden states
    without per-token scale, while the combine reduce-scatter stays in bf16.
    """
    num_tokens_per_rank = TOKENS_PER_RANK
    num_tokens = num_tokens_per_rank * world_size
    group = dist.group.WORLD

    remap_fp8 = torch.empty((num_tokens * TOPK, HIDDEN_SIZE), device=device, dtype=torch.float8_e4m3fn)
    symm_handle = None

    def run_dispatch():
        nonlocal symm_handle, remap_fp8
        remap_fp8, symm_handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_shard_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap_fp8,
        )

    dispatch_latencies = timed_loop(run_dispatch, LOOP, WARMUP)

    # --- Accuracy check: dispatch ---
    run_dispatch()
    torch.xpu.synchronize()
    gathered_fp8 = torch.empty(num_tokens, HIDDEN_SIZE, device=device, dtype=torch.float8_e4m3fn)
    dist.all_gather_into_tensor(gathered_fp8, hidden_shard_fp8, group=group)
    # local_permute_copy_ does not support FP8 natively; reinterpret as int8
    # (same 1-byte width) so the kernel copies the raw bit pattern unchanged.
    ref_remap_i8 = torch.empty(num_tokens * TOPK, HIDDEN_SIZE, device=device, dtype=torch.int8)
    torch.ops.symm_mem.local_permute_copy_(
        gathered_fp8.view(torch.int8),
        symm_handle.abs_scatter_idx.contiguous(),
        0,
        ref_remap_i8,
    )
    ref_remap = ref_remap_i8.view(torch.float8_e4m3fn)
    dispatch_match = torch.equal(remap_fp8, ref_remap)
    print(f"[Rank {rank}] fp8_dispatch_no_scale accuracy: match={dispatch_match}")
    assert dispatch_match, f"fp8_dispatch_no_scale mismatch on rank {rank}"

    avg_dispatch = print_latency_summary("SymmBuffer.allgather_permute_fp8_no_scale", dispatch_latencies, rank)

    fallback_gathered_fp8 = torch.empty(num_tokens, HIDDEN_SIZE, device=device, dtype=torch.float8_e4m3fn)
    fallback_remap_i8 = torch.empty(num_tokens * TOPK, HIDDEN_SIZE, device=device, dtype=torch.int8)

    def run_dispatch_fallback():
        dist.all_gather_into_tensor(fallback_gathered_fp8, hidden_shard_fp8, group=group)
        torch.ops.symm_mem.local_permute_copy_(
            fallback_gathered_fp8.view(torch.int8),
            symm_handle.abs_scatter_idx.contiguous(),
            0,
            fallback_remap_i8,
        )

    fallback_dispatch_latencies = timed_loop(run_dispatch_fallback, LOOP, WARMUP, rank=rank)
    fallback_dispatch_avg = print_latency_summary(
        "fallback_allgather_permute_fp8_no_scale",
        fallback_dispatch_latencies,
        rank,
    )

    def run_collective_allgather_fp8():
        dist.all_gather_into_tensor(fallback_gathered_fp8, hidden_shard_fp8, group=group)

    collective_allgather_latencies = timed_loop(run_collective_allgather_fp8, LOOP, WARMUP, rank=rank)
    collective_allgather_avg = print_latency_summary(
        "collective_allgather_fp8",
        collective_allgather_latencies,
        rank,
    )

    ring_ag_latencies, ring_ag_avg = None, None
    if RUN_RING_COLLECTIVES:
        dist.all_gather_into_tensor(fallback_gathered_fp8, hidden_shard_fp8, group=group)
        ring_ag_latencies, ring_ag_avg = _bench_ring_allgather(
            hidden_shard_fp8, fallback_gathered_fp8, rank, world_size, group, device, "ring_allgather_fp8"
        )

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Allgather + Permute Fusion — FP8 dispatch, no scale]")
        print(
            f"  Hidden: dtype={hidden_shard_fp8.dtype} "
            f"element_size={hidden_shard_fp8.numel()} elements "
            f"size={hidden_shard_fp8.numel() * hidden_shard_fp8.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  SymmBuffer:  avg={avg_dispatch:.3f} ms  "
            f"min={min(dispatch_latencies):.3f} ms  max={max(dispatch_latencies):.3f} ms"
        )
        print(
            f"  Fallback:    avg={fallback_dispatch_avg:.3f} ms  "
            f"min={min(fallback_dispatch_latencies):.3f} ms  "
            f"max={max(fallback_dispatch_latencies):.3f} ms"
        )
        print(
            f"  Collective:  avg={collective_allgather_avg:.3f} ms  "
            f"min={min(collective_allgather_latencies):.3f} ms  "
            f"max={max(collective_allgather_latencies):.3f} ms"
        )
        if ring_ag_latencies is not None:
            print(
                f"  Ring:        avg={ring_ag_avg:.3f} ms  "
                f"min={min(ring_ag_latencies):.3f} ms  max={max(ring_ag_latencies):.3f} ms"
            )
        print(f"{'=' * 70}\n")

    torch.xpu.synchronize()
    dist.barrier()

    # --- BF16 combine ---
    # Simulate expert output: dequantise FP8 → BF16 (as a real MoE would).
    expert_output_bf16 = remap_fp8.to(torch.bfloat16)
    output_bf16 = torch.zeros(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)

    def run_combine():
        sbuf.unpermute_reducescatter_fusion(
            expert_output=expert_output_bf16,
            handle=symm_handle,
            output=output_bf16,
        )

    combine_latencies = timed_loop(run_combine, LOOP, WARMUP)

    # --- Accuracy check: combine ---
    run_combine()
    torch.xpu.synchronize()
    gt_start = rank * num_tokens_per_rank
    gt_end = (rank + 1) * num_tokens_per_rank
    scatter_local = symm_handle.abs_scatter_idx[gt_start:gt_end].long()
    weights_local = symm_handle.global_topk_weights[gt_start:gt_end].float()

    ref = torch.zeros(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.float32)
    eo_f = expert_output_bf16.float()
    for k in range(TOPK):
        rows = scatter_local[:, k]
        w = weights_local[:, k].unsqueeze(1)
        valid = (rows >= 0).unsqueeze(1)
        gathered = eo_f[rows.clamp(min=0)]
        ref += torch.where(valid, w * gathered, torch.zeros_like(gathered))
    ref *= world_size
    ref = ref.to(output_bf16.dtype)

    max_diff = (output_bf16.float() - ref.float()).abs().max().item()
    combine_match = torch.allclose(output_bf16, ref, atol=1e-2, rtol=5e-2)
    print(f"[Rank {rank}] fp8_dispatch_bf16_combine accuracy: match={combine_match} max_diff={max_diff:.6f}")
    assert combine_match, f"fp8_dispatch_bf16_combine mismatch on rank {rank}: max_diff={max_diff:.6f}"

    avg_combine = print_latency_summary("SymmBuffer.unpermute_rs_bf16_after_fp8", combine_latencies, rank)

    fallback_contribution = torch.empty(num_tokens, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)
    fallback_output = torch.empty(num_tokens_per_rank, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)

    def run_combine_fallback():
        torch.ops.symm_mem.local_unpermute_copy_(
            expert_output_bf16,
            symm_handle.abs_scatter_idx.contiguous(),
            symm_handle.global_topk_weights.contiguous(),
            0,
            num_tokens,
            fallback_contribution,
        )
        dist.reduce_scatter_tensor(
            fallback_output,
            fallback_contribution,
            group=group,
        )

    fallback_combine_latencies = timed_loop(run_combine_fallback, LOOP, WARMUP, rank=rank)
    fallback_combine_avg = print_latency_summary(
        "fallback_unpermute_rs_bf16_after_fp8",
        fallback_combine_latencies,
        rank,
    )

    def run_collective_reduce_scatter():
        dist.reduce_scatter_tensor(
            fallback_output,
            fallback_contribution,
            group=group,
        )

    collective_reduce_scatter_latencies = timed_loop(run_collective_reduce_scatter, LOOP, WARMUP, rank=rank)
    collective_reduce_scatter_avg = print_latency_summary(
        "collective_reduce_scatter_bf16_after_fp8",
        collective_reduce_scatter_latencies,
        rank,
    )

    ring_rs_latencies, ring_rs_avg = None, None
    if RUN_RING_COLLECTIVES:
        dist.reduce_scatter_tensor(fallback_output, fallback_contribution, group=group)
        ring_rs_latencies, ring_rs_avg = _bench_ring_reduce_scatter(
            fallback_contribution,
            fallback_output,
            rank,
            world_size,
            group,
            device,
            "ring_reduce_scatter_bf16_after_fp8",
        )

    if rank == 0:
        print(f"\n{'=' * 70}")
        print("[Unpermute + Reduce-Scatter — BF16 combine after FP8 dispatch]")
        print(
            f"  Expert output: dtype={expert_output_bf16.dtype} "
            f"element_size={expert_output_bf16.numel()} elements "
            f"size={expert_output_bf16.numel() * expert_output_bf16.element_size() / (1024 * 1024):.2f} MB"
        )
        print(
            f"  SymmBuffer:  avg={avg_combine:.3f} ms  "
            f"min={min(combine_latencies):.3f} ms  max={max(combine_latencies):.3f} ms"
        )
        print(
            f"  Fallback:    avg={fallback_combine_avg:.3f} ms  "
            f"min={min(fallback_combine_latencies):.3f} ms  "
            f"max={max(fallback_combine_latencies):.3f} ms"
        )
        print(
            f"  Collective:  avg={collective_reduce_scatter_avg:.3f} ms  "
            f"min={min(collective_reduce_scatter_latencies):.3f} ms  "
            f"max={max(collective_reduce_scatter_latencies):.3f} ms"
        )
        if ring_rs_latencies is not None:
            print(
                f"  Ring:        avg={ring_rs_avg:.3f} ms  "
                f"min={min(ring_rs_latencies):.3f} ms  max={max(ring_rs_latencies):.3f} ms"
            )
        print(f"{'=' * 70}\n")


def main():
    rank, world_size = init_distributed()
    device = "xpu"

    hidden_shard, topk_idx, global_topk_idx, topk_weights = make_inputs(rank, world_size, device)

    # Reconstruct global topk_weights
    torch.manual_seed(777)
    global_topk_weights = torch.rand(TOKENS_PER_RANK * world_size, TOPK, device=device, dtype=torch.float32)
    global_topk_weights = global_topk_weights / global_topk_weights.sum(dim=1, keepdim=True)

    sbuf = SymmBuffer(
        group=dist.group.WORLD,
        num_max_tokens_per_rank=TOKENS_PER_RANK,
        hidden=HIDDEN_SIZE,
        num_topk=TOPK,
    )

    # Benchmark 1: allgather + permute fusion
    symm_handle = bench_allgather_permute_fusion(
        sbuf,
        hidden_shard,
        topk_idx,
        topk_weights,
        global_topk_idx,
        rank,
        world_size,
        device,
    )

    torch.xpu.synchronize()
    dist.barrier()
    torch.xpu.empty_cache()

    # Benchmark 2: unpermute + reduce-scatter fusion
    bench_unpermute_reducescatter_fusion(
        sbuf,
        global_topk_weights,
        symm_handle,
        rank,
        world_size,
        device,
    )

    torch.xpu.synchronize()
    dist.barrier()
    torch.xpu.empty_cache()

    if not NATIVE_ONLY:
        # Benchmark 3: FP8 dispatch (no scale) + BF16 combine
        hidden_shard_fp8 = hidden_shard.to(torch.float8_e4m3fn)
        bench_fp8_dispatch_bf16_combine(
            sbuf,
            hidden_shard_fp8,
            topk_idx,
            topk_weights,
            rank,
            world_size,
            device,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
