"""
Accuracy and performance comparison for the native ring collectives.

Usage:
    mpirun -n 4 env SYMM_TOKENS_PER_RANK=896 SYMM_HIDDEN_SIZE=4096 \
        python -u tests/test_ring_collectives_perf.py
"""

import ctypes  # noqa: I001
import os
from contextlib import nullcontext
from datetime import timedelta

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import deep_symm._C  # noqa: F401
from deep_symm import env

# PIT / kineto profiling. Enable with PROFILE=1 to emit per-rank Chrome traces
# for each timed benchmark section.
ENABLE_PROFILE = os.getenv("PROFILE", "0").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
TOKENS_PER_RANK = int(os.getenv("SYMM_TOKENS_PER_RANK", "896"))
HIDDEN_SIZE = int(os.getenv("SYMM_HIDDEN_SIZE", "4096"))
LOOP = int(os.getenv("SYMM_LOOP", "40"))
WARMUP = int(os.getenv("SYMM_WARMUP", "20"))
_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
# NOTE: this module is also imported by other tests (e.g. test_symm_buffer_fusion_perf.py)
# just to reuse `make_ring_resources`. Those callers may set SYMM_DTYPE to values ring_
# collectives don't support (e.g. float8_e4m3 for the SymmBuffer HY3 FP8 case), so we
# defer strict validation to `main()` where a DTYPE is actually needed.
DTYPE_NAME = os.getenv("SYMM_DTYPE", "bfloat16")
DTYPE = _DTYPE_MAP.get(DTYPE_NAME, torch.bfloat16)

_RING_MAX_WG = 256
_RING_PAD_ALIGNMENT = 128


def init_distributed():
    master_addr = os.getenv("MASTER_ADDR", "localhost")
    master_port = os.getenv("MASTER_PORT", "29540")
    env.setup_distributed_env(master_addr=master_addr, master_port=master_port)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if rank >= torch.xpu.device_count():
        raise RuntimeError(f"rank {rank} has no matching XPU; found {torch.xpu.device_count()} devices")
    torch.xpu.set_device(rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="xccl",
            device_id=torch.device("xpu", rank),
            timeout=timedelta(minutes=2),
        )
    if world_size < 2:
        raise RuntimeError("ring collective test requires at least two ranks")
    return rank, world_size, f"xpu:{rank}"


def make_ring_resources(group, rank, world_size, data_numel, dtype, device):
    elem_size = torch.empty((), dtype=dtype).element_size()
    data_bytes = data_numel * elem_size
    pad_offset_bytes = (data_bytes + _RING_PAD_ALIGNMENT - 1) // _RING_PAD_ALIGNMENT * _RING_PAD_ALIGNMENT
    pad_slots = max(world_size * _RING_MAX_WG, 1024, int(os.getenv("RING_PAD_SLOTS", "0")))
    workspace = symm_mem.get_symm_mem_workspace(
        group.group_name,
        min_size=pad_offset_bytes + pad_slots * torch.empty((), dtype=torch.int32).element_size(),
    )

    data_ptrs = []
    pad_ptrs = []
    local_data = None
    local_pad = None
    for peer in range(world_size):
        data = workspace.get_buffer(peer, (data_numel,), dtype, storage_offset=0)
        pad = workspace.get_buffer(
            peer,
            (pad_slots,),
            torch.int32,
            storage_offset=pad_offset_bytes // torch.empty((), dtype=torch.int32).element_size(),
        )
        data_ptrs.append(data.data_ptr())
        pad_ptrs.append(pad.data_ptr())
        if peer == rank:
            local_data = data
            local_pad = pad

    def pointer_tensor(ptrs):
        return torch.tensor(
            [ctypes.c_int64(ptr).value for ptr in ptrs],
            dtype=torch.int64,
            device=device,
        )

    return workspace, local_data, local_pad, pointer_tensor(data_ptrs), pointer_tensor(pad_ptrs)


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


def timed_loop(fn, loop=LOOP + WARMUP, warmup=WARMUP, profile_tag=None, rank=0):
    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    dist.barrier()
    prof = make_profiler()
    with prof:
        for index in range(loop):
            if index >= warmup:
                begin_events[index].record()
            fn()
            if index >= warmup:
                end_events[index].record()
        torch.xpu.synchronize()
    dist.barrier()

    if ENABLE_PROFILE and profile_tag is not None:
        trace_path = f"./profile_kineto_trace_{profile_tag}_rank{rank}.json"
        prof.export_chrome_trace(trace_path)
        print(f"[Rank {rank}] exported kineto trace -> {trace_path}", flush=True)

    return [begin_events[index].elapsed_time(end_events[index]) for index in range(warmup, loop)]


def max_rank_average(latencies, device):
    value = torch.tensor(sum(latencies) / len(latencies), dtype=torch.float64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def print_comparison(name, latencies_by_impl, device, rank):
    """Print a table of avg latencies (max across ranks) for each implementation.

    latencies_by_impl: dict mapping implementation name -> list of per-iteration latencies.
    Speedups are reported as ``collective`` divided by every other implementation
    (i.e. collective/<impl>), so values > 1 mean the impl is faster than the collective.
    """
    avgs = {impl: max_rank_average(lat, device) for impl, lat in latencies_by_impl.items()}
    if rank == 0:
        parts = [f"{impl}={avg:.3f} ms" for impl, avg in avgs.items()]
        collective_avg = avgs.get("collective")
        if collective_avg:
            for impl, avg in avgs.items():
                if impl == "collective":
                    continue
                parts.append(f"collective/{impl}={collective_avg / avg:.3f}x")
        if "push" in avgs and "pull" in avgs:
            parts.append(f"push/pull={avgs['push'] / avgs['pull']:.3f}x")
        print(f"{name}: " + "  ".join(parts), flush=True)
    return avgs


def benchmark_allgather(resources, rank, world_size, chunk, device, size_mb):
    workspace, output, local_pad, rank_buffers_ptr, signal_pads_ptr = resources
    torch.manual_seed(1234 + rank)
    input_shard = torch.randn(chunk, dtype=DTYPE, device=device)
    reference = torch.empty(chunk * world_size, dtype=DTYPE, device=device)
    local_output = torch.empty(chunk * world_size, dtype=DTYPE, device=device)
    local_output_2d = local_output.view(world_size, chunk)
    # Local (non-ring) allgather uses the kernel `torch.ops.symm_mem.allgather`,
    # which reads each peer's shard from the first `chunk` elements of their
    # symmetric buffer. So each rank publishes its shard into offset 0 of its
    # own symmetric slot before the kernel launches.
    symm_input_slot = output.view(world_size, chunk)[0]
    push_iteration = 0
    pull_iteration = 1_000_000

    local_pad.zero_()
    workspace.barrier()

    def run_push():
        nonlocal push_iteration
        push_iteration += 1
        torch.ops.deep_symm.ring_allgather(
            input_shard,
            rank_buffers_ptr,
            signal_pads_ptr,
            output,
            rank,
            world_size,
            push_iteration,
        )

    def run_pull():
        nonlocal pull_iteration
        pull_iteration += 1
        torch.ops.deep_symm.ring_allgather(
            input_shard,
            rank_buffers_ptr,
            signal_pads_ptr,
            output,
            rank,
            world_size,
            pull_iteration,
            "pull",
        )

    def run_collective():
        dist.all_gather_into_tensor(reference, input_shard)

    def run_local():
        # Publish local shard into own symmetric slot at offset 0, then let the
        # kernel gather from every peer's symmetric buffer. This is the same
        # data-flow as `run_ring` but without the ring-order signaling — a pure
        # host-barrier-separated allgather (torch.ops.symm_mem.allgather).
        symm_input_slot.copy_(input_shard)
        workspace.barrier()
        torch.ops.symm_mem.allgather(
            rank_buffers_ptr,
            local_output_2d,
            rank,
            world_size,
        )
        workspace.barrier()

    if rank == 0:
        print("  [allgather] running push...", flush=True)
    push_latencies = timed_loop(run_push, profile_tag=f"ring_allgather_push_{size_mb}mb", rank=rank)
    if rank == 0:
        print("  [allgather] running pull...", flush=True)
    pull_latencies = timed_loop(run_pull, profile_tag=f"ring_allgather_pull_{size_mb}mb", rank=rank)
    if rank == 0:
        print("  [allgather] running collective...", flush=True)
    collective_latencies = timed_loop(run_collective, profile_tag=f"allgather_collective_{size_mb}mb", rank=rank)
    if rank == 0:
        print("  [allgather] running local (symm-mem copy)...", flush=True)
    local_latencies = timed_loop(run_local, profile_tag=f"allgather_local_{size_mb}mb", rank=rank)

    run_collective()
    run_local()
    run_push()
    torch.xpu.synchronize()
    dist.barrier()
    push_match = torch.equal(output, reference)
    run_pull()
    torch.xpu.synchronize()
    dist.barrier()
    pull_match = torch.equal(output, reference)
    local_match = torch.equal(local_output, reference)
    accuracy = torch.tensor(int(push_match and pull_match and local_match), dtype=torch.int32, device=device)
    dist.all_reduce(accuracy, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"ring_allgather accuracy: push_match={push_match} pull_match={pull_match} local_match={local_match}",
            flush=True,
        )
    assert accuracy.item(), "allgather mismatch (ring or local)"
    return print_comparison(
        "ring_allgather",
        {
            "push": push_latencies,
            "pull": pull_latencies,
            "collective": collective_latencies,
            "local": local_latencies,
        },
        device,
        rank,
    )


def benchmark_reduce_scatter(resources, rank, world_size, chunk, device, size_mb):
    workspace, acc, local_pad, rank_buffers_ptr, signal_pads_ptr = resources
    torch.manual_seed(5678 + rank)
    input_tensor = torch.randn(chunk * world_size, dtype=DTYPE, device=device)
    output = torch.empty(chunk, dtype=DTYPE, device=device)
    reference = torch.empty_like(output)
    push_iteration = 0
    pull_iteration = 1_000_000

    local_pad.zero_()
    workspace.barrier()

    def run_push():
        nonlocal push_iteration
        push_iteration += 1
        torch.ops.deep_symm.ring_reduce_scatter(
            input_tensor,
            rank_buffers_ptr,
            signal_pads_ptr,
            acc,
            output,
            rank,
            world_size,
            push_iteration,
        )

    def run_pull():
        nonlocal pull_iteration
        pull_iteration += 1
        torch.ops.deep_symm.ring_reduce_scatter(
            input_tensor,
            rank_buffers_ptr,
            signal_pads_ptr,
            acc,
            output,
            rank,
            world_size,
            pull_iteration,
            "pull",
        )

    def run_collective():
        dist.reduce_scatter_tensor(reference, input_tensor)

    if rank == 0:
        print("  [reduce_scatter] running push...", flush=True)
    push_latencies = timed_loop(run_push, profile_tag=f"ring_reduce_scatter_push_{size_mb}mb", rank=rank)
    if rank == 0:
        print("  [reduce_scatter] running pull...", flush=True)
    pull_latencies = timed_loop(run_pull, profile_tag=f"ring_reduce_scatter_pull_{size_mb}mb", rank=rank)
    if rank == 0:
        print("  [reduce_scatter] running collective...", flush=True)
    collective_latencies = timed_loop(
        run_collective,
        profile_tag=f"reduce_scatter_collective_{size_mb}mb",
        rank=rank,
    )

    run_collective()
    run_push()
    torch.xpu.synchronize()
    dist.barrier()
    push_output = output.clone()
    run_pull()
    torch.xpu.synchronize()
    dist.barrier()
    push_output_float = push_output.float()
    pull_output_float = output.float()
    reference_float = reference.float()
    accuracy = torch.tensor(
        torch.allclose(push_output_float, reference_float, rtol=2e-2, atol=5e-2)
        and torch.allclose(pull_output_float, reference_float, rtol=2e-2, atol=5e-2),
        dtype=torch.int32,
        device=device,
    )
    push_max_diff = (push_output_float - reference_float).abs().max()
    pull_max_diff = (pull_output_float - reference_float).abs().max()
    max_diff = torch.maximum(push_max_diff, pull_max_diff)
    dist.all_reduce(accuracy, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(
            f"ring_reduce_scatter accuracy: match={bool(accuracy.item())} "
            f"push_max_diff={push_max_diff.item():.6f} pull_max_diff={pull_max_diff.item():.6f}",
            flush=True,
        )
    assert accuracy.item(), f"ring_reduce_scatter mismatch: max_diff={max_diff.item():.6f}"
    return print_comparison(
        "ring_reduce_scatter",
        {"push": push_latencies, "pull": pull_latencies, "collective": collective_latencies},
        device,
        rank,
    )


def _format_ratio(numerator, denominator):
    if denominator == 0:
        return "NA"
    return f"{numerator / denominator:.3f}x"


def _bus_bw_gbps(total_bytes, latency_ms, world_size):
    if latency_ms == 0:
        return 0.0
    alg_bw_gbps = total_bytes / (latency_ms / 1_000.0) / 1_000_000_000.0
    return alg_bw_gbps * (world_size - 1) / world_size


def print_push_pull_summary(rows, rank):
    if rank != 0 or not rows:
        return

    print("\n=== Push/Pull summary (max rank average latency, bus BW in GB/s) ===", flush=True)
    print(
        "| size_mb | allgather_push_ms | allgather_pull_ms | allgather_push/pull | "
        "allgather_push_bus_bw | allgather_pull_bus_bw | "
        "reduce_scatter_push_ms | reduce_scatter_pull_ms | reduce_scatter_push/pull | "
        "reduce_scatter_push_bus_bw | reduce_scatter_pull_bus_bw |",
        flush=True,
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for row in rows:
        ag_push = row["allgather"]["push"]
        ag_pull = row["allgather"]["pull"]
        rs_push = row["reduce_scatter"]["push"]
        rs_pull = row["reduce_scatter"]["pull"]
        ag_push_bw = _bus_bw_gbps(row["total_bytes"], ag_push, row["world_size"])
        ag_pull_bw = _bus_bw_gbps(row["total_bytes"], ag_pull, row["world_size"])
        rs_push_bw = _bus_bw_gbps(row["total_bytes"], rs_push, row["world_size"])
        rs_pull_bw = _bus_bw_gbps(row["total_bytes"], rs_pull, row["world_size"])
        print(
            f"| {row['size_mb']} | {ag_push:.3f} | {ag_pull:.3f} | {_format_ratio(ag_push, ag_pull)} | "
            f"{ag_push_bw:.2f} | {ag_pull_bw:.2f} | "
            f"{rs_push:.3f} | {rs_pull:.3f} | {_format_ratio(rs_push, rs_pull)} | "
            f"{rs_push_bw:.2f} | {rs_pull_bw:.2f} |",
            flush=True,
        )


_DEFAULT_SIZES_MB = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 32, 64, 128, 256, 512)
_env_sizes = os.getenv("SYMM_SIZES_MB", "").strip()
_SIZES_MB = tuple(int(x) for x in _env_sizes.split(",")) if _env_sizes else _DEFAULT_SIZES_MB


def main():
    if DTYPE_NAME not in _DTYPE_MAP:
        raise ValueError(f"Unsupported SYMM_DTYPE={DTYPE_NAME!r}; expected one of {', '.join(_DTYPE_MAP)}")
    rank, world_size, device = init_distributed()
    elem_size = torch.empty((), dtype=DTYPE).element_size()
    summary_rows = []

    for size_mb in _SIZES_MB:
        total_bytes = size_mb * 1024 * 1024
        total_elems = total_bytes // elem_size
        if total_elems % world_size != 0:
            if rank == 0:
                print(f"skip size={size_mb}MB: not divisible by world_size={world_size}", flush=True)
            continue
        chunk = total_elems // world_size
        if rank == 0:
            print(
                f"\n=== size={size_mb}MB total_bytes={total_bytes} chunk_elems={chunk} "
                f"world_size={world_size} dtype={DTYPE_NAME} ===",
                flush=True,
            )

        resources = make_ring_resources(
            dist.group.WORLD,
            rank,
            world_size,
            chunk * world_size,
            DTYPE,
            device,
        )

        allgather_avgs = benchmark_allgather(resources, rank, world_size, chunk, device, size_mb)
        torch.xpu.synchronize()
        dist.barrier()
        reduce_scatter_avgs = benchmark_reduce_scatter(resources, rank, world_size, chunk, device, size_mb)
        summary_rows.append(
            {
                "size_mb": size_mb,
                "total_bytes": total_bytes,
                "world_size": world_size,
                "allgather": allgather_avgs,
                "reduce_scatter": reduce_scatter_avgs,
            }
        )
        torch.xpu.synchronize()
        dist.barrier()

    print_push_pull_summary(summary_rows, rank)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
