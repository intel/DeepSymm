import os
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist

from deep_symm import env  # usort: skip
from deep_symm.moe_tp import SymmBuffer

TOKENS_PER_RANK = int(os.getenv("SYMM_NOTIFY_TOKENS_PER_RANK", "896"))
HIDDEN = int(os.getenv("SYMM_NOTIFY_HIDDEN_SIZE", "4096"))
TOPK = int(os.getenv("SYMM_NOTIFY_TOPK", "8"))
NUM_EXPERTS = int(os.getenv("SYMM_NOTIFY_NUM_EXPERTS", "128"))
SCALE_BLOCK_SIZE = int(os.getenv("SYMM_NOTIFY_SCALE_BLOCK_SIZE", "128"))
LOOP = int(os.getenv("SYMM_NOTIFY_LOOP", "40"))
WARMUP = int(os.getenv("SYMM_NOTIFY_WARMUP", "20"))
MASTER_PORT = os.getenv("SYMM_NOTIFY_MASTER_PORT", "29543")
ENABLE_PROFILE = os.getenv("SYMM_NOTIFY_PROFILE", "0") == "1"
TRACE_DIR = Path(os.getenv("SYMM_NOTIFY_TRACE_DIR", "."))


def init_distributed():
    env.setup_distributed_env(master_addr="localhost", master_port=MASTER_PORT)
    if not dist.is_initialized():
        dist.init_process_group(backend="xccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.xpu.set_device(rank)
    return rank, world_size


def timed_loop(fn):
    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(LOOP)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(LOOP)]
    for i in range(LOOP):
        if i >= WARMUP:
            begin_events[i].record()
        fn()
        if i >= WARMUP:
            end_events[i].record()
    torch.xpu.synchronize()
    dist.barrier()
    return [begin_events[i].elapsed_time(end_events[i]) for i in range(WARMUP, LOOP)]


def print_latency_summary(label, latencies, rank, tensors=()):
    avg = sum(latencies) / len(latencies)
    print(f"[{label} latency rank {rank}] {[f'{latency:.3f}' for latency in latencies]} ms")
    if rank == 0:
        print(f"\n{'=' * 70}")
        print(f"[{label}]")
        for name, tensor in tensors:
            print(f"  {name}: dtype={tensor.dtype} element_size={tensor.numel()} elements")
        print(f"  avg={avg:.3f} ms  min={min(latencies):.3f} ms  max={max(latencies):.3f} ms")
        print(f"{'=' * 70}\n")
    return avg


def profile_once(label, fn, rank):
    if not ENABLE_PROFILE:
        return
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = TRACE_DIR / f"profile_{label}_rank{rank}.json"
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ],
        record_shapes=True,
    ) as prof:
        for _ in range(3):
            fn()
        torch.xpu.synchronize()
    prof.export_chrome_trace(str(trace_path))
    print(f"[Profiler rank {rank}] {label} trace: {trace_path}", flush=True)


def make_inputs(rank, world_size, device):
    num_tokens = TOKENS_PER_RANK * world_size
    torch.manual_seed(20260730)
    global_topk_idx = torch.randint(0, NUM_EXPERTS, (num_tokens, TOPK), device=device, dtype=torch.int32)
    global_topk_weights = torch.rand(num_tokens, TOPK, device=device, dtype=torch.float32)
    global_topk_weights /= global_topk_weights.sum(dim=1, keepdim=True)
    start = rank * TOKENS_PER_RANK
    end = start + TOKENS_PER_RANK
    local_topk_idx = global_topk_idx[start:end].contiguous()
    local_topk_weights = global_topk_weights[start:end].contiguous()

    scale_cols = HIDDEN // SCALE_BLOCK_SIZE
    torch.manual_seed(1234 + rank)
    local_scale = torch.rand(TOKENS_PER_RANK, scale_cols, device=device, dtype=torch.float32)
    return global_topk_idx, global_topk_weights, local_topk_idx, local_topk_weights, local_scale


def stage_notify_inputs(sbuf, local_topk_idx, local_topk_weights, local_scale=None):
    sbuf._topk_local_slot[:TOKENS_PER_RANK, :TOPK].copy_(local_topk_idx)
    sbuf._weights_local_slot[:TOKENS_PER_RANK, :TOPK].copy_(local_topk_weights)
    if local_scale is not None:
        sbuf._scale_local_slot[:TOKENS_PER_RANK, : local_scale.shape[1]].copy_(local_scale)
    sbuf.workspace.barrier()


def assert_common_outputs(global_topk_idx, global_topk_weights, rows_per_expert, got_idx, got_weights):
    assert torch.equal(got_idx, global_topk_idx), "global_topk_idx mismatch"
    assert torch.equal(got_weights, global_topk_weights), "global_topk_weights mismatch"
    assert rows_per_expert.sum().item() == TOKENS_PER_RANK * dist.get_world_size() * TOPK


def main():
    rank, world_size = init_distributed()
    device = f"xpu:{rank}"
    num_tokens = TOKENS_PER_RANK * world_size

    try:
        (
            global_topk_idx,
            global_topk_weights,
            local_topk_idx,
            local_topk_weights,
            local_scale,
        ) = make_inputs(rank, world_size, device)

        sbuf = SymmBuffer(
            group=dist.group.WORLD,
            num_max_tokens_per_rank=TOKENS_PER_RANK,
            hidden=HIDDEN,
            num_topk=TOPK,
            combine_reduce_type=torch.bfloat16,
            dispatch_group_size=SCALE_BLOCK_SIZE,
        )
        stage_notify_inputs(sbuf, local_topk_idx, local_topk_weights, local_scale)

        scatter_idx = sbuf._scatter_idx[:num_tokens, :TOPK]
        global_topk_idx_buf = sbuf._global_topk_idx_buf[:num_tokens, :TOPK]
        global_topk_weights_buf = sbuf._global_topk_weights_buf[:num_tokens, :TOPK]
        rows_per_expert = sbuf._rows_per_expert_buf[:NUM_EXPERTS]
        abs_scatter_idx = sbuf._abs_scatter_idx_buf[:num_tokens, :TOPK]
        global_scale = sbuf._global_scale_buf[:num_tokens]

        def run_notify_v2():
            torch.ops.symm_mem.notify_dispatch_v2(
                sbuf._topk_rank_ptrs,
                global_topk_idx_buf,
                scatter_idx,
                rows_per_expert,
                TOKENS_PER_RANK,
                TOPK,
                sbuf.num_topk,
                NUM_EXPERTS,
                rank,
                world_size,
                sbuf._weights_rank_ptrs,
                global_topk_weights_buf,
            )

        latencies = timed_loop(run_notify_v2)
        run_notify_v2()
        torch.xpu.synchronize()
        assert_common_outputs(
            global_topk_idx,
            global_topk_weights,
            rows_per_expert,
            global_topk_idx_buf,
            global_topk_weights_buf,
        )
        print_latency_summary(
            "notify_dispatch_v2",
            latencies,
            rank,
            tensors=(
                ("topk_idx", local_topk_idx),
                ("topk_weights", local_topk_weights),
            ),
        )
        profile_once("notify_dispatch_v2", run_notify_v2, rank)

        def run_compute_abs():
            torch.ops.symm_mem.compute_abs_scatter_idx(
                global_topk_idx_buf,
                scatter_idx,
                rows_per_expert,
                abs_scatter_idx,
                NUM_EXPERTS,
            )

        latencies = timed_loop(run_compute_abs)
        run_compute_abs()
        torch.xpu.synchronize()
        assert (abs_scatter_idx >= 0).all(), "abs_scatter_idx has invalid entries"
        print_latency_summary(
            "compute_abs_scatter_idx",
            latencies,
            rank,
            tensors=(
                ("scatter_idx", scatter_idx),
                ("abs_scatter_idx", abs_scatter_idx),
            ),
        )
        profile_once("compute_abs_scatter_idx", run_compute_abs, rank)

        def run_notify_v2_abs():
            torch.ops.symm_mem.notify_dispatch_v2_abs(
                sbuf._topk_rank_ptrs,
                global_topk_idx_buf,
                scatter_idx,
                rows_per_expert,
                abs_scatter_idx,
                TOKENS_PER_RANK,
                TOPK,
                sbuf.num_topk,
                NUM_EXPERTS,
                rank,
                world_size,
                sbuf._weights_rank_ptrs,
                global_topk_weights_buf,
            )

        latencies = timed_loop(run_notify_v2_abs)
        run_notify_v2_abs()
        torch.xpu.synchronize()
        assert_common_outputs(
            global_topk_idx,
            global_topk_weights,
            rows_per_expert,
            global_topk_idx_buf,
            global_topk_weights_buf,
        )
        assert (abs_scatter_idx >= 0).all(), "notify_dispatch_v2_abs produced invalid entries"
        print_latency_summary(
            "notify_dispatch_v2_abs",
            latencies,
            rank,
            tensors=(
                ("topk_idx", local_topk_idx),
                ("topk_weights", local_topk_weights),
                ("abs_scatter_idx", abs_scatter_idx),
            ),
        )
        profile_once("notify_dispatch_v2_abs", run_notify_v2_abs, rank)

        gathered_scale = torch.empty_like(global_scale)
        dist.all_gather_into_tensor(gathered_scale, local_scale, group=dist.group.WORLD)

        def run_notify_with_scale():
            torch.ops.symm_mem.notify_dispatch_with_scale(
                sbuf._topk_rank_ptrs,
                global_topk_idx_buf,
                scatter_idx,
                rows_per_expert,
                TOKENS_PER_RANK,
                TOPK,
                sbuf.num_topk,
                NUM_EXPERTS,
                rank,
                world_size,
                sbuf._scale_rank_ptrs,
                global_scale,
                sbuf._weights_rank_ptrs,
                global_topk_weights_buf,
            )

        latencies = timed_loop(run_notify_with_scale)
        run_notify_with_scale()
        torch.xpu.synchronize()
        assert_common_outputs(
            global_topk_idx,
            global_topk_weights,
            rows_per_expert,
            global_topk_idx_buf,
            global_topk_weights_buf,
        )
        assert torch.equal(global_scale, gathered_scale), "global_scale mismatch"
        print_latency_summary(
            "notify_dispatch_with_scale",
            latencies,
            rank,
            tensors=(
                ("topk_idx", local_topk_idx),
                ("topk_weights", local_topk_weights),
                ("scale", local_scale),
            ),
        )
        profile_once("notify_dispatch_with_scale", run_notify_with_scale, rank)

        if rank == 0:
            print("test_symm_buffer_notify_perf PASSED", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
