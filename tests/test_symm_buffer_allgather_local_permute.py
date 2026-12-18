import os
from pathlib import Path

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from utils import per_token_cast_to_fp8

from deep_symm import env  # usort: skip
from deep_symm.moe_tp import SymmBuffer

TOKENS_PER_RANK = int(os.getenv("SYMM_UT_TOKENS_PER_RANK", "1024"))
HIDDEN = int(os.getenv("SYMM_UT_HIDDEN_SIZE", "4096"))
TOPK = int(os.getenv("SYMM_UT_TOPK", "8"))
NUM_EXPERTS = int(os.getenv("SYMM_UT_NUM_EXPERTS", "128"))
SCALE_BLOCK_SIZE = int(os.getenv("SYMM_UT_SCALE_BLOCK_SIZE", "128"))
MASTER_PORT = os.getenv("SYMM_UT_MASTER_PORT", "29541")
LOOP = int(os.getenv("SYMM_UT_LOOP", "40"))
WARMUP = int(os.getenv("SYMM_UT_WARMUP", "20"))
ENABLE_PROFILE = os.getenv("SYMM_UT_PROFILE", "0") == "1"
TRACE_DIR = Path(os.getenv("SYMM_UT_TRACE_DIR", "."))


def init_distributed():
    env.setup_distributed_env(master_addr="localhost", master_port=MASTER_PORT)
    if not dist.is_initialized():
        dist.init_process_group(backend="xccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.xpu.set_device(rank)
    return rank, world_size


def make_global_topk(device, world_size):
    num_tokens = TOKENS_PER_RANK * world_size
    torch.manual_seed(20260730)
    global_topk_idx = torch.randint(0, NUM_EXPERTS, (num_tokens, TOPK), device=device, dtype=torch.int32)
    global_topk_weights = torch.rand(num_tokens, TOPK, device=device, dtype=torch.float32)
    global_topk_weights /= global_topk_weights.sum(dim=1, keepdim=True)
    return global_topk_idx, global_topk_weights


def permute_hidden_reference(gathered_hidden, abs_scatter_idx):
    num_tokens, hidden = gathered_hidden.shape
    token_hidden = (
        gathered_hidden.reshape(num_tokens, 1, hidden)
        .expand(num_tokens, TOPK, hidden)
        .reshape(num_tokens * TOPK, hidden)
    )
    ref = torch.empty_like(token_hidden)
    flat_dst = abs_scatter_idx.reshape(-1)
    valid = flat_dst >= 0
    ref[flat_dst[valid].long()] = token_hidden[valid]
    return ref


def permute_scale_reference(gathered_scale, abs_scatter_idx):
    num_tokens, scale_cols = gathered_scale.shape
    token_scale = (
        gathered_scale.reshape(num_tokens, 1, scale_cols)
        .expand(num_tokens, TOPK, scale_cols)
        .reshape(num_tokens * TOPK, scale_cols)
    )
    ref = torch.empty_like(token_scale)
    flat_dst = abs_scatter_idx.reshape(-1)
    valid = flat_dst >= 0
    ref[flat_dst[valid].long()] = token_scale[valid]
    return ref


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


def print_latency_summary(label, latencies, rank):
    avg = sum(latencies) / len(latencies)
    print(f"[{label} latency rank {rank}] {[f'{latency:.3f}' for latency in latencies]} ms")
    return avg


def print_benchmark_summary(label, avg, latencies, rank, hidden, scale=None):
    if rank != 0:
        return
    print(f"\n{'=' * 70}")
    print(f"[{label}]")
    print(
        f"  Hidden: dtype={hidden.dtype} element_size={hidden.numel()} elements "
        f"size={hidden.numel() * hidden.element_size() / (1024 * 1024):.2f} MB"
    )
    if scale is not None:
        print(
            f"  Scale:  dtype={scale.dtype} element_size={scale.numel()} elements "
            f"size={scale.numel() * scale.element_size() / (1024 * 1024):.2f} MB"
        )
    print(f"  SymmBuffer: avg={avg:.3f} ms min={min(latencies):.3f} ms max={max(latencies):.3f} ms")
    print(f"{'=' * 70}\n")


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


def assert_allgather_local_permute_no_scale(rank, world_size, group, device):
    num_tokens = TOKENS_PER_RANK * world_size
    torch.manual_seed(1000 + rank)
    hidden_shard = torch.randn(TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)
    global_topk_idx, global_topk_weights = make_global_topk(device, world_size)
    start = rank * TOKENS_PER_RANK
    end = start + TOKENS_PER_RANK

    sbuf = SymmBuffer(
        group=group,
        num_max_tokens_per_rank=TOKENS_PER_RANK,
        hidden=HIDDEN,
        num_topk=TOPK,
        combine_reduce_type=torch.bfloat16,
    )
    remap = torch.empty(num_tokens * TOPK, HIDDEN, device=device, dtype=torch.bfloat16)
    topk_idx = global_topk_idx[start:end].contiguous()
    topk_weights = global_topk_weights[start:end].contiguous()
    handle = None

    def run_symm():
        nonlocal remap, handle
        remap, handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_shard,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap,
        )

    latencies = timed_loop(run_symm)
    run_symm()
    torch.xpu.synchronize()

    gathered_hidden = torch.empty(num_tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(gathered_hidden, hidden_shard, group=group)
    ref_remap = permute_hidden_reference(gathered_hidden, handle.abs_scatter_idx)

    assert torch.equal(remap, ref_remap), "remap hidden mismatch without scale"
    assert torch.equal(handle.global_topk_idx, global_topk_idx), "global_topk_idx mismatch"
    assert torch.equal(handle.global_topk_weights, global_topk_weights), "global_topk_weights mismatch"
    assert handle.global_scale is None
    assert handle.permuted_scale is None

    avg = print_latency_summary("SymmBuffer.allgather_local_permute", latencies, rank)
    print_benchmark_summary(
        "Allgather Local Permute Fusion",
        avg,
        latencies,
        rank,
        hidden_shard,
    )
    profile_once("allgather_local_permute", run_symm, rank)


def assert_allgather_local_permute_with_scale(rank, world_size, group, device):
    num_tokens = TOKENS_PER_RANK * world_size
    torch.manual_seed(2000 + rank)
    hidden_bf16 = torch.randn(TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)
    hidden_fp8, local_scale = per_token_cast_to_fp8(hidden_bf16)
    global_topk_idx, global_topk_weights = make_global_topk(device, world_size)
    start = rank * TOKENS_PER_RANK
    end = start + TOKENS_PER_RANK

    sbuf = SymmBuffer(
        group=group,
        num_max_tokens_per_rank=TOKENS_PER_RANK,
        hidden=HIDDEN,
        num_topk=TOPK,
        combine_reduce_type=torch.bfloat16,
        dispatch_group_size=SCALE_BLOCK_SIZE,
    )
    remap = torch.empty(num_tokens * TOPK, HIDDEN, device=device, dtype=torch.float8_e4m3fn)
    topk_idx = global_topk_idx[start:end].contiguous()
    topk_weights = global_topk_weights[start:end].contiguous()
    handle = None

    def run_symm():
        nonlocal remap, handle
        remap, handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap,
            scale=local_scale,
        )

    latencies = timed_loop(run_symm)
    run_symm()
    torch.xpu.synchronize()

    scale_cols = local_scale.shape[1]
    gathered_hidden = torch.empty(num_tokens, HIDDEN, device=device, dtype=torch.float8_e4m3fn)
    gathered_scale = torch.empty(num_tokens, scale_cols, device=device, dtype=torch.float32)
    dist.all_gather_into_tensor(gathered_hidden, hidden_fp8, group=group)
    dist.all_gather_into_tensor(gathered_scale, local_scale, group=group)

    ref_remap = permute_hidden_reference(gathered_hidden, handle.abs_scatter_idx)
    ref_global_scale = gathered_scale
    ref_permuted_scale = permute_scale_reference(gathered_scale, handle.abs_scatter_idx)

    assert torch.equal(remap, ref_remap), "remap hidden mismatch with scale"
    assert torch.equal(handle.global_topk_idx, global_topk_idx), "global_topk_idx mismatch"
    assert torch.equal(handle.global_topk_weights, global_topk_weights), "global_topk_weights mismatch"
    assert torch.equal(handle.global_scale, ref_global_scale), "global_scale mismatch"
    assert torch.equal(handle.permuted_scale, ref_permuted_scale), "permuted_scale mismatch"

    avg = print_latency_summary("SymmBuffer.allgather_local_permute_with_scale", latencies, rank)
    print_benchmark_summary(
        "Allgather Local Permute Fusion with Scale",
        avg,
        latencies,
        rank,
        hidden_fp8,
        local_scale,
    )
    profile_once("allgather_local_permute_with_scale", run_symm, rank)


def main():
    rank, world_size = init_distributed()
    group = dist.group.WORLD
    device = f"xpu:{rank}"
    try:
        assert_allgather_local_permute_no_scale(rank, world_size, group, device)
        dist.barrier()
        assert_allgather_local_permute_with_scale(rank, world_size, group, device)
        dist.barrier()
        if rank == 0:
            print("test_symm_buffer_allgather_local_permute PASSED", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
