import argparse
import os
import sys
from contextlib import nullcontext

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as _init_torch_distributed
from test_ring_collectives_perf import make_ring_resources as _make_ring_resources
from utils import per_token_cast_to_fp8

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

# Read from environment variables with defaults
TOKENS_PER_RANK = int(os.getenv("SYMM_TOKENS_PER_RANK", str(env.tokens_per_rank())))
HIDDEN = int(os.getenv("SYMM_HIDDEN_SIZE", "2048"))
TOPK = int(os.getenv("SYMM_TOPK", "8"))
NUM_EXPERTS = int(os.getenv("SYMM_NUM_EXPERTS", "128"))
SCALE_BLOCK_SIZE = int(os.getenv("SYMM_SCALE_BLOCK_SIZE", "128"))
SCALE_COLS = (HIDDEN + SCALE_BLOCK_SIZE - 1) // SCALE_BLOCK_SIZE

LOOP = int(os.getenv("SYMM_LOOP", "40"))
WARMUP = int(os.getenv("SYMM_WARMUP", "20"))
RUN_RING_COLLECTIVES = os.getenv("RUN_RING_COLLECTIVES", "0") == "1"
RING_COLLECTIVE_ALGORITHM = os.getenv("RING_COLLECTIVE_ALGORITHM", "push").lower()
if RING_COLLECTIVE_ALGORITHM not in ("push", "pull"):
    raise ValueError(f"RING_COLLECTIVE_ALGORITHM must be 'push' or 'pull'; got {RING_COLLECTIVE_ALGORITHM!r}")

# Pre-matmul filler: the with-scale allgather+permute kernels are small enough
# (esp. for MXFP4) that host launch overhead dominates single-op timing. Enqueue
# a bfloat16 matmul before each measured op so the XPU stream is non-empty when
# the allgather+permute kernel launches, matching realistic workload conditions
# where an upstream projection precedes the collective.
#
#   SYMM_PRE_MATMUL   : "0"/"false"/"off" disables the filler (default: enabled)
#   SYMM_PRE_MATMUL_M : rows of the LHS (default: 2048)
#   SYMM_PRE_MATMUL_K : shared dim (default: 2048)
#   SYMM_PRE_MATMUL_N : cols of the RHS (default: 2048)
_PRE_MATMUL_ENABLED = os.getenv("SYMM_PRE_MATMUL", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
PRE_MATMUL_M = int(os.getenv("SYMM_PRE_MATMUL_M", "2048"))
PRE_MATMUL_K = int(os.getenv("SYMM_PRE_MATMUL_K", "4096"))
PRE_MATMUL_N = int(os.getenv("SYMM_PRE_MATMUL_N", "2048"))


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float8_e4m3": torch.float8_e4m3fn,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "float4_e2m1fn_x2": torch.float4_e2m1fn_x2,
}

# Four quantization schemes supported by SymmBuffer.  For MXFP4 the dispatch
# tensor stores 2 logical FP4 values per byte, so its packed width is HIDDEN // 2
# while the SymmBuffer hidden/group arguments stay in logical element units
# (OCP MX group=32).  For plain FP8 the scale is a single per-token
# scalar (scale_cols=1) so group == packed_hidden.
_ALL_SCHEMES = [
    {
        "name": "plain_fp8",
        "hidden_dtype": torch.float8_e4m3fn,
        "scale_dtype": torch.float32,
        "packed_hidden": HIDDEN,
        "group": HIDDEN,
    },
    {
        "name": "block_fp8",
        "hidden_dtype": torch.float8_e4m3fn,
        "scale_dtype": torch.float32,
        "packed_hidden": HIDDEN,
        "group": SCALE_BLOCK_SIZE,
    },
    {
        "name": "mxfp8",
        "hidden_dtype": torch.float8_e4m3fn,
        "scale_dtype": torch.float8_e8m0fnu,
        "packed_hidden": HIDDEN,
        "group": 32,
    },
    {
        "name": "mxfp4",
        "hidden_dtype": torch.float4_e2m1fn_x2,
        "scale_dtype": torch.float8_e8m0fnu,
        "packed_hidden": HIDDEN // 2,
        "group": 32,
    },
]


def _parse_cli_schemes(argv=None):
    """Parse --scheme CLI arg. Returns a list of scheme names, or None if not set."""
    all_names = [s["name"] for s in _ALL_SCHEMES]
    parser = argparse.ArgumentParser(
        description="Run SymmBuffer test across one or more quantization schemes.",
        add_help=True,
    )
    parser.add_argument(
        "--scheme",
        action="append",
        default=None,
        help=(
            "Quantization scheme to test. May be repeated (--scheme mxfp8 --scheme mxfp4) "
            "or comma-separated (--scheme mxfp8,mxfp4). Choices: "
            + ", ".join(all_names)
            + ". If omitted, all supported schemes run."
        ),
    )
    args, _ = parser.parse_known_args(argv)
    if args.scheme is None:
        return None
    names = []
    for item in args.scheme:
        names.extend(n.strip() for n in item.split(",") if n.strip())
    unknown = [n for n in names if n not in all_names]
    if unknown:
        parser.error(f"invalid --scheme choice(s): {unknown!r}; supported: {all_names}")
    return names


def _select_schemes(argv=None):
    """Pick schemes from --scheme CLI arg, else SYMM_SCHEMES env, else all.

    Precedence: CLI flag > SYMM_SCHEMES env > SYMM_DTYPE=float4_e2m1fn_x2 legacy > all four.
    """
    cli_names = _parse_cli_schemes(argv)
    if cli_names is not None:
        keep = set(cli_names)
    else:
        env_val = os.getenv("SYMM_SCHEMES", "").strip()
        if env_val:
            keep = {n.strip() for n in env_val.split(",") if n.strip()}
        else:
            legacy = os.getenv("SYMM_DTYPE", "").strip()
            if legacy == "float4_e2m1fn_x2":
                keep = {"mxfp4"}
            else:
                return _ALL_SCHEMES
    selected = [s for s in _ALL_SCHEMES if s["name"] in keep]
    if not selected:
        raise ValueError(f"No scheme selected from {keep!r}; supported: {[s['name'] for s in _ALL_SCHEMES]}")
    return selected


def init_distributed():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    rank, world_size, _ = _init_torch_distributed("29531")
    return rank, world_size


def permute_reference_cpu(gathered, abs_scatter_idx):
    gathered_cpu = gathered.cpu()
    scatter_idx_cpu = abs_scatter_idx.reshape(-1).long().cpu()
    source = (
        gathered_cpu.reshape(gathered_cpu.shape[0], 1, gathered_cpu.shape[1])
        .expand(gathered_cpu.shape[0], abs_scatter_idx.shape[1], gathered_cpu.shape[1])
        .reshape(-1, gathered_cpu.shape[1])
    )

    # Use byte views for FP8 because this permutation is a bitwise data move.
    if gathered.element_size() == 1:
        source = source.view(torch.uint8)

    output = torch.empty(
        abs_scatter_idx.numel(),
        gathered.shape[1],
        device="cpu",
        dtype=source.dtype,
    )
    output[scatter_idx_cpu] = source
    return output.view(gathered.dtype)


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


_PRE_MATMUL_CACHE = {}
_PRE_MATMUL_ANNOUNCED = False


def _get_pre_matmul_filler():
    """Return a lazily-initialized queue-filler matmul closure, or None.

    Reads env-configured shape (bfloat16 [M,K] @ [K,N]) and caches persistent
    operands per device. Skips when SYMM_PRE_MATMUL is off or any dim <= 0.
    """
    if not _PRE_MATMUL_ENABLED or min(PRE_MATMUL_M, PRE_MATMUL_K, PRE_MATMUL_N) <= 0:
        return None
    device = torch.device("xpu", torch.xpu.current_device())
    key = (device.type, device.index)
    entry = _PRE_MATMUL_CACHE.get(key)
    if entry is None:
        lhs = torch.randn(PRE_MATMUL_M, PRE_MATMUL_K, device=device, dtype=torch.bfloat16)
        rhs = torch.randn(PRE_MATMUL_K, PRE_MATMUL_N, device=device, dtype=torch.bfloat16)
        out = torch.empty(PRE_MATMUL_M, PRE_MATMUL_N, device=device, dtype=torch.bfloat16)
        entry = (lhs, rhs, out)
        _PRE_MATMUL_CACHE[key] = entry
    lhs, rhs, out = entry
    return lambda: torch.matmul(lhs, rhs, out=out)


def timed_loop(fn, loop, warmup, profile_tag=None, rank=0):
    """Run fn in a warmup+timed loop, return per-iteration latencies (ms).

    A queue-filler bfloat16 matmul (see SYMM_PRE_MATMUL* env vars) is enqueued
    BEFORE ``begin_events[i].record()`` on every iteration so the measured op
    never launches into an empty XPU stream. The filler's device time is
    excluded from the per-iteration latency (events bracket only ``fn()``).

    When PROFILE=1 the timed loop runs under a kineto profiler and the trace is
    exported to ./profile_kineto_trace_<profile_tag>_rank<rank>.json.
    """
    global _PRE_MATMUL_ANNOUNCED
    begin_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    end_events = [torch.xpu.Event(enable_timing=True) for _ in range(loop)]
    pre_fn = _get_pre_matmul_filler()
    if pre_fn is not None and rank == 0 and not _PRE_MATMUL_ANNOUNCED:
        print(
            f"[timed_loop] pre-matmul filler enabled: bf16 [{PRE_MATMUL_M},{PRE_MATMUL_K}] @ "
            f"[{PRE_MATMUL_K},{PRE_MATMUL_N}] (excluded from measured latency)",
            flush=True,
        )
        _PRE_MATMUL_ANNOUNCED = True
    prof = make_profiler()
    with prof:
        if pre_fn is not None:
            pre_fn()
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


def _ccl_view(t):
    """Return a CCL-compatible view for dtypes XCCL cannot handle directly.

    XCCL rejects ``float4_e2m1fn_x2`` (packed FP4) and ``float8_e8m0fnu``
    (MX exponent scale). Reinterpreting the storage as uint8 keeps the payload
    byte-identical and satisfies collective ops.
    """
    if t.dtype in (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu):
        return t.view(torch.uint8)
    return t


def _bench_ring_allgather(input_shard, reference, rank, world_size, group, device, label):
    """Benchmark ring_allgather on `input_shard` vs a collective-populated `reference`."""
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

    latencies = timed_loop(run_ring, LOOP, WARMUP, profile_tag=label, rank=rank)

    # Accuracy check: byte-exact equality vs collective reference.
    run_ring()
    torch.xpu.synchronize()
    match = torch.equal(ring_out.view(torch.uint8), ref_1d.view(torch.uint8))
    print(f"[Rank {rank}] {label} accuracy: match={match}")
    assert match, f"{label} mismatch on rank {rank}"

    avg = print_latency_summary(label, latencies, rank)
    return latencies, avg


def _bench_ring_reduce_scatter(input_tensor, reference, rank, world_size, group, device, label):
    """Benchmark ring_reduce_scatter on flattened `input_tensor` vs bf16 `reference`."""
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
        )

    latencies = timed_loop(run_ring, LOOP, WARMUP, profile_tag=label, rank=rank)

    # Accuracy: bf16 reductions differ by ordering; use tolerance.
    run_ring()
    torch.xpu.synchronize()
    ring_out = output.view(reference.shape)
    max_diff = (ring_out.float() - reference.float()).abs().max().item()
    match = torch.allclose(ring_out, reference, atol=1e-2, rtol=5e-2)
    print(f"[Rank {rank}] {label} accuracy: match={match} max_diff={max_diff:.6f}")
    assert match, f"{label} mismatch on rank {rank}: max_diff={max_diff:.6f}"

    avg = print_latency_summary(label, latencies, rank)
    return latencies, avg


def _run_scheme(scheme, rank, world_size, group, device):
    HIDDEN_DTYPE = scheme["hidden_dtype"]
    SCALE_DTYPE = scheme["scale_dtype"]
    HIDDEN_PARAM = scheme["packed_hidden"]
    SCALE_BLOCK_SIZE_LOCAL = scheme["group"]
    SCALE_COLS_LOCAL = (HIDDEN + SCALE_BLOCK_SIZE_LOCAL - 1) // SCALE_BLOCK_SIZE_LOCAL
    _IS_FP4 = HIDDEN_DTYPE == torch.float4_e2m1fn_x2
    _NEED_BYTE_VIEW = _IS_FP4 or SCALE_DTYPE == torch.float8_e8m0fnu

    if rank == 0:
        print(
            f"\n>>> [scheme={scheme['name']}] hidden_dtype={HIDDEN_DTYPE} scale_dtype={SCALE_DTYPE} "
            f"packed_hidden={HIDDEN_PARAM} group={SCALE_BLOCK_SIZE_LOCAL} scale_cols={SCALE_COLS_LOCAL}",
            flush=True,
        )

    fallback_gathered_hidden = fallback_remap_hidden = None
    fallback_gathered_scale = fallback_permuted_scale = None

    try:
        if _NEED_BYTE_VIEW:
            # FP4 packed / e8m0 scale: CCL doesn't understand these dtypes and
            # per_token_cast_to_fp8 only produces fp32 scale.  Generate a random
            # bit pattern for the packed storage.
            hidden_bf16 = None
            hidden_fp8 = torch.randint(0, 256, (TOKENS_PER_RANK, HIDDEN_PARAM), device=device, dtype=torch.uint8).view(
                HIDDEN_DTYPE
            )
            local_scale = torch.randint(
                0, 256, (TOKENS_PER_RANK, SCALE_COLS_LOCAL), device=device, dtype=torch.uint8
            ).view(SCALE_DTYPE)
        else:
            hidden_bf16 = torch.randn(TOKENS_PER_RANK, HIDDEN_PARAM, device=device, dtype=torch.bfloat16)
            hidden_fp8, local_scale = per_token_cast_to_fp8(hidden_bf16, SCALE_BLOCK_SIZE_LOCAL)

        num_tokens = TOKENS_PER_RANK * world_size
        global_topk_idx = torch.randint(0, NUM_EXPERTS, (num_tokens, TOPK), device=device, dtype=torch.int32)
        global_topk_weights = torch.rand(num_tokens, TOPK, device=device, dtype=torch.float32)
        global_topk_weights /= global_topk_weights.sum(dim=1, keepdim=True)

        start = rank * TOKENS_PER_RANK
        end = start + TOKENS_PER_RANK
        topk_idx = global_topk_idx[start:end].contiguous()
        topk_weights = global_topk_weights[start:end].contiguous()

        sbuf = SymmBuffer(
            group=group,
            num_max_tokens_per_rank=TOKENS_PER_RANK,
            hidden=HIDDEN,
            num_topk=TOPK,
            combine_reduce_type=torch.bfloat16,
            dispatch_group_size=SCALE_BLOCK_SIZE_LOCAL,
            dispatch_scale_dtype=SCALE_DTYPE,
        )

        # --- Accuracy check: allgather_local_permute_fusion_with_scale ---
        remap_hidden_states = torch.empty(
            num_tokens * TOPK,
            HIDDEN_PARAM,
            device=device,
            dtype=HIDDEN_DTYPE,
        )
        permuted_scale_out = torch.ones(
            num_tokens * TOPK,
            SCALE_COLS_LOCAL,
            device=device,
            dtype=SCALE_DTYPE,
        )
        remap_hidden_states, permuted_scale, handle = sbuf.allgather_local_permute_fusion_with_scale(
            hidden_shard=hidden_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap_hidden_states,
            scale=local_scale,
            permuted_scale_out=permuted_scale_out,
        )

        assert permuted_scale.data_ptr() == permuted_scale_out.data_ptr()
        assert permuted_scale.shape == (num_tokens * TOPK, SCALE_COLS_LOCAL)
        assert handle.global_scale.shape == (num_tokens, SCALE_COLS_LOCAL)
        assert handle.permuted_scale.shape == (num_tokens * TOPK, SCALE_COLS_LOCAL)

        gathered_hidden = torch.empty(num_tokens, HIDDEN_PARAM, device=device, dtype=HIDDEN_DTYPE)
        gathered_scale = torch.empty(num_tokens, SCALE_COLS_LOCAL, device=device, dtype=SCALE_DTYPE)
        dist.all_gather_into_tensor(_ccl_view(gathered_hidden), _ccl_view(hidden_fp8), group=group)
        dist.all_gather_into_tensor(_ccl_view(gathered_scale), _ccl_view(local_scale), group=group)
        ref_remap = permute_reference_cpu(gathered_hidden, handle.abs_scatter_idx)
        ref_permuted_scale = permute_reference_cpu(gathered_scale, handle.abs_scatter_idx)
        assert torch.equal(
            remap_hidden_states.view(torch.uint8).cpu(),
            ref_remap.view(torch.uint8),
        ), "allgather_permute_with_scale hidden mismatch"
        if SCALE_DTYPE == torch.float8_e8m0fnu:
            assert torch.equal(permuted_scale.view(torch.uint8).cpu(), ref_permuted_scale.view(torch.uint8)), (
                "allgather_permute_with_scale scale mismatch"
            )
            assert torch.equal(handle.global_scale.view(torch.uint8).cpu(), gathered_scale.view(torch.uint8).cpu()), (
                "global_scale mismatch"
            )
            assert torch.equal(handle.permuted_scale.view(torch.uint8).cpu(), ref_permuted_scale.view(torch.uint8)), (
                "permuted_scale mismatch"
            )
        else:
            assert torch.equal(permuted_scale.cpu(), ref_permuted_scale), "allgather_permute_with_scale scale mismatch"
            assert torch.equal(handle.global_scale.cpu(), gathered_scale.cpu()), "global_scale mismatch"
            assert torch.equal(handle.permuted_scale.cpu(), ref_permuted_scale), "permuted_scale mismatch"

        if rank == 0:
            print("[Accuracy] allgather_permute_with_scale PASS", flush=True)

        del gathered_hidden, gathered_scale, ref_remap, ref_permuted_scale
        torch.xpu.synchronize()
        dist.barrier()
        torch.xpu.empty_cache()

        # --- Performance benchmark: allgather_local_permute_fusion_with_scale ---
        remap_hidden_perf = torch.empty(
            num_tokens * TOPK,
            HIDDEN_PARAM,
            device=device,
            dtype=HIDDEN_DTYPE,
        )
        permuted_scale_perf = torch.empty_like(permuted_scale_out)

        def run_dispatch():
            nonlocal remap_hidden_perf
            remap_hidden_perf, _, _ = sbuf.allgather_local_permute_fusion_with_scale(
                hidden_shard=hidden_fp8,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                num_experts=NUM_EXPERTS,
                remap_hidden_states=remap_hidden_perf,
                scale=local_scale,
                permuted_scale_out=permuted_scale_perf,
            )

        dispatch_latencies = timed_loop(
            run_dispatch,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_allgather_permute_with_scale",
            rank=rank,
        )
        avg_dispatch = print_latency_summary("allgather_permute_with_scale", dispatch_latencies, rank)

        fallback_gathered_hidden = torch.empty(num_tokens, HIDDEN_PARAM, device=device, dtype=hidden_fp8.dtype)
        fallback_gathered_scale = torch.empty(num_tokens, SCALE_COLS_LOCAL, device=device, dtype=local_scale.dtype)
        fallback_remap_hidden = torch.empty_like(remap_hidden_perf)
        fallback_permuted_scale = torch.empty(
            num_tokens * TOPK, SCALE_COLS_LOCAL, device=device, dtype=local_scale.dtype
        )

        hidden_fp8_ag_view = _ccl_view(hidden_fp8)
        local_scale_ag_view = _ccl_view(local_scale)
        fallback_gathered_hidden_ag_view = _ccl_view(fallback_gathered_hidden)
        fallback_gathered_scale_ag_view = _ccl_view(fallback_gathered_scale)

        def run_dispatch_fallback(
            fallback_gathered_hidden=fallback_gathered_hidden,
            fallback_remap_hidden=fallback_remap_hidden,
            fallback_gathered_scale=fallback_gathered_scale,
            fallback_permuted_scale=fallback_permuted_scale,
        ):
            dist.all_gather_into_tensor(fallback_gathered_hidden_ag_view, hidden_fp8_ag_view, group=group)
            dist.all_gather_into_tensor(fallback_gathered_scale_ag_view, local_scale_ag_view, group=group)
            torch.ops.symm_mem.local_permute_copy_(
                fallback_gathered_hidden,
                handle.abs_scatter_idx.contiguous(),
                0,
                fallback_remap_hidden,
            )
            torch.ops.symm_mem.local_permute_copy_(
                fallback_gathered_scale,
                handle.abs_scatter_idx.contiguous(),
                0,
                fallback_permuted_scale,
            )

        fallback_dispatch_latencies = timed_loop(
            run_dispatch_fallback,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_fallback_allgather_permute_with_scale",
            rank=rank,
        )
        fallback_dispatch_avg = print_latency_summary(
            "fallback_allgather_permute_with_scale",
            fallback_dispatch_latencies,
            rank,
        )

        def run_collective_allgather():
            dist.all_gather_into_tensor(fallback_gathered_hidden_ag_view, hidden_fp8_ag_view, group=group)
            dist.all_gather_into_tensor(fallback_gathered_scale_ag_view, local_scale_ag_view, group=group)

        collective_allgather_latencies = timed_loop(
            run_collective_allgather,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_collective_allgather_hidden_scale",
            rank=rank,
        )
        collective_allgather_avg = print_latency_summary(
            "collective_allgather_hidden_scale",
            collective_allgather_latencies,
            rank,
        )

        ring_allgather_latencies, ring_allgather_avg = None, None
        if RUN_RING_COLLECTIVES:
            # Ensure the reference buffer is up-to-date before ring accuracy check.
            dist.all_gather_into_tensor(fallback_gathered_hidden_ag_view, hidden_fp8_ag_view, group=group)
            ring_allgather_latencies, ring_allgather_avg = _bench_ring_allgather(
                hidden_fp8,
                fallback_gathered_hidden,
                rank,
                world_size,
                group,
                device,
                "ring_allgather_hidden",
            )

        if rank == 0:
            print(f"\n{'=' * 70}")
            print("[Allgather + Permute with Scale Fusion]")
            print(f"  Hidden: dtype={hidden_fp8.dtype} element_size={hidden_fp8.numel()} elements")
            print(f"  Scale:  dtype={local_scale.dtype} element_size={local_scale.numel()} elements")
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
            if ring_allgather_latencies is not None:
                print(
                    f"  Ring ({RING_COLLECTIVE_ALGORITHM}, hidden only): avg={ring_allgather_avg:.3f} ms  "
                    f"min={min(ring_allgather_latencies):.3f} ms  "
                    f"max={max(ring_allgather_latencies):.3f} ms"
                )
            print(f"{'=' * 70}\n")

        del (
            fallback_gathered_hidden,
            fallback_gathered_scale,
            fallback_remap_hidden,
            fallback_permuted_scale,
            remap_hidden_perf,
        )
        torch.xpu.synchronize()
        dist.barrier()
        torch.xpu.empty_cache()

        # --- Accuracy check: unpermute_reducescatter_fusion ---
        expert_output_fp8 = torch.empty_like(remap_hidden_states)
        output_fp8 = torch.empty(TOKENS_PER_RANK, HIDDEN_PARAM, device=device, dtype=HIDDEN_DTYPE)
        try:
            sbuf.unpermute_reducescatter_fusion(
                expert_output=expert_output_fp8,
                handle=handle,
                output=output_fp8,
            )
        except ValueError as exc:
            assert "only supports 16-bit" in str(exc)
        else:
            raise AssertionError("unpermute_reducescatter_fusion should reject FP8 expert_output")

        if rank == 0:
            print("[Accuracy] unpermute_reducescatter_fusion FP8 rejection PASS", flush=True)

        del expert_output_fp8, output_fp8
        torch.xpu.synchronize()
        dist.barrier()
        torch.xpu.empty_cache()

        # --- Performance benchmark: unpermute_reducescatter_fusion with BF16 ---
        # Combine input tensor: bfloat16 per api_config.md.
        # We can't dequant FP4 packed storage back to bf16 directly, and dispatch dtype
        # doesn't affect combine perf, so synthesize fresh bf16 data for the benchmark.
        remap_hidden_bf16 = torch.randn(num_tokens * TOPK, HIDDEN, device=device, dtype=torch.bfloat16)

        output_combine = torch.zeros(TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)

        def run_combine():
            sbuf.unpermute_reducescatter_fusion(
                expert_output=remap_hidden_bf16,
                handle=handle,
                output=output_combine,
            )

        combine_latencies = timed_loop(
            run_combine,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_unpermute_reducescatter",
            rank=rank,
        )
        avg_combine = print_latency_summary("unpermute_reducescatter", combine_latencies, rank)

        fallback_contribution = torch.empty(num_tokens, HIDDEN, device=device, dtype=torch.bfloat16)
        fallback_output = torch.empty(TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)

        def run_combine_fallback():
            torch.ops.symm_mem.local_unpermute_copy_(
                remap_hidden_bf16,
                handle.abs_scatter_idx.contiguous(),
                handle.global_topk_weights.contiguous(),
                0,
                num_tokens,
                fallback_contribution,
            )
            dist.reduce_scatter_tensor(
                fallback_output,
                fallback_contribution,
                group=group,
            )

        fallback_combine_latencies = timed_loop(
            run_combine_fallback,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_fallback_unpermute_reducescatter",
            rank=rank,
        )
        fallback_combine_avg = print_latency_summary(
            "fallback_unpermute_reducescatter",
            fallback_combine_latencies,
            rank,
        )

        def run_collective_reduce_scatter():
            dist.reduce_scatter_tensor(
                fallback_output,
                fallback_contribution,
                group=group,
            )

        collective_reduce_scatter_latencies = timed_loop(
            run_collective_reduce_scatter,
            LOOP,
            WARMUP,
            profile_tag=f"{scheme['name']}_collective_reduce_scatter",
            rank=rank,
        )
        collective_reduce_scatter_avg = print_latency_summary(
            "collective_reduce_scatter",
            collective_reduce_scatter_latencies,
            rank,
        )

        ring_reduce_scatter_latencies, ring_reduce_scatter_avg = None, None
        if RUN_RING_COLLECTIVES:
            # Refresh reference right before ring accuracy check (last collective
            # iteration already populated fallback_output, but be explicit).
            dist.reduce_scatter_tensor(fallback_output, fallback_contribution, group=group)
            ring_reduce_scatter_latencies, ring_reduce_scatter_avg = _bench_ring_reduce_scatter(
                fallback_contribution,
                fallback_output,
                rank,
                world_size,
                group,
                device,
                "ring_reduce_scatter",
            )

        if rank == 0:
            print(f"\n{'=' * 70}")
            print("[Unpermute + Reduce-Scatter Fusion (with Scale)]")
            print(f"  Expert output: dtype={remap_hidden_bf16.dtype} element_size={remap_hidden_bf16.numel()} elements")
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
            if ring_reduce_scatter_latencies is not None:
                print(
                    f"  Ring:        avg={ring_reduce_scatter_avg:.3f} ms  "
                    f"min={min(ring_reduce_scatter_latencies):.3f} ms  "
                    f"max={max(ring_reduce_scatter_latencies):.3f} ms"
                )
            print(f"{'=' * 70}\n")

        torch.xpu.synchronize()
        dist.barrier()
        torch.xpu.empty_cache()

        if rank == 0:
            print(f"[scheme={scheme['name']}] PASSED", flush=True)
    finally:
        pass


def main():
    rank, world_size = init_distributed()
    group = dist.group.WORLD
    device = torch.device("xpu", torch.xpu.current_device())
    torch.manual_seed(2025)

    try:
        for scheme in _select_schemes(sys.argv[1:]):
            _run_scheme(scheme, rank, world_size, group, device)
            torch.xpu.synchronize()
            dist.barrier()
            torch.xpu.empty_cache()

        if rank == 0:
            print("test_symm_buffer_with_scale PASSED", flush=True)
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
