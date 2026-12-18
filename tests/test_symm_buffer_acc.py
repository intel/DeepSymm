"""SymmBuffer accuracy checks.

Run with ``torchrun --standalone --nproc-per-node=4 tests/test_symm_buffer_acc.py``.
"""

import math
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from distributed_utils import init_distributed as _init_torch_distributed  # noqa: E402

from deep_symm.moe_tp import SymmBuffer  # noqa: E402  # usort: skip

# ---------------------------------------------------------------------------
# Fixed parameters (from bug report); num_ranks is derived from world_size.
# ---------------------------------------------------------------------------
NUM_TOKENS_PER_RANK = 256
HIDDEN = 4096
NUM_TOPK = 8
NUM_EXPERTS = 64
NUM_ITERATIONS = 300
DISPATCH_GROUP_SIZE = 128
SCALE_COLS = (HIDDEN + DISPATCH_GROUP_SIZE - 1) // DISPATCH_GROUP_SIZE

# Tolerance for combine (BF16 weighted-sum + reduce-scatter may differ by a
# few ULPs from the reference due to different accumulation order; a real bug
# would produce errors orders of magnitude larger).
# atol scales with sqrt(world_size) because the ring does (ws-1) bf16 read→
# fp32-add→bf16-write round-trips, so ULP-level noise grows with ring depth.
# Baseline is tuned for ws=4.
COMBINE_RTOL = 0.02  # 2 %
COMBINE_ATOL_BASE = 0.05  # absolute, for ws=4 baseline
COMBINE_ATOL_BASE_WS = 4


# ---------------------------------------------------------------------------
# Distributed init
# ---------------------------------------------------------------------------
def init_dist(port: int = 29617) -> tuple[int, int, dist.ProcessGroup, str]:
    rank, world_size, local_rank = _init_torch_distributed(str(port))
    if world_size not in (4, 8) and rank == 0:
        print(f"WARNING: expected 4 or 8 ranks, got {world_size}. Proceeding anyway.", flush=True)

    group = dist.new_group(list(range(world_size)))
    return rank, world_size, group, f"xpu:{local_rank}"


# ---------------------------------------------------------------------------
# Reference: dispatch  (allgather + byte-copy permute — exact by definition)
# ---------------------------------------------------------------------------
def reference_dispatch(
    hidden_fp8: torch.Tensor,  # [T/R, H]  fp8 (this rank)
    abs_scatter_idx: torch.Tensor,  # [T, K]    int32 (global)
    world_size: int,
    group: dist.ProcessGroup,
    device: str,
) -> torch.Tensor:
    """Allgather FP8 shards, then scatter-permute by abs_scatter_idx."""
    T_per_rank, H = hidden_fp8.shape
    T = T_per_rank * world_size
    K = abs_scatter_idx.shape[1]
    remap_rows = T * K

    # 1) Allgather all ranks' FP8 shards -> [T, H]
    gathered = torch.empty(T, H, device=device, dtype=torch.float8_e4m3fn)
    dist.all_gather_into_tensor(gathered, hidden_fp8, group=group)

    # 2) Scatter permute: ref_remap[abs_scatter_idx[t, k]] = gathered[t]
    #    (byte copy, no arithmetic, zero precision loss)
    ref_remap = torch.zeros(remap_rows, H, device=device, dtype=torch.float8_e4m3fn)
    flat_dst = abs_scatter_idx.reshape(-1)  # [T*K]
    # Expand each token to topk copies
    token_repeated = gathered.unsqueeze(1).expand(T, K, H).reshape(-1, H)  # [T*K, H]
    valid = flat_dst >= 0
    ref_remap[flat_dst[valid].long()] = token_repeated[valid]
    return ref_remap


def reference_permuted_scale(
    local_scale: torch.Tensor,  # [T/R, scale_cols] float32 (this rank)
    abs_scatter_idx: torch.Tensor,  # [T, K] int32 (global)
    world_size: int,
    group: dist.ProcessGroup,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allgather per-token scale, then scatter it into expert-row layout."""
    T_per_rank, scale_cols = local_scale.shape
    T = T_per_rank * world_size
    K = abs_scatter_idx.shape[1]
    remap_rows = T * K

    global_scale = torch.empty(T, scale_cols, device=device, dtype=torch.float32)
    dist.all_gather_into_tensor(global_scale, local_scale, group=group)

    permuted_scale = torch.zeros(remap_rows, scale_cols, device=device, dtype=torch.float32)
    flat_dst = abs_scatter_idx.reshape(-1)
    token_scale = global_scale.unsqueeze(1).expand(T, K, scale_cols).reshape(-1, scale_cols)
    valid = flat_dst >= 0
    permuted_scale[flat_dst[valid].long()] = token_scale[valid]
    return global_scale, permuted_scale


# ---------------------------------------------------------------------------
# Reference: combine  (weighted unpermute + reduce-scatter)
# ---------------------------------------------------------------------------
def reference_combine(
    expert_output: torch.Tensor,  # [T*K, H]  bf16 — this rank's partial FFN result
    abs_scatter_idx: torch.Tensor,  # [T, K]    int32
    global_topk_weights: torch.Tensor,  # [T, K]    float32
    world_size: int,
    group: dist.ProcessGroup,
    device: str,
) -> torch.Tensor:
    """
    Each rank holds a different partial FFN result (TP weight shard).
    Reference output[r][i] = sum_{r'} local_unpermute_r'[ r*T_per_rank + i ]

    Computed via:
      1) Each rank builds local_contribution[T, H] = weighted sum over topk
      2) dist.reduce_scatter_tensor sums across TP ranks and scatters
    """
    T_full = abs_scatter_idx.shape[0]  # total tokens across all ranks
    T_per_rank = T_full // world_size
    H = expert_output.shape[1]
    K = abs_scatter_idx.shape[1]

    # Weighted unpermute: local_contribution[t] = sum_k expert_output[idx[t,k]] * w[t,k]
    # Use float32 for the accumulation to keep reference numerics clean.
    local_contribution = torch.zeros(T_full, H, device=device, dtype=torch.float32)
    for k in range(K):
        slot = abs_scatter_idx[:, k].long()  # [T]
        valid = slot >= 0
        local_contribution[valid] += expert_output[slot[valid]].float() * global_topk_weights[valid, k].unsqueeze(1)

    # reduce_scatter: ref_output gets sum over all ranks of their local_contribution,
    # restricted to this rank's token chunk.
    ref_output = torch.empty(T_per_rank, H, device=device, dtype=torch.bfloat16)
    dist.reduce_scatter_tensor(
        ref_output,
        local_contribution.to(torch.bfloat16),
        group=group,
    )
    return ref_output


# ---------------------------------------------------------------------------
# Main test loop
# ---------------------------------------------------------------------------
def main() -> None:
    rank, world_size, group, device = init_dist()

    # Instantiate SymmBuffer with exact bug-report parameters
    sbuf = SymmBuffer(
        group=group,
        num_max_tokens_per_rank=NUM_TOKENS_PER_RANK,
        hidden=HIDDEN,
        num_topk=NUM_TOPK,
        dispatch_scale_dtype=torch.float32,
        dispatch_group_size=None,  # scale_cols=0 (no FP8 scale)
    )
    sbuf_scale = SymmBuffer(
        group=group,
        num_max_tokens_per_rank=NUM_TOKENS_PER_RANK,
        hidden=HIDDEN,
        num_topk=NUM_TOPK,
        dispatch_scale_dtype=torch.float32,
        dispatch_group_size=DISPATCH_GROUP_SIZE,
    )
    for buffer in (sbuf, sbuf_scale):
        if buffer._fusion_ring_combine:
            assert buffer._backend_stream is None
            assert buffer._unpermute_send_slots is None
            assert buffer._unpermute_recv_buf is None
        else:
            assert buffer._backend_stream is not None
            assert buffer._unpermute_send_slots is not None
            assert buffer._unpermute_recv_buf is not None
            assert len(buffer._unpermute_peer_slots) == world_size

    T_total = NUM_TOKENS_PER_RANK * world_size  # 2048
    remap_rows = T_total * NUM_TOPK  # 16384

    if rank == 0:
        print("=" * 60, flush=True)
        print("[Config] SymmBuffer parameters:", flush=True)
        print(f"  num_max_tokens_per_rank={NUM_TOKENS_PER_RANK}  hidden={HIDDEN}  num_topk={NUM_TOPK}", flush=True)
        print(
            f"  dispatch_hidden_dtype={torch.float8_e4m3fn} element_size={NUM_TOKENS_PER_RANK * HIDDEN} elements",
            flush=True,
        )
        print(
            f"  combine_dtype={torch.bfloat16} element_size={remap_rows * HIDDEN} elements",
            flush=True,
        )
        print(
            f"  scale_dtype={torch.float32} "
            f"element_size={NUM_TOKENS_PER_RANK * sbuf.scale_cols} elements  "
            f"scale_cols={sbuf.scale_cols}",
            flush=True,
        )
        print(f"  num_ranks={world_size}  workspace_size_bytes={sbuf.workspace_size_bytes}", flush=True)
        print(
            f"  fusion_ring_dispatch={sbuf._fusion_ring_dispatch}  fusion_ring_combine={sbuf._fusion_ring_combine}",
            flush=True,
        )
        print(f"[Config] Running {NUM_ITERATIONS} iterations ...", flush=True)
        print("=" * 60, flush=True)

    dispatch_fails = 0
    scale_dispatch_fails = 0
    combine_fails = 0
    first_dispatch_fail = None
    first_scale_dispatch_fail = None
    first_combine_fail = None

    combine_atol = COMBINE_ATOL_BASE * math.sqrt(world_size / COMBINE_ATOL_BASE_WS)
    if rank == 0:
        print(
            f"[Config] combine tolerance: rtol={COMBINE_RTOL}  atol={combine_atol:.4f} "
            f"(scaled from base {COMBINE_ATOL_BASE} for ws={world_size} vs baseline ws={COMBINE_ATOL_BASE_WS})",
            flush=True,
        )

    for it in range(NUM_ITERATIONS):
        # ------------------------------------------------------------------
        # Build consistent global routing (same seed on all ranks)
        # ------------------------------------------------------------------
        torch.manual_seed(it * 31 + 3)
        global_topk_idx = torch.randint(0, NUM_EXPERTS, (T_total, NUM_TOPK), device=device, dtype=torch.int32)
        global_topk_weights = torch.rand(T_total, NUM_TOPK, device=device, dtype=torch.float32)
        global_topk_weights /= global_topk_weights.sum(dim=1, keepdim=True)

        # Per-rank slice of routing tables
        s, e = rank * NUM_TOKENS_PER_RANK, (rank + 1) * NUM_TOKENS_PER_RANK
        topk_idx = global_topk_idx[s:e].contiguous()
        topk_weights = global_topk_weights[s:e].contiguous()

        # Per-rank FP8 hidden shard (each rank has different tokens)
        torch.manual_seed(it * 1000 + rank)
        hidden_bf16 = torch.randn(NUM_TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)
        hidden_fp8 = hidden_bf16.to(torch.float8_e4m3fn)
        local_scale = torch.rand(NUM_TOKENS_PER_RANK, SCALE_COLS, device=device, dtype=torch.float32)

        # ==================================================================
        # STEP 1: allgather_local_permute_fusion
        # ==================================================================
        remap_hidden = torch.zeros(remap_rows, HIDDEN, device=device, dtype=torch.float8_e4m3fn)
        remap_hidden, handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap_hidden,
        )
        torch.xpu.synchronize()

        # Reference dispatch: allgather + byte-copy permute (should be exact)
        ref_remap = reference_dispatch(hidden_fp8, handle.abs_scatter_idx, world_size, group, device)
        torch.xpu.synchronize()

        dispatch_ok = torch.equal(remap_hidden, ref_remap)
        if not dispatch_ok:
            dispatch_fails += 1
            if first_dispatch_fail is None:
                first_dispatch_fail = it
                bad = (remap_hidden.view(torch.int8) != ref_remap.view(torch.int8)).cpu()
                bad_rows = bad.any(dim=1).nonzero(as_tuple=False).flatten()
                print(
                    f"[rank={rank}] *** DISPATCH FAIL  iter={it} ***\n"
                    f"  differing elements : {int(bad.sum().item())} / {remap_hidden.numel()}\n"
                    f"  first bad rows     : {bad_rows[:8].tolist()}",
                    flush=True,
                )

        # ==================================================================
        # STEP 1b: allgather_local_permute_fusion_with_scale
        # ==================================================================
        remap_hidden_scale = torch.zeros(remap_rows, HIDDEN, device=device, dtype=torch.float8_e4m3fn)
        remap_hidden_scale, permuted_scale, scale_handle = sbuf_scale.allgather_local_permute_fusion_with_scale(
            hidden_shard=hidden_fp8,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remap_hidden_scale,
            scale=local_scale,
        )
        torch.xpu.synchronize()

        ref_global_scale, ref_permuted_scale = reference_permuted_scale(
            local_scale, scale_handle.abs_scatter_idx, world_size, group, device
        )
        ref_remap_scale = reference_dispatch(hidden_fp8, scale_handle.abs_scatter_idx, world_size, group, device)
        torch.xpu.synchronize()

        scale_dispatch_ok = (
            torch.equal(remap_hidden_scale, ref_remap_scale)
            and torch.equal(scale_handle.global_scale, ref_global_scale)
            and torch.equal(permuted_scale, ref_permuted_scale)
            and torch.equal(scale_handle.permuted_scale, ref_permuted_scale)
            and torch.equal(scale_handle.global_topk_weights, global_topk_weights)
        )
        if not scale_dispatch_ok:
            scale_dispatch_fails += 1
            if first_scale_dispatch_fail is None:
                first_scale_dispatch_fail = it
                hidden_bad = (remap_hidden_scale.view(torch.int8) != ref_remap_scale.view(torch.int8)).cpu()
                global_scale_diff = (scale_handle.global_scale - ref_global_scale).abs().cpu()
                permuted_scale_diff = (permuted_scale - ref_permuted_scale).abs().cpu()
                weights_diff = (scale_handle.global_topk_weights - global_topk_weights).abs().cpu()
                print(
                    f"[rank={rank}] *** SCALE DISPATCH FAIL  iter={it} ***\n"
                    f"  hidden differing elements : {int(hidden_bad.sum().item())} / {remap_hidden_scale.numel()}\n"
                    f"  global_scale max diff    : {global_scale_diff.max().item():.6f}\n"
                    f"  permuted_scale max diff  : {permuted_scale_diff.max().item():.6f}\n"
                    f"  global_weights max diff  : {weights_diff.max().item():.6f}",
                    flush=True,
                )

        # ==================================================================
        # STEP 2: unpermute_reducescatter_fusion
        # Simulate TP: each rank has a DIFFERENT partial FFN output
        # ==================================================================
        torch.manual_seed(it * 2000 + rank)
        expert_output = torch.randn(remap_rows, HIDDEN, device=device, dtype=torch.bfloat16)

        output = torch.zeros(NUM_TOKENS_PER_RANK, HIDDEN, device=device, dtype=torch.bfloat16)
        sbuf.unpermute_reducescatter_fusion(
            expert_output=expert_output,
            handle=handle,
            output=output,
        )
        torch.xpu.synchronize()

        # Reference combine: manual weighted-sum + reduce_scatter
        ref_output = reference_combine(
            expert_output,
            handle.abs_scatter_idx,
            handle.global_topk_weights,
            world_size,
            group,
            device,
        )
        torch.xpu.synchronize()

        combine_ok = torch.allclose(
            output.float(),
            ref_output.float(),
            rtol=COMBINE_RTOL,
            atol=combine_atol,
        )
        if not combine_ok:
            combine_fails += 1
            if first_combine_fail is None:
                first_combine_fail = it
                diff = (output.float() - ref_output.float()).abs().cpu()
                print(
                    f"[rank={rank}] *** COMBINE FAIL  iter={it} ***\n"
                    f"  max_abs_diff  : {diff.max().item():.6f}\n"
                    f"  mean_abs_diff : {diff.mean().item():.6f}\n"
                    f"  elements >0.5 : {int((diff > 0.5).sum().item())} / {diff.numel()}",
                    flush=True,
                )

        if (it + 1) % 50 == 0:
            print(
                f"[rank={rank}] iter {it + 1:3d}/{NUM_ITERATIONS}  "
                f"dispatch_fails={dispatch_fails}  "
                f"scale_dispatch_fails={scale_dispatch_fails}  "
                f"combine_fails={combine_fails}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    dist.barrier(group=group)

    # Gather per-rank failure counts (and first-fail iters) so the summary can
    # show a per-rank breakdown plus aggregated totals.
    local_stats = {
        "rank": rank,
        "dispatch_fails": dispatch_fails,
        "scale_dispatch_fails": scale_dispatch_fails,
        "combine_fails": combine_fails,
        "first_dispatch_fail": first_dispatch_fail,
        "first_scale_dispatch_fail": first_scale_dispatch_fail,
        "first_combine_fail": first_combine_fail,
    }
    all_stats = [None] * world_size
    dist.all_gather_object(all_stats, local_stats, group=group)

    if rank == 0:
        total_dispatch = sum(s["dispatch_fails"] for s in all_stats)
        total_scale = sum(s["scale_dispatch_fails"] for s in all_stats)
        total_combine = sum(s["combine_fails"] for s in all_stats)

        def _first(values):
            vs = [v for v in values if v is not None]
            return min(vs) if vs else None

        first_dispatch = _first([s["first_dispatch_fail"] for s in all_stats])
        first_scale = _first([s["first_scale_dispatch_fail"] for s in all_stats])
        first_combine = _first([s["first_combine_fail"] for s in all_stats])

        print("\n" + "=" * 60, flush=True)
        print(f"SUMMARY  ({NUM_ITERATIONS} iterations, {world_size} ranks)", flush=True)
        print(
            f"  dispatch_hidden_dtype={torch.float8_e4m3fn} element_size={NUM_TOKENS_PER_RANK * HIDDEN} elements",
            flush=True,
        )
        print(
            f"  combine_dtype={torch.bfloat16} element_size={remap_rows * HIDDEN} elements",
            flush=True,
        )
        print(
            f"  scale_dtype={torch.float32} element_size={NUM_TOKENS_PER_RANK * SCALE_COLS} elements",
            flush=True,
        )
        print("-" * 60, flush=True)
        print(
            f"  {'rank':>4}  {'dispatch':>10}  {'scale_disp':>12}  {'combine':>10}",
            flush=True,
        )
        for s in sorted(all_stats, key=lambda x: x["rank"]):

            def _fmt(count, first):
                return f"{count}" + (f" (@{first})" if first is not None else "")

            print(
                f"  {s['rank']:>4}  "
                f"{_fmt(s['dispatch_fails'], s['first_dispatch_fail']):>10}  "
                f"{_fmt(s['scale_dispatch_fails'], s['first_scale_dispatch_fail']):>12}  "
                f"{_fmt(s['combine_fails'], s['first_combine_fail']):>10}",
                flush=True,
            )
        print("-" * 60, flush=True)
        print(
            f"  allgather_local_permute_fusion  fails : {total_dispatch}"
            + (f"  (first at iter {first_dispatch})" if first_dispatch is not None else ""),
            flush=True,
        )
        print(
            f"  allgather_local_permute_fusion_with_scale  fails : {total_scale}"
            + (f"  (first at iter {first_scale})" if first_scale is not None else ""),
            flush=True,
        )
        print(
            f"  unpermute_reducescatter_fusion  fails : {total_combine}"
            + (f"  (first at iter {first_combine})" if first_combine is not None else ""),
            flush=True,
        )
        print("-" * 60, flush=True)
        if total_dispatch == 0 and total_scale == 0 and total_combine == 0:
            print("RESULT: All iterations PASSED — no accuracy issue in this environment.", flush=True)
        elif total_dispatch > 0 and total_scale == 0 and total_combine == 0:
            print("RESULT: BUG ISOLATED -> allgather_local_permute_fusion (dispatch)", flush=True)
        elif total_dispatch == 0 and total_scale > 0 and total_combine == 0:
            print("RESULT: BUG ISOLATED -> allgather_local_permute_fusion_with_scale (dispatch)", flush=True)
        elif total_dispatch == 0 and total_scale == 0 and total_combine > 0:
            print("RESULT: BUG ISOLATED -> unpermute_reducescatter_fusion (combine)", flush=True)
        else:
            print("RESULT: Failures in multiple paths.", flush=True)
        print("=" * 60, flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
