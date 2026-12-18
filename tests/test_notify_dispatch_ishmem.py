#!/usr/bin/env python3
"""
Accuracy test for the cross-NIC-capable (IBGDA) notify_dispatch op:

  torch.ops.symm_mem.notify_dispatch_v2_abs_ishmem
  (csrc/modules/moe_tp/NotifyDispatchISHMEM.cpp)

`torch.ops.symm_mem.notify_dispatch_v2_abs` (csrc/modules/moe_tp/NotifyDispatch.cpp)
builds its global routing tables by directly dereferencing other ranks' raw
symmetric-memory pointers inside a SYCL kernel. That only works for
intra-node peers reachable over PCIe/XeLink P2P -- there is no cross-NIC
path, so it crashes/UB's across node boundaries. notify_dispatch_v2_abs_ishmem
closes that gap by first replicating every rank's local top-k shard to every
other rank over the dual-path iSHMEM ring (direct P2P for intra-node edges,
IBGDA RDMA via ishmemx_putmem_nbi_work_group_qp for NIC edges, selected per
ring edge via RingTopology/rdma_edges), then building the routing tables
locally -- the same counting/prefix-sum math as the intra-node kernel.

This test (like tests/test_ring_ishmem_permute.py) runs under
tests/test_ishmem.sh, which sets ISHMEM_ENABLE_GPU_IPC=0 (disabling the
P2P/IPC transport entirely), so every ring edge here is marked RDMA --
exercising the IBGDA path end-to-end even on a single physical node.

Usage:
    mpirun -n 4 python -u tests/test_notify_dispatch_ishmem.py

    mpirun -n 4 python -u tests/test_notify_dispatch_ishmem.py \
        --tokens-per-rank 512 --topk 8 --num-experts 128
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as init_torch_distributed

from deep_symm.collectives import (
    _ensure_ishmem_runtime,
    finalize_ring_ishmem,
    RingTopology,
)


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


def reference_routing(global_topk_idx: torch.Tensor, num_experts: int):
    """Expert-relative scatter_idx + rows_per_expert + abs_scatter_idx for the
    same (token-major, then k) iteration order as NotifyDispatchGatherLocalKernel,
    using stable per-expert ordering by flattened (token, k) index -- a valid
    (if not bit-identical, since the real kernel's atomic fetch_add order
    across work-groups is not guaranteed) choice of expert-relative position
    assignment. We therefore only check the *grouping*/bijection invariants
    that must hold for the real kernel's output: each expert's assigned rows
    form exactly `rows_per_expert[e]` consecutive abs_scatter_idx slots, and
    abs_scatter_idx is overall a bijection onto [0, total_pairs)."""
    num_tokens, topk = global_topk_idx.shape
    rows_per_expert = torch.zeros(num_experts, dtype=torch.int64, device=global_topk_idx.device)
    flat_experts = global_topk_idx.reshape(-1).long()
    ones = torch.ones_like(flat_experts)
    rows_per_expert.scatter_add_(0, flat_experts, ones)
    return rows_per_expert.to(torch.int32)


def run_accuracy(rank, world_size, topology, tokens_per_rank, topk, num_experts, device, with_weights):
    num_tokens = tokens_per_rank * world_size

    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261101)
    global_topk_idx_ref = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int16, generator=generator).to(
        device=device
    )
    local_topk_idx = global_topk_idx_ref[rank * tokens_per_rank : (rank + 1) * tokens_per_rank].contiguous()

    local_topk_weights = None
    global_topk_weights_ref = None
    if with_weights:
        weight_generator = torch.Generator(device="cpu")
        weight_generator.manual_seed(20261102)
        global_topk_weights_ref = torch.rand((num_tokens, topk), generator=weight_generator).to(
            device=device, dtype=torch.float32
        )
        global_topk_weights_ref /= global_topk_weights_ref.sum(dim=1, keepdim=True)
        local_topk_weights = global_topk_weights_ref[rank * tokens_per_rank : (rank + 1) * tokens_per_rank].contiguous()

    global_topk_idx = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    scatter_idx = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    rows_per_expert = torch.empty((num_experts,), dtype=torch.int32, device=device)
    abs_scatter_idx = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    global_topk_weights = (
        torch.empty((num_tokens, topk), dtype=torch.float32, device=device) if local_topk_weights is not None else None
    )
    torch.ops.symm_mem.notify_dispatch_v2_abs_ishmem(
        local_topk_idx,
        global_topk_idx,
        scatter_idx,
        rows_per_expert,
        abs_scatter_idx,
        tokens_per_rank,
        topk,
        topk,
        num_experts,
        rank,
        world_size,
        topology.as_ints(),
        local_topk_weights,
        global_topk_weights,
    )
    torch.xpu.synchronize()

    # global_topk_idx must exactly match the rank-major gather of every
    # rank's local shard (this part is a byte-exact replication, no atomics
    # involved, so it must be bit-identical).
    torch.testing.assert_close(global_topk_idx, global_topk_idx_ref.to(torch.int32), rtol=0, atol=0)
    if with_weights:
        torch.testing.assert_close(global_topk_weights, global_topk_weights_ref, rtol=0, atol=0)

    # rows_per_expert must match the true per-expert counts.
    rows_per_expert_ref = reference_routing(global_topk_idx, num_experts)
    torch.testing.assert_close(rows_per_expert, rows_per_expert_ref, rtol=0, atol=0)
    assert rows_per_expert.sum().item() == num_tokens * topk

    # abs_scatter_idx must be a bijection onto [0, num_tokens * topk), and
    # every slot assigned to expert e must fall within e's contiguous
    # [prefix[e], prefix[e] + rows_per_expert[e]) region, with prefix being
    # the exclusive prefix sum of rows_per_expert.
    total_pairs = num_tokens * topk
    flat_abs = abs_scatter_idx.reshape(-1).long()
    assert (flat_abs >= 0).all() and (flat_abs < total_pairs).all(), "abs_scatter_idx out of range"
    sorted_abs, _ = torch.sort(flat_abs)
    torch.testing.assert_close(sorted_abs, torch.arange(total_pairs, device=device, dtype=torch.int64), rtol=0, atol=0)

    prefix = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
    prefix[1:] = torch.cumsum(rows_per_expert.long(), dim=0)
    flat_experts = global_topk_idx.reshape(-1).long()
    lower = prefix[flat_experts]
    upper = prefix[flat_experts + 1]
    assert (flat_abs >= lower).all() and (flat_abs < upper).all(), "abs_scatter_idx not grouped by expert"

    if rank == 0:
        print(
            f"notify_dispatch_v2_abs_ishmem: accuracy PASS "
            f"(tokens_per_rank={tokens_per_rank}, topk={topk}, num_experts={num_experts}, "
            f"with_weights={with_weights})",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens-per-rank", type=positive_int, default=512)
    parser.add_argument("--topk", type=positive_int, default=8)
    parser.add_argument("--num-experts", type=positive_int, default=128)
    parser.add_argument("--port", type=int, default=29614)
    args = parser.parse_args()

    rank, world_size = init_distributed(args.port)
    topology = topology_for_world_size(world_size)
    device = torch.device("xpu", torch.xpu.current_device())
    _ensure_ishmem_runtime(
        dist.group.WORLD,
        torch.empty(1, dtype=torch.float32, device=device),
    )

    try:
        run_accuracy(
            rank, world_size, topology, args.tokens_per_rank, args.topk, args.num_experts, device, with_weights=False
        )
        dist.barrier()
        run_accuracy(
            rank, world_size, topology, args.tokens_per_rank, args.topk, args.num_experts, device, with_weights=True
        )
        dist.barrier()
        if rank == 0:
            print("test_notify_dispatch_ishmem PASSED", flush=True)
    finally:
        dist.destroy_process_group()
        finalize_ring_ishmem()


if __name__ == "__main__":
    main()
