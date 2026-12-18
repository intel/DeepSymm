"""Reproduce: fused_all_gather_matmul gathered_A has garbage remote rank-blocks
when issued back-to-back with other fused collectives (no intervening barrier).

The symmetric-memory P2P gather lacks an internal producer->consumer handshake,
so it relies on the caller having synchronized all ranks beforehand. A single
call bracketed by dist.barrier() is correct (check_isolated); a tight sequence
of fused AG -> fused RS -> fused AG is NOT (check_sequence) for small messages
(the HY V4 attention carrier shape M=256,K=6144,N=160). Large messages
(M=4096) are slow enough to hide the race. Downstream (vLLM-XPU HY V4 eager-SP
attention) runs exactly this back-to-back pattern across 78 layers and gets a
corrupted gathered hidden_states -> accuracy loss. Cloning the output does NOT
help: the data is already wrong at birth.

Run (8 ranks, one per tile):
    ZE_AFFINITY_MASK=0,1,2,3,4,5,6,7 \
    mpirun -n 8 python tests/test_fused_ag_return_a_vs_plain.py
"""

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.async_tp import (  # usort: skip
    _plain_all_gather_matmul,
    fused_all_gather_matmul,
    fused_matmul_reduce_scatter,
)

# (M_shard, N, K): per-rank shard rows, carrier GEMM N, hidden K.
# First row = HY V4 attention carrier (wk_weights_proj) shape that fails.
# Second row = large shape that the existing suite already passes, for contrast.
SHAPES = [
    (256, 160, 6144),
    (4096, 2048, 4096),
]


def check_isolated(rank, world_size, gname, m_shard, n, k):
    """Single fused AG with explicit barriers before and after.

    Rules out a test-side missing barrier: if remote rank-blocks are still
    garbage here, the fused-AG symmetric-memory gather lacks its own
    producer/consumer synchronization for this shape.
    """
    torch.manual_seed(1234 + rank)
    A_shard = torch.rand(m_shard, k, device="xpu", dtype=torch.bfloat16)
    B = torch.rand(k, n, device="xpu", dtype=torch.bfloat16)

    dist.barrier()
    torch.xpu.synchronize()
    plain = torch.ops._c10d_functional.all_gather_into_tensor(A_shard.contiguous(), world_size, gname)
    plain = torch.ops._c10d_functional.wait_tensor(plain).clone()
    dist.barrier()
    torch.xpu.synchronize()

    gA, _ = fused_all_gather_matmul(A_shard, B, gather_dim=0, group_name=gname, return_A=True)
    torch.xpu.synchronize()
    dist.barrier()

    err = (gA.float() - plain.float()).abs().max().item()
    blocks = gA.view(world_size, m_shard, k)
    pblocks = plain.view(world_size, m_shard, k)
    per_block = [(blocks[i].float() - pblocks[i].float()).abs().max().item() for i in range(world_size)]
    print(
        f"[Rank {rank}] iso shape(M={m_shard},N={n},K={k}) err={err:.4e} "
        f"per_block={[format(d, '.3e') for d in per_block]}",
        flush=True,
    )
    return err < 1e-2


def check_shape(rank, world_size, gname, m_shard, n, k):
    torch.manual_seed(1234 + rank)
    A_shard = torch.rand(m_shard, k, device="xpu", dtype=torch.bfloat16)
    B = torch.rand(k, n, device="xpu", dtype=torch.bfloat16)

    # Ground truth the model compares against: tensor_model_parallel_all_gather
    # along dim 0 == all_gather_into_tensor in rank-blocked order.
    plain = torch.ops._c10d_functional.all_gather_into_tensor(A_shard.contiguous(), world_size, gname)
    plain = torch.ops._c10d_functional.wait_tensor(plain)

    gA_pref, _ = _plain_all_gather_matmul(A_shard, B, gather_dim=0, group_name=gname, return_A=True)
    gA_fused, _ = fused_all_gather_matmul(A_shard, B, gather_dim=0, group_name=gname, return_A=True)
    torch.xpu.synchronize()

    raw = (gA_fused.float() - plain.float()).abs().max().item()
    pref_ok = torch.equal(gA_pref, plain)
    fused_ok = torch.equal(gA_fused, plain)

    # Per rank-block max diff: localize which remote shards are wrong.
    blocks = gA_fused.view(world_size, m_shard, k)
    pblocks = plain.view(world_size, m_shard, k)
    per_block = [(blocks[i].float() - pblocks[i].float()).abs().max().item() for i in range(world_size)]

    # Layout probes: is gathered_A a token-interleaved permutation of plain?
    interA = plain.view(world_size, m_shard, k).permute(1, 0, 2).reshape(-1, k)
    interB = plain.view(m_shard, world_size, k).permute(1, 0, 2).reshape(-1, k)
    d_interA = (gA_fused.float() - interA.float()).abs().max().item()
    d_interB = (gA_fused.float() - interB.float()).abs().max().item()

    print(
        f"[Rank {rank}] shape(M={m_shard},N={n},K={k}) "
        f"plain_ref_match={pref_ok} fused_match={fused_ok} raw_max={raw:.4e} "
        f"interA={d_interA:.4e} interB={d_interB:.4e} "
        f"per_block_max={[format(d, '.3e') for d in per_block]}",
        flush=True,
    )
    return fused_ok


def check_sequence(rank, world_size, gname, m_shard, n, k, barrier_before=False):
    """Issue fused AG back-to-back with a fused RS and another fused AG.

    Mirrors HY V4's per-layer fused AG -> local GEMMs -> fused RS -> next-layer
    fused AG with no intervening barrier. With barrier_before=True we add the
    cross-rank barrier the fused path is missing; it makes the gather correct,
    confirming the root cause is a missing producer->consumer handshake.
    """
    torch.manual_seed(1234 + rank)
    total = world_size * m_shard
    A_shard = torch.rand(m_shard, k, device="xpu", dtype=torch.bfloat16)
    B = torch.rand(k, n, device="xpu", dtype=torch.bfloat16)
    A_rs = torch.rand(total, k, device="xpu", dtype=torch.bfloat16)
    B_rs = torch.rand(k, k, device="xpu", dtype=torch.bfloat16)

    plain = torch.ops._c10d_functional.all_gather_into_tensor(A_shard.contiguous(), world_size, gname)
    plain = torch.ops._c10d_functional.wait_tensor(plain).clone()

    if barrier_before:
        dist.barrier()
        torch.xpu.synchronize()
    gA, _ = fused_all_gather_matmul(A_shard, B, gather_dim=0, group_name=gname, return_A=True)
    torch.xpu.synchronize()
    err_birth = (gA.float() - plain.float()).abs().max().item()

    # o_proj fused reduce_scatter then next layer's fused AG reuse the workspace.
    _ = fused_matmul_reduce_scatter(A_rs, B_rs, "sum", 0, gname)
    _ = fused_all_gather_matmul(A_shard, B, gather_dim=0, group_name=gname, return_A=True)
    torch.xpu.synchronize()
    err_held = (gA.float() - plain.float()).abs().max().item()

    blocks = gA.view(world_size, m_shard, k)
    pblocks = plain.view(world_size, m_shard, k)
    per_block = [(blocks[i].float() - pblocks[i].float()).abs().max().item() for i in range(world_size)]
    print(
        f"[Rank {rank}] seq barrier_before={barrier_before} "
        f"shape(M={m_shard},N={n},K={k}) "
        f"err_at_birth={err_birth:.4e} err_after_hold={err_held:.4e} "
        f"per_block_after={[format(d, '.3e') for d in per_block]}",
        flush=True,
    )
    return err_held < 1e-2


def main():
    rank, world_size, _ = init_distributed("29517")
    gname = dist.group.WORLD.group_name
    all_ok = True
    for m_shard, n, k in SHAPES:
        all_ok &= check_isolated(rank, world_size, gname, m_shard, n, k)
    for m_shard, n, k in SHAPES:
        all_ok &= check_shape(rank, world_size, gname, m_shard, n, k)
    # barrier_before=True should make even the small shape correct.
    for m_shard, n, k in SHAPES:
        check_sequence(rank, world_size, gname, m_shard, n, k, barrier_before=True)
    for m_shard, n, k in SHAPES:
        all_ok &= check_sequence(rank, world_size, gname, m_shard, n, k)
    assert all_ok, f"[Rank {rank}] fused gathered_A corrupted (see per_block_max / overwritten)"
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
