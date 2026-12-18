"""Correctness test for the IPC symmetric-memory backend (handle exchange via the c10d store, no MPI).

Usage:
    torchrun --nproc_per_node=4 tests/test_ipc_symm_mem.py
"""

import os

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist

from deep_symm import workspace

NUMEL = 1024


def _expected(rank: int) -> torch.Tensor:
    return torch.arange(NUMEL, dtype=torch.int32) + rank * 100000


def check_world(group, rank: int, world_size: int, name: str) -> None:
    ws = workspace.get_symm_mem(group, name, 1 << 20, backend="ipc")
    assert not ws._fallback, "native IPC exchange failed and fell back to device memory"
    local = ws.get_buffer(rank, (NUMEL,), torch.int32)
    local.copy_(_expected(rank).to(local.device))
    torch.xpu.synchronize()
    ws.barrier()
    for r in range(world_size):
        peer = ws.get_buffer(r, (NUMEL,), torch.int32).cpu()
        assert torch.equal(peer, _expected(r)), f"rank {rank}: wrong data read from peer {r}"
    ws.barrier()


def check_subgroup(rank: int, world_size: int) -> None:
    # A group that does not start at global rank 0 must use its own group rank and store.
    members = list(range(1, world_size))
    sub = dist.new_group(members)
    if rank not in members:
        return
    ws = workspace.get_symm_mem(sub, "sub", 1 << 20, backend="ipc")
    assert not ws._fallback, "subgroup fell back to device memory"
    srank = dist.get_rank(sub)
    ws.get_buffer(srank, (16,), torch.int32).fill_(srank + 7)
    torch.xpu.synchronize()
    ws.barrier()
    for r in range(len(members)):
        assert bool((ws.get_buffer(r, (16,), torch.int32).cpu() == r + 7).all()), f"subgroup rank {srank}: bad peer {r}"
    ws.barrier()


def main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    group = dist.group.WORLD

    check_world(group, rank, world_size, "ipc_a")
    # A second workspace on the same group exercises the per-exchange store key counter.
    check_world(group, rank, world_size, "ipc_b")
    if world_size > 2:
        check_subgroup(rank, world_size)

    dist.barrier()
    if rank == 0:
        print("test_ipc_symm_mem: PASS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
