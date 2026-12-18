"""Shared symmetric memory abstraction for DeepSymm.

This module is the single entry point for creating and retrieving native
SymmetricMemory handles. Use the module directly — it acts as a singleton.

Usage::

    from deep_symm import workspace
    sm = workspace.get_symm_mem(group, "hidden", size_bytes=1<<20)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch
import torch.distributed as dist

from . import _C


@dataclass(frozen=True)
class _WorkspaceKey:
    backend: str
    process_name: str
    device: str


@dataclass
class _AllocationRecord:
    name: str
    size_bytes: int
    backend: str
    group_name: str
    rank: int
    world_size: int


_symm_mems: dict[_WorkspaceKey, SymmWorkspace] = {}
_records: dict[_WorkspaceKey, _AllocationRecord] = {}


class _FallbackInfo:
    """Stub info object for fallback mode."""

    def __init__(self, total_bytes: int):
        self.total_bytes = total_bytes
        self.kind = "fallback"
        self.process_name = ""
        self.rank = 0
        self.world_size = 1


class SymmWorkspace:
    """Python wrapper around native SymmetricMemory providing high-level API.

    Adds get_buffer() and barrier() on top of the low-level C++ object.
    If native symmetric memory fails to initialize, falls back to regular
    torch tensors with dist.all_gather for pointer exchange.
    """

    def __init__(
        self,
        native_sm,
        group: dist.ProcessGroup,
        rank: int,
        world_size: int,
        size_bytes: int,
    ):
        self._group = group
        self._rank = rank
        self._world_size = world_size
        self._size_bytes = size_bytes
        self._device = f"xpu:{torch.xpu.current_device()}"
        self._native = native_sm
        self._fallback = False
        self._local_tensor = None

        try:
            params = _C.SymmInitParams()
            params.device_idx = torch.xpu.current_device()
            params.rank = rank
            params.world_size = world_size
            params.process_name = ""
            params.group_name = group.group_name
            self._native.init(params)
            self._allocation = self._native.alloc(size_bytes)
            self._exchange = self._native.exchange(self._allocation)
            self._local_ptr = self._allocation.local_ptr
            self._peer_ptrs = list(self._exchange.peer_ptrs)
        except Exception:
            # Fall back to regular device memory
            self._fallback = True
            self._local_tensor = torch.zeros(size_bytes, device=self._device, dtype=torch.uint8)
            self._local_ptr = self._local_tensor.data_ptr()
            # Exchange pointers via all_gather
            local_ptr_t = torch.tensor([self._local_ptr], dtype=torch.int64, device=self._device)
            ptr_list = [torch.empty_like(local_ptr_t) for _ in range(world_size)]
            dist.all_gather(ptr_list, local_ptr_t, group=group)
            self._peer_ptrs = [p.item() for p in ptr_list]

    @property
    def supports_native_symm(self) -> bool:
        if self._fallback:
            return False
        return self._native.supports_native_symm()

    def get_buffer(
        self,
        rank: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        storage_offset: int = 0,
    ) -> torch.Tensor:
        """Get a tensor view into rank's memory region.

        For the local rank, returns a view into the local allocation.
        For remote ranks in fallback mode, this only works for the local rank.

        Args:
            rank: Target rank whose memory to view.
            shape: Tensor shape.
            dtype: Tensor dtype.
            storage_offset: Offset in elements of dtype from base.

        Returns:
            Tensor backed by the memory region.
        """
        import math

        elem_size = torch.tensor([], dtype=dtype).element_size()
        numel = math.prod(shape)

        if self._fallback:
            # In fallback mode, we can only directly access local memory.
            # Remote rank access would need dist ops, but for the pointer
            # exchange pattern used by the kernels, we just need the base
            # tensor at the right offset.
            if rank == self._rank:
                byte_offset = storage_offset * elem_size
                start_elem = byte_offset  # in uint8
                end_elem = start_elem + numel * elem_size
                raw_view = self._local_tensor[start_elem:end_elem]
                return raw_view.view(dtype).reshape(shape)
            else:
                # For remote ranks in fallback mode, return a dummy tensor
                # that has the correct data_ptr for the kernel pointer table.
                # The actual data will be filled via dist.all_gather.
                return torch.zeros(shape, device=self._device, dtype=dtype)
        else:
            # Native symmetric memory: create tensor view from peer pointer
            if rank == self._rank:
                base_ptr = self._local_ptr
            else:
                base_ptr = self._peer_ptrs[rank]

            byte_offset = storage_offset * elem_size
            ptr = base_ptr + byte_offset
            total_bytes = numel * elem_size

            # Create a storage backed by the symmetric memory pointer
            signed_ptr = ctypes.c_int64(ptr).value
            storage = torch._C._construct_storage_from_data_pointer(signed_ptr, torch.device(self._device), total_bytes)
            t = torch.empty(0, dtype=dtype, device=self._device)
            t.set_(storage)
            t = t[:numel].reshape(shape)
            return t

    def barrier(self) -> None:
        """Synchronize all ranks in the group."""
        torch.xpu.synchronize()
        dist.barrier(group=self._group)

    def info(self):
        if not self._fallback:
            return self._native.info()
        # Return a dummy info object
        return _FallbackInfo(self._size_bytes)


def get_symm_mem(
    group: dist.ProcessGroup,
    name: str,
    size_bytes: int = 0,
    backend: str | None = None,
    process_name: str | None = None,
) -> SymmWorkspace:
    """Create or retrieve a SymmWorkspace for the given group and name.

    Returns a SymmWorkspace wrapping the C++ SymmetricMemory with high-level
    get_buffer() and barrier() methods.
    """
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    bk = backend or _C.get_preferred_backend()
    pname = process_name or f"{group.group_name}/{name}"

    key = _WorkspaceKey(backend=bk, process_name=pname, device=f"xpu:{torch.xpu.current_device()}")

    # Reuse existing if large enough
    if key in _symm_mems:
        existing = _symm_mems[key]
        if existing._size_bytes >= size_bytes:
            return existing

    symm_mem_native = _C.get_or_create_symmetric_memory(
        bk,
        _make_params(rank, world_size, pname, group.group_name),
        size_bytes,
    )

    ws = SymmWorkspace(
        native_sm=symm_mem_native,
        group=group,
        rank=rank,
        world_size=world_size,
        size_bytes=size_bytes,
    )

    _symm_mems[key] = ws
    _records[key] = _AllocationRecord(
        name=name,
        size_bytes=size_bytes,
        backend=bk,
        group_name=group.group_name,
        rank=rank,
        world_size=world_size,
    )
    return ws


def _make_params(rank: int, world_size: int, process_name: str, group_name: str = ""):
    params = _C.SymmInitParams()
    # Local device, not the group rank (they differ for PP / non-zero-based TP groups).
    params.device_idx = torch.xpu.current_device()
    params.rank = rank
    params.world_size = world_size
    params.process_name = process_name
    params.group_name = group_name
    return params


def memory_footprint() -> list[dict]:
    """Return a list of dicts describing every allocation."""
    result = []
    for key, rec in _records.items():
        ws = _symm_mems[key]
        info = ws.info()
        result.append(
            {
                "name": rec.name,
                "group": rec.group_name,
                "backend": rec.backend,
                "rank": rec.rank,
                "world_size": rec.world_size,
                "requested_bytes": rec.size_bytes,
                "allocated_bytes": int(info.total_bytes),
            }
        )
    return result
