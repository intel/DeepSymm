"""Collective operations backed by symmetric memory and iSHMEM."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory

__all__ = [
    "all_gather_into_tensor",
    "all_gatherv",
    "all_reduce_out_of_place",
    "PeerTopology",
    "RingTopology",
    "finalize_ring_ishmem",
    "one_shot_all_reduce",
    "one_shot_all_reduce_ishmem",
    "one_shot_all_reduce_out_of_place",
    "one_shot_all_reduce_out_of_place_graph",
    "one_shot_all_reduce_out_of_place_graph_ab",
    "push_reduce_scatter",
    "query_deepsymm_allreduce_size",
    "reduce_scatter_tensor",
    "reduce_scatterv",
    "ring_allgather_ishmem",
    "ring_reduce_scatter_ishmem",
    "ring_two_shot_all_reduce_ishmem",
    "two_shot_all_reduce",
    "two_shot_all_reduce_ishmem",
    "two_shot_all_reduce_out_of_place",
    "two_shot_all_reduce_out_of_place_graph_ab",
]

_KIB = 1024

# Per-world-size all-reduce limits (BF16 kernel time, 2 KiB-step sweep, see allreduce.md):
#   one_shot_max_bytes: largest message ``all_reduce_out_of_place`` sends through the
#       one-shot kernel; larger messages use two-shot.
#   deepsymm_max_bytes: largest message for which DeepSymm is at least 10% faster than oneCCL.
#       The 2-rank value comes from single-signal one-shot (see _SINGLE_SIGNAL_BYTES).
_ALL_REDUCE_LIMITS = {
    2: (256 * _KIB, 1024 * _KIB),
    4: (52 * _KIB, 384 * _KIB),
    8: (72 * _KIB, 400 * _KIB),
}
# Enlarged 8-rank all-reduce limit for UPI-only cross-socket topologies
# (opt-in via DEEPSYMM_CROSS_SWITCH_WITH_UPI=1). On 8-GPU dual-NUMA UPI-only
# systems (e.g. CRIx8), Hier8TwoShot beats oneCCL by 20%-34% up to 4096 KiB.
_ALL_REDUCE_MAX_BYTES_8 = 4096 * _KIB
_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
_FALSY_ENV_VALUES = {"0", "false", "no", "off"}
# Two ranks: ``all_reduce_out_of_place`` uses single-signal one-shot for messages in (low, high]
# bytes, where it beats one-shot and two-shot by at least 5% both with a clean cache and right
# after 48 MiB of writes (graph replay on 2 CRI cards over PCIe). Below, per-work-group
# signalling is as fast; high is the 2-rank DeepSymm limit.
_SINGLE_SIGNAL_BYTES = (40 * _KIB, 1024 * _KIB)

_MAX_WORK_GROUPS = 256
_BUFFER_SLOTS = 2
_GRAPH_SIGNAL_STRIDE = 16
_GRAPH_ITERATION_STRIDE = 8
# Flat one-shot (2) + flat two-shot (2 slots x 2 phases) + 8-rank hierarchical one-shot (2 x 2)
# + 8-rank hierarchical two-shot (2 x 3).
_SIGNAL_REGIONS = 16
_HIER8_WORLD_SIZE = 8
_ALIGNMENT = 128

_REDUCTION_DTYPES = {torch.bfloat16, torch.float16, torch.float32}
_ALL_GATHER_DTYPES = (
    _REDUCTION_DTYPES
    | {torch.int32, torch.int16, torch.int8}
    | {
        dtype
        for dtype in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dtype is not None
    }
)
_DEEP_SYMM_LOADED = False
_ISHMEM_COLLECTIVES_LOADED = False
_ISHMEM_RUNTIME_GROUPS: set[tuple[int, int]] = set()
_ISHMEM_RUNTIME_LOCK = threading.Lock()


def _load_deep_symm_ops() -> None:
    global _DEEP_SYMM_LOADED
    if not _DEEP_SYMM_LOADED:
        from .. import _C  # noqa: F401

        _DEEP_SYMM_LOADED = True


def _load_ishmem_collectives_ops() -> None:
    global _ISHMEM_COLLECTIVES_LOADED
    if not _ISHMEM_COLLECTIVES_LOADED:
        # deep_symm_ishmem has no Python-level API: its ops are registered as a
        # side effect of TORCH_LIBRARY_FRAGMENT/TORCH_LIBRARY_IMPL static
        # initializers in RingAllgatherISHMEM.cpp / RingReduceScatterISHMEM.cpp /
        # AllreduceISHMEM.cpp. It is therefore loaded as a plain shared library
        # (dlopen via torch.ops.load_library) rather than imported as a Python
        # extension module, so it does not need a PyInit_*/PYBIND11_MODULE
        # entry point.
        import importlib.util

        spec = importlib.util.find_spec("deep_symm_ishmem")
        if spec is None or spec.origin is None:
            raise ImportError("could not locate the compiled deep_symm_ishmem extension")
        torch.ops.load_library(spec.origin)

        _ISHMEM_COLLECTIVES_LOADED = True


def _ensure_ishmem_runtime(
    group: dist.ProcessGroup,
    reference: torch.Tensor,
) -> tuple[int, int]:
    _load_ishmem_collectives_ops()
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    key = (id(group), reference.device.index or 0)
    with _ISHMEM_RUNTIME_LOCK:
        if key not in _ISHMEM_RUNTIME_GROUPS:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            master_port = os.environ.get("MASTER_PORT", "")
            if master_port and os.environ.get("I_MPI_MPCP_SERVER_PORT", "") == master_port:
                os.environ["I_MPI_MPCP_SERVER_PORT"] = str(int(master_port) + 1)
            local_unique_id = list(torch.ops.deep_symm._ishmem_get_unique_id()) if rank == 0 else None
            unique_ids: list[list[int] | None] = [None] * world_size
            dist.all_gather_object(unique_ids, local_unique_id, group=group)
            root_unique_id = unique_ids[0]
            if root_unique_id is None:
                raise RuntimeError("failed to receive the root iSHMEM unique ID")
            torch.ops.deep_symm._ishmem_init(
                reference,
                root_unique_id,
                rank,
                world_size,
            )
            _ISHMEM_RUNTIME_GROUPS.add(key)
    return rank, world_size


def _all_reduce_limits(world_size: int) -> tuple[int, int]:
    if world_size not in _ALL_REDUCE_LIMITS:
        raise ValueError(
            f"DeepSymm all-reduce tuning only covers world sizes {sorted(_ALL_REDUCE_LIMITS)}, got {world_size}"
        )
    return _ALL_REDUCE_LIMITS[world_size]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUTHY_ENV_VALUES:
        return True
    if value in _FALSY_ENV_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean (0/1/false/true/no/yes/off/on), got {raw!r}")


def _parse_allreduce_max_bytes_env() -> dict[int, int]:
    """Parse ``DEEPSYMM_ALLREDUCE_MAX_BYTES`` (comma-separated ``<world_size>:<bytes>`` pairs)."""
    name = "DEEPSYMM_ALLREDUCE_MAX_BYTES"
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return {}
    overrides: dict[int, int] = {}
    for entry in raw.split(","):
        item = entry.strip()
        parts = item.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"{name}: expected '<world_size>:<bytes>' entries, got {raw!r}")
        try:
            ws = int(parts[0].strip())
            max_bytes = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(f"{name}: world_size and bytes must be integers, got {item!r}") from exc
        if ws not in _ALL_REDUCE_LIMITS:
            raise ValueError(f"{name}: unsupported world_size {ws} (expected one of {sorted(_ALL_REDUCE_LIMITS)})")
        if ws in overrides:
            raise ValueError(f"{name}: duplicate world_size {ws} in {raw!r}")
        if max_bytes < 0:
            raise ValueError(f"{name}: bytes must be non-negative for world_size {ws}, got {max_bytes}")
        overrides[ws] = max_bytes
    return overrides


def query_deepsymm_allreduce_size(world_size: int) -> int:
    """Largest message size in bytes for which DeepSymm all-reduce is recommended over oneCCL.

    Only world sizes 2, 4 and 8 are supported; others raise ``ValueError``.

    On UPI-only cross-socket topologies (e.g. 8-GPU dual-NUMA systems without XeLink/NIC
    cross-socket fabrics), set ``DEEPSYMM_CROSS_SWITCH_WITH_UPI=1`` to raise the 8-rank
    limit to ``_ALL_REDUCE_MAX_BYTES_8`` (4 MiB). For custom per-world-size overrides
    (taking precedence over ``DEEPSYMM_CROSS_SWITCH_WITH_UPI``), set
    ``DEEPSYMM_ALLREDUCE_MAX_BYTES`` to comma-separated ``<world_size>:<bytes>`` pairs
    (e.g. ``8:4194304``, or ``8:0`` to disable).
    """
    default_max_bytes = _all_reduce_limits(world_size)[1]
    upi_cross_switch = _env_flag("DEEPSYMM_CROSS_SWITCH_WITH_UPI", default=False)
    overrides = _parse_allreduce_max_bytes_env()
    if world_size in overrides:
        return overrides[world_size]
    if upi_cross_switch and world_size == _HIER8_WORLD_SIZE:
        return _ALL_REDUCE_MAX_BYTES_8
    return default_max_bytes


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _use_hier8(group: dist.ProcessGroup) -> bool:
    # 8 ranks (2 sockets x 4 GPUs) always use the hierarchical all-reduce kernels.
    return dist.get_world_size(group) == _HIER8_WORLD_SIZE


def _two_shot_data_bytes(input: torch.Tensor, world_size: int, hier8: bool) -> int:
    # Per slot: inbox + gather regions; the hierarchical kernel adds two cross-socket chunks.
    slot_numel = 2 * input.numel() + (2 * input.numel() // world_size if hier8 else 0)
    return _BUFFER_SLOTS * slot_numel * input.element_size()


def _group_or_default(group: dist.ProcessGroup | None) -> dist.ProcessGroup:
    if not dist.is_initialized():
        raise RuntimeError("one-shot collectives require an initialized torch.distributed process group")
    return dist.group.WORLD if group is None else group


def _pointer_tensor(pointers: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [ctypes.c_int64(pointer).value for pointer in pointers],
        dtype=torch.int64,
        device=device,
    )


@dataclass
class _Resources:
    storage: torch.Tensor
    workspace: object
    capacity_bytes: int
    rank_buffers: torch.Tensor
    signal_pads: torch.Tensor
    iteration_state: torch.Tensor | None


class _WorkspaceManager:
    def __init__(self, group: dist.ProcessGroup, collective: str):
        self.group = group
        self.collective = collective
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.group_name = group.group_name
        self.device = torch.device("xpu", torch.xpu.current_device())
        self.resources: _Resources | None = None
        self.retired_resources: list[_Resources] = []
        self.iteration = 0
        self.device_offsets: dict[tuple[tuple[int, ...], int], torch.Tensor] = {}
        self.lock = threading.Lock()

    def _build_resources(self, required_data_bytes: int) -> _Resources:
        capacity_bytes = _align_up(max(required_data_bytes, 16), _ALIGNMENT)
        signal_slots = _SIGNAL_REGIONS * self.world_size * _MAX_WORK_GROUPS
        signal_bytes = signal_slots * torch.empty((), dtype=torch.int32).element_size()
        # Dedicated allocation: not shared with the per-group workspace used by other modules.
        storage = _SymmetricMemory.empty_strided_p2p(
            (capacity_bytes + signal_bytes,), (1,), torch.uint8, self.device, self.group_name
        )
        workspace = _SymmetricMemory.rendezvous(storage)

        rank_buffers = []
        signal_pads = []
        local_pad = None
        pad_offset_i32 = capacity_bytes // torch.empty((), dtype=torch.int32).element_size()
        for peer in range(self.world_size):
            data = workspace.get_buffer(peer, (1,), torch.uint8, storage_offset=0)
            pad = workspace.get_buffer(peer, (signal_slots,), torch.int32, storage_offset=pad_offset_i32)
            rank_buffers.append(data.data_ptr())
            signal_pads.append(pad.data_ptr())
            if peer == self.rank:
                local_pad = pad

        assert local_pad is not None
        local_pad.zero_()
        workspace.barrier()
        return _Resources(
            storage=storage,
            workspace=workspace,
            capacity_bytes=capacity_bytes,
            rank_buffers=_pointer_tensor(rank_buffers, self.device),
            signal_pads=_pointer_tensor(signal_pads, self.device),
            iteration_state=(
                torch.ones(_MAX_WORK_GROUPS * _GRAPH_ITERATION_STRIDE, dtype=torch.int64, device=self.device)
                if self.collective != "allreduce"
                else None
            ),
        )

    def acquire(
        self, required_data_bytes: int, dtype: torch.dtype
    ) -> tuple[_Resources, torch.Tensor, int | torch.Tensor]:
        with self.lock:
            resources = self.resources
            if resources is None or resources.capacity_bytes < required_data_bytes:
                if torch.xpu.is_current_stream_capturing():
                    raise RuntimeError("warm up sufficient collective workspace capacity before graph capture")
                capacity = required_data_bytes
                if resources is not None and resources.iteration_state is not None:
                    capacity = max(capacity, resources.capacity_bytes * 2)
                previous = resources
                resources = self._build_resources(capacity)
                if previous is not None and previous.iteration_state is not None:
                    # Captured kernels and queued eager calls can still reference this allocation.
                    self.retired_resources.append(previous)
                self.resources = resources

            element_size = torch.empty((), dtype=dtype).element_size()
            local_buffer = resources.workspace.get_buffer(
                self.rank,
                (resources.capacity_bytes // element_size,),
                dtype,
                storage_offset=0,
            )
            if resources.iteration_state is not None:
                return resources, local_buffer, resources.iteration_state
            self.iteration = self.iteration % (2**32 - 1) + 1
            return resources, local_buffer, self.iteration

    def get_device_offsets(self, split_sizes: tuple[int, ...], row_numel: int) -> torch.Tensor:
        key = (split_sizes, row_numel)
        with self.lock:
            metadata = self.device_offsets.get(key)
            if metadata is None:
                if torch.xpu.is_current_stream_capturing():
                    raise RuntimeError("warm up variable collective split metadata before graph capture")
                offsets = [0]
                for size in split_sizes:
                    offsets.append(offsets[-1] + size * row_numel)
                metadata = torch.tensor(offsets, dtype=torch.int64, device=self.device)
                self.device_offsets[key] = metadata
            return metadata


# Reuse the high-water-mark allocation across sizes, dtypes, and split layouts.
_MANAGERS: dict[tuple[str, str, int], _WorkspaceManager] = {}
_MANAGERS_LOCK = threading.Lock()


_COLLECTIVE_NAMES = {
    "one_shot_all_reduce": "allreduce",
    "two_shot_all_reduce": "allreduce",
    "one_shot_all_reduce_hier8": "allreduce",
    "two_shot_all_reduce_hier8": "allreduce",
    "one_shot_all_gather": "allgather",
    "one_shot_all_gatherv": "allgatherv",
    "one_shot_reduce_scatter": "reduce_scatter",
    "one_shot_reduce_scatterv": "reduce_scatterv",
}


def _manager(group: dist.ProcessGroup, collective: str) -> _WorkspaceManager:
    key = (group.group_name, collective, torch.xpu.current_device())
    with _MANAGERS_LOCK:
        manager = _MANAGERS.get(key)
        if manager is None:
            manager = _WorkspaceManager(group, collective)
            _MANAGERS[key] = manager
        return manager


def _validate_input(input: torch.Tensor, supported_dtypes: set[torch.dtype], op_name: str) -> None:
    if input.device.type != "xpu":
        raise ValueError(f"{op_name}: input must be an XPU tensor")
    if not input.is_contiguous():
        raise ValueError(f"{op_name}: input must be contiguous")
    if input.dtype not in supported_dtypes:
        supported = ", ".join(sorted(str(dtype) for dtype in supported_dtypes))
        raise TypeError(f"{op_name}: unsupported dtype {input.dtype}; expected one of {supported}")


def _prepare_output(
    input: torch.Tensor,
    shape: tuple[int, ...],
    out: torch.Tensor | None,
    op_name: str,
) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, dtype=input.dtype, device=input.device)
    if out.device != input.device:
        raise ValueError(f"{op_name}: out must be on the same device as input")
    if out.dtype != input.dtype:
        raise TypeError(f"{op_name}: out must have the same dtype as input")
    if tuple(out.shape) != shape:
        raise ValueError(f"{op_name}: expected out shape {shape}, got {tuple(out.shape)}")
    if not out.is_contiguous():
        raise ValueError(f"{op_name}: out must be contiguous")
    return out


def _launch(
    op_name: str,
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup,
    split_sizes: tuple[int, ...] | None = None,
) -> torch.Tensor:
    _load_deep_symm_ops()
    if op_name in ("one_shot_all_reduce", "two_shot_all_reduce") and _use_hier8(group):
        op_name += "_hier8"
    collective = _COLLECTIVE_NAMES[op_name]
    manager = _manager(group, collective)
    work_numel = input.numel()
    if split_sizes is not None:
        work_numel = max(split_sizes) * input.shape[1:].numel()
    elif op_name == "one_shot_reduce_scatter":
        work_numel //= manager.world_size
    if op_name.startswith("two_shot_all_reduce"):
        required_data_bytes = _two_shot_data_bytes(input, manager.world_size, op_name.endswith("_hier8"))
    else:
        inbox_stride_bytes = _align_up(work_numel * input.element_size(), 16)
        required_data_bytes = _BUFFER_SLOTS * manager.world_size * inbox_stride_bytes
    resources, local_buffer, iteration = manager.acquire(required_data_bytes, input.dtype)
    device_offsets = (
        manager.get_device_offsets(split_sizes, input.shape[1:].numel())
        if split_sizes is not None and manager.world_size > 16
        else None
    )
    op = getattr(torch.ops.deep_symm, op_name)
    return op(
        input,
        resources.rank_buffers,
        resources.signal_pads,
        local_buffer,
        output,
        manager.rank,
        manager.world_size,
        iteration,
        *((split_sizes, device_offsets) if split_sizes is not None else ()),
    )


def one_shot_all_reduce(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum ``input`` across ranks with one symmetric-memory kernel launch."""
    op_name = "one_shot_all_reduce"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    group = _group_or_default(group)
    output = _prepare_output(input, tuple(input.shape), out, op_name)
    return _launch(op_name, input, output, group)


def one_shot_all_reduce_out_of_place(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Sum ``input`` across ranks into the separate ``output`` tensor.

    Uses the device-iteration A/B implementation, so it is also XPU-graph safe
    after a warm-up call with the same shape and dtype.
    """
    return one_shot_all_reduce_out_of_place_graph_ab(input, output, group)


@dataclass
class _OutOfPlaceWorkspace:
    storage: torch.Tensor
    workspace: object
    rank_buffers: torch.Tensor
    signal_pads: torch.Tensor
    local_buffer: torch.Tensor
    rank: int
    world_size: int
    iteration_state: torch.Tensor | None = None


_OUT_OF_PLACE_WORKSPACES: dict[tuple[str, str, int, torch.dtype, int, int, bool, bool, bool], _OutOfPlaceWorkspace] = {}
_OUT_OF_PLACE_WORKSPACES_LOCK = threading.Lock()


def _out_of_place_workspace(
    input: torch.Tensor,
    group: dist.ProcessGroup,
    buffer_slots: int = 1,
    two_shot: bool = False,
    hier8: bool = False,
    single_signal: bool = False,
) -> _OutOfPlaceWorkspace:
    key = (
        group.group_name,
        "allreduce",
        torch.xpu.current_device(),
        input.dtype,
        input.numel(),
        buffer_slots,
        two_shot,
        hier8,
        single_signal,
    )
    with _OUT_OF_PLACE_WORKSPACES_LOCK:
        resource = _OUT_OF_PLACE_WORKSPACES.get(key)
        if resource is None:
            if torch.xpu.is_current_stream_capturing():
                raise RuntimeError("warm up out-of-place all-reduce with the same shape and dtype before graph capture")
            rank = dist.get_rank(group)
            world_size = dist.get_world_size(group)
            inbox_bytes = _align_up(max(input.numel() * input.element_size(), 16), 16)
            data_bytes = buffer_slots * world_size * inbox_bytes
            signal_slots = buffer_slots * world_size * _MAX_WORK_GROUPS
            if two_shot:
                data_bytes = _two_shot_data_bytes(input, world_size, hier8)
            if two_shot or hier8:
                # Two-shot and hierarchical kernels use signal regions past the one-shot A/B regions.
                signal_slots = _SIGNAL_REGIONS * world_size * _MAX_WORK_GROUPS
            if buffer_slots == 1:
                # Independently reset WG flags must not share a cache line.
                signal_slots *= _GRAPH_SIGNAL_STRIDE
            storage = _SymmetricMemory.empty_strided_p2p(
                (data_bytes + signal_slots * 4,), (1,), torch.uint8, input.device, group.group_name
            )
            storage[data_bytes:].zero_()
            workspace = _SymmetricMemory.rendezvous(storage)
            pointers = [
                workspace.get_buffer(peer, (1,), torch.uint8, storage_offset=0).data_ptr() for peer in range(world_size)
            ]
            resource = _OutOfPlaceWorkspace(
                storage=storage,
                workspace=workspace,
                rank_buffers=_pointer_tensor(pointers, input.device),
                signal_pads=_pointer_tensor([pointer + data_bytes for pointer in pointers], input.device),
                local_buffer=workspace.get_buffer(
                    rank, (data_bytes // input.element_size(),), input.dtype, storage_offset=0
                ),
                rank=rank,
                world_size=world_size,
                iteration_state=(
                    torch.ones(_MAX_WORK_GROUPS * _GRAPH_ITERATION_STRIDE, dtype=torch.int64, device=input.device)
                    if buffer_slots == _BUFFER_SLOTS
                    else None
                ),
            )
            workspace.barrier()
            _OUT_OF_PLACE_WORKSPACES[key] = resource
        return resource


def one_shot_all_reduce_out_of_place_graph(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Single-kernel all-reduce using ready/empty flags, without iteration or A/B rotation.

    Warm up each shape and dtype before capture. Calls sharing a workspace must
    be ordered on one XPU stream. Shape-specific workspaces keep graph addresses
    and work-group ownership stable.
    """
    op_name = "one_shot_all_reduce_out_of_place_graph"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    _prepare_output(input, tuple(input.shape), output, op_name)
    if output.data_ptr() == input.data_ptr():
        raise ValueError(f"{op_name}: output must not alias input")
    group = _group_or_default(group)
    _load_deep_symm_ops()
    resource = _out_of_place_workspace(input, group)
    return torch.ops.deep_symm.one_shot_all_reduce_out_of_place_graph(
        input,
        resource.rank_buffers,
        resource.signal_pads,
        resource.local_buffer,
        output,
        resource.rank,
        resource.world_size,
    )


def one_shot_all_reduce_out_of_place_graph_ab(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    single_signal: bool = False,
) -> torch.Tensor:
    """A/B all-reduce with a device iteration flag advanced by each work-group.

    Warm up each shape and dtype before capture. Calls sharing a workspace must
    be ordered on one XPU stream. Iteration state and A/B buffers persist across
    replays; the eager API and its host iteration are unchanged.

    ``single_signal`` (two ranks only): work-groups arrive on a local counter and the
    last one sends the peer one ready flag, instead of one flag per work-group. With
    the handshake no longer growing with the work-group count, the default launch
    uses more work-groups, which pays off for mid-size messages over PCIe.
    """
    op_name = "one_shot_all_reduce_out_of_place_graph_ab"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    _prepare_output(input, tuple(input.shape), output, op_name)
    if output.data_ptr() == input.data_ptr():
        raise ValueError(f"{op_name}: output must not alias input")
    group = _group_or_default(group)
    if single_signal and dist.get_world_size(group) != 2:
        raise ValueError(f"{op_name}: single_signal supports only two ranks")
    _load_deep_symm_ops()
    hier8 = _use_hier8(group)
    resource = _out_of_place_workspace(input, group, _BUFFER_SLOTS, hier8=hier8, single_signal=single_signal)
    if hier8:
        return torch.ops.deep_symm.one_shot_all_reduce_out_of_place_graph_ab_hier8(
            input,
            resource.rank_buffers,
            resource.signal_pads,
            resource.local_buffer,
            output,
            resource.rank,
            resource.world_size,
            resource.iteration_state,
        )
    return torch.ops.deep_symm.one_shot_all_reduce_out_of_place_graph_ab(
        input,
        resource.rank_buffers,
        resource.signal_pads,
        resource.local_buffer,
        output,
        resource.rank,
        resource.world_size,
        resource.iteration_state,
        single_signal,
    )


def all_gather_into_tensor(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather equal-sized tensors in rank order, concatenating dimension zero."""
    op_name = "all_gather_into_tensor"
    _validate_input(input, _ALL_GATHER_DTYPES, op_name)
    if input.dim() == 0:
        raise ValueError(f"{op_name}: input must have at least one dimension")
    group = _group_or_default(group)
    world_size = dist.get_world_size(group)
    shape = (input.shape[0] * world_size, *input.shape[1:])
    output = _prepare_output(input, shape, out, op_name)
    return _launch("one_shot_all_gather", input, output, group)


def reduce_scatter_tensor(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum equal-sized rank inputs and scatter contiguous dimension-zero chunks."""
    op_name = "reduce_scatter_tensor"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    if input.dim() == 0:
        raise ValueError(f"{op_name}: input must have at least one dimension")
    group = _group_or_default(group)
    world_size = dist.get_world_size(group)
    if input.shape[0] % world_size != 0:
        raise ValueError(f"{op_name}: input.shape[0] ({input.shape[0]}) must be divisible by world_size ({world_size})")
    shape = (input.shape[0] // world_size, *input.shape[1:])
    output = _prepare_output(input, shape, out, op_name)
    return _launch("one_shot_reduce_scatter", input, output, group)


def _one_shot_variable(
    input: torch.Tensor,
    split_sizes: Sequence[int],
    group: dist.ProcessGroup | None,
    out: torch.Tensor | None,
    *,
    gather: bool,
) -> torch.Tensor:
    op_name = "all_gatherv" if gather else "reduce_scatterv"
    _validate_input(input, _ALL_GATHER_DTYPES if gather else _REDUCTION_DTYPES, op_name)
    if input.dim() == 0:
        raise ValueError(f"{op_name}: input must have at least one dimension")
    group = _group_or_default(group)
    sizes = tuple(split_sizes)
    if len(sizes) != dist.get_world_size(group):
        raise ValueError(f"{op_name}: split_sizes must have world_size entries")
    if any(not isinstance(size, int) or isinstance(size, bool) for size in sizes):
        raise TypeError(f"{op_name}: split_sizes entries must be integers")
    if any(size < 0 for size in sizes):
        raise ValueError(f"{op_name}: split_sizes entries must be non-negative")
    total = sum(sizes)
    if total > 2**63 - 1:
        raise ValueError(f"{op_name}: sum of split_sizes must fit in int64")
    local = sizes[dist.get_rank(group)]
    expected = local if gather else total
    if input.shape[0] != expected:
        raise ValueError(f"{op_name}: expected input.shape[0] == {expected}, got {input.shape[0]}")
    shape = (total if gather else local, *input.shape[1:])
    output = _prepare_output(input, shape, out, op_name)
    if all(size == sizes[0] for size in sizes[1:]):
        op_name = "one_shot_all_gather" if gather else "one_shot_reduce_scatter"
        return _launch(op_name, input, output, group)
    native_op = "one_shot_all_gatherv" if gather else "one_shot_reduce_scatterv"
    return _launch(native_op, input, output, group, sizes)


def all_gatherv(
    input: torch.Tensor,
    split_sizes: Sequence[int],
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather variable dimension-zero shards in rank order.

    All ranks must supply identical non-negative ``split_sizes`` and matching
    trailing dimensions/dtype. ``input.shape[0] == split_sizes[group_rank]``;
    output has shape ``(sum(split_sizes), *input.shape[1:])``. Empty shards are supported.
    """
    return _one_shot_variable(input, split_sizes, group, out, gather=True)


def reduce_scatterv(
    input: torch.Tensor,
    split_sizes: Sequence[int],
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum rank inputs and scatter variable dimension-zero chunks.

    All ranks must supply identical non-negative ``split_sizes`` and input
    shapes/dtypes. ``input.shape[0] == sum(split_sizes)``; output has shape
    ``(split_sizes[group_rank], *input.shape[1:])``. Empty chunks are supported.
    """
    return _one_shot_variable(input, split_sizes, group, out, gather=False)


def push_reduce_scatter(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum-reduce-scatter along dim 0 by pushing peer blocks over symmetric memory.

    Each rank copies the row block owned by peer ``p`` into ``p``'s workspace
    slot ``[rank]``, then sums its own block with the received slots locally.
    Uses copy-engine friendly D2D copies instead of oneCCL staging. The
    symmetric workspace must hold ``input.numel()`` elements; callers decide
    which sizes to route here.
    """
    from deep_symm.async_tp import get_symm_mem_workspace

    op_name = "push_reduce_scatter"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    if input.dim() == 0:
        raise ValueError(f"{op_name}: input must have at least one dimension")
    group = _group_or_default(group)
    world_size = dist.get_world_size(group)
    if input.shape[0] % world_size != 0:
        raise ValueError(f"{op_name}: input.shape[0] ({input.shape[0]}) must be divisible by world_size ({world_size})")
    shape = (input.shape[0] // world_size, *input.shape[1:])
    output = _prepare_output(input, shape, out, op_name)

    ws = get_symm_mem_workspace(group.group_name, min_size=input.numel() * input.element_size())
    rank = ws.rank
    blocks = input.view(world_size, *shape)
    slot_numel = blocks[0].numel()
    ws.barrier(channel=0)
    for step in range(1, world_size):
        peer = (rank + step) % world_size
        ws.get_buffer(peer, shape, input.dtype, storage_offset=rank * slot_numel).copy_(blocks[peer])
    ws.barrier(channel=1)
    output.copy_(blocks[rank])
    for step in range(1, world_size):
        src = (rank - step) % world_size
        output.add_(ws.get_buffer(rank, shape, input.dtype, storage_offset=src * slot_numel))
    ws.barrier(channel=0)
    return output


def two_shot_all_reduce(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum ``input`` using a fused reduce-scatter and all-gather kernel."""
    op_name = "two_shot_all_reduce"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    group = _group_or_default(group)
    world_size = dist.get_world_size(group)
    elements_per_vector = 16 // input.element_size()
    divisor = world_size * elements_per_vector
    if input.numel() % divisor != 0:
        raise ValueError(
            f"{op_name}: input.numel() ({input.numel()}) must be divisible by "
            f"world_size * {elements_per_vector} ({divisor})"
        )
    output = _prepare_output(input, tuple(input.shape), out, op_name)
    return _launch(op_name, input, output, group)


def two_shot_all_reduce_out_of_place(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Sum ``input`` across ranks into the separate ``output`` tensor.

    Uses the device-iteration A/B implementation, so it is also XPU-graph safe
    after a warm-up call with the same shape and dtype.
    """
    return two_shot_all_reduce_out_of_place_graph_ab(input, output, group)


def two_shot_all_reduce_out_of_place_graph_ab(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Two-shot all-reduce with a device iteration flag advanced by each work-group.

    Implementation behind ``two_shot_all_reduce_out_of_place``. Warm up
    each shape and dtype before capture; calls sharing a workspace must be ordered
    on one XPU stream.
    """
    op_name = "two_shot_all_reduce_out_of_place_graph_ab"
    _validate_input(input, _REDUCTION_DTYPES, op_name)
    _prepare_output(input, tuple(input.shape), output, op_name)
    if output.data_ptr() == input.data_ptr():
        raise ValueError(f"{op_name}: output must not alias input")
    group = _group_or_default(group)
    divisor = dist.get_world_size(group) * (16 // input.element_size())
    if input.numel() % divisor != 0:
        raise ValueError(f"{op_name}: input.numel() ({input.numel()}) must be divisible by {divisor}")
    _load_deep_symm_ops()
    hier8 = _use_hier8(group)
    resource = _out_of_place_workspace(input, group, _BUFFER_SLOTS, two_shot=True, hier8=hier8)
    op = (
        torch.ops.deep_symm.two_shot_all_reduce_out_of_place_graph_ab_hier8
        if hier8
        else torch.ops.deep_symm.two_shot_all_reduce_out_of_place_graph_ab
    )
    return op(
        input,
        resource.rank_buffers,
        resource.signal_pads,
        resource.local_buffer,
        output,
        resource.rank,
        resource.world_size,
        resource.iteration_state,
    )


def all_reduce_out_of_place(
    input: torch.Tensor,
    output: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Sum ``input`` across ranks into the separate ``output`` tensor.

    Picks one-shot up to the world-size specific threshold in ``_ALL_REDUCE_LIMITS`` and
    two-shot above it. Two-shot needs ``input.numel()`` divisible by
    ``world_size * 16 / element_size``; one-shot is used otherwise. Two ranks use
    single-signal one-shot for sizes in ``_SINGLE_SIGNAL_BYTES``. Only world sizes 2, 4 and 8
    are supported.

    When ``deep_symm.tools.Topology`` reports that at least one peer is reached over the NIC, the call is
    routed to the iSHMEM implementation (``_internal_all_reduce_ishmem_out_of_place``), which does
    its own one-shot/two-shot selection.
    """
    group = _group_or_default(group)
    topology = _nic_peer_topology(group)
    if topology is not None:
        return _internal_all_reduce_ishmem_out_of_place(input, output, topology, group)
    world_size = dist.get_world_size(group)
    nbytes = input.numel() * input.element_size()
    low, high = _SINGLE_SIGNAL_BYTES
    if world_size == 2 and low < nbytes <= high:
        return one_shot_all_reduce_out_of_place_graph_ab(input, output, group, single_signal=True)
    small = nbytes <= _all_reduce_limits(world_size)[0]
    aligned = input.numel() % (world_size * (16 // input.element_size())) == 0
    if small or not aligned:
        return one_shot_all_reduce_out_of_place(input, output, group)
    return two_shot_all_reduce_out_of_place(input, output, group)


def _finalize() -> None:
    if not hasattr(torch.ops.deep_symm, "ring_ishmem_finalize"):
        return
    try:
        torch.ops.deep_symm.ring_ishmem_finalize()
    except Exception as error:
        warnings.warn(f"failed to finalize iSHMEM ring collectives: {error}", RuntimeWarning, stacklevel=1)


def finalize_ring_ishmem() -> None:
    """Release ring symmetric allocations and finalize iSHMEM."""
    _load_ishmem_collectives_ops()
    torch.ops.deep_symm.ring_ishmem_finalize()


@dataclass(frozen=True)
class RingTopology:
    """Transport for each directed ring edge ``rank -> (rank + 1) % N``."""

    rdma_edges: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not self.rdma_edges:
            raise ValueError("rdma_edges must not be empty")
        if any(type(edge) is not bool for edge in self.rdma_edges):
            raise TypeError("rdma_edges entries must be bool values")

    @property
    def world_size(self) -> int:
        return len(self.rdma_edges)

    def as_ints(self) -> list[int]:
        return [int(edge) for edge in self.rdma_edges]

    @classmethod
    def from_rdma_pairs(
        cls,
        world_size: int,
        pairs: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    ) -> RingTopology:
        if world_size <= 0:
            raise ValueError("world_size must be positive")
        edges = [False] * world_size
        ring_edges = {(rank, (rank + 1) % world_size): rank for rank in range(world_size)}
        for src, dst in pairs:
            if (src, dst) not in ring_edges:
                raise ValueError(f"({src}, {dst}) is not a directed edge in the {world_size}-rank ring")
            edges[ring_edges[(src, dst)]] = True
        return cls(tuple(edges))


def ring_allgather_ishmem(
    input_shard: torch.Tensor,
    *,
    rank: int,
    topology: RingTopology,
    output: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    group = _group_or_default(group)
    group_rank, group_world_size = _ensure_ishmem_runtime(group, input_shard)
    if rank != group_rank or topology.world_size != group_world_size:
        raise ValueError("rank/topology must match the iSHMEM process group")
    if not 0 <= rank < topology.world_size:
        raise ValueError("rank must be in [0, topology.world_size)")
    if output is None:
        output = torch.empty(
            (topology.world_size, *input_shard.shape),
            dtype=input_shard.dtype,
            device=input_shard.device,
        )
    torch.ops.deep_symm.ring_allgather_ishmem(
        input_shard,
        output,
        rank,
        topology.world_size,
        topology.as_ints(),
    )
    return output


def ring_reduce_scatter_ishmem(
    input: torch.Tensor,
    *,
    rank: int,
    topology: RingTopology,
    output: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    group = _group_or_default(group)
    group_rank, group_world_size = _ensure_ishmem_runtime(group, input)
    if rank != group_rank or topology.world_size != group_world_size:
        raise ValueError("rank/topology must match the iSHMEM process group")
    if not 0 <= rank < topology.world_size:
        raise ValueError("rank must be in [0, topology.world_size)")
    if input.ndim == 0:
        raise ValueError("input must have a leading world-size dimension")
    if input.shape[0] != topology.world_size:
        raise ValueError("input.shape[0] must equal topology.world_size")
    if output is None:
        output = torch.empty(
            input.shape[1:],
            dtype=input.dtype,
            device=input.device,
        )
    torch.ops.deep_symm.ring_reduce_scatter_ishmem(
        input,
        output,
        rank,
        topology.world_size,
        topology.as_ints(),
    )
    return output


@dataclass(frozen=True)
class PeerTopology:
    """Transport for each (this-rank, peer) pair, indexed by peer rank.

    Unlike :class:`RingTopology` (which only describes the ring edges
    ``rank -> rank + 1``), one-shot/two-shot all-reduce talk to every peer, so
    connectivity must be known for every ``(rank, peer)`` pair. ``rdma_peers``
    has one entry per rank in ``[0, world_size)``; the entry for this rank
    itself is ignored.
    """

    rdma_peers: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not self.rdma_peers:
            raise ValueError("rdma_peers must not be empty")
        if any(type(peer) is not bool for peer in self.rdma_peers):
            raise TypeError("rdma_peers entries must be bool values")

    @property
    def world_size(self) -> int:
        return len(self.rdma_peers)

    def as_ints(self) -> list[int]:
        return [int(peer) for peer in self.rdma_peers]


def one_shot_all_reduce_ishmem(
    input: torch.Tensor,
    *,
    rank: int,
    topology: PeerTopology,
    output: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    group = _group_or_default(group)
    group_rank, group_world_size = _ensure_ishmem_runtime(group, input)
    if rank != group_rank or topology.world_size != group_world_size:
        raise ValueError("rank/topology must match the iSHMEM process group")
    if not 0 <= rank < topology.world_size:
        raise ValueError("rank must be in [0, topology.world_size)")
    if output is None:
        output = torch.empty_like(input)
    torch.ops.deep_symm.one_shot_all_reduce_ishmem(
        input,
        output,
        rank,
        topology.world_size,
        topology.as_ints(),
    )
    return output


def two_shot_all_reduce_ishmem(
    input: torch.Tensor,
    *,
    rank: int,
    topology: PeerTopology,
    output: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    group = _group_or_default(group)
    group_rank, group_world_size = _ensure_ishmem_runtime(group, input)
    if rank != group_rank or topology.world_size != group_world_size:
        raise ValueError("rank/topology must match the iSHMEM process group")
    if not 0 <= rank < topology.world_size:
        raise ValueError("rank must be in [0, topology.world_size)")
    if input.numel() % topology.world_size != 0:
        raise ValueError("input.numel() must be divisible by topology.world_size")
    if output is None:
        output = torch.empty_like(input)
    torch.ops.deep_symm.two_shot_all_reduce_ishmem(
        input,
        output,
        rank,
        topology.world_size,
        topology.as_ints(),
    )
    return output


def ring_two_shot_all_reduce_ishmem(
    input: torch.Tensor,
    *,
    rank: int,
    topology: RingTopology,
    output: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Two-shot all-reduce as ring reduce-scatter followed by ring all-gather (two separate launches)."""
    world_size = topology.world_size
    if input.numel() % world_size != 0:
        raise ValueError("input.numel() must be divisible by topology.world_size")
    chunk = input.numel() // world_size
    shard = ring_reduce_scatter_ishmem(
        input.reshape(world_size, chunk),
        rank=rank,
        topology=topology,
        group=group,
    )
    if output is None:
        output = torch.empty_like(input)
    ring_allgather_ishmem(
        shard,
        rank=rank,
        topology=topology,
        output=output.view(world_size, chunk),
        group=group,
    )
    return output


# Largest message (bytes) for which the iSHMEM one-shot all-reduce is at least as fast as iSHMEM two-shot
# (8 ranks, bf16, hwloc topology where ranks 2..7 are NIC peers of rank 0, 2 KiB sweep: one-shot wins up to
# 18 KiB, ties at 20 KiB, two-shot wins from 22 KiB). The ring variant is never selected here: it was slower than
# two-shot at every measured size (about 1.2x at 128 MiB), see allreduce-ishmem.md.
_ISHMEM_ONE_SHOT_MAX_BYTES = 20 * _KIB


_SCALE_UP_MAX_WORLD_SIZE = 8
_NIC_TOPOLOGY_CACHE: dict[int, PeerTopology | None] = {}


def _nic_peer_topology(group: dist.ProcessGroup) -> PeerTopology | None:
    """Per-peer transport of ``group`` if the iSHMEM path is needed, else ``None``.

    Scale-out is only considered when ``world_size > _SCALE_UP_MAX_WORLD_SIZE``; it holds if
    ``world_size > local_world_size``. Then peers on other nodes always use the NIC, so the iSHMEM path is taken. Peers on the same node use the transport reported by ``deep_symm.tools.Topology``,
    which honours the ``TOPO_TRANSPORT_SAME_NUMA`` / ``TOPO_TRANSPORT_SAME_NODE`` overrides (PCIe or NIC
    between switches). Without scale-out the iSHMEM path is taken only if one of those peers uses the NIC.
    Only the default group, whose ranks equal the launcher ranks, is probed.
    """
    key = id(group)
    if key in _NIC_TOPOLOGY_CACHE:
        return _NIC_TOPOLOGY_CACHE[key]
    result = None
    if group is dist.group.WORLD:
        from ..tools.topology import Topology, TopologyInfo, Transport

        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        local_world_size = world_size
        if world_size > _SCALE_UP_MAX_WORLD_SIZE:
            with contextlib.suppress(RuntimeError):
                local_world_size = TopologyInfo.from_env().local_world_size
        scale_out = world_size > local_world_size
        try:
            node_topology = Topology.from_env(validate=False)
        except Exception:
            node_topology = None
        peers = []
        for peer in range(world_size):
            if peer == rank:
                peers.append(False)
            elif peer // local_world_size != rank // local_world_size:
                peers.append(True)
            else:
                peers.append(node_topology is not None and node_topology.transport_to(peer) == Transport.NIC)
        if scale_out or any(peers):
            result = PeerTopology(tuple(peers))
    _NIC_TOPOLOGY_CACHE[key] = result
    return result


def _internal_all_reduce_ishmem_out_of_place(
    input: torch.Tensor,
    output: torch.Tensor,
    topology: PeerTopology,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """iSHMEM all-reduce that picks one-shot or two-shot from the message size.

    Two-shot (above ``_ISHMEM_ONE_SHOT_MAX_BYTES``) requires every rank's chunk to be a multiple of 16 bytes,
    i.e. ``numel`` divisible by ``world_size * 16 / element_size``; otherwise it raises ``ValueError``.
    """
    rank = dist.get_rank(group)
    if input.numel() * input.element_size() <= _ISHMEM_ONE_SHOT_MAX_BYTES:
        return one_shot_all_reduce_ishmem(input, rank=rank, topology=topology, output=output, group=group)
    granule = topology.world_size * (16 // input.element_size())
    if input.numel() % granule != 0:
        raise ValueError(
            f"all_reduce_out_of_place on the iSHMEM path needs numel divisible by {granule} "
            f"(world_size * 16 bytes) above {_ISHMEM_ONE_SHOT_MAX_BYTES} bytes, got {input.numel()}"
        )
    return two_shot_all_reduce_ishmem(input, rank=rank, topology=topology, output=output, group=group)


atexit.register(_finalize)
