"""Cross-UPI async TP pipelines using compute virtual nodes."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

from deep_symm import _C
from deep_symm.tools import get_logger
from deep_symm.tools.topology import Topology, Transport, TransportPolicy

_MAX_SHARDS_PER_VIRTUAL_NODE = 4
_MAX_NIC_CHANNELS = 256
_initialized_nic_groups: set[tuple[str, int]] = set()
_nic_workspaces: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}
_nic_peer_workspaces: dict[tuple[str, int, torch.dtype, int, int, int], torch.Tensor] = {}
_logged_transport_plans: set[tuple[str, int, tuple[int, ...], tuple[bool, ...]]] = set()
_pcie_copy_streams: dict[int, torch.Stream] = {}
_GemmFn = Callable[[torch.Tensor, list[int], torch.Tensor], None]
_logger = get_logger("deep_symm.async_tp.nic", "AsyncTP")


def _cross_nic_algorithm() -> str:
    value = os.environ.get("ASYNC_TP_CROSS_NIC_ALGO", "hierarchical").lower()
    if value not in ("flat", "hierarchical"):
        raise ValueError(f"ASYNC_TP_CROSS_NIC_ALGO must be either 'flat' or 'hierarchical', got {value!r}")
    return value


def _get_pcie_copy_stream(device_index: int) -> torch.Stream:
    stream = _pcie_copy_streams.get(device_index)
    if stream is None:
        stream = torch.Stream()
        _pcie_copy_streams[device_index] = stream
    return stream


def _wait_for_group_consumers(reference: torch.Tensor, group_name: c10d.GroupName) -> None:
    """Prevent remote workspace reuse until every rank's current-stream consumers finish."""
    token = reference.new_zeros(1, dtype=torch.float32)
    token = torch.ops._c10d_functional.all_reduce(token, "sum", group_name)
    torch.ops._c10d_functional.wait_tensor(token)


@lru_cache(maxsize=1)
def _get_cached_topology() -> Topology:
    return Topology.from_env(validate=True)


def _resolve_nic_op(name: str):
    if os.environ.get("DEEP_SYMM_NO_NATIVE", "") == "1":
        return None
    try:
        from deep_symm.collectives import _load_ishmem_collectives_ops

        _load_ishmem_collectives_ops()
    except ImportError:
        return None
    if hasattr(_C, name):
        return getattr(_C, name)
    return None


def _nic_ring_step(
    send_shard: torch.Tensor,
    remote_dst: torch.Tensor,
    next_rank: int,
    pre_rank: int,
    channel: int,
    do_put: bool,
    do_wait: bool,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    op = _resolve_nic_op("cross_nic_ring_step")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_step, which is unavailable in this build."
        )
    op(send_shard, remote_dst, next_rank, pre_rank, channel, do_put, do_wait, group_name)
    return remote_dst


def _nic_ring_quiet(reference: torch.Tensor, group_name: c10d.GroupName) -> None:
    op = _resolve_nic_op("cross_nic_ring_quiet")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_quiet, which is unavailable in this build."
        )
    op(reference, group_name)


def _nic_pair_exchange(
    source: torch.Tensor,
    symmetric_slot: torch.Tensor,
    peer_rank: int,
    channel: int,
    group_name: c10d.GroupName,
) -> None:
    op = _resolve_nic_op("cross_nic_pair_exchange")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_pair_exchange, which is unavailable in this build."
        )
    op(source, symmetric_slot, peer_rank, channel, group_name)


def _nic_ring_signal(
    reference: torch.Tensor,
    next_rank: int,
    pre_rank: int,
    channel: int,
    do_signal: bool,
    do_wait: bool,
    group_name: c10d.GroupName,
) -> None:
    op = _resolve_nic_op("cross_nic_ring_signal")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_signal, which is unavailable in this build."
        )
    op(reference, next_rank, pre_rank, channel, do_signal, do_wait, group_name)


def _nic_ipc_pull_step(
    local_dst: torch.Tensor,
    remote_src: torch.Tensor,
    next_rank: int,
    pre_rank: int,
    channel: int,
    group_name: c10d.GroupName,
) -> None:
    op = _resolve_nic_op("cross_nic_ipc_pull_step")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ipc_pull_step, which is unavailable in this build."
        )
    op(local_dst, remote_src, next_rank, pre_rank, channel, group_name)


def _nic_ring_init_once(reference: torch.Tensor, group_name: c10d.GroupName) -> None:
    key = (str(group_name), reference.device.index or 0)
    if key in _initialized_nic_groups:
        return
    from deep_symm.collectives import _ensure_ishmem_runtime

    group = c10d._resolve_process_group(group_name)
    _ensure_ishmem_runtime(group, reference)
    op = _resolve_nic_op("cross_nic_ring_init")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_init, which is unavailable in this build."
        )
    op(reference, group_name)
    _initialized_nic_groups.add(key)


def _nic_ring_workspace(
    reference: torch.Tensor,
    group_size: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    key = (str(group_name), reference.device.index or 0, reference.dtype)
    required_numel = group_size * reference.numel()
    workspace = _nic_workspaces.get(key)
    if workspace is None or workspace.numel() < required_numel:
        op = _resolve_nic_op("cross_nic_ring_alloc_like")
        if op is None:
            raise RuntimeError(
                "topology-aware fused_all_gather_matmul requires "
                "deep_symm._C.cross_nic_ring_alloc_like, which is unavailable in this build."
            )
        allocation_reference = reference.new_empty(required_numel)
        workspace = op(allocation_reference, group_name)
        _nic_workspaces[key] = workspace
    return workspace[:required_numel].view(group_size, *reference.shape)


def _nic_ring_peer_workspace(
    local_workspace: torch.Tensor,
    peer_global_rank: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    key = (
        str(group_name),
        local_workspace.device.index or 0,
        local_workspace.dtype,
        peer_global_rank,
        local_workspace.data_ptr(),
        local_workspace.numel(),
    )
    cached = _nic_peer_workspaces.get(key)
    if cached is not None:
        return cached
    op = _resolve_nic_op("cross_nic_ring_get_ipc_buffer")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_get_ipc_buffer, which is unavailable in this build."
        )
    peer_workspace = op(local_workspace, peer_global_rank, group_name)
    _nic_peer_workspaces[key] = peer_workspace
    return peer_workspace


def _finalize_cross_nic_group(reference: torch.Tensor, group_name: c10d.GroupName) -> None:
    group_key = (str(group_name), reference.device.index or 0)
    if group_key not in _initialized_nic_groups:
        return
    workspace_keys = [key for key in _nic_workspaces if key[0] == group_key[0] and key[1] == group_key[1]]
    for key in workspace_keys:
        del _nic_workspaces[key]
    peer_workspace_keys = [key for key in _nic_peer_workspaces if key[0] == group_key[0] and key[1] == group_key[1]]
    for key in peer_workspace_keys:
        del _nic_peer_workspaces[key]
    op = _resolve_nic_op("cross_nic_ring_finalize")
    if op is None:
        raise RuntimeError(
            "topology-aware fused_all_gather_matmul requires "
            "deep_symm._C.cross_nic_ring_finalize, which is unavailable in this build."
        )
    op(reference, group_name)
    _initialized_nic_groups.remove(group_key)


def _minimum_gemm_m() -> int:
    from . import _MIN_M_FOR_ASYNC_TP

    value = int(os.environ.get("ASYNC_TP_MIN_GEMM_M", _MIN_M_FOR_ASYNC_TP - 1))
    if value <= 0:
        raise ValueError("ASYNC_TP_MIN_GEMM_M must be greater than zero")
    return value


def _plan_gemm_panels(arrival_order: list[int], shard_m: int, min_gemm_m: int) -> list[list[int]]:
    """Group consecutive shards into balanced compute virtual nodes."""
    if not arrival_order:
        raise ValueError("arrival_order must not be empty")
    if shard_m <= 0 or min_gemm_m <= 0:
        raise ValueError("shard_m and min_gemm_m must be greater than zero")

    shards_per_panel = max(1, (min_gemm_m + shard_m - 1) // shard_m)
    if shards_per_panel > _MAX_SHARDS_PER_VIRTUAL_NODE:
        raise ValueError(
            f"min_gemm_m={min_gemm_m} with shard_m={shard_m} requires "
            f"{shards_per_panel} shards per virtual node, exceeding the maximum of "
            f"{_MAX_SHARDS_PER_VIRTUAL_NODE}"
        )

    min_panel_count = (len(arrival_order) + _MAX_SHARDS_PER_VIRTUAL_NODE - 1) // _MAX_SHARDS_PER_VIRTUAL_NODE
    max_panel_count = len(arrival_order) // shards_per_panel
    if max_panel_count < min_panel_count:
        raise ValueError(
            f"{len(arrival_order)} shards cannot be partitioned into virtual nodes "
            f"containing between {shards_per_panel} and {_MAX_SHARDS_PER_VIRTUAL_NODE} shards"
        )

    panel_count = max_panel_count
    base, extra = divmod(len(arrival_order), panel_count)
    panels = []
    offset = 0
    for panel_index in range(panel_count):
        panel_size = base + (1 if panel_index < extra else 0)
        panels.append(arrival_order[offset : offset + panel_size])
        offset += panel_size
    return panels


def _requires_virtual_nodes(group_size: int, shard_m: int) -> bool:
    from . import _MIN_M_FOR_ASYNC_TP

    min_gemm_m = _minimum_gemm_m()
    if min_gemm_m < _MIN_M_FOR_ASYNC_TP:
        return False
    try:
        panels = _plan_gemm_panels(list(range(group_size)), shard_m, min_gemm_m)
    except ValueError:
        return False
    return any(len(origins) > 1 for origins in panels)


def _cross_upi_ring_multi_all_gather_virtual_nodes(
    shards: list[torch.Tensor],
    virtual_node_consumer: Callable[[list[int]], None],
    gathered_outputs: list[torch.Tensor],
    group_name: c10d.GroupName,
    shard_m: int,
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
) -> None:
    if not shards:
        raise ValueError("`shards` must not be empty")
    if len(shards) != len(gathered_outputs):
        raise ValueError("`shards` and `gathered_outputs` must match")
    if any(not shard.is_contiguous() for shard in shards):
        raise AssertionError("all tensors in `shards` must be contiguous")
    if ring_mode not in ("push", "pull"):
        raise ValueError(f"ring_mode must be 'push' or 'pull', got: {ring_mode}")

    alignment = 16
    offsets = []
    slot_bytes = 0
    for shard in shards:
        slot_bytes = (slot_bytes + shard.element_size() - 1) // shard.element_size() * shard.element_size()
        offsets.append(slot_bytes)
        slot_bytes += shard.numel() * shard.element_size()
    slot_bytes = (slot_bytes + alignment - 1) // alignment * alignment

    group_size = c10d._get_group_size_by_name(group_name)
    ws = get_workspace(group_name, min_size=slot_bytes * group_size)
    rank = ws.rank
    for shard, output in zip(shards, gathered_outputs):
        if not output.is_contiguous():
            raise AssertionError("all tensors in `gathered_outputs` must be contiguous")
        if shard.shape[0] * group_size != output.shape[0] or shard.shape[1:] != output.shape[1:]:
            raise AssertionError("all-gather output shape does not match its local shard")

    def get_p2p_bufs(remote_rank: int, slot: int) -> list[torch.Tensor]:
        slot_offset = slot * slot_bytes
        return [
            ws.get_buffer(
                remote_rank,
                shard.shape,
                shard.dtype,
                storage_offset=(slot_offset + offset) // shard.element_size(),
            )
            for shard, offset in zip(shards, offsets)
        ]

    def copy_shards(dst: list[torch.Tensor], src: list[torch.Tensor]) -> None:
        for dst_tensor, src_tensor in zip(dst, src):
            dst_tensor.copy_(src_tensor)

    output_shards: list[list[torch.Tensor]] = [[] for _ in range(group_size)]
    for output in gathered_outputs:
        for origin, output_shard in enumerate(output.chunk(group_size)):
            output_shards[origin].append(output_shard)

    current_stream = torch.accelerator.current_stream()
    backend_stream = get_backend_stream()
    local_p2p_bufs = get_p2p_bufs(rank, slot=rank)
    copy_shards(local_p2p_bufs, shards)
    copy_shards(output_shards[rank], shards)
    ws.barrier(channel=0)
    backend_stream.wait_stream(current_stream)

    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size
    virtual_nodes = _plan_gemm_panels(list(range(group_size)), shard_m, _minimum_gemm_m())
    virtual_node_by_origin = {
        origin: virtual_node_index for virtual_node_index, origins in enumerate(virtual_nodes) for origin in origins
    }
    ready = [False] * group_size
    ready_events: list[torch.Event | None] = [None] * group_size
    submitted = [False] * len(virtual_nodes)

    def mark_ready(origin: int, stream: torch.Stream) -> None:
        ready[origin] = True
        ready_event = torch.Event()
        ready_event.record()
        ready_events[origin] = ready_event
        virtual_node_index = virtual_node_by_origin[origin]
        origins = virtual_nodes[virtual_node_index]
        if submitted[virtual_node_index] or not all(ready[node_origin] for node_origin in origins):
            return
        with stream:
            for node_origin in origins:
                event = ready_events[node_origin]
                if event is None:
                    raise AssertionError
                stream.wait_event(event)
            virtual_node_consumer(origins)
        submitted[virtual_node_index] = True

    mark_ready(rank, current_stream)
    receive_event: torch.Event | None = None
    for step in range(1, group_size):
        stream = current_stream if step % 2 == 0 else backend_stream
        send_slot = (rank - step + 1) % group_size
        recv_slot = (rank - step) % group_size
        with stream:
            if receive_event is not None:
                stream.wait_event(receive_event)
            local_dst = get_p2p_bufs(rank, slot=recv_slot)
            if ring_mode == "pull":
                remote_src = get_p2p_bufs(pre_rank, slot=recv_slot)
                if step > 1:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                copy_shards(local_dst, remote_src)
                if step < group_size - 1:
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
            else:
                local_src = get_p2p_bufs(rank, slot=send_slot)
                remote_dst = get_p2p_bufs(next_rank, slot=send_slot)
                copy_shards(remote_dst, local_src)
                ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                ws.wait_signal(src_rank=pre_rank, channel=step, timeout_ms=10_000)
            receive_event = torch.Event()
            receive_event.record()
            copy_shards(output_shards[recv_slot], local_dst)
            mark_ready(recv_slot, stream)

    current_stream.wait_stream(backend_stream)
    if not all(submitted):
        raise AssertionError("not all virtual nodes were submitted")
    ws.barrier(channel=0)


def _cross_upi_ring_virtual_node_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    group_name: c10d.GroupName,
    *,
    out_dtype: torch.dtype,
    return_A: bool,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    group_size = c10d._get_group_size_by_name(group_name)
    leading_dims = [group_size] + list(A_shard.shape[:-1])
    A_shard_flat = A_shard.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1)

    total_m = A_shard_flat.shape[0] * group_size
    gathered_A = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1])
    output = A_shard_flat.new_empty(total_m, B.shape[1], dtype=out_dtype)

    def virtual_node_consumer(origins: list[int]) -> None:
        start = origins[0]
        stop = origins[-1] + 1
        if origins != list(range(start, stop)):
            raise AssertionError("virtual node must cover contiguous origins")
        row_slice = slice(start * A_shard_flat.shape[0], stop * A_shard_flat.shape[0])
        torch.mm(gathered_A[row_slice], B, out_dtype, out=output[row_slice])

    _cross_upi_ring_multi_all_gather_virtual_nodes(
        [A_shard_flat],
        virtual_node_consumer,
        [gathered_A],
        group_name,
        A_shard_flat.shape[0],
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
        ring_mode=ring_mode,
    )
    output = unflatten(output)
    return (unflatten(gathered_A), output) if return_A else output


def _cross_upi_ring_virtual_node_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: Any,
    recipe_b: Any,
    scale_mode: str,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    return_A: bool,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
    scaled_mm: Callable[..., torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    group_size = c10d._get_group_size_by_name(group_name)
    leading_dims = [group_size] + list(A_shard.shape[:-1])
    A_shard_flat = A_shard.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1)

    total_m = A_shard_flat.shape[0] * group_size
    gathered_A = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1])
    output = A_shard_flat.new_empty(total_m, B.shape[1], dtype=out_dtype or B.dtype)
    kwargs = {
        "scale_b": B_scale,
        "bias": bias,
        "scale_result": result_scale,
        "out_dtype": out_dtype,
        "use_fast_accum": use_fast_accum,
        "recipe_a": recipe_a,
        "recipe_b": recipe_b,
    }

    ring_inputs = [A_shard_flat]
    gathered_outputs = [gathered_A]
    gathered_A_scale = A_scale
    gathered_scale_flat = None
    replicated_scale_flat = None
    scale_shard_rows = 0
    scale_leading_dims = None

    if scale_mode.endswith("sharded"):
        scale_leading_dims = [group_size] + list(A_scale.shape[:-1])
        A_scale_shard = A_scale.flatten(0, -2).contiguous()
        gathered_scale_flat = A_scale_shard.new_empty(
            A_scale_shard.shape[0] * group_size,
            A_scale_shard.shape[1],
        )
        ring_inputs.append(A_scale_shard)
        gathered_outputs.append(gathered_scale_flat)
        scale_shard_rows = A_scale_shard.shape[0]
    elif scale_mode.endswith("replicated"):
        replicated_scale_flat = A_scale.flatten(0, -2).contiguous()
        scale_shard_rows = replicated_scale_flat.shape[0] // group_size

    def virtual_node_consumer(origins: list[int]) -> None:
        start = origins[0]
        stop = origins[-1] + 1
        if origins != list(range(start, stop)):
            raise AssertionError("virtual node must cover contiguous origins")
        row_slice = slice(start * A_shard_flat.shape[0], stop * A_shard_flat.shape[0])
        if gathered_scale_flat is not None:
            panel_scale = gathered_scale_flat[start * scale_shard_rows : stop * scale_shard_rows]
        elif replicated_scale_flat is not None:
            panel_scale = replicated_scale_flat[start * scale_shard_rows : stop * scale_shard_rows]
        else:
            panel_scale = A_scale
        if panel_scale.data_ptr() % 16 != 0:
            panel_scale = panel_scale.clone()
        scaled_mm(
            gathered_A[row_slice],
            B,
            scale_a=panel_scale,
            **kwargs,
            out=output[row_slice],
        )

    _cross_upi_ring_multi_all_gather_virtual_nodes(
        ring_inputs,
        virtual_node_consumer,
        gathered_outputs,
        group_name,
        A_shard_flat.shape[0],
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
        ring_mode=ring_mode,
    )
    output = unflatten(output)
    if not return_A:
        return output
    if gathered_scale_flat is not None:
        if scale_leading_dims is None:
            raise AssertionError
        gathered_A_scale = gathered_scale_flat.view(*scale_leading_dims, -1).flatten(0, 1)
    return unflatten(gathered_A), gathered_A_scale, output


def _cross_upi_ring_virtual_node_reduce_scatter(
    A: torch.Tensor,
    output_cols: int,
    output_dtype: torch.dtype,
    reduce_op: str,
    group_name: c10d.GroupName,
    panel_producer: Callable[[int, int, torch.Tensor], None],
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
) -> torch.Tensor:
    if ring_mode not in ("push", "pull"):
        raise ValueError(f"ring_mode must be 'push' or 'pull', got: {ring_mode}")
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")

    group_size = c10d._get_group_size_by_name(group_name)
    rows_per_block = A.shape[0] // group_size
    block_numel = rows_per_block * output_cols
    elem_size = torch.empty((), dtype=output_dtype).element_size()
    ws = get_workspace(group_name, min_size=group_size * block_numel * elem_size)
    rank = ws.rank

    def get_p2p_buffer(remote_rank: int, block: int) -> torch.Tensor:
        return ws.get_buffer(
            remote_rank,
            (rows_per_block, output_cols),
            output_dtype,
            storage_offset=block * block_numel,
        )

    partials = A.new_empty(A.shape[0], output_cols, dtype=output_dtype)
    virtual_nodes = _plan_gemm_panels(list(range(group_size)), rows_per_block, _minimum_gemm_m())
    panel_by_block = {block: panel_index for panel_index, blocks in enumerate(virtual_nodes) for block in blocks}
    panel_events: list[torch.Event | None] = [None] * len(virtual_nodes)

    def get_partial(block: int, stream: torch.Stream) -> torch.Tensor:
        panel_index = panel_by_block[block]
        event = panel_events[panel_index]
        if event is None:
            blocks = virtual_nodes[panel_index]
            start = blocks[0]
            stop = blocks[-1] + 1
            if blocks != list(range(start, stop)):
                raise AssertionError("virtual node must cover contiguous blocks")
            panel_producer(start, stop, partials[start * rows_per_block : stop * rows_per_block])
            event = torch.Event()
            event.record()
            panel_events[panel_index] = event
        else:
            stream.wait_event(event)
        return partials[block * rows_per_block : (block + 1) * rows_per_block]

    current_stream = torch.accelerator.current_stream()
    backend_stream = get_backend_stream()
    ws.barrier(channel=0)
    backend_stream.wait_stream(current_stream)
    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size

    out = None
    push_event = None
    for step in range(1, group_size + 1):
        stream = current_stream if step % 2 == 0 else backend_stream
        with stream:
            if push_event is not None:
                stream.wait_event(push_event)
            block = (rank - step) % group_size
            local = get_partial(block, stream)
            if ring_mode == "pull":
                if group_size == 1:
                    out = local
                elif step == 1:
                    get_p2p_buffer(rank, block).copy_(local)
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                else:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                    incoming = get_p2p_buffer(rank, block)
                    incoming.copy_(get_p2p_buffer(pre_rank, block))
                    if step < group_size:
                        incoming.add_(local)
                        ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                    else:
                        out = local + incoming
            else:
                if step == 1:
                    get_p2p_buffer(next_rank, block).copy_(local)
                else:
                    ws.barrier(channel=step)
                    incoming = get_p2p_buffer(rank, block)
                    if step < group_size:
                        incoming.add_(local)
                        get_p2p_buffer(next_rank, block).copy_(incoming)
                    else:
                        out = local + incoming
                push_event = torch.Event()
                push_event.record()

    current_stream.wait_stream(backend_stream)
    ws.barrier(channel=0)
    if out is None:
        raise AssertionError("reduce-scatter did not produce an output")
    if reduce_op == "avg":
        out = out / group_size
    return out


def _cross_upi_ring_virtual_node_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    group_name: c10d.GroupName,
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
) -> torch.Tensor:
    group_size = c10d._get_group_size_by_name(group_name)
    rows_per_block = A.shape[0] // group_size
    output_dtype = torch.promote_types(A.dtype, B.dtype)

    def panel_producer(start: int, stop: int, out: torch.Tensor) -> None:
        torch.mm(
            A[start * rows_per_block : stop * rows_per_block],
            B,
            output_dtype,
            out=out,
        )

    return _cross_upi_ring_virtual_node_reduce_scatter(
        A,
        B.shape[1],
        output_dtype,
        reduce_op,
        group_name,
        panel_producer,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
        ring_mode=ring_mode,
    )


def _cross_upi_ring_virtual_node_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale_blocks: list[torch.Tensor],
    B_scale: torch.Tensor,
    recipe_a: Any,
    recipe_b: Any,
    reduce_op: str,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    ring_mode: str,
    scaled_mm: Callable[..., torch.Tensor],
) -> torch.Tensor:
    group_size = c10d._get_group_size_by_name(group_name)
    rows_per_block = A.shape[0] // group_size
    output_dtype = out_dtype or torch.bfloat16

    def panel_producer(start: int, stop: int, out: torch.Tensor) -> None:
        scale_a = A_scale_blocks[start]
        is_shared_scale = all(scale is scale_a for scale in A_scale_blocks[start:stop])
        if stop - start > 1 and not is_shared_scale:
            scale_a = torch.cat(A_scale_blocks[start:stop])
        scaled_mm(
            A[start * rows_per_block : stop * rows_per_block],
            B,
            scale_a,
            B_scale,
            bias,
            result_scale,
            output_dtype,
            use_fast_accum,
            recipe_a,
            recipe_b,
            out=out,
        )

    return _cross_upi_ring_virtual_node_reduce_scatter(
        A,
        B.shape[1],
        output_dtype,
        reduce_op,
        group_name,
        panel_producer,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
        ring_mode=ring_mode,
    )


def _cross_nic_hierarchical_reduce_scatter(
    A: torch.Tensor,
    output_cols: int,
    output_dtype: torch.dtype,
    reduce_op: str,
    group_name: c10d.GroupName,
    bundle_producer: Callable[[int, torch.Tensor], None],
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
) -> torch.Tensor:
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    switch_size = int(os.environ.get("ASYNC_TP_RANKS_PER_SWITCH", "4"))
    if switch_size < 2:
        raise ValueError("ASYNC_TP_RANKS_PER_SWITCH must be at least 2")
    if group_size % switch_size != 0:
        raise RuntimeError(
            f"hierarchical group size {group_size} must be divisible by ASYNC_TP_RANKS_PER_SWITCH={switch_size}"
        )
    switch_count = group_size // switch_size
    if switch_count < 2:
        raise RuntimeError("hierarchical cross-NIC reduce-scatter requires at least two switch groups")
    local_signal_channels = (switch_size - 1) * switch_size
    required_channels = local_signal_channels + switch_count - 1
    if required_channels > _MAX_NIC_CHANNELS:
        raise RuntimeError(
            f"hierarchical cross-NIC reduce-scatter requires {required_channels} channels, "
            f"but only {_MAX_NIC_CHANNELS} are available"
        )

    group_global_ranks = _group_global_ranks(group)
    if len(group_global_ranks) != group_size:
        raise RuntimeError("process-group rank mapping does not match its size")

    rank = dist.get_rank(group)
    switch_index = rank // switch_size
    switch_base = switch_index * switch_size
    switch_rank = rank - switch_base
    pcie_next_rank = switch_base + (switch_rank + 1) % switch_size
    pcie_pre_rank = switch_base + (switch_rank - 1) % switch_size
    pcie_pre_switch_rank = (switch_rank - 1) % switch_size
    nic_pre_rank = ((switch_index - 1) % switch_count) * switch_size + switch_rank
    nic_next_rank = ((switch_index + 1) % switch_count) * switch_size + switch_rank

    rows_per_block = A.shape[0] // group_size
    # Keep partials/transfers in the output dtype (bf16) by default: fp32 accumulation
    # doubles every NIC + PCIe byte on the switch-local push and the cross-NIC
    # exchange, which is the dominant cost here (spec #5). The bf16 result stays
    # within the reduce-scatter test tolerance; set ASYNC_TP_RS_FP32_ACCUM=1 to trade
    # bandwidth for a tighter accumulation.
    accum_dtype = torch.float32 if os.environ.get("ASYNC_TP_RS_FP32_ACCUM", "0") == "1" else output_dtype
    block_reference = A.new_empty((rows_per_block, output_cols), dtype=accum_dtype)
    _nic_ring_init_once(block_reference, group_name)
    workspace = _nic_ring_workspace(block_reference, 2 * group_size, group_name)
    accum_workspace = workspace[:group_size].view(
        switch_size,
        switch_count,
        rows_per_block,
        output_cols,
    )
    receive_workspace = workspace[group_size:].view(
        switch_size,
        switch_count,
        rows_per_block,
        output_cols,
    )
    next_workspace = _nic_ring_peer_workspace(
        workspace,
        group_global_ranks[pcie_next_rank],
        group_name,
    )
    next_accum_workspace = next_workspace[:group_size].view_as(accum_workspace)
    pcie_next_global = group_global_ranks[pcie_next_rank]
    pcie_pre_global = group_global_ranks[pcie_pre_rank]

    partials = A.new_empty(
        switch_size,
        switch_count,
        rows_per_block,
        output_cols,
        dtype=accum_dtype,
    )

    current_stream = torch.accelerator.current_stream()
    backend_stream = get_backend_stream()
    backend_stream.wait_stream(current_stream)
    # Switch-local push ring (spec #5/#7): GEMMs alternate between the current and
    # backend streams, while push copies stay on the current stream. This lets the
    # next backend GEMM overlap the previous current-stream push. A per-step event
    # carries only the real producer dependency into the push stream.
    #
    # Ordering/visibility of the P2P writes into the next rank's NIC IPC workspace
    # is enforced with cross_nic_ring_signal, which performs a system-scope
    # release/acquire fence on the SAME allocation the copy targets (a separate
    # symmetric-memory barrier does not fence those writes). Each channel (step,
    # lane) is touched once as a signal and once as a matching wait so the
    # per-channel tags stay aligned.
    owners = [(switch_rank - step) % switch_size for step in range(1, switch_size + 1)]
    gemm_done_events: list[torch.Event | None] = [None] * switch_size

    def submit_gemm(step: int, ready_event: torch.Event | None = None) -> None:
        owner = owners[step - 1]
        gemm_stream = current_stream if step == 1 else backend_stream
        with gemm_stream:
            if ready_event is not None:
                gemm_stream.wait_event(ready_event)
            bundle_producer(owner, partials[owner])
            event = torch.Event()
            event.record()
            gemm_done_events[step - 1] = event

    submit_gemm(1)
    if switch_size > 1:
        submit_gemm(2)
    for step in range(1, switch_size + 1):
        owner = owners[step - 1]
        local_bundle = accum_workspace[owner]
        local_partials = partials[owner]
        gemm_done = gemm_done_events[step - 1]
        if gemm_done is None:
            raise AssertionError

        if step == 1:
            with current_stream:
                current_stream.wait_event(gemm_done)
                next_accum_workspace[owner].copy_(local_partials)
                _nic_ring_signal(
                    workspace,
                    pcie_next_global,
                    pcie_pre_global,
                    (step - 1) * switch_size + switch_rank,
                    True,
                    False,
                    group_name,
                )
            continue

        # Wait for the previous rank's push and finish this step's accumulation.
        # The following GEMM and this step's copy then fork from the same event,
        # so the GEMM cannot delay the add that produces the copy source.
        with current_stream:
            _nic_ring_signal(
                workspace,
                pcie_next_global,
                pcie_pre_global,
                (step - 2) * switch_size + pcie_pre_switch_rank,
                False,
                True,
                group_name,
            )
            current_stream.wait_event(gemm_done)
            if step < switch_size:
                local_partials.add_(local_bundle)
                copy_ready = torch.Event()
                copy_ready.record()
            else:
                local_bundle.add_(local_partials)
                copy_ready = None

        if step < switch_size:
            if copy_ready is None:
                raise AssertionError
            submit_gemm(step + 1, copy_ready)

            with current_stream:
                next_accum_workspace[owner].copy_(local_partials)
                _nic_ring_signal(
                    workspace,
                    pcie_next_global,
                    pcie_pre_global,
                    (step - 1) * switch_size + switch_rank,
                    True,
                    False,
                    group_name,
                )

    current_stream.wait_stream(backend_stream)

    local_bundle = accum_workspace[switch_rank]
    receive_bundle = receive_workspace[switch_rank]
    with current_stream:
        if switch_count == 2:
            send_switch = 1 - switch_index
            _nic_pair_exchange(
                local_bundle[send_switch],
                receive_bundle[send_switch],
                group_global_ranks[nic_next_rank],
                local_signal_channels,
                group_name,
            )
            out = local_bundle[switch_index] + receive_bundle[switch_index]
        else:
            out = None
            for step in range(switch_count - 1):
                send_switch = (switch_index - step - 1) % switch_count
                receive_switch = (switch_index - step - 2) % switch_count
                _nic_ring_step(
                    local_bundle[send_switch],
                    receive_bundle[send_switch],
                    group_global_ranks[nic_next_rank],
                    group_global_ranks[nic_pre_rank],
                    local_signal_channels + step,
                    True,
                    True,
                    group_name,
                )
                if step + 1 < switch_count - 1:
                    local_bundle[receive_switch].add_(receive_bundle[receive_switch])
                else:
                    out = local_bundle[receive_switch] + receive_bundle[receive_switch]
            _nic_ring_quiet(local_bundle, group_name)
            if out is None:
                raise AssertionError

    if reduce_op == "avg":
        out = out / group_size
    out = out.to(output_dtype)
    _wait_for_group_consumers(out, group_name)
    return out


def _cross_nic_hierarchical_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    group_name: c10d.GroupName,
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
) -> torch.Tensor:
    group_size = c10d._get_group_size_by_name(group_name)
    rows_per_block = A.shape[0] // group_size
    output_dtype = torch.promote_types(A.dtype, B.dtype)
    switch_size = int(os.environ.get("ASYNC_TP_RANKS_PER_SWITCH", "4"))
    if switch_size < 2:
        raise ValueError("ASYNC_TP_RANKS_PER_SWITCH must be at least 2")
    if group_size % switch_size != 0:
        raise RuntimeError(
            f"hierarchical group size {group_size} must be divisible by ASYNC_TP_RANKS_PER_SWITCH={switch_size}"
        )
    switch_count = group_size // switch_size
    A_by_switch = A.view(
        switch_count,
        switch_size,
        rows_per_block,
        A.shape[1],
    )
    batched_B = B.unsqueeze(0).expand(switch_count, -1, -1)

    def bundle_producer(owner: int, out: torch.Tensor) -> None:
        if out.dtype == output_dtype:
            torch.bmm(A_by_switch[:, owner], batched_B, out=out)
        else:
            product = torch.bmm(A_by_switch[:, owner], batched_B)
            out.copy_(product)

    return _cross_nic_hierarchical_reduce_scatter(
        A,
        B.shape[1],
        output_dtype,
        reduce_op,
        group_name,
        bundle_producer,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
    )


def _cross_nic_hierarchical_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale_blocks: list[torch.Tensor],
    B_scale: torch.Tensor,
    recipe_a: Any,
    recipe_b: Any,
    reduce_op: str,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    scaled_mm: Callable[..., torch.Tensor],
) -> torch.Tensor:
    group_size = c10d._get_group_size_by_name(group_name)
    rows_per_block = A.shape[0] // group_size
    output_dtype = out_dtype or torch.bfloat16
    switch_size = int(os.environ.get("ASYNC_TP_RANKS_PER_SWITCH", "4"))
    if switch_size < 2:
        raise ValueError("ASYNC_TP_RANKS_PER_SWITCH must be at least 2")
    if group_size % switch_size != 0:
        raise RuntimeError(
            f"hierarchical group size {group_size} must be divisible by ASYNC_TP_RANKS_PER_SWITCH={switch_size}"
        )
    switch_count = group_size // switch_size
    A_blocks = A.view(group_size, rows_per_block, A.shape[1])

    def bundle_producer(owner: int, out: torch.Tensor) -> None:
        blocks = [destination_switch * switch_size + owner for destination_switch in range(switch_count)]
        scale_a = A_scale_blocks[blocks[0]]
        is_shared_scale = all(A_scale_blocks[block] is scale_a for block in blocks)
        if len(blocks) > 1 and not is_shared_scale:
            scale_a = torch.cat([A_scale_blocks[block] for block in blocks])
        panel_input = torch.cat([A_blocks[block] for block in blocks])
        if out.dtype == output_dtype:
            scaled_mm(
                panel_input,
                B,
                scale_a,
                B_scale,
                bias,
                result_scale,
                output_dtype,
                use_fast_accum,
                recipe_a,
                recipe_b,
                out=out.flatten(0, 1),
            )
        else:
            product = scaled_mm(
                panel_input,
                B,
                scale_a,
                B_scale,
                bias,
                result_scale,
                output_dtype,
                use_fast_accum,
                recipe_a,
                recipe_b,
            )
            out.copy_(product.view_as(out))

    return _cross_nic_hierarchical_reduce_scatter(
        A,
        B.shape[1],
        output_dtype,
        reduce_op,
        group_name,
        bundle_producer,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
    )


def _group_global_ranks(group) -> list[int]:
    get_ranks = getattr(dist, "get_process_group_ranks", None)
    if get_ranks is None:
        return list(range(group.size()))
    return list(get_ranks(group))


def _ring_order_from_topology(group_global_ranks: list[int], topology: Topology) -> list[int]:
    """Return group-rank order using an explicit override or physical topology."""
    override = os.environ.get("ASYNC_TP_RING_ORDER")
    if override:
        ring = [int(value.strip()) for value in override.split(",") if value.strip()]
        if sorted(ring) != list(range(len(group_global_ranks))):
            raise ValueError("ASYNC_TP_RING_ORDER must be a permutation of TP group ranks")
        return ring

    layout = topology.layout

    def topology_key(group_rank: int) -> tuple[int, int, int, int, int]:
        global_rank = group_global_ranks[group_rank]
        node_id = layout.node_of(global_rank)
        local_rank = layout.local_rank_of(global_rank)
        device = topology.node.devices[local_rank]
        switch = device.pcie_switch if device.pcie_switch >= 0 else local_rank
        numa = device.numa_node if device.numa_node >= 0 else local_rank
        nic = device.nearest_nic if device.nearest_nic >= 0 else local_rank
        return node_id, numa, switch, nic, local_rank

    return sorted(range(len(group_global_ranks)), key=topology_key)


def _edge_requires_nic(topology: Topology, src_global: int, dst_global: int) -> bool:
    layout = topology.layout
    if not layout.same_node(src_global, dst_global):
        return True

    src_local = layout.local_rank_of(src_global)
    dst_local = layout.local_rank_of(dst_global)
    node = topology.node
    if not node.can_access_peer(src_local, dst_local):
        return True
    if node.same_switch(src_local, dst_local):
        return False

    policy = TransportPolicy.from_env()
    if node.same_numa(src_local, dst_local):
        return policy.same_numa == Transport.NIC
    return policy.same_node == Transport.NIC


def _log_ring_transport_plan(
    group_name: c10d.GroupName,
    rank: int,
    group_global_ranks: list[int],
    ring: list[int],
    nic_edges: list[bool],
) -> None:
    key = (str(group_name), rank, tuple(ring), tuple(nic_edges))
    if key in _logged_transport_plans:
        return
    _logged_transport_plans.add(key)

    ring_index = ring.index(rank)
    pre_rank = ring[(ring_index - 1) % len(ring)]
    next_rank = ring[(ring_index + 1) % len(ring)]
    if rank == 0:
        edge_plan = ", ".join(
            (
                f"group_rank={src_rank}(global_rank={group_global_ranks[src_rank]})"
                f" -> group_rank={dst_rank}(global_rank={group_global_ranks[dst_rank]}):"
                f"{'NIC' if nic_edges[index] else 'PCIe'}"
            )
            for index, src_rank in enumerate(ring)
            for dst_rank in [ring[(index + 1) % len(ring)]]
        )
        _logger.info(
            "cross-NIC ring transport plan: ring_group_ranks=%s, ring_global_ranks=%s, edges=[%s]",
            ring,
            [group_global_ranks[group_rank] for group_rank in ring],
            edge_plan,
        )
    _logger.info(
        "cross-NIC local transport: group_rank=%d, global_rank=%d, "
        "recv_from_group_rank=%d(global_rank=%d) via %s, "
        "send_to_group_rank=%d(global_rank=%d) via %s",
        rank,
        group_global_ranks[rank],
        pre_rank,
        group_global_ranks[pre_rank],
        "NIC" if nic_edges[(ring_index - 1) % len(ring)] else "PCIe",
        next_rank,
        group_global_ranks[next_rank],
        "NIC" if nic_edges[ring_index] else "PCIe",
    )


def _flat_ring_panel_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    group_name: c10d.GroupName,
    *,
    return_A: bool,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    output_dtype: torch.dtype | None = None,
    gemm_fn: _GemmFn | None = None,
    use_virtual_nodes: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run a topology-aware ring and consume contiguous panels as they become ready."""
    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    group_global_ranks = _group_global_ranks(group)
    if len(group_global_ranks) != group_size:
        raise RuntimeError("process-group rank mapping does not match its size")

    topology = _get_cached_topology()
    ring = _ring_order_from_topology(group_global_ranks, topology)

    rank = dist.get_rank(group)
    ring_index = ring.index(rank)
    pre_rank = ring[(ring_index - 1) % group_size]
    next_rank = ring[(ring_index + 1) % group_size]
    pre_global = group_global_ranks[pre_rank]
    next_global = group_global_ranks[next_rank]

    nic_edges = [
        _edge_requires_nic(
            topology,
            group_global_ranks[ring[index]],
            group_global_ranks[ring[(index + 1) % group_size]],
        )
        for index in range(group_size)
    ]
    send_via_nic = nic_edges[ring_index]
    recv_via_nic = nic_edges[(ring_index - 1) % group_size]
    has_nic_edges = any(nic_edges)
    _log_ring_transport_plan(group_name, rank, group_global_ranks, ring, nic_edges)
    if has_nic_edges and 2 * group_size > _MAX_NIC_CHANNELS:
        raise RuntimeError(f"topology-aware NIC ring supports at most {_MAX_NIC_CHANNELS // 2} ranks")

    local_workspace = None
    ws = None
    if has_nic_edges:
        _nic_ring_init_once(A_shard, group_name)
        local_workspace = _nic_ring_workspace(A_shard, group_size, group_name)
        local_slots = list(local_workspace.unbind(0))
        next_slots = None
        if not send_via_nic:
            next_workspace = _nic_ring_peer_workspace(
                local_workspace,
                next_global,
                group_name,
            )
            next_slots = list(next_workspace.unbind(0))
    else:
        bytes_per_shard = A_shard.numel() * A_shard.element_size()
        ws = get_workspace(group_name, min_size=bytes_per_shard * group_size)
        rank = ws.rank

        def get_slot(remote_rank: int, origin: int) -> torch.Tensor:
            return ws.get_buffer(
                remote_rank,
                A_shard.shape,
                A_shard.dtype,
                storage_offset=(origin * bytes_per_shard) // A_shard.element_size(),
            )

        local_slots = [get_slot(rank, origin) for origin in range(group_size)]
        next_slots = [get_slot(next_rank, origin) for origin in range(group_size)]
    local_slot = local_slots[rank]
    local_slot.copy_(A_shard)

    current_stream = torch.accelerator.current_stream()
    backend_stream = get_backend_stream()
    backend_stream.wait_stream(current_stream)

    arrival_order = [ring[(ring_index - step) % group_size] for step in range(group_size)]
    ready_step_by_origin = {origin: step for step, origin in enumerate(arrival_order)}
    panels = (
        _plan_gemm_panels(list(range(group_size)), A_shard.shape[0], _minimum_gemm_m())
        if use_virtual_nodes
        else [[origin] for origin in range(group_size)]
    )
    panel_schedule = sorted(
        ((max(ready_step_by_origin[origin] for origin in origins), origins) for origins in panels),
        key=lambda item: item[0],
    )

    total_m = A_shard.shape[0] * group_size
    if local_workspace is not None:
        local_buffer = local_workspace.view(total_m, A_shard.shape[1])
    else:
        if ws is None:
            raise AssertionError
        local_buffer = ws.get_buffer(rank, (total_m, A_shard.shape[1]), A_shard.dtype)
    output = A_shard.new_empty(total_m, B.shape[1], dtype=output_dtype or B.dtype)

    submitted_copy_step = 0
    last_copy_event: torch.Event | None = None
    for panel_index, (panel_ready_step, origins) in enumerate(panel_schedule):
        stream_index = panel_index % 2
        stream = current_stream if stream_index == 0 else backend_stream

        with stream:
            if last_copy_event is not None:
                stream.wait_event(last_copy_event)

            advanced_copy = False
            while submitted_copy_step < panel_ready_step:
                copy_step = submitted_copy_step + 1
                send_origin = arrival_order[copy_step - 1]
                local_src = local_slots[send_origin]
                if not send_via_nic:
                    if next_slots is None:
                        raise AssertionError
                    next_slots[send_origin].copy_(local_src)

                if has_nic_edges and (send_via_nic or recv_via_nic):
                    _nic_ring_step(
                        local_src,
                        local_src,
                        next_global,
                        pre_global,
                        copy_step,
                        send_via_nic,
                        recv_via_nic,
                        group_name,
                    )

                if has_nic_edges:
                    if local_workspace is None:
                        raise AssertionError
                    _nic_ring_signal(
                        local_workspace,
                        next_global,
                        pre_global,
                        group_size + copy_step,
                        not send_via_nic,
                        not recv_via_nic,
                        group_name,
                    )
                else:
                    if ws is None:
                        raise AssertionError
                    ws.put_signal(dst_rank=next_rank, channel=copy_step, timeout_ms=10_000)
                    ws.wait_signal(src_rank=pre_rank, channel=copy_step, timeout_ms=10_000)

                submitted_copy_step = copy_step
                advanced_copy = True

            if advanced_copy:
                last_copy_event = torch.Event()
                last_copy_event.record()

            start = origins[0]
            stop = origins[-1] + 1
            if origins != list(range(start, stop)):
                raise AssertionError("GEMM panel must cover contiguous origins")
            row_slice = slice(start * A_shard.shape[0], stop * A_shard.shape[0])
            panel_input = local_buffer[row_slice]
            panel_output = output[row_slice]
            if gemm_fn is None:
                torch.mm(panel_input, B, output.dtype, out=panel_output)
            else:
                gemm_fn(panel_input, origins, panel_output)

    current_stream.wait_stream(backend_stream)
    if has_nic_edges and send_via_nic:
        _nic_ring_quiet(local_slot, group_name)
    gathered_A = local_buffer.clone() if return_A else None
    _wait_for_group_consumers(A_shard, group_name)
    if gathered_A is None:
        return output
    return gathered_A, output


def _hierarchical_ring_panel_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    group_name: c10d.GroupName,
    *,
    return_A: bool,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    output_dtype: torch.dtype | None = None,
    gemm_fn: _GemmFn | None = None,
    use_virtual_nodes: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """All-gather each switch lane over NIC, then circulate lane bundles within a switch."""
    del use_virtual_nodes

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    switch_size = int(os.environ.get("ASYNC_TP_RANKS_PER_SWITCH", "4"))
    if switch_size < 2:
        raise ValueError("ASYNC_TP_RANKS_PER_SWITCH must be at least 2")
    if group_size % switch_size != 0:
        raise RuntimeError(
            f"hierarchical group size {group_size} must be divisible by ASYNC_TP_RANKS_PER_SWITCH={switch_size}"
        )
    switch_count = group_size // switch_size
    if switch_count < 2:
        raise RuntimeError(
            "hierarchical cross-NIC all-gather requires at least two switch groups, "
            f"got group_size={group_size}, ranks_per_switch={switch_size}"
        )
    required_channels = (switch_count - 1) + (switch_size - 1) * switch_size
    if required_channels > _MAX_NIC_CHANNELS:
        raise RuntimeError(
            f"hierarchical cross-NIC all-gather requires {required_channels} channels, "
            f"but only {_MAX_NIC_CHANNELS} are available"
        )

    group_global_ranks = _group_global_ranks(group)
    if len(group_global_ranks) != group_size:
        raise RuntimeError("process-group rank mapping does not match its size")

    rank = dist.get_rank(group)
    switch_index = rank // switch_size
    switch_base = switch_index * switch_size
    switch_rank = rank - switch_base
    nic_pre_rank = ((switch_index - 1) % switch_count) * switch_size + switch_rank
    nic_next_rank = ((switch_index + 1) % switch_count) * switch_size + switch_rank
    pcie_pre_rank = switch_base + (switch_rank - 1) % switch_size
    pcie_next_rank = switch_base + (switch_rank + 1) % switch_size
    pcie_pre_switch_rank = (switch_rank - 1) % switch_size
    pcie_next_global = group_global_ranks[pcie_next_rank]
    pcie_pre_global = group_global_ranks[pcie_pre_rank]
    # PCIe push ring signals live on the NIC IPC workspace (system-scope fence),
    # on channels past the NIC lane-ring channels (0..switch_count-2).
    pcie_channel_base = switch_count - 1

    def bundle_layout_index(origin: int) -> int:
        return (origin % switch_size) * switch_count + origin // switch_size

    _nic_ring_init_once(A_shard, group_name)
    local_workspace = _nic_ring_workspace(A_shard, group_size, group_name)
    local_slot = local_workspace[bundle_layout_index(rank)]
    current_stream = torch.accelerator.current_stream()
    backend_stream = get_backend_stream()
    copy_stream = _get_pcie_copy_stream(A_shard.device.index or 0)
    nic_steps = switch_count - 1

    with current_stream:
        if switch_count == 2:
            _nic_pair_exchange(
                A_shard,
                local_slot,
                group_global_ranks[nic_next_rank],
                0,
                group_name,
            )
        else:
            local_slot.copy_(A_shard)
            for step in range(nic_steps):
                send_switch = (switch_index - step) % switch_count
                send_origin = send_switch * switch_size + switch_rank
                send_slot = local_workspace[bundle_layout_index(send_origin)]
                _nic_ring_step(
                    send_slot,
                    send_slot,
                    group_global_ranks[nic_next_rank],
                    group_global_ranks[nic_pre_rank],
                    step,
                    True,
                    True,
                    group_name,
                )
            _nic_ring_quiet(local_slot, group_name)

    next_workspace = _nic_ring_peer_workspace(
        local_workspace,
        group_global_ranks[pcie_next_rank],
        group_name,
    )
    total_m = A_shard.shape[0] * group_size
    local_buffer = local_workspace.view(total_m, A_shard.shape[1])
    next_buffer = next_workspace.view(total_m, A_shard.shape[1])
    result_dtype = output_dtype or B.dtype
    output = A_shard.new_empty(total_m, B.shape[1], dtype=result_dtype)
    rows_per_bundle = A_shard.shape[0]
    backend_stream.wait_stream(current_stream)
    copy_stream.wait_stream(current_stream)

    if rank == 0:
        nic_plan = ", ".join(
            str([group_global_ranks[switch * switch_size + lane] for switch in range(switch_count)])
            for lane in range(switch_size)
        )
        pcie_plan = ", ".join(
            str([group_global_ranks[switch * switch_size + lane] for lane in range(switch_size)])
            for switch in range(switch_count)
        )
        _logger.info(
            "hierarchical cross-NIC plan: NIC lane rings=[%s], PCIe push rings=[%s]",
            nic_plan,
            pcie_plan,
        )

    arrival_owners = [(switch_rank - step) % switch_size for step in range(switch_size)]

    def advance_copy_step(copy_step: int) -> None:
        send_owner = arrival_owners[copy_step - 1]
        shard_start = send_owner * switch_count * rows_per_bundle
        shard_stop = shard_start + switch_count * rows_per_bundle
        next_buffer[shard_start:shard_stop].copy_(local_buffer[shard_start:shard_stop])
        # Order the P2P push into the next rank's NIC IPC workspace with a
        # system-scope fence on that same allocation (spec #5). Each channel is
        # touched once as a signal (by this rank) and once as the matching wait
        # (by the next rank) so per-channel tags stay paired across ranks.
        _nic_ring_signal(
            local_workspace,
            pcie_next_global,
            pcie_pre_global,
            pcie_channel_base + (copy_step - 1) * switch_size + switch_rank,
            True,
            False,
            group_name,
        )
        _nic_ring_signal(
            local_workspace,
            pcie_next_global,
            pcie_pre_global,
            pcie_channel_base + (copy_step - 1) * switch_size + pcie_pre_switch_rank,
            False,
            True,
            group_name,
        )

    submitted_panels = 0
    gemm_index = 0
    # Consume lanes in arrival order; each push step delivers one lane's switch_count
    # bundles, which are contiguous in the workspace. Both compute streams consume
    # the lane while a dedicated copy stream pushes it to the next rank. The copy
    # stream records the ready event for the next lane only after the matching
    # signal wait, so every switch step forms a copy/GEMM pipeline (spec #5/#7).
    lane_ready = torch.Event()
    lane_ready.record()
    for step, lane in enumerate(arrival_owners):
        current_lane_ready = lane_ready
        next_lane_ready = None
        if step + 1 < switch_size:
            with copy_stream:
                copy_stream.wait_event(current_lane_ready)
                advance_copy_step(step + 1)
                next_lane_ready = torch.Event()
                next_lane_ready.record()

        for dest_switch in range(switch_count):
            origin = dest_switch * switch_size + lane
            stream = current_stream if gemm_index % 2 == 0 else backend_stream

            with stream:
                stream.wait_event(current_lane_ready)
                in_start = (lane * switch_count + dest_switch) * rows_per_bundle
                panel_input = local_buffer[in_start : in_start + rows_per_bundle]
                out_start = origin * rows_per_bundle
                panel_output = output[out_start : out_start + rows_per_bundle]
                if gemm_fn is None:
                    torch.mm(panel_input, B, result_dtype, out=panel_output)
                else:
                    gemm_fn(panel_input, [origin], panel_output)
                gemm_index += 1
                submitted_panels += 1

        if next_lane_ready is not None:
            lane_ready = next_lane_ready

    current_stream.wait_stream(backend_stream)
    current_stream.wait_stream(copy_stream)
    if submitted_panels != group_size:
        raise AssertionError(f"expected {group_size} hierarchical GEMM panels, submitted {submitted_panels}")
    if not return_A:
        _wait_for_group_consumers(A_shard, group_name)
        return output
    gathered_A = (
        local_buffer.view(
            switch_size,
            switch_count,
            A_shard.shape[0],
            A_shard.shape[1],
        )
        .transpose(0, 1)
        .reshape(total_m, A_shard.shape[1])
    )
    _wait_for_group_consumers(A_shard, group_name)
    return gathered_A, output


def _cross_nic_ring_pipelined_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    return_A: bool = False,
    output_dtype: torch.dtype | None = None,
    use_virtual_nodes: bool = False,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Topology-aware row all-gather with M-min panelized GEMM."""
    if A_shard.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if gather_dim < 0 or gather_dim >= A_shard.dim():
        raise ValueError("Invalid gather_dim")
    if gather_dim == A_shard.ndim - 1:
        raise ValueError("cross-NIC panel pipeline only supports row all-gather")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    A_shard_flat = A_shard.movedim(gather_dim, 0)
    leading_dims = [group_size] + list(A_shard_flat.shape[:-1])
    A_shard_flat = A_shard_flat.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    ring_impl = (
        _hierarchical_ring_panel_all_gather_matmul
        if _cross_nic_algorithm() == "hierarchical"
        else _flat_ring_panel_all_gather_matmul
    )
    result = ring_impl(
        A_shard_flat,
        B,
        group_name,
        return_A=return_A,
        output_dtype=output_dtype,
        use_virtual_nodes=use_virtual_nodes,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
    )
    if not return_A:
        if not isinstance(result, torch.Tensor):
            raise AssertionError
        return unflatten(result)
    if not isinstance(result, tuple):
        raise AssertionError
    gathered_A, output = result
    return unflatten(gathered_A), unflatten(output)


def _all_gather_scale_shard(
    scale_shard: torch.Tensor,
    group_size: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """Gather scale metadata, using a byte view for dtypes unsupported by XCCL."""
    scale_shard = scale_shard.contiguous()
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    use_byte_view = e8m0 is not None and scale_shard.dtype == e8m0
    communication_view = scale_shard.view(torch.uint8) if use_byte_view else scale_shard
    gathered = torch.ops._c10d_functional.all_gather_into_tensor(
        communication_view,
        group_size,
        group_name,
    )
    gathered = torch.ops._c10d_functional.wait_tensor(gathered)
    if use_byte_view:
        gathered = gathered.view(scale_shard.dtype)
    return gathered.reshape(group_size * scale_shard.shape[0], *scale_shard.shape[1:])


def _cross_nic_ring_pipelined_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: Any,
    recipe_b: Any,
    scale_mode: str,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    return_A: bool,
    use_virtual_nodes: bool = False,
    get_workspace: Callable[..., Any],
    get_backend_stream: Callable[..., torch.Stream],
    scaled_mm: Callable[..., torch.Tensor],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP8 scaled-matmul variant of the topology-aware cross-NIC ring."""
    if gather_dim == A_shard.ndim - 1:
        raise ValueError("cross-NIC scaled panel pipeline only supports row all-gather")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    A_shard_flat = A_shard.movedim(gather_dim, 0).flatten(0, -2)
    leading_dims = [group_size] + list(A_shard.movedim(gather_dim, 0).shape[:-1])

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    scale_chunks: list[torch.Tensor] | None = None
    gathered_A_scale = A_scale
    if scale_mode.endswith("sharded"):
        A_scale_moved = A_scale.movedim(gather_dim, 0)
        scale_leading_dims = [group_size] + list(A_scale_moved.shape[:-1])
        local_scale = A_scale_moved.flatten(0, -2)
        full_scale = _all_gather_scale_shard(local_scale, group_size, group_name)
        scale_chunks = list(full_scale.chunk(group_size))
        gathered_A_scale = full_scale.view(*scale_leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)
    elif scale_mode.endswith("replicated"):
        scale_chunks = list(A_scale.movedim(gather_dim, 0).flatten(0, -2).chunk(group_size))

    def gemm_fn(panel_input: torch.Tensor, origins: list[int], panel_output: torch.Tensor) -> None:
        if scale_chunks is None:
            panel_scale = A_scale
        else:
            panel_scale = torch.cat([scale_chunks[origin] for origin in origins], dim=0)
        scaled_mm(
            panel_input,
            B,
            panel_scale,
            B_scale,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            recipe_a,
            recipe_b,
            out=panel_output,
        )

    ring_impl = (
        _hierarchical_ring_panel_all_gather_matmul
        if _cross_nic_algorithm() == "hierarchical"
        else _flat_ring_panel_all_gather_matmul
    )
    result = ring_impl(
        A_shard_flat,
        B,
        group_name,
        return_A=return_A,
        get_workspace=get_workspace,
        get_backend_stream=get_backend_stream,
        output_dtype=out_dtype or B.dtype,
        gemm_fn=gemm_fn,
        use_virtual_nodes=use_virtual_nodes,
    )
    if not return_A:
        if not isinstance(result, torch.Tensor):
            raise AssertionError
        return unflatten(result)
    if not isinstance(result, tuple):
        raise AssertionError
    gathered_A, output = result
    return unflatten(gathered_A), gathered_A_scale, unflatten(output)
