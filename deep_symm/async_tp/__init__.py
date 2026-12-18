"""
Async TP fused ops — with fallback check, native op, and Python impl.

Logic for each public API:
1. Fallback check: if the tensor is too small to benefit from async TP
   (e.g. leading dim <= 128), use plain TP (simple all_gather + matmul
   or matmul + reduce_scatter, no pipelining).
2. Native op: if a native pipelined kernel is registered
   (deep_symm._C or torch.ops.symm_mem), dispatch to it.
3. Python impl: run the PyTorch-equivalent pipelined Python
   implementation using functional collectives.
"""

from __future__ import annotations

import os
from enum import Enum
from functools import partial
from typing import Callable

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.distributed.distributed_c10d as c10d
from torch._C._distributed_c10d import _SymmetricMemory

from deep_symm import _C, env
from deep_symm.tools import get_logger, log_memory_allocation
from .async_tp import (
    _cross_nic_hierarchical_matmul_reduce_scatter,
    _cross_nic_hierarchical_scaled_matmul_reduce_scatter,
    _cross_nic_ring_pipelined_all_gather_matmul,
    _cross_nic_ring_pipelined_all_gather_scaled_matmul,
    _cross_upi_ring_virtual_node_all_gather_matmul,
    _cross_upi_ring_virtual_node_all_gather_scaled_matmul,
    _cross_upi_ring_virtual_node_matmul_reduce_scatter,
    _cross_upi_ring_virtual_node_scaled_matmul_reduce_scatter,
    _finalize_cross_nic_group,
    _requires_virtual_nodes,
)

_logger = get_logger("[Symmetric memory allocated] deep_symm.async_tp", "AsyncTP")


def _log_async_tp_path(op: str, path: str, **params: object) -> None:
    fields = []
    for name, value in params.items():
        if isinstance(value, torch.Tensor):
            fields.append(f"{name}.shape={tuple(value.shape)}, {name}.dtype={value.dtype}")
        else:
            fields.append(f"{name}={value}")
    _logger.info("dispatch: op=%s, path=%s, %s", op, path, ", ".join(fields))


def _warn_async_tp_fallback() -> None:
    _logger.warning("Too few tokens to overlap communication and computation; using the fallback path.")


# Minimum leading-dim size to use async TP (pipelined path).
# Below this threshold we fall back to plain TP.
_MIN_M_FOR_ASYNC_TP = 128


# ============================================================================
# Native op resolution
# ============================================================================


def _resolve_op(name: str):
    """Check deep_symm._C for a native pipelined kernel."""
    if os.environ.get("DEEP_SYMM_NO_NATIVE", "") == "1":
        return None
    impl = env.async_tp_impl()
    if impl == "python":
        return None
    if hasattr(_C, name):
        return getattr(_C, name)
    if impl == "native":
        raise RuntimeError(f"ASYNC_TP_IMPL=native requested, but deep_symm._C.{name} is unavailable")
    return None


_UPI_FORCE_GROUP_SIZE = 4


def _num_pipeline_slices(rows: int, group_size: int, row_bytes: int, slice_mb_env: str, default_slice_mb: float) -> int:
    """Number of sub-slices per shard for the 2-rank pipelined paths.

    With two ranks there is a single remote shard, so the whole transfer must
    finish before its matmul can start. Splitting that shard into slices lets
    the matmul of slice i overlap with the transfer of slice i+1. Slices target
    ``slice_mb_env`` MB (``default_slice_mb`` when unset); a value <= 0 uses a
    fixed 2 slices. Returns 1 (no slicing) for other
    group sizes or when slices would be too small.
    """
    if group_size != 2:
        return 1
    slice_mb = float(os.environ.get(slice_mb_env, default_slice_mb))
    if row_bytes > 0 and slice_mb > 0:
        requested = max(1, round(rows * row_bytes / (slice_mb * 2**20)))
    else:
        requested = 2
    return max(1, min(requested, rows // _MIN_M_FOR_ASYNC_TP))


def _slice_bounds(rows: int, num_slices: int) -> list[tuple[int, int]]:
    """Equal row ranges for ``num_slices`` slices; boundaries are 64-row aligned."""
    bounds = []
    start = 0
    for i in range(num_slices):
        stop = rows if i == num_slices - 1 else min(rows, (rows * (i + 1) // num_slices) // 64 * 64)
        bounds.append((start, stop))
        start = stop
    return bounds


def _enable_cross_upi_fused_ag(group_name: c10d.GroupName | None = None) -> bool:
    # Force the cross-UPI path when the group spans more than 4 ranks; for
    # groups with <= 4 ranks fall back to the env-var default.
    if group_name is not None and (c10d._get_group_size_by_name(group_name) > _UPI_FORCE_GROUP_SIZE):
        return True
    value = env.async_tp_ring_env("ASYNC_TP_RING_AG", "ASYNC_TP_CROSS_UPI_AG", "0").lower()
    return value in ("1", "true", "yes", "on")


def _enable_cross_upi_fused_rs(group_name: c10d.GroupName | None = None) -> bool:
    # The ring is the default reduce-scatter path for every group size: the
    # barrier-based Python pipelined path can hang at small M. Set
    # ASYNC_TP_RING_RS=0 to fall back to it.
    value = env.async_tp_ring_env("ASYNC_TP_RING_RS", "ASYNC_TP_CROSS_UPI_RS", "1").lower()
    return value in ("1", "true", "yes", "on")


# ============================================================================
# Cross-NIC topology-aware collectives
# ============================================================================


def _ranks_per_switch() -> int:
    value = int(os.environ.get("ASYNC_TP_RANKS_PER_SWITCH", "4"))
    if value < 2:
        raise ValueError("ASYNC_TP_RANKS_PER_SWITCH must be at least 2")
    return value


def _enable_cross_nic_fused_ag(group_name: c10d.GroupName | None = None) -> bool:
    if group_name is not None and c10d._get_group_size_by_name(group_name) <= _ranks_per_switch():
        return False
    value = os.environ.get("ASYNC_TP_CROSS_NIC_AG", "0").lower()
    return value in ("1", "true", "yes", "on")


def _enable_cross_nic_fused_rs(group_name: c10d.GroupName | None = None) -> bool:
    if group_name is not None and c10d._get_group_size_by_name(group_name) <= _ranks_per_switch():
        return False
    value = os.environ.get(
        "ASYNC_TP_CROSS_NIC_RS",
        os.environ.get("ASYNC_TP_CROSS_NIC_AG", "0"),
    ).lower()
    return value in ("1", "true", "yes", "on")


# ============================================================================
# Fallback check — should we skip async TP and use plain TP?
# ============================================================================


def _should_fallback_along(t: torch.Tensor, dim: int) -> bool:
    """Return True if async TP should be skipped in favor of plain TP.

    Applies symmetrically to the gather dim on the all-gather side and the
    scatter dim on the reduce-scatter side.

    Conditions:
    - Leading dim too small (≤ 128) to benefit from pipelining.
    - Non-contiguous stride layout after movedim (avoid implicit copy).
    """
    m = t.shape[0] if dim == 0 else t.shape[dim]
    if m <= _MIN_M_FOR_ASYNC_TP:
        return True
    if not t.movedim(dim, 0).is_contiguous():
        return True
    return False


# ============================================================================
# Plain TP fallback (no pipelining — simple collective + compute)
# ============================================================================


def _plain_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    out_dtype: torch.dtype | None = None,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Plain TP: all_gather + matmul, no pipelining."""
    out_dtype = B.dtype if out_dtype is None else out_dtype
    group_size = c10d._get_group_size_by_name(group_name)

    A = torch.ops._c10d_functional.all_gather_into_tensor(A_shard.contiguous(), group_size, group_name)
    A = torch.ops._c10d_functional.wait_tensor(A)

    if gather_dim == A_shard.ndim - 1 or gather_dim == -1:
        A_splits = A.chunk(group_size)
        A_mm = torch.cat(A_splits, dim=-1)
        output = torch.mm(A_mm.flatten(0, -2), B, out_dtype=out_dtype)
        output = output.unflatten(0, A_mm.shape[:-1])
        return (A_mm, output) if return_A else output

    A = A.view(group_size, *A_shard.shape).movedim(gather_dim + 1, 1).flatten(0, 1)
    output = torch.mm(A.flatten(0, -2), B, out_dtype)
    output = output.unflatten(0, A.shape[:-1]).movedim(0, gather_dim)
    gathered_A = A.movedim(0, gather_dim)
    return (gathered_A, output) if return_A else output


def _plain_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    return_A: bool = False,
    recipe_a: ScalingType | str | None = None,
    recipe_b: ScalingType | str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plain TP: all_gather + scaled_mm, no pipelining."""
    group_size = c10d._get_group_size_by_name(group_name)
    scale_mode = _check_and_verify_fp8_all_gather_scale_mode(
        shard=A_shard,
        B=B,
        scale=A_scale,
        B_scale=B_scale,
        recipe_a=recipe_a,
        recipe_b=recipe_b,
        gather_dim=gather_dim,
        group_size=group_size,
    )

    A = torch.ops._c10d_functional.all_gather_into_tensor(A_shard.contiguous(), group_size, group_name)
    A = torch.ops._c10d_functional.wait_tensor(A)
    A = A.view(group_size, *A_shard.shape).movedim(gather_dim + 1, 1).flatten(0, 1)

    gathered_A_scale = A_scale
    if scale_mode.is_sharded:
        A_scale_gathered = torch.ops._c10d_functional.all_gather_into_tensor(
            A_scale.contiguous(), group_size, group_name
        )
        A_scale_gathered = torch.ops._c10d_functional.wait_tensor(A_scale_gathered)
        gathered_A_scale = A_scale_gathered.view(group_size, *A_scale.shape).movedim(gather_dim + 1, 1).flatten(0, 1)
        A_scale = gathered_A_scale.flatten(0, -2)
    elif scale_mode.is_replicated:
        A_scale = A_scale.movedim(gather_dim, 0).flatten(0, -2)

    leading_dims = A.shape[:-1]
    res = _scaled_mm(
        A.flatten(0, -2),
        B,
        A_scale,
        B_scale,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
        recipe_a,
        recipe_b,
    )
    output = res.unflatten(0, leading_dims).movedim(0, gather_dim)
    gathered_A = A.movedim(0, gather_dim)
    return (gathered_A, gathered_A_scale, output) if return_A else output


def _plain_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """Plain TP: matmul + reduce_scatter, no pipelining."""
    res = funcol.reduce_scatter_tensor(A @ B, reduce_op, scatter_dim, group_name)
    res = funcol.wait_tensor(res)
    return res


def _plain_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    recipe_a: ScalingType | str | None = None,
    recipe_b: ScalingType | str | None = None,
) -> torch.Tensor:
    """Plain TP: scaled_mm + reduce_scatter, no pipelining."""
    A_2D = A.flatten(0, -2).contiguous()
    if _is_block_wise(recipe_a):
        A_scale = A_scale.contiguous()
    elif A_scale.numel() > 1:
        if A_scale.shape[:-1] != A.shape[:-1]:
            raise ValueError(
                "For row-wise scaling, the leading dims of A_scale "
                "must match the leading dims of A "
                f"(A shape: {A.shape}, A_scale shape: {A_scale.shape})"
            )
        A_scale = A_scale.flatten(0, -2).contiguous()
    elif A_scale.numel() != 1:
        raise ValueError(f"Invalid A_scale shape (A shape: {A.shape}, A_scale shape: {A_scale.shape})")

    C = _scaled_mm(
        A_2D,
        B,
        A_scale,
        B_scale,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
        recipe_a,
        recipe_b,
    )
    C = C.view(*output_shape[:-1], B.shape[1])

    res = funcol.reduce_scatter_tensor(C, reduce_op, orig_scatter_dim, group_name)
    res = funcol.wait_tensor(res)
    return res


# ============================================================================
# Python pipelined impl (ported from PyTorch XPU path)
# Uses functional collectives for the pipelined decomposition.
# ============================================================================

# --------------------------------------------------------------------------
# Symmetric-memory workspace helpers (ported from torch.distributed._symmetric_memory)
# --------------------------------------------------------------------------

_backend_streams: dict[int, torch.Stream] = {}


def _get_backend_stream(priority: int = 0) -> torch.Stream:
    if priority not in _backend_streams:
        _backend_streams[priority] = torch.Stream(priority=priority)
    return _backend_streams[priority]


_group_name_to_workspace_tensor: dict[str, torch.Tensor | None] = {}


def get_symm_mem_workspace(
    group_name: c10d.GroupName,
    min_size: int,
) -> _SymmetricMemory:
    tensor = _group_name_to_workspace_tensor.get(group_name)
    size = tensor.numel() * tensor.element_size() if tensor is not None else 0
    if tensor is None or size < min_size:
        if torch.xpu.is_available() and torch.xpu.is_current_stream_capturing():
            curr_size = 0 if tensor is None else tensor.numel() * tensor.element_size()
            raise RuntimeError(
                f"get_symm_mem_workspace(): the requested size ({min_size} bytes) "
                "is greater than the size of the currently allocated workspace "
                f"({curr_size} bytes). It's currently not possible to expand the "
                "workspace size during graph capture. Please invoke "
                f'`get_symm_mem_workspace(group_name="{group_name}", '
                f'min_size="{min_size}")` before initiating the graph capture '
                "and try again."
            )
        tensor = _SymmetricMemory.empty_strided_p2p(
            (max(size, min_size),),
            [1],
            torch.uint8,
            torch.device(torch.accelerator.current_device_index()),
            group_name,
        )
        log_memory_allocation(_logger, "async_tp.symmetric_workspace", max(size, min_size))
        _group_name_to_workspace_tensor[group_name] = tensor
    return _SymmetricMemory.rendezvous(tensor)


def _pipelined_multi_all_gather_and_consume(
    shard: list[torch.Tensor],
    shard_consumer: Callable[[list[torch.Tensor], int], None],
    ag_out: list[torch.Tensor] | None,
    group_name: c10d.GroupName,
    ag_out_needed: bool = False,
    slice_consumer: Callable[[list[torch.Tensor], int, int, int], None] | None = None,
) -> None:
    """``slice_consumer(shards, rank, start, stop)`` optionally consumes row
    slices ``[start:stop)`` of a remote shard so the 2-rank case can overlap
    the remaining transfer with compute."""
    p2p_workspace_size_req = sum(x.numel() * x.element_size() for x in shard)
    ws = get_symm_mem_workspace(group_name, min_size=p2p_workspace_size_req)
    group_size = ws.world_size
    rank = ws.rank

    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    if ag_out_needed and ag_out is None:
        raise ValueError("ag_out is required when ag_out_needed is true")
    if ag_out is not None and len(shard) != len(ag_out):
        raise ValueError("shard and ag_out must have the same length")

    for x in shard:
        if not x.is_contiguous():
            raise AssertionError("_pipelined_multi_all_gather_and_consume: all tensors in `shard` must be contiguous")
    for x, y in zip(shard, ag_out or []):
        if not y.is_contiguous():
            raise AssertionError("_pipelined_multi_all_gather_and_consume: all tensors in `ag_out` must be contiguous")
        if x.shape[0] * group_size != y.shape[0]:
            raise AssertionError
        if x.shape[1:] != y.shape[1:]:
            raise AssertionError

    def copy_shard(dst: list[torch.Tensor], src: list[torch.Tensor]) -> None:
        for d, s in zip(dst, src):
            d.copy_(s)

    def get_p2p_bufs(remote_rank: int) -> list[torch.Tensor]:
        offset_bytes = 0
        bufs = []
        for x in shard:
            buf = ws.get_buffer(
                remote_rank,
                x.shape,
                x.dtype,
                storage_offset=offset_bytes // x.element_size(),
            )
            bufs.append(buf)
            offset_bytes += buf.numel() * buf.element_size()
        return bufs

    local_p2p_bufs = get_p2p_bufs(rank)

    # shards[i] => shard from rank i. When the gathered tensors are not
    # returned, keep only one scratch set per execution stream.
    shards: list[list[torch.Tensor]] | None = None
    scratch: list[list[torch.Tensor]] = []
    if ag_out is not None:
        shards = [[] for _ in range(group_size)]
        for x in ag_out:
            for i, y in enumerate(x.chunk(group_size)):
                shards[i].append(y)
    else:
        scratch = [[torch.empty_like(x) for x in shard] for _ in range(min(2, group_size - 1))]

    num_slices = (
        _num_pipeline_slices(
            shard[0].shape[0],
            group_size,
            sum(x[0].numel() * x.element_size() for x in shard),
            "ASYNC_TP_AG_SLICE_MB",
            0,
        )
        if slice_consumer is not None
        else 1
    )
    if num_slices > 1:
        assert slice_consumer is not None
        remote_rank = 1 - rank
        remote_p2p_bufs = get_p2p_bufs(remote_rank)
        dst_shards = shards[remote_rank] if shards is not None else scratch[0]
        # The backend stream publishes the local shard, then pulls the remote
        # slices in order. The current stream runs the local matmul first, then
        # consumes each slice once its copy (as enqueued so far) has finished.
        current_stream = torch.accelerator.current_stream()
        copy_shard(dst=local_p2p_bufs, src=shard)
        ws.barrier(channel=1)
        backend_stream.wait_stream(current_stream)
        shard_consumer(shard, rank)
        for start, stop in _slice_bounds(shard[0].shape[0], num_slices):
            with backend_stream:
                for d, src in zip(dst_shards, remote_p2p_bufs):
                    d[start:stop].copy_(src[start:stop])
            current_stream.wait_stream(backend_stream)
            slice_consumer([d[start:stop] for d in dst_shards], remote_rank, start, stop)
        if ag_out_needed:
            assert shards is not None
            with backend_stream:
                copy_shard(dst=shards[rank], src=shard)
        torch.accelerator.current_stream().wait_stream(backend_stream)
        ws.barrier(channel=0)
        return

    copy_shard(dst=local_p2p_bufs, src=shard)
    ws.barrier(channel=1)
    backend_stream.wait_stream(torch.accelerator.current_stream())

    # At this point all ranks have copied their local shard to their local
    # p2p buffer. Each rank can now copy and consume remote shards.
    shard_consumer(shard, rank)

    for step in range(1, group_size):
        if step % 2 == 0:
            stream = torch.accelerator.current_stream()
        else:
            stream = backend_stream
        remote_rank = (step + rank) % group_size
        remote_p2p_bufs = get_p2p_bufs(remote_rank)
        dst_shards = shards[remote_rank] if shards is not None else scratch[(step - 1) % len(scratch)]
        with stream:
            copy_shard(dst=dst_shards, src=remote_p2p_bufs)
            shard_consumer(dst_shards, remote_rank)

    if ag_out_needed:
        assert shards is not None
        stream = torch.accelerator.current_stream() if group_size % 2 == 0 else backend_stream
        with stream:
            copy_shard(dst=shards[rank], src=shard)

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)


def _pipelined_all_gather_and_consume(
    shard: torch.Tensor,
    shard_consumer: Callable[[torch.Tensor, int], None],
    ag_out: torch.Tensor | None,
    group_name: c10d.GroupName,
    ag_out_needed: bool = False,
    slice_consumer: Callable[[torch.Tensor, int, int, int], None] | None = None,
) -> None:
    def adapter(shard_list: list[torch.Tensor], rank: int) -> None:
        shard_consumer(shard_list[0], rank)

    def slice_adapter(shard_list: list[torch.Tensor], rank: int, start: int, stop: int) -> None:
        assert slice_consumer is not None
        slice_consumer(shard_list[0], rank, start, stop)

    _pipelined_multi_all_gather_and_consume(
        [shard],
        adapter,
        [ag_out] if ag_out is not None else None,
        group_name,
        ag_out_needed,
        slice_adapter if slice_consumer is not None else None,
    )


def _pipelined_all_gather_and_consume_last_dim(
    shard: torch.Tensor,
    shard_consumer: Callable[[torch.Tensor, int], None],
    ag_out: torch.Tensor | None,
    group_name: c10d.GroupName,
    ag_out_needed: bool = False,
) -> None:
    p2p_workspace_size_req = shard.numel() * shard.element_size()
    ws = get_symm_mem_workspace(group_name, min_size=p2p_workspace_size_req)
    group_size = ws.world_size
    rank = ws.rank

    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    def get_p2p_buf(remote_rank: int) -> torch.Tensor:
        return ws.get_buffer(remote_rank, shard.shape, shard.dtype)

    local_p2p_buf = get_p2p_buf(rank)
    if ag_out_needed and ag_out is None:
        raise ValueError("ag_out is required when ag_out_needed is true")
    shards = ag_out.chunk(group_size) if ag_out is not None else None
    scratch = [torch.empty_like(shard) for _ in range(min(2, group_size - 1))] if shards is None else []

    local_p2p_buf.copy_(shard)
    ws.barrier(channel=1)
    backend_stream.wait_stream(torch.accelerator.current_stream())

    # At this point all ranks have copied their local shard to their local
    # p2p buffer. Each rank can now copy and consume remote shards.
    shard_consumer(shard, rank)

    for step in range(1, group_size):
        if step % 2 == 0:
            stream = torch.accelerator.current_stream()
        else:
            stream = backend_stream
        remote_rank = (step + rank) % group_size
        remote_p2p_buf = get_p2p_buf(remote_rank)
        dst_shard = shards[remote_rank] if shards is not None else scratch[(step - 1) % len(scratch)]
        with stream:
            dst_shard.copy_(remote_p2p_buf)
            shard_consumer(dst_shard, remote_rank)

    if ag_out_needed:
        assert shards is not None
        stream = torch.accelerator.current_stream() if group_size % 2 == 0 else backend_stream
        with stream:
            shards[rank].copy_(shard)

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)


def _cross_upi_ring_all_gather_and_consume(
    shard: torch.Tensor,
    shard_consumer: Callable[[torch.Tensor, int], None],
    group_name: c10d.GroupName,
) -> None:
    bytes_per_hop = shard.numel() * shard.element_size()
    p2p_workspace_size_req = bytes_per_hop * c10d._get_group_size_by_name(group_name)
    ws = get_symm_mem_workspace(group_name, min_size=p2p_workspace_size_req)
    group_size = ws.world_size
    rank = ws.rank

    if not shard.is_contiguous():
        raise AssertionError("_cross_upi_ring_all_gather_and_consume: `shard` must be contiguous")

    def get_p2p_buf(remote_rank: int, slot: int) -> torch.Tensor:
        return ws.get_buffer(
            remote_rank,
            shard.shape,
            shard.dtype,
            storage_offset=(slot * bytes_per_hop) // shard.element_size(),
        )

    local_p2p_buf = get_p2p_buf(rank, slot=rank)

    local_p2p_buf.copy_(shard)
    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    shard_consumer(shard, rank)
    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size
    recv_events: list[torch.Event | None] = [None] * group_size
    pull = env.async_tp_ring_mode() == "pull"
    # pull: consumer of step k-1, deferred until step k's wait_signal is enqueued.
    pending: tuple[torch.Stream, torch.Tensor, int] | None = None
    for step in range(1, group_size):
        if step % 2 == 0:
            stream = torch.accelerator.current_stream()
        else:
            stream = backend_stream

        send_slot = (rank - step + 1) % group_size
        recv_slot = (rank - step) % group_size

        local_dst_buf = get_p2p_buf(rank, slot=recv_slot)

        with stream:
            if pull:
                remote_src_buf = get_p2p_buf(pre_rank, slot=recv_slot)
                if step > 1:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                gemm_ready = stream.record_event()
                local_dst_buf.copy_(remote_src_buf)
                if step < group_size - 1:
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
            else:
                local_src_buf = get_p2p_buf(rank, slot=send_slot)
                remote_dst_buf = get_p2p_buf(next_rank, slot=send_slot)
                if recv_events[step - 1] is not None:
                    stream.wait_event(recv_events[step - 1])
                remote_dst_buf.copy_(local_src_buf)
                ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                ws.wait_signal(src_rank=pre_rank, channel=step, timeout_ms=10_000)
                ev = torch.Event()
                ev.record()
                recv_events[step] = ev
                shard_consumer(local_dst_buf, recv_slot)

        if pull:
            # A spinning wait_signal co-running with a GEMM is starved until the
            # GEMM ends, and the copy queued behind it then runs alone. Holding
            # the previous step's GEMM until this step's wait_signal is done
            # lets this step's copy overlap that GEMM instead.
            if pending is not None:
                prev_stream, prev_buf, prev_slot = pending
                with prev_stream:
                    prev_stream.wait_event(gemm_ready)
                    shard_consumer(prev_buf, prev_slot)
            pending = (stream, local_dst_buf, recv_slot)

    if pending is not None:
        prev_stream, prev_buf, prev_slot = pending
        with prev_stream:
            shard_consumer(prev_buf, prev_slot)

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)  # barrier all ranks to ensure all ranks have completed the operation before proceeding


def _cross_upi_ring_multi_all_gather_and_consume(
    shards: list[torch.Tensor],
    shard_consumer: Callable[[list[torch.Tensor], int], None],
    group_name: c10d.GroupName,
) -> None:
    if not shards:
        raise ValueError("_cross_upi_ring_multi_all_gather_and_consume: `shards` must not be empty")
    if any(not shard.is_contiguous() for shard in shards):
        raise AssertionError("_cross_upi_ring_multi_all_gather_and_consume: all shards must be contiguous")

    alignment = 16
    offsets = []
    slot_bytes = 0
    for shard in shards:
        slot_bytes = (slot_bytes + shard.element_size() - 1) // shard.element_size() * shard.element_size()
        offsets.append(slot_bytes)
        slot_bytes += shard.numel() * shard.element_size()
    slot_bytes = (slot_bytes + alignment - 1) // alignment * alignment

    group_size = c10d._get_group_size_by_name(group_name)
    ws = get_symm_mem_workspace(group_name, min_size=slot_bytes * group_size)
    rank = ws.rank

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

    local_p2p_bufs = get_p2p_bufs(rank, slot=rank)
    for dst, src in zip(local_p2p_bufs, shards):
        dst.copy_(src)
    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    shard_consumer(shards, rank)
    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size
    recv_events: list[torch.Event | None] = [None] * group_size
    pull = env.async_tp_ring_mode() == "pull"
    pending: tuple[torch.Stream, list[torch.Tensor], int] | None = None
    for step in range(1, group_size):
        stream = torch.accelerator.current_stream() if step % 2 == 0 else backend_stream
        send_slot = (rank - step + 1) % group_size
        recv_slot = (rank - step) % group_size
        local_src_bufs = get_p2p_bufs(rank, slot=send_slot)
        remote_dst_bufs = get_p2p_bufs(next_rank, slot=send_slot)
        local_dst_bufs = get_p2p_bufs(rank, slot=recv_slot)

        with stream:
            if pull:
                remote_src_bufs = get_p2p_bufs(pre_rank, slot=recv_slot)
                if step > 1:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                gemm_ready = stream.record_event()
                for dst, src in zip(local_dst_bufs, remote_src_bufs):
                    dst.copy_(src)
                if step < group_size - 1:
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
            else:
                if recv_events[step - 1] is not None:
                    stream.wait_event(recv_events[step - 1])
                for dst, src in zip(remote_dst_bufs, local_src_bufs):
                    dst.copy_(src)
                ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                ws.wait_signal(src_rank=pre_rank, channel=step, timeout_ms=10_000)
                ev = torch.Event()
                ev.record()
                recv_events[step] = ev
                shard_consumer(local_dst_bufs, recv_slot)

        if pull:
            # Same deferral as _cross_upi_ring_all_gather_and_consume.
            if pending is not None:
                prev_stream, prev_bufs, prev_slot = pending
                with prev_stream:
                    prev_stream.wait_event(gemm_ready)
                    shard_consumer(prev_bufs, prev_slot)
            pending = (stream, local_dst_bufs, recv_slot)

    if pending is not None:
        prev_stream, prev_bufs, prev_slot = pending
        with prev_stream:
            shard_consumer(prev_bufs, prev_slot)

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)


def _cross_upi_ring_pipelined_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    out_dtype: torch.dtype,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if A_shard.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if gather_dim < 0 or gather_dim >= A_shard.dim():
        raise ValueError("Invalid gather_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    if gather_dim == A_shard.ndim - 1:
        B_shard = B.chunk(group_size)
        leading_dims = list(A_shard.shape[:-1])
        A_shard_flat = A_shard.flatten(0, -2)

        def unflatten_last_dim(t: torch.Tensor) -> torch.Tensor:
            return t.view(*leading_dims, -1)

        out = torch.empty(
            (A_shard_flat.shape[0], B.shape[1]),
            dtype=out_dtype,
            device=A_shard.device,
        )
        gathered_shards = None
        if return_A:
            A_flat_out = A_shard_flat.new_empty(
                A_shard_flat.shape[0] * group_size,
                A_shard_flat.shape[1],
            )
            gathered_shards = A_flat_out.chunk(group_size)
        event = torch.Event()
        first = True

        def last_dim_consumer(shard: torch.Tensor, rank: int) -> None:
            nonlocal first
            if gathered_shards is not None:
                gathered_shards[rank].copy_(shard)
            event.wait()
            if first:
                torch.ops.aten.mm.out(shard, B_shard[rank], out=out)
            else:
                out.addmm_(shard, B_shard[rank])
            event.record()
            first = False

        _cross_upi_ring_all_gather_and_consume(
            A_shard_flat,
            last_dim_consumer,
            group_name,
        )
        output = unflatten_last_dim(out)
        if not return_A:
            return output
        if gathered_shards is None:
            raise AssertionError
        gathered_A = torch.cat(gathered_shards, dim=-1)
        return unflatten_last_dim(gathered_A), output

    A_shard_flat = A_shard.movedim(gather_dim, 0)
    leading_dims = [group_size] + list(A_shard_flat.shape[:-1])
    A_shard_flat = A_shard_flat.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    total_m = A_shard_flat.shape[0] * group_size
    output = A_shard_flat.new_empty(total_m, B.shape[1], dtype=out_dtype)
    output_shard = output.chunk(group_size)
    A_flat = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1]) if return_A else None
    gathered_shards = A_flat.chunk(group_size) if A_flat is not None else None

    def default_consumer(shard: torch.Tensor, rank: int) -> None:
        if gathered_shards is not None:
            gathered_shards[rank].copy_(shard)
        torch.mm(shard, B, out_dtype=out_dtype, out=output_shard[rank])

    _cross_upi_ring_all_gather_and_consume(
        A_shard_flat,
        default_consumer,
        group_name,
    )
    output = unflatten(output)
    if A_flat is None:
        return output
    return unflatten(A_flat), output


class _ScaleMode(Enum):
    UNSCALED = "unscaled"
    TENSOR_WISE = "tensor-wise"
    ROW_WISE_SHARDED = "row-wise-sharded"
    ROW_WISE_REPLICATED = "row-wise-replicated"
    BLOCK_WISE_SHARDED = "block-wise-sharded"
    BLOCK_WISE_REPLICATED = "block-wise-replicated"

    @property
    def is_sharded(self) -> bool:
        """Scale is per-row/per-block and pre-sharded along the gather dim."""
        return self in (_ScaleMode.ROW_WISE_SHARDED, _ScaleMode.BLOCK_WISE_SHARDED)

    @property
    def is_replicated(self) -> bool:
        """Scale is per-row/per-block but replicated (already full-length)."""
        return self in (_ScaleMode.ROW_WISE_REPLICATED, _ScaleMode.BLOCK_WISE_REPLICATED)


class ScalingType(str, Enum):
    TensorWise = "TensorWise"  # FP32 scales
    RowWise = "RowWise"  # FP32 scales
    BlockWise1x16 = "BlockWise1x16"  # FP8 E4M3FN scales
    BlockWise1x32 = "BlockWise1x32"  # FP8 E8M0FNU scales
    BlockWise1x128 = "BlockWise1x128"  # FP32 scales
    BlockWise128x128 = "BlockWise128x128"  # FP32 scales


_SCALING_RECIPE_IDS = {
    ScalingType.TensorWise: 0,
    ScalingType.RowWise: 1,
    ScalingType.BlockWise1x16: 2,
    ScalingType.BlockWise1x32: 3,
    ScalingType.BlockWise1x128: 4,
    ScalingType.BlockWise128x128: 5,
}


def _normalize_scaling_type(recipe: ScalingType | str, name: str) -> ScalingType:
    try:
        return ScalingType(recipe)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a ScalingType, got: {recipe!r}") from exc


def _is_block_wise(recipe: ScalingType | None) -> bool:
    """True when ``recipe`` is one of the block-wise FP8 recipes.

    ``None`` and the two scalar/per-row recipes (``TensorWise``/``RowWise``)
    return False -- they follow the legacy row-wise pipelining path.
    """
    return recipe is not None and recipe not in (ScalingType.TensorWise, ScalingType.RowWise)


def _chunk_16b_aligned(t: torch.Tensor, n: int) -> list[torch.Tensor]:
    """Chunk ``t`` into ``n`` pieces along dim 0 and clone any chunk whose
    underlying storage is not 16-byte aligned (required by scaled_mm)."""
    return [c if c.data_ptr() % 16 == 0 else c.clone() for c in t.chunk(n)]


def _a_scale_shards_for_scaled_mm(
    A: torch.Tensor,
    A_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    group_size: int,
    scatter_dim: int,
) -> list[torch.Tensor]:
    """Slice ``A_scale`` into per-block shards to feed pipelined scaled_mm ranks.

    * tensor-wise: the same scalar is reused for every block.
    * block-wise:  ``A_scale`` is already block-aligned; just chunk along dim 0.
    * row-wise:    reorder ``A_scale`` so its scatter dim is dim 0, then chunk.
    """
    if A_scale is None:
        raise ValueError("A_scale cannot be none for scaled_mm")
    if A_scale.numel() == 1:
        return [A_scale] * group_size
    if _is_block_wise(recipe_a):
        return _chunk_16b_aligned(A_scale.contiguous(), group_size)
    # row-wise
    if recipe_a not in (None, ScalingType.RowWise):
        raise ValueError("A_scale cannot be none for scaled_mm")
    if A_scale.shape[:-1] != A.shape[:-1]:
        raise ValueError(
            "For row-wise scaling, the leading dims of A_scale "
            "must match the leading dims of A "
            f"(A shape: {A.shape}, A_scale shape: {A_scale.shape})"
        )
    return _chunk_16b_aligned(A_scale.movedim(scatter_dim, 0).contiguous().flatten(0, -2), group_size)


def _scaled_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None,
    scale_result: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(
            (A.shape[0], B.shape[1]),
            dtype=out_dtype or B.dtype,
            device=A.device,
        )

    if recipe_a is None and recipe_b is None:
        torch.ops.aten._scaled_mm.out(
            A,
            B,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
            scale_result=scale_result,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
            out=out,
        )
        return out
    if recipe_a is None or recipe_b is None:
        raise ValueError("recipe_a and recipe_b must either both be provided or both be omitted")

    if scale_result is not None:
        raise ValueError("result_scale is not supported by scaled_mm_v2")
    torch.ops.aten._scaled_mm_v2.out(
        A,
        B,
        [scale_a],
        [_SCALING_RECIPE_IDS[recipe_a]],
        [],
        [scale_b],
        [_SCALING_RECIPE_IDS[recipe_b]],
        [],
        bias,
        out_dtype,
        [],
        use_fast_accum,
        out=out,
    )
    return out


def _check_and_verify_fp8_all_gather_scale_mode(
    shard: torch.Tensor,
    B: torch.Tensor,
    scale: torch.Tensor | None,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | str | None,
    recipe_b: ScalingType | str | None,
    gather_dim: int,
    group_size: int,
) -> _ScaleMode:
    if scale is None:
        return _ScaleMode.UNSCALED

    full_shape = list(shard.shape)
    full_shape[gather_dim] *= group_size

    def _row_wise_mode() -> _ScaleMode:
        # Row-wise: scale has the same leading dims as A and a single trailing 1.
        if scale.shape[-1] != 1:
            raise ValueError(f"Invalid row-wise scale shape (shard: {shard.shape}, scale: {scale.shape})")
        if scale.shape[:-1] == shard.shape[:-1]:
            return _ScaleMode.ROW_WISE_SHARDED
        if list(scale.shape[:-1]) == full_shape[:-1]:
            return _ScaleMode.ROW_WISE_REPLICATED
        raise ValueError(f"Invalid row-wise scale shape (shard: {shard.shape}, scale: {scale.shape})")

    # v2 API path: recipe fully determines the scaling mode; only shard-vs-replicate
    # still needs shape inspection.
    if recipe_a is not None:
        checked_recipe_a = _normalize_scaling_type(recipe_a, "recipe_a")
        if checked_recipe_a == ScalingType.TensorWise:
            if scale.numel() != 1:
                raise ValueError(f"tensor-wise scaling requires a scalar scale, got shape {scale.shape}")
            return _ScaleMode.TENSOR_WISE
        if checked_recipe_a == ScalingType.RowWise:
            return _row_wise_mode()
        # Block-wise (1x16 / 1x32 / 1x128 / 128x128).
        if gather_dim != 0:
            raise ValueError("Block-wise all-gather only supports gather_dim=0")
        block_scale_rows = shard.numel() // shard.shape[-1]
        local_scale_rows = (
            (block_scale_rows + 127) // 128 if checked_recipe_a == ScalingType.BlockWise128x128 else block_scale_rows
        )
        if scale.shape[0] == local_scale_rows:
            return _ScaleMode.BLOCK_WISE_SHARDED
        return _ScaleMode.BLOCK_WISE_REPLICATED

    # Legacy path (non-v2 API): no recipe supplied. Only plain FP8 with either
    # tensor-wise (scalar) or row-wise (per-row FP32) scales is supported;
    # decide between them from the scale shape.
    if scale.numel() == 1:
        return _ScaleMode.TENSOR_WISE
    return _row_wise_mode()


def _pipelined_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    out_dtype: torch.dtype,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Pipelined allgather + matmul decomposition (PyTorch-equivalent).

    Splits the all-gather into per-rank chunks and overlaps the matmul
    of completed chunks with communication of remaining chunks.
    """
    if A_shard.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if gather_dim < 0 or gather_dim >= A_shard.dim():
        raise ValueError("Invalid gather_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    if gather_dim == A_shard.ndim - 1:
        B_shard = B.chunk(group_size)
        leading_dims = list(A_shard.shape[:-1])
        A_shard_flat = A_shard.flatten(0, -2)

        def unflatten_last_dim(t: torch.Tensor) -> torch.Tensor:
            return t.view(*leading_dims, -1)

        A_flat_out = (
            A_shard_flat.new_empty(
                A_shard_flat.shape[0] * group_size,
                A_shard_flat.shape[1],
            )
            if return_A
            else None
        )
        out = torch.empty(
            (A_shard_flat.shape[0], B.shape[1]),
            dtype=out_dtype,
            device=A_shard.device,
        )
        event = torch.Event()
        first = True

        def last_dim_consumer(shard: torch.Tensor, rank: int) -> None:
            nonlocal first
            event.wait()
            if first:
                torch.ops.aten.mm.out(shard, B_shard[rank], out=out)
            else:
                out.addmm_(shard, B_shard[rank])
            event.record()
            first = False

        _pipelined_all_gather_and_consume_last_dim(
            A_shard_flat,
            last_dim_consumer,
            A_flat_out,
            group_name,
            return_A,
        )
        output = unflatten_last_dim(out)
        if not return_A:
            return output
        assert A_flat_out is not None
        gathered_A = torch.cat(A_flat_out.chunk(group_size), dim=-1)
        return unflatten_last_dim(gathered_A), output

    # Move the gather dim to the front and flatten into a 2D matrix. The
    # symmetric-memory helper guarantees the consumed shard is contiguous.
    A_shard_flat = A_shard.movedim(gather_dim, 0)
    leading_dims = [group_size] + list(A_shard_flat.shape[:-1])
    A_shard_flat = A_shard_flat.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    total_m = A_shard_flat.shape[0] * group_size
    A_flat = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1]) if return_A else None
    output = A_shard_flat.new_empty(total_m, B.shape[1], dtype=out_dtype)
    output_shard = output.chunk(group_size)

    def default_consumer(shard: torch.Tensor, rank: int) -> None:
        torch.mm(shard, B, out_dtype, out=output_shard[rank])

    def slice_consumer(shard: torch.Tensor, rank: int, start: int, stop: int) -> None:
        torch.mm(shard, B, out_dtype, out=output_shard[rank][start:stop])

    _pipelined_all_gather_and_consume(
        A_shard_flat,
        default_consumer,
        A_flat,
        group_name,
        return_A,
        slice_consumer,
    )
    output = unflatten(output)
    return (unflatten(A_flat), output) if return_A else output


def _pipelined_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pipelined allgather + scaled_mm decomposition (PyTorch-equivalent).
    """
    if A_shard.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if gather_dim < 0 or gather_dim >= A_shard.dim():
        raise ValueError("Invalid gather_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    scale_mode = _check_and_verify_fp8_all_gather_scale_mode(
        shard=A_shard,
        B=B,
        scale=A_scale,
        B_scale=B_scale,
        recipe_a=recipe_a,
        recipe_b=recipe_b,
        gather_dim=gather_dim,
        group_size=group_size,
    )

    if gather_dim == A_shard.ndim - 1 and scale_mode != _ScaleMode.TENSOR_WISE:
        return _plain_all_gather_scaled_matmul(
            A_shard,
            B,
            A_scale,
            B_scale,
            gather_dim,
            group_name,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            return_A=return_A,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )

    if gather_dim == A_shard.ndim - 1:
        B_shard = B.chunk(group_size)
        leading_dims = list(A_shard.shape[:-1])
        A_shard_flat = A_shard.flatten(0, -2)

        def unflatten_last_dim(t: torch.Tensor) -> torch.Tensor:
            return t.view(*leading_dims, -1)

        A_flat_out = (
            A_shard_flat.new_empty(
                A_shard_flat.shape[0] * group_size,
                A_shard_flat.shape[1],
            )
            if return_A
            else None
        )
        out = torch.empty(
            (A_shard_flat.shape[0], B.shape[1]),
            dtype=out_dtype or B.dtype,
            device=A_shard.device,
        )
        kwargs = {
            "scale_a": A_scale,
            "scale_b": B_scale,
            "bias": bias,
            "scale_result": result_scale,
            "out_dtype": out_dtype,
            "use_fast_accum": use_fast_accum,
            "recipe_a": recipe_a,
            "recipe_b": recipe_b,
        }
        event = torch.Event()
        first = True

        def last_dim_consumer(shard: torch.Tensor, rank: int) -> None:
            nonlocal first
            event.wait()
            if first:
                _scaled_mm(
                    shard,
                    B_shard[rank],
                    **kwargs,
                    out=out,
                )
            else:
                out.addmm_(shard, B_shard[rank])
            event.record()
            first = False

        _pipelined_all_gather_and_consume_last_dim(
            A_shard_flat,
            last_dim_consumer,
            A_flat_out,
            group_name,
            return_A,
        )
        output = unflatten_last_dim(out)
        if not return_A:
            return output
        assert A_flat_out is not None
        gathered_A = torch.cat(A_flat_out.chunk(group_size), dim=-1)
        return unflatten_last_dim(gathered_A), output

    A_shard_flat = A_shard.movedim(gather_dim, 0)
    leading_dims = [group_size] + list(A_shard_flat.shape[:-1])
    A_shard_flat = A_shard_flat.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    total_m = A_shard_flat.shape[0] * group_size
    A_flat = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1]) if return_A else None
    output = A_shard_flat.new_empty(
        total_m,
        B.shape[1],
        dtype=out_dtype or B.dtype,
    )
    output_shard = output.chunk(group_size)
    kwargs = {
        "scale_b": B_scale,
        "bias": bias,
        "scale_result": result_scale,
        "out_dtype": out_dtype,
        "use_fast_accum": use_fast_accum,
        "recipe_a": recipe_a,
        "recipe_b": recipe_b,
    }

    A_scale_flat: torch.Tensor | None = None
    scale_leading_dims: list[int] | None = None

    if scale_mode.is_sharded:
        A_scale_moved = A_scale.movedim(gather_dim, 0)
        scale_leading_dims = [group_size] + list(A_scale_moved.shape[:-1])
        A_scale_shard = A_scale_moved.flatten(0, -2)
        if return_A:
            A_scale_flat = A_scale_shard.new_empty(
                A_scale_shard.shape[0] * group_size,
                A_scale_shard.shape[1],
            )

        def row_wise_sharded_consumer(shard: list[torch.Tensor], rank: int) -> None:
            _scaled_mm(
                shard[0],
                B,
                scale_a=shard[1],
                **kwargs,
                out=output_shard[rank],
            )

        _pipelined_multi_all_gather_and_consume(
            [A_shard_flat, A_scale_shard],
            row_wise_sharded_consumer,
            [A_flat, A_scale_flat] if return_A else None,
            group_name,
            return_A,
        )
    elif scale_mode.is_replicated:
        A_scale_shards = A_scale.movedim(gather_dim, 0).flatten(0, -2).chunk(group_size)

        def row_wise_replicated_consumer(shard: torch.Tensor, rank: int) -> None:
            _scaled_mm(
                shard,
                B,
                scale_a=A_scale_shards[rank],
                **kwargs,
                out=output_shard[rank],
            )

        _pipelined_all_gather_and_consume(
            A_shard_flat,
            row_wise_replicated_consumer,
            A_flat,
            group_name,
            return_A,
        )
    else:
        # Only TENSOR_WISE reaches here: A_scale is non-optional so
        # _check_and_verify_fp8_all_gather_scale_mode cannot return UNSCALED.
        assert scale_mode == _ScaleMode.TENSOR_WISE
        kwargs["scale_a"] = A_scale

        def default_consumer(shard: torch.Tensor, rank: int) -> None:
            _scaled_mm(
                shard,
                B,
                **kwargs,
                out=output_shard[rank],
            )

        _pipelined_all_gather_and_consume(
            A_shard_flat,
            default_consumer,
            A_flat,
            group_name,
            return_A,
        )

    output = unflatten(output)
    if not return_A:
        return output
    if A_scale_flat is not None:
        gathered_A_scale = A_scale_flat.view(*scale_leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)
    else:
        # tensor-wise / replicated: original A_scale is already the full-length scale
        gathered_A_scale = A_scale
    return unflatten(A_flat), gathered_A_scale, output


def _cross_upi_ring_pipelined_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None,
    result_scale: torch.Tensor | None,
    out_dtype: torch.dtype | None,
    use_fast_accum: bool,
    *,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-UPI ring allgather + scaled_mm (push-based).

    Mirrors `_cross_upi_ring_pipelined_all_gather_matmul` but for FP8 scaled
    matmul. Row-wise sharded scales travel through the same push ring and use
    the same per-hop signal as A. Last-dim non-tensor-wise gathers still fall
    back to the standard pipelined path.
    """
    if A_shard.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if gather_dim < 0 or gather_dim >= A_shard.dim():
        raise ValueError("Invalid gather_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()
    scale_mode = _check_and_verify_fp8_all_gather_scale_mode(
        shard=A_shard,
        B=B,
        scale=A_scale,
        B_scale=B_scale,
        recipe_a=recipe_a,
        recipe_b=recipe_b,
        gather_dim=gather_dim,
        group_size=group_size,
    )

    if gather_dim == A_shard.ndim - 1 and scale_mode != _ScaleMode.TENSOR_WISE:
        return _pipelined_all_gather_scaled_matmul(
            A_shard,
            B,
            A_scale,
            B_scale,
            recipe_a,
            recipe_b,
            gather_dim,
            group_name,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            return_A=return_A,
        )

    if gather_dim == A_shard.ndim - 1:
        # tensor-wise, gather last (K) dim: accumulate per-shard partials.
        B_shard = B.chunk(group_size)
        leading_dims = list(A_shard.shape[:-1])
        A_shard_flat = A_shard.flatten(0, -2)

        def unflatten_last_dim(t: torch.Tensor) -> torch.Tensor:
            return t.view(*leading_dims, -1)

        out = torch.empty(
            (A_shard_flat.shape[0], B.shape[1]),
            dtype=out_dtype or B.dtype,
            device=A_shard.device,
        )
        gathered_shards = None
        if return_A:
            A_flat_out = A_shard_flat.new_empty(
                A_shard_flat.shape[0] * group_size,
                A_shard_flat.shape[1],
            )
            gathered_shards = A_flat_out.chunk(group_size)
        kwargs = {
            "scale_a": A_scale,
            "scale_b": B_scale,
            "bias": bias,
            "scale_result": result_scale,
            "out_dtype": out_dtype,
            "use_fast_accum": use_fast_accum,
            "recipe_a": recipe_a,
            "recipe_b": recipe_b,
        }
        event = torch.Event()
        first = True

        def last_dim_consumer(shard: torch.Tensor, rank: int) -> None:
            nonlocal first
            if gathered_shards is not None:
                gathered_shards[rank].copy_(shard)
            event.wait()
            if first:
                _scaled_mm(
                    shard,
                    B_shard[rank],
                    **kwargs,
                    out=out,
                )
            else:
                out.addmm_(shard, B_shard[rank])
            event.record()
            first = False

        _cross_upi_ring_all_gather_and_consume(
            A_shard_flat,
            last_dim_consumer,
            group_name,
        )
        output = unflatten_last_dim(out)
        if not return_A:
            return output
        if gathered_shards is None:
            raise AssertionError
        gathered_A = torch.cat(gathered_shards, dim=-1)
        return unflatten_last_dim(gathered_A), output

    A_shard_flat = A_shard.movedim(gather_dim, 0)
    leading_dims = [group_size] + list(A_shard_flat.shape[:-1])
    A_shard_flat = A_shard_flat.flatten(0, -2)

    def unflatten(t: torch.Tensor) -> torch.Tensor:
        return t.view(*leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)

    total_m = A_shard_flat.shape[0] * group_size
    output = A_shard_flat.new_empty(
        total_m,
        B.shape[1],
        dtype=out_dtype or B.dtype,
    )
    output_shard = output.chunk(group_size)
    A_flat = A_shard_flat.new_empty(total_m, A_shard_flat.shape[1]) if return_A else None
    gathered_shards = A_flat.chunk(group_size) if A_flat is not None else None
    A_scale_flat: torch.Tensor | None = None
    gathered_scale_shards: tuple[torch.Tensor, ...] | None = None
    scale_leading_dims: list[int] | None = None
    kwargs = {
        "scale_b": B_scale,
        "bias": bias,
        "scale_result": result_scale,
        "out_dtype": out_dtype,
        "use_fast_accum": use_fast_accum,
        "recipe_a": recipe_a,
        "recipe_b": recipe_b,
    }

    if scale_mode.is_sharded:
        A_scale_moved = A_scale.movedim(gather_dim, 0)
        scale_leading_dims = [group_size] + list(A_scale_moved.shape[:-1])
        A_scale_shard = A_scale_moved.flatten(0, -2).contiguous()
        if return_A:
            A_scale_flat = A_scale_shard.new_empty(
                A_scale_shard.shape[0] * group_size,
                A_scale_shard.shape[1],
            )
            gathered_scale_shards = A_scale_flat.chunk(group_size)

        def sharded_consumer(shards: list[torch.Tensor], rank: int) -> None:
            if gathered_shards is not None:
                gathered_shards[rank].copy_(shards[0])
                gathered_scale_shards[rank].copy_(shards[1])
            _scaled_mm(
                shards[0],
                B,
                scale_a=shards[1],
                **kwargs,
                out=output_shard[rank],
            )

        _cross_upi_ring_multi_all_gather_and_consume(
            [A_shard_flat, A_scale_shard],
            sharded_consumer,
            group_name,
        )
    elif scale_mode.is_replicated:
        A_scale_shards = A_scale.movedim(gather_dim, 0).flatten(0, -2).chunk(group_size)

        def replicated_consumer(shard: torch.Tensor, rank: int) -> None:
            if gathered_shards is not None:
                gathered_shards[rank].copy_(shard)
            _scaled_mm(
                shard,
                B,
                scale_a=A_scale_shards[rank],
                **kwargs,
                out=output_shard[rank],
            )

        _cross_upi_ring_all_gather_and_consume(
            A_shard_flat,
            replicated_consumer,
            group_name,
        )
    else:
        # Only TENSOR_WISE reaches here: A_scale is non-optional so
        # _check_and_verify_fp8_all_gather_scale_mode cannot return UNSCALED.
        assert scale_mode == _ScaleMode.TENSOR_WISE
        kwargs["scale_a"] = A_scale

        def consumer(shard: torch.Tensor, rank: int) -> None:
            if gathered_shards is not None:
                gathered_shards[rank].copy_(shard)
            _scaled_mm(
                shard,
                B,
                **kwargs,
                out=output_shard[rank],
            )

        _cross_upi_ring_all_gather_and_consume(
            A_shard_flat,
            consumer,
            group_name,
        )

    output = unflatten(output)
    if A_flat is None:
        return output
    if A_scale_flat is not None:
        gathered_A_scale = A_scale_flat.view(*scale_leading_dims, -1).flatten(0, 1).movedim(0, gather_dim)
    else:
        # tensor-wise / replicated: original A_scale is already full-length.
        gathered_A_scale = A_scale
    return unflatten(A_flat), gathered_A_scale, output


def _pipelined_produce_and_all2all(
    chunk_producer: Callable[[int, torch.Tensor], None],
    output: torch.Tensor,
    group_name: c10d.GroupName,
    out_chunk_dim: int = 0,
    slice_producer: Callable[[int, torch.Tensor, int, int], None] | None = None,
    reduce_out: torch.Tensor | None = None,
    reduce_scale: float | None = None,
) -> bool:
    """
    Perform the following logic with micro-pipelined computation and
    communication:

        chunks = [
            chunk_producer(dst_rank, chunks[dst_rank])
            for dst_rank in range(group_size):
        ]
        dist.all_to_all_single(output=output, input=torch.cat(chunks))

    ``slice_producer(dst_rank, out_rows, start, stop)`` optionally produces row
    slices of a chunk; with two ranks it lets the peer's partial be sent slice
    by slice while the remaining slices and the local chunk are computed.

    With two ranks and ``reduce_out``, each local slice is also added to the
    received peer slice into ``reduce_out`` (scaled by ``reduce_scale``) on the
    backend stream, overlapping the add with the next local GEMM slice.
    Returns True when ``reduce_out`` was filled.
    """
    out_chunks = output.chunk(c10d._get_group_size_by_name(group_name))
    p2p_workspace_size_req = out_chunks[0].numel() * out_chunks[0].element_size() * dist.get_world_size()
    symm_mem = get_symm_mem_workspace(group_name, min_size=p2p_workspace_size_req)
    group_size = symm_mem.world_size
    rank = symm_mem.rank

    symm_mem.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    def get_p2p_buf(rank: int, idx: int) -> torch.Tensor:
        offset = out_chunks[0].numel() * idx
        return symm_mem.get_buffer(rank, out_chunks[0].shape, out_chunks[0].dtype, offset)

    num_slices = (
        _num_pipeline_slices(
            out_chunks[0].shape[0],
            group_size,
            out_chunks[0][0].numel() * out_chunks[0].element_size(),
            "ASYNC_TP_RS_SLICE_MB",
            8,
        )
        if slice_producer is not None
        else 1
    )
    if num_slices > 1:
        assert slice_producer is not None
        peer = 1 - rank
        local_buf = get_p2p_buf(rank, peer)
        peer_buf = get_p2p_buf(peer, rank)
        current_stream = torch.accelerator.current_stream()
        # The current stream computes the peer's slices back to back; after each
        # one the backend stream sends it while the next slice and then the
        # local chunk keep the compute units busy.
        fuse_reduce = reduce_out is not None
        for start, stop in _slice_bounds(out_chunks[0].shape[0], num_slices):
            slice_producer(peer, local_buf[start:stop], start, stop)
            # Barrier and copy share one backend stream, so the compute stream never
            # blocks on the peer's handshake.
            backend_stream.wait_stream(current_stream)
            with backend_stream:
                symm_mem.barrier(channel=1)
                out_chunks[peer][start:stop].copy_(peer_buf[start:stop])
        # Tile the local chunk too: one large GEMM would occupy every compute
        # unit and starve the barrier/copy kernels queued on the backend stream.
        for start, stop in _slice_bounds(out_chunks[0].shape[0], num_slices):
            slice_producer(rank, out_chunks[rank][start:stop], start, stop)
            if fuse_reduce:
                # The peer's slice copies precede this on backend_stream; add this
                # local slice there so it overlaps the next local GEMM slice.
                backend_stream.wait_stream(current_stream)
                with backend_stream:
                    torch.add(out_chunks[rank][start:stop], out_chunks[peer][start:stop], out=reduce_out[start:stop])
                    if reduce_scale is not None:
                        reduce_out[start:stop].mul_(reduce_scale)
        current_stream.wait_stream(backend_stream)
        symm_mem.barrier(channel=0)
        return fuse_reduce

    for step in range(1, group_size):
        remote_rank = (rank - step) % group_size
        producer_rank = (rank + step) % group_size
        p2p_buf = get_p2p_buf(rank, producer_rank)
        remote_p2p_buf = get_p2p_buf(remote_rank, rank)
        if step % 2 == 0:
            stream = torch.xpu.current_stream()
        else:
            stream = backend_stream
        with stream:
            chunk_producer(producer_rank, p2p_buf)
            # Distinct from channel 0 (entry/exit barrier) and from other steps.
            symm_mem.barrier(channel=step + 1)
            out_chunks[remote_rank].copy_(remote_p2p_buf)
            # The local P2P buffer can only be overwritten by the next
            # chunk_producer after all peers have finished reading from it.
            # symm_mem.barrier(channel=step + 1)

    chunk_producer(rank, out_chunks[rank])
    torch.accelerator.current_stream().wait_stream(backend_stream)
    symm_mem.barrier(channel=0)
    return False


def _sum_partials(partials: torch.Tensor, dim: int) -> torch.Tensor:
    # XPU runs a 2-long torch.sum as a generic reduction ~5x slower than add.
    if partials.shape[dim] == 2:
        return torch.add(partials.select(dim, 0), partials.select(dim, 1))
    return torch.sum(partials, dim=dim)


def _pipelined_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """
    Pipelined matmul + reduce_scatter decomposition (PyTorch-equivalent).

    Splits A along scatter_dim, performs per-shard matmul, then uses
    functional collective reduce_scatter on the stacked partials.
    """
    if reduce_op == "sum":
        reduce_fn = partial(_sum_partials, dim=0)
    elif reduce_op == "avg":
        reduce_fn = partial(torch.mean, dim=0)
    else:
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")

    if A.dim() < 2:
        raise ValueError("A must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if scatter_dim < 0 or scatter_dim >= A.dim():
        raise ValueError("Invalid scatter_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    if scatter_dim == A.ndim - 1:
        B_shards = B.chunk(group_size, dim=B.ndim - 1)
        A_flat = A.flatten(0, -2)

        def chunk_producer(rank: int, out: torch.Tensor) -> None:
            torch.mm(A_flat, B_shards[rank], out=out)

        leading_dims = list(A.shape[:-1])
        stacked_partials = torch.empty(
            (A_flat.shape[0], B.shape[1]),
            dtype=A.dtype,
            device=A.device,
        )
        _pipelined_produce_and_all2all(
            chunk_producer,
            stacked_partials,
            group_name,
            out_chunk_dim=1,
        )
        stacked_partials_view = stacked_partials.reshape(*leading_dims, group_size, -1)
        return reduce_fn(stacked_partials_view, dim=-2)

    # Move the scatter_dim to the front and flatten the tensor into a 2D matrix.
    x = A.movedim(scatter_dim, 0)
    leading_dims = [group_size] + list(x.shape[:-1])
    leading_dims[1] //= group_size
    x = x.flatten(0, -2)
    A_shards = x.chunk(group_size)

    def chunk_producer(rank: int, out: torch.Tensor) -> None:
        torch.mm(A_shards[rank], B, out=out)

    def slice_producer(rank: int, out: torch.Tensor, start: int, stop: int) -> None:
        torch.mm(A_shards[rank][start:stop], B, out=out)

    stacked_partials = x.new_empty(x.shape[0], B.shape[1], dtype=A.dtype)
    fused_out = None
    if group_size == 2 and scatter_dim == 0:
        fused_out = x.new_empty(x.shape[0] // 2, B.shape[1], dtype=A.dtype)
    fused = _pipelined_produce_and_all2all(
        chunk_producer,
        stacked_partials,
        group_name,
        slice_producer=slice_producer,
        reduce_out=fused_out,
        reduce_scale=0.5 if reduce_op == "avg" else None,
    )
    if fused:
        return fused_out.view(*leading_dims[1:], -1)

    # Keep transpose + reduction fused into one contiguous reduction kernel.
    return reduce_fn(
        stacked_partials.view(*leading_dims, -1).movedim(1, scatter_dim + 1).movedim(0, scatter_dim),
        dim=scatter_dim,
    )


def _cross_upi_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """Cross-UPI reduce-scatter via a flat push or pull ring.

    Computes the local matmul, then runs a flat ring reduce-scatter over the
    leading dim. The push mode writes each running partial sum to the next
    rank; the pull mode publishes it locally so the next rank reads it.
    Successive GEMMs overlap ring work; each copy publishes a peer signal on
    its own stream, and the receiving stream waits for that signal.
    Falls back to the plain collective decomposition for last-dim scatter or
    non-2D inputs.
    """
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")
    if A.dim() < 2:
        raise ValueError("A must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if scatter_dim < 0 or scatter_dim >= A.dim():
        raise ValueError("Invalid scatter_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    # The flat ring handles 2D inputs scattered over the leading dim; anything
    # else falls back to the plain collective decomposition.
    if A.dim() != 2 or scatter_dim != 0 or A.shape[0] % group_size != 0:
        return _plain_matmul_reduce_scatter(A, B, reduce_op, scatter_dim, group_name)

    rows_per_block = A.shape[0] // group_size
    ncols = B.shape[1]
    # A_blocks[b] @ B is this rank's contribution to output block b.
    A_blocks = A.view(group_size, rows_per_block, A.shape[1])

    out_dtype = torch.promote_types(A.dtype, B.dtype)
    block_numel = rows_per_block * ncols
    elem_size = torch.empty((), dtype=out_dtype).element_size()
    ws = get_symm_mem_workspace(group_name, min_size=group_size * block_numel * elem_size)
    rank = ws.rank

    def get_p2p_buffer(remote_rank: int, block: int) -> torch.Tensor:
        return ws.get_buffer(
            remote_rank,
            (rows_per_block, ncols),
            out_dtype,
            storage_offset=block * block_numel,
        )

    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size

    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    # Two ranks: slice the peer's block so its push overlaps the remaining
    # slices and the local block's GEMM (see _num_pipeline_slices).
    num_slices = (
        _num_pipeline_slices(rows_per_block, group_size, ncols * elem_size, "ASYNC_TP_RS_SLICE_MB", 8)
        if env.async_tp_ring_mode() == "push"
        else 1
    )
    if num_slices > 1:
        peer = next_rank
        bounds = _slice_bounds(rows_per_block, num_slices)
        current_stream = torch.accelerator.current_stream()
        peer_part = torch.empty((rows_per_block, ncols), dtype=out_dtype, device=A.device)
        peer_dst = get_p2p_buffer(peer, peer)
        for start, stop in bounds:
            torch.mm(A_blocks[peer][start:stop], B, out=peer_part[start:stop])
            backend_stream.wait_stream(current_stream)
            with backend_stream:
                peer_dst[start:stop].copy_(peer_part[start:stop])
        # The slice copies run in order on backend_stream, so one signal after
        # the last copy covers all of them.
        with backend_stream:
            ws.put_signal(dst_rank=peer, channel=1, timeout_ms=10_000)
            signal_sent = backend_stream.record_event()
        out = torch.mm(A_blocks[rank], B)
        # A spinning wait_signal that starts before this rank's put_signal can
        # block that put on the device and deadlock both ranks.
        current_stream.wait_event(signal_sent)
        ws.wait_signal(src_rank=peer, channel=1, timeout_ms=10_000)
        out.add_(get_p2p_buffer(rank, rank))
        current_stream.wait_stream(backend_stream)
        ws.barrier(channel=0)
        if reduce_op == "avg":
            out = out / group_size
        return out

    out = None
    prev_step_done = None
    gemm_ready = None
    for step in range(1, group_size + 1):
        if step % 2 == 0:
            # Not torch.xpu.current_stream(): its record_event() returns a
            # torch.xpu.Event, which backend_stream (a torch.Stream) silently
            # ignores in wait_event().
            stream = torch.accelerator.current_stream()
        else:
            stream = backend_stream
        with stream:
            block = (rank - step) % group_size
            # Hold this GEMM until the previous step's signal wait and add are
            # done: co-running with a GEMM stretches them to the GEMM's end,
            # delaying the copy queued behind them. The copy then overlaps
            # this GEMM instead.
            if gemm_ready is not None:
                stream.wait_event(gemm_ready)
            local = torch.mm(A_blocks[block], B)
            # The previous step's put_signal ran on the other stream; without
            # this ordering this step's spinning wait_signal can start first,
            # block that put on the device, and deadlock the ring.
            if prev_step_done is not None:
                stream.wait_event(prev_step_done)
            if env.async_tp_ring_mode() == "pull":
                if group_size == 1:
                    out = local
                elif step == 1:
                    gemm_ready = stream.record_event()
                    get_p2p_buffer(rank, block).copy_(local)
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                else:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                    gemm_ready = stream.record_event()
                    incoming = get_p2p_buffer(rank, block)
                    incoming.copy_(get_p2p_buffer(pre_rank, block))
                    if step < group_size:
                        incoming.add_(local)
                        ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                    else:
                        out = local + incoming
            else:
                if step == 1:
                    gemm_ready = stream.record_event()
                    get_p2p_buffer(next_rank, block).copy_(local)
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                else:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                    incoming = get_p2p_buffer(rank, block)
                    if step < group_size:
                        local.add_(incoming)
                        gemm_ready = stream.record_event()
                        get_p2p_buffer(next_rank, block).copy_(local)
                        ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                    else:
                        out = local + incoming
        prev_step_done = stream.record_event()

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)

    if reduce_op == "avg":
        out = out / group_size
    return out


def _cross_upi_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Cross-UPI scaled reduce-scatter via a flat push or pull ring.

    FP8 counterpart of `_cross_upi_matmul_reduce_scatter`: computes the local
    `_scaled_mm` per output block, then runs a flat ring reduce-scatter over the
    leading dim. The push mode writes each running partial sum to the next
    rank; the pull mode publishes it locally so the next rank reads it.
    Successive GEMMs overlap ring work; each copy publishes a peer signal on
    its own stream, and the receiving stream waits for that signal.
    Falls back to the plain scaled decomposition for last-dim scatter,
    non-2D inputs, or shapes not divisible by the group size.
    """
    if reduce_op not in ("sum", "avg"):
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")
    if A.dim() < 2:
        raise ValueError("A must be a matrix")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")
    if scatter_dim_after_maybe_reshape < 0 or scatter_dim_after_maybe_reshape >= A.dim():
        raise ValueError("Invalid scatter_dim")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    # The flat ring handles 2D inputs scattered over the leading dim; anything
    # else falls back to the plain scaled collective decomposition.
    if A.dim() != 2 or scatter_dim_after_maybe_reshape != 0 or orig_scatter_dim != 0 or A.shape[0] % group_size != 0:
        return _plain_scaled_matmul_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            reduce_op,
            orig_scatter_dim,
            scatter_dim_after_maybe_reshape,
            group_name,
            output_shape,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )

    rows_per_block = A.shape[0] // group_size
    ncols = B.shape[1]
    A_blocks = A.view(group_size, rows_per_block, A.shape[1])

    # Per-block A_scale shards (tensor-wise: shared; row/block-wise: sliced per block).
    # This path is only reached when scatter_dim_after_maybe_reshape == 0.
    A_scale_blocks = _a_scale_shards_for_scaled_mm(A, A_scale, recipe_a, group_size, 0)

    acc_dtype = out_dtype or torch.bfloat16

    def scaled_block(block: int) -> torch.Tensor:
        C = _scaled_mm(
            A_blocks[block].contiguous(),
            B,
            A_scale_blocks[block],
            B_scale,
            bias,
            result_scale,
            acc_dtype,
            use_fast_accum,
            recipe_a,
            recipe_b,
        )
        return C

    block_numel = rows_per_block * ncols
    elem_size = torch.empty((), dtype=acc_dtype).element_size()
    ws = get_symm_mem_workspace(group_name, min_size=group_size * block_numel * elem_size)
    rank = ws.rank

    def get_p2p_buffer(remote_rank: int, block: int) -> torch.Tensor:
        return ws.get_buffer(
            remote_rank,
            (rows_per_block, ncols),
            acc_dtype,
            storage_offset=block * block_numel,
        )

    pre_rank = (rank - 1) % group_size
    next_rank = (rank + 1) % group_size

    ws.barrier(channel=0)
    backend_stream = _get_backend_stream()
    backend_stream.wait_stream(torch.accelerator.current_stream())

    out = None
    prev_step_done = None
    gemm_ready = None
    for step in range(1, group_size + 1):
        if step % 2 == 0:
            # Not torch.xpu.current_stream(): its record_event() returns a
            # torch.xpu.Event, which backend_stream (a torch.Stream) silently
            # ignores in wait_event().
            stream = torch.accelerator.current_stream()
        else:
            stream = backend_stream
        with stream:
            block = (rank - step) % group_size
            # Hold this GEMM until the previous step's signal wait and add are
            # done: co-running with a GEMM stretches them to the GEMM's end,
            # delaying the copy queued behind them. The copy then overlaps
            # this GEMM instead.
            if gemm_ready is not None:
                stream.wait_event(gemm_ready)
            local = scaled_block(block)
            # The previous step's put_signal ran on the other stream; without
            # this ordering this step's spinning wait_signal can start first,
            # block that put on the device, and deadlock the ring.
            if prev_step_done is not None:
                stream.wait_event(prev_step_done)
            if env.async_tp_ring_mode() == "pull":
                if group_size == 1:
                    out = local
                elif step == 1:
                    gemm_ready = stream.record_event()
                    get_p2p_buffer(rank, block).copy_(local)
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                else:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                    gemm_ready = stream.record_event()
                    incoming = get_p2p_buffer(rank, block)
                    incoming.copy_(get_p2p_buffer(pre_rank, block))
                    if step < group_size:
                        incoming.add_(local)
                        ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                    else:
                        out = local + incoming
            else:
                if step == 1:
                    gemm_ready = stream.record_event()
                    get_p2p_buffer(next_rank, block).copy_(local)
                    ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                else:
                    ws.wait_signal(src_rank=pre_rank, channel=step - 1, timeout_ms=10_000)
                    incoming = get_p2p_buffer(rank, block)
                    if step < group_size:
                        local.add_(incoming)
                        gemm_ready = stream.record_event()
                        get_p2p_buffer(next_rank, block).copy_(local)
                        ws.put_signal(dst_rank=next_rank, channel=step, timeout_ms=10_000)
                    else:
                        out = local + incoming
        prev_step_done = stream.record_event()

    torch.accelerator.current_stream().wait_stream(backend_stream)
    ws.barrier(channel=0)

    if reduce_op == "avg":
        out = out / group_size

    output_shape = list(output_shape)
    output_shape[orig_scatter_dim] //= group_size
    return out.view(*output_shape[:-1], ncols)


def _pipelined_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """
    Pipelined scaled_mm + reduce_scatter decomposition (PyTorch-equivalent).
    """
    if reduce_op == "sum":
        reduce_fn = partial(_sum_partials, dim=0)
    elif reduce_op == "avg":
        reduce_fn = partial(torch.mean, dim=0)
    else:
        raise ValueError(f"reduce_op must be 'sum' or 'avg', got: {reduce_op}")

    if A.dim() < 2:
        raise ValueError("A_shard must be a matrix")
    if scatter_dim_after_maybe_reshape < 0 or scatter_dim_after_maybe_reshape >= A.dim():
        raise ValueError("Invalid scatter dim for 2D tensor input to scaled_mm")
    if orig_scatter_dim < 0 or orig_scatter_dim >= len(output_shape):
        raise ValueError("Invalid scatter dim for 3D+ output tensor")
    if B.dim() != 2:
        raise ValueError("B must be a matrix")

    group = c10d._resolve_process_group(group_name)
    group_size = group.size()

    A_with_scatter_dim_0 = A.movedim(scatter_dim_after_maybe_reshape, 0)
    A_2D_with_scatter_dim_0 = A_with_scatter_dim_0.flatten(0, -2)
    A_shards = A_2D_with_scatter_dim_0.chunk(group_size)

    A_scale_shards = _a_scale_shards_for_scaled_mm(A, A_scale, recipe_a, group_size, scatter_dim_after_maybe_reshape)

    def chunk_producer(rank: int, out: torch.Tensor) -> None:
        _scaled_mm(
            A_shards[rank],
            B,
            scale_a=A_scale_shards[rank],
            scale_b=B_scale,
            bias=bias,
            scale_result=result_scale,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
            out=out,
        )

    stacked_partials = A_with_scatter_dim_0.new_empty(
        A_2D_with_scatter_dim_0.shape[0],
        B.shape[1],
        dtype=out_dtype or A.dtype,
    )
    _pipelined_produce_and_all2all(
        chunk_producer,
        stacked_partials,
        group_name,
    )

    stacked_partials_3D_leading_dims = [group_size] + list(A_with_scatter_dim_0.shape[:-1])
    stacked_partial_scatter_dim = orig_scatter_dim if orig_scatter_dim > 0 else 1
    stacked_partials_3D_leading_dims[stacked_partial_scatter_dim] //= group_size
    reduced_out = reduce_fn(
        stacked_partials.view(*stacked_partials_3D_leading_dims, -1).movedim(1, scatter_dim_after_maybe_reshape + 1),
        dim=0,
    )

    output_shape = list(output_shape)
    output_shape[orig_scatter_dim] //= group_size
    return reduced_out.view(*output_shape)


# ============================================================================
# Public API
# ============================================================================


def fused_all_gather_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    return_A: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Perform the following logic with micro-pipelined computation and
    communication:

        all_gather(A_shard, gather_dim, group_name) @ B

    Optimal stride order for A_shard — if A_shard.movedim(gather_dim, 0) is
    contiguous, no extra copy is required for input layout transformation.

    When ``return_A`` is true and ``gather_dim`` is 0, return
    ``(gathered_A, output)``. Other gather dimensions do not support returning
    A. The default keeps the original API behavior and returns only ``output``.
    When ``out_dtype`` is provided, the matmul output uses that dtype.
    """
    out_dtype = B.dtype if out_dtype is None else out_dtype

    if return_A and gather_dim != 0:
        raise ValueError("return_A=True is only supported when gather_dim=0")

    # 1. Fallback check: use plain TP if tensor too small for async benefit
    if _should_fallback_along(A_shard, gather_dim):
        _warn_async_tp_fallback()
        _log_async_tp_path(
            "all_gather_matmul",
            "plain_fallback",
            A_shard=A_shard,
            B=B,
            gather_dim=gather_dim,
        )
        return _plain_all_gather_matmul(
            A_shard,
            B,
            gather_dim,
            group_name,
            return_A=return_A,
            out_dtype=out_dtype,
        )

    # 2. Topology-aware ring with per-edge NIC/PCIe transport (opt-in).
    if _enable_cross_nic_fused_ag(group_name):
        if gather_dim == A_shard.ndim - 1:
            raise ValueError("cross-NIC fused_all_gather_matmul does not support gathering the last dimension")
        group_size = c10d._get_group_size_by_name(group_name)
        shard_m = A_shard.numel() // A_shard.shape[-1]
        use_virtual_nodes = gather_dim == 0 and _requires_virtual_nodes(group_size, shard_m)
        _log_async_tp_path(
            "all_gather_matmul",
            "cross_nic_ring",
            A_shard=A_shard,
            B=B,
            gather_dim=gather_dim,
            group_size=group_size,
            shard_m=shard_m,
            use_virtual_nodes=use_virtual_nodes,
        )
        return _cross_nic_ring_pipelined_all_gather_matmul(
            A_shard,
            B,
            gather_dim,
            group_name,
            return_A=return_A,
            output_dtype=out_dtype,
            use_virtual_nodes=use_virtual_nodes,
            get_workspace=get_symm_mem_workspace,
            get_backend_stream=_get_backend_stream,
        )

    # 3. Try native pipelined op. The native CUTLASS path currently returns
    # B.dtype, so use the Python paths when callers request a different dtype.
    op = _resolve_op("fused_all_gather_matmul")
    if op is not None and out_dtype == B.dtype:
        _log_async_tp_path(
            "all_gather_matmul",
            "native",
            A_shard=A_shard,
            B=B,
            gather_dim=gather_dim,
        )
        gathered_A, outputs = op(A_shard, [B], gather_dim, group_name, return_A)
        if return_A:
            if gathered_A is None:
                raise RuntimeError("Native fused_all_gather_matmul did not return gathered A")
            return gathered_A, outputs[0]
        return outputs[0]

    # 4. Cross-UPI ring implementation (opt-in)
    if _enable_cross_upi_fused_ag(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        shard_m = A_shard.numel() // A_shard.shape[-1]
        if gather_dim == 0 and _requires_virtual_nodes(group_size, shard_m):
            ring_mode = env.async_tp_ring_mode()
            _log_async_tp_path(
                "all_gather_matmul",
                "cross_upi_virtual_node",
                A_shard=A_shard,
                B=B,
                gather_dim=gather_dim,
                ring_mode=ring_mode,
                group_size=group_size,
                shard_m=shard_m,
            )
            return _cross_upi_ring_virtual_node_all_gather_matmul(
                A_shard,
                B,
                group_name,
                out_dtype=out_dtype,
                return_A=return_A,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
                ring_mode=ring_mode,
            )
        _log_async_tp_path(
            "all_gather_matmul",
            "cross_upi_ring",
            A_shard=A_shard,
            B=B,
            gather_dim=gather_dim,
            ring_mode=env.async_tp_ring_mode(),
            group_size=group_size,
            shard_m=shard_m,
        )
        return _cross_upi_ring_pipelined_all_gather_matmul(
            A_shard,
            B,
            gather_dim,
            group_name,
            return_A=return_A,
            out_dtype=out_dtype,
        )

    # 5. Python pipelined implementation
    _log_async_tp_path(
        "all_gather_matmul",
        "python_pipelined",
        A_shard=A_shard,
        B=B,
        gather_dim=gather_dim,
    )
    return _pipelined_all_gather_matmul(
        A_shard,
        B,
        gather_dim,
        group_name,
        return_A=return_A,
        out_dtype=out_dtype,
    )


def _fused_all_gather_scaled_matmul_impl(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Perform the following logic with micro-pipelined computation and
    communication:

        A = all_gather(A_shard, gather_dim, group_name)
        res = _scaled_mm(A, B, A_scale, B_scale, ...)

    When ``return_A`` is true and ``gather_dim`` is 0, return
    ``(gathered_A, gathered_A_scale, output)`` -- ``gathered_A_scale`` matches
    ``gathered_A`` so downstream ops can reuse the pair. For tensor-wise or
    already-replicated scales, ``gathered_A_scale`` is the input ``A_scale``
    unchanged; for sharded scales it is the gathered scale. Other gather
    dimensions do not support returning A. The default keeps the original API
    behavior and returns only ``output``.
    """
    op_name = "all_gather_scaled_matmul_v2" if recipe_a is not None else "all_gather_scaled_matmul"

    if return_A and gather_dim != 0:
        raise ValueError("return_A=True is only supported when gather_dim=0")

    # 1. Fallback check
    if _should_fallback_along(A_shard, gather_dim) or (recipe_a is not None and gather_dim == A_shard.ndim - 1):
        _warn_async_tp_fallback()
        _log_async_tp_path(
            op_name,
            "plain_fallback",
            A_shard=A_shard,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            gather_dim=gather_dim,
        )
        return _plain_all_gather_scaled_matmul(
            A_shard,
            B,
            A_scale,
            B_scale,
            gather_dim,
            group_name,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            return_A=return_A,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )

    # 2. Topology-aware ring with per-edge NIC/PCIe transport (opt-in).
    if _enable_cross_nic_fused_ag(group_name):
        if gather_dim == A_shard.ndim - 1:
            raise ValueError("cross-NIC fused_all_gather_scaled_matmul does not support gathering the last dimension")
        group_size = c10d._get_group_size_by_name(group_name)
        shard_m = A_shard.numel() // A_shard.shape[-1]
        use_virtual_nodes = gather_dim == 0 and _requires_virtual_nodes(group_size, shard_m)
        scale_mode = _check_and_verify_fp8_all_gather_scale_mode(
            shard=A_shard,
            B=B,
            scale=A_scale,
            B_scale=B_scale,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
            gather_dim=gather_dim,
            group_size=group_size,
        )
        _log_async_tp_path(
            op_name,
            "cross_nic_ring",
            A_shard=A_shard,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            gather_dim=gather_dim,
            group_size=group_size,
            shard_m=shard_m,
            use_virtual_nodes=use_virtual_nodes,
        )
        return _cross_nic_ring_pipelined_all_gather_scaled_matmul(
            A_shard,
            B,
            A_scale,
            B_scale,
            recipe_a,
            recipe_b,
            scale_mode.value,
            gather_dim,
            group_name,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            return_A=return_A,
            use_virtual_nodes=use_virtual_nodes,
            get_workspace=get_symm_mem_workspace,
            get_backend_stream=_get_backend_stream,
            scaled_mm=_scaled_mm,
        )

    # 3. Try native pipelined op
    op = None if recipe_a is not None else _resolve_op("fused_all_gather_scaled_matmul")
    if op is not None:
        _log_async_tp_path(
            op_name,
            "native",
            A_shard=A_shard,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            gather_dim=gather_dim,
        )
        gathered_A, outputs = op(
            A_shard,
            [B],
            A_scale,
            [B_scale],
            gather_dim,
            group_name,
            [bias],
            [result_scale],
            [out_dtype],
            [use_fast_accum],
        )
        if return_A:
            if gathered_A is None:
                raise RuntimeError("Native fused_all_gather_scaled_matmul did not return gathered A")
            # The native op only gathers A. If A_scale is per-rank sharded
            # (v1 only supports row-wise sharding), gather it separately so
            # (gathered_A, gathered_A_scale) forms a self-consistent pair.
            group_size = c10d._get_group_size_by_name(group_name)
            full_gather = A_shard.shape[gather_dim] * group_size
            is_sharded_scale = (
                A_scale.numel() > 1
                and A_scale.shape[gather_dim] == A_shard.shape[gather_dim]
                and A_scale.shape[gather_dim] != full_gather
            )
            if is_sharded_scale:
                A_scale_gathered = torch.ops._c10d_functional.all_gather_into_tensor(
                    A_scale.contiguous(), group_size, group_name
                )
                A_scale_gathered = torch.ops._c10d_functional.wait_tensor(A_scale_gathered)
                gathered_A_scale = (
                    A_scale_gathered.view(group_size, *A_scale.shape).movedim(gather_dim + 1, 1).flatten(0, 1)
                )
            else:
                gathered_A_scale = A_scale
            return gathered_A, gathered_A_scale, outputs[0]
        return outputs[0]

    # 4. Cross-UPI ring implementation (opt-in)
    if _enable_cross_upi_fused_ag(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        shard_m = A_shard.numel() // A_shard.shape[-1]
        if gather_dim == 0 and _requires_virtual_nodes(group_size, shard_m):
            ring_mode = env.async_tp_ring_mode()
            _log_async_tp_path(
                op_name,
                "cross_upi_virtual_node",
                A_shard=A_shard,
                B=B,
                A_scale=A_scale,
                B_scale=B_scale,
                bias=bias,
                result_scale=result_scale,
                gather_dim=gather_dim,
                ring_mode=ring_mode,
                group_size=group_size,
                shard_m=shard_m,
            )
            scale_mode = _check_and_verify_fp8_all_gather_scale_mode(
                shard=A_shard,
                B=B,
                scale=A_scale,
                B_scale=B_scale,
                recipe_a=recipe_a,
                recipe_b=recipe_b,
                gather_dim=gather_dim,
                group_size=group_size,
            )
            return _cross_upi_ring_virtual_node_all_gather_scaled_matmul(
                A_shard,
                B,
                A_scale,
                B_scale,
                recipe_a,
                recipe_b,
                scale_mode.value,
                group_name,
                bias,
                result_scale,
                out_dtype,
                use_fast_accum,
                return_A=return_A,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
                ring_mode=ring_mode,
                scaled_mm=_scaled_mm,
            )
        _log_async_tp_path(
            op_name,
            "cross_upi_ring",
            A_shard=A_shard,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            gather_dim=gather_dim,
            ring_mode=env.async_tp_ring_mode(),
            group_size=group_size,
            shard_m=shard_m,
        )
        return _cross_upi_ring_pipelined_all_gather_scaled_matmul(
            A_shard,
            B,
            A_scale,
            B_scale,
            recipe_a,
            recipe_b,
            gather_dim,
            group_name,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            return_A=return_A,
        )

    # 5. Python pipelined implementation
    _log_async_tp_path(
        op_name,
        "python_pipelined",
        A_shard=A_shard,
        B=B,
        A_scale=A_scale,
        B_scale=B_scale,
        bias=bias,
        result_scale=result_scale,
        gather_dim=gather_dim,
    )
    return _pipelined_all_gather_scaled_matmul(
        A_shard,
        B,
        A_scale,
        B_scale,
        recipe_a,
        recipe_b,
        gather_dim,
        group_name,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
        return_A=return_A,
    )


def fused_all_gather_scaled_matmul(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _fused_all_gather_scaled_matmul_impl(
        A_shard,
        B,
        A_scale,
        B_scale,
        None,
        None,
        gather_dim,
        group_name,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
        return_A=return_A,
    )


def fused_all_gather_scaled_matmul_v2(
    A_shard: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | str,
    recipe_b: ScalingType | str,
    gather_dim: int,
    group_name: c10d.GroupName,
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
    *,
    return_A: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused all-gather and scaled matmul using explicit scaled-mm-v2 recipes."""
    recipe_a = _normalize_scaling_type(recipe_a, "recipe_a")
    recipe_b = _normalize_scaling_type(recipe_b, "recipe_b")
    return _fused_all_gather_scaled_matmul_impl(
        A_shard,
        B,
        A_scale,
        B_scale,
        recipe_a,
        recipe_b,
        gather_dim,
        group_name,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
        return_A=return_A,
    )


def fused_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """
    Perform the following logic with micro-pipelined computation and
    communication:

        reduce_scatter(A @ B, reduce_op, scatter_dim, group_name)

    Optimal stride order for A — if A.movedim(scatter_dim, 0) is contiguous,
    no extra copy is required for input layout transformation.
    """
    # 1. Fallback check
    if _should_fallback_along(A, scatter_dim):
        _warn_async_tp_fallback()
        _log_async_tp_path(
            "matmul_reduce_scatter",
            "plain_fallback",
            A=A,
            B=B,
            scatter_dim=scatter_dim,
        )
        return _plain_matmul_reduce_scatter(A, B, reduce_op, scatter_dim, group_name)

    # 2. Hierarchical cross-NIC implementation.
    if _enable_cross_nic_fused_rs(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        if A.dim() == 2 and scatter_dim == 0 and A.shape[0] % group_size == 0:
            _log_async_tp_path(
                "matmul_reduce_scatter",
                "cross_nic_hierarchical",
                A=A,
                B=B,
                scatter_dim=scatter_dim,
                group_size=group_size,
                ranks_per_switch=_ranks_per_switch(),
            )
            return _cross_nic_hierarchical_matmul_reduce_scatter(
                A,
                B,
                reduce_op,
                group_name,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
            )

    # 3. Try native pipelined op
    op = _resolve_op("fused_matmul_reduce_scatter")
    if op is not None:
        _log_async_tp_path(
            "matmul_reduce_scatter",
            "native",
            A=A,
            B=B,
            scatter_dim=scatter_dim,
        )
        return op(A, B, reduce_op, scatter_dim, group_name)

    # 4. Cross-UPI implementation (opt-in)
    if _enable_cross_upi_fused_rs(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        if (
            A.dim() == 2
            and scatter_dim == 0
            and A.shape[0] % group_size == 0
            and _requires_virtual_nodes(group_size, A.shape[0] // group_size)
        ):
            shard_m = A.shape[0] // group_size
            ring_mode = env.async_tp_ring_mode()
            _log_async_tp_path(
                "matmul_reduce_scatter",
                "cross_upi_virtual_node",
                A=A,
                B=B,
                scatter_dim=scatter_dim,
                ring_mode=ring_mode,
                group_size=group_size,
                shard_m=shard_m,
            )
            return _cross_upi_ring_virtual_node_matmul_reduce_scatter(
                A,
                B,
                reduce_op,
                group_name,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
                ring_mode=ring_mode,
            )
        _log_async_tp_path(
            "matmul_reduce_scatter",
            "cross_upi_ring",
            A=A,
            B=B,
            scatter_dim=scatter_dim,
            ring_mode=env.async_tp_ring_mode(),
            group_size=group_size,
            shard_m=A.shape[0] // group_size if A.dim() == 2 and A.shape[0] % group_size == 0 else None,
        )
        return _cross_upi_matmul_reduce_scatter(A, B, reduce_op, scatter_dim, group_name)

    # 5. Python pipelined implementation
    _log_async_tp_path(
        "matmul_reduce_scatter",
        "python_pipelined",
        A=A,
        B=B,
        scatter_dim=scatter_dim,
    )
    return _pipelined_matmul_reduce_scatter(A, B, reduce_op, scatter_dim, group_name)


def _fused_scaled_matmul_reduce_scatter_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | None,
    recipe_b: ScalingType | None,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """
    Perform the following logic with micro-pipelined computation and
    communication:

        reduce_scatter(_scaled_mm(A, B, A_scale, B_scale, ...), ...)

    The original API omits recipes and uses ``aten._scaled_mm.out``. The v2
    API supplies recipes and uses ``aten._scaled_mm_v2.out``.
    """
    op_name = "scaled_matmul_v2_reduce_scatter" if recipe_a is not None else "scaled_matmul_reduce_scatter"
    block_wise = _is_block_wise(recipe_a)
    block_128_unaligned = (
        recipe_a == ScalingType.BlockWise128x128
        and A.shape[scatter_dim_after_maybe_reshape] % (128 * c10d._get_group_size_by_name(group_name)) != 0
    )

    # 1. Fallback check
    if (
        _should_fallback_along(A, scatter_dim_after_maybe_reshape)
        or (block_wise and scatter_dim_after_maybe_reshape != 0)
        or block_128_unaligned
    ):
        _warn_async_tp_fallback()
        _log_async_tp_path(
            op_name,
            "plain_fallback",
            A=A,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            scatter_dim=scatter_dim_after_maybe_reshape,
        )
        return _plain_scaled_matmul_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            reduce_op,
            orig_scatter_dim,
            scatter_dim_after_maybe_reshape,
            group_name,
            output_shape,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )

    # 2. Hierarchical cross-NIC implementation.
    if _enable_cross_nic_fused_rs(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        if (
            A.dim() == 2
            and orig_scatter_dim == 0
            and scatter_dim_after_maybe_reshape == 0
            and A.shape[0] % group_size == 0
        ):
            A_scale_blocks = _a_scale_shards_for_scaled_mm(
                A,
                A_scale,
                recipe_a,
                group_size,
                scatter_dim_after_maybe_reshape,
            )
            _log_async_tp_path(
                op_name,
                "cross_nic_hierarchical",
                A=A,
                B=B,
                A_scale=A_scale,
                B_scale=B_scale,
                bias=bias,
                result_scale=result_scale,
                scatter_dim=scatter_dim_after_maybe_reshape,
                group_size=group_size,
                ranks_per_switch=_ranks_per_switch(),
            )
            out = _cross_nic_hierarchical_scaled_matmul_reduce_scatter(
                A,
                B,
                A_scale_blocks,
                B_scale,
                recipe_a,
                recipe_b,
                reduce_op,
                group_name,
                bias,
                result_scale,
                out_dtype,
                use_fast_accum,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
                scaled_mm=_scaled_mm,
            )
            output_shape = list(output_shape)
            output_shape[orig_scatter_dim] //= group_size
            return out.view(*output_shape[:-1], B.shape[1])

    # 3. Try native pipelined op
    op = None if recipe_a is not None else _resolve_op("fused_scaled_matmul_reduce_scatter")
    if op is not None:
        _log_async_tp_path(
            op_name,
            "native",
            A=A,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            scatter_dim=scatter_dim_after_maybe_reshape,
        )
        return op(
            A,
            B,
            A_scale,
            B_scale,
            reduce_op,
            orig_scatter_dim,
            scatter_dim_after_maybe_reshape,
            group_name,
            output_shape,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
        )

    # 4. Cross-UPI ring implementation (opt-in)
    if _enable_cross_upi_fused_rs(group_name):
        group_size = c10d._get_group_size_by_name(group_name)
        if (
            A.dim() == 2
            and orig_scatter_dim == 0
            and scatter_dim_after_maybe_reshape == 0
            and A.shape[0] % group_size == 0
            and _requires_virtual_nodes(group_size, A.shape[0] // group_size)
        ):
            shard_m = A.shape[0] // group_size
            ring_mode = env.async_tp_ring_mode()
            _log_async_tp_path(
                op_name,
                "cross_upi_virtual_node",
                A=A,
                B=B,
                A_scale=A_scale,
                B_scale=B_scale,
                bias=bias,
                result_scale=result_scale,
                scatter_dim=scatter_dim_after_maybe_reshape,
                ring_mode=ring_mode,
                group_size=group_size,
                shard_m=shard_m,
            )
            A_scale_blocks = _a_scale_shards_for_scaled_mm(
                A,
                A_scale,
                recipe_a,
                group_size,
                scatter_dim_after_maybe_reshape,
            )
            out = _cross_upi_ring_virtual_node_scaled_matmul_reduce_scatter(
                A,
                B,
                A_scale_blocks,
                B_scale,
                recipe_a,
                recipe_b,
                reduce_op,
                group_name,
                bias,
                result_scale,
                out_dtype,
                use_fast_accum,
                get_workspace=get_symm_mem_workspace,
                get_backend_stream=_get_backend_stream,
                ring_mode=ring_mode,
                scaled_mm=_scaled_mm,
            )
            output_shape = list(output_shape)
            output_shape[orig_scatter_dim] //= group_size
            return out.view(*output_shape[:-1], B.shape[1])
        _log_async_tp_path(
            op_name,
            "cross_upi_ring",
            A=A,
            B=B,
            A_scale=A_scale,
            B_scale=B_scale,
            bias=bias,
            result_scale=result_scale,
            scatter_dim=scatter_dim_after_maybe_reshape,
            ring_mode=env.async_tp_ring_mode(),
            group_size=group_size,
            shard_m=A.shape[0] // group_size if A.dim() == 2 and A.shape[0] % group_size == 0 else None,
        )
        return _cross_upi_scaled_matmul_reduce_scatter(
            A,
            B,
            A_scale,
            B_scale,
            recipe_a,
            recipe_b,
            reduce_op,
            orig_scatter_dim,
            scatter_dim_after_maybe_reshape,
            group_name,
            output_shape,
            bias,
            result_scale,
            out_dtype,
            use_fast_accum,
        )

    # 5. Python pipelined implementation
    _log_async_tp_path(
        op_name,
        "python_pipelined",
        A=A,
        B=B,
        A_scale=A_scale,
        B_scale=B_scale,
        bias=bias,
        result_scale=result_scale,
        scatter_dim=scatter_dim_after_maybe_reshape,
    )
    return _pipelined_scaled_matmul_reduce_scatter(
        A,
        B,
        A_scale,
        B_scale,
        recipe_a,
        recipe_b,
        reduce_op,
        orig_scatter_dim,
        scatter_dim_after_maybe_reshape,
        group_name,
        output_shape,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
    )


def fused_scaled_matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Fused scaled matmul and reduce-scatter using ``aten._scaled_mm.out``."""
    return _fused_scaled_matmul_reduce_scatter_impl(
        A,
        B,
        A_scale,
        B_scale,
        None,
        None,
        reduce_op,
        orig_scatter_dim,
        scatter_dim_after_maybe_reshape,
        group_name,
        output_shape,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
    )


def fused_scaled_matmul_v2_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    recipe_a: ScalingType | str,
    recipe_b: ScalingType | str,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: c10d.GroupName,
    output_shape: list[int],
    bias: torch.Tensor | None = None,
    result_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Fused scaled-mm-v2 and reduce-scatter using explicit recipes."""
    recipe_a = _normalize_scaling_type(recipe_a, "recipe_a")
    recipe_b = _normalize_scaling_type(recipe_b, "recipe_b")
    return _fused_scaled_matmul_reduce_scatter_impl(
        A,
        B,
        A_scale,
        B_scale,
        recipe_a,
        recipe_b,
        reduce_op,
        orig_scatter_dim,
        scatter_dim_after_maybe_reshape,
        group_name,
        output_shape,
        bias,
        result_scale,
        out_dtype,
        use_fast_accum,
    )
