"""SymmBuffer: symmetric-memory based fusion APIs for MoE dispatch/combine.

Provides two fused operations built on top of torch symmetric memory:
1. allgather_local_permute_fusion  — allgather hidden states + permute to expert-centric layout
2. unpermute_reducescatter_fusion  — unpermute expert output + reduce-scatter back to token-centric layout

Core workspace views, pointers, and streams are pre-built in __init__.
Per-call output tensors are created in the fused APIs.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .. import env
from ..tools import get_logger, log_memory_allocation, verbose

_logger = get_logger("SymmBuffer", "SymmBuffer")
_memory_logger = get_logger("[Symmetric memory allocated] deep_symm.moe_tp", "SymmBuffer")

# Signal pads are indexed by native ring work-group id. Python only owns the
# workspace allocation; native kernels clamp their WG count to this capacity.
_RING_SIGNAL_PAD_SLOTS_PER_RANK = 1024

# Monotonically increasing signal tag per SymmBuffer instance.
_ring_iter_counters: dict = {}
_group_name_to_workspace_size: dict[str, int] = {}

_FUSION_RING_DISPATCH = env.fusion_ring_dispatch()
_FUSION_RING_COMBINE = env.fusion_ring_combine()

# Staged combine: the first step may be cut into up to this many row pieces
# (from this many rows per rank) so that the first peer pull starts earlier.
_COMBINE_MAX_SPLIT_FIRST = 4
_COMBINE_SPLIT_MIN_ROWS = 1024


def _combine_done() -> None:
    """Receive hook of a combine whose output is already complete (ring paths)."""


_TOPK_STORAGE_DTYPE = torch.int16
_TOPK_STORAGE_ELEM_BYTES = torch.tensor([], dtype=_TOPK_STORAGE_DTYPE).element_size()

_TOPK_WEIGHTS_DTYPE = torch.float32
_TOPK_WEIGHTS_ELEM_BYTES = torch.tensor([], dtype=_TOPK_WEIGHTS_DTYPE).element_size()

# Signal pad slot type: kernels use uint32 tags with atomic release/acquire.
_RING_SIGNAL_PAD_SLOT_DTYPE = torch.int32
_RING_SIGNAL_PAD_SLOT_BYTES = torch.tensor([], dtype=_RING_SIGNAL_PAD_SLOT_DTYPE).element_size()


@dataclass
class SymmHandle:
    """Handle that carries permute outputs for use by unpermute.

    Returned by allgather_local_permute_fusion and accepted by
    unpermute_reducescatter_fusion so the caller doesn't need to
    pass individual tensors manually.

    scatter_idx holds expert-relative positions; abs_scatter_idx
    holds the absolute positions used by the staged unpermute kernel.
    """

    scatter_idx: torch.Tensor  # [num_tokens, topk] int32 (expert-relative)
    global_topk_weights: torch.Tensor  # [num_tokens, topk] float32 (gathered global weights)
    num_tokens_per_rank: int
    global_topk_idx: torch.Tensor  # [num_tokens, topk] int32
    rows_per_expert: torch.Tensor  # [num_experts] int32
    abs_scatter_idx: torch.Tensor  # [num_tokens, topk] int32 (absolute, for staged unpermute)
    num_experts: int = 0  # total experts
    global_scale: torch.Tensor = None  # [num_tokens, scale_cols] gathered scale in dispatch_scale_dtype
    permuted_scale: torch.Tensor = None  # [remap_rows, scale_cols] scale aligned to remap


class SymmBuffer:
    """Symmetric-memory buffer with pre-allocated state for MoE fusion kernels.

    Args:
        group: Process group for collective operations.
        num_max_tokens_per_rank: Maximum number of tokens each rank can hold.
        hidden: Hidden dimension size for combine/output tensors.
        num_topk: Number of top-k experts per token.
        combine_reduce_type: Data type used by combine-stage reduction and
            combine-stage symmetric-memory workspace sizing (default:
            torch.bfloat16).
        dispatch_scale_dtype: Data type used for dispatch quantization scales
            (default: torch.float32).
        dispatch_group_size: Number of logical hidden elements that share one
            dispatch quantization scale. None disables the scale workspace.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int,
        combine_reduce_type: torch.dtype = torch.bfloat16,
        dispatch_scale_dtype: torch.dtype = torch.float32,
        dispatch_group_size: int = None,
    ):
        self.group = group
        self.rank_idx = dist.get_rank(group)
        self.num_ranks = dist.get_world_size(group)
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        if self.hidden <= 0:
            raise ValueError("hidden must be positive")
        self.num_topk = num_topk
        self.combine_reduce_type = combine_reduce_type
        self.scale_dtype = dispatch_scale_dtype
        if dispatch_group_size is not None:
            self.scale_cols = math.ceil(hidden / dispatch_group_size)
        else:
            self.scale_cols = 0
        self.count = 0
        self._ring_dispatch_mode = env.fusion_ring_dispatch(self.num_ranks)
        self._ring_combine_mode = env.fusion_ring_combine(self.num_ranks)
        self._fusion_ring_dispatch = self._should_use_ring_dispatch()
        self._fusion_ring_combine = self._ring_combine_mode != "0"

        # Use the local device, not the group rank: with PP (or any TP group that
        # does not start at device 0) the group rank is not the device index.
        device = f"xpu:{torch.xpu.current_device()}"
        num_tokens_max = num_max_tokens_per_rank * self.num_ranks
        topk = num_topk
        combine_elem_size = torch.tensor([], dtype=combine_reduce_type).element_size()

        # Allocate one big symmetric memory workspace for all data:
        #   Section 1 — hidden states / combine accumulators:
        #               num_ranks slots of [M, H] in combine_reduce_type
        #   Section 2 — topk indices:   num_ranks slots of [M, topk] in int16
        #   Section 3 — topk weights:   num_ranks slots of [M, topk] in float32
        #   Section 4 — quantization scale: num_ranks slots of [M, scale_cols] in scale_dtype
        hidden_section_bytes = num_max_tokens_per_rank * hidden * combine_elem_size * self.num_ranks
        topk_section_bytes = num_max_tokens_per_rank * num_topk * _TOPK_STORAGE_ELEM_BYTES * self.num_ranks
        weights_section_bytes = num_max_tokens_per_rank * num_topk * _TOPK_WEIGHTS_ELEM_BYTES * self.num_ranks

        scale_section_bytes = num_max_tokens_per_rank * self.scale_cols * dispatch_scale_dtype.itemsize * self.num_ranks
        # Signal pad for ring collectives: placed after the four data sections.
        ring_pad_slots = self.num_ranks * _RING_SIGNAL_PAD_SLOTS_PER_RANK
        ring_pad_bytes = ring_pad_slots * _RING_SIGNAL_PAD_SLOT_BYTES
        self._ring_pad_offset_bytes = (
            (hidden_section_bytes + topk_section_bytes + weights_section_bytes + scale_section_bytes + 127) // 128 * 128
        )
        self.workspace_size_bytes = self._ring_pad_offset_bytes + ring_pad_bytes
        previous_workspace_size = _group_name_to_workspace_size.get(self.group.group_name, 0)
        self.workspace = symm_mem.get_symm_mem_workspace(
            self.group.group_name,
            min_size=self.workspace_size_bytes,
        )
        if self.workspace_size_bytes > previous_workspace_size:
            log_memory_allocation(_memory_logger, "moe_tp.symmetric_workspace", self.workspace_size_bytes)
            _group_name_to_workspace_size[self.group.group_name] = self.workspace_size_bytes

        # Topk section base offset (in int16 elements).
        if hidden_section_bytes % _TOPK_STORAGE_ELEM_BYTES != 0:
            raise ValueError("hidden section byte size is not aligned for int16 topk storage")
        self._topk_base_offset = hidden_section_bytes // _TOPK_STORAGE_ELEM_BYTES

        # --- allgather_permute pre-allocations ---
        self._allgather_permute_rank_buffers_ptr = self._build_rank_buffers_ptr()
        local_offset = self.rank_idx * num_max_tokens_per_rank * hidden
        self._allgather_local_slot = self.workspace.get_buffer(
            self.rank_idx,
            (num_max_tokens_per_rank, hidden),
            combine_reduce_type,
            storage_offset=local_offset,
        )
        self._scatter_idx = torch.empty(
            num_tokens_max,
            topk,
            device=device,
            dtype=torch.int32,
        )
        self._global_topk_idx_buf = torch.empty(
            num_tokens_max,
            topk,
            device=device,
            dtype=torch.int32,
        )
        self._global_topk_weights_buf = torch.empty(
            num_tokens_max,
            topk,
            device=device,
            dtype=torch.float32,
        )
        self._abs_scatter_idx_buf = torch.empty(
            num_tokens_max,
            topk,
            device=device,
            dtype=torch.int32,
        )

        # --- notify_dispatch pre-allocations (topk in shared workspace) ---
        topk_local_offset = self._topk_base_offset + self.rank_idx * num_max_tokens_per_rank * num_topk
        self._topk_local_slot = self.workspace.get_buffer(
            self.rank_idx,
            (num_max_tokens_per_rank, num_topk),
            _TOPK_STORAGE_DTYPE,
            storage_offset=topk_local_offset,
        )
        self._topk_rank_ptrs = self._build_topk_rank_ptrs()
        self._rows_per_expert_buf = torch.zeros(512, device=device, dtype=torch.int32)

        # --- notify_dispatch pre-allocations (weights in shared workspace) ---
        self._weights_base_offset = (
            hidden_section_bytes + topk_section_bytes
        ) // _TOPK_WEIGHTS_ELEM_BYTES  # in float32 elements
        weights_local_offset = self._weights_base_offset + self.rank_idx * num_max_tokens_per_rank * num_topk
        self._weights_local_slot = self.workspace.get_buffer(
            self.rank_idx,
            (num_max_tokens_per_rank, num_topk),
            torch.float32,
            storage_offset=weights_local_offset,
        )
        self._weights_rank_ptrs = self._build_weights_rank_ptrs()

        # --- notify_dispatch pre-allocations (plain/block FP8, MXFP8, and MXFP4 scales) ---
        # Offset is in units of scale_dtype elements (fp32=4B, float8_e8m0fnu=1B).
        self._scale_base_offset = (
            hidden_section_bytes + topk_section_bytes + weights_section_bytes
        ) // self.scale_dtype.itemsize
        scale_local_offset = self._scale_base_offset + self.rank_idx * num_max_tokens_per_rank * self.scale_cols
        self._scale_local_slot = self.workspace.get_buffer(
            self.rank_idx,
            (num_max_tokens_per_rank, self.scale_cols),
            self.scale_dtype,
            storage_offset=scale_local_offset,
        )
        self._scale_rank_ptrs = self._build_scale_rank_ptrs()
        self._global_scale_buf = (
            torch.empty(
                num_tokens_max,
                self.scale_cols,
                device=device,
                dtype=self.scale_dtype,
            )
            if self.scale_cols > 0
            else None
        )

        # --- unpermute_reducescatter pre-allocations ---
        self._backend_stream = None
        self._unpermute_send_slots = None
        self._unpermute_peer_slots = []
        self._unpermute_recv_buf = None
        self._unpermute_events = []
        if not self._fusion_ring_combine:
            # Copy stream for the peer pulls (D2D copies run on the copy engine).
            self._backend_stream = torch.xpu.Stream()
            # Slot t of this rank's hidden section holds its partial for rank t.
            self._unpermute_send_slots = self.workspace.get_buffer(
                self.rank_idx,
                (self.num_ranks, num_max_tokens_per_rank, hidden),
                combine_reduce_type,
                storage_offset=0,
            )
            # _unpermute_peer_slots[p]: rank p's slot for this rank.
            self._unpermute_peer_slots = [
                self.workspace.get_buffer(
                    p,
                    (num_max_tokens_per_rank, hidden),
                    combine_reduce_type,
                    storage_offset=self.rank_idx * num_max_tokens_per_rank * hidden,
                )
                for p in range(self.num_ranks)
            ]
            recv_numel = self.num_ranks * num_max_tokens_per_rank * hidden
            self._unpermute_recv_buf = torch.empty(recv_numel, device=device, dtype=combine_reduce_type)
            log_memory_allocation(_memory_logger, "moe_tp.combine_recv", recv_numel * combine_elem_size)
            self._unpermute_events = [torch.xpu.Event() for _ in range(self.num_ranks - 1 + _COMBINE_MAX_SPLIT_FIRST)]

        # --- ring fused-collective pre-allocations ---
        # Built last so SymmBuffer's (larger) workspace already exists; the ring
        # data region (num_tokens_per_rank * hidden * world_size elements) is no
        # larger than the hidden section, so reusing the cached workspace does
        # not grow/invalidate it.
        self._ring_dispatch_available = True
        self._ring_combine_available = True
        self._ring_rank_buffers_ptr = None
        self._ring_signal_pads_ptr = None
        self._ring_local_data = None
        self._ring_local_pad = None
        if self._fusion_ring_dispatch or self._fusion_ring_combine:
            # Ring rank_buffers_ptr: all ranks at offset 0 (flat gather buffer).
            data_numel = num_max_tokens_per_rank * hidden * self.num_ranks
            ring_data_ptrs = []
            ring_pad_ptrs = []
            pad_offset_i32 = self._ring_pad_offset_bytes // _RING_SIGNAL_PAD_SLOT_BYTES
            pad_slots = self.num_ranks * _RING_SIGNAL_PAD_SLOTS_PER_RANK
            for r in range(self.num_ranks):
                dbuf = self.workspace.get_buffer(r, (data_numel,), combine_reduce_type, storage_offset=0)
                pbuf = self.workspace.get_buffer(r, (pad_slots,), torch.int32, storage_offset=pad_offset_i32)
                ring_data_ptrs.append(dbuf.data_ptr())
                ring_pad_ptrs.append(pbuf.data_ptr())
                if r == self.rank_idx:
                    self._ring_local_data = dbuf
                    self._ring_local_pad = pbuf
            signed_data = [ctypes.c_int64(p).value for p in ring_data_ptrs]
            signed_pad = [ctypes.c_int64(p).value for p in ring_pad_ptrs]
            self._ring_rank_buffers_ptr = torch.tensor(signed_data, dtype=torch.int64, device=device)
            self._ring_signal_pads_ptr = torch.tensor(signed_pad, dtype=torch.int64, device=device)

        if verbose:
            _logger.debug(
                "=== SymmBuffer.__init__ (rank=%d) ===\n"
                "  num_max_tokens_per_rank=%d  hidden=%d  num_topk=%d\n"
                "  combine_reduce_type=%s  scale_dtype=%s  scale_cols=%d\n"
                "  num_ranks=%d  workspace_size_bytes=%d\n"
                "  fusion_ring_dispatch=%s  fusion_ring_combine=%s",
                self.rank_idx,
                self.num_max_tokens_per_rank,
                self.hidden,
                self.num_topk,
                self.combine_reduce_type,
                self.scale_dtype,
                self.scale_cols,
                self.num_ranks,
                self.workspace_size_bytes,
                self._fusion_ring_dispatch,
                self._fusion_ring_combine,
            )

    def _should_use_ring_dispatch(self) -> bool:
        """Whether dispatch uses a ring kernel instead of the staged path."""
        return self._ring_dispatch_mode != "0"

    def _next_ring_iter(self) -> int:
        """Return a monotonically increasing ring iteration tag."""
        key = self.group.group_name
        v = _ring_iter_counters.get(key, 0) + 1
        _ring_iter_counters[key] = v
        return v

    def _build_rank_buffers_ptr(self) -> torch.Tensor:
        """Build stable rank_buffers_ptr for allgather_permute kernel.

        All pointers (including local rank) point to workspace slots.
        Layout: rank r's data at storage_offset = r * num_max_tokens_per_rank * hidden.
        """
        ptr_list = []
        for r in range(self.num_ranks):
            offset = r * self.num_max_tokens_per_rank * self.hidden
            buf = self.workspace.get_buffer(
                r,
                (self.num_max_tokens_per_rank, self.hidden),
                self.combine_reduce_type,
                storage_offset=offset,
            )
            ptr_list.append(buf.data_ptr())
        signed_ptrs = [ctypes.c_int64(p).value for p in ptr_list]
        return torch.tensor(signed_ptrs, dtype=torch.int64, device=f"xpu:{torch.xpu.current_device()}")

    def _build_topk_rank_ptrs(self) -> torch.Tensor:
        """Build rank pointers into topk section of shared workspace."""
        ptr_list = []
        for r in range(self.num_ranks):
            offset = self._topk_base_offset + r * self.num_max_tokens_per_rank * self.num_topk
            buf = self.workspace.get_buffer(
                r,
                (self.num_max_tokens_per_rank, self.num_topk),
                _TOPK_STORAGE_DTYPE,
                storage_offset=offset,
            )
            ptr_list.append(buf.data_ptr())
        signed_ptrs = [ctypes.c_int64(p).value for p in ptr_list]
        return torch.tensor(signed_ptrs, dtype=torch.int64, device=f"xpu:{torch.xpu.current_device()}")

    def _build_weights_rank_ptrs(self) -> torch.Tensor:
        """Build rank pointers into weights section of shared workspace."""
        ptr_list = []
        for r in range(self.num_ranks):
            offset = self._weights_base_offset + r * self.num_max_tokens_per_rank * self.num_topk
            buf = self.workspace.get_buffer(
                r,
                (self.num_max_tokens_per_rank, self.num_topk),
                torch.float32,
                storage_offset=offset,
            )
            ptr_list.append(buf.data_ptr())
        signed_ptrs = [ctypes.c_int64(p).value for p in ptr_list]
        return torch.tensor(signed_ptrs, dtype=torch.int64, device=f"xpu:{torch.xpu.current_device()}")

    def _build_scale_rank_ptrs(self) -> torch.Tensor:
        """Build rank pointers into per-token scale section of shared workspace."""
        ptr_list = []
        for r in range(self.num_ranks):
            offset = self._scale_base_offset + r * self.num_max_tokens_per_rank * self.scale_cols
            buf = self.workspace.get_buffer(
                r,
                (self.num_max_tokens_per_rank, self.scale_cols),
                self.scale_dtype,
                storage_offset=offset,
            )
            ptr_list.append(buf.data_ptr())
        signed_ptrs = [ctypes.c_int64(p).value for p in ptr_list]
        return torch.tensor(signed_ptrs, dtype=torch.int64, device=f"xpu:{torch.xpu.current_device()}")

    @staticmethod
    def _log_tensor(name: str, t: torch.Tensor) -> None:
        """Log tensor metadata and a data snippet."""
        if t is None:
            _logger.debug("%s: None", name)
            return
        _logger.debug(
            "%s: shape=%s dtype=%s device=%s\n  data=%s",
            name,
            list(t.shape),
            t.dtype,
            t.device,
            t,
        )

    # ================================================================== #
    #  Public API: allgather + local permute (dispatch)                   #
    # ================================================================== #

    def allgather_local_permute_fusion(
        self,
        hidden_shard: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        remap_hidden_states: torch.Tensor,
        scale: torch.Tensor = None,
        permuted_scale_out: torch.Tensor = None,
        expert_map: torch.Tensor = None,
    ) -> tuple[torch.Tensor, SymmHandle]:
        """Fused allgather + local permute (MoE dispatch).

        Dispatches to the staged path or the selected ring push/pull kernel.
        Dispatch defaults to ring pull; FUSION_RING_DISPATCH can select push
        or staged (0).

        Supports FP8 hidden states (``torch.float8_e4m3fn`` / ``torch.float8_e5m2``)
        in addition to 16-bit/float; the permute is a pure byte copy so any
        element width works.

        Args:
            hidden_shard: [num_tokens_per_rank, hidden] local hidden states.
            topk_idx: [num_tokens_per_rank, topk] int16/int32 per-rank expert ids.
            topk_weights: [num_tokens_per_rank, topk] float32 routing weights.
            num_experts: Total number of experts.
            remap_hidden_states: Pre-allocated output [num_tokens * topk, hidden].
            scale: Optional [num_tokens_per_rank, scale_cols] float32
                per-token quantization scale (FP8). When provided it is
                allgathered into
                ``handle.global_scale`` [num_tokens, scale_cols] and permuted
                into ``handle.permuted_scale`` [remap_rows, scale_cols] aligned with
                ``remap_hidden_states``.
            permuted_scale_out: Optional caller-owned output buffer with shape
                [remap_rows, scale_cols]. Reused after being cleared.
            expert_map: Optional [num_global_experts] int32 tensor mapping each
                global expert id to this rank's local id in [0, num_experts),
                or -1 if not owned. Enables expert parallelism: tokens routed
                to non-local experts are dropped on device after the gather.
                When provided, ``num_experts`` must be this rank's local count.

        Returns:
            (remap_hidden_states, handle).
        """
        self.count += 1
        if verbose:
            _logger.debug(
                "=== allgather_local_permute_fusion INPUT (rank=%d, count=%d) ===\n"
                "  hidden_shard: shape=%s dtype=%s\n"
                "  topk_idx: shape=%s  topk_weights: shape=%s\n"
                "  num_experts=%d  remap_hidden_states: shape=%s\n"
                "  scale: %s",
                self.rank_idx,
                self.count,
                list(hidden_shard.shape),
                hidden_shard.dtype,
                list(topk_idx.shape),
                list(topk_weights.shape),
                num_experts,
                list(remap_hidden_states.shape),
                list(scale.shape) if scale is not None else None,
            )
        if hidden_shard.dim() != 2:
            raise ValueError(f"hidden_shard must be 2D; got shape {list(hidden_shard.shape)}")
        if remap_hidden_states.dim() != 2 or remap_hidden_states.shape[1] != hidden_shard.shape[1]:
            raise ValueError(
                f"remap_hidden_states must be 2D with dispatch hidden {hidden_shard.shape[1]}; "
                f"got shape {list(remap_hidden_states.shape)}"
            )
        dispatch_row_bytes = hidden_shard.shape[1] * hidden_shard.element_size()
        slot_row_bytes = self.hidden * torch.tensor([], dtype=self.combine_reduce_type).element_size()
        if dispatch_row_bytes > slot_row_bytes:
            raise ValueError(
                "hidden_shard row storage exceeds SymmBuffer hidden workspace: "
                f"{dispatch_row_bytes} bytes > {slot_row_bytes} bytes"
            )
        if scale is not None and (
            scale.dim() != 2
            or scale.shape
            != (
                hidden_shard.shape[0],
                self.scale_cols,
            )
        ):
            raise ValueError(
                f"scale must be 2D [num_tokens_per_rank={hidden_shard.shape[0]}, "
                f"scale_cols={self.scale_cols}], "
                f"got shape {list(scale.shape)}"
            )
        permuted_scale = self._prepare_permuted_scale_output(
            scale,
            remap_hidden_states,
            permuted_scale_out,
        )
        if self._fusion_ring_dispatch:
            return self._allgather_local_permute_fusion_ring(
                hidden_shard,
                topk_idx,
                topk_weights,
                num_experts,
                remap_hidden_states,
                scale,
                permuted_scale,
                expert_map,
            )
        return self._allgather_local_permute_fusion_notify(
            hidden_shard,
            topk_idx,
            topk_weights,
            num_experts,
            remap_hidden_states,
            scale,
            permuted_scale,
            expert_map,
        )

    def allgather_local_permute_fusion_with_scale(
        self,
        hidden_shard: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        remap_hidden_states: torch.Tensor,
        scale: torch.Tensor,
        permuted_scale_out: torch.Tensor = None,
        expert_map: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor, SymmHandle]:
        """Quantized dispatch API returning gathered per-token or per-group scales."""
        if self.scale_cols <= 0:
            raise ValueError(
                "allgather_local_permute_fusion_with_scale requires a valid "
                "dispatch_group_size at SymmBuffer construction to enable the "
                "quantized scale path"
            )
        remap_hidden_states, handle = self.allgather_local_permute_fusion(
            hidden_shard=hidden_shard,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=num_experts,
            remap_hidden_states=remap_hidden_states,
            scale=scale,
            permuted_scale_out=permuted_scale_out,
            expert_map=expert_map,
        )
        return remap_hidden_states, handle.permuted_scale, handle

    def _prepare_permuted_scale_output(
        self,
        scale: torch.Tensor | None,
        remap_hidden_states: torch.Tensor,
        permuted_scale_out: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if scale is None:
            if permuted_scale_out is not None:
                raise ValueError("permuted_scale_out requires scale")
            return None

        expected_shape = (remap_hidden_states.shape[0], self.scale_cols)
        if permuted_scale_out is None:
            permuted_scale_out = torch.zeros(
                expected_shape,
                device=remap_hidden_states.device,
                dtype=self.scale_dtype,
            )
            return permuted_scale_out
        if permuted_scale_out.shape != expected_shape:
            raise ValueError(
                f"permuted_scale_out must have shape {expected_shape}; got {tuple(permuted_scale_out.shape)}"
            )
        if permuted_scale_out.dtype != self.scale_dtype:
            raise ValueError(f"permuted_scale_out must have dtype {self.scale_dtype}; got {permuted_scale_out.dtype}")
        if permuted_scale_out.device != remap_hidden_states.device:
            raise ValueError(
                "permuted_scale_out and remap_hidden_states must be on the same device; "
                f"got {permuted_scale_out.device} and {remap_hidden_states.device}"
            )
        if not permuted_scale_out.is_contiguous():
            raise ValueError("permuted_scale_out must be contiguous")
        return permuted_scale_out.zero_()

    def _permute_scale(
        self,
        global_scale: torch.Tensor,
        abs_scatter_idx: torch.Tensor,
        remap_rows: int,
        num_tokens: int,
        topk: int,
    ) -> torch.Tensor:
        """Scatter per-token global scale into expert-row layout.

        permuted_scale[abs_scatter_idx[t, k]] = global_scale[t] for every valid
        (t, k) destination row, mirroring the hidden-state permute.
        """
        permuted_scale = torch.zeros(
            remap_rows, global_scale.shape[1], device=global_scale.device, dtype=global_scale.dtype
        )
        flat_dst = abs_scatter_idx.reshape(-1)
        token_scale = (
            global_scale.reshape(num_tokens, 1, global_scale.shape[1])
            .expand(num_tokens, topk, global_scale.shape[1])
            .reshape(-1, global_scale.shape[1])
        )
        valid = flat_dst >= 0
        permuted_scale[flat_dst[valid].long()] = token_scale[valid]
        return permuted_scale

    # ------------------------------------------------------------------ #
    #  Ring implementation                                                 #
    # ------------------------------------------------------------------ #

    def _allgather_local_permute_fusion_ring(
        self,
        hidden_shard: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        remap_hidden_states: torch.Tensor,
        scale: torch.Tensor = None,
        permuted_scale: torch.Tensor = None,
        expert_map: torch.Tensor = None,
    ) -> tuple[torch.Tensor, SymmHandle]:
        """Single-kernel ring allgather + expert-centric permute.

        Uses notify_dispatch_v2 to build global routing tables (expert-relative
        scatter_idx + rows_per_expert), converts to abs_scatter_idx via
        expert_cumsum, then the ring kernel uses it directly.
        """
        num_tokens_per_rank = hidden_shard.shape[0]
        topk = topk_idx.shape[1]
        num_tokens = num_tokens_per_rank * self.num_ranks

        # Stage this rank's topk_idx / weights into symmetric memory so the
        # kernel can read every rank's slice via the per-rank pointer tables.
        self._topk_local_slot[:num_tokens_per_rank, :topk].copy_(topk_idx)
        if scale is not None:
            self._scale_local_slot[:num_tokens_per_rank].copy_(scale)
        self.workspace.barrier()

        global_topk_idx = self._global_topk_idx_buf[:num_tokens, :topk]
        global_topk_weights = self._global_topk_weights_buf[:num_tokens, :topk]
        scatter_idx = self._scatter_idx[:num_tokens, :topk]
        rows_per_expert = self._rows_per_expert_buf[:num_experts]
        scale_rank_ptrs = self._scale_rank_ptrs if scale is not None else None
        global_scale = self._global_scale_buf[:num_tokens] if scale is not None else None
        abs_scatter_idx = self._abs_scatter_idx_buf[:num_tokens, :topk]
        torch.ops.symm_mem.notify_dispatch_v2_abs(
            self._topk_rank_ptrs,
            global_topk_idx,
            scatter_idx,
            rows_per_expert,
            abs_scatter_idx,
            num_tokens_per_rank,
            topk,
            self.num_topk,
            num_experts,
            self.rank_idx,
            self.num_ranks,
            expert_map=expert_map,
        )

        iteration = self._next_ring_iter()
        dispatch_hidden = hidden_shard.shape[1]
        actual_data_numel = num_tokens_per_rank * dispatch_hidden * self.num_ranks
        dispatch_dtype = hidden_shard.dtype
        if dispatch_dtype == self.combine_reduce_type:
            ring_gather_output = self._ring_local_data[:actual_data_numel]
        else:
            # Dispatch dtype differs from combine dtype (e.g. fp8 dispatch with
            # bf16 combine). Reinterpret the same workspace bytes with the
            # dispatch dtype so byte-copy dispatch does not convert values.
            ring_gather_output = self.workspace.get_buffer(
                self.rank_idx,
                (actual_data_numel,),
                dispatch_dtype,
                storage_offset=0,
            )
        ring_args = (
            hidden_shard,
            self._ring_rank_buffers_ptr,
            self._ring_signal_pads_ptr,
            ring_gather_output,
            remap_hidden_states,
            abs_scatter_idx.contiguous(),
            self.rank_idx,
            self.num_ranks,
            iteration,
            self._weights_rank_ptrs,
            global_topk_weights,
            self.num_topk,
            scale_rank_ptrs,
            global_scale,
            permuted_scale,
            self.scale_cols,
        )
        torch.ops.symm_mem.ring_allgather_permute(*ring_args, topk_weights, self._ring_dispatch_mode)

        handle = SymmHandle(
            scatter_idx=scatter_idx,
            global_topk_weights=global_topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            global_topk_idx=global_topk_idx,
            rows_per_expert=rows_per_expert,
            abs_scatter_idx=abs_scatter_idx,
            num_experts=num_experts,
            global_scale=global_scale,
            permuted_scale=permuted_scale,
        )

        return remap_hidden_states, handle

    # ------------------------------------------------------------------ #
    #  notify_dispatch implementation                                      #
    # ------------------------------------------------------------------ #

    def _allgather_local_permute_fusion_notify(
        self,
        hidden_shard: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_experts: int,
        remap_hidden_states: torch.Tensor,
        scale: torch.Tensor = None,
        permuted_scale: torch.Tensor = None,
        expert_map: torch.Tensor = None,
    ) -> tuple[torch.Tensor, SymmHandle]:
        """notify_dispatch_v2 dispatch + allgather_permute via symmetric memory."""

        num_tokens_per_rank = hidden_shard.shape[0]
        topk = topk_idx.shape[1]
        num_tokens = num_tokens_per_rank * self.num_ranks

        expected_rows = num_tokens * topk
        if remap_hidden_states.shape[0] < expected_rows:
            raise ValueError(
                f"remap_hidden_states rows ({remap_hidden_states.shape[0]}) must be >= "
                f"num_tokens * topk ({expected_rows})"
            )

        # Write local topk_idx / weights / hidden to symmetric memory.
        self._topk_local_slot[:num_tokens_per_rank, :topk].copy_(topk_idx)
        self._weights_local_slot[:num_tokens_per_rank, :topk].copy_(topk_weights)
        dispatch_dtype = hidden_shard.dtype
        if dispatch_dtype == self.combine_reduce_type and hidden_shard.shape[1] == self.hidden:
            self._allgather_local_slot[:num_tokens_per_rank].copy_(hidden_shard)
        else:
            # hidden_shard dtype differs from combine_reduce_type (e.g. fp8 dispatch
            # with bf16 combine). Stage via a correctly-typed view so the fp8
            # bit pattern is preserved — a plain copy_ into the bf16 slot would
            # silently convert values and corrupt the data.
            dispatch_elem_size = hidden_shard.element_size()
            byte_off = (
                self.rank_idx * self.num_max_tokens_per_rank * self.hidden * self._allgather_local_slot.element_size()
            )
            dispatch_slot = self.workspace.get_buffer(
                self.rank_idx,
                (num_tokens_per_rank, hidden_shard.shape[1]),
                dispatch_dtype,
                storage_offset=byte_off // dispatch_elem_size,
            )
            dispatch_slot.copy_(hidden_shard)
        if scale is not None:
            self._scale_local_slot[:num_tokens_per_rank].copy_(scale)
        self.workspace.barrier()

        scatter_idx = self._scatter_idx[:num_tokens, :topk]
        global_topk_idx_buf = self._global_topk_idx_buf[:num_tokens, :topk]
        global_topk_weights_buf = self._global_topk_weights_buf[:num_tokens, :topk]
        rows_per_expert_buf = self._rows_per_expert_buf[:num_experts]
        scale_rank_ptrs = self._scale_rank_ptrs if scale is not None else None
        global_scale = self._global_scale_buf[:num_tokens] if scale is not None else None
        abs_scatter_idx = self._abs_scatter_idx_buf[:num_tokens, :topk]
        torch.ops.symm_mem.notify_dispatch_v2_abs(
            self._topk_rank_ptrs,
            global_topk_idx_buf,
            scatter_idx,
            rows_per_expert_buf,
            abs_scatter_idx,
            num_tokens_per_rank,
            topk,
            self.num_topk,
            num_experts,
            self.rank_idx,
            self.num_ranks,
            expert_map=expert_map,
        )

        torch.ops.symm_mem.allgather_permute(
            self._allgather_permute_rank_buffers_ptr,
            abs_scatter_idx,
            remap_hidden_states,
            self.rank_idx,
            self.num_ranks,
            self._weights_rank_ptrs,
            global_topk_weights_buf,
            self.num_topk,
            scale_rank_ptrs,
            global_scale,
            permuted_scale,
            self.scale_cols,
        )
        self.workspace.barrier()

        handle = SymmHandle(
            scatter_idx=scatter_idx,
            global_topk_weights=global_topk_weights_buf,
            num_tokens_per_rank=num_tokens_per_rank,
            global_topk_idx=global_topk_idx_buf,
            rows_per_expert=rows_per_expert_buf,
            abs_scatter_idx=abs_scatter_idx,
            num_experts=num_experts,
            global_scale=global_scale,
            permuted_scale=permuted_scale,
        )

        return remap_hidden_states, handle

    # ================================================================== #
    #  Public API: unpermute + reduce-scatter (combine)                   #
    # ================================================================== #

    def unpermute_reducescatter_fusion(
        self,
        expert_output: torch.Tensor,
        handle: SymmHandle,
        output: torch.Tensor,
        split_first: int = _COMBINE_MAX_SPLIT_FIRST,
        return_recv_hook: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Callable[[], None]]:
        """Fused unpermute + reduce-scatter (MoE combine).

        Dispatches at the entry point to the ring single-kernel path
        (when FUSION_RING_COMBINE=push, pull, or 1) or the staged symmetric-memory path.

        Args:
            expert_output: this rank's expert outputs.
            handle: SymmHandle from allgather_local_permute_fusion.
            output: Pre-allocated output [num_tokens_per_rank, hidden].
            split_first: Staged path only: the first step is cut into this
                many row pieces (1..4, from 1024 rows per rank) so that the
                first pull starts earlier. Must be the same on every rank.
            return_recv_hook: Return ``(output, hook)``: the combine is issued,
                and ``output`` is complete once ``hook()`` has been called on the
                same stream. Work enqueued in between (e.g. the MoE shared
                experts) runs while the staged path's peer pulls are in flight.
                Call the hook before the next combine.
        Returns:
            output, or ``(output, hook)`` with ``return_recv_hook``.
        """
        self.count += 1
        if verbose:
            _logger.debug(
                "=== unpermute_reducescatter_fusion INPUT (rank=%d, count=%d) ===\n"
                "  expert_output: shape=%s dtype=%s\n"
                "  output: shape=%s dtype=%s\n"
                "  handle.abs_scatter_idx: shape=%s  handle.global_topk_weights: shape=%s\n"
                "  handle.num_tokens_per_rank=%d  handle.num_experts=%d",
                self.rank_idx,
                self.count,
                list(expert_output.shape),
                expert_output.dtype,
                list(output.shape),
                output.dtype,
                list(handle.abs_scatter_idx.shape),
                list(handle.global_topk_weights.shape),
                handle.num_tokens_per_rank,
                handle.num_experts,
            )
        # The reduce-scatter folds partials by accumulation, so only 16-bit
        # floating types (FP16 / BF16) are supported here — FP8 has no usable
        # additive accumulation path.
        if expert_output.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "unpermute_reducescatter_fusion only supports 16-bit hidden "
                f"dtypes (float16/bfloat16); got {expert_output.dtype}"
            )
        if output.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "unpermute_reducescatter_fusion only supports 16-bit output "
                f"dtypes (float16/bfloat16); got {output.dtype}"
            )
        if expert_output.dim() != 2 or expert_output.shape[1] != self.hidden:
            raise ValueError(
                f"expert_output must be 2D with hidden {self.hidden}; got shape {list(expert_output.shape)}"
            )
        if output.dim() != 2 or output.shape[1] != self.hidden:
            raise ValueError(f"output must be 2D with hidden {self.hidden}; got shape {list(output.shape)}")
        num_tokens = handle.global_topk_idx.shape[0]
        num_tokens_per_rank = num_tokens // self.num_ranks
        if output.shape[0] != num_tokens_per_rank:
            raise ValueError(f"output rows ({output.shape[0]}) must equal num_tokens_per_rank ({num_tokens_per_rank})")
        if self._fusion_ring_combine:
            self._unpermute_reducescatter_fusion_ring(
                expert_output,
                handle,
                output,
                num_tokens_per_rank,
            )
            if return_recv_hook:
                return output, _combine_done
            return output
        finish = self._unpermute_reducescatter_fusion_staged(
            expert_output, handle, output, num_tokens_per_rank, split_first
        )
        if return_recv_hook:
            return output, finish
        finish()
        return output

    # ------------------------------------------------------------------ #
    #  Ring implementation                                                 #
    # ------------------------------------------------------------------ #

    def _unpermute_reducescatter_fusion_ring(
        self,
        expert_output: torch.Tensor,
        handle: SymmHandle,
        output: torch.Tensor,
        num_tokens_per_rank: int,
    ) -> torch.Tensor:
        """Single-kernel fused unpermute + ring reduce-scatter."""
        self._ring_local_pad.zero_()
        self.workspace.barrier()

        iteration = self._next_ring_iter()
        actual_data_numel = num_tokens_per_rank * self.hidden * self.num_ranks
        ring_acc_output = self._ring_local_data[:actual_data_numel]
        torch.ops.symm_mem.ring_reduce_scatter_unpermute(
            expert_output,
            self._ring_rank_buffers_ptr,
            self._ring_signal_pads_ptr,
            ring_acc_output,
            output,
            handle.abs_scatter_idx.contiguous(),
            handle.global_topk_weights.contiguous(),
            self.rank_idx,
            self.num_ranks,
            iteration,
            -1,
            self._ring_combine_mode,
        )
        return output

    # ------------------------------------------------------------------ #
    #  Staged symmetric-memory implementation                              #
    # ------------------------------------------------------------------ #

    def _unpermute_reducescatter_fusion_staged(
        self,
        expert_output: torch.Tensor,
        handle: SymmHandle,
        output: torch.Tensor,
        num_tokens_per_rank: int,
        split_first: int = _COMBINE_MAX_SPLIT_FIRST,
    ) -> Callable[[], None]:
        """Per-destination unpermute and copy-engine peer pulls; returns the
        function that sums the received partials into ``output``.

        1. For step ``s = 1 .. W-1`` this rank unpermutes the rows of rank
           ``(r + s) % W`` into its workspace slot for that rank, barriers, and
           pulls the slot rank ``(r - s) % W`` filled for it with a D2D copy on
           the backend stream (copy engine), while the next step's unpermute
           runs. The first step may be cut into ``split_first`` row pieces so
           that the first pull starts earlier.
        2. This rank's own rows are unpermuted straight into ``output``.
        3. The returned function sums the received partials into ``output``.
           With two ranks each pulled piece is added once it lands, so the sums
           of the first pieces run under the later pulls; otherwise
           ``sum_reduction`` adds all peers after the last pull.
        """
        W, rank, R = self.num_ranks, self.rank_idx, num_tokens_per_rank
        if R > self.num_max_tokens_per_rank:
            raise ValueError(
                f"num_tokens_per_rank ({R}) exceeds num_max_tokens_per_rank ({self.num_max_tokens_per_rank})"
            )
        copy_stream = self._backend_stream
        send = self._unpermute_send_slots
        if copy_stream is None or send is None or self._unpermute_recv_buf is None:
            raise RuntimeError("staged combine buffers were not initialized")
        scatter_idx = handle.abs_scatter_idx
        weights = handle.global_topk_weights
        peer_slots = self._unpermute_peer_slots
        events = self._unpermute_events
        recv = self._unpermute_recv_buf[: W * R * self.hidden].view(W, R, self.hidden)
        main = torch.xpu.current_stream()
        if R < _COMBINE_SPLIT_MIN_ROWS:
            split_first = 1
        split_first = max(1, min(split_first, _COMBINE_MAX_SPLIT_FIRST))

        # Peers may still read the hidden section (dispatch) or the slots (last combine).
        # Consecutive barriers alternate channels so one never aliases the next.
        channel = 0
        self.workspace.barrier(channel=channel)
        # (source rank, rows, pull-done event) of every piece pulled.
        pulled = []
        for s in range(1, W):
            dst = (rank + s) % W
            src = (rank - s) % W
            parts = split_first if s == 1 else 1
            rows = (R + parts - 1) // parts
            for j in range(parts):
                a, b = j * rows, min(R, (j + 1) * rows)
                if b > a:
                    torch.ops.symm_mem.local_unpermute_copy_(
                        expert_output, scatter_idx, weights, dst * R + a, b - a, send[dst, a:b]
                    )
                channel ^= 1
                self.workspace.barrier(channel=channel)
                if b > a:
                    ev = events[len(pulled)]
                    ev.record(main)
                    with torch.xpu.stream(copy_stream):
                        copy_stream.wait_event(ev)
                        recv[src, a:b].copy_(peer_slots[src][a:b])
                    pulled.append((src, a, b, copy_stream.record_event()))

        if R > 0:
            torch.ops.symm_mem.local_unpermute_copy_(expert_output, scatter_idx, weights, rank * R, R, output)

        def finish() -> None:
            if W == 2:
                # Same rounding as sum_reduction: one peer, added once in FP32.
                for src, a, b, done in pulled:
                    main.wait_event(done)
                    output[a:b].add_(recv[src, a:b])
            else:
                main.wait_stream(copy_stream)
                if R > 0 and W > 1:
                    torch.ops.symm_mem.sum_reduction(recv, output, rank, W)
            # No rank may overwrite its send slots until every peer has pulled.
            self.workspace.barrier(channel=channel ^ 1)

        return finish
