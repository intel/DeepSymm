"""DeepGEMM-style buffer and entry points for Xe3 dispatch + L1 + SiLU.

Supports SwiGLU (SiLU(gate) * up) with BF16 x BF16, FP8 (e4m3, per-32 UE8M0
scales) x FP4 (e2m1, per-32 UE8M0 scales) or FP4 x FP4 (vLLM Xe3 MXFP4).
FP8/FP4 activations are quantized by the caller before dispatch, as in DeepGEMM. This is not a full MoE forward:
L2 and weighted combine are not implemented. GEMM weights and numerics follow
vLLM Xe3, not DeepGEMM's interleaved layout.
"""

from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from ..tools import get_logger, log_memory_allocation, verbose

_logger = get_logger("MegaMoE", "MegaMoE")
_memory_logger = get_logger("[Symmetric memory allocated] deep_symm.mega", "MegaMoE")

__all__ = [
    "SymmBuffer",
    "get_symm_buffer_for_mega_moe",
    "get_token_alignment_for_mega_moe",
    "fp8_fp4_mega_moe",
    "fp4_fp4_mega_moe",
    "bf16_bf16_mega_moe",
    "bf16_mega_moe",
]


# num_max_tokens_per_rank is rounded up to this, like DeepGEMM's block_m LCM alignment.
_TOKEN_ALIGNMENT = 256
# Routing flag area (one uint32 per source rank) and the dispatch row block size.
_ROUTE_FLAG_BYTES = 4096
_ROUTE_BLOCK_M = 64


def get_token_alignment_for_mega_moe() -> int:
    return _TOKEN_ALIGNMENT


def _native():
    from . import _C

    return _C.dispatch_gemm


def _quantize_l2_acts(*args):
    from . import _C_ep_ll

    _C_ep_ll.quantize_l2_acts(*args)


def _routing_native():
    from . import _C_ep_ll

    return _C_ep_ll.routing


def ep_dispatch_ll(
    peers,
    x,
    x_sf,
    topk_idx,
    rank,
    experts_per_rank,
    groups,
    data_offset,
    sf_offset,
    tag,
    scatter=False,
    *,
    indices=None,
    out=None,
    out_sf=None,
):
    """Push MXFP4/MXFP8 (+ UE8M0 scales) or FP16/BF16 into double-buffered peer inboxes.

    ``peers`` holds symmetric region bases. Flags occupy ``phases * ranks * groups`` uint32s;
    data at ``data_offset`` is ``[2, ranks, tokens, row_bytes]`` and scales at
    ``sf_offset`` are ``[2, ranks, tokens, hidden / 32]`` bytes. The slot is ``tag & 1``.
    Own tokens stay in ``x``. Routes contain -1 or valid expert IDs.
    All ranks use matching geometry and increasing tags. Consumers must finish on the
    same stream before the next call. MX scales are UE8M0 bytes or packed int32.
    ``scatter=True`` additionally fills compact ``out`` and row-major ``out_sf``
    from local ``indices [rows, 2]`` (source rank, token), in the supplied row order.
    Eight ranks use 2x4 hierarchy (partner=rank^4), two signal phases, and reserve
    own-source inbox rows for relay masks. Other world sizes use one phase.
    ``groups=0`` picks the work-group count like the all-reduce default: one per 16 KiB of
    ``tokens * row_bytes``, within [4, 32], capped by the flag area; all ranks resolve the same count.
    """
    from . import _C

    _C.ep_dispatch.dispatch_ll(
        peers,
        x,
        x_sf,
        topk_idx,
        rank,
        experts_per_rank,
        groups,
        data_offset,
        sf_offset,
        tag,
        scatter,
        indices,
        out,
        out_sf,
    )


def ep_combine_ll(
    peers,
    input,
    output,
    rank,
    groups,
    data_offset,
    tag,
    local_unpermute=False,
    *,
    row_offsets=None,
    row_indices=None,
    weights=None,
    valid=None,
    slot_hits=None,
    slot_row_indices=None,
):
    """Push partial MoE results back to source ranks and sum in FP32.

    With ``local_unpermute=False``, input is already locally reduced and weighted:
    ``[ranks, tokens, hidden]`` with zero rows for missing contributions.
    Otherwise input is ``[expert_rows, hidden]`` with either CSR ``row_offsets`` /
    ``row_indices`` or the fixed-width ``slot_hits[>= ranks * tokens]`` /
    ``slot_row_indices[>= ranks * tokens, hits_max]`` (the mapping of mega routing; entries past
    ``slot_hits`` are not read) mapping each (source rank, token) to its local expert rows,
    and optional FP32 per-row ``weights``. Output is ``[tokens, hidden]``.
    Input/output are FP16 or BF16. Local sums round into input's dtype
    before the rank-ordered cross-rank sum, as in one-shot reduce-scatter.
    Inbox layout is ``[2, ranks, tokens, hidden]`` after the byte ``data_offset``,
    followed by uint32 row marks ``[2, ranks, tokens]`` that must start zeroed.
    Rows without a contribution (empty CSR ranges) are not pushed. With
    ``local_unpermute=False``, an optional bool ``valid[ranks * tokens]`` (index
    ``dest * tokens + token``) likewise skips rows that are known to be empty.
    Flags, slots, collective call counts and stream ordering match ``ep_dispatch_ll``.
    Eight ranks use 2x4 socket reduction plus partner exchange; socket partials
    round to input's dtype before the final sum, matching hier8 all-reduce.
    ``groups=0`` picks the work-group count from ``tokens * hidden * element_size`` as ``ep_dispatch_ll``.
    """
    from . import _C

    return _C.ep_combine.combine_ll(
        peers,
        input,
        output,
        rank,
        groups,
        data_offset,
        tag,
        local_unpermute,
        row_offsets,
        row_indices,
        weights,
        valid,
        slot_hits,
        slot_row_indices,
    )


_MMA_TYPES = ("bf16xbf16", "fp8xfp4", "fp4xfp4")
_QUANT_MMA_TYPES = ("fp8xfp4", "fp4xfp4")
_SF_BLOCK = 32
_MXFP4_WEIGHT_DTYPES = (torch.uint8, torch.float4_e2m1fn_x2)
_UE8M0_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)


def _is_n_major_scale(sf: torch.Tensor, expected_shape: tuple[int, int, int]) -> bool:
    """Logical shape ``[E, N, K // 32]`` with N-major memory (contiguous after ``transpose(-2, -1)``)."""
    return tuple(sf.shape) == tuple(expected_shape) and sf.transpose(-2, -1).is_contiguous()


class SymmBuffer:
    """Collectively own symmetric inputs, routing and reusable native scratch.

    Fill ``x`` and ``topk_idx`` (``-1`` marks unused slots), then call an entry point on every
    rank. Each call first runs one device routing kernel: ranks exchange a tagged flag, read every
    peer's ``topk_idx`` and build the expert-major row tables without host sync.
    Rows are compact and expert-major, as required by vLLM's grouped GEMM; buffers are sized for
    the worst case and only the first ``sum(counts)`` rows are valid. Synchronize ranks before
    changing inputs; a peer may still be reading them.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
    ):
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        if activation != "swiglu":
            raise ValueError("Only swiglu (SiLU(gate) * up) is supported")
        if mma_type not in _MMA_TYPES:
            raise ValueError(f"mma_type must be one of {_MMA_TYPES}")
        if num_shared_experts not in (0, 1):
            raise ValueError("num_shared_experts must be 0 or 1")
        if mma_type in _QUANT_MMA_TYPES and (hidden % 128 or intermediate_hidden % 16):
            raise ValueError(f"{mma_type} needs hidden divisible by 128 and intermediate_hidden by 16")
        if min(num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden) <= 0:
            raise ValueError("All dimensions must be positive")
        if num_experts % self.num_ranks or num_topk > num_experts:
            raise ValueError("Experts must divide evenly across ranks and num_topk must not exceed experts")
        if hidden % 8 or intermediate_hidden % 8:
            raise ValueError("hidden and intermediate_hidden must be divisible by 8")
        _native()
        num_max_tokens_per_rank = -(-num_max_tokens_per_rank // _TOKEN_ALIGNMENT) * _TOKEN_ALIGNMENT
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.activation = activation
        self.mma_type = mma_type
        # Only the full GC MoE APIs (``*_mega_moe``) use shared experts.
        self.num_shared_experts = num_shared_experts
        self.device = torch.device("xpu", torch.xpu.current_device())
        size = num_max_tokens_per_rank * hidden
        quantized = mma_type in _QUANT_MMA_TYPES
        fp4 = mma_type == "fp4xfp4"
        # FP8/FP4 store tokens (e4m3, or two e2m1 per byte) followed by their
        # UE8M0 scales in one byte buffer.
        dtype = torch.uint8 if quantized else torch.bfloat16
        token_bytes = hidden // 2 if fp4 else hidden
        sf_offset = num_max_tokens_per_rank * token_bytes
        payload_bytes = (sf_offset + size // _SF_BLOCK) if quantized else size * 2
        # Symmetric tail: per-source-rank routing flags, then topk_idx that every peer reads on device.
        self._flags_offset = -(-payload_bytes // 256) * 256
        self._topk_offset = self._flags_offset + _ROUTE_FLAG_BYTES
        # Source-token topk weights follow topk_idx so the routing kernel can read them from peers.
        self._weights_offset = self._topk_offset + num_max_tokens_per_rank * num_topk * 4
        total_bytes = self._weights_offset + num_max_tokens_per_rank * num_topk * 4
        numel = -(-total_bytes // torch.empty((), dtype=dtype).element_size())
        if self.num_ranks == 1:
            self.buffer = torch.zeros(numel, dtype=dtype, device=self.device)
            self.handle = SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
        else:
            # XPU supports the P2P allocator, not the newer MemPool API.
            self.buffer = symm_mem._SymmetricMemory.empty_strided_p2p(
                (numel,), (1,), dtype, self.device, group.group_name
            )
            self.handle = symm_mem._SymmetricMemory.rendezvous(self.buffer)
        raw = self.buffer.view(torch.uint8)
        raw[self._flags_offset : self._topk_offset].zero_()
        raw[self._weights_offset : total_bytes].zero_()
        peer_ptrs = list(self.handle.buffer_ptrs)

        if quantized:
            tokens = self.buffer[:sf_offset].view(num_max_tokens_per_rank, token_bytes)
            # FP4: packed e2m1 uint8 [T, H / 2], low nibble = even K.
            self.x = tokens if fp4 else tokens.view(torch.float8_e4m3fn)
            # DeepGEMM layout: 4 UE8M0 bytes packed per int32, K-major [T, H / 128].
            self.x_sf = (
                self.buffer[sf_offset : sf_offset + size // _SF_BLOCK]
                .view(torch.int32)
                .view(num_max_tokens_per_rank, hidden // 128)
            )
            self._peer_sf_ptrs = _peer_ptr_tensor(peer_ptrs, self.device, sf_offset)
        else:
            self.x = self.buffer[:size].view(num_max_tokens_per_rank, hidden)
            self.x_sf = None
            self._peer_sf_ptrs = None
        topk_bytes = num_max_tokens_per_rank * num_topk * 4
        self.topk_idx = (
            raw[self._topk_offset : self._topk_offset + topk_bytes]
            .view(torch.int32)
            .view(num_max_tokens_per_rank, num_topk)
        )
        self.topk_idx.fill_(-1)
        self.topk_weights = (
            raw[self._weights_offset : total_bytes].view(torch.float32).view(num_max_tokens_per_rank, num_topk)
        )
        self._peer_ptrs = _peer_ptr_tensor(peer_ptrs, self.device)
        # Route tag shared by every collective routing launch (flags compare with >=); must stay monotone.
        self._route_tag = 0
        self._allocate_moe_scratch()
        _debug_symm_memory(self)
        torch.xpu.synchronize()
        if self.num_ranks > 1:
            dist.barrier(group=self.group)

    def _allocate_moe_scratch(self):
        """Combine inbox and L2 scratch for ``num_max_tokens_per_rank``; a call with ``tokens`` uses leading slices.

        The inbox layout depends on ``tokens`` (rows, then marks, at ``data_offset``), so a smaller call
        reinterprets the same bytes; a mark is valid only while it equals the monotonically increasing tag.
        """
        ranks, hidden = self.num_ranks, self.hidden
        max_tokens, device = self.num_max_tokens_per_rank, self.device
        fused = _fused_l2_capable(self)
        offset, groups = 4096, 0
        if fused:
            # One flag per (rank, persistent workgroup) of the fused kernel.
            groups = _l2x_native(self.mma_type).max_workers()
            offset = max(offset, -(-ranks * groups * 4 // 4096) * 4096)
        inbox, handle, peers, offset = _alloc_combine_inbox(self.group, device, ranks, max_tokens, hidden, offset)
        self._moe = SimpleNamespace(
            backend=self,
            inbox=inbox,
            handle=handle,
            peers=peers,
            offset=offset,
            tag=0,
            fused_capable=fused,
            fuse_groups=groups,
            fuse_hits=min(self.num_topk, self.num_experts // ranks),
        )

    def destroy(self):
        """Collectively finish local GPU work before releasing symmetric storage."""
        if self.buffer is not None:
            torch.xpu.synchronize()
            if self.num_ranks > 1:
                dist.barrier(group=self.group)
        self._moe = None
        self._peer_ptrs = self._peer_sf_ptrs = None
        self.x = self.x_sf = self.topk_idx = self.handle = self.buffer = self.group = None
        self.topk_weights = None


def _row_capacity(sym_buffer: SymmBuffer) -> int:
    """Upper bound of expert-major rows received by this rank when every rank sends ``num_max_tokens_per_rank``.

    The routing kernel strides the peers' ``topk_idx`` by ``num_max_tokens_per_rank`` and requires the row
    capacity to cover every source slot, so per-call routing and dispatch tensors are sized for the maximum.
    """
    return (
        sym_buffer.num_ranks
        * sym_buffer.num_max_tokens_per_rank
        * min(sym_buffer.num_topk, sym_buffer.num_experts // sym_buffer.num_ranks)
    )


def _alloc_routing(sym_buffer: SymmBuffer, tokens: int | None = None) -> dict[str, torch.Tensor]:
    """Outputs of the device routing kernel (``_route`` fills them).

    The first ``_ROUTING_KEYS`` are the native kernels' routing arguments; ``scale_desc`` (prefix sums of rows and
    4-padded rows per expert, for ``quantize_l2_acts``), ``row_weights`` (weight of each row's source token /
    expert pair) and ``sf_index`` feed quantize and combine. Rows beyond ``sum(counts)`` are unused.

    ``row_slot`` / ``slot_hits`` / ``slot_row_indices`` map the rows to the combine slots ``source rank * tokens +
    token`` (``tokens`` = this call's tokens per rank, default ``num_max_tokens_per_rank``); ``_route`` writes them
    (see ``mega_routing.hpp``) and the combine kernels consume them.
    """
    ranks, experts = sym_buffer.num_ranks, sym_buffer.num_experts // sym_buffer.num_ranks
    device = sym_buffer.device
    capacity = _row_capacity(sym_buffer)
    quantized = sym_buffer.mma_type in _QUANT_MMA_TYPES
    slots = ranks * sym_buffer.num_max_tokens_per_rank
    return {
        "active_tokens": tokens or sym_buffer.num_max_tokens_per_rank,
        "row_slot": torch.empty(capacity, dtype=torch.int32, device=device),
        "slot_hits": torch.empty(slots, dtype=torch.int32, device=device),
        "slot_row_indices": torch.empty((slots, min(sym_buffer.num_topk, experts)), dtype=torch.int32, device=device),
        "counts": torch.zeros(experts, dtype=torch.int32, device=device),
        "indices": torch.zeros((capacity, 2), dtype=torch.int32, device=device),
        "owner_rows": torch.zeros(capacity + 1, dtype=torch.int32, device=device),
        "dup_list": torch.full((capacity,), -1, dtype=torch.int32, device=device),
        "dup_next": torch.full((capacity,), -1, dtype=torch.int32, device=device),
        "block_need": torch.zeros(-(-capacity // _ROUTE_BLOCK_M), dtype=torch.int32, device=device),
        "scale_desc": torch.zeros((2, experts + 1), dtype=torch.int32, device=device),
        "row_weights": torch.zeros(capacity, dtype=torch.float32, device=device),
        "sf_index": torch.zeros((capacity, 2), dtype=torch.int32, device=device) if quantized else None,
        "scratch": torch.empty(
            _routing_native().scratch_numel(ranks, sym_buffer.num_max_tokens_per_rank, sym_buffer.num_topk, experts),
            dtype=torch.int32,
            device=device,
        ),
    }


_ROUTING_KEYS = ("counts", "indices", "owner_rows", "dup_list", "dup_next", "block_need")


def _native_routing(routing):
    return {key: routing[key] for key in _ROUTING_KEYS}


def _alloc_dispatch(sym_buffer: SymmBuffer, *, alloc_l1_acts: bool = True):
    """``(post_tokens, post_sf, workspace, l1_acts)``: dispatched tokens (+ UE8M0 scales when quantized), the native
    kernel workspace and the BF16 L1 output (``None`` when ``alloc_l1_acts=False``), all ``[capacity, ...]``."""
    device, hidden = sym_buffer.device, sym_buffer.hidden
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    capacity = _row_capacity(sym_buffer)
    if sym_buffer.mma_type in _QUANT_MMA_TYPES:
        fp4 = sym_buffer.mma_type == "fp4xfp4"
        post_tokens = torch.empty(
            (capacity, hidden // 2 if fp4 else hidden), dtype=torch.uint8 if fp4 else torch.float8_e4m3fn, device=device
        )
        # Per-expert padding rows are never consumed; zero them (2^-127).
        post_sf = torch.zeros((capacity + 3 * experts) * (hidden // _SF_BLOCK), dtype=torch.uint8, device=device)
    else:
        post_tokens = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
        post_sf = None
    workspace = torch.zeros(_native().workspace_size(capacity, _ROUTE_BLOCK_M), dtype=torch.uint8, device=device)
    l1_acts = (
        torch.empty((capacity, sym_buffer.intermediate_hidden), dtype=torch.bfloat16, device=device)
        if alloc_l1_acts
        else None
    )
    return post_tokens, post_sf, workspace, l1_acts


def _route(sym_buffer: SymmBuffer, routing: dict[str, torch.Tensor]):
    """Collectively build routing on device (one kernel); inputs must be written before."""
    if sym_buffer.buffer is None:
        raise RuntimeError("SymmBuffer has been destroyed")
    sym_buffer._route_tag += 1
    _routing_native().route(
        sym_buffer._peer_ptrs,
        routing["scratch"],
        routing["counts"],
        routing["indices"],
        routing["owner_rows"],
        routing["dup_list"],
        routing["dup_next"],
        routing["block_need"],
        sym_buffer.rank,
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_topk,
        sym_buffer._topk_offset,
        sym_buffer._flags_offset,
        _ROUTE_BLOCK_M,
        sym_buffer.hidden // _SF_BLOCK,
        sym_buffer._route_tag,
        routing["sf_index"],
        sym_buffer._weights_offset,
        routing["row_weights"],
        routing["scale_desc"],
        routing["active_tokens"],
        routing["row_slot"],
        routing["slot_hits"],
        routing["slot_row_indices"],
    )


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    mma_type: str = "fp8xfp4",
    activation: str = "swiglu",
) -> SymmBuffer:
    return SymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=num_shared_experts,
        mma_type=mma_type,
        activation=activation,
    )


def _ue8m0_bytes(sf: torch.Tensor, shape) -> torch.Tensor:
    """UE8M0 scales as uint8 ``shape`` from packed int32 (4 per word), uint8 or float8_e8m0fnu."""
    if sf.dtype == torch.int32:
        sf = sf.contiguous().view(torch.uint8)
    elif sf.dtype == torch.float8_e8m0fnu:
        sf = sf.view(torch.uint8)
    elif sf.dtype != torch.uint8:
        raise ValueError(f"Weight scales must be UE8M0: int32 (packed), uint8 or float8_e8m0fnu, got {sf.dtype}")
    if tuple(sf.shape) != tuple(shape):
        raise ValueError(f"Weight scales must hold {list(shape)} UE8M0 values")
    return sf


def _prepack_mxfp4(weight: torch.Tensor) -> torch.Tensor:
    """vLLM's MXFP4 prepack (prepack_xe3_grouped_gemm_weight(..., "mxfp4"), group 1).

    Lays out each expert's K-dense [N, K/2] e2m1 bytes as the DPAS B register
    image [K/64][N/16][8][16] dwords.
    """
    experts, n, half_k = weight.shape
    k = 2 * half_k
    dwords = weight.contiguous().view(torch.int32)
    packed = dwords.view(experts, n // 16, 16, k // 64, 8).permute(0, 3, 1, 4, 2).contiguous()
    return packed.view(torch.uint8).view(experts, n, half_k)


def _prepack_w4a8(weight: torch.Tensor) -> torch.Tensor:
    """vLLM's W4A8 prepack (prepack_xe3_grouped_gemm_weight(..., "w4a8"), group 1).

    The MXFP4 register image with each dword's bits re-placed for the kernel's
    in-register e2m1 -> e4m3 conversion (SYCL-TLA PR #1442).
    """
    experts, n, half_k = weight.shape
    raw = _prepack_mxfp4(weight)
    nibbles = torch.stack((raw & 0xF, raw >> 4), dim=-1).view(-1, 8)
    lo, hi = nibbles[:, :4], nibbles[:, 4:]
    placed = ((lo & 0x8) << 4) | ((lo & 0x7) << 2) | ((hi & 0x8) << 2) | ((hi & 0x4) << 4) | (hi & 0x3)
    return placed.contiguous().view(experts, n, half_k)


def transform_weights_for_mega_moe_l1(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = "swiglu",
    mma_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert FP4 L1 weights to the vLLM Xe3 gate/up layout.

    BF16 weights use ``transform_weights_for_mega_moe``.

    FP4: ``(weights, scales)`` as produced by DeepGEMM's
    ``per_token_cast_to_fp4(..., use_ue8m0=True, gran_k=32)`` per expert,
    before DeepGEMM's own ``transform_weights_for_mega_moe``: e2m1 weights
    ``[experts, 2I, H/2]`` (int8/uint8/float4_e2m1fn_x2, low nibble = even K)
    and UE8M0 scales ``[experts, 2I, H/32]`` (uint8/e8m0) or packed int32
    ``[experts, 2I, H/128]``. Returns the prepacked uint8 weights
    ``[experts, 2I, H/2]`` and uint8 scales with the logical shape ``[experts, 2I, H/32]`` and N-major memory
    (``scales.transpose(-2, -1)`` is contiguous).

    The prepack depends on the activation: ``mma_type='fp8xfp4'`` (default for
    tuples) uses vLLM's W4A8 layout, ``'fp4xfp4'`` its MXFP4 layout.

    Gate rows/columns precede up: do not apply DeepGEMM's gate/up
    interleaving, which is incompatible with the vLLM gate-up tile.
    """
    if not isinstance(l1_weights, tuple) or activation != "swiglu" or len(l1_weights) != 2:
        raise ValueError("FP4 l1_weights must be a (weights, scales) tuple for swiglu")
    mma_type = mma_type or "fp8xfp4"
    if mma_type not in _QUANT_MMA_TYPES:
        raise ValueError(f"FP4 l1_weights need mma_type in {_QUANT_MMA_TYPES}")
    weight, sf = l1_weights
    if weight.dtype not in (torch.int8, torch.uint8, torch.float4_e2m1fn_x2) or weight.ndim != 3:
        raise ValueError("FP4 weights must be packed e2m1 [experts, 2I, H/2]")
    experts, n, half_k = weight.shape
    if min(weight.shape) <= 0 or n % 32 or (2 * half_k) % 128:
        raise ValueError("FP4 weights need I divisible by 16 and H divisible by 128")
    sf = _ue8m0_bytes(sf, (experts, n, 2 * half_k // _SF_BLOCK))
    weight = weight.contiguous().view(torch.uint8)
    prepack = _prepack_mxfp4 if mma_type == "fp4xfp4" else _prepack_w4a8
    # Keep the logical shape [E, N, K // 32] with N-major memory (vLLM's XPUGroupedGemmExperts convention).
    return prepack(weight), sf.transpose(-2, -1).contiguous().transpose(-2, -1)


def transform_weights_for_mega_moe_l2(
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    mma_type: str = "fp8xfp4",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert FP4 L2 weights to the vLLM Xe3 grouped-GEMM layout.

    ``(weights, scales)``: e2m1 weights ``[experts, H, I/2]`` (low nibble = even K) and UE8M0
    scales ``[experts, H, I/32]`` (uint8/e8m0) or packed int32 ``[experts, H, I/128]``.
    Returns the prepacked uint8 weights ``[experts, H, I/2]`` and uint8 scales with the logical shape
    ``[experts, H, I/32]`` and N-major memory. ``mma_type`` selects the prepack as in ``transform_weights_for_mega_moe_l1``
    (``'fp8xfp4'``: W4A8 layout, ``'fp4xfp4'``: MXFP4 layout).
    """
    if not isinstance(l2_weights, tuple) or len(l2_weights) != 2:
        raise ValueError("FP4 l2_weights must be a (weights, scales) tuple")
    if mma_type not in _QUANT_MMA_TYPES:
        raise ValueError(f"FP4 l2_weights need mma_type in {_QUANT_MMA_TYPES}")
    weight, sf = l2_weights
    if weight.dtype not in (torch.int8, torch.uint8, torch.float4_e2m1fn_x2) or weight.ndim != 3:
        raise ValueError("FP4 weights must be packed e2m1 [experts, H, I/2]")
    experts, n, half_k = weight.shape
    if min(weight.shape) <= 0 or n % 16 or (2 * half_k) % 64:
        raise ValueError("FP4 L2 weights need H divisible by 16 and I divisible by 64")
    sf = _ue8m0_bytes(sf, (experts, n, 2 * half_k // _SF_BLOCK))
    weight = weight.contiguous().view(torch.uint8)
    prepack = _prepack_mxfp4 if mma_type == "fp4xfp4" else _prepack_w4a8
    # Keep the logical shape [E, N, K // 32] with N-major memory (vLLM's XPUGroupedGemmExperts convention).
    return prepack(weight), sf.transpose(-2, -1).contiguous().transpose(-2, -1)


def _check_weights(weights, sym_buffer):
    shape = (sym_buffer.num_experts // sym_buffer.num_ranks, sym_buffer.hidden, 2 * sym_buffer.intermediate_hidden)
    if (
        weights.shape != shape
        or weights.dtype != torch.bfloat16
        or weights.device != sym_buffer.device
        or not weights.is_contiguous()
    ):
        raise ValueError("L1 weights must be contiguous BF16 [local_experts, H, 2I] on the buffer's XPU")


def _check_fp8_buffer(sym_buffer, mma_type="fp8xfp4"):
    if sym_buffer.mma_type != mma_type:
        raise ValueError(f"sym_buffer must be created with mma_type='{mma_type}'")


def _check_bf16_buffer(sym_buffer):
    if sym_buffer.mma_type != "bf16xbf16":
        raise ValueError("sym_buffer must be created with mma_type='bf16xbf16'")


def _check_fp4_weights(l1_weights, sym_buffer):
    if not isinstance(l1_weights, tuple) or len(l1_weights) != 2:
        raise ValueError("l1_weights must be the (weights, scales) tuple from transform_weights_for_mega_moe_l1")
    weight, sf = l1_weights
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    n, k = 2 * sym_buffer.intermediate_hidden, sym_buffer.hidden
    shape = (experts, n, k // 2)
    if (
        weight.shape != shape
        or weight.dtype not in _MXFP4_WEIGHT_DTYPES
        or weight.device != sym_buffer.device
        or not weight.is_contiguous()
    ):
        raise ValueError(f"FP4 L1 weights must be contiguous uint8/float4_e2m1fn_x2 {list(shape)} on the buffer's XPU")
    sf_shape = (experts, n, k // _SF_BLOCK)
    if sf.dtype not in _UE8M0_SCALE_DTYPES or sf.device != sym_buffer.device or not _is_n_major_scale(sf, sf_shape):
        raise ValueError(
            f"FP4 L1 scales must be N-major uint8/float8_e8m0fnu {list(sf_shape)} "
            "(contiguous when transposed on the last two dims) on the buffer's XPU"
        )


def _fp8_routing(sym_buffer, routing):
    return dict(
        **_native_routing(routing),
        peer_ptrs=sym_buffer._peer_ptrs,
        peer_sf_ptrs=sym_buffer._peer_sf_ptrs,
        sf_index=routing["sf_index"],
        block_m=_ROUTE_BLOCK_M,
    )


def _fp8_dispatch(post_tokens, post_sf, workspace, sym_buffer: SymmBuffer, routing):
    """Test-only: route, dispatch FP8 tokens into ``post_tokens`` and scales into ``post_sf``."""
    _route(sym_buffer, routing)
    _check_fp8_buffer(sym_buffer)
    _native().dispatch_fp8(post_tokens, post_sf, workspace, **_fp8_routing(sym_buffer, routing))


def _fp8_fp4_l1_silu(
    y,
    l1_weights,
    post_tokens,
    post_sf,
    workspace,
    sym_buffer: SymmBuffer,
    routing,
    *,
    output_sf: torch.Tensor | None = None,
    routed_rows: int = 0,
):
    """Test-only: run vLLM's standalone W4A8 gate/up launcher on ``post_tokens``."""
    _check_fp8_buffer(sym_buffer)
    _check_fp4_weights(l1_weights, sym_buffer)
    _native().l1_silu_fp8_fp4(
        *l1_weights,
        post_tokens,
        post_sf,
        y,
        workspace,
        routing["counts"],
        block_m=_ROUTE_BLOCK_M,
        output_sf=output_sf,
        routed_rows=routed_rows,
    )


def _bf16_dispatch(post_tokens, workspace, sym_buffer: SymmBuffer, routing):
    """Test-only: route and dispatch into compact expert-major ``post_tokens`` (one native launch)."""
    _route(sym_buffer, routing)
    _check_bf16_buffer(sym_buffer)
    _native().dispatch(
        post_tokens, workspace, **_native_routing(routing), peer_ptrs=sym_buffer._peer_ptrs, block_m=_ROUTE_BLOCK_M
    )


def bf16_mega_dispatch_l1_silu(
    y: torch.Tensor,
    l1_weights: torch.Tensor,
    post_tokens: torch.Tensor,
    workspace: torch.Tensor,
    sym_buffer: SymmBuffer,
    routing: dict[str, torch.Tensor],
    *,
    activation_clamp: float | None = None,
):
    """Route, then run dispatch + L1 + SiLU*up in one kernel; ``y`` is [expert_rows, I].

    ``routing``, ``post_tokens``, ``workspace`` and ``y`` are per-call tensors from ``_alloc_routing`` and
    ``_alloc_dispatch``.
    """
    _route(sym_buffer, routing)
    _check_bf16_buffer(sym_buffer)
    _check_weights(l1_weights, sym_buffer)
    _native().mega_dispatch_l1_silu(
        l1_weights,
        post_tokens,
        y,
        workspace,
        **_native_routing(routing),
        peer_ptrs=sym_buffer._peer_ptrs,
        block_m=_ROUTE_BLOCK_M,
        **({} if activation_clamp is None else {"activation_clamp": activation_clamp}),
    )


def fp8_fp4_mega_dispatch_l1_silu(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    post_tokens: torch.Tensor,
    post_sf: torch.Tensor,
    workspace: torch.Tensor,
    sym_buffer: SymmBuffer,
    routing: dict[str, torch.Tensor],
    *,
    activation_clamp: float | None = None,
    output_sf: torch.Tensor | None = None,
    routed_rows: int = 0,
):
    """Route, then run FP8 dispatch + W4A8 L1 + SiLU*up in one kernel; ``y`` is BF16 [expert_rows, I]
    or FP8 with ``output_sf`` when fused output quantization is requested.

    ``sym_buffer`` must use ``mma_type='fp8xfp4'`` with ``x``/``x_sf`` filled
    by the caller (e.g. DeepGEMM's ``per_token_cast_to_fp8(x, use_ue8m0=True,
    gran_k=32, use_packed_ue8m0=True)``). ``l1_weights`` is the tuple returned
    by ``transform_weights_for_mega_moe_l1((weights, scales))``. ``routing``, ``post_tokens``,
    ``post_sf``, ``workspace`` and ``y`` are per-call tensors from ``_alloc_routing`` and ``_alloc_dispatch``.
    """
    _route(sym_buffer, routing)
    _check_fp8_buffer(sym_buffer)
    _check_fp4_weights(l1_weights, sym_buffer)
    _native().mega_dispatch_l1_silu_fp8_fp4(
        *l1_weights,
        post_tokens,
        post_sf,
        y,
        workspace,
        **_fp8_routing(sym_buffer, routing),
        **({} if activation_clamp is None else {"activation_clamp": activation_clamp}),
        output_sf=output_sf,
        routed_rows=routed_rows,
    )


def _bf16_l1_silu(y, l1_weights, post_tokens, workspace, sym_buffer: SymmBuffer, routing):
    """Test-only: run vLLM's standalone BF16 gate/up launcher on ``post_tokens``."""
    _check_bf16_buffer(sym_buffer)
    _check_weights(l1_weights, sym_buffer)
    _native().l1_silu(l1_weights, post_tokens, y, workspace, routing["counts"], block_m=_ROUTE_BLOCK_M)


def _fp4_dispatch(post_tokens, post_sf, workspace, sym_buffer: SymmBuffer, routing):
    """Test-only: route, dispatch packed FP4 tokens into ``post_tokens`` and scales into ``post_sf``."""
    _route(sym_buffer, routing)
    _check_fp8_buffer(sym_buffer, "fp4xfp4")
    _native().dispatch_fp4(post_tokens, post_sf, workspace, **_fp8_routing(sym_buffer, routing))


def _fp4_fp4_l1_silu(
    y,
    l1_weights,
    post_tokens,
    post_sf,
    workspace,
    sym_buffer: SymmBuffer,
    routing,
    *,
    output_sf: torch.Tensor | None = None,
    routed_rows: int = 0,
):
    """Test-only: run vLLM's standalone MXFP4 gate/up launcher on ``post_tokens``."""
    _check_fp8_buffer(sym_buffer, "fp4xfp4")
    _check_fp4_weights(l1_weights, sym_buffer)
    _native().l1_silu_fp4_fp4(
        *l1_weights,
        post_tokens,
        post_sf,
        y,
        workspace,
        routing["counts"],
        block_m=_ROUTE_BLOCK_M,
        output_sf=output_sf,
        routed_rows=routed_rows,
    )


def fp4_fp4_mega_dispatch_l1_silu(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    post_tokens: torch.Tensor,
    post_sf: torch.Tensor,
    workspace: torch.Tensor,
    sym_buffer: SymmBuffer,
    routing: dict[str, torch.Tensor],
    *,
    activation_clamp: float | None = None,
    output_sf: torch.Tensor | None = None,
    routed_rows: int = 0,
):
    """Route, then run FP4 dispatch + MXFP4 L1 + SiLU*up in one kernel; ``y`` is BF16 [expert_rows, I]
    or packed FP4 with ``output_sf`` when fused output quantization is requested.

    ``sym_buffer`` must use ``mma_type='fp4xfp4'`` with ``x`` (packed e2m1
    uint8 ``[T, H/2]``, low nibble = even K) and ``x_sf`` (packed UE8M0 int32
    ``[T, H/128]``) filled by the caller, e.g. from DeepGEMM's
    ``per_token_cast_to_fp4(x, use_ue8m0=True, gran_k=32)``. ``l1_weights`` is
    the tuple returned by ``transform_weights_for_mega_moe_l1((weights, scales),
    mma_type='fp4xfp4')``. The GEMM is vLLM Xe3's MXFP4 gate/up kernel. ``routing``, ``post_tokens``,
    ``post_sf``, ``workspace`` and ``y`` are per-call tensors from ``_alloc_routing`` and ``_alloc_dispatch``.
    """
    _route(sym_buffer, routing)
    _check_fp8_buffer(sym_buffer, "fp4xfp4")
    _check_fp4_weights(l1_weights, sym_buffer)
    _native().mega_dispatch_l1_silu_fp4_fp4(
        *l1_weights,
        post_tokens,
        post_sf,
        y,
        workspace,
        **_fp8_routing(sym_buffer, routing),
        **({} if activation_clamp is None else {"activation_clamp": activation_clamp}),
        output_sf=output_sf,
        routed_rows=routed_rows,
    )


def _peer_ptr_tensor(ptrs, device, byte_offset=0) -> torch.Tensor:
    """Device int64 tensor of every rank's pointer (+ ``byte_offset``); addresses wrap to signed int64 for the kernels."""
    return torch.tensor(
        [ctypes.c_int64(int(ptr) + byte_offset).value for ptr in ptrs], dtype=torch.int64, device=device
    )


def _debug_symm_memory(sym_buffer):
    """DEEP_SYMM_DEBUG=1: symmetric allocations of this rank."""
    if not verbose:
        return
    moe = sym_buffer._moe
    log_memory_allocation(
        _memory_logger, "mega.buffer(x, x_sf, flags, topk_idx, topk_weights)", sym_buffer.buffer.nbytes
    )
    log_memory_allocation(_memory_logger, "mega.combine_inbox", moe.inbox.nbytes)
    _logger.debug(
        "rank=%d ranks=%d mma_type=%s experts=%d max_tokens=%d topk=%d hidden=%d intermediate=%d",
        sym_buffer.rank,
        sym_buffer.num_ranks,
        sym_buffer.mma_type,
        sym_buffer.num_experts,
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_topk,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
    )


def _debug_args(sym_buffer, name, **kwargs):
    """DEEP_SYMM_DEBUG=1: arguments received by a mega MoE entry point."""
    if not verbose:
        return

    def describe(value):
        if isinstance(value, torch.Tensor):
            return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
        if isinstance(value, (tuple, list)):
            return "(" + ", ".join(describe(v) for v in value) + ")"
        return repr(value)

    body = ", ".join(f"{key}={describe(value)}" for key, value in kwargs.items())
    _logger.debug("rank=%d %s: %s", sym_buffer.rank, name, body)


def _alloc_combine_inbox(group, device, ranks, tokens, hidden, offset=4096):
    """Symmetric BF16 combine inbox: flags, ``[2, ranks, tokens, hidden]`` rows, then zeroed row marks."""
    marks = offset + 2 * ranks * tokens * hidden * 2
    size = marks + 2 * ranks * tokens * 4
    handle = None
    if ranks == 1:
        inbox = torch.zeros(size, dtype=torch.uint8, device=device)
        ptrs = [inbox.data_ptr()]
    else:
        inbox = symm_mem._SymmetricMemory.empty_strided_p2p((size,), (1,), torch.uint8, device, group.group_name)
        handle = symm_mem._SymmetricMemory.rendezvous(inbox)
        ptrs = handle.buffer_ptrs
        inbox[:offset].zero_()
        inbox[marks:].zero_()
    peers = _peer_ptr_tensor(ptrs, device)
    return inbox, handle, peers, offset


def _check_quant_l2_weights(l1_weights, l2_weights, sym_buffer, device):
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    hidden, intermediate = sym_buffer.hidden, sym_buffer.intermediate_hidden
    if any(not isinstance(pair, tuple) or len(pair) != 2 for pair in (l1_weights, l2_weights)):
        raise ValueError("weights must be (weights, scales) tuples from transform_weights_for_mega_moe_l1 / _l2")
    for tensor, shape in (
        (l1_weights[0], (experts, 2 * intermediate, hidden // 2)),
        (l2_weights[0], (experts, hidden, intermediate // 2)),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype not in _MXFP4_WEIGHT_DTYPES
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Quantized weights must be contiguous uint8/float4_e2m1fn_x2 {shape} on y's XPU")
    for sf, shape in (
        (l1_weights[1], (experts, 2 * intermediate, hidden // _SF_BLOCK)),
        (l2_weights[1], (experts, hidden, intermediate // _SF_BLOCK)),
    ):
        if sf.dtype not in _UE8M0_SCALE_DTYPES or sf.device != device or not _is_n_major_scale(sf, shape):
            raise ValueError(
                f"Quantized scales must be N-major uint8/float8_e8m0fnu {shape} "
                "(contiguous when transposed on the last two dims) on y's XPU"
            )


def _l2_combine(sym_buffer, context, routing, l2_out, y, tokens):
    slots = sym_buffer.num_ranks * tokens
    context.tag += 1
    ep_combine_ll(
        context.peers,
        l2_out,
        y,
        sym_buffer.rank,
        0,
        context.offset,
        context.tag,
        local_unpermute=True,
        slot_hits=routing["slot_hits"][:slots],
        slot_row_indices=routing["slot_row_indices"][:slots],
        weights=routing["row_weights"],
    )


def _full_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    mma_type,
    shared_l1_weights,
    shared_l2_weights,
    cumulative_local_expert_recv_stats,
    recipe,
    activation,
    activation_clamp,
    fast_math,
    weight_prepacked=True,
):
    """Dispatch + L1 + SiLU*up (one kernel), quantize, quantized grouped-GEMM L2, weighted combine.

    L2 + combine run as one fused kernel when ``_use_fused_l2`` allows it.
    """
    _debug_args(
        sym_buffer,
        f"{mma_type} mega_moe",
        y=y,
        l1_weights=l1_weights,
        l2_weights=l2_weights,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        recipe=recipe,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        weight_prepacked=weight_prepacked,
    )
    if not weight_prepacked:
        raise NotImplementedError("Only prepacked (DPAS B register image) weights are supported")
    if fast_math:
        raise NotImplementedError("Only fast_math=False (exact SiLU) is supported")
    if shared_l1_weights is not None or shared_l2_weights is not None or sym_buffer.num_shared_experts:
        raise NotImplementedError("Shared experts are not supported")
    if cumulative_local_expert_recv_stats is not None:
        raise NotImplementedError("Cumulative receive statistics are not supported")
    if recipe != (1, 1, 32) or activation != "swiglu":
        raise NotImplementedError("Only recipe=(1,1,32) and swiglu are supported")
    if sym_buffer.mma_type != mma_type:
        raise ValueError(f"sym_buffer must use mma_type='{mma_type}'")
    tokens = y.size(0) if y.ndim == 2 else 0
    if not 1 <= tokens <= sym_buffer.num_max_tokens_per_rank:
        raise ValueError(f"y must have 1..{sym_buffer.num_max_tokens_per_rank} rows, got shape {tuple(y.shape)}")
    if (
        y.shape != (tokens, sym_buffer.hidden)
        or y.dtype != torch.bfloat16
        or y.device != sym_buffer.device
        or not y.is_contiguous()
    ):
        raise ValueError(f"y must be contiguous BF16 {(tokens, sym_buffer.hidden)} on the buffer's XPU")
    if sym_buffer.intermediate_hidden % 64:
        raise ValueError("Quantized L2 needs intermediate_hidden divisible by 64")
    _check_quant_l2_weights(l1_weights, l2_weights, sym_buffer, y.device)
    fp4 = mma_type == "fp4xfp4"
    context = sym_buffer._moe
    routing = _alloc_routing(sym_buffer, tokens)
    scratch = _l2_scratch(sym_buffer)
    routed_rows = tokens * sym_buffer.num_ranks * sym_buffer.num_topk
    clamp = activation_clamp is not None and activation_clamp > 0.0
    inter = sym_buffer.intermediate_hidden
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    post_tokens, post_sf, workspace, _ = _alloc_dispatch(sym_buffer, alloc_l1_acts=False)
    fuse_quant = os.environ.get("DEEPSYMM_MEGA_FUSED_L1_QUANT", "1") != "0" and inter % 32 == 0
    if fuse_quant:
        if fp4:
            half = (
                ((sym_buffer.hidden + 31) // 32) % 16 == 0
                and (post_sf.data_ptr() & 63) == 0
                and (l1_weights[1].data_ptr() & 63) == 0
                and inter % 64 == 0
                and inter % 128 != 0
                and routed_rows >= experts * 128
            )
            if half:
                fuse_quant = (scratch.l2_q.data_ptr() & 15) == 0
            else:
                fuse_quant = (not clamp) and (scratch.l2_q.data_ptr() & 63) == 0
        else:
            fuse_quant = (scratch.l2_q.data_ptr() & 15) == 0
    if fuse_quant:
        (fp4_fp4_mega_dispatch_l1_silu if fp4 else fp8_fp4_mega_dispatch_l1_silu)(
            scratch.l2_q,
            l1_weights,
            post_tokens,
            post_sf,
            workspace,
            sym_buffer,
            routing,
            activation_clamp=activation_clamp,
            output_sf=scratch.l2_sf,
            routed_rows=routed_rows,
        )
    else:
        l1_acts = torch.empty((_row_capacity(sym_buffer), inter), dtype=torch.bfloat16, device=sym_buffer.device)
        (fp4_fp4_mega_dispatch_l1_silu if fp4 else fp8_fp4_mega_dispatch_l1_silu)(
            l1_acts,
            l1_weights,
            post_tokens,
            post_sf,
            workspace,
            sym_buffer,
            routing,
            activation_clamp=activation_clamp,
            routed_rows=routed_rows,
        )
        _quantize_l2_acts(l1_acts, routing["scale_desc"], scratch.l2_q, scratch.l2_sf, fp4)
    if _use_fused_l2(sym_buffer, tokens):
        _fused_l2_combine(sym_buffer, context, routing, scratch, l2_weights, y, tokens)
    else:
        _native().l2_forward_quant(
            scratch.l2_q,
            scratch.l2_sf,
            *l2_weights,
            routing["counts"],
            scratch.l2_out,
            fp4,
            tokens * sym_buffer.num_ranks,
        )
        _l2_combine(sym_buffer, context, routing, scratch.l2_out, y, tokens)


def fp8_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = False,
    weight_prepacked: bool = True,
):
    """Full routed MoE, writing BF16 y[source_tokens,H]; returns GPU error status.

    DeepGEMM argument order, but use DeepSymm GC-prepacked weights, not DeepGEMM's
    interleaved layout. Both routed GEMMs use W4A8: caller MXFP8 inputs and their
    scales are preserved, and SwiGLU outputs are quantized to MXFP8 for L2. L2, the local weighted
    unpermute and the combine run as one kernel under the same conditions as ``fp4_fp4_mega_moe``
    (without its ``intermediate_hidden >= 1280`` limit).
    The first call initializes persistent collective scratch;
    subsequent calls contain no host preparation/synchronization. At most 16 global
    source tokens are supported. Receive statistics are unsupported.

    ``weight_prepacked``: weights are in the prepacked DPAS B register-image layout;
    ``False`` (unprepacked weights) is not supported yet.

    Shared experts: create ``sym_buffer`` with ``num_shared_experts=n`` and prepack with
    ``transform_weights_for_mega_moe(l1, l2, shared_l1, shared_l2)``; pass ``w[:E]`` as
    ``l*_weights`` and ``w[E:]`` as ``shared_l*_weights``. Shared weights are MXFP4 and
    run on this rank's tokens with weight 1, so ``y = combine(routed) + shared(x)``.
    """
    return _full_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        "fp8xfp4",
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        recipe,
        activation,
        activation_clamp,
        fast_math,
        weight_prepacked,
    )


def fp4_fp4_mega_moe(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: SymmBuffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = False,
    weight_prepacked: bool = True,
):
    """Full MXFP4 routed MoE; shape, limits and GPU status match fp8_fp4_mega_moe.

    L2, the local weighted unpermute and the combine run as one kernel (``deep_symm.mega._C.l2x``)
    when ``hidden % 512 == 0``, ``intermediate_hidden >= 1280``, a token hits at most 8 local
    experts; otherwise (or with ``DEEPSYMM_MEGA_FUSED_L2=0``) L2 and
    ``ep_combine_ll`` run separately.
    """
    return _full_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        "fp4xfp4",
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        recipe,
        activation,
        activation_clamp,
        fast_math,
        weight_prepacked,
    )


def _l2x_native(mma_type):
    """The fused L2 + unpermute + combine kernel (``csrc/modules/mega/l2x.cpp``) for ``mma_type``: ``_C.l2x`` (MXFP4)
    or ``_C_l2x_w4a8`` (W4A8, linked with other IGC options)."""
    if mma_type == "fp4xfp4":
        from . import _C

        return _C.l2x
    from . import _C_l2x_w4a8

    return _C_l2x_w4a8


# Fused-L2 limits (csrc/modules/mega/l2x.cpp, GreedyFuse in grouped_gemm/xe_3): hits a slot and the MXFP4 w2 prefill kernel's minimum K.
_L2X_MAX_HITS = 8
_L2X_MIN_K = 1280


def _fused_l2_capable(sym_buffer):
    """Whether the fused L2 + local unpermute + combine kernel can run for this buffer at some token count."""
    if os.environ.get("DEEPSYMM_MEGA_FUSED_L2", "1") == "0" or sym_buffer.mma_type not in _QUANT_MMA_TYPES:
        return False
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    # The MXFP4 w2 prefill kernel needs K >= _L2X_MIN_K; W4A8 has no such limit.
    min_k = _L2X_MIN_K if sym_buffer.mma_type == "fp4xfp4" else 64
    if (
        sym_buffer.hidden % 512
        or sym_buffer.intermediate_hidden < min_k
        or min(sym_buffer.num_topk, experts) > _L2X_MAX_HITS
    ):
        return False
    return True


def _use_fused_l2(sym_buffer, tokens):
    """L2 + local unpermute + combine as one ``_C.l2x`` kernel (DEEPSYMM_MEGA_FUSED_L2=0 disables)."""
    return sym_buffer._moe.fused_capable


def _l2_scratch(sym_buffer):
    """Per-call L2 operands, row-aligned with the dispatch tensors of ``_alloc_dispatch`` (local, not symmetric)."""
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    rows = _row_capacity(sym_buffer)
    device = sym_buffer.device
    scratch = SimpleNamespace(l2_out=torch.empty((rows, sym_buffer.hidden), dtype=torch.bfloat16, device=device))
    if sym_buffer.mma_type in _QUANT_MMA_TYPES:
        intermediate = sym_buffer.intermediate_hidden
        width = intermediate // 2 if sym_buffer.mma_type == "fp4xfp4" else intermediate
        scratch.l2_q = torch.empty((rows, width), dtype=torch.uint8, device=device)
        # Each expert's row segment is padded to 4 rows (packed UE8M0), so up to 3 extra rows per expert.
        scratch.l2_sf = torch.zeros(
            (rows + 3 * experts) * (intermediate // _SF_BLOCK), dtype=torch.uint8, device=device
        )
    return scratch


_DUMP_L2_COMBINE_SEEN = 0
_DUMP_L2_COMBINE_SAVED = 0


def _maybe_dump_l2_combine(sym_buffer, context, routing, scratch, l2_weights, tokens):
    """Optional env-gated dump of L2+combine routing & metadata for offline replay.

    Env vars:
      - ``DEEPSYMM_DUMP_L2_COMBINE_DIR``: output directory (unset/empty disables).
      - ``DEEPSYMM_DUMP_L2_COMBINE_MIN_TOKENS``: skip calls with ``tokens < N`` (default 1).
      - ``DEEPSYMM_DUMP_L2_COMBINE_SKIP``: matching calls to skip before saving (default 0).
      - ``DEEPSYMM_DUMP_L2_COMBINE_MAX``: max calls to save per rank (default 1).
    """
    global _DUMP_L2_COMBINE_SEEN, _DUMP_L2_COMBINE_SAVED
    dump_dir = os.environ.get("DEEPSYMM_DUMP_L2_COMBINE_DIR", "")
    if not dump_dir:
        return
    min_tokens = int(os.environ.get("DEEPSYMM_DUMP_L2_COMBINE_MIN_TOKENS", "1"))
    if tokens < min_tokens:
        return
    skip = int(os.environ.get("DEEPSYMM_DUMP_L2_COMBINE_SKIP", "0"))
    max_dumps = int(os.environ.get("DEEPSYMM_DUMP_L2_COMBINE_MAX", "1"))
    if _DUMP_L2_COMBINE_SAVED >= max_dumps:
        return
    idx = _DUMP_L2_COMBINE_SEEN
    _DUMP_L2_COMBINE_SEEN += 1
    if idx < skip:
        return

    call_id = _DUMP_L2_COMBINE_SAVED
    _DUMP_L2_COMBINE_SAVED += 1

    ranks = sym_buffer.num_ranks
    slots = ranks * tokens
    torch.xpu.synchronize()
    counts_cpu = routing["counts"].detach().cpu().contiguous()
    rows = int(counts_cpu.sum().item())
    w2, w2_scale = l2_weights
    payload = {
        "rank": sym_buffer.rank,
        "ranks": ranks,
        "tokens": tokens,
        "num_max_tokens_per_rank": sym_buffer.num_max_tokens_per_rank,
        "slots": slots,
        "rows": rows,
        "row_capacity": _row_capacity(sym_buffer),
        "num_experts": sym_buffer.num_experts,
        "local_experts": sym_buffer.num_experts // ranks,
        "topk": sym_buffer.num_topk,
        "fuse_hits": context.fuse_hits,
        "hidden": sym_buffer.hidden,
        "intermediate_hidden": sym_buffer.intermediate_hidden,
        "mma_type": sym_buffer.mma_type,
        "fp4": sym_buffer.mma_type == "fp4xfp4",
        "counter_stride": 16,
        "m_hint": tokens * ranks,
        "fuse_groups": context.fuse_groups,
        "data_offset": context.offset,
        "l2_q_shape": tuple(scratch.l2_q.shape),
        "l2_sf_shape": tuple(scratch.l2_sf.shape),
        "l2_out_shape": tuple(scratch.l2_out.shape),
        "w2_shape": tuple(w2.shape),
        "w2_dtype": str(w2.dtype),
        "w2_scale_shape": tuple(w2_scale.shape),
        "w2_scale_stride": tuple(w2_scale.stride()),
        "w2_scale_dtype": str(w2_scale.dtype),
        "counts": counts_cpu,
        "dest": routing["row_slot"][:rows].detach().cpu().contiguous(),
        "hits": routing["slot_hits"][:slots].detach().cpu().contiguous(),
        "table": routing["slot_row_indices"][:slots].detach().cpu().contiguous(),
        "row_weights": routing["row_weights"][:rows].detach().cpu().contiguous(),
        "topk_idx": sym_buffer.topk_idx[:tokens].detach().cpu().contiguous(),
        "topk_weights": sym_buffer.topk_weights[:tokens].detach().cpu().contiguous(),
    }
    os.makedirs(dump_dir, exist_ok=True)
    out_path = os.path.join(dump_dir, f"call{call_id:04d}_rank{sym_buffer.rank}.pt")
    torch.save(payload, out_path)
    _logger.info(
        "Dumped L2+combine meta/routing to %s (tokens=%d, rows=%d, slots=%d)",
        out_path,
        tokens,
        rows,
        slots,
    )


def _fused_l2_combine(sym_buffer, context, routing, scratch, l2_weights, y, tokens):
    """MXFP4 (fp4xfp4) or W4A8 (fp8xfp4) L2 whose owner workgroups sum each (source rank, token)'s weighted rows,
    push them into the source's combine inbox and, after every rank's flags, reduce the received rows into ``y``
    (same sums as ``_l2_combine``)."""
    _maybe_dump_l2_combine(sym_buffer, context, routing, scratch, l2_weights, tokens)
    ranks = sym_buffer.num_ranks
    slots = ranks * tokens
    device = y.device
    # Word 0 of each slot's 64 B line is its arrival count / owner mark.
    counters = torch.zeros((slots, 16), dtype=torch.int32, device=device)
    marks = torch.zeros((slots, 16), dtype=torch.int32, device=device)
    context.tag += 1
    l2x = _l2x_native(sym_buffer.mma_type)
    l2x.forward(
        scratch.l2_q,
        scratch.l2_sf,
        *l2_weights,
        routing["counts"],
        scratch.l2_out,
        tokens * ranks,
        True,
        routing["row_slot"],
        routing["slot_hits"][:slots],
        routing["slot_row_indices"][:slots],
        routing["row_weights"],
        counters,
        marks,
        y,  # local output, unused when pushing
        context.peers,
        sym_buffer.rank,
        context.offset,
        context.fuse_groups,
        tokens,
        context.tag,
        y,
        0,
        sym_buffer.mma_type == "fp4xfp4",
    )


def bf16_bf16_mega_moe(
    y: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
    sym_buffer: SymmBuffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = False,
    weight_prepacked: bool = True,
):
    """Full routed MoE with BF16 ``x`` and BF16 weights; ``y`` is BF16 ``[tokens, hidden]``.

    ``l1_weights`` / ``l2_weights`` are the BF16 ``[E, H, 2I]`` / ``[E, I, H]`` tensors from
    ``transform_weights_for_mega_moe(l1, l2)``. The pipeline is dispatch + L1 + SiLU*up in one
    kernel, a BF16 grouped GEMM for L2, then the weighted ``ep_combine_ll``; there is no token
    limit beyond ``sym_buffer.num_max_tokens_per_rank``. Fill only ``y.size(0)`` rows of
    ``sym_buffer.x`` / ``topk_idx`` / ``topk_weights`` (the rest of ``topk_idx`` stays ``-1``).
    """
    _debug_args(
        sym_buffer,
        "bf16 mega_moe",
        y=y,
        l1_weights=l1_weights,
        l2_weights=l2_weights,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        weight_prepacked=weight_prepacked,
    )
    if not weight_prepacked:
        raise NotImplementedError("Only transformed weights are supported")
    if fast_math:
        raise NotImplementedError("BF16 MegaMoE supports fast_math=False (exact SiLU) only")
    if shared_l1_weights is not None or shared_l2_weights is not None or sym_buffer.num_shared_experts:
        raise NotImplementedError("BF16 MegaMoE does not support shared experts")
    if cumulative_local_expert_recv_stats is not None:
        raise NotImplementedError("BF16 MegaMoE does not support cumulative receive statistics")
    if activation != "swiglu":
        raise NotImplementedError("BF16 MegaMoE supports swiglu only")
    _check_bf16_buffer(sym_buffer)
    tokens = y.size(0) if y.ndim == 2 else 0
    if not 1 <= tokens <= sym_buffer.num_max_tokens_per_rank:
        raise ValueError(f"y must have 1..{sym_buffer.num_max_tokens_per_rank} rows, got shape {tuple(y.shape)}")
    hidden, intermediate = sym_buffer.hidden, sym_buffer.intermediate_hidden
    if (
        y.shape != (tokens, hidden)
        or y.dtype != torch.bfloat16
        or y.device != sym_buffer.device
        or not y.is_contiguous()
    ):
        raise ValueError(f"y must be contiguous BF16 {(tokens, hidden)} on the buffer's XPU")
    experts = sym_buffer.num_experts // sym_buffer.num_ranks
    for tensor, shape in (
        (l1_weights, (experts, hidden, 2 * intermediate)),
        (l2_weights, (experts, intermediate, hidden)),
    ):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device != y.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"BF16 weights must be contiguous BF16 {shape} on y's XPU (transform_weights_for_mega_moe)"
            )
    context = sym_buffer._moe
    routing = _alloc_routing(sym_buffer, tokens)
    post_tokens, _, workspace, l1_acts = _alloc_dispatch(sym_buffer)
    bf16_mega_dispatch_l1_silu(
        l1_acts, l1_weights, post_tokens, workspace, sym_buffer, routing, activation_clamp=activation_clamp
    )
    scratch = _l2_scratch(sym_buffer)
    _native().l1_forward(l1_acts, l2_weights, routing["counts"], scratch.l2_out, tokens * sym_buffer.num_ranks)
    _l2_combine(sym_buffer, context, routing, scratch.l2_out, y, tokens)


def transform_weights_for_mega_moe(
    l1_weights: torch.Tensor, l2_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 weights: ``l1`` [E, 2I, H] and ``l2`` [E, H, I] tensors (gate rows before up) are
    transposed to the dense-N layouts ``[E, H, 2I]`` and ``[E, I, H]``; returns ``(l1, l2)``."""
    if not isinstance(l1_weights, torch.Tensor) or not isinstance(l2_weights, torch.Tensor):
        raise ValueError("transform_weights_for_mega_moe only supports BF16 weight tensors")
    l1, l2 = l1_weights, l2_weights
    if l1.dtype != torch.bfloat16 or l2.dtype != torch.bfloat16:
        raise ValueError("BF16 l1_weights and l2_weights must both be BF16 tensors")
    if l1.ndim != 3 or l2.ndim != 3 or min(l1.shape) <= 0 or l1.size(1) % 16 or l1.size(2) % 8:
        raise ValueError("l1_weights must be [experts, 2I, H], with I and H divisible by 8")
    if l2.shape != (l1.size(0), l1.size(2), l1.size(1) // 2):
        raise ValueError("l2_weights must be [experts, H, I] for l1_weights [experts, 2I, H]")
    return l1.transpose(1, 2).contiguous(), l2.transpose(1, 2).contiguous()


# DeepGEMM name for the BF16 entry point.
bf16_mega_moe = bf16_bf16_mega_moe
__all__ += ["transform_weights_for_mega_moe"]
