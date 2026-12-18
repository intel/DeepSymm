"""EP buffer for mega LL push dispatch / combine.

Follows ``deep_symm.ep_v2.EPBuffer`` semantics: dispatch returns compact tokens, including own-rank tokens,
deduplicated per destination rank; expanded dispatch permutes them into expert segments. Combine supports only
the expanded layout (as EP v2 on XPU): unweighted local unpermute followed by the hierarchical LL
combine. Asynchronous execution is not supported.
Dispatch accepts BF16 or pre-quantized FP8 / packed FP4 with byte-preserved scales.
"""

from __future__ import annotations

import ctypes
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

__all__ = ["MegaEPBuffer", "EPBuffer", "EPHandle", "EventOverlap", "ep_dispatch_ll", "ep_combine_ll"]

_SF_BLOCK = 32
_ALIGN = 256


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
    direct=False,
    topk_offset=-1,
    topk_weights=None,
    weights_offset=-1,
    meta_offset=-1,
    counters=None,
    capacity=-1,
):
    """Push MXFP4/MXFP8 (+ UE8M0 scales) or FP16/BF16 rows into double-buffered peer inboxes (slot = tag & 1).

    ``direct`` (8 ranks only) skips the partner relay and pushes straight to every destination.
    ``topk_offset`` (>= 0) also sends ``topk_idx`` (and float32 ``topk_weights`` at ``weights_offset``) to all ranks.
    ``meta_offset`` (>= 0) selects the packed layout: each source's rows fill slots [0, count) of its inbox region,
    with 32-byte (source token, tag, ...) meta rows at ``meta_offset``; ``counters`` is a zeroed int32 [16] tensor.
    ``capacity`` (default ``x.size(0)``) sets the inbox row stride independently of the input token count.
    Built by the standalone ``deep_symm.mega._C_ep_ll`` extension (no DEEPSYMM_ENABLE_MEGA_MOE needed).
    """
    from . import _C_ep_ll

    _C_ep_ll.ep_dispatch.dispatch_ll(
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
        direct,
        topk_offset,
        topk_weights,
        weights_offset,
        meta_offset,
        counters,
        capacity,
    )


def ep_combine_ll(peers, input, output, rank, groups, data_offset, tag, recv_idx, routes, local_experts, direct=False):
    """Push the routed rows of ``[ranks, tokens, hidden]`` FP16/BF16 partial sums back to the source ranks and sum
    them. ``recv_idx`` ``[ranks, tokens, topk]`` int64 (dispatch's local expert ids, -1 elsewhere) selects the source
    tokens that reached this rank; ``routes`` ``[tokens, topk]`` int32 (own global expert ids) the own tokens."""
    from . import _C_ep_ll

    return _C_ep_ll.ep_combine.combine_ll(
        peers, input, output, rank, groups, data_offset, tag, recv_idx, routes, local_experts, direct
    )


class EventOverlap:
    """Event wrapper kept for interface parity; all calls are ordered on the current stream."""

    def __init__(self, event=None, extra_tensors=None) -> None:
        self.event = event
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        if self.event is not None:
            self.event.wait()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.current_stream_wait()


class EPHandle:
    """Handle returned by dispatch: the per-(source rank, token) routing used by the combine kernels, plus
    EP v2 receive counts, expert counts and ``recv_src_metadata``. Its first column is the source global token index;
    its second packs source rank * top-k + first matching top-k slot.
    """

    def __init__(self, num_experts, num_max_tokens_per_rank, num_sms, topk_idx, recv_topk_idx, routes):
        self.num_experts = num_experts
        # Routing for combine: only the (source rank, token) rows that reached this rank's experts are pushed back.
        self.recv_topk_idx = recv_topk_idx
        self.routes = routes
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_sms = num_sms
        self._topk_idx = topk_idx
        self._topk_idx_version = None if topk_idx.is_inference() else topk_idx._version

    @property
    def topk_idx(self) -> torch.Tensor:
        assert self._topk_idx_version is None or self._topk_idx._version == self._topk_idx_version, (
            "`topk_idx` must not be modified while the EP handle is in use"
        )
        return self._topk_idx


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def buf_view(buffer: torch.Tensor, offset: int, size: int, dtype: torch.dtype) -> torch.Tensor:
    return buffer[offset : offset + size].view(dtype)


class _Region:
    """One symmetric allocation: uint32 flags, then payload, then optional marks (see ``ep_dispatch_ll``)."""

    def __init__(self, group, payload_bytes: int, groups: int, marks_bytes: int = 0):
        phases = 2 if group.size() == 8 else 1
        self.data_offset = _align(phases * group.size() * groups * 4, _ALIGN)
        size = self.data_offset + payload_bytes + marks_bytes
        device = torch.device("xpu", torch.xpu.current_device())
        if group.size() == 1:
            self.buffer = torch.empty(size, dtype=torch.uint8, device=device)
            self.handle = None
            ptrs = [self.buffer.data_ptr()]
        else:
            self.buffer = symm_mem._SymmetricMemory.empty_strided_p2p(
                (size,), (1,), torch.uint8, device, group.group_name
            )
            self.handle = symm_mem._SymmetricMemory.rendezvous(self.buffer)
            ptrs = self.handle.buffer_ptrs
        self.peers = torch.tensor([ctypes.c_int64(ptr).value for ptr in ptrs], dtype=torch.int64, device=device)
        # Receivers treat a row as valid when its meta / mark holds the current tag, so stale memory must not remain.
        self.buffer.zero_()
        self.tag = 0

    def next_tag(self) -> int:
        self.tag += 1
        return self.tag


class MegaEPBuffer:
    """
    The mega EP communication buffer: symmetric dispatch and combine regions mapped by all ranks of the group.

    Arguments:
        group: the communication group; all ranks must be PCIe peers on one node (at most 8).
        num_max_tokens_per_rank: the maximum number of tokens per rank, all ranks must hold the same value.
        hidden: the hidden dimension of each token.
        num_topk: the number of top-k experts per token; dispatch sends the ids (and weights) with the tokens.
        num_sms: communication partitions, 8 by default; must not exceed the device's Xe-core count.
            Small calls use one work-group per partition. Large 8-rank calls bound the push concurrency:
            dispatch uses one pusher; combine uses one pusher plus one local-reduction work-group per partition.

    Environment:
        DEEPSYMM_MEGA_EP_DIRECT_THRESHOLD: with 8 ranks, send straight to the destination GPU (no partner relay) in
            dispatch and combine when the call's `num_tokens <= threshold` (default 2); larger calls use the relay path.
            Every rank must then pass the same side of the threshold in a call.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_bytes: int | None = None,
        num_max_tokens_per_rank: int = 0,
        hidden: int = 0,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        use_mxfp4_dispatch: bool = False,
        num_sms: int = 8,
        explicitly_destroy: bool = False,
    ):
        assert num_bytes is None, "`num_bytes` is not supported: the regions are sized from (tokens, hidden)"
        assert not (use_fp8_dispatch and use_mxfp4_dispatch), "FP8 and MXFP4 dispatch are mutually exclusive"
        assert num_max_tokens_per_rank > 0 and hidden > 0 and hidden % 32 == 0, (
            "`num_max_tokens_per_rank` and `hidden` (a multiple of 32) are required"
        )
        assert num_topk > 0, "`num_topk` is required"
        assert group.size() <= 8, "At most 8 ranks are supported"
        self.group = group
        self.rank_idx = group.rank()
        self.num_ranks = group.size()
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self.num_sms = num_sms
        self.direct_threshold = int(os.environ.get("DEEPSYMM_MEGA_EP_DIRECT_THRESHOLD", "2"))
        self.explicitly_destroy = explicitly_destroy
        slots = 2 * self.num_ranks * num_max_tokens_per_rank
        # Dispatch is sized for BF16 rows, the widest format; MX formats use a prefix of it.
        # Besides the rows: int32 ids and float32 weights per (slot, token), each 16-byte aligned.
        # Plus 32-byte meta rows of the packed dispatch.
        topk_bytes = _align(slots * num_topk * 4, 16)
        meta_bytes = slots * 32 + 32
        self._dispatch = _Region(group, slots * hidden * 2 + 32 + 2 * topk_bytes + meta_bytes, num_sms)
        self._counters = torch.zeros(16, dtype=torch.int32, device=self._dispatch.buffer.device)
        self._combine = _Region(group, slots * hidden * 2, num_sms, marks_bytes=slots * 4)
        torch.xpu.synchronize()
        dist.barrier(group=group)

    @staticmethod
    def get_buffer_size_hint(
        group: dist.ProcessGroup, num_max_tokens_per_rank: int, hidden: int, *args, **kwargs
    ) -> int:
        """Total bytes of the dispatch and combine inboxes (flags excluded)."""
        slots = 2 * group.size() * num_max_tokens_per_rank
        num_topk = kwargs.get("num_topk", args[0] if args else 0)
        meta_bytes = slots * 32 + 32
        return 2 * slots * hidden * 2 + slots * 4 + 2 * _align(slots * num_topk * 4, 16) + 32 + meta_bytes

    def barrier(self) -> None:
        """Stream-ordered GPU barrier like EP v2's: an empty direct dispatch only exchanges the flags of all ranks."""
        device = self._dispatch.buffer.device
        # Skip one tag so the next dispatch keeps alternating inbox slots (`tag & 1`) with the previous one
        self._dispatch.next_tag()
        ep_dispatch_ll(
            self._dispatch.peers,
            torch.empty((0, 16), dtype=torch.bfloat16, device=device),
            None,
            torch.empty((0, 1), dtype=torch.int32, device=device),
            self.rank_idx,
            1,
            self.num_sms,
            self._dispatch.data_offset,
            self._dispatch.data_offset,
            self._dispatch.next_tag(),
            direct=True,
        )

    def destroy(self) -> None:
        assert self.explicitly_destroy, "`explicitly_destroy` was not set"
        # Peers may still read the symmetric regions: finish local work and wait for all ranks before releasing them.
        torch.xpu.synchronize()
        dist.barrier(group=self.group)
        self._dispatch = self._combine = self._counters = None

    @staticmethod
    def capture() -> EventOverlap:
        return EventOverlap()

    def dispatch(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        cumulative_local_expert_recv_stats: torch.Tensor | None = None,
        num_experts: int | None = None,
        num_max_tokens_per_rank: int | None = None,
        expert_alignment: int | None = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event=None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        handle: EPHandle | None = None,
        do_handle_copy: bool = False,
        do_cpu_sync: bool | None = None,
        do_expand: bool = False,
        do_zero_padding: bool = False,
        defer_epilogue: bool = False,
    ):
        """
        Dispatch each token once to every rank holding any of its selected experts.

        Includes own-rank tokens and synchronizes receive counts with the CPU
        (``do_cpu_sync`` defaults to True). ``expert_alignment`` pads expert counts, not
        the compact payload. ``do_expand`` scatters tokens into alignment-padded expert
        segments and returns one weight per expanded slot, with recv_topk_idx=None.
        Cached dispatch and asynchronous execution are unsupported; ``num_qps`` is ignored.

        ``x`` is BF16 ``[tokens, hidden]``, or pre-quantized ``(data, scales)``: FP8 E4M3
        ``[tokens, hidden]`` or packed MXFP4 ``[tokens, hidden / 2]`` (``uint8`` or
        ``float4_e2m1fn_x2``). Scales occupy ``hidden / 32`` bytes per token, as UE8M0
        bytes, packed int32, or FP32 per-128 scales for EP v2 FP8. Scale dtype and values
        are preserved without conversion.

        Returns:
            recv_x: compact ``[num_recv_tokens, hidden]`` data (and scales, if supplied),
                grouped by source rank: own tokens in token order, remote tokens in the senders' slot order
                (not deterministic, as in EP v2). These are owned tensors, not inbox views.
                With ``do_expand``, ``[num_expanded_tokens, hidden]`` in expert-segment order.
            recv_topk_idx: int64 local expert ids ``[num_recv_tokens, topk]``, -1 for non-local
                experts; ``None`` with ``do_expand``.
            recv_topk_weights: matching float32 weights, zero where the id is -1; one per
                expanded row with ``do_expand``.
            handle: source metadata and receive counts for combine.
            event: an ``EventOverlap``; work is ordered on the current stream.
        """
        from_unsupported = {
            "handle": handle is not None,
            "do_handle_copy": do_handle_copy,
            "do_zero_padding": do_zero_padding and not do_expand,
            "do_cpu_sync": do_cpu_sync is not None and not do_cpu_sync,
            "defer_epilogue": defer_epilogue,
            "previous_event": previous_event is not None,
            "async_with_compute_stream": async_with_compute_stream,
            "allocate_on_comm_stream": allocate_on_comm_stream,
        }
        for name, used in from_unsupported.items():
            if used:
                raise NotImplementedError(f"`{name}` is not supported by the mega EP dispatch")
        alignment = 1 if expert_alignment is None else expert_alignment
        assert alignment > 0, "`expert_alignment` must be positive"
        assert topk_weights is not None, "`topk_weights` is required: it is sent together with `topk_idx`"
        assert num_experts is not None and num_experts > 0 and num_experts % self.num_ranks == 0, (
            "`num_experts` must be positive and divisible by ranks"
        )
        tokens = num_max_tokens_per_rank or self.num_max_tokens_per_rank
        assert tokens == self.num_max_tokens_per_rank, "`num_max_tokens_per_rank` must match the constructor"
        groups = num_sms or self.num_sms
        assert groups == self.num_sms, "`num_sms` must match the constructor"
        if do_expand:
            assert self.num_topk <= 16, "Expanded combine supports at most 16 top-k experts"
        if cumulative_local_expert_recv_stats is not None:
            assert cumulative_local_expert_recv_stats.shape == (num_experts // self.num_ranks,)
            assert cumulative_local_expert_recv_stats.dtype == torch.int32
            assert cumulative_local_expert_recv_stats.device == topk_idx.device

        x, sf = x if isinstance(x, tuple) else (x, None)
        num_tokens, num_topk = topk_idx.shape
        assert num_tokens <= tokens and x.size(0) == num_tokens
        assert num_topk == self.num_topk, "`topk_idx` must be [num_tokens, num_topk] with the constructor's `num_topk`"
        mx = sf is not None
        if x.dtype in (torch.uint8, torch.float4_e2m1fn_x2):
            assert mx and x.size(1) * 2 == self.hidden, "MXFP4 data is [tokens, hidden / 2] uint8 or float4_e2m1fn_x2"
        else:
            assert x.size(1) == self.hidden and x.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            assert (x.dtype == torch.float8_e4m3fn) == mx, "FP8 data requires scales and BF16 takes none"

        x_k = x.contiguous()
        routes = torch.full((tokens, num_topk), -1, dtype=torch.int32, device=x.device)
        routes[:num_tokens] = topk_idx.to(torch.int32)
        assert topk_weights.shape == topk_idx.shape, "`topk_weights` must match `topk_idx`"
        weights_k = topk_weights.to(torch.float32).contiguous()
        sf_k, sf_dtype = None, None
        sf_row = self.hidden // _SF_BLOCK
        if mx:
            assert sf.dim() == 2 and sf.size(0) == num_tokens and sf.size(1) * sf.element_size() == sf_row, (
                "`scales` must hold hidden / 32 bytes per token"
            )
            sf_dtype = sf.dtype
            sf_k = sf.contiguous().view(torch.uint8)
            if sf_row % 4 == 0:
                sf_k = sf_k.view(torch.int32)

        row_bytes = x_k.size(1) * x_k.element_size()
        slot_bytes = self.num_ranks * tokens * row_bytes
        sf_offset = self._dispatch.data_offset + 2 * slot_bytes
        sf_slot = self.num_ranks * tokens * sf_row if mx else 0
        topk_slot = self.num_ranks * tokens * num_topk * 4
        topk_offset = _align(sf_offset + 2 * sf_slot, 16)
        weights_offset = topk_offset + _align(2 * topk_slot, 16)
        meta_slot = self.num_ranks * tokens * 32
        meta_offset = _align(weights_offset + 2 * topk_slot, 32)
        tag = self._dispatch.next_tag()
        # TODO: decide from the global token counts; until then every rank must pick the same mode per call.
        direct = self.num_ranks == 8 and num_tokens <= self.direct_threshold
        ep_dispatch_ll(
            self._dispatch.peers,
            x_k,
            sf_k,
            routes[:num_tokens],
            self.rank_idx,
            num_experts // self.num_ranks,
            groups,
            self._dispatch.data_offset,
            sf_offset,
            tag,
            direct,
            topk_offset,
            weights_k,
            weights_offset,
            meta_offset,
            self._counters,
            tokens,
        )
        handle = EPHandle(num_experts, tokens, groups, topk_idx, None, routes)
        handle._direct = direct
        handle._topk_weights = weights_k[:num_tokens]
        slot = tag & 1
        packed = {
            "data": buf_view(
                self._dispatch.buffer, self._dispatch.data_offset + slot * slot_bytes, slot_bytes, x_k.dtype
            ),
            "sf": None if not mx else buf_view(self._dispatch.buffer, sf_offset + slot * sf_slot, sf_slot, torch.uint8),
            "ids": buf_view(self._dispatch.buffer, topk_offset + slot * topk_slot, topk_slot, torch.int32),
            "weights": buf_view(self._dispatch.buffer, weights_offset + slot * topk_slot, topk_slot, torch.float32),
            "meta": buf_view(self._dispatch.buffer, meta_offset + slot * meta_slot, meta_slot, torch.int32),
        }
        recv, recv_topk_idx, recv_topk_weights = self._compact_dispatch(
            packed,
            x_k,
            sf_k,
            sf_dtype,
            routes,
            weights_k,
            tag,
            handle,
            alignment,
            cumulative_local_expert_recv_stats,
            do_expand,
        )
        if do_expand:
            recv, recv_topk_idx, recv_topk_weights = self._expand_dispatch(
                recv, recv_topk_idx, recv_topk_weights, handle, do_zero_padding
            )
        return recv, recv_topk_idx, recv_topk_weights, handle, EventOverlap()

    def _compact_dispatch(self, packed, x_k, sf_k, sf_dtype, routes, weights_k, tag, handle, alignment, stats, expand):
        from . import _C_ep_ll

        ranks, tokens, topk = self.num_ranks, self.num_max_tokens_per_rank, self.num_topk
        device = x_k.device
        local = handle.num_experts // ranks
        # Packed rows of a source fill slots [0, count): count the meta entries holding this call's tag.
        meta = packed["meta"].view(ranks, tokens, 8)
        tag_i32 = tag - (1 << 32) if tag >= (1 << 31) else tag
        valid = meta[..., 1] == tag_i32
        valid[self.rank_idx] = False
        own = routes.to(torch.int64) - self.rank_idx * local
        own_tokens = ((own >= 0) & (own < local)).any(-1).nonzero().flatten()
        counts = valid.sum(-1)
        counts[self.rank_idx] = own_tokens.numel()
        num_recv_tokens = int(counts.sum().item())
        # Rows ordered by source rank; own tokens (read from x) in token order, remote rows in slot order.
        src = torch.repeat_interleave(torch.arange(ranks, device=device), counts, output_size=num_recv_tokens)
        starts = counts.cumsum(0) - counts
        pos = torch.arange(num_recv_tokens, device=device) - starts[src]
        is_own = src == self.rank_idx
        inbox_row = src * tokens + pos
        token = meta.view(-1, 8)[inbox_row, 0].to(torch.int64)
        token[is_own] = own_tokens
        index = inbox_row.to(torch.int32)
        index[is_own] = -(own_tokens.to(torch.int32) + 1)
        global_ids = packed["ids"].view(-1, topk)[inbox_row].to(torch.int64)
        global_ids[is_own] = routes.to(torch.int64)[own_tokens]
        recv_weights = packed["weights"].view(-1, topk)[inbox_row]
        recv_weights[is_own] = weights_k[own_tokens]
        recv_idx = global_ids - self.rank_idx * local
        recv_idx = torch.where((recv_idx >= 0) & (recv_idx < local), recv_idx, -1)
        recv_weights = recv_weights.masked_fill(recv_idx < 0, 0)

        x_sf = None if sf_k is None else sf_k.view(torch.uint8).view(sf_dtype)
        inbox = packed["data"].view(ranks * tokens, -1)
        inbox_sf = None if sf_k is None else packed["sf"].view(ranks * tokens, -1).view(sf_dtype)
        if expand:
            # Expanded dispatch permutes straight from the inbox and x; no compact copy-out.
            recv = {"x": x_k, "x_sf": x_sf, "recv": inbox, "recv_sf": inbox_sf, "index": index}
        else:
            out = torch.empty((num_recv_tokens, x_k.size(1)), dtype=x_k.dtype, device=device)
            out_sf = None
            if x_sf is not None:
                out_sf = torch.empty((num_recv_tokens, x_sf.size(1)), dtype=sf_dtype, device=device)
            _C_ep_ll.ep_dispatch.dispatch_copy(inbox, inbox_sf, x_k, x_sf, index, out, out_sf)
            recv = out if out_sf is None else (out, out_sf)

        rows = src * tokens + token
        # Dense routing for combine: the remote (source rank, token) rows that reached this rank.
        dense = torch.full((ranks * tokens, topk), -1, dtype=torch.int64, device=device)
        dense[rows[~is_own]] = recv_idx[~is_own]
        handle.recv_topk_idx = dense.view(ranks, tokens, topk)
        expert_counts = torch.bincount(recv_idx[recv_idx >= 0], minlength=local).to(torch.int32)
        aligned_counts = (expert_counts + alignment - 1) // alignment * alignment
        metadata = torch.full((num_recv_tokens, topk + 2), -1, dtype=torch.int32, device=device)
        metadata[:, 0] = rows.to(torch.int32)
        first_slot = (recv_idx >= 0).to(torch.int32).argmax(-1)
        metadata[:, 1] = (src * topk + first_slot).to(torch.int32)
        handle.do_expand = False
        handle.expert_alignment = alignment
        handle.num_recv_tokens = num_recv_tokens
        handle.num_recv_tokens_per_expert_list = aligned_counts.tolist()
        handle.num_unaligned_recv_tokens_per_expert = expert_counts
        handle.psum_num_recv_tokens_per_expert = aligned_counts.cumsum(0, dtype=torch.int32)
        handle.psum_num_recv_tokens_per_scaleup_rank = counts.cumsum(0, dtype=torch.int32)
        handle.recv_src_metadata = metadata
        combine_rows = torch.full(
            (self.num_ranks * self.num_max_tokens_per_rank,), -1, dtype=torch.int32, device=device
        )
        combine_rows[metadata[:, 0].long()] = torch.arange(num_recv_tokens, dtype=torch.int32, device=device)
        handle._combine_rows = combine_rows.view(self.num_ranks, self.num_max_tokens_per_rank)
        if stats is not None:
            stats.add_(expert_counts)
        return recv, recv_idx, recv_weights

    def _expand_dispatch(self, sources, indices, weights, handle, zero_padding):
        from . import _C_ep_ll

        counts = handle.num_unaligned_recv_tokens_per_expert
        aligned = torch.tensor(handle.num_recv_tokens_per_expert_list, dtype=torch.int32, device=indices.device)
        starts = aligned.cumsum(0, dtype=torch.int32) - aligned
        token, slot = (indices >= 0).nonzero(as_tuple=True)
        experts = indices[token, slot]
        order = experts.argsort(stable=True)
        token, slot, experts = token[order], slot[order], experts[order]
        unaligned_starts = counts.cumsum(0, dtype=torch.int32) - counts
        positions = starts[experts] + torch.arange(token.numel(), device=indices.device) - unaligned_starts[experts]
        scatter = torch.full_like(indices, -1, dtype=torch.int32)
        scatter[token, slot] = positions.to(torch.int32)
        handle.recv_src_metadata[:, 2:] = scatter
        handle._expanded_scatter = scatter
        handle.do_expand = True
        handle.psum_num_recv_tokens_per_expert = starts + counts
        handle.num_expanded_tokens = sum(handle.num_recv_tokens_per_expert_list)
        padding = None
        if zero_padding:
            padding = torch.ones(handle.num_expanded_tokens, dtype=torch.bool, device=indices.device)
            padding[positions] = False
        x, x_sf = sources["x"], sources["x_sf"]
        parts = (x,) if x_sf is None else (x, x_sf)
        expanded = [
            torch.empty((handle.num_expanded_tokens, part.size(1)), dtype=part.dtype, device=part.device)
            for part in parts
        ]
        _C_ep_ll.ep_dispatch.local_permute(
            x,
            x_sf,
            scatter,
            expanded[0],
            expanded[1] if x_sf is not None else None,
            recv=sources["recv"],
            recv_sf=sources["recv_sf"],
            index=sources["index"],
        )
        if padding is not None:
            for output in expanded:
                output.view(torch.int8)[padding] = 0
        expanded_weights = torch.empty(handle.num_expanded_tokens, dtype=torch.float32, device=weights.device)
        expanded_weights[positions] = weights[token, slot]
        if padding is not None:
            expanded_weights[padding] = 0
        return (tuple(expanded) if x_sf is not None else expanded[0]), None, expanded_weights

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: torch.Tensor | None = None,
        bias=None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event=None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        defer_epilogue: bool = False,
    ):
        """
        Push partial results back to the source ranks and sum them.

        Supports both expanded handles (``x`` is BF16 ``[num_expanded_tokens, hidden]``, locally unpermuted first)
        and non-expanded compact handles (``x`` is BF16 ``[num_recv_tokens, hidden]``, already locally reduced).
        When ``topk_weights`` is given, float32 top-k weights are returned in top-k order.
        Bias (one or two BF16 tensors) is added in FP32 before the final reduction.
        With 8 ranks (relay), each socket is first reduced in rank order and rounded to BF16, then the socket
        partials are exchanged and added (own socket first). Other rank counts and direct mode sum owner partials in
        rank order. The given weights are ignored: the source's own dispatch-time weights (zero for unrouted slots)
        are returned from the handle, without any transfer or kernel.

        Returns:
            combined_x: ``[num_tokens, hidden]`` BF16.
            combined_topk_weights: float32 ``[num_tokens, topk]`` when supplied; otherwise ``None``.
            event: an `EventOverlap`.
        """
        if async_with_compute_stream or previous_event is not None or allocate_on_comm_stream or defer_epilogue:
            raise NotImplementedError("Asynchronous execution is not supported by the mega EP combine")
        if getattr(handle, "do_expand", False):
            return self._combine_expanded_impl(x, handle, topk_weights, bias, num_sms)
        return self._combine_compact_impl(x, handle, topk_weights, bias, num_sms)

    def _combine_compact_impl(self, x, handle, topk_weights, bias, num_sms):
        from . import _C_ep_ll

        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.size(1) == self.hidden
        assert x.size(0) >= handle.num_recv_tokens
        assert num_sms in (0, self.num_sms), "`num_sms` must match the constructor"
        assert x.device == handle.routes.device
        num_tokens = handle.topk_idx.size(0)
        if topk_weights is not None:
            assert topk_weights.dtype == torch.float32 and topk_weights.dim() == 2
            assert topk_weights.size(0) >= handle.num_recv_tokens and topk_weights.size(1) == self.num_topk
            assert topk_weights.device == x.device
        if isinstance(bias, tuple):
            assert len(bias) == 2, "`bias` must contain exactly two tensors"
            bias0, bias1 = bias
        else:
            bias0, bias1 = bias, None
        for part in (bias0, bias1):
            if part is not None:
                assert part.dtype == torch.bfloat16 and part.shape == (num_tokens, self.hidden)
                assert part.device == x.device
        partials = x[: handle.num_recv_tokens].contiguous()
        capacity = self.num_max_tokens_per_rank
        compact_active = self.num_ranks != 8 or num_tokens < 512
        output = torch.empty((num_tokens if compact_active else capacity, self.hidden), dtype=x.dtype, device=x.device)
        padded_bias = tuple(
            None
            if part is None
            else (
                part.contiguous()
                if compact_active
                else torch.nn.functional.pad(part.contiguous(), (0, 0, 0, capacity - num_tokens))
            )
            for part in (bias0, bias1)
        )
        region = self._combine
        _C_ep_ll.ep_combine.combine_ll(
            region.peers,
            partials,
            output,
            self.rank_idx,
            self.num_sms,
            region.data_offset,
            region.next_tag(),
            handle.recv_topk_idx,
            handle.routes,
            handle.num_experts // self.num_ranks,
            handle._direct,
            handle._combine_rows,
            *padded_bias,
            handle.recv_src_metadata[:, 0].contiguous() if compact_active else None,
        )
        output = output[:num_tokens]
        if topk_weights is None:
            return output, None, EventOverlap()
        return output, handle._topk_weights.masked_fill(handle.topk_idx < 0, 0), EventOverlap()

    def _combine_expanded_impl(self, x, handle, topk_weights, bias, num_sms):
        from . import _C_ep_ll

        assert x.dtype == torch.bfloat16 and x.shape == (handle.num_expanded_tokens, self.hidden)
        assert num_sms in (0, self.num_sms), "`num_sms` must match the constructor"
        assert x.device == handle.routes.device
        num_tokens = handle.topk_idx.size(0)
        if topk_weights is not None:
            assert topk_weights.dtype == torch.float32 and topk_weights.shape == (handle.num_expanded_tokens,)
            assert topk_weights.device == x.device
            topk_weights = topk_weights.contiguous()
        if isinstance(bias, tuple):
            assert len(bias) == 2, "`bias` must contain exactly two tensors"
            bias0, bias1 = bias
        else:
            bias0, bias1 = bias, None
        for part in (bias0, bias1):
            if part is not None:
                assert part.dtype == torch.bfloat16 and part.shape == (num_tokens, self.hidden)
                assert part.device == x.device
        partials = torch.empty((handle.num_recv_tokens, self.hidden), dtype=x.dtype, device=x.device)
        _C_ep_ll.ep_combine.local_unpermute(x.contiguous(), handle._expanded_scatter, partials)
        capacity = self.num_max_tokens_per_rank
        # EP8 keeps the staged capacity-wide path for large batches; small ones only touch valid rows.
        compact_active = self.num_ranks != 8 or num_tokens < 512
        output = torch.empty((num_tokens if compact_active else capacity, self.hidden), dtype=x.dtype, device=x.device)
        padded_bias = tuple(
            None
            if part is None
            else (
                part.contiguous()
                if compact_active
                else torch.nn.functional.pad(part.contiguous(), (0, 0, 0, capacity - num_tokens))
            )
            for part in (bias0, bias1)
        )
        region = self._combine
        _C_ep_ll.ep_combine.combine_ll(
            region.peers,
            partials,
            output,
            self.rank_idx,
            self.num_sms,
            region.data_offset,
            region.next_tag(),
            handle.recv_topk_idx,
            handle.routes,
            handle.num_experts // self.num_ranks,
            handle._direct,
            handle._combine_rows,
            *padded_bias,
            handle.recv_src_metadata[:, 0].contiguous() if compact_active else None,
        )
        output = output[:num_tokens]
        if topk_weights is None:
            return output, None, EventOverlap()
        return output, handle._topk_weights.masked_fill(handle.topk_idx < 0, 0), EventOverlap()


EPBuffer = MegaEPBuffer
