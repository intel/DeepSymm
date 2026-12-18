import os
from typing import Optional, Tuple, Union

# noinspection PyUnresolvedReferences
import deep_ep_v2_cpp as _C
import torch
import torch.distributed as dist

# noinspection PyUnresolvedReferences
from deep_ep_v2_cpp import EventHandle

from .. import comm
from ..utils.envs import check_pcie_connections, check_torch_deterministic
from ..utils.event import EventOverlap
from ..utils.math import align
from ..utils.semantic import value_or
from .base import BufferBase


class EPHandle:
    """
    Communication handle returned by `EPBuffer.dispatch`, consumed by `EPBuffer.combine` to reverse the token routing.

    Attributes:
        do_expand: whether the expanding (one-token-per-expert-slot) layout is used.
        num_experts: the number of all experts.
        expert_alignment: align the number of tokens received by each local expert to this variable.
        num_max_tokens_per_rank: the maximum number of tokens per rank, all the ranks must hold the same value.
        num_sms: the SM (Xe core) count used during dispatch.
        topk_idx: original top-k expert indices from dispatch, `[num_tokens, num_topk]`.
            Must not be modified while this handle is in use. PyTorch version counters detect ordinary
            in-place changes, including through views, but not writes through `.data` or raw pointers.
            Tensors created in inference mode have no version counter and cannot be checked.
        num_recv_tokens: the total number of received tokens (the worst case without CPU sync).
        num_expanded_tokens: the number of expanded tokens (the worst case without CPU sync).
        num_recv_tokens_per_expert_list: Python list of per-expert received token counts, aligned to
            `expert_alignment` (CPU sync only).
        psum_num_recv_tokens_per_scaleup_rank: inclusive prefix sum of deduplicated received token counts
            per scaleup rank, shape `[num_scaleup_ranks]`. A token is counted once per rank even if
            multiple of its top-k experts land on the same rank. The last element equals the total number
            of received tokens.
        psum_num_recv_tokens_per_expert: prefix sum of alignment-padded received token counts per local
            expert, shape `[num_local_experts]`. In non-expand mode, this is the inclusive prefix sum. In expand
            mode, `psum[i]` equals the aligned cumulative count of experts before `i` plus the actual (unaligned)
            token count of expert `i`.
        num_unaligned_recv_tokens_per_expert: the actual (unaligned) number of tokens received per local
            expert, shape `[num_local_experts]` with `torch.int`.
        recv_src_metadata: `[num_recv_tokens, num_topk + 2]`: the source token global index, the source rank and
            top-k slot, and the expanded positions (expand mode).
        dst_buffer_slot_idx: destination buffer slot indices from dispatch.
        forward_metadata: `[num_max_tokens_per_rank + 1, 3]` cross-NUMA combine forwarding metadata on EP8: row 0 holds
            the count, then the source token, the NUMA domain rank mask and the top-k lane owning the forwarded sum.
    """

    def __init__(
        self,
        do_expand: bool,
        num_experts: int,
        expert_alignment: int,
        num_max_tokens_per_rank: int,
        num_sms: int,
        topk_idx: torch.Tensor,
        num_recv_tokens: int,
        num_expanded_tokens: int,
        num_recv_tokens_per_expert_list: list,
        psum_num_recv_tokens_per_scaleup_rank: torch.Tensor,
        psum_num_recv_tokens_per_expert: torch.Tensor,
        num_unaligned_recv_tokens_per_expert: torch.Tensor,
        recv_src_metadata: torch.Tensor,
        dst_buffer_slot_idx: torch.Tensor,
        forward_metadata: torch.Tensor,
    ):
        self.do_expand = do_expand
        self.num_experts = num_experts
        self.expert_alignment = expert_alignment
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_sms = num_sms
        self.num_recv_tokens = num_recv_tokens
        self.num_expanded_tokens = num_expanded_tokens
        self.num_recv_tokens_per_expert_list = num_recv_tokens_per_expert_list
        self.psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank
        self.psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert
        self.num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert
        self.recv_src_metadata = recv_src_metadata
        self.dst_buffer_slot_idx = dst_buffer_slot_idx
        self.forward_metadata = forward_metadata

        # `topk_idx` cannot change in the handle
        self._topk_idx = topk_idx
        self._topk_idx_version = None if topk_idx.is_inference() else topk_idx._version

    @property
    def topk_idx(self) -> torch.Tensor:
        assert self._topk_idx_version is None or self._topk_idx._version == self._topk_idx_version, (
            "`topk_idx` must not be modified while the EP handle is in use"
        )
        return self._topk_idx


class EPBuffer(BufferBase):
    """
    The EP communication buffer: one Level Zero allocation `[workspace, buffer]` per rank, mapped by all the PCIe
    peers of the group through IPC.

    For groups of eight ranks, this buffer owns a `deep_symm.mega.ep.MegaEPBuffer` backend. Dispatch and combine
    delegate to its existing APIs, retaining the Mega compact/expanded layouts, handle type and supported options.

    Attributes:
        group: the communication group.
        rank_idx: the rank index.
        num_ranks: the number of ranks in the group.
        allow_hybrid_mode: whether to enable hybrid mode for multi-node communication (not supported yet).
        allow_multiple_reduction: whether to allow multiple reductions in combine. If disabled,
            only one reduction will be done in the combine epilogue for best precision,
            but it may increase data transfer size.
        prefer_overlap_with_compute: whether to prefer overlapping communication with compute.
            If enabled, we tend to use fewer SMs (currently SM number is fixed).
        num_bytes: the total buffer size in bytes.
        num_max_tokens_per_rank: the default maximum tokens per rank.
        num_scaleout_ranks: the number of scaleout ranks.
        num_scaleup_ranks: the number of scaleup ranks.
        scaleout_rank_idx: the scaleout rank index of this rank.
        scaleup_rank_idx: the scaleup rank index of this rank.
        num_rdma_ranks: the number of physical RDMA ranks.
        num_pcie_ranks: the number of physical PCIe ranks.
        runtime: the C++ runtime.
    """

    # Common communication functions; refer to `deep_symm.ep_v2.comm` for usage.
    def barrier(
        self,
        wait_comm_stream: bool = True,
        with_cpu_sync: bool = False,
        sequential: bool = True,
        context_idx: Optional[int] = None,
    ) -> None:
        if self._mega_buffer is not None:
            # The Mega backend runs on the current stream, so `wait_comm_stream` / `sequential` / contexts do not apply
            self._mega_buffer.barrier()
            if with_cpu_sync:
                torch.xpu.synchronize()
            return None
        return comm.barrier(self, wait_comm_stream, with_cpu_sync, sequential, context_idx)

    def get_comm_stream(self) -> torch.Stream:
        if self._mega_buffer is not None:
            return torch.xpu.current_stream()
        return comm.get_comm_stream(self)

    def get_physical_domain_size(self) -> Tuple[int, int]:
        return comm.get_physical_domain_size(self.group if self._mega_buffer is not None else self)

    def get_logical_domain_size(self) -> Tuple[int, int]:
        return comm.get_logical_domain_size(self.group if self._mega_buffer is not None else self)

    def __init__(
        self,
        group: dist.ProcessGroup,
        # `num_bytes` (excludes workspace)
        num_bytes: Optional[int] = None,
        num_max_tokens_per_rank: int = 0,
        hidden: int = 0,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        use_mxfp4_dispatch: bool = False,
        # Load balance configs (not supported yet)
        lb_allocation_plan_or_num_bytes: int = 0,
        # Configs
        deterministic: bool = False,
        allow_hybrid_mode: bool = False,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        sl_idx: Optional[int] = None,
        num_allocated_qps: int = 0,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
    ):
        """
        Initialize the EP communication buffer.

        Arguments:
            group: the communication group, all ranks must be on the same node (PCIe peers).
            num_bytes: the total buffer size in bytes (excludes workspace), if set, overrides MoE-based calculation.
                Must be aligned to ``get_num_allocation_alignment()`` bytes.
            num_max_tokens_per_rank: the maximum number of tokens per rank, used for buffer size calculation.
            hidden: the hidden dimension of each token.
            num_topk: the number of top-k experts per token.
            use_fp8_dispatch: whether to size the buffer for FP8 dispatch. DeepEP V2 does not quantize: FP8 dispatch
                takes `x` as a tuple of an FP8 E4M3 tensor and its scale factors, made by the caller.
            use_mxfp4_dispatch: whether to size the buffer for packed MXFP4 dispatch (`x` as a tuple of a packed
                `torch.float4_e2m1fn_x2` tensor and its UE8M0x4 scale factors, made by the caller).
                Mutually exclusive with `use_fp8_dispatch`.
            lb_allocation_plan_or_num_bytes: byte count for the LB region, must be zero (load balance is not
                supported yet).
            deterministic: whether to use deterministic routing algorithms.
            allow_hybrid_mode: whether to enable hybrid mode, must be `False` (not supported yet).
            allow_multiple_reduction: whether to allow multiple reductions in combine.
            prefer_overlap_with_compute: whether to prefer overlapping communication with compute.
            sl_idx: the optional RDMA service level index, unused until the RDMA path is ported.
            num_allocated_qps: the number of QPs to allocate for RDMA (0 for automatic), unused until the RDMA path
                is ported.
            num_cpu_timeout_secs: CPU-side timeout in seconds for CPU sync.
            num_gpu_timeout_secs: GPU-side timeout in seconds for GPU operations (10 or 100, instantiated values).
            explicitly_destroy: If this flag is set to True, you need to explicitly call `destroy()` to release
                resources; otherwise, the resources will be released by the destructor.
        """
        assert not allow_hybrid_mode, "Hybrid mode is not supported yet"
        assert not (use_fp8_dispatch and use_mxfp4_dispatch), "FP8 and MXFP4 dispatch are mutually exclusive"
        self.use_mxfp4_dispatch = use_mxfp4_dispatch

        # Some useful utilities
        self.group = group
        self.rank_idx = group.rank()
        self.num_ranks = group.size()
        assert self.num_ranks in (2, 4, 8), f"EPBuffer only supports EP size 2, 4, or 8, got {self.num_ranks}"
        self.allow_hybrid_mode = allow_hybrid_mode
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = prefer_overlap_with_compute
        self.deterministic = deterministic
        self._mega_buffer = None

        use_mega = self.num_ranks == 8 and os.environ.get("EP_CUSTOMIZED_IMPL")
        if use_mega:
            assert allow_multiple_reduction, "MegaEPBuffer only supports `allow_multiple_reduction=True`"
            from ...mega.ep import MegaEPBuffer

            assert not deterministic, "Deterministic routing is not supported by the mega EP buffer"
            assert lb_allocation_plan_or_num_bytes == 0, "Load balance is not supported yet"
            super().__init__(explicitly_destroy)
            self.context = None
            self.num_max_tokens_per_rank = num_max_tokens_per_rank
            self.num_lb_bytes = 0
            self.num_allocated_qps = num_allocated_qps
            self.num_scaleout_ranks, self.num_scaleup_ranks = 1, self.num_ranks
            self.scaleout_rank_idx, self.scaleup_rank_idx = 0, self.rank_idx
            self.num_rdma_ranks, self.num_pcie_ranks = 1, self.num_ranks
            self._mega_buffer = MegaEPBuffer(
                group,
                num_bytes=num_bytes,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                hidden=hidden,
                num_topk=num_topk,
                use_fp8_dispatch=use_fp8_dispatch,
                use_mxfp4_dispatch=use_mxfp4_dispatch,
                explicitly_destroy=explicitly_destroy,
            )
            self.num_bytes = self._mega_buffer.get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk)
            return

        # Check PCIe GPUs
        check_pcie_connections(group)

        # Buffer size (2 MB-aligned)
        if num_bytes is None:
            # NOTES: we allow `num_topk == 0`, as the buffer size can also be calculated by number of ranks (maybe bigger though)
            num_bytes = self.get_buffer_size_hint(
                group,
                num_max_tokens_per_rank,
                hidden,
                num_topk,
                use_fp8_dispatch,
                allow_hybrid_mode=False,
                allow_multiple_reduction=allow_multiple_reduction,
                use_mxfp4_dispatch=use_mxfp4_dispatch,
            )
        assert num_bytes > 0 and num_bytes % _C.get_num_allocation_alignment() == 0, (
            f"`num_bytes` must be a positive multiple of {_C.get_num_allocation_alignment()}"
        )
        if os.environ.get("EP_BUFFER_DEBUG", 0):
            print(f"Initializing EP buffer with {num_bytes} bytes at rank EP {group.rank()}/{group.size()}")
        self.num_bytes = num_bytes

        # Load balance configs
        assert isinstance(lb_allocation_plan_or_num_bytes, int) and lb_allocation_plan_or_num_bytes == 0, (
            "Load balance is not supported yet"
        )
        self.num_lb_bytes = lb_allocation_plan_or_num_bytes

        # Store default values
        self.num_max_tokens_per_rank = num_max_tokens_per_rank

        # Automatic maximum QP count allowed (RDMA only, kept for the upstream interface)
        if num_allocated_qps == 0:
            num_allocated_qps = 17
        self.num_allocated_qps = num_allocated_qps

        # Create CPP handle
        super().__init__(explicitly_destroy)
        self.runtime = _C.EPBuffer(
            self.rank_idx,
            self.num_ranks,
            num_bytes,
            self.num_lb_bytes,
            False,
            allow_multiple_reduction,
            prefer_overlap_with_compute,
            num_cpu_timeout_secs,
            num_gpu_timeout_secs,
            self.explicitly_destroy,
        )

        # Open peer buffers via Level Zero IPC (replaces upstream NCCL window registration)
        local_ipc_handle, local_ipc_fd = self.runtime.get_local_ipc_handle()
        ipc_handles, ipc_fds = comm.exchange_ipc_handles(group, local_ipc_handle, local_ipc_fd)
        self.runtime.sync(ipc_handles, ipc_fds)
        # Share rank 0's host memfd page so intranode ranks can agree on max tokens before kernel launch
        comm.exchange_host_sync_page(group, self.runtime, local_ipc_fd)
        self.context = self.runtime.context

        # Logical rank indices
        self.num_scaleout_ranks, self.num_scaleup_ranks = self.get_logical_domain_size()
        self.scaleout_rank_idx = self.rank_idx // self.num_scaleup_ranks
        self.scaleup_rank_idx = self.rank_idx % self.num_scaleup_ranks

        # Physical rank indices
        self.num_rdma_ranks, self.num_pcie_ranks = self.get_physical_domain_size()

        # Barrier only, no device sync: the initialization above has completed on the host (blocking memset /
        # memcpy and Level Zero imports), so after the barrier every rank has opened its peers
        group.barrier()

    @staticmethod
    def get_buffer_size_hint(
        group: dist.ProcessGroup,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        allow_hybrid_mode: bool = False,
        allow_multiple_reduction: bool = True,
        use_mxfp4_dispatch: bool = False,
    ) -> int:
        """
        Get a recommended buffer size (in bytes) for the given MoE settings, without constructing the buffer:
        the larger of the dispatch and combine receive layouts, aligned to 2 MB.

        Arguments:
            group: the communication group.
            num_max_tokens_per_rank: the maximum number of tokens per rank.
            hidden: the hidden dimension of each token.
            num_topk: the number of top-k experts per token (0: sized for the maximum, 32).
            use_fp8_dispatch: whether to size the dispatch tokens for FP8 data and scale factors.
            allow_hybrid_mode: whether to enable hybrid mode, must be `False` (not supported yet).
            allow_multiple_reduction: whether to allow multiple reductions in combine.
            use_mxfp4_dispatch: whether to size the dispatch tokens for packed MXFP4 data and scale factors.

        Returns:
            size: the recommended buffer size in bytes (2 MB-aligned).
        """
        assert not (use_fp8_dispatch and use_mxfp4_dispatch), "FP8 and MXFP4 dispatch are mutually exclusive"
        use_mega = group.size() == 8 and os.environ.get("EP_CUSTOMIZED_IMPL")
        if use_mega:
            assert allow_multiple_reduction, "MegaEPBuffer only supports `allow_multiple_reduction=True`"
            from ...mega.ep import MegaEPBuffer

            assert not allow_hybrid_mode, "Hybrid mode is not supported yet"
            return MegaEPBuffer.get_buffer_size_hint(group, num_max_tokens_per_rank, hidden, num_topk)
        return _C.calculate_ep_buffer_size(
            group.size(),
            num_max_tokens_per_rank,
            hidden,
            num_topk,
            use_fp8_dispatch,
            allow_hybrid_mode,
            allow_multiple_reduction,
            use_mxfp4_dispatch,
        )

    def destroy(self) -> None:
        """
        Destroy the C++ runtime and release resources. Requires `explicitly_destroy=True` at construction.
        """
        if self._mega_buffer is not None:
            self._mega_buffer.destroy()
            return
        super().destroy()
        self.context = None

    @staticmethod
    def capture() -> EventHandle:
        """
        Capture an XPU event on the current stream, i.e. `torch.xpu.current_stream()`.

        Returns:
            event_handle: the captured event handle.
        """
        return EventHandle()

    def get_theoretical_num_sms(
        self,
        num_tokens: int,
        hidden: int,
        num_experts: int,
        num_topk: int,
        is_combine: bool = False,
        use_fp8: bool = False,
        do_cpu_sync: bool = True,
        num_max_tokens_per_rank: Optional[int] = None,
    ) -> int:
        """
        The Xe core count of the dispatch (or combine) kernel, tuned per model shape and tokens per rank in
        `csrc/modules/ep_v2/config/ep.hpp` (falling back by EP size and token count when the exact shape is unlisted).
        Upstream estimates it from the link bandwidths instead.

        Arguments:
            num_tokens: the number of tokens per rank.
            hidden: the hidden size.
            num_experts: the number of experts.
            num_topk: the number of top-k experts per token.
            is_combine: whether for the combine kernel.
            use_fp8: whether for the FP8 dispatch kernel.
            do_cpu_sync: whether CPU sync is enabled (`False` schedules forwarding from `num_max_tokens_per_rank`).
            num_max_tokens_per_rank: optional capacity override when `do_cpu_sync=False`.

        Returns:
            num_sms: the Xe core count.
        """
        if self._mega_buffer is not None:
            return self._mega_buffer.num_sms
        max_tokens = self.num_max_tokens_per_rank if num_max_tokens_per_rank is None else num_max_tokens_per_rank
        sched_tokens = num_tokens if do_cpu_sync else (max_tokens if max_tokens > 0 else num_tokens)
        lookup_tokens = num_tokens if (do_cpu_sync or is_combine) else sched_tokens
        num_sms = _C.get_tuned_num_sms(
            self.num_ranks, hidden, num_experts, num_topk, lookup_tokens, is_combine, use_fp8
        )
        use_forward = self.num_ranks == 8 and (
            (is_combine and self.allow_multiple_reduction) or (not is_combine and sched_tokens >= 16)
        )
        if use_forward:
            forward_sms = _C.get_forward_num_sms(
                self.num_ranks, hidden, num_experts, num_topk, lookup_tokens, is_combine
            )
            if forward_sms > 0:
                num_sms = forward_sms
            elif lookup_tokens >= 1024:
                # Unlisted shapes: the forwarded kernels peak at 16 Xe cores for large batches
                num_sms = 16
        assert num_sms > 0, (
            f"Invalid num_sms={num_sms} for (num_ranks={self.num_ranks}, hidden={hidden}, "
            f"num_experts={num_experts}, num_topk={num_topk})"
        )
        return num_sms

    def get_theoretical_num_qps(self) -> int:
        """
        The number of RDMA QPs. PCIe peers use no QP: the value only selects the instantiated kernels (9).

        Returns:
            num_qps: the QP count, capped by `num_allocated_qps`.
        """
        if self._mega_buffer is not None:
            return 0
        return min(8 + 1, self.num_allocated_qps)

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: torch.Tensor,
        topk_weights: Optional[torch.Tensor] = None,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        handle: Optional[EPHandle] = None,
        do_handle_copy: bool = False,
        do_cpu_sync: Optional[bool] = None,
        do_expand: bool = False,
        do_zero_padding: bool = False,
        defer_epilogue: bool = False,
    ) -> Union[
        Tuple[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            EPHandle,
            EventOverlap,
        ],
        EventOverlap,
    ]:
        """
        Dispatch tokens to the ranks of their top-k experts (intranode PCIe peers only for now).

        With eight ranks and `EP_CUSTOMIZED_IMPL` set, forwards to `MegaEPBuffer.dispatch` and returns
        compact/expanded tokens, Mega handle and event.
        The native layouts and options documented below apply to the native EP V2 backend.

        Arguments:
            x: `torch.Tensor` or tuple of `torch.Tensor`:
                - BF16 mode: `[num_tokens, hidden]` with type `torch.bfloat16`.
                - FP8 mode: tuple of `(x, sf)` where `x` is `[num_tokens, hidden]` with type
                  `torch.float8_e4m3fn` and `sf` is `[num_tokens, hidden / 128]` with type `torch.float`
                  (or packed UE8M0x4 `torch.int` scales).
                - MXFP4 mode: tuple of `(x, sf)` where `x` is `[num_tokens, hidden / 2]` with type
                  `torch.float4_e2m1fn_x2` (packed `uint8` is also accepted by the Mega backend) and `sf` is
                  `[num_tokens, hidden / 128]` with packed UE8M0x4 `torch.int` scales.
                Both the native EP V2 backend and the Mega backend support BF16, FP8, and MXFP4.
                If the (ranks, hidden, experts, top-k) shape is not listed in `csrc/modules/ep_v2/config/ep.hpp`,
                the native backend falls back to a default SM count.
            topk_idx: `[num_tokens, num_topk]` with `deep_ep_v2_cpp.topk_idx_t` (typically `torch.int64`), the expert
                indices selected by each token, `-1` means no selections.
                Stored by reference in the handle; must not be modified until all uses of the handle complete.
            topk_weights: `[num_tokens, num_topk]` with `torch.float`, the expert weights of each token to dispatch.
            cumulative_local_expert_recv_stats: `[num_local_experts]` with `torch.int`, a cumulative expert count
                tensor for statistics, useful for online EP load balance monitoring.
            num_experts: the number of all experts.
            num_max_tokens_per_rank: the maximum number of tokens per rank (the constructor value by default).
            expert_alignment: align the number of tokens received by each local expert to this variable: 128 with
                CPU sync, 1 without (the instantiated values).
            num_sms: the number of SMs (Xe cores) to use (0 for automatic via `get_theoretical_num_sms`); an
                explicit count must be one of the shape's tuned counts in `csrc/modules/ep_v2/config/ep.hpp`.
            num_qps: the number of RDMA QPs to use (0 for automatic via `get_theoretical_num_qps`).
            previous_event: the event to wait before actually executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            async_with_compute_stream: the current stream will not wait for the communication kernels to be
                finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the
                communication stream.
            handle: a cached handle from a previous dispatch, must be `None` (cached dispatch is not supported yet).
            do_handle_copy: retained for compatibility; must be `False`.
            do_cpu_sync: whether to synchronize with CPU to get the exact received token counts (`True` by default).
                Without it, the outputs are allocated for the worst case (with up to 32 tokens per rank).
            do_expand: whether to use the expanding layout (one slot per expert per token).
            do_zero_padding: whether to zero out the alignment padding slots in the expanded output.
                Only valid when `do_expand` is True.
            defer_epilogue: whether to defer the CPU receive-count wait and copy epilogue until
                `event.current_stream_wait()` is called. This requires `async_with_compute_stream=True`.

        Returns:
            recv_x: received tokens, the same type and tuple as the input `x`.
            recv_topk_idx: received expert indices, local to this rank (`-1` for the others); `None` in expand mode.
            recv_topk_weights: received expert weights (`None` if `topk_weights` was not provided).
            handle: the returned communication handle.
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
            With `defer_epilogue=True`, this function returns the `EventOverlap` object directly instead of the
            five-item tuple: `event.current_stream_wait()` runs the copy epilogue and returns
            `(recv_x, recv_topk_idx, recv_topk_weights, handle)`.
        """
        x_tensor = x[0] if isinstance(x, tuple) else x
        is_mxfp4 = getattr(x_tensor, "dtype", None) == torch.float4_e2m1fn_x2
        if self._mega_buffer is not None:
            return self._mega_buffer.dispatch(
                x=x,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                expert_alignment=expert_alignment,
                num_sms=num_sms,
                num_qps=num_qps,
                previous_event=previous_event,
                async_with_compute_stream=async_with_compute_stream,
                allocate_on_comm_stream=allocate_on_comm_stream,
                handle=handle,
                do_handle_copy=do_handle_copy,
                do_cpu_sync=do_cpu_sync,
                do_expand=do_expand,
                do_zero_padding=do_zero_padding,
                defer_epilogue=defer_epilogue,
            )
        assert handle is None, "Cached dispatch is not supported yet"
        assert not do_handle_copy, "`do_handle_copy` must be False; handle copying is no longer supported"
        assert not self.deterministic, "Deterministic dispatch is not supported yet"
        check_torch_deterministic()

        # Unpack SF, default values
        x, sf = x if isinstance(x, tuple) else (x, None)
        assert not is_mxfp4 or sf is not None, "MXFP4 dispatch requires scale factors"
        assert num_experts is not None, "`num_experts` is required"
        num_max_tokens_per_rank = value_or(num_max_tokens_per_rank, self.num_max_tokens_per_rank)
        expert_alignment = value_or(expert_alignment, 1)
        do_cpu_sync = value_or(do_cpu_sync, True)

        # Automatic SM and QP counts: when `num_sms == 0`, always let the C++ runtime resolve SMs after
        # agreeing on per-rank token counts across ranks (so DW-LL picks its own launch geometry even when
        # `num_max_tokens_per_rank` exceeds the DW-LL threshold, and legacy paths use the agreed token bucket).
        runtime_sms = 0 if num_sms == 0 else align(num_sms, 2)
        num_qps = self.get_theoretical_num_qps() if num_qps == 0 else num_qps
        assert num_qps <= self.num_allocated_qps, "Allocated QPs are not enough"

        result, event, deferred_epilogue = self.runtime.dispatch(
            x,
            sf,
            topk_idx,
            topk_weights,
            cumulative_local_expert_recv_stats,
            num_max_tokens_per_rank,
            num_experts,
            expert_alignment,
            runtime_sms,
            num_qps,
            previous_event,
            async_with_compute_stream,
            allocate_on_comm_stream,
            do_cpu_sync,
            do_expand,
            do_zero_padding,
            defer_epilogue,
        )
        event_overlap = EventOverlap(event)

        def finalize_dispatch(dispatch_result: tuple):
            (recv_x, recv_sf, recv_topk_idx, recv_topk_weights, *handle_values, resolved_sms) = dispatch_result
            new_handle = EPHandle(
                do_expand,
                num_experts,
                expert_alignment,
                num_max_tokens_per_rank,
                resolved_sms,
                topk_idx,
                *handle_values,
            )
            recv_x = (recv_x, recv_sf) if recv_sf is not None else recv_x
            return recv_x, recv_topk_idx, recv_topk_weights, new_handle

        # Deferred: the copy epilogue runs at `event.current_stream_wait()`
        if deferred_epilogue is not None:
            event_overlap.register_hook_after_wait(lambda: finalize_dispatch(deferred_epilogue()))
            return event_overlap
        return *finalize_dispatch(result), event_overlap

    # Pls do not call this directly; use `EPBuffer.dispatch(..., do_expand=True)` instead.
    def _direct_ll_dispatch_expanded(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: torch.Tensor,
        topk_weights: Optional[torch.Tensor] = None,
        cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
        num_experts: int = 0,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: int = 1,
        do_cpu_sync: bool = False,
        do_zero_padding: bool = False,
        num_sms: int = 0,
        num_warps: int = 0,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], None, Optional[torch.Tensor], EPHandle]:
        """
        Fused Single-Kernel Expanded Direct-Write Low-Latency (DW-LL) Dispatch.

        Produces outputs and an `EPHandle` layout-aligned with `EPBuffer.dispatch(..., do_expand=True)`:
            - `recv_x`: `[num_expanded, hidden]` (or tuple `(recv_x, recv_sf)` for FP8 / MXFP4)
            - `recv_topk_idx`: `None` (matching EP v2 expand mode)
            - `recv_topk_weights`: 1D `[num_expanded]` float32 (or `None`)
            - `handle`: `EPHandle` with exact `psum_num_recv_tokens_per_expert`,
              `num_unaligned_recv_tokens_per_expert`, `psum_num_recv_tokens_per_scaleup_rank`,
              `recv_src_metadata`, and (when `do_cpu_sync=True`) `num_recv_tokens_per_expert_list`.
        """
        assert self._mega_buffer is None, "direct_ll_dispatch_expanded requires the native EP V2 buffer"
        x, sf = x if isinstance(x, tuple) else (x, None)
        if num_max_tokens_per_rank is None:
            num_max_tokens_per_rank = self.num_max_tokens_per_rank
        (
            recv_x,
            recv_sf,
            recv_topk_weights,
            *handle_values,
            resolved_sms,
        ) = self.runtime.direct_ll_dispatch_expanded(
            x,
            sf,
            topk_idx,
            topk_weights,
            cumulative_local_expert_recv_stats,
            num_max_tokens_per_rank,
            num_experts,
            expert_alignment,
            do_cpu_sync,
            do_zero_padding,
            num_sms,
            num_warps,
        )
        handle = EPHandle(
            True,
            num_experts,
            expert_alignment,
            num_max_tokens_per_rank,
            resolved_sms,
            topk_idx,
            *handle_values,
        )
        recv_x_out = (recv_x, recv_sf) if recv_sf is not None else recv_x
        return recv_x_out, None, recv_topk_weights, handle

    def direct_ll_combine_expanded(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        num_sms: int = 0,
        num_warps: int = 0,
        out: Optional[torch.Tensor] = None,
        out_topk_weights: Optional[torch.Tensor] = None,
        apply_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Fused Single-Kernel Expanded Direct-Write Low-Latency (DW-LL) Combine.

        100% aligned with `EPBuffer.combine(..., handle=expanded_handle, topk_weights=expanded_weights, bias=bias)`:
            - Consumes expanded `[num_expanded_tokens, hidden]` BF16 rows and an `EPHandle` (from
              `direct_ll_dispatch_expanded` or `dispatch(..., do_expand=True)`).
            - Performs local multi-expert reduction (optionally fusing `x * topk_weights` in FP32 when
              `apply_weights=True`), remote P2P send, sync, and bit-exact FP32-accumulated source reduction
              in a single kernel (0 prologue barrier, 0 self-copy, 0 separate epilogue).
            - Returns `(combined_x, combined_topk_weights)` matching `EPBuffer.combine`.
        """
        assert self._mega_buffer is None, "direct_ll_combine_expanded requires the native EP V2 buffer"
        assert handle.do_expand, "direct_ll_combine_expanded requires an expanded EPHandle (`do_expand=True`)"
        if apply_weights:
            assert topk_weights is not None, "`apply_weights=True` requires `topk_weights` to be provided"
        bias_0, bias_1 = EPBuffer._unpack_bias(bias)
        combined_x, combined_topk_weights = self.runtime.direct_ll_combine_expanded(
            x,
            topk_weights,
            bias_0,
            bias_1,
            handle.recv_src_metadata,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.num_experts,
            handle.num_max_tokens_per_rank,
            num_sms,
            num_warps,
            out,
            out_topk_weights,
            0,
            apply_weights,
        )
        return combined_x, combined_topk_weights

    def _should_use_direct_ll_p2p(self, num_max_tokens_per_rank: int) -> bool:
        return bool(self.runtime.should_use_direct_ll_p2p(self.num_ranks, num_max_tokens_per_rank))

    @staticmethod
    def _unpack_bias(
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if isinstance(bias, tuple):
            assert len(bias) == 2
            return bias
        return bias, None

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        defer_epilogue: bool = False,
        apply_weights: bool = False,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor], EventOverlap], EventOverlap]:
        """
        Combine (reduce) tokens back to their source ranks (intranode PCIe peers only for now).
        When using the Mega backend, forwards to `MegaEPBuffer.combine`, accepting expanded BF16 rows for expanded handles
        or compact locally reduced partial sums otherwise. Supported options are checked by the Mega backend.
        In non-expanded layout, supply one locally combined row per received token. In expanded layout,
        `allow_multiple_reduction=False` returns each expert row and sums once on the source rank;
        `True` first reduces rows belonging to the same rank.

        Arguments:
            x: BF16 expert outputs with the same row layout as the dispatched `recv_x` (`[num_expanded_tokens, hidden]`
                when `handle.do_expand` is set, or `[num_recv_tokens, hidden]` otherwise).
            handle: the communication handle returned by `dispatch`.
            topk_weights: optional float weights, `[num_expanded_tokens]` for expanded rows or
                `[num_recv_tokens, num_topk]` for non-expanded rows. Returned in top-k order; when
                `apply_weights=True` (expanded layout only), also multiplied into each row of `x` in FP32 inside
                the combine kernel.
            bias: 0, 1 or 2 `[num_combined_tokens, hidden]` with `torch.bfloat16` final biases added to the output.
            num_sms: the number of SMs (Xe cores) to use (0 for automatic via `get_theoretical_num_sms`, tuned for
                combine; upstream reuses the dispatch SM count); an explicit count must be one of the shape's tuned
                counts in `csrc/modules/ep_v2/config/ep.hpp`.
            num_qps: the number of RDMA QPs to use (0 for automatic via `get_theoretical_num_qps`).
            previous_event: the event to wait before actually executing the kernel.
                If set, `allocate_on_comm_stream` must also be `True`.
            async_with_compute_stream: the current stream will not wait for the communication kernels to be
                finished if set.
            allocate_on_comm_stream: control whether all the allocated tensors' ownership to be on the
                communication stream.
            defer_epilogue: whether to defer the reduce epilogue until `event.current_stream_wait()` is called.
                This requires `async_with_compute_stream=True`.
            apply_weights: whether to fuse multiplying each expanded row `x[row]` by `topk_weights[row]` in FP32
                during combine (default `False`). Requires `handle.do_expand=True` and `topk_weights is not None`.

        Returns:
            combined_x: the reduced tokens, `[num_combined_tokens, hidden]` with `torch.bfloat16`.
            combined_topk_weights: the returned top-k weights, `[num_combined_tokens, num_topk]` with `torch.float`
                (`None` if `topk_weights` was not provided).
            event: the event after executing the kernel (valid only if `async_with_compute_stream` is set).
            With `defer_epilogue=True`, this function returns the `EventOverlap` object directly instead of the
            three-item tuple: `event.current_stream_wait()` runs the reduce epilogue and returns
            `(combined_x, combined_topk_weights)`.
        """
        if self._mega_buffer is not None:
            assert not apply_weights, "`apply_weights=True` is not supported by the Mega backend"
            return self._mega_buffer.combine(
                x=x,
                handle=handle,
                topk_weights=topk_weights,
                bias=bias,
                num_sms=num_sms,
                num_qps=num_qps,
                previous_event=previous_event,
                async_with_compute_stream=async_with_compute_stream,
                allocate_on_comm_stream=allocate_on_comm_stream,
                defer_epilogue=defer_epilogue,
            )
        if apply_weights:
            assert handle.do_expand, "`apply_weights=True` requires expanded layout (`handle.do_expand=True`)"
            assert topk_weights is not None, "`apply_weights=True` requires `topk_weights` to be provided"
        check_torch_deterministic()

        # Automatic SM and QP counts: when `num_sms == 0`, let the C++ runtime resolve SMs from the
        # agreed per-rank token bucket (so DW-LL picks its own launch geometry even when
        # `handle.num_max_tokens_per_rank` exceeds the DW-LL threshold).
        runtime_sms = 0 if num_sms == 0 else align(num_sms, 2)
        num_qps = self.get_theoretical_num_qps() if num_qps == 0 else num_qps
        assert num_qps <= self.num_allocated_qps, "Allocated QPs are not enough"

        bias_0, bias_1 = EPBuffer._unpack_bias(bias)
        result, event, deferred_epilogue = self.runtime.combine(
            x,
            topk_weights,
            bias_0,
            bias_1,
            handle.recv_src_metadata,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.forward_metadata,
            handle.num_experts,
            handle.num_max_tokens_per_rank,
            runtime_sms,
            num_qps,
            previous_event,
            async_with_compute_stream,
            allocate_on_comm_stream,
            handle.do_expand,
            defer_epilogue,
            apply_weights,
        )
        event_overlap = EventOverlap(event)

        # Deferred: the reduce epilogue runs at `event.current_stream_wait()`
        if deferred_epilogue is not None:
            event_overlap.register_hook_after_wait(lambda: tuple(deferred_epilogue()))
            return event_overlap
        combined_x, combined_topk_weights = result
        return combined_x, combined_topk_weights, event_overlap
