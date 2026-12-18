# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License (ported from upstream DeepEP tests/ep/test_ep.py).
# Modifications Copyright (c) 2026 Intel Corporation.

"""Port of upstream DeepEP's tests/ep/test_ep.py to the deep_symm EP v2 XPU buffer (`deep_ep_v2_cpp`).

Kept structurally identical to upstream; the options and operations the XPU port does not support yet are asserted
out (unsupported flags) or skipped (the `SUPPORTS_*` constants below), so the rest runs unchanged. The default
configuration (8 processes, hidden 7168, 256 experts, top-6) is the generic benchmark shape instantiated by the
extension; `--num-processes` and the MoE settings must stay on an instantiated shape.

Usage (built with `DEEPSYMM_ENABLE_EP_V2=1`, PYTHONPATH including this repo):
    ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 python tests/ep_v2/test_ep.py --num-processes 4 --allow-hybrid-mode 0

By default, 8-rank `EPBuffer` uses the native EP v2 backend. To opt into the Mega backend, set `EP_CUSTOMIZED_IMPL`:
    EP_CUSTOMIZED_IMPL=1 python tests/ep_v2/test_ep.py --num-processes 8 --fp8-dispatch-only --test-first-only \
        --ignore-local-traffic --allow-hybrid-mode 0 --defer-epilogue 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import deep_ep_v2_cpp
import utils.envs as envs
from utils.envs import dist_print, init_dist, init_seed
from utils.gate import get_unbalanced_scores
from utils.math import (
    align,
    calc_diff,
    count_bytes,
    per_token_cast_back,
    per_token_cast_back_mxfp4,
    per_token_cast_to_fp8,
    per_token_cast_to_mxfp4,
    safe_div,
)
from utils.refs import (
    combine as ref_combine,
    dispatch as ref_dispatch,
    generate_pre_combine_data,
    ordered_accumulate,
)
from utils.testing import bench_kineto

from deep_symm.ep_v2.buffers.ep import EPBuffer

topk_idx_t = deep_ep_v2_cpp.topk_idx_t

# Features the XPU port does not implement yet; the test skips the operations that need them (see the asserts in
# `check_supported` for the options that are instead rejected outright)
SUPPORTS_NONEXPAND_COMBINE = True
SUPPORTS_CACHED_DISPATCH = False  # `reuse_slot_indices` is not instantiated
# Default receive buffer capacities (`--num-max-tokens 0` picks the smallest fitting bucket)
CPU_SYNC_NUM_MAX_TOKENS = (4096, 8192, 16384, 32768, 65536, 131072, 262144)
NO_CPU_SYNC_NUM_MAX_TOKENS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


class _DeepEP:
    EPBuffer = EPBuffer
    topk_idx_t = topk_idx_t


deep_ep = _DeepEP()


def uses_mega_backend(buffer: EPBuffer) -> bool:
    # `EPBuffer` picks its backend from the group: eight ranks delegate to the Mega EP buffer
    return getattr(buffer, "_mega_buffer", None) is not None


def check_mega_supported(args: argparse.Namespace) -> None:
    assert args.do_cpu_sync, "the Mega backend requires --do-cpu-sync 1 (unset EP_CUSTOMIZED_IMPL for --do-cpu-sync 0)"
    assert args.test_first_only, "the Mega backend currently requires --test-first-only"
    assert not args.defer_epilogue, "the Mega backend requires --defer-epilogue 0"
    assert not args.prefer_overlap_with_compute, "the Mega backend does not support compute-stream overlap"


def check_supported(args: argparse.Namespace) -> None:
    assert not args.allow_hybrid_mode, "hybrid mode is not supported, pass --allow-hybrid-mode 0"
    assert not args.deterministic, "the deterministic sort is not validated yet (drop --deterministic)"
    assert args.num_tokens <= args.num_max_tokens, "--num-tokens must fit in --num-max-tokens"
    assert args.num_sms == 0 or args.num_sms > 0, "num_sms"


# noinspection PyUnusedLocal,PyShadowingNames
def enumerate_ep_modes(args: argparse.Namespace):
    for expert_alignment in (128,) if args.do_cpu_sync else (1,):
        for use_fp8_dispatch in (1,) if args.fp8_dispatch_only else (1, 0):
            for num_bias in (0, 1, 2):
                for with_previous_event in (0, 1):
                    for async_with_compute_stream in (1,) if args.defer_epilogue else (0, 1):
                        for allocate_on_comm_stream in (1,) if with_previous_event else (0, 1):
                            yield (
                                expert_alignment,
                                use_fp8_dispatch,
                                num_bias,
                                with_previous_event,
                                async_with_compute_stream,
                                allocate_on_comm_stream,
                            )


def launch(
    buffer: deep_ep.EPBuffer,
    name: str,
    with_previous_event: int,
    async_with_compute_stream: int,
    defer_epilogue: int,
    params: dict,
):
    if with_previous_event:
        params.update(previous_event=buffer.capture())
    stream_before = torch.xpu.current_stream()
    result = getattr(buffer, name)(defer_epilogue=defer_epilogue, **params)
    assert torch.xpu.current_stream() == stream_before, (
        f"{name} leaked current XPU stream: expected {stream_before}, got {torch.xpu.current_stream()}"
    )
    if defer_epilogue:
        result = (*result.current_stream_wait(), result)
    elif async_with_compute_stream:
        result[-1].current_stream_wait()
    if name == "dispatch" and isinstance(result[0], tuple) and result[0][0].dtype == torch.float4_e2m1fn_x2:
        # Packed MXFP4 is compared and gathered as raw bytes
        result = ((result[0][0].view(torch.uint8), result[0][1]), *result[1:])
    return result


def fold_expanded(expanded: tuple[torch.Tensor] | torch.Tensor, indices: torch.Tensor, valid_mask: torch.Tensor):
    if not isinstance(expanded, torch.Tensor):
        return tuple(fold_expanded(t, indices, valid_mask) for t in expanded)

    total = indices.shape[0]
    chunk = 16384
    if total <= chunk:
        gathered = expanded[indices]
        first_valid_idx = valid_mask.to(torch.int).argmax(dim=1)
        folded = gathered[torch.arange(total, device="xpu"), first_valid_idx]
        result = (gathered == folded.unsqueeze(1)).all(dim=-1)
        result = result | (~valid_mask)
        assert result.all()
        return folded

    out = torch.empty((total, expanded.shape[1]), dtype=expanded.dtype, device=expanded.device)
    for s in range(0, total, chunk):
        e = min(s + chunk, total)
        out[s:e] = fold_expanded(expanded, indices[s:e], valid_mask[s:e])
    return out


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test_dispatch_combine(buffer: deep_ep.EPBuffer, args: argparse.Namespace):
    # Settings
    use_mega = uses_mega_backend(buffer)
    bench_barrier = buffer.barrier
    num_scaleout_ranks, num_scaleup_ranks = buffer.get_logical_domain_size()
    num_allocated_qps = buffer.num_allocated_qps
    num_max_tokens_per_rank, num_tokens, hidden = (
        args.num_max_tokens,
        args.num_tokens,
        args.hidden,
    )
    num_topk, num_experts = args.num_topk, args.num_experts
    num_local_experts = num_experts // buffer.num_ranks
    num_sms = args.num_sms  # 0: the dispatch / combine kernels pick the tuned Xe core count per op and tokens
    num_qps = args.num_qps
    dist_print(
        f"Config:\n"
        f" > Ranks: {num_scaleout_ranks} x {num_scaleup_ranks}\n"
        f" > Experts: {num_topk}/{num_experts}\n"
        f" > Tokens: {num_tokens} (max: {num_max_tokens_per_rank}), hidden: {hidden}\n"
        f" > #SM: {num_sms}, #QPs: {num_qps}/{num_allocated_qps}\n",
        once_in_node=True,
    )

    # Construct expert selections first (may have an unbalanced ratio here)
    scores = get_unbalanced_scores(
        num_tokens, num_experts, buffer.num_ranks, num_topk, args.unbalanced_ratio, args.precise_unbalanced_ratio
    )
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)
    if args.masked_ratio > 0:
        rand_mask = torch.rand_like(topk_idx, dtype=torch.float)
        topk_idx.masked_fill_(rand_mask < args.masked_ratio, -1)
        topk_weights.masked_fill_(topk_idx < 0, 0)

    # Run all tests
    dist_print("Running all test cases:", once_in_node=True)
    for (
        expert_alignment,
        use_fp8_dispatch,
        num_bias,
        with_previous_event,
        async_with_compute_stream,
        allocate_on_comm_stream,
    ) in enumerate_ep_modes(args):
        dist_print(
            f" > Testing with "
            f"{expert_alignment=}, {use_fp8_dispatch=}, {num_bias=}, "
            f"{with_previous_event=}, {async_with_compute_stream=}, {allocate_on_comm_stream=} ...",
            once_in_node=True,
        )

        # Random data
        # TODO: support top-k groups
        x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu")
        if use_fp8_dispatch:
            x = per_token_cast_to_mxfp4(x) if args.mxfp4_dispatch else per_token_cast_to_fp8(x)
        sched_tokens = args.num_tokens if args.do_cpu_sync else num_max_tokens_per_rank
        ep8_dispatch_forward = (not use_mega) and buffer.num_ranks == 8 and sched_tokens >= 16
        ep8_combine_forward = (not use_mega) and buffer.num_ranks == 8
        check_source = use_fp8_dispatch and not args.skip_check and ep8_dispatch_forward
        if check_source:
            local_source = x[0].view(torch.uint8).cpu()
            local_source_sf = x[1].view(torch.uint8).cpu()
        bias = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") if num_bias == 1 else None
        if num_bias == 2:
            bias = tuple(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="xpu") for _ in range(num_bias))
            assert len(bias) == 2  # To prevent linter warning

        def get_recv_x_bf16(recv_x) -> torch.Tensor:
            if use_fp8_dispatch:
                if args.mxfp4_dispatch:
                    return per_token_cast_back_mxfp4(recv_x[0], recv_x[1])
                return per_token_cast_back(recv_x[0], recv_x[1])
            else:
                return recv_x

        # Test correctness with NCCL reference
        if not args.skip_check:
            (
                ref_recv_x,
                ref_recv_topk_idx,
                ref_recv_topk_weights,
                ref_recv_src_token_idx,
                ref_num_recv_tokens_per_rank,
            ) = ref_dispatch(x, topk_idx, topk_weights, num_max_tokens_per_rank, num_experts)
            if check_source:
                source_ids = ref_recv_src_token_idx.cpu().long()
                payload_cols = local_source.shape[1]
                sf_cols = local_source_sf.shape[1]
                expected_payload = torch.empty((source_ids.numel(), payload_cols), dtype=torch.uint8, device="cpu")
                expected_sf = torch.empty((source_ids.numel(), sf_cols), dtype=torch.uint8, device="cpu")
                for src in range(buffer.num_ranks):
                    src_tokens = args.num_tokens
                    source = (
                        local_source
                        if src == dist.get_rank()
                        else torch.empty((src_tokens, payload_cols), dtype=torch.uint8, device="cpu")
                    )
                    source_sf = (
                        local_source_sf
                        if src == dist.get_rank()
                        else torch.empty((src_tokens, sf_cols), dtype=torch.uint8, device="cpu")
                    )
                    dist.broadcast(source, src=src)
                    dist.broadcast(source_sf, src=src)
                    selected = source_ids // num_max_tokens_per_rank == src
                    expected_payload[selected] = source[source_ids[selected] % num_max_tokens_per_rank]
                    expected_sf[selected] = source_sf[source_ids[selected] % num_max_tokens_per_rank]
            ref_recv_x_bf16_size = (ref_recv_x[0].shape[0], hidden) if use_fp8_dispatch else tuple(ref_recv_x.size())

            if args.allow_multiple_reduction:
                # Should be the same as the trigger condition of DeepEP's hybrid combine, which performs intra-scaleup reduction first
                if args.allow_hybrid_mode and num_scaleout_ranks > 1:
                    reduced_combine_recipe = (True, True)
                    combine_recipe = (True, True)
                else:
                    reduced_combine_recipe = (True, False)
                    combine_recipe = (True, False)
            else:
                reduced_combine_recipe = (False, False)
                combine_recipe = (True, False)
            ref_y = generate_pre_combine_data(
                dist.get_rank() * num_max_tokens_per_rank + torch.arange(num_tokens, device="xpu"),
                num_max_tokens_per_rank,
                num_topk,
                hidden,
            )
            ref_y[topk_idx == -1] = 0
            ref_reduced_combined_y = ref_combine(
                ref_y.clone() if reduced_combine_recipe != combine_recipe else ref_y,
                topk_idx,
                num_scaleout_ranks,
                num_scaleup_ranks,
                num_experts,
                bias,
                *reduced_combine_recipe,
            )
            if SUPPORTS_NONEXPAND_COMBINE:
                if reduced_combine_recipe == combine_recipe:
                    ref_combined_y = ref_reduced_combined_y
                else:
                    ref_combined_y = ref_combine(
                        ref_y, topk_idx, num_scaleout_ranks, num_scaleup_ranks, num_experts, bias, *combine_recipe
                    )  # Reduce within rank, then globally, for non-expand combine mode
            del ref_y
            torch.xpu.empty_cache()
            torch.xpu.synchronize()

        # Do dispatch
        dispatch_args = dict(
            x=(x[0].view(torch.float4_e2m1fn_x2), x[1]) if use_fp8_dispatch and args.mxfp4_dispatch else x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_sms=num_sms,
            num_qps=num_qps,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_experts=num_experts,
            expert_alignment=expert_alignment,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
            do_cpu_sync=args.do_cpu_sync,
        )
        recv_x, recv_topk_idx, recv_topk_weights, handle, dispatch_event = launch(
            buffer, "dispatch", with_previous_event, async_with_compute_stream, args.defer_epilogue, dispatch_args
        )
        recv_x_bf16 = get_recv_x_bf16(recv_x) if args.deterministic else None
        num_recv_rows = recv_x[0].shape[0] if use_fp8_dispatch else recv_x.shape[0]

        # Expanding mode
        expanded_dispatch_args = dispatch_args | dict(do_expand=True)
        (
            expanded_recv_x,
            expanded_recv_topk_idx,
            expanded_recv_topk_weights,
            expanded_handle,
            expanded_dispatch_event,
        ) = launch(
            buffer,
            "dispatch",
            with_previous_event,
            async_with_compute_stream,
            args.defer_epilogue,
            expanded_dispatch_args,
        )
        expanded_recv_x_bf16 = (
            get_recv_x_bf16(expanded_recv_x) if (args.deterministic or SUPPORTS_CACHED_DISPATCH) else None
        )

        # Cached mode (cached dispatch reuses the slot indices, not instantiated on XPU)
        if SUPPORTS_CACHED_DISPATCH:
            cached_dispatch_args = dict(
                x=x,
                num_sms=num_sms,
                num_qps=num_qps,
                async_with_compute_stream=async_with_compute_stream,
                allocate_on_comm_stream=allocate_on_comm_stream,
                handle=handle,
            )
            cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle, cached_dispatch_event = (
                launch(
                    buffer,
                    "dispatch",
                    with_previous_event,
                    async_with_compute_stream,
                    args.defer_epilogue,
                    cached_dispatch_args,
                )
            )

            # Cached expanding mode with zero padding
            cached_expanded_dispatch_args = cached_dispatch_args | dict(
                topk_weights=topk_weights,
                do_expand=True,
                do_zero_padding=True,
                handle=expanded_handle,
            )
            cached_expanded_recv_x, _, cached_expanded_recv_topk_weights, _, _ = launch(
                buffer,
                "dispatch",
                with_previous_event,
                async_with_compute_stream,
                args.defer_epilogue,
                cached_expanded_dispatch_args,
            )

        # Count the number of received tokens
        num_recv_tokens = handle.psum_num_recv_tokens_per_scaleup_rank[-1].item()
        assert num_recv_tokens == expanded_handle.psum_num_recv_tokens_per_scaleup_rank[-1].item(), (
            "Expand should not affect the number of received tokens."
        )
        num_expanded_tokens = expanded_handle.psum_num_recv_tokens_per_expert[-1].item()

        # Construction the input data for DeepEP combine
        src_token_global_idx = handle.recv_src_metadata[:num_recv_tokens, 0]
        if not args.skip_check:
            sorted_src_token_global_idx = torch.sort(src_token_global_idx).values
            assert torch.equal(ref_recv_src_token_idx, sorted_src_token_global_idx), (
                f"{ref_recv_src_token_idx=}, {sorted_src_token_global_idx=}"
            )
        if SUPPORTS_NONEXPAND_COMBINE:
            input_for_combine = torch.empty((num_recv_rows, hidden), dtype=torch.bfloat16, device="xpu")
            chunk = 8192
            for s in range(0, num_recv_tokens, chunk):
                e = min(s + chunk, num_recv_tokens)
                local_y = generate_pre_combine_data(
                    src_token_global_idx[s:e], num_max_tokens_per_rank, num_topk, hidden
                )
                local_y[recv_topk_idx[s:e] == -1] = 0
                input_for_combine[s:e] = ordered_accumulate(local_y)

        expanded_src_token_global_idx = expanded_handle.recv_src_metadata[:num_recv_tokens, 0]
        if not args.skip_check:
            sorted_expanded_src_token_global_idx = torch.sort(expanded_src_token_global_idx).values
            assert torch.equal(ref_recv_src_token_idx, sorted_expanded_src_token_global_idx), (
                f"{ref_recv_src_token_idx=}, {sorted_expanded_src_token_global_idx=}"
            )
        # We put an extra row to conveniently handle the -1 index
        num_expanded_rows = expanded_recv_x[0].shape[0] if use_fp8_dispatch else expanded_recv_x.shape[0]
        input_for_expand_combine = torch.empty((num_expanded_rows + 1, hidden), dtype=torch.bfloat16, device="xpu")
        chunk = 8192
        for s in range(0, num_recv_tokens, chunk):
            e = min(s + chunk, num_recv_tokens)
            local_y_expand = generate_pre_combine_data(
                expanded_src_token_global_idx[s:e], num_max_tokens_per_rank, num_topk, hidden
            )
            input_for_expand_combine[expanded_handle.recv_src_metadata[s:e, 2:].flatten()] = local_y_expand.view(
                -1, hidden
            )
        input_for_expand_combine = input_for_expand_combine[:-1, ...]

        # Do combine (non-expand layout)
        if SUPPORTS_NONEXPAND_COMBINE:
            combine_args = dict(
                x=input_for_combine,
                topk_weights=recv_topk_weights,
                bias=bias,
                handle=handle,
                num_sms=num_sms,
                num_qps=num_qps,
                async_with_compute_stream=async_with_compute_stream,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )
            combined_x, combined_topk_weights, combine_event = launch(
                buffer, "combine", with_previous_event, async_with_compute_stream, args.defer_epilogue, combine_args
            )

        # Reduced combine
        reduced_combine_args = dict(
            x=input_for_expand_combine,
            topk_weights=expanded_recv_topk_weights,
            bias=bias,
            handle=expanded_handle,
            num_sms=num_sms,
            num_qps=num_qps,
            async_with_compute_stream=async_with_compute_stream,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        reduced_combined_x, reduced_combined_topk_weights, reduced_combine_event = launch(
            buffer, "combine", with_previous_event, async_with_compute_stream, args.defer_epilogue, reduced_combine_args
        )

        assert not (args.dump_profile_traces and args.skip_perf_test), (
            "`--skip-perf-test` should not be specified when `--dump-profile-traces` is provided"
        )
        if not args.skip_perf_test:
            bench_combine_args = combine_args if SUPPORTS_NONEXPAND_COMBINE else None
            bench_reduced_combine_args = reduced_combine_args

            # Profiling
            def get_trace_path(prefix: str):
                return (
                    None
                    if not args.dump_profile_traces
                    else f"{args.dump_profile_traces}/{prefix}_rank{buffer.rank_idx}.json"
                )

            if use_mega:
                # Mega copies the packed inbox out; expanded dispatch permutes straight from it; expanded combine unpermutes first
                dispatch_kernels = ("EpDispatchLLKernel", "EpDispatchCopy")
                expanded_dispatch_kernels = ("EpDispatchLLKernel", "LocalPermuteCopy")
                nonexpand_combine_kernels = ("EpCombine",)
                combine_kernels = ("EpCombine", "MoeGather")
            else:
                ll_bucket = min(num_max_tokens_per_rank, 1 << (max(1, num_tokens) - 1).bit_length())
                auto_direct_ll = buffer._should_use_direct_ll_p2p(ll_bucket)
                dispatch_kernels = ("dispatch_impl", "dispatch_copy_epilogue_impl")
                expanded_dispatch_kernels = (
                    ("direct_ll_dispatch_expanded",)
                    if auto_direct_ll
                    else ("dispatch_impl", "dispatch_copy_epilogue_impl")
                )
                nonexpand_combine_kernels = ("combine_impl", "combine_reduce_epilogue_impl")
                combine_kernels = (
                    ("direct_ll_combine_expanded",)
                    if (auto_direct_ll and args.allow_multiple_reduction)
                    else ("combine_impl", "combine_reduce_epilogue_impl")
                )

            # Calculate the number of tokens that are sent to the other scaleout peers
            dst_scaleout_rank_idx = topk_idx // (num_experts // num_scaleout_ranks)
            num_scaleout_send_tokens = 0
            for i in range(num_scaleout_ranks if num_scaleout_ranks > 1 else 0):
                if args.ignore_local_traffic and i == dist.get_rank() // num_scaleup_ranks:
                    continue
                num_scaleout_send_tokens += (dst_scaleout_rank_idx == i).any(dim=1).sum().item()

            # Calculate the number of tokens that are received via the other scaleup peers
            num_scaleup_recv_tokens = num_recv_tokens
            if args.ignore_local_traffic:
                num_scaleup_recv_tokens -= (
                    (
                        src_token_global_idx // num_max_tokens_per_rank % num_scaleup_ranks
                        == dist.get_rank() % num_scaleup_ranks
                    )
                    .sum()
                    .item()
                )

            # Synchronize
            # To prevent later dispatch's results to affect other ranks' previous correctness tests
            # Another way to do this is, update the previous event
            torch.xpu.synchronize()

            def bench_launch(name: str, params: dict):
                return launch(buffer, name, with_previous_event, async_with_compute_stream, args.defer_epilogue, params)

            # Test dispatch performance
            num_bytes_per_dispatch_token = safe_div(
                count_bytes(recv_x, recv_topk_idx, recv_topk_weights), recv_topk_idx.size(0)
            )
            num_scaleup_bytes = num_bytes_per_dispatch_token * num_scaleup_recv_tokens  # Received via scaleup
            num_scaleout_bytes = num_bytes_per_dispatch_token * num_scaleout_send_tokens  # Send via scaleout
            t, copy_t = (
                *bench_kineto(
                    lambda: bench_launch("dispatch", dispatch_args),
                    kernel_names=dispatch_kernels,
                    barrier_comm_profiling=True,
                    barrier=bench_barrier,
                    trace_path=get_trace_path("dispatch"),
                ),
                0,
            )[:2]
            dist_print(
                f"   * EP: {buffer.rank_idx:3}/{buffer.num_ranks} | "
                f"dispatch: "
                f"{num_scaleout_bytes / t / 1e9:.1f} GB/s (SO), "
                f"{num_scaleup_bytes / t / 1e9:.1f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | "
                + (
                    f"copy: {2 * num_recv_tokens * num_bytes_per_dispatch_token / copy_t / 1e9:.1f} GB/s, {copy_t * 1e6:.3f} us"
                    if copy_t
                    else "copy: none"
                )
            )

            # Test expanded dispatch performance
            bench_expanded_dispatch_args = (
                (expanded_dispatch_args | dict(num_sms=0))
                if (not use_mega and auto_direct_ll)
                else expanded_dispatch_args
            )
            num_bytes_per_dispatch_token_meta = safe_div(
                count_bytes(expanded_handle.recv_src_metadata), expanded_handle.recv_src_metadata.size(0)
            )
            t, *copy_ts = bench_kineto(
                lambda: bench_launch("dispatch", bench_expanded_dispatch_args),
                kernel_names=expanded_dispatch_kernels,
                barrier_comm_profiling=True,
                barrier=bench_barrier,
                trace_path=get_trace_path("expanded_dispatch"),
            )
            copy_t = sum(copy_ts)
            dist_print(
                f"   - EP: {buffer.rank_idx:3}/{buffer.num_ranks} | "
                f"expanded dispatch: "
                f"{num_scaleout_bytes / t / 1e9:.1f} GB/s (SO), "
                f"{num_scaleup_bytes / t / 1e9:.1f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | "
                + (
                    f"copy: {(num_recv_tokens * (num_bytes_per_dispatch_token_meta + num_bytes_per_dispatch_token) + num_expanded_tokens * num_bytes_per_dispatch_token) / copy_t / 1e9:.1f} GB/s, {copy_t * 1e6:.3f} us"
                    if copy_t
                    else "copy: fused"
                )
            )

            # Test cached dispatch performance
            if SUPPORTS_CACHED_DISPATCH:
                t, copy_t = bench_kineto(
                    lambda: bench_launch("dispatch", cached_dispatch_args),
                    kernel_names=("dispatch_impl", "dispatch_copy_epilogue_impl"),
                    barrier_comm_profiling=True,
                    barrier=bench_barrier,
                    trace_path=get_trace_path("cached_dispatch"),
                )
                dist_print(
                    f"   # EP: {buffer.rank_idx:3}/{buffer.num_ranks} | "
                    f"cached dispatch: "
                    f"{num_scaleout_bytes / t / 1e9:.1f} GB/s (SO), "
                    f"{num_scaleup_bytes / t / 1e9:.1f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | "
                    f"copy: {2 * num_scaleup_bytes / copy_t / 1e9:.1f} GB/s, {copy_t * 1e6:.3f} us"
                )

            # Test combine performance
            num_bytes_per_combine_token = hidden * 2 + safe_div(count_bytes(recv_topk_weights), num_recv_rows)
            num_bias_bytes = count_bytes(bias)
            num_reduction_write_bytes = count_bytes(reduced_combined_x, reduced_combined_topk_weights)

            def get_combine_bytes(is_expand_mode: bool) -> tuple[float, float, float]:
                num_experts_per_rank = num_experts // (num_scaleup_ranks * num_scaleout_ranks)
                num_experts_per_scaleout_rank = num_experts_per_rank * num_scaleup_ranks

                def get_unique_and_valid_dst_count(
                    dst_idx: torch.Tensor,
                    ignored_nums_l: int | None = None,
                    ignored_nums_r: int | None = None,
                    max_num_in_dst_idx: int = num_experts - 1,
                ) -> int:
                    """
                    Get the number of valid destinations, with deduplication within each token and numbers within `[ignored_nums_l, ignored_nums_r)` being ignored
                    """
                    dst_idx = dst_idx.clone()
                    ignore_mask = dst_idx == -1
                    if args.ignore_local_traffic and ignored_nums_l is not None:
                        assert ignored_nums_r is not None
                        ignore_mask |= (dst_idx >= ignored_nums_l) & (dst_idx < ignored_nums_r)
                    dst_idx = dst_idx + torch.arange(
                        0, dst_idx.shape[0], dtype=dst_idx.dtype, device=dst_idx.device
                    ).unsqueeze(-1) * (max_num_in_dst_idx + 1)  # So that different rows will have different values
                    dst_idx[ignore_mask] = dst_idx[0][
                        0
                    ].item()  # So that these `-1`s won't affect the count of unique numbers
                    return torch.unique(dst_idx, sorted=False).numel()

                if not args.allow_multiple_reduction:
                    # No multiple reduction
                    if not is_expand_mode:
                        num_scaleup_tokens = num_scaleup_recv_tokens
                        num_scaleout_tokens = get_unique_and_valid_dst_count(
                            topk_idx // num_experts_per_rank,
                            buffer.scaleout_rank_idx * num_scaleup_ranks,
                            (buffer.scaleout_rank_idx + 1) * num_scaleup_ranks,
                        )
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx // num_experts_per_rank)
                    else:
                        tokens_src_rank_idx = src_token_global_idx // num_max_tokens_per_rank
                        if args.ignore_local_traffic:
                            num_scaleup_tokens = (
                                (recv_topk_idx[:num_recv_tokens] != -1)[
                                    tokens_src_rank_idx % num_scaleup_ranks != buffer.scaleup_rank_idx
                                ]
                                .sum()
                                .item()
                            )
                        else:
                            num_scaleup_tokens = (recv_topk_idx[:num_recv_tokens] != -1).sum().item()
                        num_scaleout_tokens = get_unique_and_valid_dst_count(
                            topk_idx,
                            buffer.scaleout_rank_idx * num_experts_per_scaleout_rank,
                            (buffer.scaleout_rank_idx + 1) * num_experts_per_scaleout_rank,
                        )
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx)
                else:
                    # With `allow_multiple_reduction`, "combine" has exactly the same number of tokens as "dispatch"
                    num_scaleup_tokens = num_scaleup_recv_tokens
                    num_scaleout_tokens = num_scaleout_send_tokens
                    if args.allow_hybrid_mode:
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(
                            topk_idx // num_experts_per_scaleout_rank
                        )
                    else:
                        num_reduction_read_tokens = get_unique_and_valid_dst_count(topk_idx // num_experts_per_rank)
                if not args.ignore_local_traffic and num_scaleout_ranks == 1:
                    num_scaleout_tokens = 0
                return (
                    num_scaleout_tokens * num_bytes_per_combine_token,
                    num_scaleup_tokens * num_bytes_per_combine_token,
                    num_reduction_read_tokens * num_bytes_per_combine_token,
                )

            if SUPPORTS_NONEXPAND_COMBINE:
                num_scaleout_bytes, num_scaleup_bytes, num_reduction_read_bytes = get_combine_bytes(False)
                t, *copy_ts = bench_kineto(
                    lambda: bench_launch("combine", bench_combine_args),
                    kernel_names=nonexpand_combine_kernels,
                    barrier_comm_profiling=True,
                    barrier=bench_barrier,
                    trace_path=get_trace_path("combine"),
                )
                copy_t = sum(copy_ts)
                dist_print(
                    f"   @ EP: {buffer.rank_idx:3}/{buffer.num_ranks} | "
                    f"combine: "
                    f"{num_scaleout_bytes / t / 1e9:.1f} GB/s (SO), "
                    f"{num_scaleup_bytes / t / 1e9:.1f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | "
                    + (
                        f"reduce: {(num_bias_bytes + num_reduction_read_bytes + num_reduction_write_bytes) / copy_t / 1e9:.1f} GB/s, {copy_t * 1e6:.3f} us"
                        if copy_t
                        else "reduce: none"
                    )
                )

            # Test reduced combine performance
            bench_reduced_combine_args_eff = (
                (bench_reduced_combine_args | dict(num_sms=0))
                if (not use_mega and auto_direct_ll and args.allow_multiple_reduction)
                else bench_reduced_combine_args
            )
            num_scaleout_bytes, num_scaleup_bytes, num_reduction_read_bytes = get_combine_bytes(True)
            t, *copy_ts = bench_kineto(
                lambda: bench_launch("combine", bench_reduced_combine_args_eff),
                kernel_names=combine_kernels,
                barrier_comm_profiling=True,
                barrier=bench_barrier,
                trace_path=get_trace_path("reduced_combine"),
            )
            copy_t = sum(copy_ts)
            if use_mega:
                # Mega's reduce kernel is the expert-side local unpermute (the source-side reduction is fused into the
                # communication kernel): read every routed expert row, write one BF16 partial per received token
                num_unpermute_rows = (expanded_handle.recv_src_metadata[:num_recv_tokens, 2:] >= 0).sum().item()
                num_reduce_bytes = (num_unpermute_rows + num_recv_tokens) * hidden * 2
            else:
                num_reduce_bytes = num_bias_bytes + num_reduction_read_bytes + num_reduction_write_bytes
            dist_print(
                f"   + EP: {buffer.rank_idx:3}/{buffer.num_ranks} | "
                f"reduced combine: "
                f"{num_scaleout_bytes / t / 1e9:.1f} GB/s (SO), "
                f"{num_scaleup_bytes / t / 1e9:.1f} GB/s (SU), {t * 1e6:.3f} us, {num_scaleup_bytes:.0f} bytes | "
                + (
                    f"reduce: {num_reduce_bytes / copy_t / 1e9:.1f} GB/s, {copy_t * 1e6:.3f} us"
                    if copy_t
                    else "reduce: fused"
                )
            )
            dist_print(once_in_node=True)

        # Checks
        # NOTES: we do checks after the performance tests, as we may modify some tensors
        if SUPPORTS_NONEXPAND_COMBINE:
            del input_for_combine, combine_args
        del input_for_expand_combine, reduced_combine_args
        torch.xpu.empty_cache()
        if not args.skip_check:
            # Handles retain the original routing indices
            assert handle.topk_idx is topk_idx
            if SUPPORTS_CACHED_DISPATCH:
                assert cached_handle.topk_idx is topk_idx
                assert handle.topk_idx.data_ptr() == cached_handle.topk_idx.data_ptr()

            # Make the valid part of the whole tensor for no CPU sync mode
            if not args.do_cpu_sync:
                if use_fp8_dispatch:
                    recv_x = (recv_x[0][:num_recv_tokens], recv_x[1][:num_recv_tokens])
                    if SUPPORTS_CACHED_DISPATCH:
                        cached_recv_x = (cached_recv_x[0][:num_recv_tokens], cached_recv_x[1][:num_recv_tokens])
                else:
                    recv_x = recv_x[:num_recv_tokens]
                    if SUPPORTS_CACHED_DISPATCH:
                        cached_recv_x = cached_recv_x[:num_recv_tokens]
                if recv_x_bf16 is not None:
                    recv_x_bf16 = recv_x_bf16[:num_recv_tokens]
                recv_topk_idx = recv_topk_idx[:num_recv_tokens]
                recv_topk_weights = recv_topk_weights[:num_recv_tokens]
                num_recv_rows = recv_x[0].shape[0] if use_fp8_dispatch else recv_x.shape[0]
                if SUPPORTS_CACHED_DISPATCH:
                    cached_recv_topk_idx = cached_recv_topk_idx[:num_recv_tokens]
                handle.recv_src_metadata = handle.recv_src_metadata[:num_recv_tokens]
                expanded_handle.recv_src_metadata = expanded_handle.recv_src_metadata[:num_recv_tokens]

            expanded_indices = expanded_handle.recv_src_metadata[:, 2:]
            expanded_mask = expanded_indices >= 0
            valid_expanded_indices = expanded_indices[expanded_mask]

            # Make sure deterministic mode works by doing the dispatch twice
            if args.deterministic:
                recv_x_twice, recv_topk_idx_twice, recv_topk_weights_twice, handle_twice, dispatch_event_twice = launch(
                    buffer,
                    "dispatch",
                    with_previous_event,
                    async_with_compute_stream,
                    args.defer_epilogue,
                    dispatch_args,
                )
                if not args.do_cpu_sync:
                    assert num_recv_tokens == handle_twice.psum_num_recv_tokens_per_scaleup_rank[-1].item()
                recv_x_twice_bf16 = get_recv_x_bf16(recv_x_twice)
                assert torch.equal(recv_x_bf16, recv_x_twice_bf16)
                assert torch.equal(recv_topk_idx, recv_topk_idx_twice[:num_recv_tokens])
                assert torch.equal(recv_topk_weights, recv_topk_weights_twice[:num_recv_tokens])
                assert torch.equal(
                    handle.recv_src_metadata[:, :1], handle_twice.recv_src_metadata[:num_recv_tokens, :1]
                )

                (
                    expanded_recv_x_twice,
                    expanded_recv_topk_idx_twice,
                    expanded_recv_topk_weights_twice,
                    expanded_handle_twice,
                    expanded_dispatch_event_twice,
                ) = launch(
                    buffer,
                    "dispatch",
                    with_previous_event,
                    async_with_compute_stream,
                    args.defer_epilogue,
                    expanded_dispatch_args,
                )
                expanded_recv_x_twice_bf16 = get_recv_x_bf16(expanded_recv_x_twice)
                assert torch.equal(
                    expanded_recv_x_bf16[valid_expanded_indices], expanded_recv_x_twice_bf16[valid_expanded_indices]
                )
                if expert_alignment == 1:
                    assert torch.equal(
                        expanded_recv_topk_weights, expanded_recv_topk_weights_twice
                    )  # Only check for `topk_weight` if `expert_alignment == 1`, since its padding isn't initialized

            # Test cumulative stats counter
            cumulative_local_expert_recv_stats = torch.zeros((num_local_experts,), dtype=torch.int, device="xpu")
            dispatch_args["cumulative_local_expert_recv_stats"] = cumulative_local_expert_recv_stats
            launch(
                buffer, "dispatch", with_previous_event, async_with_compute_stream, args.defer_epilogue, dispatch_args
            )

            # Expanded checks
            assert expanded_recv_topk_idx is None
            assert expanded_handle.recv_src_metadata.size(0) == num_recv_tokens
            expanded_safe_indices = expanded_indices.clone()
            expanded_safe_indices[~expanded_mask] = 0

            # Cached expand checks: compare valid token slots and verify padding is zeroed
            if SUPPORTS_CACHED_DISPATCH:
                cached_expanded_recv_x_bf16 = get_recv_x_bf16(cached_expanded_recv_x)

                assert torch.equal(
                    expanded_recv_x_bf16[valid_expanded_indices], cached_expanded_recv_x_bf16[valid_expanded_indices]
                )
                assert torch.equal(
                    expanded_recv_topk_weights[valid_expanded_indices],
                    cached_expanded_recv_topk_weights[valid_expanded_indices],
                )

                # Zero padding checks
                for expert_idx in range(num_local_experts):
                    start = expanded_handle.psum_num_recv_tokens_per_expert[expert_idx].item()
                    end = align(start, expert_alignment)
                    assert (cached_expanded_recv_x_bf16[start:end] == 0).all()
                    assert (cached_expanded_recv_topk_weights[start:end] == 0).all()

            # Fold expanded
            expanded_recv_x = fold_expanded(expanded_recv_x, expanded_safe_indices, expanded_mask)
            expanded_recv_topk_weights = expanded_recv_topk_weights[expanded_safe_indices]

            # Cached checks
            if SUPPORTS_CACHED_DISPATCH:
                if use_fp8_dispatch:
                    assert torch.equal(recv_x[0], cached_recv_x[0])
                    assert torch.equal(recv_x[1], cached_recv_x[1])
                else:
                    assert torch.equal(recv_x, cached_recv_x)
                assert torch.equal(recv_topk_idx, cached_recv_topk_idx)
                assert torch.equal(handle.dst_buffer_slot_idx, cached_handle.dst_buffer_slot_idx)
                assert torch.equal(
                    handle.psum_num_recv_tokens_per_scaleup_rank, cached_handle.psum_num_recv_tokens_per_scaleup_rank
                )
                assert handle.num_recv_tokens_per_expert_list == cached_handle.num_recv_tokens_per_expert_list

            # Check dispatch expert count
            assert (num_recv_rows, hidden) == ref_recv_x_bf16_size, (
                f"{(num_recv_rows, hidden)=}, {ref_recv_x_bf16_size=}"
            )
            assert num_recv_rows == num_recv_tokens
            for i in range(num_local_experts if args.do_cpu_sync else 0):
                ref_count = (ref_recv_topk_idx == i).sum().item()
                aligned_ref_count = align(ref_count, expert_alignment)
                assert ref_count == cumulative_local_expert_recv_stats[i].item(), (
                    f"{i}, {ref_count}, {cumulative_local_expert_recv_stats[i].item()}"
                )
                assert aligned_ref_count == handle.num_recv_tokens_per_expert_list[i]
            psum_num_recv_tokens_per_expert_list = [0] + handle.psum_num_recv_tokens_per_expert.tolist()
            expanded_psum_num_recv_tokens_per_expert_list = [
                0
            ] + expanded_handle.psum_num_recv_tokens_per_expert.tolist()
            for i in range(num_local_experts):
                ref_count = (ref_recv_topk_idx == i).sum().item()
                count = psum_num_recv_tokens_per_expert_list[i + 1] - psum_num_recv_tokens_per_expert_list[i]
                expanded_count = expanded_psum_num_recv_tokens_per_expert_list[i + 1] - align(
                    expanded_psum_num_recv_tokens_per_expert_list[i], expert_alignment
                )
                assert align(ref_count, expert_alignment) == count, f"{buffer.rank_idx=}, {i=}, {ref_count=}, {count=}"
                assert ref_count == expanded_count, f"{ref_count=}, {expanded_count=}"

            # Check dispatch scale-up received token psum
            psum_num_recv_tokens_per_scaleup_rank_list = [0] + handle.psum_num_recv_tokens_per_scaleup_rank.tolist()
            for i in range(num_scaleup_ranks):
                count = (
                    psum_num_recv_tokens_per_scaleup_rank_list[i + 1] - psum_num_recv_tokens_per_scaleup_rank_list[i]
                )
                ref_count = sum(ref_num_recv_tokens_per_rank[i::num_scaleup_ranks])
                assert count == ref_count, f"{ref_count=}, {count=}"

            # Check dispatch data
            for check_recv_x, check_recv_topk_idx, check_recv_topk_weights, check_handle in (
                (expanded_recv_x, None, expanded_recv_topk_weights, expanded_handle),  # Expanded
                (recv_x, recv_topk_idx, recv_topk_weights, handle),  # Unexpanded
            ):
                for i in range(buffer.num_ranks):
                    rank_start_idx = sum(ref_num_recv_tokens_per_rank[:i])
                    rank_end_idx = rank_start_idx + ref_num_recv_tokens_per_rank[i]
                    sorted_metadata = torch.sort(check_handle.recv_src_metadata[:, 0])
                    sorted_indices = sorted_metadata.indices[rank_start_idx:rank_end_idx]
                    sorted_values = sorted_metadata.values[rank_start_idx:rank_end_idx]
                    assert torch.equal(ref_recv_src_token_idx[rank_start_idx:rank_end_idx], sorted_values)

                    # Data should be bitwise identical
                    check_list = [(ref_recv_topk_weights, check_recv_topk_weights, True, None)]
                    if check_recv_topk_idx is not None:
                        check_list.append((ref_recv_topk_idx, check_recv_topk_idx, False, None))
                    if use_fp8_dispatch:
                        check_list.append((ref_recv_x[0], check_recv_x[0], False, "payload"))
                        check_list.append((ref_recv_x[1], check_recv_x[1], False, "sf"))
                    else:
                        check_list.append((ref_recv_x, check_recv_x, False, None))
                    ref_mask = ref_recv_topk_idx[rank_start_idx:rank_end_idx] < 0
                    for ref_t, t, do_mask, source_kind in check_list:
                        ref_t = ref_t[rank_start_idx:rank_end_idx]
                        t = t[sorted_indices]
                        if do_mask:
                            ref_t = ref_t.masked_fill(ref_mask, 0)
                            t = t.masked_fill(ref_mask, 0)
                        if check_source and source_kind is not None:
                            expected = (expected_payload if source_kind == "payload" else expected_sf)[
                                rank_start_idx:rank_end_idx
                            ]
                            reference_agrees = torch.equal(ref_t.view(torch.uint8), t.view(torch.uint8))
                            layout = "expanded" if check_handle is expanded_handle else "unexpanded"
                            mode_name = "MXFP4" if args.mxfp4_dispatch else "FP8"
                            context = f"{mode_name} {layout} {source_kind}: src={i} dst={buffer.rank_idx}"
                            assert torch.equal(t.view(torch.uint8).cpu(), expected), (
                                f"{context}: dispatch differs from source"
                            )
                            if not reference_agrees:
                                assert torch.equal(ref_t.view(torch.uint8).cpu(), expected), (
                                    f"{context}: dispatch matches source but reference reread differs"
                                )
                                print(
                                    f"WARNING: {context}: initial comparison failed; dispatch and reference reread match source",
                                    flush=True,
                                )
                            continue
                        assert torch.equal(ref_t, t), f"{ref_t=}, {t=}"

            # Combined data should also be bitwise-identical
            if SUPPORTS_NONEXPAND_COMBINE:
                if use_mega or ep8_combine_forward:
                    diff = calc_diff(combined_x, ref_combined_y)
                    assert diff < 1e-5, f"Diff: {diff}"
                else:
                    assert torch.equal(combined_x, ref_combined_y), f"Diff: {calc_diff(combined_x, ref_combined_y)}"
                assert torch.equal(combined_topk_weights, topk_weights), (
                    f"{calc_diff(combined_topk_weights, topk_weights)}"
                )
            if use_mega or (args.allow_multiple_reduction and ep8_combine_forward):
                # Mega and the cross-NUMA forwarded combine reduce in a different order, so compare by tolerance
                diff = calc_diff(reduced_combined_x, ref_reduced_combined_y)
                assert diff < 1e-5, f"Diff: {diff}"
            else:
                assert torch.equal(reduced_combined_x, ref_reduced_combined_y), (
                    f"Diff: {calc_diff(reduced_combined_x, ref_reduced_combined_y)}"
                )
            assert torch.equal(reduced_combined_topk_weights, topk_weights), (
                f"{calc_diff(reduced_combined_topk_weights, topk_weights)}"
            )

        # Break on the first test case
        if args.test_first_only:
            break
    dist_print("", once_in_node=True)


def init_mega_dist(local_rank: int, num_local_ranks: int, seed: int = 0) -> tuple[int, int, dist.ProcessGroup]:
    """`init_dist` for mega: every rank runs on its XPU and the EP group uses XCCL.

    All GPUs must stay visible to every process: narrowing `ZE_AFFINITY_MASK` to one GPU per process makes the
    XCCL symmetric-memory regions unusable (`UR_RESULT_ERROR_OUT_OF_RESOURCES` on first use)."""
    assert torch.xpu.device_count() >= num_local_ranks, "every rank needs its own visible XPU"
    assert int(os.getenv("WORLD_SIZE", 1)) == 1, "mega EP is intranode only"
    envs._local_rank = local_rank
    torch.xpu.set_device(local_rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{os.getenv('MASTER_ADDR', '127.0.0.1')}:{int(os.getenv('MASTER_PORT', '8361'))}",
        world_size=num_local_ranks,
        rank=local_rank,
    )
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("xpu")
    init_seed(seed)
    group = dist.new_group(backend="xccl", device_id=torch.device("xpu", local_rank))
    return dist.get_rank(), dist.get_world_size(), group


# noinspection PyUnboundLocalVariable,PyShadowingNames
@torch.inference_mode()
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    # `EPBuffer` delegates eight-rank groups to the Mega backend when `EP_CUSTOMIZED_IMPL` is set
    if num_local_ranks == 8 and os.environ.get("EP_CUSTOMIZED_IMPL"):
        rank_idx, num_ranks, group = init_mega_dist(local_rank, num_local_ranks, seed=args.seed)
    else:
        rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks, seed=args.seed)

    def construct_buffer():
        return deep_ep.EPBuffer(
            group,
            num_max_tokens_per_rank=args.num_max_tokens,
            hidden=args.hidden,
            num_topk=args.num_topk,
            use_mxfp4_dispatch=args.mxfp4_dispatch,
            deterministic=args.deterministic,
            allow_hybrid_mode=args.allow_hybrid_mode,
            allow_multiple_reduction=args.allow_multiple_reduction,
            prefer_overlap_with_compute=bool(args.prefer_overlap_with_compute),
            num_allocated_qps=max(args.num_allocated_qps, args.num_qps),
            explicitly_destroy=True,
            num_gpu_timeout_secs=args.num_gpu_timeout_secs,
            num_cpu_timeout_secs=args.num_cpu_timeout_secs,
        )

    buffer = construct_buffer()
    use_mega = uses_mega_backend(buffer)
    if use_mega:
        check_mega_supported(args)

    # Warning in case of precise unbalanced ratio
    if args.precise_unbalanced_ratio:
        dist_print(
            "\033[33mWarning: Using precise unbalanced ratio mode. "
            "Test data is manually constructed and may differ from real world distribution.\033[0m",
            once_in_node=True,
        )

    # Test MoE kernels
    test_dispatch_combine(buffer, args)

    # Pressure tests
    for seed in range(int(1e9) if args.do_pressure_test else 0):
        if not args.reuse_buffer:
            # Recreate buffer
            buffer.destroy()
            buffer = construct_buffer()

        assert not args.skip_check
        dist_print(f"Testing with {seed=} ...", once_in_node=True)
        init_seed(seed)
        test_dispatch_combine(buffer, args)

    # Destroy the runtime and communication group
    buffer.destroy()
    if use_mega:
        dist.destroy_process_group(group)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test EP kernels")

    # Resource settings
    parser.add_argument("--num-processes", type=int, default=8, help="Number of processes to spawn (default: 8)")
    parser.add_argument("--num-sms", type=int, default=0, help="Number of SMs to use (0 means auto)")
    parser.add_argument("--num-qps", type=int, default=0, help="Number of QPs to use (0 means auto)")
    parser.add_argument("--num-allocated-qps", type=int, default=0, help="Number of QPs to allocate (0 means auto)")
    parser.add_argument("--num-gpu-timeout-secs", type=int, default=10, help="Timeout in seconds (GPU side)")
    parser.add_argument("--num-cpu-timeout-secs", type=int, default=100, help="Timeout in seconds (CPU side)")

    # Model settings
    parser.add_argument("--num-tokens", type=int, default=4096, help="Number of tokens")
    parser.add_argument(
        "--num-max-tokens",
        type=int,
        default=0,
        help="Receive buffer capacity per rank (0: the smallest instantiated one that fits --num-tokens)",
    )
    parser.add_argument("--hidden", type=int, default=7168, help="Hidden dimension size")
    parser.add_argument("--num-topk", type=int, default=6, help="Number of top-k experts")
    parser.add_argument("--num-experts", type=int, default=256, help="Number of experts")

    # Scenario settings
    parser.add_argument("--do-cpu-sync", type=int, default=1, help="Whether to do CPU sync")
    parser.add_argument("--defer-epilogue", type=int, default=1, help="Whether to defer epilogues in correctness tests")
    parser.add_argument("--allow-hybrid-mode", type=int, default=1, help="Whether to allow hybrid mode")
    parser.add_argument("--allow-multiple-reduction", type=int, default=1, help="Whether to allow multiple reductions")
    parser.add_argument(
        "--prefer-overlap-with-compute", type=int, default=0, help="Whether to prefer overlap with compute"
    )
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic algorithm")

    # Test settings
    parser.add_argument("--seed", type=int, default=0, help="Default seed for pressure tests")
    parser.add_argument("--skip-check", action="store_true", help="Whether to skip correctness checks")
    parser.add_argument("--skip-perf-test", action="store_true", help="Whether to skip performance tests")
    parser.add_argument("--do-pressure-test", action="store_true", help="Whether to do pressure test")
    parser.add_argument("--reuse-buffer", action="store_true", help="Whether to reuse the buffer for each test")
    parser.add_argument("--test-first-only", action="store_true", help="Only test the first case")
    parser.add_argument("--unbalanced-ratio", type=float, default=1.0, help="The MoE unbalanced ratio")
    parser.add_argument(
        "--precise-unbalanced-ratio", action="store_true", help="Generate topk index with precise unbalanced ratio"
    )
    parser.add_argument("--masked-ratio", type=float, default=0.0, help="Mask some expert selections")
    parser.add_argument("--dump-profile-traces", type=str, default="", help="Dump profiling trace JSONs")
    parser.add_argument(
        "--ignore-local-traffic",
        action="store_true",
        help="Whether to ignore local traffic during bandwidth calculation",
    )
    parser.add_argument("--fp8-dispatch-only", action="store_true", help="Whether to run FP8 dispatch only")
    parser.add_argument(
        "--mxfp4-dispatch",
        action="store_true",
        help="Use MXFP4 (E2M1 + UE8M0 scales) instead of FP8 for quantized dispatch",
    )
    args = parser.parse_args()
    if not args.num_max_tokens:
        max_token_buckets = CPU_SYNC_NUM_MAX_TOKENS if args.do_cpu_sync else NO_CPU_SYNC_NUM_MAX_TOKENS
        args.num_max_tokens = next((n for n in max_token_buckets if n >= args.num_tokens), args.num_tokens)
    check_supported(args)

    # Create dump trace directories
    if args.dump_profile_traces:
        os.makedirs(args.dump_profile_traces, exist_ok=True)

    # Launch test processes
    num_processes = args.num_processes
    torch.multiprocessing.spawn(test_loop, args=(num_processes, args), nprocs=num_processes)
