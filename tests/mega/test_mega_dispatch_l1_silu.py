"""Xe3 multirank correctness and default benchmark; requires the built extension."""

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import torch.nn.functional as F


def format_table(headers, rows):
    widths = [max(len(row[column]) for row in [headers, *rows]) for column in range(len(headers))]

    def table_row(row):
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |"

    return "\n".join(
        [table_row(headers), "| " + " | ".join("-" * width for width in widths) + " |", *map(table_row, rows)]
    )


def ceil_to_ue8m0(x):
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float)


def per_token_cast_to_fp8(x):
    """DeepGEMM per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)."""
    m, n = x.shape
    view = x.float().view(m, n // 32, 32)
    sf = ceil_to_ue8m0(view.abs().amax(dim=2).clamp(1e-4) / 448.0)
    x_fp8 = (view / sf.unsqueeze(2)).to(torch.float8_e4m3fn).view(m, n)
    return x_fp8, (sf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)


FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def per_token_cast_to_fp4(x):
    """DeepGEMM per_token_cast_to_fp4(x, use_ue8m0=True, gran_k=32): int8 [m, n/2], fp32 sf [m, n/32]."""
    m, n = x.shape
    view = x.float().view(m, n // 32, 32)
    sf = ceil_to_ue8m0(view.abs().amax(dim=2).clamp(1e-4) / 6.0)
    scaled = (view / sf.unsqueeze(2)).view(m, n)
    magnitude = scaled.abs()
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, round_up in zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (0, 1, 0, 1, 0, 1, 0)):
        code += (magnitude >= boundary if round_up else magnitude > boundary).to(torch.uint8)
    code |= ((scaled < 0) & (code != 0)).to(torch.uint8) << 3
    code = code.view(m, n // 2, 2)
    return (code[..., 0] | (code[..., 1] << 4)).view(torch.int8), sf


def dequant_fp4(packed, sf):
    raw = packed.view(torch.uint8)
    codes = torch.stack((raw & 0xF, raw >> 4), dim=-1).flatten(-2).long()
    table = torch.tensor(FP4_VALUES, device=packed.device)
    values = table[codes & 7] * (1 - 2 * (codes >> 3)).float()
    return (values.unflatten(-1, (-1, 32)) * sf.unsqueeze(-1)).flatten(-2)


def dequant_fp8(x_fp8, x_sf):
    sf = (x_sf.view(torch.uint8).int() << 23).view(torch.float)
    return (x_fp8.float().unflatten(-1, (-1, 32)) * sf.unsqueeze(-1)).flatten(-2)


def symmetric_topk_weights(args, group, device):
    """Per-rank symmetric topk weights read by the separate ep_dispatch kernels."""
    weights = symm_mem._SymmetricMemory.empty_strided_p2p(
        (args.tokens, args.topk), (args.topk, 1), torch.float32, device, group.group_name
    )
    handle = symm_mem._SymmetricMemory.rendezvous(weights)
    ptrs = torch.tensor([ctypes.c_int64(ptr).value for ptr in handle.buffer_ptrs], dtype=torch.int64, device=device)
    return weights, handle, ptrs


def ep_dispatch_inputs(global_routes, rank, local_experts, tokens, topk):
    """Map each owned global (token, k) to its compact expert-major row (``-1`` elsewhere)."""
    flat_routes = global_routes.reshape(-1, topk).contiguous()
    scatter_idx = torch.full_like(flat_routes, -1)
    owned = torch.cat([(global_routes == rank * local_experts + expert).nonzero() for expert in range(local_experts)])
    owned_pairs = (owned[:, 0] * tokens + owned[:, 1], owned[:, 2])
    scatter_idx[owned_pairs] = torch.arange(owned.size(0), dtype=torch.int32, device=flat_routes.device)
    return flat_routes, scatter_idx, owned_pairs


def check_ep_metadata(recv_idx, recv_weights, flat_routes, scatter_idx, owned_pairs, global_weights):
    owned_rows = scatter_idx[owned_pairs].long()
    torch.testing.assert_close(recv_idx[owned_rows, owned_pairs[1]], flat_routes[owned_pairs], rtol=0, atol=0)
    torch.testing.assert_close(recv_weights[owned_rows, owned_pairs[1]], global_weights[owned_pairs], rtol=0, atol=0)


def remote_bytes(routing, group, token_bytes):
    """Unique remote token bytes read per rank (local reads and fanout excluded)."""
    owner_rows = routing["owner_rows"]
    owners = owner_rows[1 : 1 + int(owner_rows[0])].long()
    return (routing["indices"][owners, 0] != group.rank()).sum().item() * token_bytes


def print_benchmark(title, args, group, benchmarks, values, payload_label):
    """Print the timing table plus dispatch bus BW and the fused equivalent bus BW.

    ``values[rank]`` holds the benchmark timings followed by that rank's remote bytes.
    Rows "dispatch", "fused L1 + SiLU" and "fused dispatch + L1 + SiLU" are required.
    """
    headers = ["Operation", *[f"Rank {rank}" for rank in range(group.size())], "Max"]
    rows = [
        [label, *[f"{rank[index]:.2f}" for rank in values], f"{max(rank[index] for rank in values):.2f}"]
        for index, (label, _) in enumerate(benchmarks)
    ]
    index = {label: i for i, (label, _) in enumerate(benchmarks)}
    communication_rows = []
    for rank, measurements in enumerate(values):
        payload = measurements[-1]
        dispatch_us = measurements[index["dispatch"]]
        fused_us = measurements[index["fused dispatch + L1 + SiLU"]]
        compute_us = measurements[index["fused L1 + SiLU"]]
        residual_us = fused_us - compute_us
        communication_rows.append(
            [
                str(rank),
                f"{payload / 1e6:.3f}",
                f"{dispatch_us:.2f}",
                f"{payload / dispatch_us / 1e3:.2f}" if dispatch_us > 0 else "N/A",
                f"{fused_us:.2f}",
                f"{compute_us:.2f}",
                f"{residual_us:.2f}",
                f"{payload / residual_us / 1e3:.2f}" if residual_us > 0 else "N/A",
            ]
        )
    lines = [
        f"\nBenchmark ({title}): mean wall time (us), 5 warmup / 20 iterations; routing preparation excluded",
        f"ranks={group.size()}, tokens/rank={args.tokens}, H={args.hidden}, "
        f"I={args.intermediate}, total experts={args.experts}, top-k={args.topk}",
        "dispatch = separate ep_dispatch kernel; two kernels = ep_dispatch then fused L1 + SiLU",
        format_table(headers, rows),
        "",
        f"Communication: unique remote {payload_label} bytes read per rank; local reads/fanout excluded",
        format_table(
            [
                "Rank",
                "Remote MB",
                "Dispatch us",
                "Bus BW GB/s",
                "Fused us",
                "Fused L1+SiLU us",
                "Residual us",
                "Fused equiv. bus BW GB/s",
            ],
            communication_rows,
        ),
        "Bus BW = remote bytes / dispatch time.",
        "Fused equiv. bus BW = remote bytes / (fused dispatch + L1 + SiLU - fused L1 + SiLU), same rank;",
        "an overlap-based estimate, not measured link throughput. Nonpositive residuals show N/A.",
        "",
    ]
    print("\n".join(lines), flush=True)


def benchmark(buffer, group, benchmarks, extra=()):
    timings = []
    for _label, fn in benchmarks:
        for _ in range(5):
            fn()
        torch.xpu.synchronize()
        dist.barrier(group=group)
        start = time.perf_counter()
        for _ in range(20):
            fn()
        torch.xpu.synchronize()
        timings.append((time.perf_counter() - start) * 1e6 / 20)
    local_timings = torch.tensor([*timings, *extra], dtype=torch.float64, device=buffer.device)
    rank_timings = [torch.empty_like(local_timings) for _ in range(group.size())]
    dist.all_gather(rank_timings, local_timings, group=group)
    return torch.stack(rank_timings).cpu().tolist()


def _epv2_dispatch_l1_benchmarks(
    gloo_group,
    group,
    args,
    fp4,
    x_q,
    x_sf_bytes,
    routes,
    w_fp4,
    w_sf_bytes,
    scratch_l2_q=None,
    scratch_l2_sf=None,
):
    """Build EP V2 dispatch and EP V2 dispatch + vLLM fused L1+SiLU(+quant) benchmark closures."""
    if args.hidden % 128 != 0 or args.intermediate % 64 != 0:
        return [], None
    try:
        import deep_ep_v2_cpp
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
        from vllm_xpu_kernels.moe_utils import mxfp_scale_padded_rows

        from deep_symm.ep_v2.buffers.ep import EPBuffer
    except ImportError:
        return [], None

    device = x_q.device
    ranks = group.size()
    local_experts = args.experts // ranks
    ep_buffer = EPBuffer(
        gloo_group,
        num_max_tokens_per_rank=args.tokens,
        hidden=args.hidden,
        num_topk=args.topk,
        use_fp8_dispatch=not fp4,
        use_mxfp4_dispatch=fp4,
        allow_hybrid_mode=False,
        explicitly_destroy=True,
    )
    if not fp4:
        os.environ["VLLM_XPU_USE_W4A8_MOE"] = "1"
    try:
        vllm_moe = XpuFusedMoe(
            w13=w_fp4.view(torch.float4_e2m1fn_x2),
            w13_scales=w_sf_bytes.view(torch.float8_e8m0fnu),
            w13_bias=None,
            w2=torch.zeros((local_experts, args.hidden, args.intermediate // 2), dtype=torch.uint8, device=device).view(
                torch.float4_e2m1fn_x2
            ),
            w2_scales=torch.full(
                (local_experts, args.hidden, args.intermediate // 32), 127, dtype=torch.uint8, device=device
            ).view(torch.float8_e8m0fnu),
            w2_bias=None,
            n_experts_per_token=args.topk,
            activation="silu",
            num_experts=local_experts,
            ep_rank=0,
            ep_size=1,
        )
        if hasattr(vllm_moe, "prepack_weights"):
            vllm_moe.prepack_weights()
    finally:
        os.environ.pop("VLLM_XPU_USE_W4A8_MOE", None)

    ep_x = (
        x_q.view(torch.float4_e2m1fn_x2) if fp4 else x_q,
        x_sf_bytes.view(torch.int32),
    )
    topk_weights = torch.full((args.tokens, args.topk), 1.0 / args.topk, dtype=torch.float32, device=device)
    dispatch_args = {
        "x": ep_x,
        "topk_idx": routes.to(deep_ep_v2_cpp.topk_idx_t),
        "topk_weights": topk_weights,
        "num_max_tokens_per_rank": args.tokens,
        "num_experts": args.experts,
        "expert_alignment": 1,
        "do_cpu_sync": False,
        "do_expand": True,
    }
    recv_x, _, _, handle, _ = ep_buffer.dispatch(**dispatch_args)
    rows = recv_x[0].shape[0]
    padded_scale_rows = mxfp_scale_padded_rows(rows, local_experts)
    expert_scale_desc = torch.empty((2, local_experts + 1), dtype=torch.int32, device=device)
    bf16_out = torch.empty((rows, args.intermediate), dtype=torch.bfloat16, device=device)
    num_tokens = args.tokens * ranks

    def run_ep_dispatch():
        ep_buffer.dispatch(**dispatch_args)

    def run_ep_dispatch_l1_bf16():
        rx, _, _, h, _ = ep_buffer.dispatch(**dispatch_args)
        rpe = h.num_unaligned_recv_tokens_per_expert
        a1_sf = torch.ops._moe_C.reorder_mxfp_scales(
            rx[1].view(torch.float8_e8m0fnu), rpe, padded_scale_rows, expert_scale_desc
        )
        torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface(
            ptr_A=rx[0],
            ptr_A_scale=a1_sf,
            ptr_B=vllm_moe.w13,
            ptr_B_scale=vllm_moe.gemm1_wei_scales,
            ptr_bias=None,
            ptr_D=bf16_out,
            rows_per_expert=rpe,
            inter=args.intermediate,
            K=args.hidden,
            num_experts=local_experts,
            activation=vllm_moe._gate_up_activation_id,
            clamp_limit=0.0,
            scheduler=vllm_moe.scheduler,
            num_tokens=num_tokens,
            b_prepacked=vllm_moe.b_prepacked,
            ptr_D_scale=None,
            routed_rows=0,
        )

    items = [
        ("ep_v2 dispatch", run_ep_dispatch),
        ("ep_v2 dispatch + fused L1 + SiLU", run_ep_dispatch_l1_bf16),
    ]
    if scratch_l2_q is not None and scratch_l2_sf is not None and args.intermediate % 32 == 0:
        q_out = (
            torch.empty((rows, args.intermediate // 2), dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
            if fp4
            else torch.empty((rows, args.intermediate), dtype=torch.float8_e4m3fn, device=device)
        )
        q_sf = torch.empty((padded_scale_rows, args.intermediate // 32), dtype=torch.float8_e8m0fnu, device=device)

        def run_ep_dispatch_l1_quant():
            rx, _, _, h, _ = ep_buffer.dispatch(**dispatch_args)
            rpe = h.num_unaligned_recv_tokens_per_expert
            a1_sf = torch.ops._moe_C.reorder_mxfp_scales(
                rx[1].view(torch.float8_e8m0fnu), rpe, padded_scale_rows, expert_scale_desc
            )
            torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface(
                ptr_A=rx[0],
                ptr_A_scale=a1_sf,
                ptr_B=vllm_moe.w13,
                ptr_B_scale=vllm_moe.gemm1_wei_scales,
                ptr_bias=None,
                ptr_D=q_out,
                rows_per_expert=rpe,
                inter=args.intermediate,
                K=args.hidden,
                num_experts=local_experts,
                activation=vllm_moe._gate_up_activation_id,
                clamp_limit=0.0,
                scheduler=vllm_moe.scheduler,
                num_tokens=num_tokens,
                b_prepacked=vllm_moe.b_prepacked,
                ptr_D_scale=q_sf,
                routed_rows=0,
            )

        items.append(("ep_v2 dispatch + fused L1 + SiLU + quant", run_ep_dispatch_l1_quant))
    return items, ep_buffer


def run_fp8xfp4(args, group, gloo_group=None):
    from deep_symm.mega import (
        _C,
        _fp8_dispatch as fp8_dispatch,
        _fp8_fp4_l1_silu as fp8_fp4_l1_silu,
        fp8_fp4_mega_dispatch_l1_silu,
        SymmBuffer,
        transform_weights_for_mega_moe_l1,
    )

    buffer = SymmBuffer(group, args.experts, args.tokens, args.topk, args.hidden, args.intermediate, mma_type="fp8xfp4")
    args.tokens = buffer.num_max_tokens_per_rank
    from deep_symm import mega

    routing = mega._alloc_routing(buffer)
    post_tokens, post_sf, workspace, l1_acts = mega._alloc_dispatch(buffer)
    local_experts = args.experts // group.size()
    topk_weights, _topk_handle, topk_weight_ptrs = symmetric_topk_weights(args, group, buffer.device)
    torch.manual_seed(42 + group.rank())
    bf16_weights = (
        torch.randn((local_experts, 2 * args.intermediate, args.hidden), dtype=torch.bfloat16, device=buffer.device)
        / args.hidden**0.5
    )
    quantized = [per_token_cast_to_fp4(w) for w in bf16_weights]
    w_fp4 = torch.stack([w for w, _ in quantized])
    w_sf = torch.stack([sf for _, sf in quantized])
    reference_weights = None if args.skip_check else dequant_fp4(w_fp4, w_sf)
    # DeepGEMM-style packed int32 scales [E, 2I, H/128].
    packed_sf = (w_sf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)
    weights = transform_weights_for_mega_moe_l1((w_fp4, packed_sf))
    for routing_case in range(1 if args.skip_check else 3):
        scores = torch.randn((args.tokens, args.experts), device=buffer.device)
        routes = scores.topk(args.topk, dim=-1).indices
        if routing_case == 1:
            routes[:] = torch.arange(args.topk, device=buffer.device)
        if routing_case == 2:
            routes.fill_(-1)
        elif not args.skip_check:
            routes[0].fill_(-1)
        buffer.topk_idx.copy_(routes)
        mega._route(buffer, routing)
        rows = int(routing["counts"].sum())
        gathered_routes = [torch.empty_like(buffer.topk_idx) for _ in range(group.size())]
        dist.all_gather(gathered_routes, buffer.topk_idx, group=group)
        global_routes = torch.stack(gathered_routes)
        counts = routing["counts"].tolist()
        sf_index = routing["sf_index"][:rows].long()
        scale_k = args.hidden // 32
        flat_routes, scatter_idx, owned_pairs = ep_dispatch_inputs(
            global_routes, group.rank(), local_experts, args.tokens, args.topk
        )
        ep_recv_idx = torch.full((rows, args.topk), -1, dtype=torch.int32, device=buffer.device)
        ep_recv_weights = torch.zeros((rows, args.topk), dtype=torch.float32, device=buffer.device)

        def ep_dispatch(
            ep_recv_idx=ep_recv_idx,
            ep_recv_weights=ep_recv_weights,
            flat_routes=flat_routes,
            scatter_idx=scatter_idx,
            rows=rows,
        ):
            _C.ep_dispatch.dispatch_fp8(
                buffer._peer_ptrs,
                buffer._peer_sf_ptrs,
                flat_routes,
                topk_weight_ptrs,
                scatter_idx,
                post_tokens[:rows],
                post_sf,
                routing["sf_index"][:rows],
                ep_recv_idx,
                ep_recv_weights,
                args.topk,
                args.experts,
                group.rank(),
                group.size(),
            )

        for repeat in range(1 if args.skip_check else 3):
            x_fp8, x_sf = per_token_cast_to_fp8(torch.randn((args.tokens, args.hidden), device=buffer.device))
            buffer.x.copy_(x_fp8)
            buffer.x_sf.copy_(x_sf)
            if args.skip_check:
                fp8_fp4_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
                torch.xpu.synchronize()
                dist.barrier(group=group)
                break
            topk_weights.uniform_()
            gathered_weights = [torch.empty_like(topk_weights) for _ in range(group.size())]
            dist.all_gather(gathered_weights, topk_weights, group=group)
            global_weights = torch.stack(gathered_weights).reshape(-1, args.topk)
            gathered_x = [torch.empty_like(buffer.x.view(torch.uint8)) for _ in range(group.size())]
            dist.all_gather(gathered_x, buffer.x.view(torch.uint8), group=group)
            global_x = torch.stack(gathered_x)
            gathered_sf = [torch.empty_like(buffer.x_sf) for _ in range(group.size())]
            dist.all_gather(gathered_sf, buffer.x_sf, group=group)
            global_sf = torch.stack(gathered_sf)
            expected_tokens, expected_sf, expected_output = [], [], []
            for expert in range(local_experts):
                locations = (global_routes == group.rank() * local_experts + expert).nonzero()
                tokens = global_x[locations[:, 0], locations[:, 1]]
                sf = global_sf[locations[:, 0], locations[:, 1]]
                expected_tokens.append(tokens)
                expected_sf.append(sf.view(torch.uint8))
                inputs = dequant_fp8(tokens.view(torch.float8_e4m3fn), sf)
                projected = inputs @ reference_weights[expert].T
                gate, up = projected.chunk(2, dim=-1)
                expected_output.append((F.silu(gate) * up).to(torch.bfloat16))
            expected_tokens = torch.cat(expected_tokens)
            expected_sf = torch.cat(expected_sf)
            expected_output = torch.cat(expected_output)
            sf_positions = sf_index[:, :1] + torch.arange(scale_k, device=buffer.device) * sf_index[:, 1:]
            torch.xpu.synchronize()
            dist.barrier(group=group)

            fp8_dispatch(post_tokens, post_sf, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows].view(torch.uint8), expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(post_sf[sf_positions], expected_sf, rtol=0, atol=0)
            post_tokens.view(torch.uint8).fill_(0x7F)
            post_sf[sf_positions] = 0xFF
            ep_dispatch()
            torch.testing.assert_close(post_tokens[:rows].view(torch.uint8), expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(post_sf[sf_positions], expected_sf, rtol=0, atol=0)
            check_ep_metadata(ep_recv_idx, ep_recv_weights, flat_routes, scatter_idx, owned_pairs, global_weights)
            fp8_fp4_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
            standalone = l1_acts[:rows].clone()
            torch.testing.assert_close(standalone, expected_output, rtol=0.02, atol=0.02)
            post_tokens.view(torch.uint8).fill_(0x7F)
            post_sf[sf_positions] = 0xFF
            fp8_fp4_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows].view(torch.uint8), expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(post_sf[sf_positions], expected_sf, rtol=0, atol=0)
            torch.testing.assert_close(l1_acts[:rows], standalone, rtol=0, atol=0)
            if group.rank() == 0:
                print(f"PASS fp8xfp4 routing_case={routing_case} repeat={repeat} rows={sum(counts)}", flush=True)
            dist.barrier(group=group)

        if args.benchmark and routing_case == 0:

            def dispatch_then_l1_silu():
                ep_dispatch()
                fp8_fp4_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)

            # W4A8 kernels: "fused L1 + SiLU" is W4A8 gate/up + SiLU on FP8 tokens.
            routed_rows = args.tokens * group.size() * args.topk
            scratch = mega._l2_scratch(buffer)
            benchmarks = [
                ("dispatch", ep_dispatch),
                (
                    "fused L1 + SiLU",
                    lambda routed_rows=routed_rows: fp8_fp4_l1_silu(
                        l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing, routed_rows=routed_rows
                    ),
                ),
                ("dispatch then fused L1 + SiLU (two kernels)", dispatch_then_l1_silu),
                (
                    "fused dispatch + L1 + SiLU",
                    lambda routed_rows=routed_rows: fp8_fp4_mega_dispatch_l1_silu(
                        l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing, routed_rows=routed_rows
                    ),
                ),
            ]
            if args.intermediate % 32 == 0:
                benchmarks.append(
                    (
                        "fused dispatch + L1 + SiLU + quant",
                        lambda scratch=scratch, routed_rows=routed_rows: fp8_fp4_mega_dispatch_l1_silu(
                            scratch.l2_q,
                            weights,
                            post_tokens,
                            post_sf,
                            workspace,
                            buffer,
                            routing,
                            output_sf=scratch.l2_sf,
                            routed_rows=routed_rows,
                        ),
                    )
                )
            ep_items, ep_buffer = (
                _epv2_dispatch_l1_benchmarks(
                    gloo_group,
                    group,
                    args,
                    False,
                    x_fp8,
                    x_sf.view(torch.uint8),
                    routes,
                    w_fp4,
                    packed_sf.view(torch.uint8),
                    scratch.l2_q,
                    scratch.l2_sf,
                )
                if gloo_group is not None
                else ([], None)
            )
            benchmarks.extend(ep_items)
            # Token bytes: e4m3 hidden plus one UE8M0 scale byte per 32 values.
            payload = remote_bytes(routing, group, args.hidden + args.hidden // 32)
            values = benchmark(buffer, group, benchmarks, extra=[payload])
            if group.rank() == 0:
                print_benchmark("fp8xfp4, FP8 x FP4 W4A8", args, group, benchmarks, values, "FP8 token + scale")
            if ep_buffer is not None:
                ep_buffer.destroy()
    torch.xpu.synchronize()
    dist.barrier(group=group)
    del topk_weights, _topk_handle
    buffer.destroy()


def run_fp4xfp4(args, group, gloo_group=None):
    from deep_symm.mega import (
        _fp4_dispatch as fp4_dispatch,
        _fp4_fp4_l1_silu as fp4_fp4_l1_silu,
        fp4_fp4_mega_dispatch_l1_silu,
        SymmBuffer,
        transform_weights_for_mega_moe_l1,
    )

    buffer = SymmBuffer(group, args.experts, args.tokens, args.topk, args.hidden, args.intermediate, mma_type="fp4xfp4")
    args.tokens = buffer.num_max_tokens_per_rank
    from deep_symm import mega

    routing = mega._alloc_routing(buffer)
    post_tokens, post_sf, workspace, l1_acts = mega._alloc_dispatch(buffer)
    local_experts = args.experts // group.size()
    torch.manual_seed(42 + group.rank())
    bf16_weights = (
        torch.randn((local_experts, 2 * args.intermediate, args.hidden), dtype=torch.bfloat16, device=buffer.device)
        / args.hidden**0.5
    )
    quantized = [per_token_cast_to_fp4(w) for w in bf16_weights]
    w_fp4 = torch.stack([w for w, _ in quantized])
    w_sf = torch.stack([sf for _, sf in quantized])
    reference_weights = None if args.skip_check else dequant_fp4(w_fp4, w_sf)
    packed_sf = (w_sf.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)
    weights = transform_weights_for_mega_moe_l1((w_fp4, packed_sf), mma_type="fp4xfp4")
    for routing_case in range(1 if args.skip_check else 3):
        scores = torch.randn((args.tokens, args.experts), device=buffer.device)
        routes = scores.topk(args.topk, dim=-1).indices
        if routing_case == 1:
            routes[:] = torch.arange(args.topk, device=buffer.device)
        if routing_case == 2:
            routes.fill_(-1)
        elif not args.skip_check:
            routes[0].fill_(-1)
        buffer.topk_idx.copy_(routes)
        mega._route(buffer, routing)
        rows = int(routing["counts"].sum())
        gathered_routes = [torch.empty_like(buffer.topk_idx) for _ in range(group.size())]
        dist.all_gather(gathered_routes, buffer.topk_idx, group=group)
        global_routes = torch.stack(gathered_routes)
        counts = routing["counts"].tolist()
        sf_index = routing["sf_index"][:rows].long()
        scale_k = args.hidden // 32
        for repeat in range(1 if args.skip_check else 3):
            x_fp4, x_sf_float = per_token_cast_to_fp4(torch.randn((args.tokens, args.hidden), device=buffer.device))
            x_sf = (x_sf_float.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)
            buffer.x.copy_(x_fp4.view(torch.uint8))
            buffer.x_sf.copy_(x_sf)
            if args.skip_check:
                fp4_fp4_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
                torch.xpu.synchronize()
                dist.barrier(group=group)
                break
            gathered_x = [torch.empty_like(buffer.x) for _ in range(group.size())]
            dist.all_gather(gathered_x, buffer.x, group=group)
            global_x = torch.stack(gathered_x)
            gathered_sf = [torch.empty_like(buffer.x_sf) for _ in range(group.size())]
            dist.all_gather(gathered_sf, buffer.x_sf, group=group)
            global_sf = torch.stack(gathered_sf)
            expected_tokens, expected_sf, expected_output = [], [], []
            for expert in range(local_experts):
                locations = (global_routes == group.rank() * local_experts + expert).nonzero()
                tokens = global_x[locations[:, 0], locations[:, 1]]
                sf = global_sf[locations[:, 0], locations[:, 1]]
                expected_tokens.append(tokens)
                expected_sf.append(sf.view(torch.uint8))
                sf_float = (sf.view(torch.uint8).int() << 23).view(torch.float)
                inputs = dequant_fp4(tokens, sf_float)
                projected = inputs @ reference_weights[expert].T
                gate, up = projected.chunk(2, dim=-1)
                expected_output.append((F.silu(gate) * up).to(torch.bfloat16))
            expected_tokens = torch.cat(expected_tokens)
            expected_sf = torch.cat(expected_sf)
            expected_output = torch.cat(expected_output)
            sf_positions = sf_index[:, :1] + torch.arange(scale_k, device=buffer.device) * sf_index[:, 1:]
            torch.xpu.synchronize()
            dist.barrier(group=group)

            fp4_dispatch(post_tokens, post_sf, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows], expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(post_sf[sf_positions], expected_sf, rtol=0, atol=0)
            fp4_fp4_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
            standalone = l1_acts[:rows].clone()
            torch.testing.assert_close(standalone, expected_output, rtol=0.02, atol=0.02)
            post_tokens.fill_(0x7F)
            post_sf[sf_positions] = 0xFF
            fp4_fp4_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows], expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(post_sf[sf_positions], expected_sf, rtol=0, atol=0)
            torch.testing.assert_close(l1_acts[:rows], standalone, rtol=0, atol=0)
            if group.rank() == 0:
                print(f"PASS fp4xfp4 routing_case={routing_case} repeat={repeat} rows={sum(counts)}", flush=True)
            dist.barrier(group=group)

        if args.benchmark and routing_case == 0:
            routed_rows = args.tokens * group.size() * args.topk
            scratch = mega._l2_scratch(buffer)
            benchmarks = [
                ("dispatch", lambda: fp4_dispatch(post_tokens, post_sf, workspace, buffer, routing)),
                (
                    "fused L1 + SiLU",
                    lambda routed_rows=routed_rows: fp4_fp4_l1_silu(
                        l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing, routed_rows=routed_rows
                    ),
                ),
                (
                    "fused dispatch + L1 + SiLU",
                    lambda routed_rows=routed_rows: fp4_fp4_mega_dispatch_l1_silu(
                        l1_acts, weights, post_tokens, post_sf, workspace, buffer, routing, routed_rows=routed_rows
                    ),
                ),
            ]
            if args.intermediate % 32 == 0:
                benchmarks.append(
                    (
                        "fused dispatch + L1 + SiLU + quant",
                        lambda scratch=scratch, routed_rows=routed_rows: fp4_fp4_mega_dispatch_l1_silu(
                            scratch.l2_q,
                            weights,
                            post_tokens,
                            post_sf,
                            workspace,
                            buffer,
                            routing,
                            output_sf=scratch.l2_sf,
                            routed_rows=routed_rows,
                        ),
                    )
                )
            ep_items, ep_buffer = (
                _epv2_dispatch_l1_benchmarks(
                    gloo_group,
                    group,
                    args,
                    True,
                    x_fp4,
                    x_sf.view(torch.uint8),
                    routes,
                    w_fp4,
                    packed_sf.view(torch.uint8),
                    scratch.l2_q,
                    scratch.l2_sf,
                )
                if gloo_group is not None
                else ([], None)
            )
            benchmarks.extend(ep_items)
            # Token bytes: packed e2m1 plus one UE8M0 scale byte per 32 values.
            payload = remote_bytes(routing, group, args.hidden // 2 + args.hidden // 32)
            values = benchmark(buffer, group, benchmarks, extra=[payload])
            if group.rank() == 0:
                print_benchmark("fp4xfp4, FP4 x FP4 MXFP4", args, group, benchmarks, values, "FP4 token + scale")
            if ep_buffer is not None:
                ep_buffer.destroy()
    torch.xpu.synchronize()
    dist.barrier(group=group)
    buffer.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=129)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=264)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--benchmark", action="store_true", default=True, help="Run benchmark (default)")
    parser.add_argument("--no-benchmark", action="store_false", dest="benchmark", help="Run correctness checks only")
    parser.add_argument("--skip-check", action="store_true", help="Skip correctness checks and run benchmark only")
    parser.add_argument("--mma-type", default="bf16xbf16", choices=("bf16xbf16", "fp8xfp4", "fp4xfp4"))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if args.mma_type in ("fp8xfp4", "fp4xfp4"):
        torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("xccl")
        gloo_group = dist.new_group(backend="gloo")
        {"fp8xfp4": run_fp8xfp4, "fp4xfp4": run_fp4xfp4}[args.mma_type](args, dist.group.WORLD, gloo_group)
        dist.destroy_process_group()
        return
    from deep_symm.mega import (
        _bf16_dispatch as bf16_dispatch,
        _bf16_l1_silu as bf16_l1_silu,
        _C,
        bf16_mega_dispatch_l1_silu,
        SymmBuffer,
        transform_weights_for_mega_moe,
    )

    torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("xccl")
    group = dist.group.WORLD
    buffer = SymmBuffer(
        group, args.experts, args.tokens, args.topk, args.hidden, args.intermediate, mma_type="bf16xbf16"
    )
    args.tokens = buffer.num_max_tokens_per_rank
    from deep_symm import mega

    routing = mega._alloc_routing(buffer)
    post_tokens, post_sf, workspace, l1_acts = mega._alloc_dispatch(buffer)
    local_experts = args.experts // group.size()
    topk_weights, _topk_handle, topk_weight_ptrs = symmetric_topk_weights(args, group, buffer.device)
    torch.manual_seed(42 + group.rank())
    l1 = (
        torch.randn((local_experts, 2 * args.intermediate, args.hidden), dtype=torch.bfloat16, device=buffer.device)
        / args.hidden**0.5
    )
    l2 = torch.empty((local_experts, args.hidden, args.intermediate), dtype=torch.bfloat16, device=buffer.device)
    weights = transform_weights_for_mega_moe(l1, l2)[0]
    for routing_case in range(3):
        scores = torch.randn((args.tokens, args.experts), device=buffer.device)
        routes = scores.topk(args.topk, dim=-1).indices
        if routing_case == 1:
            routes[:] = torch.arange(args.topk, device=buffer.device)
        if routing_case == 2:
            routes.fill_(-1)
        else:
            routes[0].fill_(-1)
        buffer.topk_idx.copy_(routes)
        mega._route(buffer, routing)
        rows = int(routing["counts"].sum())
        gathered_routes = [torch.empty_like(buffer.topk_idx) for _ in range(group.size())]
        dist.all_gather(gathered_routes, buffer.topk_idx, group=group)
        global_routes = torch.stack(gathered_routes)
        flat_routes, scatter_idx, owned_pairs = ep_dispatch_inputs(
            global_routes, group.rank(), local_experts, args.tokens, args.topk
        )
        # BF16 ep_dispatch needs [ranks * tokens * topk, H] rows; L1 reads the compact prefix.
        ep_rows = max(flat_routes.numel(), post_tokens.size(0))
        ep_tokens = torch.empty((ep_rows, args.hidden), dtype=torch.bfloat16, device=buffer.device)
        post_tokens = ep_tokens[: post_tokens.size(0)]
        ep_recv_idx = torch.full((ep_rows, args.topk), -1, dtype=torch.int32, device=buffer.device)
        ep_recv_weights = torch.zeros((ep_rows, args.topk), dtype=torch.float32, device=buffer.device)

        def ep_dispatch(
            ep_tokens=ep_tokens,
            ep_recv_idx=ep_recv_idx,
            ep_recv_weights=ep_recv_weights,
            flat_routes=flat_routes,
            scatter_idx=scatter_idx,
        ):
            _C.ep_dispatch.dispatch(
                buffer._peer_ptrs,
                flat_routes,
                topk_weight_ptrs,
                scatter_idx,
                ep_tokens,
                ep_recv_idx,
                ep_recv_weights,
                args.topk,
                args.experts,
                group.rank(),
                group.size(),
            )

        l1_output = torch.empty((rows, 2 * args.intermediate), dtype=torch.bfloat16, device=buffer.device)
        separate_output = torch.empty_like(l1_acts[:rows])

        def l1_only(l1_output=l1_output, rows=rows, post_tokens=post_tokens):
            _C.dispatch_gemm.l1_forward(
                post_tokens[:rows], weights, routing["counts"], l1_output, args.tokens * group.size()
            )

        def l1_then_silu(l1_output=l1_output, separate_output=separate_output, l1_only=l1_only):
            l1_only()
            _C.dispatch_gemm.silu_mul_forward(l1_output, separate_output)

        for repeat in range(3):
            buffer.x.normal_()
            topk_weights.uniform_()
            gathered_weights = [torch.empty_like(topk_weights) for _ in range(group.size())]
            dist.all_gather(gathered_weights, topk_weights, group=group)
            global_weights = torch.stack(gathered_weights).reshape(-1, args.topk)
            gathered_x = [torch.empty_like(buffer.x) for _ in range(group.size())]
            dist.all_gather(gathered_x, buffer.x, group=group)
            global_x = torch.stack(gathered_x)
            expected_tokens = []
            expected_output = []
            expected_l1 = []
            for expert in range(local_experts):
                locations = (global_routes == group.rank() * local_experts + expert).nonzero()
                inputs = global_x[locations[:, 0], locations[:, 1]]
                expected_tokens.append(inputs)
                projected = inputs.float() @ weights[expert].float()
                expected_l1.append(projected.to(torch.bfloat16))
                gate, up = projected.chunk(2, dim=-1)
                expected_output.append((F.silu(gate) * up).to(torch.bfloat16))
            expected_tokens = torch.cat(expected_tokens)
            expected_output = torch.cat(expected_output)
            expected_l1 = torch.cat(expected_l1)
            torch.xpu.synchronize()
            dist.barrier(group=group)

            bf16_dispatch(post_tokens, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows], expected_tokens, rtol=0, atol=0)
            post_tokens.fill_(float("nan"))
            ep_dispatch()
            torch.testing.assert_close(post_tokens[:rows], expected_tokens, rtol=0, atol=0)
            check_ep_metadata(ep_recv_idx, ep_recv_weights, flat_routes, scatter_idx, owned_pairs, global_weights)
            l1_then_silu()
            torch.testing.assert_close(l1_output, expected_l1, rtol=0.02, atol=0.02)
            gate, up = l1_output.float().chunk(2, dim=-1)
            torch.testing.assert_close(separate_output, (F.silu(gate) * up).to(torch.bfloat16), rtol=0.01, atol=0.01)
            bf16_l1_silu(l1_acts, weights, post_tokens, workspace, buffer, routing)
            standalone = l1_acts[:rows].clone()
            torch.testing.assert_close(standalone, expected_output, rtol=0.02, atol=0.02)
            post_tokens.fill_(float("nan"))
            bf16_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, workspace, buffer, routing)
            torch.testing.assert_close(post_tokens[:rows], expected_tokens, rtol=0, atol=0)
            torch.testing.assert_close(l1_acts[:rows], standalone, rtol=0, atol=0)
            if group.rank() == 0:
                print(f"PASS routing_case={routing_case} repeat={repeat}", flush=True)
            dist.barrier(group=group)

        if args.benchmark and routing_case == 0:

            def dispatch_then_l1_silu(post_tokens=post_tokens):
                ep_dispatch()
                bf16_l1_silu(l1_acts, weights, post_tokens, workspace, buffer, routing)

            def l1_silu(post_tokens=post_tokens):
                bf16_l1_silu(l1_acts, weights, post_tokens, workspace, buffer, routing)

            def mega_dispatch_l1_silu(post_tokens=post_tokens):
                bf16_mega_dispatch_l1_silu(l1_acts, weights, post_tokens, workspace, buffer, routing)

            benchmarks = [
                ("dispatch", ep_dispatch),
                ("L1 only", l1_only),
                ("L1 + SiLU (two compute kernels)", l1_then_silu),
                ("fused L1 + SiLU", l1_silu),
                ("dispatch then fused L1 + SiLU (two kernels)", dispatch_then_l1_silu),
                ("fused dispatch + L1 + SiLU", mega_dispatch_l1_silu),
            ]
            payload = remote_bytes(routing, group, args.hidden * buffer.x.element_size())
            values = benchmark(buffer, group, benchmarks, extra=[payload])
            if group.rank() == 0:
                print_benchmark("bf16xbf16", args, group, benchmarks, values, "BF16 token")
    torch.xpu.synchronize()
    dist.barrier(group=group)
    del topk_weights, _topk_handle
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
