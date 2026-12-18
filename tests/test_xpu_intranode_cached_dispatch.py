#!/usr/bin/env python
"""
XPU intranode cached-dispatch correctness test.

A cached dispatch (``buffer.dispatch(x, handle=handle)``) reuses the layout of a
previous fresh dispatch. For the same input it must return exactly the same
``recv_x`` (and scales) as the fresh dispatch.

Regression test for a missing cross-rank barrier in ``CachedNotifyDispatchKernel``:
a peer could start writing into a rank's PCIe buffer before that rank cleared
it, so whole source-rank blocks of the cached result came back as zeros. The
race is timing dependent, so every case issues several back-to-back cached
dispatches and then a combine.

    mpirun -n 4 python tests/test_xpu_intranode_cached_dispatch.py
"""

import argparse
import os
import sys
from contextlib import suppress

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist

LAUNCHER = os.environ.get("DEEPEP_LAUNCHER", "mpi").lower()

if LAUNCHER == "mpi":
    from mpi4py import MPI


def init_dist_mpi(port: int = 29500):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    torch.xpu.set_device(rank)
    device = f"xpu:{rank}"

    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)

    dist.init_process_group(
        backend="xccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{port}",
        world_size=world_size,
        rank=rank,
    )

    group = dist.new_group(list(range(world_size)))
    return rank, world_size, group, device


def init_dist_torchrun():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.xpu.set_device(local_rank)
    device = f"xpu:{local_rank}"

    dist.init_process_group(backend="xccl")
    group = dist.new_group(list(range(world_size)))
    return rank, world_size, group, device


def make_input(num_tokens, hidden, rank, device, use_fp8):
    # Small integers (<= 16) are exact in both BF16 and FP8 e4m3, so (rank, token) stays unique per row.
    token = torch.arange(num_tokens, device=device)
    x = torch.full((num_tokens, hidden), rank + 1, device=device, dtype=torch.float32)
    x[:, 0] = token % 16
    x[:, 1] = token // 16 % 16
    x[:, 2] = token // 256
    if not use_fp8:
        return x.to(torch.bfloat16)
    scales = torch.full((num_tokens, hidden // 128), rank + 1, device=device, dtype=torch.float32)
    return x.to(torch.float8_e4m3fn), scales


def as_bits(t):
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def check_same(tag, ref, out, rank_prefix_matrix, rank, num_ranks):
    """Return a list of error strings; report mismatches per source rank."""
    if out.shape != ref.shape:
        return [f"{tag}: shape {tuple(out.shape)} != {tuple(ref.shape)}"]
    errors = []
    start = 0
    for src in range(num_ranks):
        end = rank_prefix_matrix[src][rank].item()
        if not torch.equal(as_bits(ref[start:end]), as_bits(out[start:end])):
            zero_rows = (as_bits(out[start:end]).reshape(end - start, -1) == 0).all(dim=1).sum().item()
            errors.append(f"{tag}: src rank {src} rows [{start},{end}) differ ({zero_rows} all-zero rows)")
        start = end
    return errors


def run_case(deep_ep, buffer, args, rank, num_ranks, device, use_fp8, send_tokens, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + rank)
    scores = torch.rand(args.num_tokens, args.num_experts, device=device, generator=generator)
    topk_idx = torch.topk(scores, args.num_topk, dim=-1, sorted=False).indices

    num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = buffer.get_dispatch_layout(
        topk_idx, args.num_experts
    )
    x = make_input(args.num_tokens, args.hidden, rank, device, use_fp8)
    config = deep_ep.Config(deep_ep.Buffer.num_eus, send_tokens, args.recv_tokens)

    recv, _, _, _, handle, _ = buffer.dispatch(
        x,
        num_tokens_per_rank=num_tokens_per_rank,
        is_token_in_rank=is_token_in_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        config=config,
    )
    rank_prefix_matrix = handle[0]
    ref_x, ref_scales = recv if use_fp8 else (recv, None)
    ref_x, ref_scales = ref_x.clone(), None if ref_scales is None else ref_scales.clone()

    errors = []
    for i in range(args.cached_iters):
        out = buffer.dispatch(x, handle=handle, config=config)[0]
        out_x, out_scales = out if use_fp8 else (out, None)
        errors += check_same(f"cached#{i} x", ref_x, out_x, rank_prefix_matrix, rank, num_ranks)
        if use_fp8:
            errors += check_same(f"cached#{i} scales", ref_scales, out_scales, rank_prefix_matrix, rank, num_ranks)

    # Combine must still work after cached dispatches reused the buffer (BF16 only).
    if not use_fp8:
        combined, _, _ = buffer.combine(ref_x, handle, config=config)
        expected = x.float() * is_token_in_rank.sum(dim=1, keepdim=True).float()
        if not torch.allclose(combined.float(), expected, rtol=1e-2, atol=1e-2):
            errors.append("combine after cached dispatch mismatch")

    torch.xpu.synchronize()
    return errors


def main():
    parser = argparse.ArgumentParser(description="XPU intranode cached dispatch correctness test")
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--num-topk", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--send-tokens", type=int, nargs="+", default=[4, 8, 24])
    parser.add_argument("--recv-tokens", type=int, default=256)
    parser.add_argument("--cached-iters", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=3, help="Fresh routings per (dtype, send-tokens) case")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--pcie-bytes", type=int, default=int(1e9))
    args = parser.parse_args()

    if LAUNCHER == "mpi":
        rank, num_ranks, group, device = init_dist_mpi(args.port)
    else:
        rank, num_ranks, group, device = init_dist_torchrun()

    import deep_symm.moe_ep as deep_ep

    buffer = deep_ep.Buffer(group, args.pcie_bytes, 0)

    all_passed = True
    for use_fp8 in (False, True):
        for send_tokens in args.send_tokens:
            for r in range(args.repeat):
                seed = args.seed + 1000 * r + send_tokens
                errors = run_case(deep_ep, buffer, args, rank, num_ranks, device, use_fp8, send_tokens, seed)
                tag = f"{'FP8' if use_fp8 else 'BF16'} send_tokens={send_tokens} repeat={r}"
                for error in errors[:10]:
                    print(f"[rank {rank}] {tag} ERROR: {error}", flush=True)

                # A corrupted buffer can deadlock later dispatches, so stop at the first failing case.
                passed_tensor = torch.tensor([int(not errors)], dtype=torch.int32, device=device)
                dist.all_reduce(passed_tensor, op=dist.ReduceOp.MIN, group=group)
                all_passed = bool(passed_tensor.item())
                if not all_passed:
                    break
                if rank == 0:
                    print(f"[rank 0] {tag} ... passed", flush=True)
            if not all_passed:
                break
        if not all_passed:
            break

    if rank == 0:
        print("\n========== ALL PASSED ==========" if all_passed else "\n========== FAILED ==========", flush=True)

    with suppress(Exception):
        dist.destroy_process_group()

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
