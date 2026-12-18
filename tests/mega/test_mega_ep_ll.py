"""Byte-exact LL push dispatch and reference-checked LL combine.

torchrun --nproc-per-node 4 tests/mega/test_mega_ep_ll.py
torchrun --nproc-per-node 8 tests/mega/test_mega_ep_ll.py  # 2x4 hierarchy, partner=rank^4
"""

import argparse
import ctypes
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/ holds _bootstrap and distributed_utils
import _bootstrap  # noqa: F401,E402
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from distributed_utils import init_distributed

from deep_symm.mega.ep import ep_combine_ll, ep_dispatch_ll


def _build_routing(topk_idx, num_experts, rank):
    """CPU reference: expert-major (source rank, token) rows of the local experts."""
    local = num_experts // topk_idx.size(0)
    rows = []
    for expert in range(rank * local, (rank + 1) * local):
        rows.extend((topk_idx == expert).nonzero()[:, :2].tolist())
    return torch.tensor(rows, dtype=torch.int32).reshape(-1, 2)


FORMATS = {
    "mxfp4": torch.uint8,
    "mxfp8": torch.float8_e4m3fn,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def allocate_region(group, payload_bytes, groups, marks_bytes=0):
    phases = 2 if group.size() == 8 else 1
    flags_bytes = phases * group.size() * groups * 4
    data_offset = (flags_bytes + 255) // 256 * 256
    size = data_offset + payload_bytes + marks_bytes
    device = torch.device("xpu", torch.xpu.current_device())
    if group.size() == 1:
        buffer = torch.empty(size, dtype=torch.uint8, device=device)
        handle = None
        ptrs = [buffer.data_ptr()]
    else:
        buffer = symm_mem._SymmetricMemory.empty_strided_p2p((size,), (1,), torch.uint8, device, group.group_name)
        handle = symm_mem._SymmetricMemory.rendezvous(buffer)
        ptrs = handle.buffer_ptrs
    peers = torch.tensor([ctypes.c_int64(ptr).value for ptr in ptrs], dtype=torch.int64, device=device)
    buffer.fill_(0xA5)
    buffer[:data_offset].zero_()
    buffer[data_offset + payload_bytes :].zero_()
    torch.xpu.synchronize()
    dist.barrier(group=group)
    return buffer, handle, peers, data_offset


def routes_for(ranks, tokens, empty=False):
    routes = torch.full((ranks, tokens, 3), -1, dtype=torch.int32)
    if empty or tokens == 0:
        return routes
    for source in range(ranks):
        routes[source, 0, :2] = torch.tensor([((source + 1) % ranks) * 4, ((source + 1) % ranks) * 4 + 1])
        routes[source, 1, :2] = torch.tensor([source * 4, source * 4 + 1])
        remote = source ^ 4 if ranks == 8 else (source + 2) % ranks
        routes[source, 2, :2] = torch.tensor([((source + 1) % ranks) * 4, remote * 4])
        routes[source, 4, :2] = torch.tensor([0, 1])
    return routes


def payload(source, step, tokens, row_bytes):
    return ((torch.arange(tokens * row_bytes).reshape(tokens, row_bytes) + source * 37 + step * 11) % 251).to(
        torch.uint8
    )


def scales_for(source, step, tokens, sf_bytes):
    return ((torch.arange(tokens * sf_bytes).reshape(tokens, sf_bytes) + source * 13 + step * 7) % 251).to(torch.uint8)


def check_dispatch(group, args, fmt, hidden, *, empty=False, tokens=5):
    rank, ranks = group.rank(), group.size()
    dtype = FORMATS[fmt]
    packed = fmt == "mxfp4"
    scaled = fmt in ("mxfp4", "mxfp8")
    width = hidden // 2 if packed else hidden
    row_bytes = width * torch.empty((), dtype=dtype).element_size()
    sf_bytes = hidden // 32 if scaled else 0
    buffer, handle, peers, offset = allocate_region(group, 2 * ranks * tokens * (row_bytes + sf_bytes), args.groups)
    sf_offset = offset + 2 * ranks * tokens * row_bytes
    device = peers.device
    routes = routes_for(ranks, tokens, empty)
    local_routes = routes[rank].to(device)
    sf_dtype = torch.int32 if sf_bytes and sf_bytes % 4 == 0 else torch.uint8
    sf_width = sf_bytes // torch.empty((), dtype=sf_dtype).element_size()
    x = torch.empty((tokens, width), dtype=dtype, device=device)
    x_sf = torch.empty((tokens, sf_width), dtype=sf_dtype, device=device) if scaled else None
    snapshots = []
    for step in range(1, args.calls + 1):
        x.copy_(payload(rank, step, tokens, row_bytes).view(dtype).reshape(tokens, width))
        if scaled:
            x_sf.copy_(scales_for(rank, step, tokens, sf_bytes).view(sf_dtype))
        ep_dispatch_ll(peers, x, x_sf, local_routes, rank, 4, args.groups, offset, sf_offset, step)
        snapshots.append(buffer[offset:].clone())
    for step, inbox in enumerate(snapshots, 1):
        inbox = inbox.cpu()
        for source in range(ranks):
            if source == rank:
                continue
            for token in range(tokens):
                hits = routes[source, token]
                if not ((hits >= rank * 4) & (hits < (rank + 1) * 4)).any():
                    continue
                row = ((step & 1) * ranks + source) * tokens + token
                torch.testing.assert_close(
                    inbox[row * row_bytes : (row + 1) * row_bytes],
                    payload(source, step, tokens, row_bytes)[token],
                    rtol=0,
                    atol=0,
                )
                if scaled:
                    start = sf_offset - offset + row * sf_bytes
                    torch.testing.assert_close(
                        inbox[start : start + sf_bytes],
                        scales_for(source, step, tokens, sf_bytes)[token],
                        rtol=0,
                        atol=0,
                    )
    torch.xpu.synchronize()
    dist.barrier(group=group)
    del handle
    if rank == 0:
        print(f"dispatch {fmt} H={hidden} empty={empty} tokens={tokens}: OK", flush=True)


def expert_problem(routes, owner, hidden, dtype, step):
    """[ranks, tokens, hidden] partial sums this owner contributes to each (source rank, token). Unrouted rows hold
    garbage: combine must not push them."""
    ranks, tokens, _ = routes.shape
    indices = _build_routing(routes, ranks * 4, owner)
    gen = torch.Generator().manual_seed(2024 + owner)
    rows = (torch.randint(-16, 17, (len(indices), hidden), generator=gen).float() / 8 + step / 8).to(dtype)
    dense = torch.full((ranks, tokens, hidden), 1000.0)
    for source, token in indices.tolist():
        dense[source, token] = 0
    for row, (source, token) in enumerate(indices.tolist()):
        dense[source, token] += rows[row].float()
    return dense.to(dtype)


def combine_routing(routes, rank, device):
    """(recv_idx, own routes) for `ep_combine_ll`, as `EPBuffer.dispatch` builds them (4 experts per rank)."""
    local = routes.long() - rank * 4
    recv_idx = torch.where((local >= 0) & (local < 4), local, -1)
    recv_idx[rank] = -1
    return recv_idx.to(device), routes[rank].contiguous().to(device)


def check_combine(group, args, dtype, hidden, *, empty=False, tokens=5):
    rank, ranks = group.rank(), group.size()
    row_bytes = hidden * torch.empty((), dtype=dtype).element_size()
    buffer, handle, peers, offset = allocate_region(
        group, 2 * ranks * tokens * row_bytes, args.groups, 2 * ranks * tokens * 4
    )
    routes = routes_for(ranks, tokens, empty)
    device = peers.device
    samples, expected = [], []
    input_gpu = None
    output = torch.empty((tokens, hidden), dtype=dtype, device=device)
    recv_idx, own_routes = combine_routing(routes, rank, device)
    for step in range(1, args.calls + 1):
        problems = [expert_problem(routes, owner, hidden, dtype, step) for owner in range(ranks)]
        if input_gpu is None:
            input_gpu = problems[rank].to(device)
        else:
            input_gpu.copy_(problems[rank])
        ep_combine_ll(peers, input_gpu, output, rank, args.groups, offset, 3 * step, recv_idx, own_routes, 4)
        samples.append(output.clone())
        # Reference: only the routed rows (garbage rows count as zero)
        partials = []
        for owner, problem in enumerate(problems):
            hit = ((routes[rank] >= owner * 4) & (routes[rank] < (owner + 1) * 4)).any(-1).view(tokens, 1)
            partials.append(torch.where(hit, problem[rank].float(), 0.0))
        if ranks == 8:
            sockets = []
            for first in (0, 4):
                total = torch.zeros((tokens, hidden), dtype=torch.float32)
                for owner in range(first, first + 4):
                    total += partials[owner]
                sockets.append(total.to(dtype).float())
            total = sockets[0] + sockets[1]
        else:
            total = torch.zeros((tokens, hidden), dtype=torch.float32)
            for partial in partials:
                total += partial
        expected.append(total.to(dtype))
    for actual, ref in zip(samples, expected):
        torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)
    torch.xpu.synchronize()
    dist.barrier(group=group)
    del handle, buffer
    if rank == 0:
        print(
            f"combine {dtype} H={hidden} empty={empty} tokens={tokens}: OK",
            flush=True,
        )


def expect_error(fn, message):
    try:
        fn()
    except RuntimeError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected RuntimeError containing {message!r}")


def check_validation(group, args):
    rank, ranks = group.rank(), group.size()
    buffer, handle, peers, offset = allocate_region(group, 2 * ranks * 128 * 2, args.groups)
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device=peers.device)
    routes = torch.zeros((1, 1), dtype=torch.int32, device=peers.device)
    base = (peers, x, None, routes, rank, 4, args.groups, offset, offset + 2 * ranks * 128 * 2, 1)
    bad_dtype = (peers, x.float(), *base[2:])
    expect_error(lambda: ep_dispatch_ll(*bad_dtype), "x must be MXFP4")
    missing_sf = (peers, x.view(torch.uint8), *base[2:])
    expect_error(lambda: ep_dispatch_ll(*missing_sf), "requires x_sf")
    dense = torch.zeros((ranks, 1, 128), dtype=torch.bfloat16, device=peers.device)
    recv_idx = torch.full((ranks, 1, 1), -1, dtype=torch.int64, device=peers.device)
    expect_error(
        lambda: ep_combine_ll(peers, dense.float(), x.float(), rank, args.groups, offset, 1, recv_idx, routes, 4),
        "combine supports FP16 and BF16",
    )
    torch.xpu.synchronize()
    dist.barrier(group=group)
    del handle, buffer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    init_distributed("29547")
    group = dist.group.WORLD
    watchdog = threading.Timer(args.timeout, lambda: (print("ep LL: TIMEOUT", flush=True), os._exit(2)))
    watchdog.daemon = True
    watchdog.start()
    for fmt in FORMATS:
        check_dispatch(group, args, fmt, 128)
        if fmt in ("mxfp4", "mxfp8"):
            check_dispatch(group, args, fmt, 32)
    check_dispatch(group, args, "bf16", 128, empty=True)
    check_dispatch(group, args, "bf16", 128, tokens=0)
    for dtype in (torch.float16, torch.bfloat16):
        for hidden in (128, 17):
            check_combine(group, args, dtype, hidden)
        check_combine(group, args, dtype, 128, tokens=1025)
    check_combine(group, args, torch.bfloat16, 128, empty=True)
    check_combine(group, args, torch.bfloat16, 128, tokens=0)
    check_validation(group, args)
    watchdog.cancel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
