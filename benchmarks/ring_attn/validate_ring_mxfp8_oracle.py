"""Ring-equivalence oracle for the MXFP8 IPC path.

Runs the DeepSymm IPC ring over ``world_size`` ranks and compares every rank's
valid rows against a full-sequence ``sage_v2`` reference built from the
concatenation of all ranks' valid K/V blocks. Covers IPC cache reuse on and off,
uneven blocks, and a zero-length K/V block. Run once with ``IPC_CE_WRITE=1``
(the default) and once with ``IPC_CE_WRITE=0`` to cover both CE directions.

Example:
    ZE_AFFINITY_MASK=3 python benchmarks/ring_attn/validate_ring_mxfp8_oracle.py \
        --world-size 2 --seq-len 512 --heads 8
"""

from __future__ import annotations

import argparse
import os
import socket
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from deep_symm.ring_attn import (
    sage_v2,
    ring_attn_ipc_clear_cache,
    ring_attn_ipc_forward,
)
from deep_symm.ring_attn.ring_attn import ring_attn_ipc_transport_mode

CASES = (
    ("full", "full", True),
    ("full", "full", False),
    ("uneven", "uneven", True),
    ("uneven", "uneven", False),
    ("zero-tail", "zero-tail", True),
    ("zero-tail", "zero-tail", False),
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def valid_lengths(kind: str, local_len: int, world_size: int) -> list[int]:
    if kind == "full":
        return [local_len] * world_size
    if kind == "uneven":
        return [
            local_len if rank % 2 == 0 else max(1, local_len // 2)
            for rank in range(world_size)
        ]
    if kind == "zero-tail":
        return [local_len] * (world_size - 1) + [0]
    raise ValueError(f"unknown case {kind!r}")


def gather_valid(cpu: torch.Tensor, lens: list[int], local_len: int) -> torch.Tensor:
    """Concatenate the valid prefix of every rank's right-aligned block."""
    return torch.cat(
        [cpu[:, rank * local_len:rank * local_len + lens[rank]] for rank in range(len(lens))],
        dim=1,
    )


def worker(rank: int, world_size: int, port: int, sequence: int, heads: int,
           head_dim: int, tolerance: float) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.xpu.set_device(0)
    device = torch.device("xpu", 0)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    local_len = sequence // world_size
    generator = torch.Generator().manual_seed(20261102)
    q_cpu = torch.randn((1, sequence, heads, head_dim), generator=generator,
                        dtype=torch.bfloat16)
    k_cpu = torch.randn((1, sequence, heads, head_dim), generator=generator,
                        dtype=torch.bfloat16)
    v_cpu = torch.randn((1, sequence, heads, head_dim), generator=generator,
                        dtype=torch.bfloat16)

    start = rank * local_len
    q = q_cpu[:, start:start + local_len].to(device).contiguous()
    k = k_cpu[:, start:start + local_len].to(device).contiguous()
    v = v_cpu[:, start:start + local_len].to(device).contiguous()

    worst = 0.0
    outputs: dict[str, torch.Tensor] = {}
    try:
        for label, kind, reuse in CASES:
            lens = valid_lengths(kind, local_len, world_size)
            offset = sum(lens[:rank])
            reference = sage_v2(
                gather_valid(q_cpu, lens, local_len).to(device),
                gather_valid(k_cpu, lens, local_len).to(device),
                gather_valid(v_cpu, lens, local_len).to(device),
                tensor_layout="NHD",
                smooth_v=True,
                qk_rotation="auto",
            )

            got = ring_attn_ipc_forward(
                dist.group.WORLD,
                q,
                k,
                v,
                precision="mxfp8",
                smooth_v=True,
                qk_rotation="auto",
                valid_kv_lens=lens,
                reuse_ipc_cache=reuse,
                return_softmax_lse=False,
            )
            torch.xpu.synchronize()

            if lens[rank] == 0:
                print(f"rank {rank} {label} reuse={reuse} valid={lens}: zero-length block",
                      flush=True)
                continue
            expected = reference[:, offset:offset + lens[rank]]
            actual = got[:, :lens[rank]]
            if label in outputs:
                assert torch.equal(outputs[label], actual), (
                    f"{label}: reuse_ipc_cache changed the result"
                )
            else:
                outputs[label] = actual.clone()
            diff = (actual.float() - expected.float()).abs()
            if not bool(torch.isfinite(diff).all()):
                raise AssertionError(
                    f"{label} reuse={reuse} produced non-finite output or reference errors"
                )
            max_diff = float(diff.max())
            worst = max(worst, max_diff)
            exact = float((actual == expected).float().mean())
            print(
                f"rank {rank} {label} reuse={reuse} valid={lens}: "
                f"max_abs={max_diff:.6g} mean_abs={float(diff.mean()):.6g} exact={exact:.6f}",
                flush=True,
            )
            if max_diff > tolerance:
                raise AssertionError(f"{label} reuse={reuse} exceeded tolerance {tolerance}")
        dist.barrier()
        if rank == 0:
            print(
                f"oracle passed: world={world_size} heads={heads} seq={sequence} "
                f"transport={ring_attn_ipc_transport_mode()} worst_max_abs={worst:.6g}",
                flush=True,
            )
    finally:
        ring_attn_ipc_clear_cache()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, choices=(128,), default=128)
    parser.add_argument("--tolerance", type=float, default=5e-2)
    args = parser.parse_args()
    if args.seq_len % args.world_size:
        raise ValueError("sequence length must be divisible by world size")
    if not torch.xpu.is_available():
        raise RuntimeError("this oracle requires an XPU")
    mp.spawn(
        worker,
        args=(args.world_size, free_port(), args.seq_len, args.heads,
              args.head_dim, args.tolerance),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()
