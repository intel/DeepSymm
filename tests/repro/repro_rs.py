import os
import sys
import time

import torch
import torch.distributed as dist

from deep_symm import async_tp

M = int(os.environ.get("REPRO_M", 16384))
K = int(os.environ.get("REPRO_K", 1024))
N = int(os.environ.get("REPRO_N", 4096))
ITERS = int(os.environ.get("REPRO_ITERS", 5))
OP = os.environ.get("REPRO_OP", "rs")  # rs | ag | both


def log(rank, msg):
    print(f"[REPRO] r{rank} {time.strftime('%H:%M:%S')} {msg}", flush=True)


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.xpu.set_device(local)
    dev = torch.device("xpu", local)
    dist.init_process_group("xccl", device_id=dev)
    group_name = dist.group.WORLD.group_name
    log(rank, f"init ok world={world} group={group_name}")

    # weight is [N, K] in vLLM; the op gets weight.t()
    W = torch.randn(N, K, dtype=torch.bfloat16, device=dev).t()
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    shard = torch.randn(M // world, 4096, dtype=torch.bfloat16, device=dev)
    Wag = torch.randn(3336, 4096, dtype=torch.bfloat16, device=dev).t()
    torch.xpu.synchronize()
    dist.barrier()

    for i in range(ITERS):
        if OP in ("ag", "both"):
            log(rank, f"iter{i} ag ENTER")
            out = async_tp.fused_all_gather_matmul(shard, Wag, gather_dim=0, group_name=group_name, return_A=False)
            torch.xpu.synchronize()
            log(rank, f"iter{i} ag EXIT {tuple(out.shape)}")
        if OP in ("rs", "both"):
            log(rank, f"iter{i} rs ENTER")
            out = async_tp.fused_matmul_reduce_scatter(x, W, "sum", 0, group_name)
            torch.xpu.synchronize()
            log(rank, f"iter{i} rs EXIT {tuple(out.shape)}")
    dist.barrier()
    log(rank, "DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[REPRO] FAIL rank={os.environ.get('RANK')} {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
