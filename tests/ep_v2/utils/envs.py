# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License (ported from upstream DeepEP deep_ep/utils/envs.py).
# Modifications Copyright (c) 2026 Intel Corporation.

import os
import random
from typing import Tuple

import torch
import torch.distributed as dist

_local_rank = None
_local_seed = 0
_global_seed = 0


def init_seed(global_seed: int) -> None:
    """Initialize the random seed; the local seed is the global seed plus the rank."""
    global _local_seed, _global_seed
    _local_seed = global_seed + dist.get_rank()
    _global_seed = global_seed
    torch.manual_seed(_local_seed)
    random.seed(_local_seed)


def get_local_seed() -> int:
    return _local_seed


def get_global_seed() -> int:
    return _global_seed


def dist_print(s: str = "", once_in_node: bool = False) -> None:
    """Print from all ranks, or only from the first local rank, then barrier."""
    assert _local_rank is not None
    if not once_in_node or _local_rank == 0:
        print(s, flush=True)
    dist.barrier()


def init_dist(local_rank: int, num_local_ranks: int, seed: int = 0) -> Tuple[int, int, dist.ProcessGroup]:
    """
    Initialize the distributed environment. Intranode only: the gloo backend is used (the EP v2 buffer exchanges
    its Level Zero IPC handles over Unix sockets, see deep_symm.ep_v2.comm), and every rank runs on its XPU.

    Arguments:
        local_rank: the local rank index.
        num_local_ranks: the number of local ranks.
        seed: the global random seed.

    Returns:
        rank: the global rank index.
        world_size: the total number of ranks.
        group: the communication group.
    """
    ip = os.getenv("MASTER_ADDR", "127.0.0.1")
    port = int(os.getenv("MASTER_PORT", "8361"))
    num_nodes = int(os.getenv("WORLD_SIZE", 1))
    node_rank = int(os.getenv("RANK", 0))
    assert num_nodes == 1, "EP v2 is intranode only"

    global _local_rank
    _local_rank = local_rank

    torch.xpu.set_device(local_rank)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{ip}:{port}",
        world_size=num_nodes * num_local_ranks,
        rank=node_rank * num_local_ranks + local_rank,
    )
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("xpu")

    init_seed(seed)
    return dist.get_rank(), dist.get_world_size(), dist.new_group(list(range(num_local_ranks * num_nodes)))
