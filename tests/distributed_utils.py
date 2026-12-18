import inspect
import os

import torch
import torch.distributed as dist


def _launcher_value(names: tuple[str, ...], default: str) -> str:
    return next((os.environ[name] for name in names if name in os.environ), default)


def init_distributed(master_port: str) -> tuple[int, int, int]:
    """Initialize torch.distributed under torchrun, Intel MPI, or Open MPI."""
    os.environ.setdefault(
        "RANK",
        _launcher_value(("PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK"), "0"),
    )
    os.environ.setdefault(
        "WORLD_SIZE",
        _launcher_value(("PMI_SIZE", "PMIX_SIZE", "OMPI_COMM_WORLD_SIZE"), "1"),
    )
    os.environ.setdefault(
        "LOCAL_RANK",
        _launcher_value(
            ("MPI_LOCALRANKID", "PMI_LOCAL_RANK", "PMIX_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"),
            os.environ["RANK"],
        ),
    )
    os.environ.setdefault(
        "LOCAL_WORLD_SIZE",
        _launcher_value(
            ("MPI_LOCALNRANKS", "PMI_LOCAL_SIZE", "PMIX_LOCAL_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE"),
            os.environ["WORLD_SIZE"],
        ),
    )
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", master_port)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.xpu.set_device(local_rank)

    params = {"backend": "xccl"}
    if "device_id" in inspect.signature(dist.init_process_group).parameters:
        params["device_id"] = torch.device(f"xpu:{local_rank}")
    dist.init_process_group(**params)
    return dist.get_rank(), dist.get_world_size(), local_rank
