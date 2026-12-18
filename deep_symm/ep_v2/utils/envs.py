import socket

import deep_ep_v2_cpp as _C
import torch
import torch.distributed as dist


def check_torch_deterministic() -> None:
    """
    Ensure PyTorch deterministic algorithms and fill_uninitialized_memory are not both enabled.
    When both are on, `torch.empty()` calls an initialization kernel that may overlap with communication streams,
    causing errors.
    """
    assert not (torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory)


def check_p2p_access(group: dist.ProcessGroup) -> None:
    """
    Verify that every pair of XPU devices participating in `group` supports direct Level Zero PCIe P2P access.
    Raises RuntimeError if any pair lacks P2P support.
    """
    local_device = torch.xpu.current_device()
    devices = [None] * group.size()
    dist.all_gather_object(devices, local_device, group)

    missing_pairs = []
    for src_rank, src_dev in enumerate(devices):
        for dst_rank, dst_dev in enumerate(devices):
            if src_dev == dst_dev:
                continue
            if not _C.can_access_peer(src_dev, dst_dev):
                missing_pairs.append((src_rank, src_dev, dst_rank, dst_dev))

    if missing_pairs:
        pairs_str = ", ".join(f"rank {sr}(xpu:{sd}) -> rank {dr}(xpu:{dd})" for sr, sd, dr, dd in missing_pairs)
        raise RuntimeError(
            f"EP v2 requires full Level Zero PCIe P2P access across all GPUs in the group, "
            f"but P2P is not supported for: {pairs_str}"
        )


def check_pcie_connections(group: dist.ProcessGroup) -> None:
    """
    Check that all ranks of the group are PCIe peers, i.e., on the same node, and support full P2P access.

    Arguments:
        group: the communication group.
    """
    # TODO: multi-node groups need further work, now only consider 1 rank
    hostnames = [None] * group.size()
    dist.all_gather_object(hostnames, socket.gethostname(), group)
    assert len(set(hostnames)) == 1, f"Only intranode (PCIe) groups are supported for now, got hosts {set(hostnames)}"
    check_p2p_access(group)
