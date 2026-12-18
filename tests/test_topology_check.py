"""Standalone test for DeepSymm XPU topology checks.

This is ported from torch-xpu-ops/test/xpu/distributed/test_topology_check.py.
It validates the switch/numa/node containment invariant and prints the local
rank grouping plus transport choice for every peer.

Run:
    python tests/test_topology_check.py
    torchrun --standalone --nproc-per-node=4 tests/test_topology_check.py
    mpirun -np 4 --prepend-rank python tests/test_topology_check.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deep_symm.tools import topology as topo  # noqa: E402


def _env_defaults() -> None:
    """Fill launcher env vars so single-process runs enumerate local devices."""
    if "WORLD_SIZE" not in os.environ:
        world_size = os.getenv("OMPI_COMM_WORLD_SIZE") or os.getenv("PMI_SIZE")
        if world_size is None:
            num_xpus = torch.xpu.device_count() if hasattr(torch, "xpu") and torch.xpu.is_available() else 1
            world_size = str(max(num_xpus, 1))
        os.environ["WORLD_SIZE"] = world_size
    os.environ.setdefault(
        "LOCAL_WORLD_SIZE",
        os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE") or os.getenv("MPI_LOCALNRANKS") or os.environ["WORLD_SIZE"],
    )
    os.environ.setdefault(
        "RANK",
        os.getenv("OMPI_COMM_WORLD_RANK") or os.getenv("PMI_RANK") or "0",
    )
    os.environ.setdefault(
        "LOCAL_RANK",
        os.getenv("MPI_LOCALRANKID")
        or os.getenv("OMPI_COMM_WORLD_LOCAL_RANK")
        or str(int(os.environ["RANK"]) % max(int(os.environ["LOCAL_WORLD_SIZE"]), 1)),
    )


def _transport_name(transport: topo.Transport) -> str:
    return "PCIe" if transport == topo.Transport.PCIe else "NIC"


def main() -> None:
    _env_defaults()

    if not topo.native_available():
        raise SystemExit(
            "deep_symm_topology native module is not available; rebuild with "
            "`bash build.sh` or `python setup.py build_ext --inplace`"
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    topology = topo.Topology.from_env(validate=True)

    lines = [f"===== topology check (rank {rank}/{world_size}) ====="]
    layout = topology.layout
    lines.append(
        f"layout: world_size={layout.world_size} "
        f"local_world_size={layout.local_world_size} "
        f"num_nodes={layout.num_nodes} node_id={layout.node_id} "
        f"local_rank={layout.local_rank}"
    )

    lines.append(topology.describe().rstrip("\n"))

    devices = list(topology.node.devices)
    nics = list(topology.node.nics)

    def _group_by(key):
        groups = {}
        for device in devices:
            groups.setdefault(key(device), []).append(device.local_rank)
        return dict(sorted(groups.items(), key=lambda item: min(item[1])))

    switch_groups = _group_by(lambda device: device.pcie_switch)
    numa_groups = _group_by(lambda device: device.numa_node)

    lines.append("---- all-card grouping (local ranks) ----")
    lines.append("numa groups     : " + "  ".join(f"numa{numa}={ranks}" for numa, ranks in numa_groups.items()))
    lines.append("switch groups   : " + "  ".join(f"sw{switch}={ranks}" for switch, ranks in switch_groups.items()))

    def _nic_str(index: int) -> str:
        if index is None or index < 0 or index >= len(nics):
            return "none"
        nic = nics[index]
        return f"nic{nic.index}:{nic.name} ({nic.pci_bdf}, numa{nic.numa_node})"

    lines.append("---- per-card NIC ----")
    for device in devices:
        lines.append(
            f"card {device.local_rank} (bdf={device.pci_bdf}, numa{device.numa_node}) -> {_nic_str(device.nearest_nic)}"
        )

    lines.append(f"same_node_ranks   = {topology.same_node_ranks()}")
    lines.append(f"same_switch_ranks = {topology.same_switch_ranks()}")
    lines.append(f"same_numa_ranks   = {topology.same_numa_ranks()}")
    lines.append(f"my_nic            = {_nic_str(topology.my_nic())}")

    decisions = []
    for peer in range(world_size):
        if peer == rank:
            continue
        decisions.append(f"{peer}:{_transport_name(topology.transport_to(peer))}")
    lines.append("transport_to      = " + ", ".join(decisions))

    print("\n".join(lines) + "\n", flush=True)

    node_ranks = set(topology.same_node_ranks())
    switch_ranks = set(topology.same_switch_ranks())
    numa_ranks = set(topology.same_numa_ranks())

    assert switch_ranks <= numa_ranks <= node_ranks, (
        f"containment violated: switch={switch_ranks} numa={numa_ranks} node={node_ranks}"
    )
    assert rank in switch_ranks and rank in numa_ranks and rank in node_ranks

    for peer in switch_ranks:
        if peer != rank:
            local_peer = layout.local_rank_of(peer)
            p2p_ok = topology.node.can_access_peer(layout.local_rank, local_peer)
            assert (topology.transport_to(peer) == topo.Transport.PCIe) == p2p_ok

    print(f"[rank {rank}] topology check PASSED", flush=True)


if __name__ == "__main__":
    main()
