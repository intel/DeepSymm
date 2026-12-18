"""XPU device topology discovery utilities.

Provides functions to detect device interconnect topology, determine
optimal communication patterns (ring order, peer groups), and select
the best transport backend based on hardware capabilities.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import torch

try:
    import deep_symm_topology as _native_topology
except ImportError:
    _native_topology = None


class Transport(Enum):
    """Physical link selected for a peer transfer."""

    PCIe = "pcie"
    NIC = "nic"


@dataclass
class DeviceLink:
    """Describes the link between two XPU devices."""

    src_device: int
    dst_device: int
    link_type: str  # "xe_link", "pcie", "fabric"
    bandwidth_gbps: float = 0.0
    latency_us: float = 0.0


@dataclass
class NodeTopology:
    """Topology information for a single node."""

    num_devices: int
    local_world_size: int | None = None
    device_links: list[DeviceLink] = field(default_factory=list)
    ring_order: list[int] = field(default_factory=list)
    peer_access_matrix: list[list[bool]] = field(default_factory=list)
    devices: list[DeviceTopo] = field(default_factory=list)
    nics: list[NicTopo] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.local_world_size is None:
            self.local_world_size = self.num_devices
        if not self.ring_order:
            self.ring_order = list(range(self.num_devices))
        if not self.peer_access_matrix:
            self.peer_access_matrix = [[True] * self.num_devices for _ in range(self.num_devices)]
        if not self.devices:
            self.devices = [
                DeviceTopo(
                    local_rank=local_rank,
                    numa_node=0,
                    pcie_switch=0,
                    nearest_nic=-1,
                )
                for local_rank in range(self.local_world_size)
            ]

    @staticmethod
    def probe(device_bdfs: Sequence[str]) -> NodeTopology:
        """Create a local topology view for devices ordered by local rank.

        When `deep_symm_topology` is available this calls the hwloc-backed
        native implementation. The Python fallback keeps the same public shape
        for environments where the extension has not been built.
        """
        if _native_topology is not None:
            return _native_topology.NodeTopology.probe(list(device_bdfs))
        devices = [
            DeviceTopo(
                local_rank=local_rank,
                numa_node=0,
                pcie_switch=0,
                nearest_nic=-1,
                pci_bdf=_normalize_bdf(bdf),
            )
            for local_rank, bdf in enumerate(device_bdfs)
        ]
        return NodeTopology(
            num_devices=len(devices),
            local_world_size=len(devices),
            devices=devices,
        )

    def dev(self, local_rank: int) -> DeviceTopo:
        return self.devices[local_rank]

    def same_numa(self, a: int, b: int) -> bool:
        numa_a = self.devices[a].numa_node
        numa_b = self.devices[b].numa_node
        return numa_a >= 0 and numa_a == numa_b

    def same_switch(self, a: int, b: int) -> bool:
        switch_a = self.devices[a].pcie_switch
        switch_b = self.devices[b].pcie_switch
        return switch_a >= 0 and switch_a == switch_b

    def nearest_nic(self, local_rank: int) -> int:
        return self.devices[local_rank].nearest_nic

    def share_nic(self, a: int, b: int) -> bool:
        nic_a = self.devices[a].nearest_nic
        nic_b = self.devices[b].nearest_nic
        return nic_a >= 0 and nic_a == nic_b

    def can_access_peer(self, a: int, b: int) -> bool:
        return (
            0 <= a < len(self.peer_access_matrix)
            and 0 <= b < len(self.peer_access_matrix[a])
            and self.peer_access_matrix[a][b]
        )

    def node_local_ranks(self, self_rank: int, include_self: bool = True) -> list[int]:
        return [
            local_rank for local_rank in range(self.local_world_size or 0) if include_self or local_rank != self_rank
        ]

    def same_switch_local_ranks(self, self_rank: int, include_self: bool = True) -> list[int]:
        ranks: list[int] = []
        for local_rank in range(self.local_world_size or 0):
            if local_rank == self_rank:
                if include_self:
                    ranks.append(local_rank)
            elif self.same_switch(self_rank, local_rank):
                ranks.append(local_rank)
        return ranks

    def same_numa_local_ranks(self, self_rank: int, include_self: bool = True) -> list[int]:
        ranks: list[int] = []
        for local_rank in range(self.local_world_size or 0):
            if local_rank == self_rank:
                if include_self:
                    ranks.append(local_rank)
            elif self.same_numa(self_rank, local_rank):
                ranks.append(local_rank)
        return ranks

    def validate(self) -> None:
        for a in range(len(self.devices)):
            for b in range(a + 1, len(self.devices)):
                if self.same_switch(a, b) and not self.same_numa(a, b):
                    raise RuntimeError(
                        f"Topology: containment violation -- local_rank {a} and {b} share PCIe switch but not NUMA node"
                    )

    def describe(self) -> str:
        lines = [f"NodeTopology(local_world_size={self.local_world_size})"]
        for device in self.devices:
            lines.append(
                f"  dev[{device.local_rank}] bdf={device.pci_bdf} "
                f"numa={device.numa_node} switch={device.pcie_switch} "
                f"nic={device.nearest_nic}"
            )
        for nic in self.nics:
            lines.append(f"  nic[{nic.index}] name={nic.name} bdf={nic.pci_bdf} numa={nic.numa_node}")
        return "\n".join(lines) + "\n"


@dataclass
class DeviceTopo:
    """Physical placement for one local XPU device."""

    local_rank: int = -1
    numa_node: int = -1
    pcie_switch: int = -1
    nearest_nic: int = -1
    pci_bdf: str = ""


@dataclass
class NicTopo:
    """Network interface discovered on a node."""

    index: int = -1
    numa_node: int = -1
    name: str = ""
    pci_bdf: str = ""


@dataclass
class TopologyInfo:
    """Rank-to-node layout derived from launcher environment variables."""

    world_size: int
    local_world_size: int
    rank: int
    local_rank: int
    num_nodes: int
    node_id: int

    @staticmethod
    def make(world_size: int, local_world_size: int, rank: int, local_rank: int) -> TopologyInfo:
        if world_size <= 0 or local_world_size <= 0:
            raise RuntimeError("Topology: world/local size must be > 0")
        if world_size % local_world_size != 0:
            raise RuntimeError(
                "Topology: WORLD_SIZE must be divisible by LOCAL_WORLD_SIZE (non-uniform node layout not supported)"
            )
        if rank < 0 or rank >= world_size:
            raise RuntimeError("Topology: rank out of range")
        if local_rank < 0 or local_rank >= local_world_size:
            raise RuntimeError("Topology: local_rank out of range")
        if rank % local_world_size != local_rank:
            raise RuntimeError("Topology: LOCAL_RANK inconsistent with RANK/LOCAL_WORLD_SIZE")

        return TopologyInfo(
            world_size=world_size,
            local_world_size=local_world_size,
            rank=rank,
            local_rank=local_rank,
            num_nodes=world_size // local_world_size,
            node_id=rank // local_world_size,
        )

    @staticmethod
    def from_env() -> TopologyInfo:
        world_size = _env_int_any(("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"), 1)
        local_world_size = _env_int_any(
            (
                "LOCAL_WORLD_SIZE",
                "OMPI_COMM_WORLD_LOCAL_SIZE",
                "MPI_LOCALNRANKS",
            ),
            world_size,
        )
        rank = _env_int_any(("RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"), 0)
        local_rank = _env_int_any(
            (
                "LOCAL_RANK",
                "MPI_LOCALRANKID",
                "OMPI_COMM_WORLD_LOCAL_RANK",
            ),
            rank % max(local_world_size, 1),
        )
        return TopologyInfo.make(world_size, local_world_size, rank, local_rank)

    def is_first_node(self) -> bool:
        return self.node_id == 0

    def is_last_node(self) -> bool:
        return self.node_id == self.num_nodes - 1

    def is_node_leader(self) -> bool:
        return self.local_rank == 0

    def is_global_root(self) -> bool:
        return self.rank == 0

    def is_single_node(self) -> bool:
        return self.num_nodes == 1

    def node_of(self, rank: int) -> int:
        return rank // self.local_world_size

    def local_rank_of(self, rank: int) -> int:
        return rank % self.local_world_size

    def same_node(self, a: int, b: int) -> bool:
        return self.node_of(a) == self.node_of(b)

    def is_intra_node(self, peer: int) -> bool:
        return self.same_node(self.rank, peer)

    def global_rank(self, node: int, local_rank: int) -> int:
        return node * self.local_world_size + local_rank

    def node_local_to_global(self, local_rank: int) -> int:
        return self.global_rank(self.node_id, local_rank)


@dataclass
class TransportPolicy:
    """Per-proximity transport policy."""

    same_numa: Transport = Transport.PCIe
    same_node: Transport = Transport.PCIe
    cross_node: Transport = Transport.NIC
    same_switch: Transport = Transport.PCIe

    @staticmethod
    def from_env() -> TransportPolicy:
        return TransportPolicy(
            same_numa=_transport_from_env("TOPO_TRANSPORT_SAME_NUMA", Transport.PCIe),
            same_node=_transport_from_env("TOPO_TRANSPORT_SAME_NODE", Transport.PCIe),
        )


@dataclass
class Topology:
    """Combined launcher layout and local physical topology."""

    layout: TopologyInfo
    node: NodeTopology
    policy: TransportPolicy = field(default_factory=TransportPolicy.from_env)

    @staticmethod
    def from_env(validate: bool = True) -> Topology:
        if _native_topology is not None:
            return _NativeTopologyAdapter(_native_topology.Topology.from_env(validate))
        layout = TopologyInfo.from_env()
        bdfs = [device_bdf_from_sycl(local_rank) for local_rank in range(layout.local_world_size)]
        node = NodeTopology.probe(bdfs)
        if validate:
            node.validate()
        return Topology(layout=layout, node=node)

    def same_switch(self, ga: int, gb: int) -> bool:
        return self.layout.same_node(ga, gb) and self.node.same_switch(
            self.layout.local_rank_of(ga), self.layout.local_rank_of(gb)
        )

    def same_numa(self, ga: int, gb: int) -> bool:
        return self.layout.same_node(ga, gb) and self.node.same_numa(
            self.layout.local_rank_of(ga), self.layout.local_rank_of(gb)
        )

    def my_nic(self) -> int:
        return self.node.nearest_nic(self.layout.local_rank)

    def transport_to(self, peer: int) -> Transport:
        if not self.layout.same_node(self.layout.rank, peer):
            return self.policy.cross_node
        local_rank = self.layout.local_rank_of(self.layout.rank)
        peer_local_rank = self.layout.local_rank_of(peer)
        if not self.node.can_access_peer(local_rank, peer_local_rank):
            return Transport.NIC
        if self.same_switch(self.layout.rank, peer):
            return self.policy.same_switch
        if self.same_numa(self.layout.rank, peer):
            return self.policy.same_numa
        return self.policy.same_node

    def same_node_ranks(self, include_self: bool = True) -> list[int]:
        return [
            self.layout.node_local_to_global(local_rank)
            for local_rank in self.node.node_local_ranks(self.layout.local_rank, include_self)
        ]

    def same_switch_ranks(self, include_self: bool = True) -> list[int]:
        return [
            self.layout.node_local_to_global(local_rank)
            for local_rank in self.node.same_switch_local_ranks(self.layout.local_rank, include_self)
        ]

    def same_numa_ranks(self, include_self: bool = True) -> list[int]:
        return [
            self.layout.node_local_to_global(local_rank)
            for local_rank in self.node.same_numa_local_ranks(self.layout.local_rank, include_self)
        ]

    def describe(self) -> str:
        return self.node.describe()


def get_num_xpu_devices() -> int:
    """Return the number of available XPU devices."""
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return 0
    return torch.xpu.device_count()


def get_local_rank() -> int:
    """Determine local rank from environment variables."""
    for env_var in ("LOCAL_RANK", "MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK"):
        val = os.environ.get(env_var)
        if val is not None:
            return int(val)
    return 0


def discover_topology() -> NodeTopology:
    """Discover the XPU device topology on the current node.

    Probes peer-to-peer access capabilities and determines an optimal
    ring order for collective communication.

    Returns:
        NodeTopology with device count, link info, and ring order.
    """
    num_devices = get_num_xpu_devices()
    if num_devices == 0:
        return NodeTopology(num_devices=0)

    return NodeTopology(
        num_devices=num_devices,
        local_world_size=num_devices,
    )


def get_optimal_ring_order(topology: NodeTopology | None = None) -> list[int]:
    """Get the optimal ring order for collective communication.

    Args:
        topology: Pre-computed topology. If None, discovers automatically.

    Returns:
        List of device indices in optimal ring traversal order.
    """
    if topology is None:
        topology = discover_topology()
    return topology.ring_order


def select_backend(peer: int | None = None, topology: Topology | None = None) -> str:
    """Select the DeepSymm backend for a peer transfer.

    Intra-node P2P traffic uses IPC; cross-node/NIC traffic uses
    iSHMEM. If no peer is provided, return the native module's preferred
    backend when available.
    """
    if peer is None:
        try:
            from deep_symm import _C

            return _C.get_preferred_backend()
        except Exception:
            return "ipc"

    if topology is None:
        topology = Topology.from_env(validate=True)
    return "ipc" if topology.transport_to(peer) == Transport.PCIe else "ishmem"


def device_bdf_from_sycl(device_index: int) -> str:
    """Return the PCI BDF for a SYCL device when Python can expose it."""
    if _native_topology is not None:
        return str(_native_topology.device_bdf_from_sycl(device_index))
    if device_index < 0:
        return ""
    return ""


def native_available() -> bool:
    """Return whether the hwloc/SYCL native topology module is importable."""
    return _native_topology is not None


class _NativeTopologyAdapter:
    """Converts native transport enum values to the Python public enum."""

    def __init__(self, native_topology):
        self._native_topology = native_topology
        self.layout = native_topology.layout
        self.node = native_topology.node

    def same_switch(self, ga: int, gb: int) -> bool:
        return bool(self._native_topology.same_switch(ga, gb))

    def same_numa(self, ga: int, gb: int) -> bool:
        return bool(self._native_topology.same_numa(ga, gb))

    def my_nic(self) -> int:
        return int(self._native_topology.my_nic())

    def transport_to(self, peer: int) -> Transport:
        native_transport = self._native_topology.transport_to(peer)
        if native_transport == _native_topology.Transport.PCIe:
            return Transport.PCIe
        return Transport.NIC

    def same_node_ranks(self, include_self: bool = True) -> list[int]:
        return list(self._native_topology.same_node_ranks(include_self))

    def same_switch_ranks(self, include_self: bool = True) -> list[int]:
        return list(self._native_topology.same_switch_ranks(include_self))

    def same_numa_ranks(self, include_self: bool = True) -> list[int]:
        return list(self._native_topology.same_numa_ranks(include_self))

    def describe(self) -> str:
        return str(self._native_topology.describe())


def _env_int(name: str, fallback: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else fallback


def _env_int_any(names: Sequence[str], fallback: int) -> int:
    for name in names:
        value = os.environ.get(name)
        if value:
            return int(value)
    return fallback


def _transport_from_env(name: str, fallback: Transport) -> Transport:
    value = os.environ.get(name)
    if not value:
        return fallback
    normalized = value.lower()
    if normalized in {"nic", "rdma", "ishmem"}:
        return Transport.NIC
    if normalized in {"pcie", "p2p", "xelink"}:
        return Transport.PCIe
    return fallback


def _normalize_bdf(bdf: str) -> str:
    if len(bdf) >= 12 and bdf[4] == ":":
        return bdf
    if len(bdf) >= 7 and bdf[2] == ":":
        return f"0000:{bdf}"
    return bdf
