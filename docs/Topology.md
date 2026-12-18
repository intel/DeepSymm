# DeepSymm Topology Tool

`deep_symm.tools.topology` provides a lightweight topology view used to reason
about rank placement, local XPU peer groups, and the preferred communication
backend for a peer transfer.

## Use scenarios

- Discover rank layout from launcher environment variables.
- List ranks on the same node, same PCIe switch, or same NUMA domain.
- Choose an IPC or iSHMEM backend based on whether a peer transfer is local or
  cross-node.
- Run a topology sanity check before distributed communication tests.

## Quick start

```python
from deep_symm.tools import topology

t = topology.Topology.from_env(validate=True)

print(t.describe())
print(t.same_node_ranks())
print(t.same_switch_ranks())
print(t.same_numa_ranks())
print(t.transport_to(peer_rank))
```

For backend selection:

```python
from deep_symm.tools import select_backend

backend = select_backend(peer_rank)  # "ipc" or "ishmem"
```

## Public API

| API | Description |
| --- | --- |
| `Topology.from_env(validate=True)` | Build a topology view from launcher env vars and local device order. |
| `TopologyInfo.from_env()` | Build rank layout only. |
| `NodeTopology.probe(device_bdfs)` | Build local-node device placement from BDFs ordered by local rank. |
| `Topology.same_node_ranks(include_self=True)` | Global ranks on this process's node. |
| `Topology.same_switch_ranks(include_self=True)` | Global ranks under the same PCIe switch as this process. |
| `Topology.same_numa_ranks(include_self=True)` | Global ranks on the same NUMA node as this process. |
| `Topology.transport_to(peer)` | Returns `Transport.PCIe` or `Transport.NIC` for a global peer rank. |
| `select_backend(peer=None, topology=None)` | Returns `"ipc"` for PCIe peers and `"ishmem"` for NIC peers. Without `peer`, returns the native preferred backend. |
| `native_available()` | Returns whether the hwloc/SYCL native module `deep_symm_topology` is importable. |
| `discover_topology()` | Backward-compatible local XPU discovery helper. |
| `get_optimal_ring_order(topology=None)` | Returns the current ring order, defaulting to local rank order. |

## Environment variables

`TopologyInfo.from_env()` accepts common launcher variables:

| Concept | Variables |
| --- | --- |
| World size | `WORLD_SIZE`, `OMPI_COMM_WORLD_SIZE`, `PMI_SIZE` |
| Local world size | `LOCAL_WORLD_SIZE`, `OMPI_COMM_WORLD_LOCAL_SIZE`, `MPI_LOCALNRANKS` |
| Rank | `RANK`, `OMPI_COMM_WORLD_RANK`, `PMI_RANK` |
| Local rank | `LOCAL_RANK`, `MPI_LOCALRANKID`, `OMPI_COMM_WORLD_LOCAL_RANK` |

If unset, single-process defaults are used.

## Transport policy

The default policy is:

| Peer relation | Transport | Backend |
| --- | --- | --- |
| Same PCIe switch with SYCL peer access | `Transport.PCIe` | `ipc` |
| Same NUMA node with SYCL peer access | `Transport.PCIe` | `ipc` |
| Same node, cross NUMA with SYCL peer access | `Transport.PCIe` | `ipc` |
| Cross node | `Transport.NIC` | `ishmem` |

The same-NUMA and same-node decisions can be overridden:

```bash
export TOPO_TRANSPORT_SAME_NUMA=nic
export TOPO_TRANSPORT_SAME_NODE=nic
```

Accepted NIC values are `nic`, `rdma`, and `ishmem`. Accepted PCIe values are
`pcie`, `p2p`, and `xelink`.

## Validation test

The ported topology test prints the local topology and verifies:

- `same_switch_ranks ⊆ same_numa_ranks ⊆ same_node_ranks`
- The current rank belongs to every group.
- Same-switch peers resolve to `Transport.PCIe` only when SYCL confirms peer access.

Run:

```bash
python tests/test_topology_check.py
mpirun -np 4 python tests/test_topology_check.py
```

## Native implementation

DeepSymm builds `deep_symm_topology`, a pybind11 module ported from
`torch-xpu-ops/test/xpu/csrc`. It enumerates SYCL GPU PCI BDFs, probes hwloc for
NUMA / PCIe-switch / NIC placement, and validates the switch-to-NUMA
containment invariant.

The Python module keeps a fallback shape for import-time compatibility, but
`tests/test_topology_check.py` requires the native module so the test checks the
real hwloc/SYCL topology.
