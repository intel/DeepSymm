// Topology.cpp
//
// hwloc-backed implementation of the physical node topology declared in
// Topology.hpp.

#include "Topology.hpp"

#include <hwloc.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <sycl/sycl.hpp>

namespace {

int env_int_any_or(std::initializer_list<const char*> names, int fallback) {
    for (const char* name : names) {
        const char* v = std::getenv(name);
        if (v && *v)
            return std::atoi(v);
    }
    return fallback;
}

Transport transport_from_env(const char* name, Transport fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v)
        return fallback;
    std::string s(v);
    for (auto& c : s)
        c = static_cast<char>(std::tolower(c));
    if (s == "nic" || s == "rdma" || s == "ishmem")
        return Transport::NIC;
    if (s == "pcie" || s == "p2p" || s == "xelink")
        return Transport::PCIe;
    return fallback;
}

std::string normalize_bdf(const std::string& in) {
    if (in.size() >= 12 && in[4] == ':')
        return in;
    if (in.size() >= 7 && in[2] == ':')
        return "0000:" + in;
    return in;
}

bool parse_bdf(const std::string& bdf, unsigned& domain, unsigned& bus, unsigned& dev, unsigned& func) {
    return std::sscanf(bdf.c_str(), "%x:%x:%x.%x", &domain, &bus, &dev, &func) == 4;
}

hwloc_obj_t pci_obj_for_bdf(hwloc_topology_t topo, const std::string& bdf) {
    unsigned domain, bus, dev, func;
    if (!parse_bdf(normalize_bdf(bdf), domain, bus, dev, func))
        return nullptr;
    return hwloc_get_pcidev_by_busid(topo, domain, bus, dev, func);
}

hwloc_obj_t non_io_ancestor(hwloc_topology_t topo, hwloc_obj_t io) {
    if (!io)
        return nullptr;
    return hwloc_get_non_io_ancestor_obj(topo, io);
}

int numa_of(hwloc_obj_t obj) {
    if (!obj || !obj->nodeset)
        return -1;
    return hwloc_bitmap_first(obj->nodeset);
}

bool is_pci_to_pci_bridge(hwloc_obj_t obj) {
    return obj && obj->type == HWLOC_OBJ_BRIDGE && obj->attr->bridge.upstream_type == HWLOC_OBJ_BRIDGE_PCI;
}

int pcie_switch_of(hwloc_obj_t pci) {
    int id = -1;
    for (hwloc_obj_t o = pci ? pci->parent : nullptr; o != nullptr; o = o->parent) {
        if (o->type == HWLOC_OBJ_BRIDGE) {
            if (is_pci_to_pci_bridge(o)) {
                id = static_cast<int>(o->gp_index);
            } else {
                break;
            }
        }
    }
    return id;
}

bool is_network_osdev(hwloc_obj_t osdev) {
    if (!osdev || osdev->type != HWLOC_OBJ_OS_DEVICE)
        return false;
    const auto t = osdev->attr->osdev.type;
    return t == HWLOC_OBJ_OSDEV_NETWORK || t == HWLOC_OBJ_OSDEV_OPENFABRICS;
}

bool is_rdma_osdev(hwloc_obj_t osdev) {
    if (!osdev || osdev->type != HWLOC_OBJ_OS_DEVICE)
        return false;
    if (osdev->attr->osdev.type == HWLOC_OBJ_OSDEV_OPENFABRICS)
        return true;
    const std::string name = osdev->name ? osdev->name : "";
    return name.rfind("mlx5_", 0) == 0;
}

int obj_depth(hwloc_obj_t obj) {
    int depth = 0;
    for (hwloc_obj_t cur = obj; cur != nullptr; cur = cur->parent)
        ++depth;
    return depth;
}

bool is_ancestor(hwloc_obj_t ancestor, hwloc_obj_t obj) {
    for (hwloc_obj_t cur = obj; cur != nullptr; cur = cur->parent) {
        if (cur == ancestor)
            return true;
    }
    return false;
}

int pci_tree_distance(hwloc_obj_t a, hwloc_obj_t b) {
    if (!a || !b)
        return std::numeric_limits<int>::max() / 4;

    int depth_a = obj_depth(a);
    int depth_b = obj_depth(b);
    for (hwloc_obj_t cur = a; cur != nullptr; cur = cur->parent) {
        if (is_ancestor(cur, b)) {
            return depth_a + depth_b - 2 * obj_depth(cur);
        }
    }
    return std::numeric_limits<int>::max() / 4;
}

// Level Zero GPUs only: the OpenCL adapter aborts in ext_oneapi_can_access_peer and its devices
// are listed first when ONEAPI_DEVICE_SELECTOR is unset.
std::vector<sycl::device> level_zero_gpus() {
    auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    devices.erase(
        std::remove_if(
            devices.begin(), devices.end(), [](const sycl::device& d) { return d.get_backend() != sycl::backend::ext_oneapi_level_zero; }),
        devices.end());
    return devices;
}

std::vector<std::vector<bool>> query_peer_access_matrix(int local_world_size) {
    std::vector<std::vector<bool>> matrix(local_world_size, std::vector<bool>(local_world_size, false));
    try {
        auto devices = level_zero_gpus();
        for (int i = 0; i < local_world_size; ++i) {
            for (int j = 0; j < local_world_size; ++j) {
                if (i == j) {
                    matrix[i][j] = true;
                } else if (i < static_cast<int>(devices.size()) && j < static_cast<int>(devices.size())) {
                    try {
                        matrix[i][j] = devices[i].ext_oneapi_can_access_peer(devices[j]);
                    } catch (...) {
                        matrix[i][j] = false;
                    }
                }
            }
        }
    } catch (...) {
    }
    return matrix;
}

}  // namespace

TopologyInfo TopologyInfo::make(int ws, int lws, int rank, int lrank) {
    if (lws <= 0 || ws <= 0)
        throw std::runtime_error("Topology: world/local size must be > 0");
    if (ws % lws != 0)
        throw std::runtime_error(
            "Topology: WORLD_SIZE must be divisible by LOCAL_WORLD_SIZE "
            "(non-uniform node layout not supported)");
    if (rank < 0 || rank >= ws)
        throw std::runtime_error("Topology: rank out of range");
    if (lrank < 0 || lrank >= lws)
        throw std::runtime_error("Topology: local_rank out of range");
    if (rank % lws != lrank)
        throw std::runtime_error("Topology: LOCAL_RANK inconsistent with RANK/LOCAL_WORLD_SIZE");

    TopologyInfo t{};
    t.world_size = ws;
    t.local_world_size = lws;
    t.rank = rank;
    t.local_rank = lrank;
    t.num_nodes = ws / lws;
    t.node_id = rank / lws;
    return t;
}

TopologyInfo TopologyInfo::from_env() {
    const int ws = env_int_any_or({"WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"}, 1);
    const int lws = env_int_any_or({"LOCAL_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS"}, ws);
    const int rank = env_int_any_or({"RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK"}, 0);
    const int lrank = env_int_any_or({"LOCAL_RANK", "MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK"}, rank % (lws > 0 ? lws : 1));
    return make(ws, lws, rank, lrank);
}

TransportPolicy TransportPolicy::from_env() {
    TransportPolicy p;
    p.same_numa = transport_from_env("TOPO_TRANSPORT_SAME_NUMA", p.same_numa);
    p.same_node = transport_from_env("TOPO_TRANSPORT_SAME_NODE", p.same_node);
    return p;
}

NodeTopology NodeTopology::probe(const std::vector<std::string>& device_bdfs) {
    NodeTopology nt;
    nt.local_world_size = static_cast<int>(device_bdfs.size());
    nt.peer_access_matrix = query_peer_access_matrix(nt.local_world_size);

    hwloc_topology_t topo;
    if (hwloc_topology_init(&topo) != 0)
        throw std::runtime_error("Topology: hwloc_topology_init failed");
    hwloc_topology_set_io_types_filter(topo, HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
    if (hwloc_topology_load(topo) != 0) {
        hwloc_topology_destroy(topo);
        throw std::runtime_error("Topology: hwloc_topology_load failed");
    }

    std::vector<hwloc_obj_t> nic_pci_objs;
    std::vector<bool> nic_is_rdma;

    for (hwloc_obj_t os = hwloc_get_next_osdev(topo, nullptr); os != nullptr; os = hwloc_get_next_osdev(topo, os)) {
        if (!is_network_osdev(os))
            continue;
        NicTopo nic;
        nic.index = static_cast<int>(nt.nics.size());
        nic.name = os->name ? os->name : "";
        hwloc_obj_t pci = os->parent;
        while (pci && pci->type != HWLOC_OBJ_PCI_DEVICE)
            pci = pci->parent;
        if (pci) {
            char buf[32];
            std::snprintf(buf,
                          sizeof(buf),
                          "%04x:%02x:%02x.%01x",
                          pci->attr->pcidev.domain,
                          pci->attr->pcidev.bus,
                          pci->attr->pcidev.dev,
                          pci->attr->pcidev.func);
            nic.pci_bdf = buf;
        }
        nic.numa_node = numa_of(non_io_ancestor(topo, os));
        nic_pci_objs.push_back(pci);
        nic_is_rdma.push_back(is_rdma_osdev(os));
        nt.nics.push_back(std::move(nic));
    }

    nt.devices.resize(nt.local_world_size);
    for (int lr = 0; lr < nt.local_world_size; ++lr) {
        DeviceTopo d;
        d.local_rank = lr;
        d.pci_bdf = normalize_bdf(device_bdfs[lr]);

        hwloc_obj_t pci = pci_obj_for_bdf(topo, d.pci_bdf);
        if (pci) {
            d.numa_node = numa_of(non_io_ancestor(topo, pci));
            d.pcie_switch = pcie_switch_of(pci);

            int best = -1;
            int best_same_numa = 1;
            int best_distance = std::numeric_limits<int>::max() / 4;
            int best_rdma_penalty = 1;
            for (size_t n = 0; n < nt.nics.size(); ++n) {
                const int same_numa = (d.numa_node >= 0 && nt.nics[n].numa_node == d.numa_node) ? 0 : 1;
                const int distance = pci_tree_distance(pci, nic_pci_objs[n]);
                const int rdma_penalty = nic_is_rdma[n] ? 0 : 1;
                if (same_numa < best_same_numa || (same_numa == best_same_numa && distance < best_distance) ||
                    (same_numa == best_same_numa && distance == best_distance && rdma_penalty < best_rdma_penalty)) {
                    best = static_cast<int>(n);
                    best_same_numa = same_numa;
                    best_distance = distance;
                    best_rdma_penalty = rdma_penalty;
                }
            }
            if (best < 0 && !nt.nics.empty())
                best = 0;
            d.nearest_nic = best;
        }
        nt.devices[lr] = std::move(d);
    }

    hwloc_topology_destroy(topo);
    return nt;
}

void NodeTopology::validate() const {
    for (size_t a = 0; a < devices.size(); ++a) {
        for (size_t b = a + 1; b < devices.size(); ++b) {
            const bool sw = same_switch(static_cast<int>(a), static_cast<int>(b));
            const bool nu = same_numa(static_cast<int>(a), static_cast<int>(b));
            if (sw && !nu) {
                std::ostringstream oss;
                oss << "Topology: containment violation -- local_rank " << a << " and " << b << " share PCIe switch but not NUMA node";
                throw std::runtime_error(oss.str());
            }
        }
    }
}

std::string NodeTopology::describe() const {
    std::ostringstream oss;
    oss << "NodeTopology(local_world_size=" << local_world_size << ")\n";
    for (const auto& d : devices) {
        oss << "  dev[" << d.local_rank << "] bdf=" << d.pci_bdf << " numa=" << d.numa_node << " switch=" << d.pcie_switch
            << " nic=" << d.nearest_nic << "\n";
    }
    for (const auto& n : nics) {
        oss << "  nic[" << n.index << "] name=" << n.name << " bdf=" << n.pci_bdf << " numa=" << n.numa_node << "\n";
    }
    oss << "  p2p_access_matrix:\n";
    for (int i = 0; i < static_cast<int>(peer_access_matrix.size()); ++i) {
        oss << "    [" << i << "] ";
        for (int j = 0; j < static_cast<int>(peer_access_matrix[i].size()); ++j) {
            oss << (peer_access_matrix[i][j] ? '1' : '0');
            if (j + 1 < static_cast<int>(peer_access_matrix[i].size()))
                oss << ' ';
        }
        oss << "\n";
    }
    return oss.str();
}

std::string device_bdf_from_sycl(int device_index) {
    try {
        auto devices = level_zero_gpus();
        if (device_index < 0 || device_index >= static_cast<int>(devices.size()))
            return {};
        auto& dev = devices[device_index];
#ifdef SYCL_EXT_INTEL_DEVICE_INFO
        if (dev.has(sycl::aspect::ext_intel_pci_address)) {
            return dev.get_info<sycl::ext::intel::info::device::pci_address>();
        }
#endif
        return {};
    } catch (...) {
        return {};
    }
}

Topology Topology::from_env(bool validate) {
    Topology t;
    t.layout = TopologyInfo::from_env();
    t.policy = TransportPolicy::from_env();

    std::vector<std::string> bdfs(t.layout.local_world_size);
    for (int lr = 0; lr < t.layout.local_world_size; ++lr) {
        bdfs[lr] = device_bdf_from_sycl(lr);
    }

    t.node = NodeTopology::probe(bdfs);
    if (validate)
        t.node.validate();
    return t;
}
