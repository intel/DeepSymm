// Topology.hpp
//
// Two-layer node/device topology for hierarchical collectives.
//
//   Layer A (TopologyInfo): computed from launcher env vars.
//   Layer B (NodeTopology): physical properties probed from hwloc.

#pragma once

#include <stdexcept>
#include <string>
#include <vector>

struct TopologyInfo {
    int world_size = 0;
    int local_world_size = 0;
    int rank = 0;
    int local_rank = 0;

    int num_nodes = 0;
    int node_id = 0;

    static TopologyInfo make(int world_size, int local_world_size, int rank, int local_rank);
    static TopologyInfo from_env();

    bool is_first_node() const { return node_id == 0; }
    bool is_last_node() const { return node_id == num_nodes - 1; }
    bool is_node_leader() const { return local_rank == 0; }
    bool is_global_root() const { return rank == 0; }
    bool is_single_node() const { return num_nodes == 1; }

    int node_of(int r) const { return r / local_world_size; }
    int local_rank_of(int r) const { return r % local_world_size; }
    bool same_node(int a, int b) const { return node_of(a) == node_of(b); }
    bool is_intra_node(int peer) const { return same_node(rank, peer); }

    int global_rank(int node, int lr) const { return node * local_world_size + lr; }
    int node_local_to_global(int lr) const { return global_rank(node_id, lr); }
};

struct DeviceTopo {
    int local_rank = -1;
    int numa_node = -1;
    int pcie_switch = -1;
    int nearest_nic = -1;
    std::string pci_bdf;
};

struct NicTopo {
    int index = -1;
    int numa_node = -1;
    std::string name;
    std::string pci_bdf;
};

struct NodeTopology {
    int local_world_size = 0;
    std::vector<DeviceTopo> devices;
    std::vector<NicTopo> nics;
    std::vector<std::vector<bool>> peer_access_matrix;

    enum class Proximity {
        SameSwitch,
        SameNuma,
        SameNode,
        Unknown,
    };

    const DeviceTopo& dev(int lr) const { return devices.at(lr); }

    bool same_numa(int a, int b) const {
        int na = devices.at(a).numa_node, nb = devices.at(b).numa_node;
        return na >= 0 && na == nb;
    }
    bool same_switch(int a, int b) const {
        int sa = devices.at(a).pcie_switch, sb = devices.at(b).pcie_switch;
        return sa >= 0 && sa == sb;
    }
    int nearest_nic(int lr) const { return devices.at(lr).nearest_nic; }
    bool share_nic(int a, int b) const {
        int na = devices.at(a).nearest_nic, nb = devices.at(b).nearest_nic;
        return na >= 0 && na == nb;
    }
    bool can_access_peer(int a, int b) const {
        return a >= 0 && b >= 0 && a < static_cast<int>(peer_access_matrix.size()) &&
            b < static_cast<int>(peer_access_matrix.at(a).size()) && peer_access_matrix.at(a).at(b);
    }

    Proximity proximity(int a, int b) const {
        if (same_switch(a, b))
            return Proximity::SameSwitch;
        if (same_numa(a, b))
            return Proximity::SameNuma;
        if (devices.at(a).numa_node >= 0 && devices.at(b).numa_node >= 0)
            return Proximity::SameNode;
        return Proximity::Unknown;
    }

    std::vector<int> node_local_ranks(int self, bool include_self = true) const {
        std::vector<int> out;
        for (int lr = 0; lr < local_world_size; ++lr)
            if (include_self || lr != self)
                out.push_back(lr);
        return out;
    }

    std::vector<int> same_switch_local_ranks(int self, bool include_self = true) const {
        std::vector<int> out;
        for (int lr = 0; lr < local_world_size; ++lr) {
            if (lr == self) {
                if (include_self)
                    out.push_back(lr);
            } else if (same_switch(self, lr)) {
                out.push_back(lr);
            }
        }
        return out;
    }

    std::vector<int> same_numa_local_ranks(int self, bool include_self = true) const {
        std::vector<int> out;
        for (int lr = 0; lr < local_world_size; ++lr) {
            if (lr == self) {
                if (include_self)
                    out.push_back(lr);
            } else if (same_numa(self, lr)) {
                out.push_back(lr);
            }
        }
        return out;
    }

    static NodeTopology probe(const std::vector<std::string>& device_bdfs);

    void validate() const;

    std::string describe() const;
};

enum class Transport {
    PCIe,  // device transport over PCIe / Xe-Link; requires peer access
    NIC,
};

struct TransportPolicy {
    static constexpr Transport same_switch = Transport::PCIe;

    Transport same_numa = Transport::PCIe;
    Transport same_node = Transport::PCIe;
    Transport cross_node = Transport::NIC;

    static TransportPolicy from_env();
};

struct Topology {
    TopologyInfo layout;
    NodeTopology node;
    TransportPolicy policy;

    static Topology from_env(bool validate = true);

    bool same_switch(int ga, int gb) const {
        return layout.same_node(ga, gb) && node.same_switch(layout.local_rank_of(ga), layout.local_rank_of(gb));
    }
    bool same_numa(int ga, int gb) const {
        return layout.same_node(ga, gb) && node.same_numa(layout.local_rank_of(ga), layout.local_rank_of(gb));
    }
    int my_nic() const { return node.nearest_nic(layout.local_rank); }

    Transport transport_to(int peer) const {
        if (!layout.same_node(layout.rank, peer))
            return policy.cross_node;
        const int local_rank = layout.local_rank_of(layout.rank);
        const int peer_local_rank = layout.local_rank_of(peer);
        if (!node.can_access_peer(local_rank, peer_local_rank))
            return Transport::NIC;
        if (same_switch(layout.rank, peer))
            return TransportPolicy::same_switch;
        if (same_numa(layout.rank, peer))
            return policy.same_numa;
        return policy.same_node;
    }

    std::vector<int> same_node_ranks(bool include_self = true) const {
        std::vector<int> out;
        for (int lr : node.node_local_ranks(layout.local_rank, include_self))
            out.push_back(layout.node_local_to_global(lr));
        return out;
    }

    std::vector<int> same_switch_ranks(bool include_self = true) const {
        std::vector<int> out;
        for (int lr : node.same_switch_local_ranks(layout.local_rank, include_self))
            out.push_back(layout.node_local_to_global(lr));
        return out;
    }

    std::vector<int> same_numa_ranks(bool include_self = true) const {
        std::vector<int> out;
        for (int lr : node.same_numa_local_ranks(layout.local_rank, include_self))
            out.push_back(layout.node_local_to_global(lr));
        return out;
    }
};

std::string device_bdf_from_sycl(int device_index);
