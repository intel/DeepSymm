#pragma once

#include <memory>
#include <tuple>
#include <vector>

#include <level_zero/ze_api.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include "../../common/exception.hpp"
#include "../../device/comm/barrier.hpp"

namespace deep_symm::ep_v2::comm {

// Intranode-only context: one Level Zero allocation `[workspace, buffer]` shared with PCIe peers via IPC.
class Context {
    ze_context_handle_t ze_context = nullptr;
    ze_device_handle_t ze_device = nullptr;

    void* local_base = nullptr;
    int64_t num_allocated_bytes = 0;
    int local_export_fd = -1;
    std::vector<void*> peer_bases;
    void** peer_bases_gpu = nullptr;
    bool peers_opened = false;
    bool finalized = false;

public:
    int rank_idx, num_ranks;
    int num_scaleout_ranks, num_scaleup_ranks;
    int scaleout_rank_idx, scaleup_rank_idx;
    int num_rdma_ranks, num_pcie_ranks;
    int rdma_rank_idx, pcie_rank_idx;
    bool is_scaleup_pcie;

    int num_cpu_timeout_secs;
    int64_t num_gpu_timeout_cycles;

    int64_t num_workspace_bytes;
    int64_t num_gpu_buffer_bytes;
    int64_t num_rdma_storage_bytes = 0;
    bool use_cpu_rdma_storage = false;
    void* workspace = nullptr;
    void* barrier_signals = nullptr;
    void* buffer = nullptr;

    Context(const int& num_ranks,
            const int& rank_idx,
            const int64_t& num_workspace_bytes,
            const int64_t& num_gpu_buffer_bytes,
            const bool& allow_hybrid_mode,
            const int& num_cpu_timeout_secs,
            const int& num_gpu_timeout_secs);

    // Returns `(serialized handle, exported dma-buf fd)`; the fd must be passed to peers via `SCM_RIGHTS`
    std::tuple<pybind11::bytes, int> get_local_ipc_handle();

    // Imports all peers' allocations; `fds[i]` is the received fd of rank `i` (ignored for the local rank)
    void open_peer_ipc_handles(const std::vector<pybind11::bytes>& handles, const std::vector<int>& fds);

    std::tuple<int, int> get_physical_domain_size() const;

    std::tuple<int, int> get_logical_domain_size() const;

    SymmHandle get_symm_handle() const;

    void* get_sym_ptr(void* ptr, const int& dst_pcie_rank_idx) const;

    void set_barrier_signals(void* ptr) { barrier_signals = ptr; }

    void finalize();
};

}  // namespace deep_symm::ep_v2::comm
