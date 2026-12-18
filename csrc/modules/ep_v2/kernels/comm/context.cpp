#include "api.hpp"

#include <unistd.h>

#include <cerrno>
#include <cstring>

#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "../../device/comm/barrier.hpp"
#include "../../device/common/compiled.hpp"
#include "../../device/common/math.hpp"

namespace deep_symm::ep_v2::comm {

namespace {

constexpr ze_external_memory_type_flags_t kIpcExternalMemoryType = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;

struct IpcHandle {
    int64_t num_allocated_bytes;
    int rank_idx;
};

}  // namespace

Context::Context(const int& num_ranks,
                 const int& rank_idx,
                 const int64_t& num_workspace_bytes,
                 const int64_t& num_gpu_buffer_bytes,
                 const bool& allow_hybrid_mode,
                 const int& num_cpu_timeout_secs,
                 const int& num_gpu_timeout_secs)
    : rank_idx(rank_idx),
      num_ranks(num_ranks),
      num_cpu_timeout_secs(num_cpu_timeout_secs),
      num_workspace_bytes(num_workspace_bytes),
      num_gpu_buffer_bytes(num_gpu_buffer_bytes) {
    EP_HOST_ASSERT(not allow_hybrid_mode and "Hybrid mode is not supported yet");
    EP_HOST_ASSERT(num_ranks > 0 and num_ranks <= kNumMaxPCIeRanks and "Only intranode (PCIe) ranks are supported");
    EP_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    EP_HOST_ASSERT(num_workspace_bytes > 0 and num_workspace_bytes % kNumAllocationAlignmentBytes == 0);
    EP_HOST_ASSERT(num_gpu_buffer_bytes >= 0 and num_gpu_buffer_bytes % kNumAllocationAlignmentBytes == 0);

    // todo: cross-node support needs to be added here
    num_rdma_ranks = 1, num_pcie_ranks = num_ranks;
    rdma_rank_idx = 0, pcie_rank_idx = rank_idx;
    num_scaleout_ranks = 1, num_scaleup_ranks = num_ranks;
    scaleout_rank_idx = 0, scaleup_rank_idx = rank_idx;
    is_scaleup_pcie = true;

    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    ze_context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_context());
    ze_device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_device());

    // Cycles are (JIT) template parameters, so use the nominal clock
    num_gpu_timeout_cycles = static_cast<int64_t>(num_gpu_timeout_secs) * kNumOneSecCycles;

    // Exportable allocation, so peers can import it as a dma-buf
    num_allocated_bytes = num_workspace_bytes + num_gpu_buffer_bytes;
    ze_external_memory_export_desc_t export_desc = {};
    export_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
    export_desc.flags = kIpcExternalMemoryType;
    ze_device_mem_alloc_desc_t alloc_desc = {};
    alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    alloc_desc.pNext = &export_desc;
    ZE_CHECK(zeMemAllocDevice(ze_context, &alloc_desc, num_allocated_bytes, kNumAllocationAlignmentBytes, ze_device, &local_base));
    EP_HOST_ASSERT(reinterpret_cast<uint64_t>(local_base) % kNumAllocationAlignmentBytes == 0);

    workspace = local_base;
    buffer = math::advance_ptr(workspace, num_workspace_bytes);
    queue.memset(workspace, 0, num_workspace_bytes).wait();

    peer_bases.assign(num_ranks, nullptr);
    peer_bases[rank_idx] = local_base;
}

std::tuple<pybind11::bytes, int> Context::get_local_ipc_handle() {
    EP_HOST_ASSERT(not finalized);
    if (local_export_fd < 0) {
        ze_external_memory_export_fd_t export_fd = {};
        export_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
        export_fd.flags = kIpcExternalMemoryType;
        ze_memory_allocation_properties_t alloc_props = {};
        alloc_props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
        alloc_props.pNext = &export_fd;
        ZE_CHECK(zeMemGetAllocProperties(ze_context, local_base, &alloc_props, nullptr));
        local_export_fd = export_fd.fd;
        EP_HOST_ASSERT(local_export_fd >= 0);
    }

    const IpcHandle handle{num_allocated_bytes, rank_idx};
    return {pybind11::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle)), local_export_fd};
}

void Context::open_peer_ipc_handles(const std::vector<pybind11::bytes>& handles, const std::vector<int>& fds) {
    EP_HOST_ASSERT(not finalized and not peers_opened);
    EP_HOST_ASSERT(static_cast<int>(handles.size()) == num_ranks and static_cast<int>(fds.size()) == num_ranks);

    for (int i = 0; i < num_ranks; ++i) {
        if (i == rank_idx)
            continue;

        const auto handle_str = static_cast<std::string>(handles[i]);
        EP_HOST_ASSERT(handle_str.size() == sizeof(IpcHandle));
        IpcHandle handle;
        std::memcpy(&handle, handle_str.data(), sizeof(handle));
        EP_HOST_ASSERT(handle.rank_idx == i and handle.num_allocated_bytes == num_allocated_bytes);
        EP_HOST_ASSERT(fds[i] >= 0);

        // Import the peer dma-buf as a device allocation
        ze_external_memory_import_fd_t import_fd = {};
        import_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
        import_fd.flags = kIpcExternalMemoryType;
        import_fd.fd = fds[i];
        ze_device_mem_alloc_desc_t import_desc = {};
        import_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        import_desc.pNext = &import_fd;
        ZE_CHECK(zeMemAllocDevice(
            ze_context, &import_desc, handle.num_allocated_bytes, kNumAllocationAlignmentBytes, ze_device, &peer_bases[i]));

        // The driver may take ownership of the fd, so `EBADF` is fine
        EP_HOST_ASSERT((::close(fds[i]) == 0 or errno == EBADF) and "Failed to close the received IPC fd");
    }

    // Device-side peer table for `SymmHandle`
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    peer_bases_gpu = sycl::malloc_device<void*>(num_ranks, queue);
    EP_HOST_ASSERT(peer_bases_gpu != nullptr);
    queue.memcpy(peer_bases_gpu, peer_bases.data(), sizeof(void*) * num_ranks).wait();
    peers_opened = true;
}

std::tuple<int, int> Context::get_physical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_rdma_ranks, num_pcie_ranks};
}

std::tuple<int, int> Context::get_logical_domain_size() const {
    EP_HOST_ASSERT(not finalized);
    return {num_scaleout_ranks, num_scaleup_ranks};
}

SymmHandle Context::get_symm_handle() const {
    EP_HOST_ASSERT(not finalized and peers_opened);
    return {reinterpret_cast<uint64_t>(local_base), peer_bases_gpu, pcie_rank_idx};
}

void* Context::get_sym_ptr(void* ptr, const int& dst_pcie_rank_idx) const {
    EP_HOST_ASSERT(peers_opened and dst_pcie_rank_idx >= 0 and dst_pcie_rank_idx < num_pcie_ranks);
    return math::advance_ptr(peer_bases[dst_pcie_rank_idx], math::ptr_diff(ptr, local_base));
}

void Context::finalize() {
    EP_HOST_ASSERT(not finalized);
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    queue.wait();

    if (peer_bases_gpu != nullptr) {
        sycl::free(peer_bases_gpu, queue);
        peer_bases_gpu = nullptr;
    }
    for (int i = 0; i < num_ranks; ++i) {
        if (i != rank_idx and peer_bases[i] != nullptr)
            ZE_CHECK(zeMemFree(ze_context, peer_bases[i]));
        peer_bases[i] = nullptr;
    }
    if (local_export_fd >= 0) {
        ::close(local_export_fd);
        local_export_fd = -1;
    }
    ZE_CHECK(zeMemFree(ze_context, local_base));
    local_base = workspace = buffer = nullptr;

    // Barrier can no longer be used
    barrier_signals = nullptr;
    finalized = true;
}

}  // namespace deep_symm::ep_v2::comm
