#include "IPCSymmetricMemory.hpp"

#include <ATen/xpu/XPUContext.h>
#include <c10/util/Exception.h>
#include <sys/prctl.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <sycl/sycl.hpp>

namespace deep_symm {

namespace {

// Per-(group, process_name) exchange counter shared by every instance in this process, so
// a rebuilt instance never reuses store keys written by an earlier one. All ranks must
// issue the same sequence of exchanges, as with a collective.
uint64_t next_exchange_seq(const std::string& prefix) {
    static std::mutex mu;
    static std::unordered_map<std::string, uint64_t> seqs;
    std::lock_guard<std::mutex> lock(mu);
    return seqs[prefix]++;
}

std::vector<std::vector<uint8_t>> store_all_gather(const c10::intrusive_ptr<c10d::Store>& store,
                                                   const std::string& prefix,
                                                   int rank,
                                                   int world_size,
                                                   const std::vector<uint8_t>& payload) {
    const auto seq = next_exchange_seq(prefix);
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(world_size));
    for (int r = 0; r < world_size; ++r) {
        keys.push_back(prefix + "/" + std::to_string(seq) + "/" + std::to_string(r));
    }
    store->set(keys[rank], payload);
    std::vector<std::vector<uint8_t>> out(static_cast<size_t>(world_size));
    out[rank] = payload;
    for (int r = 0; r < world_size; ++r) {
        if (r == rank)
            continue;
        store->wait({keys[r]});
        out[r] = store->get(keys[r]);
    }
    return out;
}

}  // anonymous namespace

// ---------------------------------------------------------------------------
// IPCSymmetricMemory implementation
// ---------------------------------------------------------------------------

void IPCSymmetricMemory::init(const SymmInitParams& params) {
    if (params.rank < 0 || params.world_size <= 0) {
        throw std::runtime_error("IPCSymmetricMemory::init got invalid rank/world_size");
    }
    params_ = params;

    peer_ptrs_.resize(static_cast<size_t>(params.world_size), nullptr);
}

void IPCSymmetricMemory::finalize() {
    // Peer mappings are not closed: ipc_memory::close during teardown has been observed to hang.
    auto& queue = at::xpu::getCurrentXPUStream(params_.device_idx).queue();
    for (auto& [ptr, size] : allocations_) {
        sycl::free(ptr, queue);
    }
    allocations_.clear();
    total_bytes_ = 0;
    local_alloc_ptr_ = nullptr;
}

SymmAllocation IPCSymmetricMemory::alloc(size_t size_bytes) {
    if (size_bytes == 0) {
        throw std::runtime_error("IPCSymmetricMemory::alloc size must be > 0");
    }

    auto& queue = at::xpu::getCurrentXPUStream(params_.device_idx).queue();
    void* ptr = sycl::malloc_device(size_bytes, queue);
    if (ptr == nullptr) {
        throw std::runtime_error("IPCSymmetricMemory::alloc: sycl::malloc_device failed");
    }
    queue.memset(ptr, 0, size_bytes).wait();

    allocations_[ptr] = size_bytes;
    total_bytes_ += size_bytes;
    local_alloc_ptr_ = ptr;

    return SymmAllocation{ptr, size_bytes};
}

SymmExchange IPCSymmetricMemory::exchange(const SymmAllocation& allocation) {
    auto it = allocations_.find(allocation.local_ptr);
    if (it == allocations_.end()) {
        throw std::runtime_error("IPCSymmetricMemory::exchange: unknown allocation");
    }

    const int world_size = params_.world_size;
    const int rank = params_.rank;

    auto group = c10d::resolve_process_group(params_.group_name);
    TORCH_CHECK(group != nullptr,
                "IPCSymmetricMemory::exchange: cannot resolve process group '",
                params_.group_name,
                "'; set SymmInitParams.group_name to an initialized group");
    auto store = group->getStore();
    const std::string prefix = "deepsymm_ipc/" + params_.group_name + "/" + params_.process_name;

    // SYCL IPC import uses pidfd_getfd internally, which needs PTRACE_MODE_ATTACH_REALCREDS on the peer. Under Yama
    // (ptrace_scope >= 1) sibling ranks are not allowed unless the target opts in.
    static std::once_flag ptracer_once;
    std::call_once(ptracer_once, []() { (void)::prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0); });

    auto& queue = at::xpu::getCurrentXPUStream(params_.device_idx).queue();
    sycl::context ctx = queue.get_context();
    sycl::device dev = queue.get_device();

    namespace syclexp = sycl::ext::oneapi::experimental;
    syclexp::ipc_memory::handle local_handle = syclexp::ipc_memory::get(allocation.local_ptr, ctx);
    syclexp::ipc_memory::handle_data_t local_bytes = local_handle.data();
    std::vector<uint8_t> local_payload(reinterpret_cast<const uint8_t*>(local_bytes.data()),
                                       reinterpret_cast<const uint8_t*>(local_bytes.data()) + local_bytes.size());

    auto payloads = store_all_gather(store, prefix + "/handle", rank, world_size, local_payload);

    peer_ptrs_[rank] = allocation.local_ptr;
    for (int r = 0; r < world_size; ++r) {
        if (r == rank)
            continue;
        syclexp::ipc_memory::handle_data_t peer_bytes(reinterpret_cast<const std::byte*>(payloads[r].data()),
                                                      reinterpret_cast<const std::byte*>(payloads[r].data()) + payloads[r].size());
        void* peer_ptr = syclexp::ipc_memory::open(peer_bytes, ctx, dev);
        if (peer_ptr == nullptr) {
            throw std::runtime_error("IPCSymmetricMemory::exchange: ipc_memory::open failed for rank " + std::to_string(r));
        }
        peer_ptrs_[r] = peer_ptr;
    }

    store_all_gather(store, prefix + "/barrier", rank, world_size, std::vector<uint8_t>{0});

    SymmExchange out;
    out.peer_ptrs = peer_ptrs_;
    out.signal_ptrs.resize(static_cast<size_t>(world_size), nullptr);
    return out;
}

void IPCSymmetricMemory::free(const SymmAllocation& allocation) {
    auto it = allocations_.find(allocation.local_ptr);
    if (it == allocations_.end()) {
        return;
    }
    total_bytes_ -= it->second;
    sycl::free(allocation.local_ptr, at::xpu::getCurrentXPUStream(params_.device_idx).queue());
    allocations_.erase(it);
}

SymmInfo IPCSymmetricMemory::info() const {
    SymmInfo out;
    out.kind = SymmMemoryKind::IPC;
    out.process_name = params_.process_name;
    out.rank = params_.rank;
    out.world_size = params_.world_size;
    out.total_bytes = total_bytes_;
    return out;
}

void* IPCSymmetricMemory::get_sym_ptr(void* ptr, const int& dst_rank_idx) const {
    auto offset = static_cast<char*>(ptr) - static_cast<char*>(peer_ptrs_[params_.rank]);
    return static_cast<char*>(peer_ptrs_[dst_rank_idx]) + offset;
}

}  // namespace deep_symm
