#include "ISHMEMSymmetricMemory.hpp"

#include <cstring>

namespace deep_symm {

void ISHMEMSymmetricMemory::init(const SymmInitParams& params) {
    if (params.rank < 0 || params.world_size <= 0) {
        throw std::runtime_error("ISHMEMSymmetricMemory::init got invalid rank/world_size");
    }
    params_ = params;
}

void ISHMEMSymmetricMemory::finalize() {
    allocations_.clear();
    total_bytes_ = 0;
}

SymmAllocation ISHMEMSymmetricMemory::alloc(size_t size_bytes) {
    if (size_bytes == 0) {
        throw std::runtime_error("ISHMEMSymmetricMemory::alloc size must be > 0");
    }
    auto* ptr = new uint8_t[size_bytes];
    std::memset(ptr, 0, size_bytes);
    allocations_[ptr] = size_bytes;
    total_bytes_ += size_bytes;
    return SymmAllocation{ptr, size_bytes};
}

SymmExchange ISHMEMSymmetricMemory::exchange(const SymmAllocation& allocation) {
    auto it = allocations_.find(allocation.local_ptr);
    if (it == allocations_.end()) {
        throw std::runtime_error("ISHMEMSymmetricMemory::exchange unknown allocation");
    }

    // ISHMEM symmetric allocation already implies globally addressable memory.
    SymmExchange out;
    out.peer_ptrs.resize(static_cast<size_t>(params_.world_size), allocation.local_ptr);
    out.signal_ptrs.resize(static_cast<size_t>(params_.world_size), nullptr);
    return out;
}

void ISHMEMSymmetricMemory::free(const SymmAllocation& allocation) {
    auto it = allocations_.find(allocation.local_ptr);
    if (it == allocations_.end()) {
        return;
    }
    total_bytes_ -= it->second;
    delete[] static_cast<uint8_t*>(allocation.local_ptr);
    allocations_.erase(it);
}

SymmInfo ISHMEMSymmetricMemory::info() const {
    SymmInfo out;
    out.kind = SymmMemoryKind::ISHMEM;
    out.process_name = params_.process_name;
    out.rank = params_.rank;
    out.world_size = params_.world_size;
    out.total_bytes = total_bytes_;
    return out;
}

void* ISHMEMSymmetricMemory::get_sym_ptr(void* ptr, const int& /*dst_rank_idx*/) const {
    // ISHMEM: symmetric memory is globally addressable, same virtual address on all ranks
    return ptr;
}

}  // namespace deep_symm
