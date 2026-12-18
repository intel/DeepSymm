#pragma once

#include <unordered_map>
#include <vector>

#include "SymmetricMemory.hpp"

namespace deep_symm {

class IPCSymmetricMemory final : public SymmetricMemory {
public:
    SymmMemoryKind kind() const override { return SymmMemoryKind::IPC; }

    const char* kind_name() const override { return "ipc"; }

    void init(const SymmInitParams& params) override;
    void finalize() override;

    SymmAllocation alloc(size_t size_bytes) override;
    SymmExchange exchange(const SymmAllocation& allocation) override;
    void free(const SymmAllocation& allocation) override;

    SymmInfo info() const override;

    void* get_sym_ptr(void* ptr, const int& dst_rank_idx) const override;

private:
    SymmInitParams params_{};
    size_t total_bytes_ = 0;

    // Track allocations: local_ptr -> size
    std::unordered_map<void*, size_t> allocations_;

    // Peer pointers opened via IPC (indexed by rank)
    // For local rank, stores the local pointer.
    std::vector<void*> peer_ptrs_;
    // Local allocation pointer (the most recent one for exchange)
    void* local_alloc_ptr_ = nullptr;
};

}  // namespace deep_symm
