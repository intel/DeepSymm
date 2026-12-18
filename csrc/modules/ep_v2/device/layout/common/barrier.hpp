#pragma once

#include <cstdint>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>

namespace deep_symm::ep_v2::layout {

// each source rank owns one slot holding its latest barrier epoch.
struct alignas(kNumRDMAAlignmentBytes) BarrierSignals {
    unsigned long long pcie_barrier_counter;
    int pcie_barrier_signals[kNumMaxPCIeRanks];

    inline unsigned long long* get_pcie_barrier_counter_ptr() { return &pcie_barrier_counter; }

    inline int* get_pcie_barrier_signal_ptr(const int& src_rank_idx) { return pcie_barrier_signals + src_rank_idx; }
};
EP_STATIC_ASSERT(sizeof(BarrierSignals) <= kNumMaxSignalBytes, "Too many signals");

}  // namespace deep_symm::ep_v2::layout
