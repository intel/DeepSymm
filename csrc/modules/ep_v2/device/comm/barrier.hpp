#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/visa.hpp>
#include <ep_v2/device/layout/common/barrier.hpp>

namespace deep_symm::ep_v2::comm {

// Symmetric memory handle: maps a local buffer pointer to the same offset in a PCIe peer's IPC mapping
// (intranode part of upstream `NCCLGin`)
struct SymmHandle {
    uint64_t lsa_base_ptr;
    void* const* lsa_peer_base_ptrs;
    int lsa_rank_idx;

    template <typename dtype_t = void*>
    inline uint64_t get_sym_offset(dtype_t* ptr) const {
        return reinterpret_cast<uint64_t>(ptr) - lsa_base_ptr;
    }

    template <typename dtype_t = void*>
    inline dtype_t* get_sym_ptr(dtype_t* ptr, const int& dst_rank_idx) const {
        if (dst_rank_idx == lsa_rank_idx)
            return ptr;
        return reinterpret_cast<dtype_t*>(static_cast<uint8_t*>(lsa_peer_base_ptrs[dst_rank_idx]) + get_sym_offset(ptr));
    }
};

static constexpr int64_t kNumOneSecCycles = 2000000000;  // An approximation of the GPU clock at 2000 MHz

// Some reserved tags
static constexpr int kDeviceBarrierTag = 0;
static constexpr int kKernelBarrierTag = 1;
static constexpr int kDispatchTag0 = 2;
static constexpr int kDispatchTag1 = 3;
static constexpr int kCombineTag0 = 4;
static constexpr int kCombineTag1 = 5;
// todo: hybrid need to be separate for rdma optimization
static constexpr int kHybridDispatchTag0 = 6;
static constexpr int kHybridDispatchTag1 = 7;
static constexpr int kHybridCombineTag0 = 8;
static constexpr int kHybridCombineTag1 = 9;

// Some reserved count
static constexpr int kFlushAllAllocatedQPs = -1;

template <int64_t kNumTimeoutCycles, typename func_t>
inline void timeout_while(const bool& condition, const func_t& func, int64_t start_clock = 0) {
    // User may share a start clock for multiple waits
    if (start_clock == 0)
        start_clock = visa::clock64();

    while (condition) {
        const bool timeout = visa::clock64() - start_clock >= kNumTimeoutCycles;
        if (func(timeout))
            break;

        if (timeout) {
            // Wait another 1 second to let all threads print information, then abort (no `trap` on Xe)
            start_clock = visa::clock64();
            while (visa::clock64() - start_clock < kNumOneSecCycles) {
            }
            EP_DEVICE_ASSERT(false and "Timeout");
            break;
        }
    }
}

template <int64_t kNumTimeoutCycles, typename func_t>
inline void timeout_while(const func_t& func, const int64_t& start_clock = 0) {
    timeout_while<kNumTimeoutCycles, func_t>(true, func, start_clock);
}

// todo: hybrid+cross node need to rewrite with ishmem
// for hybrid + intranode this should be okay
template <int kNumRanks, int kNumSMs, int kNumThreads, int64_t kNumTimeoutCycles, int kTag = kDeviceBarrierTag>
inline void pcie_barrier_wo_local_sync(
    const SymmHandle& handle, layout::BarrierSignals& signals, const int& rank_idx, const int& sm_idx, const int& thread_idx) {
    EP_STATIC_ASSERT(kNumRanks <= kNumMaxPCIeRanks, "Too many PCIe ranks");
    EP_STATIC_ASSERT(kNumRanks <= kNumThreads, "Each PCIe rank needs one thread");

    // This barrier only uses 1 SM
    if (kNumSMs > 1 and sm_idx > 0)
        return;

    // Each rank publishes a monotonic epoch into its own slot on every peer, so a single slot per
    // source suffices: peers are at most one barrier apart, and a newer epoch also satisfies `>=`
    const auto counter_ptr = signals.get_pcie_barrier_counter_ptr();
    const auto epoch = static_cast<int>(*counter_ptr + 1);
    if (thread_idx < kNumRanks) {
        const auto dst_ptr = handle.get_sym_ptr(signals.get_pcie_barrier_signal_ptr(rank_idx), thread_idx);
        visa::st_release_sys(dst_ptr, epoch);
    }
    visa::sync_threads();

    // Add the phase counter
    if (thread_idx == 0)
        *counter_ptr += 1;

    // Check timeout, thread `i` polls the local slot written by rank `i`
    if (thread_idx < kNumRanks) {
        const auto signal_ptr = signals.get_pcie_barrier_signal_ptr(thread_idx);
        timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
            const auto signal = visa::ld_acquire_sys(signal_ptr);
            // Wrap-safe `signal >= epoch`
            if (static_cast<int>(static_cast<unsigned>(signal) - static_cast<unsigned>(epoch)) >= 0)
                return true;

            if (is_last_check) {
                sycl::ext::oneapi::experimental::printf("DeepEP PCIe barrier timeout, tag: %d, pcie: %d, src: %d, signal: %d, epoch: %d\n",
                                                        kTag,
                                                        rank_idx,
                                                        thread_idx,
                                                        signal,
                                                        epoch);
            }
            return false;
        });
    }
    visa::sync_threads();
}

template <bool kIsScaleupPCIe,
          int kNumRanks,
          int kNumSMs,
          int kNumThreads,
          int kNumQPs,
          int64_t kNumTimeoutCycles,
          int kTag = kDeviceBarrierTag,
          bool kFlushStores = true>
inline void scaleup_barrier_wo_local_sync(
    const SymmHandle& handle, layout::BarrierSignals& signals, const int& rank_idx, const int& sm_idx, const int& thread_idx) {
    EP_STATIC_ASSERT(kIsScaleupPCIe, "Non-LSA scaleup barrier is not supported yet");
    pcie_barrier_wo_local_sync<kNumRanks, kNumSMs, kNumThreads, kNumTimeoutCycles, kTag>(handle, signals, rank_idx, sm_idx, thread_idx);
}

template <bool kIsScaleupPCIe,
          int kNumScaleoutRanks,
          int kNumScaleupRanks,
          int kNumSMs,
          int kNumThreads,
          int kNumQPs,
          int64_t kNumTimeoutCycles,
          int kTag = kDeviceBarrierTag,
          bool kFlushStores = true,
          bool kSyncAtStart = true,
          bool kSyncAtEnd = true>
inline void gpu_barrier(const SymmHandle& handle,
                        layout::BarrierSignals& signals,
                        const int& scaleout_rank_idx,
                        const int& scaleup_rank_idx,
                        const int& sm_idx,
                        const int& thread_idx,
                        bool do_scaleout = true,
                        bool do_scaleup = true) {
    EP_STATIC_ASSERT(kNumScaleoutRanks == 1, "Scale-out barrier is not supported yet");

    // All the SMs should wait
    if constexpr (kSyncAtStart) {
        // Every thread flushes its own (peer) stores before the barrier signals are released
        if constexpr (kFlushStores)
            visa::fence_release_sys();
        visa::sync_grid();
    } else {
        EP_STATIC_ASSERT(not kFlushStores, "No data to be flushed");
    }

    do_scaleup &= kNumScaleupRanks > 1;
    if (do_scaleup) {
        // Scaleup only
        scaleup_barrier_wo_local_sync<kIsScaleupPCIe,
                                      kNumScaleupRanks,
                                      kNumSMs,
                                      kNumThreads,
                                      kNumQPs,
                                      kNumTimeoutCycles,
                                      kTag,
                                      kFlushStores>(handle, signals, scaleup_rank_idx, sm_idx, thread_idx);
    }

    // All the SMs should wait
    if constexpr (kSyncAtEnd)
        visa::sync_grid();
}

}  // namespace deep_symm::ep_v2::comm
