#pragma once

#include <sycl/sycl.hpp>

#include <ep_v2/device/comm/barrier.hpp>
#include <ep_v2/device/layout/common/barrier.hpp>

namespace deep_symm::ep_v2::comm {

template <bool kIsScaleupPCIe,
          int kNumSMs,
          int kNumThreads,
          int kNumScaleoutRanks,
          int kNumScaleupRanks,
          int64_t kNumTimeoutCycles,
          bool kFlushStores,
          bool kSequential>
struct barrier_impl {
    SymmHandle handle;
    void* signals;
    int scaleout_rank_idx, scaleup_rank_idx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> item) const {
        const auto sm_idx = static_cast<int>(item.get_group(0)), thread_idx = static_cast<int>(item.get_local_id(0));

        auto& barrier_signals = *static_cast<layout::BarrierSignals*>(signals);
        if constexpr (kSequential) {
            // Scaleup barrier
            gpu_barrier<kIsScaleupPCIe,
                        kNumScaleoutRanks,
                        kNumScaleupRanks,
                        kNumSMs,
                        kNumThreads,
                        kFlushAllAllocatedQPs,
                        kNumTimeoutCycles,
                        kKernelBarrierTag,
                        kFlushStores,
                        true,
                        false>(handle, barrier_signals, scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx, false, true);
        } else {
            gpu_barrier<kIsScaleupPCIe,
                        kNumScaleoutRanks,
                        kNumScaleupRanks,
                        kNumSMs,
                        kNumThreads,
                        kFlushAllAllocatedQPs,
                        kNumTimeoutCycles,
                        kKernelBarrierTag,
                        kFlushStores,
                        true,
                        false>(handle, barrier_signals, scaleout_rank_idx, scaleup_rank_idx, sm_idx, thread_idx);
        }
    }
};

}  // namespace deep_symm::ep_v2::comm
