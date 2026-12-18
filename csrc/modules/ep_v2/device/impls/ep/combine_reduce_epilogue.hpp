#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/comm/barrier.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>
#include <ep_v2/device/common/visa.hpp>
#include <ep_v2/device/common/warp.hpp>
#include <ep_v2/device/layout/ep/token.hpp>
#include <ep_v2/device/impls/ep/combine_utils.hpp>

namespace deep_symm::ep_v2::ep {

#ifndef EP_V2_EPI_BYPASS_L2_STORE
#define EP_V2_EPI_BYPASS_L2_STORE 0
#endif
#ifndef EP_V2_COMBINE_EPI_SPLIT_H
#define EP_V2_COMBINE_EPI_SPLIT_H 1
#endif

// Differences from upstream (Xe has no PDL):
//   - The receive buffer is read with read-invalidate loads after an acquire fence, and the reduced token is
//     written into `combined_x` with cache-controlled vector stores, without shared memory staging
//   - Launched after the combine kernel in stream order, instead of PDL
template <bool kUseExpandedLayout,
          bool kAllowMultipleReduction,
          bool kForward,
          int kNumSMs,
          int kNumWarps,
          int kNumScaleoutRanks,
          int kNumScaleupRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          int kNumThreads = kNumWarps * 32,
          int kNumHiddenBytes = kHidden * static_cast<int>(sizeof(uint16_t)),
          int kNumRanks = kNumScaleoutRanks == 1 ? kNumScaleupRanks : kNumScaleoutRanks,
          bool kUseRankLayout = use_rank_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          bool kUseForwardSlotLayout =
              use_forward_slot_layout<kForward, kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>()>
struct combine_reduce_epilogue_impl {
    // TODO(scale-out): hybrid mode is the next step
    EP_STATIC_ASSERT(kNumScaleoutRanks == 1, "Hybrid combine epilogue is not supported yet");
    EP_STATIC_ASSERT(not kForward or not kUseExpandedLayout or kAllowMultipleReduction, "Forwarding requires locally reduced partials");
    // Cross-NUMA forwarding: the other domain's ranks arrive as one sum from the partner, see `combine_impl`
    EP_STATIC_ASSERT(not kForward or kNumRanks == 4 or kNumRanks == 8, "Cross-NUMA forwarding needs 4 (emulated) or 8 ranks");
    static constexpr int kNumNumaRanks = kNumRanks / 2;

    void* combined_x;
    float* combined_topk_weights;
    topk_idx_t* combined_topk_idx;
    void* recv_buffer;
    void* bias_0;
    void* bias_1;
    int num_combined_tokens;
    int scaleout_rank_idx, scaleup_rank_idx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> item) const {
        constexpr int kNumExpertsPerRank = kNumExperts / (kNumScaleupRanks * kNumScaleoutRanks);
        EP_STATIC_ASSERT(kNumExperts % (kNumScaleupRanks * kNumScaleoutRanks) == 0, "Invalid number of experts or ranks");
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4_t) == 0, "Unaligned hidden bytes");
        constexpr int kHiddenVec = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));

        // Utils
        const auto sm_idx = static_cast<int>(item.get_group(0));
        const auto warp_idx = warp::get_warp_idx(), lane_idx = warp::get_lane_idx();
        const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;  // NOTES: Here we prioritize distributing tasks to different SMs to
                                                                   // ensure that the last wave is evenly concentrated on each SM.

        // Load buffers from scale-up ranks
        const auto comm_token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
        const auto comm_buffer = layout::BufferLayout(comm_token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, recv_buffer);

        // Store buffers
        const auto combined_x_int4 = static_cast<int4_t*>(combined_x);

        // Drop stale cache lines of the receive buffer before reading peers' writes
        visa::fence_acquire_sys();

        constexpr int kSplitH = EP_V2_COMBINE_EPI_SPLIT_H > 1 ? EP_V2_COMBINE_EPI_SPLIT_H : 1;
        constexpr int kVecChunks = math::constexpr_ceil_div(kHiddenVec, 32);
        constexpr int kChunksPerSplit = math::constexpr_ceil_div(kVecChunks, kSplitH);
        constexpr int kVecsPerSplit = kChunksPerSplit * 32;
        const int num_tasks = num_combined_tokens * kSplitH;

        // Read from buffers and do reduction
        for (int task_idx = global_warp_idx; task_idx < num_tasks; task_idx += kNumWarps * kNumSMs) {
            const int token_idx = kSplitH == 1 ? task_idx : (task_idx / kSplitH);
            const int split_idx = kSplitH == 1 ? 0 : (task_idx % kSplitH);
            const int start_vec = split_idx * kVecsPerSplit;
            if constexpr (kSplitH > 1) {
                if (start_vec >= kHiddenVec)
                    continue;
            }
            const auto token_i64_idx = static_cast<int64_t>(token_idx);

            // Preprocess all indices
            int stored_dst_rank_idx = -1;
            if (lane_idx < kNumTopk) {
                const auto stored_dst_expert_idx = static_cast<int>(combined_topk_idx[token_idx * kNumTopk + lane_idx]);
                stored_dst_rank_idx = stored_dst_expert_idx >= 0 ? stored_dst_expert_idx / kNumExpertsPerRank : -1;
            }

            // Sort valid top-k indices to front
            // Should deduplicate on a per-rank basis, as every rank sends one locally reduced token; with forwarding, the
            // other domain is one source owned by its highest lane
            const auto rank_idx = scaleup_rank_idx;
            const auto partner_rank_idx = rank_idx ^ kNumNumaRanks;
            const auto is_remote_rank = [=](const int& dst_rank_idx) {
                return kForward and dst_rank_idx >= 0 and dst_rank_idx / kNumNumaRanks != rank_idx / kNumNumaRanks;
            };
            const bool is_remote = is_remote_rank(stored_dst_rank_idx);
            const auto remote_mask = warp::gather(is_remote);
            const auto forward_lane_idx = warp::get_master_lane_idx(remote_mask);
            constexpr bool kPerExpert = kUseExpandedLayout and not kAllowMultipleReduction;
            const auto local_mask = warp::gather((kPerExpert or warp::deduplicate(stored_dst_rank_idx, lane_idx)) and
                                                 stored_dst_rank_idx >= 0 and not is_remote);
            const auto reduce_valid_mask = local_mask | (remote_mask != 0 ? (1u << forward_lane_idx) : 0u);
            int topk_slot_idx[kNumTokensInLayout];
            compute_topk_slots(topk_slot_idx, reduce_valid_mask, [=](const int& idx) {
                const auto dst_rank_idx = warp::exchange(stored_dst_rank_idx, idx);
                if constexpr (kUseForwardSlotLayout)
                    return is_remote_rank(dst_rank_idx) ? kNumNumaRanks : (dst_rank_idx % kNumNumaRanks);
                return kUseRankLayout ? (is_remote_rank(dst_rank_idx) ? partner_rank_idx : dst_rank_idx) : idx;
            });

            // Reduce and store
            constexpr bool kBypassL2Store = EP_V2_EPI_BYPASS_L2_STORE != 0;
            constexpr int kUnrollFactor = 4;
            const auto dst_hidden_ptr = combined_x_int4 + token_i64_idx * kHiddenVec;
            const auto store_func = [=](const int& vec_idx, const int4_t& value) {
                visa::st_epilogue<kBypassL2Store>(dst_hidden_ptr + vec_idx, value);
            };
            const auto load_func = [=](const int& slot_idx, const int& vec_idx) {
                const auto src_ptr =
                    static_cast<const int4_t*>(comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx).get_hidden_ptr());
                return visa::ld_recv(src_ptr + vec_idx);
            };
            const auto bias_0_ptr = bias_0 == nullptr ? nullptr : static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec;
            const auto bias_1_ptr = bias_1 == nullptr ? nullptr : static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec;
            if constexpr (kSplitH == 1) {
                combine_reduce<kHiddenVec, kUnrollFactor>(lane_idx, topk_slot_idx, load_func, store_func, bias_0_ptr, bias_1_ptr);
            } else {
                combine_reduce_slice<kHiddenVec, kVecsPerSplit, kUnrollFactor>(
                    lane_idx, start_vec, topk_slot_idx, load_func, store_func, bias_0_ptr, bias_1_ptr);
            }

            // Write top-k weights (only once per token, by split 0)
            constexpr bool kPackWeights64 = (EP_V2_PACK_META64 != 0) and (not kForward) and (not kPerExpert) and (kNumTopk <= 16);
            if (combined_topk_weights != nullptr and split_idx == 0) {
                const auto master_lane_idx = warp::get_master_lane_idx(warp::match(stored_dst_rank_idx));
                if (lane_idx < kNumTopk) {
                    float value = 0;
                    if (stored_dst_rank_idx >= 0) {
                        const auto slot_idx = kUseForwardSlotLayout
                            ? (is_remote ? kNumNumaRanks : (stored_dst_rank_idx % kNumNumaRanks))
                            : (is_remote ? (kUseRankLayout ? partner_rank_idx : forward_lane_idx)
                                         : (kUseRankLayout ? stored_dst_rank_idx : (not kPerExpert ? master_lane_idx : lane_idx)));
                        const auto token_buf = comm_buffer.get_rank_buffer(slot_idx).get_token_buffer(token_idx);
                        const auto src_ptr = kPackWeights64 ? reinterpret_cast<const int*>(token_buf.get_metadata_ptr() + lane_idx)
                                                            : (reinterpret_cast<const int*>(token_buf.get_topk_weights_ptr()) + lane_idx);
                        value = sycl::bit_cast<float>(visa::ld_recv(src_ptr));
                    }
                    combined_topk_weights[token_idx * kNumTopk + lane_idx] = value;
                }
            }
        }
    }
};

}  // namespace deep_symm::ep_v2::ep
