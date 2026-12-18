#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/comm/barrier.hpp>
#include <ep_v2/device/common/atomic.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>
#include <ep_v2/device/common/visa.hpp>
#include <ep_v2/device/common/warp.hpp>
#include <ep_v2/device/layout/ep/token.hpp>
#include <ep_v2/device/layout/ep/workspace.hpp>
#include <ep_v2/device/impls/ep/combine_utils.hpp>

namespace deep_symm::ep_v2::ep {

#ifndef EP_V2_COMBINE_WAVEFRONT
#define EP_V2_COMBINE_WAVEFRONT 1
#endif
#ifndef EP_V2_COMBINE_SLM_PIPE
#define EP_V2_COMBINE_SLM_PIPE 0
#endif
#ifndef EP_V2_COMBINE_SLM_SEND_WARPS
#define EP_V2_COMBINE_SLM_SEND_WARPS 4
#endif
#ifndef EP_V2_COMBINE_SLM_SLOTS
#define EP_V2_COMBINE_SLM_SLOTS 4
#endif
#ifndef EP_V2_PACK_META64
#define EP_V2_PACK_META64 0
#endif

// Differences from upstream (Xe has no mbarrier):
//   - Warps read `x` and write peers' receive buffers directly with write-back vector stores (no shared memory
//     staging), published by the release fence of the ending barrier, so the warp count is not bounded by
//     shared memory
//   - Local reductions are done in registers and stored to the peer directly
template <bool kIsScaleupPCIe,
          bool kUseExpandedLayout,
          bool kAllowMultipleReduction,
          bool kForward,
          bool kApplyWeights,
          int kNumSMs,
          int kNumWarps,
          int kNumForwardWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          int kNumQPs,
          int64_t kNumTimeoutCycles,
          int kNumThreads = (kNumWarps + kNumForwardWarps) * 32,
          int kNumHiddenBytes = kHidden * static_cast<int>(sizeof(uint16_t)),
          bool kUseRankLayout = use_rank_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          int kNumTokensInLayout = get_num_tokens_in_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>(),
          bool kUseForwardSlotLayout =
              use_forward_slot_layout<kForward, kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>()>
struct combine_impl {
    EP_STATIC_ASSERT(kIsScaleupPCIe, "Non-PCIe scaleup combine is not supported yet");
    EP_STATIC_ASSERT(not kApplyWeights or kUseExpandedLayout, "apply_weights requires expanded layout");
    EP_STATIC_ASSERT(not kForward or not kUseExpandedLayout or kAllowMultipleReduction, "Forwarding requires locally reduced partials");
    EP_STATIC_ASSERT(not kForward or kNumRanks == 4 or kNumRanks == 8, "Cross-NUMA forwarding needs 4 (emulated) or 8 ranks");
    static constexpr int kNumNumaRanks = kNumRanks / 2;
    static constexpr int kNumForwarders = kNumSMs * kNumForwardWarps;
    EP_STATIC_ASSERT(kForward == (kNumForwarders > 0), "Forwarders are exactly for cross-NUMA forwarding");
    static constexpr int kFlagBatch = 2;
    static constexpr bool kWavefront = kForward and (EP_V2_COMBINE_WAVEFRONT != 0);
    static constexpr int kFwdWin = 8;
    static constexpr int kDirectFlush = 4;
    EP_STATIC_ASSERT(not kForward or
                         (kNumMaxTokensPerRank <= layout::EPSignals::kNumMaxCombineTokens and
                          kNumNumaRanks - 1 <= layout::EPSignals::kNumMaxNumaPeers and
                          kNumNumaRanks * kNumMaxTokensPerRank <= layout::EPSignals::kNumMaxCombineForwardFlags),
                     "Too many tokens for the combine forwarding flags");

    void* x;
    float* topk_weights;
    int* src_metadata;
    int* psum_num_recv_tokens_per_scaleup_rank;
    int* forward_metadata;
    comm::SymmHandle handle;
    void* buffer;
    void* workspace;
    int rank_idx;
    int num_reduced_tokens;
    uint8_t* slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    // Forwarder warp: for groups of the partner's forwarded tokens, wait until the non-self contributors of this NUMA
    // domain flagged their partials, fold in local `x` rows directly (when `kSkipSelfStage`), and send one sum back
    template <typename buffer_layout_t>
    inline void forward_partials(const int& forwarder_idx,
                                 const int& lane_idx,
                                 const int& epoch,
                                 int* forward_flags,
                                 const int* self_meta_idx,
                                 const int* fwd_lookup,
                                 const buffer_layout_t& recv_buffer,
                                 const buffer_layout_t& staging_buffer) const {
        constexpr int kHiddenVec = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));
        constexpr int kMetadataStride = 2 + kNumTopk;
        const int local_idx = rank_idx % kNumNumaRanks;
        const int partner_rank_idx = rank_idx ^ kNumNumaRanks;
        const auto x_int4 = static_cast<const int4_t*>(x);
        const int num_rows = forward_metadata[0];
        const auto get_row = [=, this](const int& row_idx, const int& field) { return forward_metadata[(row_idx + 1) * 3 + field]; };

        const auto reduce_and_send_row = [&](const int& row_idx) {
            const int src_token_idx = get_row(row_idx, 0);
            const auto domain_mask = static_cast<uint32_t>(get_row(row_idx, 1));
            const int owner_lane_idx = get_row(row_idx, 2);
            const int dst_slot = kUseForwardSlotLayout ? kNumNumaRanks : (kUseRankLayout ? rank_idx : owner_lane_idx);
            const auto dst_token_buffer = recv_buffer.get_rank_buffer(dst_slot).get_token_buffer(src_token_idx);
            const auto dst_hidden_ptr = handle.get_sym_ptr(static_cast<int4_t*>(dst_token_buffer.get_hidden_ptr()), partner_rank_idx);

            const bool has_self = ((domain_mask >> local_idx) & 1u) != 0;
            const uint32_t peer_mask = domain_mask & ~(1u << local_idx);
            const int meta_i = has_self ? self_meta_idx[src_token_idx] : -1;
            int self_x_row = -1;
            uint32_t self_valid_mask = 0u;
            if constexpr (kUseExpandedLayout) {
                if (has_self and lane_idx < kNumTopk)
                    self_x_row = src_metadata[meta_i * kMetadataStride + (2 + lane_idx)];
                self_valid_mask = has_self ? warp::gather(self_x_row >= 0) : 0u;
            } else {
                if (has_self and lane_idx == 0)
                    self_x_row = meta_i;
                self_valid_mask = (has_self and meta_i >= 0) ? 1u : 0u;
            }

            constexpr int kNumPeers = kNumNumaRanks > 1 ? kNumNumaRanks - 1 : 1;
            int peer_slots[kNumPeers];
            compute_topk_slots(peer_slots, peer_mask, [](const int& idx) { return idx; });
            const int num_self = static_cast<int>(sycl::popcount(self_valid_mask));
            const int num_peers = static_cast<int>(sycl::popcount(peer_mask));

            if (num_self == 1 and num_peers == 0) {
                const int row = warp::exchange(self_x_row, warp::get_master_lane_idx(self_valid_mask));
                const float row_w = kApplyWeights ? topk_weights[row] : 1.0f;
                const auto* src_ptr = x_int4 + static_cast<int64_t>(row) * kHiddenVec;
#pragma unroll 4
                for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                    const int idx = k * 32 + lane_idx;
                    if (idx < kHiddenVec) {
                        const int4_t val = src_ptr[idx];
                        visa::st_combine(dst_hidden_ptr + idx, kApplyWeights ? scale_bf16x8(val, row_w) : val);
                    }
                }
            } else if (num_self == 0 and num_peers == 1) {
                const auto* src_ptr = static_cast<const int4_t*>(
                    staging_buffer.get_rank_buffer(peer_slots[0]).get_token_buffer(src_token_idx).get_hidden_ptr());
#pragma unroll 4
                for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                    const int idx = k * 32 + lane_idx;
                    if (idx < kHiddenVec)
                        visa::st_combine(dst_hidden_ptr + idx, visa::ld_recv(src_ptr + idx));
                }
            } else {
                constexpr int kUnroll = get_max_unroll_factor<kHiddenVec, 4>();
#pragma unroll 1
                for (int i = 0; i < kHiddenVec / (kUnroll * 32); ++i) {
                    float reduced[kUnroll][8] = {};
                    const auto accumulate = [&](const int& j, const int4_t& value) {
                        const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                            reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
                        }
                    };
                    const auto accumulate_weighted = [&](const int& j, const int4_t& value, const float& w) {
                        const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16) * w;
                            reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u) * w;
                        }
                    };
                    const auto get_vec_idx = [=](const int& j) { return i * (kUnroll * 32) + j * 32 + lane_idx; };
#pragma unroll 1
                    for (auto m = self_valid_mask; m != 0; m &= m - 1) {
                        const int row = warp::exchange(self_x_row, static_cast<int>(sycl::ctz(m)));
                        const float row_w = kApplyWeights ? topk_weights[row] : 1.0f;
                        const auto* src_ptr = x_int4 + static_cast<int64_t>(row) * kHiddenVec;
#pragma unroll
                        for (int j = 0; j < kUnroll; ++j) {
                            if constexpr (kApplyWeights)
                                accumulate_weighted(j, src_ptr[get_vec_idx(j)], row_w);
                            else
                                accumulate(j, src_ptr[get_vec_idx(j)]);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < kNumPeers; ++k) {
                        if (peer_slots[k] < 0)
                            break;
                        const auto* src_ptr = static_cast<const int4_t*>(
                            staging_buffer.get_rank_buffer(peer_slots[k]).get_token_buffer(src_token_idx).get_hidden_ptr());
#pragma unroll
                        for (int j = 0; j < kUnroll; ++j)
                            accumulate(j, visa::ld_recv(src_ptr + get_vec_idx(j)));
                    }
#pragma unroll
                    for (int j = 0; j < kUnroll; ++j) {
                        uint32_t words[4];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                            const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                            words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                        }
                        visa::st_combine(dst_hidden_ptr + get_vec_idx(j), int4_t{words[0], words[1], words[2], words[3]});
                    }
                }
            }

            if (topk_weights != nullptr and lane_idx < kNumTopk) {
                if constexpr (kUseExpandedLayout) {
                    float value = (has_self and self_x_row >= 0) ? topk_weights[self_x_row] : 0.0f;
#pragma unroll
                    for (int k = 0; k < kNumNumaRanks; ++k)
                        if ((peer_mask >> k) & 1u) {
                            const auto src_ptr = staging_buffer.get_rank_buffer(k).get_token_buffer(src_token_idx).get_topk_weights_ptr();
                            value += sycl::bit_cast<float>(visa::ld_recv(reinterpret_cast<const int*>(src_ptr) + lane_idx));
                        }
                    const auto dst_weights_ptr =
                        handle.get_sym_ptr(reinterpret_cast<int*>(dst_token_buffer.get_topk_weights_ptr()), partner_rank_idx);
                    visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                } else {
                    float value = 0.0f;
                    if (has_self and meta_i >= 0) {
                        value = topk_weights[static_cast<int64_t>(meta_i) * kNumTopk + lane_idx];
                    } else {
                        const int first_peer = static_cast<int>(sycl::ctz(peer_mask));
                        const auto src_ptr =
                            staging_buffer.get_rank_buffer(first_peer).get_token_buffer(src_token_idx).get_topk_weights_ptr();
                        value = sycl::bit_cast<float>(visa::ld_recv(reinterpret_cast<const int*>(src_ptr) + lane_idx));
                    }
                    const auto dst_weights_ptr =
                        handle.get_sym_ptr(reinterpret_cast<int*>(dst_token_buffer.get_topk_weights_ptr()), partner_rank_idx);
                    visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                }
            }
        };

        const int outer_start = kWavefront ? (forwarder_idx * kFwdWin) : forwarder_idx;
        const int outer_end = kWavefront ? kNumMaxTokensPerRank : num_rows;
        const int outer_stride = kWavefront ? (kNumForwarders * kFwdWin) : (32 * kNumForwarders);
        for (int window_base = outer_start; window_base < outer_end; window_base += outer_stride) {
            int lane_row_idx = -1;
            uint32_t lane_mask = 0;
            int lane_token_idx = 0;
            if constexpr (kWavefront) {
                if (lane_idx < kFwdWin and window_base + lane_idx < kNumMaxTokensPerRank) {
                    lane_row_idx = fwd_lookup[window_base + lane_idx] - 1;
                    if (lane_row_idx >= 0) {
                        lane_mask = static_cast<uint32_t>(get_row(lane_row_idx, 1));
                        lane_token_idx = window_base + lane_idx;
                    }
                }
            } else {
                lane_row_idx = window_base + lane_idx * kNumForwarders;
                if (lane_row_idx < num_rows)
                    lane_mask = static_cast<uint32_t>(get_row(lane_row_idx, 1)), lane_token_idx = get_row(lane_row_idx, 0);
            }
            const uint32_t poll_mask = lane_mask & ~(1u << local_idx);
            auto pending_mask = warp::gather(lane_mask != 0);
            const auto start_clock = visa::clock64();
            while (pending_mask != 0) {
                bool ready = false;
                if ((pending_mask >> lane_idx) & 1) {
                    ready = true;
#pragma unroll
                    for (int k = 0; k < kNumNumaRanks; ++k)
                        if (((poll_mask >> k) & 1) and
                            visa::ld_volatile(forward_flags + k * kNumMaxTokensPerRank + lane_token_idx) != epoch)
                            ready = false;
                }
                auto ready_mask = warp::gather(ready);
                if (ready_mask == 0) {
                    if (visa::clock64() - start_clock >= kNumTimeoutCycles) {
                        if (lane_idx == 0)
                            sycl::ext::oneapi::experimental::printf(
                                "DeepEP combine forward timeout, rank: %d, window: %d\n", rank_idx, window_base);
                        EP_DEVICE_ASSERT(false and "Combine forward timeout");
                        break;
                    }
                    continue;
                }
                pending_mask &= ~ready_mask;
                visa::fence_acquire_sys();

                for (; ready_mask != 0; ready_mask &= ready_mask - 1)
                    reduce_and_send_row(warp::exchange(lane_row_idx, static_cast<int>(sycl::ctz(ready_mask))));
            }
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes");
        EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4_t) == 0, "Unaligned hidden bytes");
        constexpr int kHiddenVec = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));
        constexpr int kMetadataStride = 2 + kNumTopk;

        // Utils
        const auto sm_idx = static_cast<int>(item.get_group(0)), thread_idx = static_cast<int>(item.get_local_id(0));
        const auto raw_warp_idx = warp::get_warp_idx();
        const auto warp_idx = (raw_warp_idx + rank_idx) % kNumWarps;
        const auto lane_idx = warp::get_lane_idx();
        const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;

        // We should assign the real number of received tokens if without CPU sync
        auto num_reduced_tokens = this->num_reduced_tokens;
        if (num_reduced_tokens == kNumMaxTokensPerRank * kNumRanks)
            num_reduced_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumRanks - 1];

        // Buffer layouts
        const auto token_layout = layout::TokenLayout(kNumHiddenBytes, 0, kNumTopk, false);
        const auto recv_buffer = layout::BufferLayout(token_layout, kNumTokensInLayout, kNumMaxTokensPerRank, buffer);
        const auto staging_buffer =
            layout::BufferLayout(token_layout, kNumNumaRanks, kNumMaxTokensPerRank, recv_buffer.get_buffer_end_ptr());
        const auto x_int4 = static_cast<const int4_t*>(x);

        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
        const int epoch = kForward ? atomic::ld_relaxed(workspace_layout.get_combine_forward_epoch_ptr()) + 1 : 0;
        const auto forward_flags = workspace_layout.get_combine_forward_flag_ptr();
        int* self_meta_idx = workspace_layout.get_combine_self_meta_idx_ptr();

        // Populate partner's source-token -> local `src_metadata` lookup table (and monotonic wavefront tables)
        if constexpr (kForward) {
            const int numa_base = (rank_idx / kNumNumaRanks) * kNumNumaRanks;
            const int local_idx = rank_idx % kNumNumaRanks;
            const int partner_rank_idx = rank_idx ^ kNumNumaRanks;
            const auto get_seg_start = [&](const int& r) { return r == 0 ? 0 : psum_num_recv_tokens_per_scaleup_rank[r - 1]; };
            const auto get_seg_end = [&](const int& r) { return psum_num_recv_tokens_per_scaleup_rank[r]; };
            const int self_start = get_seg_start(partner_rank_idx);
            const int self_end = get_seg_end(partner_rank_idx);
            const int linear_tid = sm_idx * kNumThreads + thread_idx;
            const int total_threads = kNumSMs * kNumThreads;
            for (int i = self_start + linear_tid; i < self_end; i += total_threads)
                self_meta_idx[src_metadata[i * kMetadataStride] % kNumMaxTokensPerRank] = i;

            if constexpr (kWavefront) {
#pragma unroll
                for (int step = 1; step < kNumNumaRanks; ++step) {
                    const int p_idx = step - 1;
                    const int peer_rank = numa_base + ((local_idx + step) % kNumNumaRanks);
                    const int src_remote = peer_rank ^ kNumNumaRanks;
                    int* stg_lut = workspace_layout.get_combine_staging_lookup_ptr(p_idx);
                    for (int i = get_seg_start(src_remote) + linear_tid; i < get_seg_end(src_remote); i += total_threads)
                        stg_lut[src_metadata[i * kMetadataStride] % kNumMaxTokensPerRank] = i + 1;
                }
                const int num_rows = forward_metadata[0];
                int* fwd_lut = workspace_layout.get_combine_fwd_lookup_ptr();
                for (int r = linear_tid; r < num_rows; r += total_threads)
                    fwd_lut[forward_metadata[(r + 1) * 3 + 0]] = r + 1;
            }
        }

        comm::gpu_barrier<kIsScaleupPCIe,
                          1,
                          kNumRanks,
                          kNumSMs,
                          kNumThreads,
                          kNumQPs,
                          kNumTimeoutCycles,
                          comm::kCombineTag0,
                          false,
                          kForward,
                          true>(handle, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

        constexpr bool kPerExpert = kUseExpandedLayout and not kAllowMultipleReduction;
        constexpr bool kSlmPipe = (EP_V2_COMBINE_SLM_PIPE != 0) and (not kForward) and (not kPerExpert) and (kNumTopk <= 13);
        constexpr bool kPackWeights64 = (EP_V2_PACK_META64 != 0) and (not kForward) and (not kPerExpert) and (kNumTopk <= 16);

        if constexpr (kSlmPipe) {
            constexpr int kSendWarps = EP_V2_COMBINE_SLM_SEND_WARPS;
            constexpr int kProdWarps = kNumWarps - kSendWarps;
            constexpr int kSlotsPerProd = EP_V2_COMBINE_SLM_SLOTS;
            constexpr int kSlotHiddenInt4s = kHiddenVec;
            constexpr int kSlotStrideBytes = kNumHiddenBytes + 64;
            EP_STATIC_ASSERT(kSendWarps > 0 and kProdWarps > 0 and (kSlotsPerProd & (kSlotsPerProd - 1)) == 0, "Invalid SLM pipe config");

            uint8_t* const slm_payload_base = slm;
            int* const slm_head_base = reinterpret_cast<int*>(slm + kProdWarps * kSlotsPerProd * kSlotStrideBytes);
            int* const slm_tail_base = slm_head_base + kProdWarps * 16;

            for (int z = thread_idx; z < kProdWarps * 16; z += kNumThreads) {
                slm_head_base[z] = 0;
                slm_tail_base[z] = 0;
            }
            visa::sync_threads();

            const int total_work = num_reduced_tokens;

            if (raw_warp_idx < kSendWarps) {
                constexpr int kBaseCh = kProdWarps / kSendWarps;
                constexpr int kRemCh = kProdWarps % kSendWarps;
                constexpr int kMaxCh = kBaseCh + (kRemCh > 0 ? 1 : 0);
                const int ch_cnt = kBaseCh + (raw_warp_idx < kRemCh ? 1 : 0);
                const int ch_start = raw_warp_idx * kBaseCh + sycl::min(raw_warp_idx, kRemCh);

                int local_tail[kMaxCh] = {};
                bool ch_done[kMaxCh] = {};
                constexpr int kDoneBit = 1 << 30;
                const auto start_clock = visa::clock64();
                while (true) {
                    bool all_done = true;
#pragma unroll
                    for (int c = 0; c < kMaxCh; ++c) {
                        if (c >= ch_cnt or ch_done[c])
                            continue;
                        all_done = false;
                        const int p = ch_start + c;
                        const int head_raw = warp::exchange(
                            lane_idx == 0 ? atomic::local_ref_t<int>(slm_head_base[p * 16]).load(sycl::memory_order::acquire) : 0, 0);
                        const int head_val = head_raw & ~kDoneBit;
                        if (head_val > local_tail[c]) {
                            for (int k = local_tail[c]; k < head_val; ++k) {
                                uint8_t* const slot_ptr =
                                    slm_payload_base + (p * kSlotsPerProd + (k & (kSlotsPerProd - 1))) * kSlotStrideBytes;
                                const int4_t* const slm_hid = reinterpret_cast<const int4_t*>(slot_ptr);
                                const int* const slm_meta = reinterpret_cast<const int*>(slot_ptr + kNumHiddenBytes);
                                const int meta_word = lane_idx < 16 ? slm_meta[lane_idx] : 0;
                                const int dst_rank_idx = warp::exchange(meta_word, 13);
                                const int dst_layout_slot = warp::exchange(meta_word, 14);
                                const int dst_tok_slot = warp::exchange(meta_word, 15);
                                const auto dst_tok = recv_buffer.get_rank_buffer(dst_layout_slot).get_token_buffer(dst_tok_slot);
                                const auto dst_hidden_ptr =
                                    handle.get_sym_ptr(static_cast<int4_t*>(dst_tok.get_hidden_ptr()), dst_rank_idx);
#pragma unroll 4
                                for (int u = 0; u < math::constexpr_ceil_div(kSlotHiddenInt4s, 32); ++u) {
                                    const int idx = u * 32 + lane_idx;
                                    if (idx < kSlotHiddenInt4s)
                                        visa::st_combine(dst_hidden_ptr + idx, slm_hid[idx]);
                                }
                                if (topk_weights != nullptr) {
                                    if constexpr (kPackWeights64) {
                                        if (lane_idx < 16) {
                                            const int w_out = lane_idx < kNumTopk ? meta_word : 0;
                                            const auto dst_w_ptr = handle.get_sym_ptr(dst_tok.get_metadata_ptr(), dst_rank_idx);
                                            visa::st_combine(dst_w_ptr + lane_idx, w_out);
                                        }
                                    } else if (lane_idx < kNumTopk) {
                                        const auto dst_w_ptr =
                                            handle.get_sym_ptr(reinterpret_cast<int*>(dst_tok.get_topk_weights_ptr()), dst_rank_idx);
                                        visa::st_combine(dst_w_ptr + lane_idx, meta_word);
                                    }
                                }
                            }
                            visa::sync_warp();
                            if (lane_idx == 0)
                                atomic::local_ref_t<int>(slm_tail_base[p * 16]).store(head_val, sycl::memory_order::release);
                            local_tail[c] = head_val;
                        }
                        if ((head_raw & kDoneBit) and local_tail[c] == head_val)
                            ch_done[c] = true;
                    }
                    if (all_done)
                        break;
                    if (visa::clock64() - start_clock >= kNumTimeoutCycles) {
                        EP_DEVICE_ASSERT(false and "Combine SLM sender timeout");
                        break;
                    }
                }
            } else {
                const int p = raw_warp_idx - kSendWarps;
                const int total_prods = kNumSMs * kProdWarps;
                const int global_prod = p * kNumSMs + sm_idx;
                const int per_prod = math::ceil_div(total_work, total_prods);
                const int i_start = per_prod * global_prod;
                const int i_end = sycl::min(i_start + per_prod, total_work);

                constexpr int kDoneBit = 1 << 30;
                int local_head = 0, cached_tail = 0;

                for (int i = i_start; i < i_end; ++i) {
                    if (local_head - cached_tail >= kSlotsPerProd) {
                        const auto wait_start = visa::clock64();
                        while (true) {
                            cached_tail = warp::exchange(
                                lane_idx == 0 ? atomic::local_ref_t<int>(slm_tail_base[p * 16]).load(sycl::memory_order::acquire) : 0, 0);
                            if (local_head - cached_tail < kSlotsPerProd)
                                break;
                            if (visa::clock64() - wait_start >= kNumTimeoutCycles) {
                                EP_DEVICE_ASSERT(false and "Combine SLM producer timeout");
                                break;
                            }
                        }
                    }

                    const int src_token_idx = src_metadata[i * kMetadataStride] % kNumMaxTokensPerRank;
                    const int src_rank_topk_idx = src_metadata[i * kMetadataStride + 1];
                    const int src_rank_idx = src_rank_topk_idx / kNumTopk;
                    const int src_topk_idx = src_rank_topk_idx % kNumTopk;
                    const int dst_layout_slot = kUseRankLayout ? rank_idx : src_topk_idx;

                    uint8_t* const slot_ptr =
                        slm_payload_base + (p * kSlotsPerProd + (local_head & (kSlotsPerProd - 1))) * kSlotStrideBytes;
                    int4_t* const slm_hid = reinterpret_cast<int4_t*>(slot_ptr);
                    int* const slm_meta = reinterpret_cast<int*>(slot_ptr + kNumHiddenBytes);

                    if constexpr (not kUseExpandedLayout) {
                        const auto src_hidden_ptr = x_int4 + static_cast<int64_t>(i) * kHiddenVec;
#pragma unroll 4
                        for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                            const auto idx = k * 32 + lane_idx;
                            if (idx < kHiddenVec)
                                slm_hid[idx] = src_hidden_ptr[idx];
                        }
                        if (lane_idx < 16) {
                            int meta_word = 0;
                            if (lane_idx < kNumTopk) {
                                if (topk_weights != nullptr)
                                    meta_word = sycl::bit_cast<int>(topk_weights[static_cast<int64_t>(i) * kNumTopk + lane_idx]);
                            } else if (lane_idx == 13) {
                                meta_word = src_rank_idx;
                            } else if (lane_idx == 14) {
                                meta_word = dst_layout_slot;
                            } else if (lane_idx == 15) {
                                meta_word = src_token_idx;
                            }
                            slm_meta[lane_idx] = meta_word;
                        }
                    } else {
                        int stored_topk_slot_idx = -1;
                        if (lane_idx < kNumTopk)
                            stored_topk_slot_idx = src_metadata[i * kMetadataStride + (2 + lane_idx)];

                        const auto reduce_valid_mask = warp::gather(stored_topk_slot_idx >= 0);
                        if (sycl::popcount(reduce_valid_mask) == 1) {
                            const auto token_idx_in_tensor =
                                warp::exchange(stored_topk_slot_idx, warp::get_master_lane_idx(reduce_valid_mask));
                            const float row_w = kApplyWeights ? topk_weights[token_idx_in_tensor] : 1.0f;
                            const auto src_hidden_ptr = x_int4 + static_cast<int64_t>(token_idx_in_tensor) * kHiddenVec;
#pragma unroll 4
                            for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                                const auto idx = k * 32 + lane_idx;
                                if (idx < kHiddenVec) {
                                    const int4_t val = src_hidden_ptr[idx];
                                    slm_hid[idx] = kApplyWeights ? scale_bf16x8(val, row_w) : val;
                                }
                            }
                        } else {
                            int topk_slot_idx[kNumTopk];
                            compute_topk_slots(topk_slot_idx, reduce_valid_mask, [=](const int& idx) {
                                return warp::exchange(stored_topk_slot_idx, idx);
                            });
                            if constexpr (kApplyWeights) {
                                float slot_weights[kNumTopk];
#pragma unroll
                                for (int k = 0; k < kNumTopk; ++k)
                                    slot_weights[k] = topk_slot_idx[k] >= 0 ? topk_weights[topk_slot_idx[k]] : 0.0f;
                                combine_reduce_weighted<kHiddenVec, 4>(
                                    lane_idx,
                                    topk_slot_idx,
                                    slot_weights,
                                    [=](const int& slot_idx, const int& vec_idx) {
                                        return x_int4[static_cast<int64_t>(slot_idx) * kHiddenVec + vec_idx];
                                    },
                                    [=](const int& vec_idx, const int4_t& value) { slm_hid[vec_idx] = value; });
                            } else {
                                combine_reduce<kHiddenVec, 4>(
                                    lane_idx,
                                    topk_slot_idx,
                                    [=](const int& slot_idx, const int& vec_idx) {
                                        return x_int4[static_cast<int64_t>(slot_idx) * kHiddenVec + vec_idx];
                                    },
                                    [=](const int& vec_idx, const int4_t& value) { slm_hid[vec_idx] = value; });
                            }
                        }
                        if (lane_idx < 16) {
                            int meta_word = 0;
                            if (lane_idx < kNumTopk) {
                                if (topk_weights != nullptr and stored_topk_slot_idx >= 0)
                                    meta_word = sycl::bit_cast<int>(topk_weights[stored_topk_slot_idx]);
                            } else if (lane_idx == 13) {
                                meta_word = src_rank_idx;
                            } else if (lane_idx == 14) {
                                meta_word = dst_layout_slot;
                            } else if (lane_idx == 15) {
                                meta_word = src_token_idx;
                            }
                            slm_meta[lane_idx] = meta_word;
                        }
                    }
                    visa::sync_warp();
                    ++local_head;
                    if (lane_idx == 0)
                        atomic::local_ref_t<int>(slm_head_base[p * 16]).store(local_head, sycl::memory_order::release);
                }
                visa::sync_warp();
                if (lane_idx == 0)
                    atomic::local_ref_t<int>(slm_head_base[p * 16]).store(local_head | kDoneBit, sycl::memory_order::release);
            }
        } else if (raw_warp_idx < kNumWarps) {
            int num_pending = 0;
            int* pending_flag_ptr = nullptr;
            const auto flush_flags = [&]() {
                if (num_pending == 0)
                    return;
                visa::fence_release_sys();
                visa::sync_warp();
                if (lane_idx < num_pending)
                    visa::st_relaxed_sys(pending_flag_ptr, epoch);
                num_pending = 0;
            };

            int num_direct_unflushed = 0;
            const auto process_meta_token = [&](const int& i) {
                const int src_token_idx = src_metadata[i * kMetadataStride] % kNumMaxTokensPerRank;
                const int src_rank_topk_idx = src_metadata[i * kMetadataStride + 1];
                const int src_rank_idx = src_rank_topk_idx / kNumTopk;
                const int src_topk_idx = src_rank_topk_idx % kNumTopk;

                const bool is_remote = kForward and src_rank_idx / kNumNumaRanks != rank_idx / kNumNumaRanks;
                const auto dst_rank_idx = is_remote ? (src_rank_idx ^ kNumNumaRanks) : src_rank_idx;
                if (is_remote and dst_rank_idx == rank_idx)
                    return;

                const int direct_slot = kUseForwardSlotLayout ? (rank_idx % kNumNumaRanks) : (kUseRankLayout ? rank_idx : src_topk_idx);
                const auto master_token_buffer = is_remote
                    ? staging_buffer.get_rank_buffer(rank_idx % kNumNumaRanks).get_token_buffer(src_token_idx)
                    : recv_buffer.get_rank_buffer(direct_slot).get_token_buffer(src_token_idx);
                const auto get_dst_ptr = [=, this](auto* ptr) { return handle.get_sym_ptr(ptr, dst_rank_idx); };
                const auto dst_hidden_ptr = get_dst_ptr(static_cast<int4_t*>(master_token_buffer.get_hidden_ptr()));

                if constexpr (not kUseExpandedLayout) {
                    const auto src_hidden_ptr = x_int4 + static_cast<int64_t>(i) * kHiddenVec;
#pragma unroll 4
                    for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                        const auto idx = k * 32 + lane_idx;
                        if (idx < kHiddenVec)
                            visa::st_combine(dst_hidden_ptr + idx, src_hidden_ptr[idx]);
                    }
                    if (topk_weights != nullptr) {
                        if constexpr (kPackWeights64) {
                            if (lane_idx < 16) {
                                const float value =
                                    lane_idx < kNumTopk ? topk_weights[static_cast<int64_t>(i) * kNumTopk + lane_idx] : 0.0f;
                                const auto dst_weights_ptr = get_dst_ptr(master_token_buffer.get_metadata_ptr());
                                visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                            }
                        } else if (lane_idx < kNumTopk) {
                            const float value = topk_weights[static_cast<int64_t>(i) * kNumTopk + lane_idx];
                            const auto dst_weights_ptr = get_dst_ptr(reinterpret_cast<int*>(master_token_buffer.get_topk_weights_ptr()));
                            visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                        }
                    }
                    if (is_remote) {
                        if (lane_idx == num_pending)
                            pending_flag_ptr =
                                get_dst_ptr(forward_flags + (rank_idx % kNumNumaRanks) * kNumMaxTokensPerRank + src_token_idx);
                        if (++num_pending == kFlagBatch)
                            flush_flags();
                    } else if constexpr (kDirectFlush > 0) {
                        if (dst_rank_idx != rank_idx and ++num_direct_unflushed == kDirectFlush) {
                            visa::fence_release_sys();
                            num_direct_unflushed = 0;
                        }
                    }
                    return;
                }

                int stored_topk_slot_idx = -1;
                if (lane_idx < kNumTopk)
                    stored_topk_slot_idx = src_metadata[i * kMetadataStride + (2 + lane_idx)];

                const auto reduce_valid_mask = warp::gather(stored_topk_slot_idx >= 0);
                if constexpr (not kAllowMultipleReduction) {
                    for (auto mask = reduce_valid_mask; mask != 0; mask &= mask - 1) {
                        const int slot = sycl::ctz(mask);
                        const int row = warp::exchange(stored_topk_slot_idx, slot);
                        const float row_w = kApplyWeights ? topk_weights[row] : 1.0f;
                        const auto src = x_int4 + static_cast<int64_t>(row) * kHiddenVec;
                        const auto token = recv_buffer.get_rank_buffer(slot).get_token_buffer(src_token_idx);
                        const auto dst = get_dst_ptr(static_cast<int4_t*>(token.get_hidden_ptr()));
                        for (int vec = lane_idx; vec < kHiddenVec; vec += 32) {
                            const int4_t val = src[vec];
                            visa::st_combine(dst + vec, kApplyWeights ? scale_bf16x8(val, row_w) : val);
                        }
                        if (topk_weights != nullptr and lane_idx == slot) {
                            const auto weights = get_dst_ptr(reinterpret_cast<int*>(token.get_topk_weights_ptr()));
                            visa::st_combine(weights + slot, sycl::bit_cast<int>(topk_weights[row]));
                        }
                    }
                    return;
                }
                if (sycl::popcount(reduce_valid_mask) == 1) {
                    const auto token_idx_in_tensor = warp::exchange(stored_topk_slot_idx, warp::get_master_lane_idx(reduce_valid_mask));
                    const float row_w = kApplyWeights ? topk_weights[token_idx_in_tensor] : 1.0f;
                    const auto src_hidden_ptr = x_int4 + static_cast<int64_t>(token_idx_in_tensor) * kHiddenVec;
#pragma unroll 4
                    for (int k = 0; k < math::constexpr_ceil_div(kHiddenVec, 32); ++k) {
                        const auto idx = k * 32 + lane_idx;
                        if (idx < kHiddenVec) {
                            const int4_t val = src_hidden_ptr[idx];
                            visa::st_combine(dst_hidden_ptr + idx, kApplyWeights ? scale_bf16x8(val, row_w) : val);
                        }
                    }
                } else {
                    int topk_slot_idx[kNumTopk];
                    compute_topk_slots(
                        topk_slot_idx, reduce_valid_mask, [=](const int& idx) { return warp::exchange(stored_topk_slot_idx, idx); });
                    if constexpr (kApplyWeights) {
                        float slot_weights[kNumTopk];
#pragma unroll
                        for (int k = 0; k < kNumTopk; ++k)
                            slot_weights[k] = topk_slot_idx[k] >= 0 ? topk_weights[topk_slot_idx[k]] : 0.0f;
                        combine_reduce_weighted<kHiddenVec, 4>(
                            lane_idx,
                            topk_slot_idx,
                            slot_weights,
                            [=](const int& slot_idx, const int& vec_idx) {
                                return x_int4[static_cast<int64_t>(slot_idx) * kHiddenVec + vec_idx];
                            },
                            [=](const int& vec_idx, const int4_t& value) { visa::st_combine(dst_hidden_ptr + vec_idx, value); });
                    } else {
                        combine_reduce<kHiddenVec, 4>(
                            lane_idx,
                            topk_slot_idx,
                            [=](const int& slot_idx, const int& vec_idx) {
                                return x_int4[static_cast<int64_t>(slot_idx) * kHiddenVec + vec_idx];
                            },
                            [=](const int& vec_idx, const int4_t& value) { visa::st_combine(dst_hidden_ptr + vec_idx, value); });
                    }
                }

                constexpr bool kPackWeights64 =
                    (EP_V2_PACK_META64 != 0) and (not kForward) and kUseExpandedLayout and kAllowMultipleReduction and (kNumTopk <= 16);
                if constexpr (kPackWeights64) {
                    if (topk_weights != nullptr and lane_idx < 16) {
                        const float value = (lane_idx < kNumTopk and stored_topk_slot_idx >= 0) ? topk_weights[stored_topk_slot_idx] : 0.0f;
                        const auto dst_weights_ptr = get_dst_ptr(master_token_buffer.get_metadata_ptr());
                        visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                    }
                } else {
                    if (topk_weights != nullptr and lane_idx < kNumTopk) {
                        const float value = stored_topk_slot_idx >= 0 ? topk_weights[stored_topk_slot_idx] : 0.0f;
                        const auto dst_weights_ptr = get_dst_ptr(reinterpret_cast<int*>(master_token_buffer.get_topk_weights_ptr()));
                        visa::st_combine(dst_weights_ptr + lane_idx, sycl::bit_cast<int>(value));
                    }
                }

                if (is_remote) {
                    if (lane_idx == num_pending)
                        pending_flag_ptr = get_dst_ptr(forward_flags + (rank_idx % kNumNumaRanks) * kNumMaxTokensPerRank + src_token_idx);
                    if (++num_pending == kFlagBatch)
                        flush_flags();
                } else if constexpr (kDirectFlush > 0) {
                    if (dst_rank_idx != rank_idx and ++num_direct_unflushed == kDirectFlush) {
                        visa::fence_release_sys();
                        num_direct_unflushed = 0;
                    }
                }
            };

            if constexpr (kWavefront) {
                const int numa_base = (rank_idx / kNumNumaRanks) * kNumNumaRanks;
                const int local_idx = rank_idx % kNumNumaRanks;
                const auto get_seg_start = [&](const int& r) { return r == 0 ? 0 : psum_num_recv_tokens_per_scaleup_rank[r - 1]; };
                const auto get_seg_end = [&](const int& r) { return psum_num_recv_tokens_per_scaleup_rank[r]; };
                constexpr int kTotalWarps = kNumSMs * kNumWarps;
                constexpr int kNumStagePeers = kNumNumaRanks - 1;
                const int wid = warp_idx * kNumSMs + sm_idx;

                const auto run_staging_stream = [&](const int& p_idx, const int& sub_wid, const int& sub_wtotal) {
                    const int* stg_lut = workspace_layout.get_combine_staging_lookup_ptr(p_idx);
                    for (int tok = sub_wid; tok < kNumMaxTokensPerRank; tok += sub_wtotal) {
                        const int meta_i = stg_lut[tok] - 1;
                        if (meta_i >= 0)
                            process_meta_token(meta_i);
                    }
                    flush_flags();
                };

                if constexpr (kTotalWarps >= 8) {
                    // 4:3:1 per-SM balanced assignment (4 staging, 3 peer direct, 1 self HBM)
                    const int cw_id = sm_idx * kNumWarps + warp_idx;
                    const int slot8 = cw_id & 7;
                    const int group8 = cw_id >> 3;
                    const int num_groups8 = (kTotalWarps - slot8 + 7) >> 3;
                    constexpr int kStgPer8 = 4;
                    constexpr int kRem8 = kTotalWarps & 7;
                    constexpr int kTotalStg = (kTotalWarps >> 3) * kStgPer8 + (kRem8 < kStgPer8 ? kRem8 : kStgPer8);
                    if (slot8 < kStgPer8) {
                        const int stg_seq = group8 * kStgPer8 + slot8;
                        const int p_idx = stg_seq % kNumStagePeers;
                        const int sub_wid = stg_seq / kNumStagePeers;
                        const int sub_wtotal = (kTotalStg - p_idx + kNumStagePeers - 1) / kNumStagePeers;
                        run_staging_stream(p_idx, sub_wid, sub_wtotal);
                    } else {
                        const int d_idx = slot8 - kStgPer8;
                        const int dst_rank = numa_base + ((local_idx + 1 + d_idx) % kNumNumaRanks);
                        const int a_start = get_seg_start(dst_rank), a_end = get_seg_end(dst_rank);
                        const int a_per = math::ceil_div(a_end - a_start, num_groups8);
                        const int as = a_start + group8 * a_per;
                        const int ae = sycl::min(as + a_per, a_end);
                        for (int i = as; i < ae; ++i)
                            process_meta_token(i);
                    }
                } else {
                    constexpr int kNumActiveSegs = kNumStagePeers + kNumNumaRanks;
                    const int seg_slot = wid % kNumActiveSegs;
                    const int sub_wid = wid / kNumActiveSegs;
                    const int sub_wtotal = (kTotalWarps - seg_slot + kNumActiveSegs - 1) / kNumActiveSegs;
                    if (seg_slot < kNumStagePeers) {
                        run_staging_stream(seg_slot, sub_wid, sub_wtotal);
                    } else {
                        const int d_idx = seg_slot - kNumStagePeers;
                        const int dst_rank = numa_base + ((local_idx + 1 + d_idx) % kNumNumaRanks);
                        const int a_start = get_seg_start(dst_rank), a_end = get_seg_end(dst_rank);
                        const int a_per = math::ceil_div(a_end - a_start, sub_wtotal);
                        const int as = a_start + sub_wid * a_per;
                        const int ae = sycl::min(as + a_per, a_end);
                        for (int i = as; i < ae; ++i)
                            process_meta_token(i);
                    }
                }
            } else {
                const int num_tokens_per_warp = math::ceil_div(num_reduced_tokens, kNumSMs * kNumWarps);
                const int token_start_idx = num_tokens_per_warp * global_warp_idx;
                const int token_end_idx = sycl::min(token_start_idx + num_tokens_per_warp, num_reduced_tokens);
                for (int i = token_start_idx; i < token_end_idx; ++i)
                    process_meta_token(i);
                flush_flags();
            }
        } else if constexpr (kForward) {
            const int forwarder_idx = (raw_warp_idx - kNumWarps) * kNumSMs + sm_idx;
            forward_partials(forwarder_idx,
                             lane_idx,
                             epoch,
                             forward_flags,
                             self_meta_idx,
                             workspace_layout.get_combine_fwd_lookup_ptr(),
                             recv_buffer,
                             staging_buffer);
        }

        // Final barrier to ensure data arrival (`kSyncAtStart = true` ensures all lookups finished before clearing)
        comm::gpu_barrier<kIsScaleupPCIe,
                          1,
                          kNumRanks,
                          kNumSMs,
                          kNumThreads,
                          kNumQPs,
                          kNumTimeoutCycles,
                          comm::kCombineTag1,
                          true,
                          true,
                          false>(handle, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

        if constexpr (kWavefront) {
            const int linear_tid = sm_idx * kNumThreads + thread_idx;
            const int total_threads = kNumSMs * kNumThreads;
            int* fwd_lut = workspace_layout.get_combine_fwd_lookup_ptr();
            for (int t = linear_tid; t < kNumMaxTokensPerRank; t += total_threads) {
#pragma unroll
                for (int p = 0; p < kNumNumaRanks - 1; ++p)
                    workspace_layout.get_combine_staging_lookup_ptr(p)[t] = 0;
                fwd_lut[t] = 0;
            }
        }

        // Next call's flag epoch (every rank runs every combine, so epochs agree)
        if (kForward and sm_idx == 0 and thread_idx == 0)
            atomic::st_relaxed(workspace_layout.get_combine_forward_epoch_ptr(), epoch);
    }
};

}  // namespace deep_symm::ep_v2::ep
