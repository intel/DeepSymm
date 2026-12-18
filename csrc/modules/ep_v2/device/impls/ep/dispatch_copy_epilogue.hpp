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

namespace deep_symm::ep_v2::ep {

#ifndef EP_V2_PACK_META64
#define EP_V2_PACK_META64 0
#endif
#ifndef EP_V2_SKIP_SELF_DISPATCH
#define EP_V2_SKIP_SELF_DISPATCH 0
#endif
#ifndef EP_V2_EPI_BYPASS_L2_STORE
#define EP_V2_EPI_BYPASS_L2_STORE 0
#endif
#ifndef EP_V2_EPI_TILE_VECS
#define EP_V2_EPI_TILE_VECS 8
#endif

// Differences from upstream (Xe has no mbarrier / PDL):
//   - Tokens are read from the receive buffer with uncached vector loads (peers' PCIe writes are not coherent
//     with local caches) and written into the output tensors with plain stores, without shared memory staging
//   - Launched after the dispatch kernel in stream order, instead of PDL

template <bool kDoExpand,
          bool kCachedMode,
          bool kDoZeroPadding,
          bool kForward,
          // NOTES: this channel concept only applies for scale-out ranks
          int kNumSMs,
          int kNumChannels,
          int kNumWarps,
          int kNumScaleoutRanks,
          int kNumScaleupRanks,
          int kNumHiddenBytes,
          int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          int kExpertAlignment,
          int kNumRanks = kNumScaleoutRanks * kNumScaleupRanks,
          int kNumThreads = kNumWarps * 32,
          int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels),
          bool kDoCreateLinkedList = (kNumScaleoutRanks > 1 and not kCachedMode)>
struct dispatch_copy_epilogue_impl {
    EP_STATIC_ASSERT(kNumScaleoutRanks == 1 and not kDoCreateLinkedList, "Hybrid dispatch epilogue is not supported yet");

    void* buffer;
    void* workspace;
    int* psum_num_recv_tokens_per_scaleup_rank;
    int* psum_num_recv_tokens_per_expert;
    void* recv_x;
    sf_pack_t* recv_sf;
    topk_idx_t* recv_topk_idx;
    float* recv_topk_weights;
    int* recv_src_metadata;
    int* channel_linked_list;
    int* num_unaligned_recv_tokens_per_expert;
    int num_recv_tokens;
    int scaleout_rank_idx, scaleup_rank_idx;
    void* src_x;
    sf_pack_t* src_sf;
    topk_idx_t* src_topk_idx;
    float* src_topk_weights;
    int sf_token_stride;
    int sf_hidden_stride;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> item) const {
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4_t) == 0, "Unaligned hidden bytes");
        EP_STATIC_ASSERT(sizeof(sf_pack_t) == sizeof(int), "Unaligned SF element type");
        constexpr int kNumHiddenInt4s = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));

        // Utils
        const auto sm_idx = static_cast<int>(item.get_group(0));
        const auto warp_idx = warp::get_warp_idx(), lane_idx = warp::get_lane_idx();
        const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;

        // For top-k index transformations
        constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
        const auto rank_idx = scaleout_rank_idx * kNumScaleupRanks + scaleup_rank_idx;
        const auto expert_start_idx = kNumExpertsPerRank * rank_idx, expert_end_idx = kNumExpertsPerRank * (rank_idx + 1);

        // Buffer layouts
        const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
        const auto scaleup_buffer = layout::BufferLayout(token_layout, kNumScaleupRanks, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer);
        const auto staging_buffer =
            layout::BufferLayout(token_layout, kNumScaleupRanks + 1, kNumScaleoutRanks * kNumMaxTokensPerRank, buffer)
                .get_rank_buffer(kNumScaleupRanks);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, kNumScaleoutRanks, kNumScaleupRanks, kNumExperts);
        const int* partner_staged_slots = workspace_layout.get_dispatch_partner_staged_slot_ptr();
        const int partner_rank_idx = kNumScaleupRanks >= 4 ? (rank_idx ^ (kNumScaleupRanks / 2)) : -1;
        const auto recv_x_int4 = static_cast<int4_t*>(recv_x);

        // For no CPU sync case, the number of received tokens should be read from the GPU tensor
        auto num_recv_tokens = this->num_recv_tokens;
        if (num_recv_tokens == kNumMaxTokensPerRank * kNumRanks)
            num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[kNumScaleupRanks - 1];

        // Drop stale cache lines of the receive buffer before reading peers' writes
        visa::fence_acquire_sys();

        // Current rank indices should be maintained
        int current_rank_idx = -1, stored_psum_num_recv_tokens = 0;
        int current_rank_start = 0, current_rank_end = 0;
        for (int i = global_warp_idx; i < num_recv_tokens; i += kNumWarps * kNumSMs) {
            // Calculate token index in the buffer
            while (i >= current_rank_end) {
                current_rank_idx += 1;
                EP_DEVICE_ASSERT(current_rank_idx < kNumScaleupRanks);
                const auto stored_lane_idx = current_rank_idx % 32;
                if (stored_lane_idx == 0 and current_rank_idx + lane_idx < kNumScaleupRanks)
                    stored_psum_num_recv_tokens = psum_num_recv_tokens_per_scaleup_rank[current_rank_idx + lane_idx];
                current_rank_start = current_rank_end;
                current_rank_end = warp::exchange(stored_psum_num_recv_tokens, stored_lane_idx);
            }
            const int rank_slot = i - current_rank_start;
            const auto buffer_token = (kForward and current_rank_idx == partner_rank_idx)
                ? staging_buffer.get_token_buffer(partner_staged_slots[rank_slot])
                : scaleup_buffer.get_rank_buffer(current_rank_idx).get_token_buffer(rank_slot);
            constexpr bool kSkipSelf = (EP_V2_SKIP_SELF_DISPATCH != 0) and (not kCachedMode);
            constexpr bool kPackMeta64 = (EP_V2_PACK_META64 != 0) and (math::constexpr_ceil_div(kNumTopk, 2) + kNumTopk + 1 <= 16);
            constexpr int kPackedIdxWords = math::constexpr_ceil_div(kNumTopk, 2);
            const bool is_self_bypass = kSkipSelf and (current_rank_idx == rank_idx) and (src_x != nullptr);
            int self_global_idx = -1, self_local_idx = -1;
            if (is_self_bypass) {
                self_global_idx = visa::ld_recv(buffer_token.get_src_token_global_idx_ptr());
                self_local_idx = self_global_idx % kNumMaxTokensPerRank;
            }

            // Load target expert indices (or single 64B packed metadata line)
            int dst_expert_idx = -1;
            int packed_meta_word = 0;
            if (is_self_bypass) {
                if (lane_idx < kNumTopk)
                    dst_expert_idx = static_cast<int>(src_topk_idx[self_local_idx * kNumTopk + lane_idx]);
            } else if constexpr (kPackMeta64) {
                if (lane_idx < 16)
                    packed_meta_word = visa::ld_recv(buffer_token.get_metadata_ptr() + lane_idx);
                const int packed_exp = warp::exchange(packed_meta_word, lane_idx < kNumTopk ? (lane_idx >> 1) : 0);
                if (lane_idx < kNumTopk)
                    dst_expert_idx = static_cast<int>(static_cast<int16_t>((lane_idx & 1) ? (static_cast<uint32_t>(packed_exp) >> 16)
                                                                                          : (static_cast<uint32_t>(packed_exp) & 0xffffu)));
            } else {
                if (lane_idx < kNumTopk)
                    dst_expert_idx = visa::ld_recv(buffer_token.get_topk_idx_ptr() + lane_idx);
            }

            // Validate target expert indices and store for non-expand mode
            const auto in_range = expert_start_idx <= dst_expert_idx and dst_expert_idx < expert_end_idx;
            const auto master_src_topk_idx = warp::get_master_lane_idx(warp::gather(in_range));
            dst_expert_idx = in_range ? dst_expert_idx - expert_start_idx : -1;
            const auto is_unique = warp::deduplicate(dst_expert_idx, lane_idx);
            EP_DEVICE_ASSERT(is_unique or dst_expert_idx == -1);
            if (not kDoExpand and lane_idx < kNumTopk)
                recv_topk_idx[i * kNumTopk + lane_idx] = static_cast<topk_idx_t>(dst_expert_idx);

            // Calculate target indices in the tensor
            constexpr int kMetadataStride = 2 + kNumTopk;
            int dst_tensor_idx = -1;
            if (not kDoExpand and warp::elect_one_sync()) {
                dst_tensor_idx = i;
            } else if (kDoExpand and kCachedMode and lane_idx < kNumTopk) {
                // Cached expand mode: read pre-computed dst_tensor_idx from metadata
                dst_tensor_idx = recv_src_metadata[i * kMetadataStride + 2 + lane_idx];
            } else if (kDoExpand and not kCachedMode and dst_expert_idx >= 0) {
                dst_tensor_idx = atomic::add(psum_num_recv_tokens_per_expert + dst_expert_idx, 1);
            }

            // Broadcast all target indices (only lane 0 is valid for non-expand mode)
            int dst_tensor_indices[kNumTopk];
#pragma unroll
            for (int j = 0; j < kNumTopk; ++j)
                dst_tensor_indices[j] = warp::exchange(dst_tensor_idx, j);

            // Copy data
            constexpr bool kBypassL2Store = EP_V2_EPI_BYPASS_L2_STORE != 0;
            constexpr int kTileVecs = EP_V2_EPI_TILE_VECS;
            constexpr int kNumVecSteps = math::constexpr_ceil_div(kNumHiddenInt4s, 32);
            if constexpr (kTileVecs <= 0) {
                if (is_self_bypass) {
                    const auto src_hidden_ptr = static_cast<const int4_t*>(src_x) + static_cast<int64_t>(self_local_idx) * kNumHiddenInt4s;
#pragma unroll 4
                    for (int k = 0; k < kNumVecSteps; ++k) {
                        const auto idx = k * 32 + lane_idx;
                        if (idx < kNumHiddenInt4s) {
                            const auto value = src_hidden_ptr[idx];
#pragma unroll
                            for (int j = 0; j < kNumTopk; ++j)
                                if (dst_tensor_indices[j] >= 0)
                                    visa::st_epilogue<kBypassL2Store>(
                                        recv_x_int4 + static_cast<int64_t>(dst_tensor_indices[j]) * kNumHiddenInt4s + idx, value);
                        }
                    }
                } else {
                    const auto src_hidden_ptr = static_cast<const int4_t*>(buffer_token.get_hidden_ptr());
#pragma unroll 4
                    for (int k = 0; k < kNumVecSteps; ++k) {
                        const auto idx = k * 32 + lane_idx;
                        if (idx < kNumHiddenInt4s) {
                            const auto value = visa::ld_recv(src_hidden_ptr + idx);
#pragma unroll
                            for (int j = 0; j < kNumTopk; ++j)
                                if (dst_tensor_indices[j] >= 0)
                                    visa::st_epilogue<kBypassL2Store>(
                                        recv_x_int4 + static_cast<int64_t>(dst_tensor_indices[j]) * kNumHiddenInt4s + idx, value);
                        }
                    }
                }
            } else {
                // Register-tiled ILP/MLP copy: batch `kTileVecs` SIMD32 vector loads (kTileVecs * 512 B) into GRF,
                // then burst contiguous stores per active destination expert (expert-outer, tile-inner).
                int active_dsts[kDoExpand ? kNumTopk : 1];
                int num_active = 0;
                if constexpr (kDoExpand) {
#pragma unroll
                    for (int j = 0; j < kNumTopk; ++j) {
                        if (dst_tensor_indices[j] >= 0)
                            active_dsts[num_active++] = dst_tensor_indices[j];
                    }
                } else {
                    active_dsts[0] = dst_tensor_indices[0];
                    num_active = dst_tensor_indices[0] >= 0 ? 1 : 0;
                }

                auto copy_tiled = [&](auto load_fn) {
                    constexpr int kFullTiles = kNumVecSteps / kTileVecs;
                    constexpr int kRemSteps = kNumVecSteps % kTileVecs;
                    if constexpr (kFullTiles > 0) {
                        for (int t = 0; t < kFullTiles; ++t) {
                            const int base_k = t * kTileVecs;
                            int4_t vals[kTileVecs];
#pragma unroll
                            for (int u = 0; u < kTileVecs; ++u) {
                                const int idx = (base_k + u) * 32 + lane_idx;
                                if (idx < kNumHiddenInt4s)
                                    vals[u] = load_fn(idx);
                            }
                            if constexpr (not kDoExpand) {
                                if (num_active > 0) {
                                    int4_t* dst_base = recv_x_int4 + static_cast<int64_t>(active_dsts[0]) * kNumHiddenInt4s;
#pragma unroll
                                    for (int u = 0; u < kTileVecs; ++u) {
                                        const int idx = (base_k + u) * 32 + lane_idx;
                                        if (idx < kNumHiddenInt4s)
                                            visa::st_epilogue<kBypassL2Store>(dst_base + idx, vals[u]);
                                    }
                                }
                            } else {
                                for (int a = 0; a < num_active; ++a) {
                                    int4_t* dst_base = recv_x_int4 + static_cast<int64_t>(active_dsts[a]) * kNumHiddenInt4s;
#pragma unroll
                                    for (int u = 0; u < kTileVecs; ++u) {
                                        const int idx = (base_k + u) * 32 + lane_idx;
                                        if (idx < kNumHiddenInt4s)
                                            visa::st_epilogue<kBypassL2Store>(dst_base + idx, vals[u]);
                                    }
                                }
                            }
                        }
                    }
                    if constexpr (kRemSteps > 0) {
                        constexpr int kTailBase = kFullTiles * kTileVecs;
                        int4_t vals[kRemSteps];
#pragma unroll
                        for (int u = 0; u < kRemSteps; ++u) {
                            const int idx = (kTailBase + u) * 32 + lane_idx;
                            if (idx < kNumHiddenInt4s)
                                vals[u] = load_fn(idx);
                        }
                        if constexpr (not kDoExpand) {
                            if (num_active > 0) {
                                int4_t* dst_base = recv_x_int4 + static_cast<int64_t>(active_dsts[0]) * kNumHiddenInt4s;
#pragma unroll
                                for (int u = 0; u < kRemSteps; ++u) {
                                    const int idx = (kTailBase + u) * 32 + lane_idx;
                                    if (idx < kNumHiddenInt4s)
                                        visa::st_epilogue<kBypassL2Store>(dst_base + idx, vals[u]);
                                }
                            }
                        } else {
                            for (int a = 0; a < num_active; ++a) {
                                int4_t* dst_base = recv_x_int4 + static_cast<int64_t>(active_dsts[a]) * kNumHiddenInt4s;
#pragma unroll
                                for (int u = 0; u < kRemSteps; ++u) {
                                    const int idx = (kTailBase + u) * 32 + lane_idx;
                                    if (idx < kNumHiddenInt4s)
                                        visa::st_epilogue<kBypassL2Store>(dst_base + idx, vals[u]);
                                }
                            }
                        }
                    }
                };

                if (is_self_bypass) {
                    const auto src_hidden_ptr = static_cast<const int4_t*>(src_x) + static_cast<int64_t>(self_local_idx) * kNumHiddenInt4s;
                    copy_tiled([&](int idx) { return src_hidden_ptr[idx]; });
                } else {
                    const auto src_hidden_ptr = static_cast<const int4_t*>(buffer_token.get_hidden_ptr());
                    copy_tiled([&](int idx) { return visa::ld_recv(src_hidden_ptr + idx); });
                }
            }

            // Copy SF
            if constexpr (kNumSFPacks > 0) {
                if (is_self_bypass) {
                    const auto src_sf_ptr = reinterpret_cast<const int*>(src_sf) + static_cast<int64_t>(self_local_idx) * sf_token_stride;
                    for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                        const auto value = src_sf_ptr[k * sf_hidden_stride];
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (dst_tensor_indices[j] >= 0) {
                                reinterpret_cast<int*>(recv_sf)[static_cast<int64_t>(dst_tensor_indices[j]) * kNumSFPacks + k] = value;
                            }
                    }
                } else {
                    const auto src_sf_ptr = reinterpret_cast<const int*>(buffer_token.get_sf_ptr());
                    for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                        const auto value = visa::ld_recv(src_sf_ptr + k);
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (dst_tensor_indices[j] >= 0) {
                                reinterpret_cast<int*>(recv_sf)[static_cast<int64_t>(dst_tensor_indices[j]) * kNumSFPacks + k] = value;
                            }
                    }
                }
            }

            // Store the top-k weights
            if (recv_topk_weights != nullptr) {
                float weight = 0;
                if (is_self_bypass) {
                    if (lane_idx < kNumTopk)
                        weight = src_topk_weights[self_local_idx * kNumTopk + lane_idx];
                } else if constexpr (kPackMeta64) {
                    const int w_bits = warp::exchange(packed_meta_word, lane_idx < kNumTopk ? (kPackedIdxWords + lane_idx) : 0);
                    if (lane_idx < kNumTopk)
                        weight = sycl::bit_cast<float>(w_bits);
                } else {
                    if (lane_idx < kNumTopk)
                        weight = sycl::bit_cast<float>(
                            visa::ld_recv(reinterpret_cast<const int*>(buffer_token.get_topk_weights_ptr()) + lane_idx));
                }
                if (kDoExpand and dst_tensor_idx >= 0) {
                    recv_topk_weights[dst_tensor_idx] = weight;
                } else if (not kDoExpand and lane_idx < kNumTopk) {
                    // For backward, weights are optional
                    recv_topk_weights[i * kNumTopk + lane_idx] = weight;
                }
            }

            // Write source token index (skip in cached mode as metadata is reused)
            // And the source scaleup peer rank index and master top-k lane index
            if constexpr (not kCachedMode) {
                const int packed_global_idx =
                    (kPackMeta64 and not is_self_bypass) ? warp::exchange(packed_meta_word, kPackedIdxWords + kNumTopk) : 0;
                if (warp::elect_one_sync()) {
                    recv_src_metadata[i * kMetadataStride + 0] = is_self_bypass
                        ? self_global_idx
                        : (kPackMeta64 ? packed_global_idx : visa::ld_recv(buffer_token.get_src_token_global_idx_ptr()));
                    recv_src_metadata[i * kMetadataStride + 1] = current_rank_idx * kNumTopk + master_src_topk_idx;
                }
            }

            // Write reduction source indices
            if (kDoExpand and lane_idx < kNumTopk)
                recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = dst_tensor_idx;
        }

        // Zero padding: clear the alignment gaps between experts in the expanded output
        if constexpr (kDoZeroPadding and kDoExpand) {
            // Read all expert unaligned counts in parallel
            constexpr int kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
            int num_experts_per_lane[kNumExpertsPerLane];
#pragma unroll
            for (int i = 0; i < kNumExpertsPerLane; ++i) {
                const int expert_idx = i * 32 + lane_idx;
                num_experts_per_lane[i] = expert_idx < kNumExpertsPerRank ? num_unaligned_recv_tokens_per_expert[expert_idx] : 0;
            }

            // Single while loop over all padding tokens
            int wave_idx = 0, wave_pad_psum = 0, wave_tensor_psum = 0, pad_idx = global_warp_idx;
            while (true) {
                // Jump into the right position
                int dst_tensor_idx = -1;
                while (wave_idx < kNumExpertsPerLane) {
                    // Assign current wave expert token count
                    int wave_num_experts_per_lane = 0;
#pragma unroll
                    for (int i = 0; i < kNumExpertsPerLane; ++i)
                        wave_num_experts_per_lane = i == wave_idx ? num_experts_per_lane[i] : wave_num_experts_per_lane;
                    int wave_num_pads_per_lane = 0;
                    if (wave_idx * 32 + lane_idx < kNumExpertsPerRank) {
                        wave_num_pads_per_lane = kExpertAlignment - (wave_num_experts_per_lane % kExpertAlignment);
                        wave_num_pads_per_lane = wave_num_pads_per_lane == kExpertAlignment ? 0 : wave_num_pads_per_lane;
                    }
                    const int wave_num_pads = warp::reduce_add(wave_num_pads_per_lane);

                    // Check whether hit the current wave
                    if (pad_idx < wave_pad_psum + wave_num_pads) {
                        const int local_pad_idx = pad_idx - wave_pad_psum;
                        const int pad_psum = warp::warp_inclusive_sum(wave_num_pads_per_lane, lane_idx);
                        const int owner_lane_idx = warp::get_first_lane_idx(warp::gather(pad_psum > local_pad_idx));
                        dst_tensor_idx = wave_tensor_psum +
                            warp::exchange(warp::warp_exclusive_sum(wave_num_experts_per_lane + wave_num_pads_per_lane, lane_idx) +
                                               wave_num_experts_per_lane + local_pad_idx - (pad_psum - wave_num_pads_per_lane),
                                           owner_lane_idx);
                        break;
                    }

                    // Move to the next wave
                    wave_idx++;
                    wave_pad_psum += wave_num_pads;
                    wave_tensor_psum += warp::reduce_add(wave_num_experts_per_lane + wave_num_pads_per_lane);
                }
                if (wave_idx >= kNumExpertsPerLane)
                    break;

                // Zero data
                constexpr int4_t kZero = {0, 0, 0, 0};
                constexpr bool kBypassL2Store = EP_V2_EPI_BYPASS_L2_STORE != 0;
                for (int k = lane_idx; k < kNumHiddenInt4s; k += 32)
                    visa::st_epilogue<kBypassL2Store>(recv_x_int4 + static_cast<int64_t>(dst_tensor_idx) * kNumHiddenInt4s + k, kZero);

                // Zero weights
                if (recv_topk_weights != nullptr and warp::elect_one_sync())
                    recv_topk_weights[dst_tensor_idx] = 0.0f;

                // Zero SF
                if constexpr (kNumSFPacks > 0) {
                    const auto gmem_dst = reinterpret_cast<int*>(recv_sf) + static_cast<int64_t>(dst_tensor_idx) * kNumSFPacks;
                    for (int k = lane_idx; k < kNumSFPacks; k += 32)
                        gmem_dst[k] = 0;
                }

                // Try to fill the next one
                pad_idx += kNumSMs * kNumWarps;
            }
        }
    }
};

}  // namespace deep_symm::ep_v2::ep
