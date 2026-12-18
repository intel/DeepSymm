#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/comm/barrier.hpp>
#include <ep_v2/device/common/atomic.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>
#include <ep_v2/device/common/visa.hpp>
#include <ep_v2/device/common/warp.hpp>
#include <ep_v2/device/layout/ep/direct_ll.hpp>
#include <ep_v2/device/layout/ep/workspace.hpp>

#ifndef EP_DIRECT_LL_COMBINE_UNCACHED_REMOTE
// Auto-select uncached P2P stores (`uc.uc` + `lsc_fence.ugm.none.sysrel`) when max remote payload <= 120 KB
// (eliminates `evict.sysrel` latency on small tokens), and write-back (`wb.wb` + `evict.sysrel`) for larger payloads
// to saturate PCIe link bandwidth. Override to 0 or 1 explicitly if needed.
#define EP_DIRECT_LL_COMBINE_UNCACHED_REMOTE -1
#endif

namespace deep_symm::ep_v2::ep {

// Fused Single-Kernel Expanded Direct-Write Low-Latency (DW-LL) Combine:
//   - 100% aligned with EP v2's `combine(..., handle=expanded_handle, topk_weights=expanded_weights, bias=bias)`
//   - Input `x`           : `[num_expanded_tokens, hidden]` BF16 expert outputs
//   - Input `topk_weights`: optional 1D `[num_expanded_tokens]` float32 (when `kHasTopkWeights == true`)
//   - Input `src_metadata`: `[num_recv_tokens, num_topk + 2]` int32 from `EPHandle`
//   - Input `psum_rank`   : `[num_ranks]` int32 inclusive prefix sum from `EPHandle`
//   - Input `topk_idx`    : `[num_tokens, num_topk]` original routing indices of this rank
//   - Output `combined_x` : `[num_tokens, hidden]` BF16, bit-exact with EP v2 `allow_multiple_reduction=True`
//   - Output `combined_w` : optional `[num_tokens, num_topk]` float32 (when `kHasTopkWeights == true`)
//   - 0 prologue barrier, 0 self-copy, 0 `sync_grid()`, 0 separate `combine_reduce_epilogue` kernel
//   - Overlaps local self-expert reduction + bias pre-load with PCIe signal RTT, then reduces in exact deduplicated order
template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kHidden,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          bool kHasTopkWeights,
          bool kApplyWeights,
          int64_t kNumTimeoutCycles>
struct direct_ll_combine_expanded_impl {
    EP_STATIC_ASSERT(not kApplyWeights or kHasTopkWeights, "apply_weights requires topk_weights");
    const void* x;
    const float* topk_weights;
    const int* src_metadata;
    const int* psum_num_recv_tokens_per_scaleup_rank;
    const topk_idx_t* topk_idx;
    const void* bias_0;
    const void* bias_1;
    void* combined_x;
    float* combined_topk_weights;
    int num_tokens;
    int meta_token_stride;
    comm::SymmHandle handle;
    void* combine_buffer;
    void* workspace;
    int rank_idx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> item) const {
        EP_STATIC_ASSERT(kNumRanks <= 32, "Too many ranks");
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        EP_STATIC_ASSERT(kNumMaxTokensPerRank <= layout::EPSignals::kDirectLLExpMaxTokens,
                         "DW-LL expanded combine supports num_max_tokens_per_rank <= 1024");
        EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

        constexpr int kNumHiddenBytes = kHidden * static_cast<int>(sizeof(uint16_t));
        EP_STATIC_ASSERT(kNumHiddenBytes % static_cast<int>(sizeof(int4_t)) == 0, "Unaligned hidden bytes");
        constexpr int kHiddenVec = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));
        constexpr int kNumHiddenBlocks = math::constexpr_ceil_div(kHiddenVec, 32);
        constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
        constexpr int kTotalWarps = kNumSMs * kNumWarps;
        constexpr int kMetadataStride = 2 + kNumTopk;
        constexpr int kSendBatch = 8;
        constexpr int kSendRedBatch = 4;
        constexpr int kRedBatch = 4;

        // Send phase mapping: flatten all remote `(dst_rank, token_idx)` items across warps
        constexpr int kMaxRemoteItems = (kNumRanks > 1) ? ((kNumRanks - 1) * kNumMaxTokensPerRank) : 1;
        constexpr int kSendWarpsPerItem = (kTotalWarps > kMaxRemoteItems) ? (kTotalWarps / kMaxRemoteItems) : 1;
        constexpr int kSendItemGroups = kTotalWarps / kSendWarpsPerItem;
        constexpr int kMySendBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSendWarpsPerItem);

        // SLM cooperative expert-parallel pre-accumulate:
        // Enable when `kNumWarps >= 2`, `kNumSMs >= kNumMaxTokensPerRank`, `kSMMyRedBlocks <= 3`,
        // AND expected self experts per rank >= 3 (e.g., EP2 with top-k=10 has ~5 self experts/rank,
        // whereas EP4 with top-k=8 has only ~2 self experts/rank where 1-warp/SM is faster).
        constexpr int kSMsPerToken = (kNumSMs >= kNumMaxTokensPerRank) ? (kNumSMs / kNumMaxTokensPerRank) : 1;
        constexpr int kSMMyRedBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSMsPerToken);
        constexpr bool kUseSLMPreAcc =
            (kNumWarps >= 2) and (kNumSMs >= kNumMaxTokensPerRank) and (kSMMyRedBlocks <= 3) and (kNumTopk >= 3 * kNumRanks);

        constexpr int kRedWarpsPerToken =
            kUseSLMPreAcc ? kSMsPerToken : ((kTotalWarps > kNumMaxTokensPerRank) ? (kTotalWarps / kNumMaxTokensPerRank) : 1);
        constexpr int kRedTokenGroups = kUseSLMPreAcc ? (kNumSMs / kSMsPerToken) : (kTotalWarps / kRedWarpsPerToken);
        constexpr int kMyRedBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kRedWarpsPerToken);
        constexpr bool kRedSingleToken = (kNumMaxTokensPerRank <= kRedTokenGroups);
        constexpr bool kCanPreAcc = kRedSingleToken and (kMyRedBlocks <= 3);

        auto ld_x_i4 = [](const int4_t* ptr) -> int4_t {
            // Use CRI `ca.uc` (L1 cached, L2 uncached) for cold HBM reads to avoid L2 pollution and hit ~1150 GB/s
            return visa::ld_recv(ptr);
        };
        auto st_out_i4 = [](int4_t* ptr, const int4_t& val) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(EP_V2_TARGET_CRI)
            using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
            const vec4_t packed = {val.x, val.y, val.z, val.w};
            asm volatile("lsc_store.ugm.uc.wb (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
            *ptr = val;
#endif
        };

        constexpr bool kUseUncachedRemote = (EP_DIRECT_LL_COMBINE_UNCACHED_REMOTE >= 0)
            ? (EP_DIRECT_LL_COMBINE_UNCACHED_REMOTE != 0)
            : (static_cast<int64_t>(kNumMaxTokensPerRank) * (kNumRanks > 1 ? (kNumRanks - 1) : 0) * kNumHiddenBytes <= 120 * 1024);

        auto st_remote_i4 = [](int4_t* p, const int4_t& v) {
            if constexpr (kUseUncachedRemote)
                visa::st_relaxed_sys(p, v);
            else
                visa::st_combine(p, v);
        };
        auto st_remote_i32 = [](int* p, const int& v) {
            if constexpr (kUseUncachedRemote)
                visa::st_relaxed_sys(p, v);
            else
                visa::st_combine(p, v);
        };

        auto accumulate_bf16x8 = [](float(&dst)[8], const int4_t& val) {
            const uint32_t words[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                dst[l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                dst[l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
            }
        };

        auto accumulate_weighted_bf16x8 = [](float(&dst)[8], const int4_t& val, const float& w) {
            const uint32_t words[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                dst[l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16) * w;
                dst[l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u) * w;
            }
        };

        auto scale_bf16x8 = [](const int4_t& val, const float& w) -> int4_t {
            const uint32_t words[4] = {val.x, val.y, val.z, val.w};
            uint32_t out_words[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float lo_f = sycl::bit_cast<float>(words[l] << 16) * w;
                const float hi_f = sycl::bit_cast<float>(words[l] & 0xffff0000u) * w;
                const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(lo_f));
                const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(hi_f));
                out_words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            return int4_t{out_words[0], out_words[1], out_words[2], out_words[3]};
        };

        auto pack_bf16x8 = [](const float(&src)[8]) -> int4_t {
            uint32_t words[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(src[l * 2 + 0]));
                const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(src[l * 2 + 1]));
                words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            return int4_t{words[0], words[1], words[2], words[3]};
        };

        const int sm_idx = static_cast<int>(item.get_group(0));
        const int warp_idx = warp::get_warp_idx();
        const int lane_idx = warp::get_lane_idx();
        const int global_warp_idx = sm_idx * kNumWarps + warp_idx;

        const auto combine_layout =
            layout::DirectLLCombineLayout(kNumRanks, kNumMaxTokensPerRank, kNumHiddenBytes, combine_buffer, kHasTopkWeights ? kNumTopk : 0);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
        const int epoch = *workspace_layout.get_direct_ll_combine_epoch_ptr() + 1;
        const int buf_idx = epoch & 1;
        const auto* x_int4 = static_cast<const int4_t*>(x);
        auto* combined_x_int4 = static_cast<int4_t*>(combined_x);

        // Cache remote peer symmetric base deltas + per-rank received token prefix sum once per warp
        uint64_t lane_peer_delta = 0;
        int lane_psum_rank = 0;
        if (lane_idx < kNumRanks) {
            lane_psum_rank = psum_num_recv_tokens_per_scaleup_rank[lane_idx];
            if (lane_idx != rank_idx)
                lane_peer_delta = reinterpret_cast<uint64_t>(handle.lsa_peer_base_ptrs[lane_idx]) - handle.lsa_base_ptr;
        }
        const int total_recv = warp::exchange(lane_psum_rank, kNumRanks - 1);
        const int self_start = (rank_idx == 0) ? 0 : warp::exchange(lane_psum_rank, rank_idx - 1);
        const int self_end = warp::exchange(lane_psum_rank, rank_idx);
        const int self_cnt = self_end - self_start;
        const int num_remote_recv = total_recv - self_cnt;

        // Single-SM fast path for EP2 T=1
        constexpr bool kUseEP2T1SingleSM = (kNumRanks == 2) and (kNumMaxTokensPerRank == 1) and (kNumSMs == 1) and (kNumWarps >= 4);
        if constexpr (kUseEP2T1SingleSM) {
            constexpr int kBlocksPerWarp = math::constexpr_ceil_div(kNumHiddenBlocks, kNumWarps);
            constexpr int kRowBurst = 2;
            const int peer_rank = 1 - rank_idx;
            const uint64_t peer_delta = warp::exchange(lane_peer_delta, peer_rank);

            const bool has_remote = (num_remote_recv > 0);
            if (has_remote and warp_idx < kNumHiddenBlocks) {
                const int meta_i = (0 < self_start) ? 0 : self_cnt;
                const int slot = (lane_idx < kNumTopk) ? src_metadata[meta_i * kMetadataStride + 2 + lane_idx] : -1;
                const uint32_t hit_mask = warp::gather(slot >= 0);
                const int num_hits = static_cast<int>(sycl::popcount(hit_mask));
                const uint64_t base_dst_addr = reinterpret_cast<uint64_t>(combine_layout.get_token_x_ptr(buf_idx, rank_idx, 0));
                auto* dst_ptr = reinterpret_cast<int4_t*>(base_dst_addr + peer_delta);

                if (num_hits == 1) {
                    const int row0 = warp::exchange(slot, static_cast<int>(sycl::ctz(hit_mask)));
                    const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                    const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
                    int4_t vals[kBlocksPerWarp];
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            vals[b] = ld_x_i4(src_ptr + idx);
                    }
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            st_remote_i4(dst_ptr + idx, kApplyWeights ? scale_bf16x8(vals[b], w0) : vals[b]);
                    }
                } else if (num_hits > 1) {
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                            float s_acc[8] = {};
                            uint32_t hm = hit_mask;
                            while (hm != 0) {
                                int4_t burst[kRowBurst];
                                float burst_w[kRowBurst];
                                int cnt = 0;
#pragma unroll
                                for (int r = 0; r < kRowBurst; ++r) {
                                    if (hm != 0) {
                                        const int row = warp::exchange(slot, static_cast<int>(sycl::ctz(hm)));
                                        hm &= hm - 1;
                                        burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                        if constexpr (kApplyWeights)
                                            burst_w[r] = topk_weights[row];
                                        ++cnt;
                                    }
                                }
#pragma unroll
                                for (int r = 0; r < kRowBurst; ++r) {
                                    if (r < cnt) {
                                        if constexpr (kApplyWeights)
                                            accumulate_weighted_bf16x8(s_acc, burst[r], burst_w[r]);
                                        else
                                            accumulate_bf16x8(s_acc, burst[r]);
                                    }
                                }
                            }
                            st_remote_i4(dst_ptr + idx, pack_bf16x8(s_acc));
                        }
                    }
                }
                if constexpr (kHasTopkWeights) {
                    if (warp_idx == 0 and lane_idx < kNumTopk) {
                        const float w_val = (slot >= 0) ? topk_weights[slot] : 0.0f;
                        const uint64_t base_w_addr = reinterpret_cast<uint64_t>(combine_layout.get_token_w_ptr(buf_idx, rank_idx, 0));
                        st_remote_i32(reinterpret_cast<int*>(base_w_addr + peer_delta) + lane_idx, sycl::bit_cast<int>(w_val));
                    }
                }
            }

            visa::sync_threads();

            const bool active_out = (num_tokens > 0) and (warp_idx < kNumHiddenBlocks);
            int dst_rank_idx = -1;
            bool has_self = false;
            bool has_peer = false;
            float acc[kBlocksPerWarp][8] = {};
            float self_w = 0.0f;

            auto do_pre_acc = [&]() {
                if (not active_out)
                    return;
                if (lane_idx < kNumTopk) {
                    const int dst_expert = static_cast<int>(topk_idx[lane_idx]);
                    dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                }
                has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);
                has_peer = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == peer_rank);

                if (has_self and self_cnt > 0) {
                    const int self_slot = (lane_idx < kNumTopk) ? src_metadata[self_start * kMetadataStride + 2 + lane_idx] : -1;
                    if constexpr (kHasTopkWeights) {
                        if (warp_idx == 0 and lane_idx < kNumTopk and self_slot >= 0)
                            self_w = topk_weights[self_slot];
                    }
                    const uint32_t self_hits = warp::gather(self_slot >= 0);
                    const int num_self = static_cast<int>(sycl::popcount(self_hits));
                    if (num_self == 1) {
                        const int row0 = warp::exchange(self_slot, static_cast<int>(sycl::ctz(self_hits)));
                        const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                        const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                const int4_t val = ld_x_i4(src_ptr + idx);
                                accumulate_bf16x8(acc[b], kApplyWeights ? scale_bf16x8(val, w0) : val);
                            }
                        }
                    } else if (num_self > 1) {
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                float s_acc[8] = {};
                                uint32_t sm = self_hits;
                                while (sm != 0) {
                                    int4_t burst[kRowBurst];
                                    float burst_w[kRowBurst];
                                    int cnt = 0;
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (sm != 0) {
                                            const int row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                            sm &= sm - 1;
                                            burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                            if constexpr (kApplyWeights)
                                                burst_w[r] = topk_weights[row];
                                            ++cnt;
                                        }
                                    }
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (r < cnt) {
                                            if constexpr (kApplyWeights)
                                                accumulate_weighted_bf16x8(s_acc, burst[r], burst_w[r]);
                                            else
                                                accumulate_bf16x8(s_acc, burst[r]);
                                        }
                                    }
                                }
                                accumulate_bf16x8(acc[b], pack_bf16x8(s_acc));
                            }
                        }
                    }
                }
                if (bias_0 != nullptr) {
                    const auto* b0_ptr = static_cast<const int4_t*>(bias_0);
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            accumulate_bf16x8(acc[b], ld_x_i4(b0_ptr + idx));
                    }
                }
                if (bias_1 != nullptr) {
                    const auto* b1_ptr = static_cast<const int4_t*>(bias_1);
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            accumulate_bf16x8(acc[b], ld_x_i4(b1_ptr + idx));
                    }
                }
            };

            if (warp_idx == 0) {
                if (has_remote) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else
                        visa::fence_release_sys();
                }
                if (lane_idx == 0) {
                    auto* local_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + rank_idx;
                    auto* dst_done_ptr = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_done_ptr) + peer_delta);
                    visa::st_relaxed_sys(dst_done_ptr, epoch);
                }
                do_pre_acc();
                if (lane_idx == 0) {
                    const auto* peer_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + peer_rank;
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                        const int peer_epoch = visa::ld_volatile(peer_done_ptr);
                        return static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0;
                    });
                    atomic::st_relaxed(workspace_layout.get_direct_ll_combine_epoch_ptr(), epoch);
                }
                visa::sync_warp();
                visa::fence_acquire_sys();
            } else {
                do_pre_acc();
            }

            visa::sync_threads();

            if (active_out) {
                if (has_peer) {
                    const auto* peer_ptr = static_cast<const int4_t*>(combine_layout.get_token_x_ptr(buf_idx, peer_rank, 0));
                    int4_t v[kBlocksPerWarp];
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            v[b] = visa::ld_recv(peer_ptr + idx);
                    }
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            accumulate_bf16x8(acc[b], v[b]);
                    }
                }
                auto* out_ptr = static_cast<int4_t*>(combined_x);
#pragma unroll
                for (int b = 0; b < kBlocksPerWarp; ++b) {
                    const int blk = warp_idx + b * kNumWarps;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                        visa::st_epilogue_l2(out_ptr + idx, pack_bf16x8(acc[b]));
                }
                if constexpr (kHasTopkWeights) {
                    if (warp_idx == 0 and lane_idx < kNumTopk) {
                        float w_out = 0.0f;
                        if (dst_rank_idx == rank_idx) {
                            w_out = self_w;
                        } else if (dst_rank_idx == peer_rank) {
                            const auto* peer_w_ptr = reinterpret_cast<const int*>(combine_layout.get_token_w_ptr(buf_idx, peer_rank, 0));
                            w_out = sycl::bit_cast<float>(visa::ld_recv(peer_w_ptr + lane_idx));
                        }
                        combined_topk_weights[lane_idx] = w_out;
                    }
                }
            }
            return;
        }

        // Single-SM fast path for EP3..EP4 T=1
        constexpr bool kUseEP4T1SingleSM =
            (kNumRanks > 2) and (kNumRanks <= 4) and (kNumMaxTokensPerRank == 1) and (kNumSMs == 1) and (kNumWarps >= 4);
        if constexpr (kUseEP4T1SingleSM) {
            constexpr int kBlocksPerWarp = math::constexpr_ceil_div(kNumHiddenBlocks, kNumWarps);
            constexpr int kRowBurst = 2;

            const bool has_remote = (num_remote_recv > 0);
            if (has_remote and warp_idx < kNumHiddenBlocks) {
                for (int r_idx = 0; r_idx < num_remote_recv; ++r_idx) {
                    const int meta_i = (r_idx < self_start) ? r_idx : (r_idx + self_cnt);
                    const int dst_r = src_metadata[meta_i * kMetadataStride + 0] / meta_token_stride;
                    const int slot = (lane_idx < kNumTopk) ? src_metadata[meta_i * kMetadataStride + 2 + lane_idx] : -1;
                    const uint32_t hit_mask = warp::gather(slot >= 0);
                    const int num_hits = static_cast<int>(sycl::popcount(hit_mask));
                    const uint64_t peer_delta = warp::exchange(lane_peer_delta, dst_r);
                    const uint64_t base_dst_addr = reinterpret_cast<uint64_t>(combine_layout.get_token_x_ptr(buf_idx, rank_idx, 0));
                    auto* dst_ptr = reinterpret_cast<int4_t*>(base_dst_addr + peer_delta);

                    if (num_hits == 1) {
                        const int row0 = warp::exchange(slot, static_cast<int>(sycl::ctz(hit_mask)));
                        const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                        const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
                        int4_t vals[kBlocksPerWarp];
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                vals[b] = ld_x_i4(src_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                st_remote_i4(dst_ptr + idx, kApplyWeights ? scale_bf16x8(vals[b], w0) : vals[b]);
                        }
                    } else if (num_hits > 1) {
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                float s_acc[8] = {};
                                uint32_t hm = hit_mask;
                                while (hm != 0) {
                                    int4_t burst[kRowBurst];
                                    float burst_w[kRowBurst];
                                    int cnt = 0;
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (hm != 0) {
                                            const int row = warp::exchange(slot, static_cast<int>(sycl::ctz(hm)));
                                            hm &= hm - 1;
                                            burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                            if constexpr (kApplyWeights)
                                                burst_w[r] = topk_weights[row];
                                            ++cnt;
                                        }
                                    }
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (r < cnt) {
                                            if constexpr (kApplyWeights)
                                                accumulate_weighted_bf16x8(s_acc, burst[r], burst_w[r]);
                                            else
                                                accumulate_bf16x8(s_acc, burst[r]);
                                        }
                                    }
                                }
                                st_remote_i4(dst_ptr + idx, pack_bf16x8(s_acc));
                            }
                        }
                    }
                    if constexpr (kHasTopkWeights) {
                        if (warp_idx == 0 and lane_idx < kNumTopk) {
                            const float w_val = (slot >= 0) ? topk_weights[slot] : 0.0f;
                            const uint64_t base_w_addr = reinterpret_cast<uint64_t>(combine_layout.get_token_w_ptr(buf_idx, rank_idx, 0));
                            st_remote_i32(reinterpret_cast<int*>(base_w_addr + peer_delta) + lane_idx, sycl::bit_cast<int>(w_val));
                        }
                    }
                }
            }

            visa::sync_threads();

            const bool active_out = (num_tokens > 0) and (warp_idx < kNumHiddenBlocks);
            int dst_rank_idx = -1;
            uint32_t dedup_mask = 0;
            float acc[kBlocksPerWarp][8] = {};
            int4_t self_bf16[kBlocksPerWarp] = {};
            float self_w = 0.0f;

            auto do_pre_acc = [&]() {
                if (not active_out)
                    return;
                if (lane_idx < kNumTopk) {
                    const int dst_expert = static_cast<int>(topk_idx[lane_idx]);
                    dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                }
                dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);
                const bool has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);

                if (has_self and self_cnt > 0) {
                    const int self_slot = (lane_idx < kNumTopk) ? src_metadata[self_start * kMetadataStride + 2 + lane_idx] : -1;
                    if constexpr (kHasTopkWeights) {
                        if (warp_idx == 0 and lane_idx < kNumTopk and self_slot >= 0)
                            self_w = topk_weights[self_slot];
                    }
                    const uint32_t self_hits = warp::gather(self_slot >= 0);
                    const int num_self = static_cast<int>(sycl::popcount(self_hits));
                    if (num_self == 1) {
                        const int row0 = warp::exchange(self_slot, static_cast<int>(sycl::ctz(self_hits)));
                        const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                        const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                const int4_t val = ld_x_i4(src_ptr + idx);
                                self_bf16[b] = kApplyWeights ? scale_bf16x8(val, w0) : val;
                            }
                        }
                    } else if (num_self > 1) {
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                float s_acc[8] = {};
                                uint32_t sm = self_hits;
                                while (sm != 0) {
                                    int4_t burst[kRowBurst];
                                    float burst_w[kRowBurst];
                                    int cnt = 0;
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (sm != 0) {
                                            const int row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                            sm &= sm - 1;
                                            burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                            if constexpr (kApplyWeights)
                                                burst_w[r] = topk_weights[row];
                                            ++cnt;
                                        }
                                    }
#pragma unroll
                                    for (int r = 0; r < kRowBurst; ++r) {
                                        if (r < cnt) {
                                            if constexpr (kApplyWeights)
                                                accumulate_weighted_bf16x8(s_acc, burst[r], burst_w[r]);
                                            else
                                                accumulate_bf16x8(s_acc, burst[r]);
                                        }
                                    }
                                }
                                self_bf16[b] = pack_bf16x8(s_acc);
                            }
                        }
                    }
                }
                if (bias_0 != nullptr) {
                    const auto* b0_ptr = static_cast<const int4_t*>(bias_0);
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            accumulate_bf16x8(acc[b], ld_x_i4(b0_ptr + idx));
                    }
                }
                if (bias_1 != nullptr) {
                    const auto* b1_ptr = static_cast<const int4_t*>(bias_1);
#pragma unroll
                    for (int b = 0; b < kBlocksPerWarp; ++b) {
                        const int blk = warp_idx + b * kNumWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            accumulate_bf16x8(acc[b], ld_x_i4(b1_ptr + idx));
                    }
                }
            };

            if (warp_idx == 0) {
                if (has_remote) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else
                        visa::fence_release_sys();
                }
                if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                    auto* local_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + rank_idx;
                    auto* dst_done_ptr = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_done_ptr) + lane_peer_delta);
                    visa::st_relaxed_sys(dst_done_ptr, epoch);
                }
                do_pre_acc();
                if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                    const auto* peer_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + lane_idx;
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                        const int peer_epoch = visa::ld_volatile(peer_done_ptr);
                        return static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0;
                    });
                }
                if (lane_idx == 0)
                    atomic::st_relaxed(workspace_layout.get_direct_ll_combine_epoch_ptr(), epoch);
                visa::sync_warp();
                visa::fence_acquire_sys();
            } else {
                do_pre_acc();
            }

            visa::sync_threads();

            if (active_out) {
                for (uint32_t m = dedup_mask; m != 0; m &= m - 1) {
                    const int r = warp::exchange(dst_rank_idx, static_cast<int>(sycl::ctz(m)));
                    if (r == rank_idx) {
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], self_bf16[b]);
                        }
                    } else {
                        const auto* peer_ptr = static_cast<const int4_t*>(combine_layout.get_token_x_ptr(buf_idx, r, 0));
                        int4_t v[kBlocksPerWarp];
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = visa::ld_recv(peer_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kBlocksPerWarp; ++b) {
                            const int blk = warp_idx + b * kNumWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], v[b]);
                        }
                    }
                }
                auto* out_ptr = static_cast<int4_t*>(combined_x);
#pragma unroll
                for (int b = 0; b < kBlocksPerWarp; ++b) {
                    const int blk = warp_idx + b * kNumWarps;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                        visa::st_epilogue_l2(out_ptr + idx, pack_bf16x8(acc[b]));
                }
                if constexpr (kHasTopkWeights) {
                    if (warp_idx == 0 and lane_idx < kNumTopk) {
                        float w_out = 0.0f;
                        if (dst_rank_idx == rank_idx) {
                            w_out = self_w;
                        } else if (dst_rank_idx >= 0) {
                            const auto* peer_w_ptr = reinterpret_cast<const int*>(combine_layout.get_token_w_ptr(buf_idx, dst_rank_idx, 0));
                            w_out = sycl::bit_cast<float>(visa::ld_recv(peer_w_ptr + lane_idx));
                        }
                        combined_topk_weights[lane_idx] = w_out;
                    }
                }
            }
            return;
        }

        // =========================================================================
        // Multi-Xe-Core Role-Specialized Fast Path for Small Remote Fan-Out (`(R-1)*T <= 4`, t=0 overlap)
        //   SMs [0, kSendSMs)         : Sender SMs (Phase A across Xe-Cores, kRowBurst=2)
        //   SMs [kSendSMs, kNumSMs)   : Reducer SMs (t=0 concurrent Pre-Acc -> wait ready_epoch -> Phase C)
        // =========================================================================
        constexpr bool kUseMultiSMRoleSpec = (kNumRanks > 1) and (kMaxRemoteItems <= 4) and (kNumSMs >= 2 * kNumMaxTokensPerRank) and
            (kNumSMs >= 4) and (kNumWarps <= 2) and
            (math::constexpr_ceil_div(kNumHiddenBlocks, ((kNumSMs / 2) * kNumWarps) / kNumMaxTokensPerRank) <= 3);
        if constexpr (kUseMultiSMRoleSpec) {
            constexpr int kRedSMsMax = kNumSMs / 2;
            constexpr int kRedSMsPerToken = kRedSMsMax / kNumMaxTokensPerRank;
            constexpr int kRedSMs = kRedSMsPerToken * kNumMaxTokensPerRank;
            constexpr int kSendSMs = kNumSMs - kRedSMs;
            constexpr int kSendWarpsTotal = kSendSMs * kNumWarps;
            constexpr int kRedWarpsPerToken = kRedSMsPerToken * kNumWarps;
            constexpr int kSendWarpsPerItem = (kSendWarpsTotal > kMaxRemoteItems) ? (kSendWarpsTotal / kMaxRemoteItems) : 1;
            constexpr int kSendItemGroups = kSendWarpsTotal / kSendWarpsPerItem;
            constexpr int kSendBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSendWarpsPerItem);
            constexpr int kRedBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kRedWarpsPerToken);
            constexpr int kRowBurst = 2;

            const bool is_send_sm = (sm_idx < kSendSMs);

            if (is_send_sm) {
                const int send_w = sm_idx * kNumWarps + warp_idx;
                const int send_group_idx = send_w / kSendWarpsPerItem;
                const int send_sub_idx = send_w % kSendWarpsPerItem;
                bool has_remote = false;
                if (send_group_idx < kSendItemGroups and send_sub_idx < kNumHiddenBlocks) {
                    for (int r_idx = send_group_idx; r_idx < num_remote_recv; r_idx += kSendItemGroups) {
                        has_remote = true;
                        const int meta_i = (r_idx < self_start) ? r_idx : (r_idx + self_cnt);
                        const int global_tok = src_metadata[meta_i * kMetadataStride + 0];
                        const int dst_r = global_tok / meta_token_stride;
                        const int token_idx = global_tok % meta_token_stride;

                        const int slot = (lane_idx < kNumTopk) ? src_metadata[meta_i * kMetadataStride + 2 + lane_idx] : -1;
                        const uint32_t hit_mask = warp::gather(slot >= 0);
                        const int num_hits = static_cast<int>(sycl::popcount(hit_mask));

                        const uint64_t peer_delta = warp::exchange(lane_peer_delta, dst_r);
                        const uint64_t base_dst_addr =
                            reinterpret_cast<uint64_t>(combine_layout.get_token_x_ptr(buf_idx, rank_idx, token_idx));
                        auto* dst_ptr = reinterpret_cast<int4_t*>(base_dst_addr + peer_delta);

                        if (num_hits == 1) {
                            const int row0 = warp::exchange(slot, static_cast<int>(sycl::ctz(hit_mask)));
                            const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                            const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
                            int4_t vals[kSendBlocks];
#pragma unroll
                            for (int b = 0; b < kSendBlocks; ++b) {
                                const int blk = send_sub_idx + b * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    vals[b] = ld_x_i4(src_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kSendBlocks; ++b) {
                                const int blk = send_sub_idx + b * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    st_remote_i4(dst_ptr + idx, kApplyWeights ? scale_bf16x8(vals[b], w0) : vals[b]);
                            }
                        } else if (num_hits > 1) {
#pragma unroll
                            for (int b = 0; b < kSendBlocks; ++b) {
                                const int blk = send_sub_idx + b * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                    float acc[8] = {};
                                    uint32_t hm = hit_mask;
                                    while (hm != 0) {
                                        int4_t burst[kRowBurst];
                                        float burst_w[kRowBurst];
                                        int cnt = 0;
#pragma unroll
                                        for (int r = 0; r < kRowBurst; ++r) {
                                            if (hm != 0) {
                                                const int row = warp::exchange(slot, static_cast<int>(sycl::ctz(hm)));
                                                hm &= hm - 1;
                                                burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                                if constexpr (kApplyWeights)
                                                    burst_w[r] = topk_weights[row];
                                                ++cnt;
                                            }
                                        }
#pragma unroll
                                        for (int r = 0; r < kRowBurst; ++r) {
                                            if (r < cnt) {
                                                if constexpr (kApplyWeights)
                                                    accumulate_weighted_bf16x8(acc, burst[r], burst_w[r]);
                                                else
                                                    accumulate_bf16x8(acc, burst[r]);
                                            }
                                        }
                                    }
                                    st_remote_i4(dst_ptr + idx, pack_bf16x8(acc));
                                }
                            }
                        }

                        if constexpr (kHasTopkWeights) {
                            if (send_sub_idx == 0 and lane_idx < kNumTopk) {
                                const float w_val = (slot >= 0) ? topk_weights[slot] : 0.0f;
                                const uint64_t base_w_addr =
                                    reinterpret_cast<uint64_t>(combine_layout.get_token_w_ptr(buf_idx, rank_idx, token_idx));
                                st_remote_i32(reinterpret_cast<int*>(base_w_addr + peer_delta) + lane_idx, sycl::bit_cast<int>(w_val));
                            }
                        }
                    }
                }
                constexpr bool kUseHierarchicalRoleSpecRelease = (kSendSMs > 1) and (not kUseUncachedRemote);
                if (has_remote) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else if constexpr (kUseHierarchicalRoleSpecRelease)
                        visa::fence_release_gpu();
                    else
                        visa::fence_release_sys();
                }
                if constexpr (kNumWarps > 1)
                    visa::sync_threads();
                if (warp_idx == 0) {
                    int old_cnt = 0;
                    if (lane_idx == 0) {
                        auto* done_ptr = workspace_layout.get_direct_ll_combine_done_sms_ptr();
                        old_cnt = atomic::add_acq_rel(done_ptr, 1);
                        if (old_cnt == kSendSMs - 1)
                            *done_ptr = 0;
                    }
                    old_cnt = warp::exchange(old_cnt, 0);
                    if (old_cnt == kSendSMs - 1) {
                        if constexpr (kUseHierarchicalRoleSpecRelease)
                            visa::fence_release_sys();
                        if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                            auto* local_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + rank_idx;
                            auto* dst_done_ptr = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_done_ptr) + lane_peer_delta);
                            visa::st_relaxed_sys(dst_done_ptr, epoch);
                        }
                        if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                            const auto* peer_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + lane_idx;
                            comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                                const int peer_epoch = visa::ld_volatile(peer_done_ptr);
                                return static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0;
                            });
                        }
                        visa::sync_warp();
                        // Single system-level acquire on last sender SM before waking reducer SMs
                        visa::fence_acquire_sys();
                        if (lane_idx == 0) {
                            atomic::st_relaxed(workspace_layout.get_direct_ll_combine_epoch_ptr(), epoch);
                            atomic::st_release(workspace_layout.get_direct_ll_combine_ready_epoch_ptr(), epoch);
                        }
                    }
                }
                return;
            } else {
                const int red_sm_rel = sm_idx - kSendSMs;
                const int token_idx = red_sm_rel / kRedSMsPerToken;
                const int red_sub_w = (red_sm_rel % kRedSMsPerToken) * kNumWarps + warp_idx;
                const bool active = (token_idx < num_tokens) and (red_sub_w < kNumHiddenBlocks);
                const int64_t token_i64_idx = token_idx;

                int dst_rank_idx = -1;
                uint32_t dedup_mask = 0;
                float acc[kRedBlocks][8] = {};
                int4_t self_bf16[kRedBlocks] = {};
                float self_w = 0.0f;

                if (active) {
                    if (lane_idx < kNumTopk) {
                        const int dst_expert = static_cast<int>(topk_idx[token_i64_idx * kNumTopk + lane_idx]);
                        dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                    }
                    dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);

                    const bool has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);
                    if (has_self) {
                        const int target_global_tok = rank_idx * meta_token_stride + token_idx;
                        int actual_meta_i = (self_start + token_idx < self_end and
                                             src_metadata[(self_start + token_idx) * kMetadataStride] == target_global_tok)
                            ? (self_start + token_idx)
                            : -1;
                        if (actual_meta_i < 0) {
                            for (int base = self_start; base < self_end; base += 32) {
                                const int i = base + lane_idx;
                                const bool hit = (i < self_end) and (src_metadata[i * kMetadataStride] == target_global_tok);
                                const uint32_t m = warp::gather(hit);
                                if (m != 0) {
                                    actual_meta_i = base + static_cast<int>(sycl::ctz(m));
                                    break;
                                }
                            }
                        }
                        const int self_slot = (actual_meta_i >= 0 and lane_idx < kNumTopk)
                            ? src_metadata[actual_meta_i * kMetadataStride + 2 + lane_idx]
                            : -1;
                        if constexpr (kHasTopkWeights) {
                            if (red_sub_w == 0 and lane_idx < kNumTopk and self_slot >= 0)
                                self_w = topk_weights[self_slot];
                        }
                        const uint32_t self_hits = warp::gather(self_slot >= 0);
                        const int num_self = static_cast<int>(sycl::popcount(self_hits));
                        if (num_self == 1) {
                            const int row0 = warp::exchange(self_slot, static_cast<int>(sycl::ctz(self_hits)));
                            const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                            const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
#pragma unroll
                            for (int b = 0; b < kRedBlocks; ++b) {
                                const int blk = red_sub_w + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                    const int4_t val = ld_x_i4(src_ptr + idx);
                                    self_bf16[b] = kApplyWeights ? scale_bf16x8(val, w0) : val;
                                }
                            }
                        } else if (num_self > 1) {
#pragma unroll
                            for (int b = 0; b < kRedBlocks; ++b) {
                                const int blk = red_sub_w + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                    float s_acc[8] = {};
                                    uint32_t sm = self_hits;
                                    while (sm != 0) {
                                        int4_t burst[kRowBurst];
                                        float burst_w[kRowBurst];
                                        int cnt = 0;
#pragma unroll
                                        for (int r = 0; r < kRowBurst; ++r) {
                                            if (sm != 0) {
                                                const int row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                                sm &= sm - 1;
                                                burst[r] = ld_x_i4(x_int4 + static_cast<int64_t>(row) * kHiddenVec + idx);
                                                if constexpr (kApplyWeights)
                                                    burst_w[r] = topk_weights[row];
                                                ++cnt;
                                            }
                                        }
#pragma unroll
                                        for (int r = 0; r < kRowBurst; ++r) {
                                            if (r < cnt) {
                                                if constexpr (kApplyWeights)
                                                    accumulate_weighted_bf16x8(s_acc, burst[r], burst_w[r]);
                                                else
                                                    accumulate_bf16x8(s_acc, burst[r]);
                                            }
                                        }
                                    }
                                    self_bf16[b] = pack_bf16x8(s_acc);
                                }
                            }
                        }
                    }

                    if (bias_0 != nullptr) {
                        const auto* b0_ptr = static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec;
                        int4_t v[kRedBlocks];
#pragma unroll
                        for (int b = 0; b < kRedBlocks; ++b) {
                            const int blk = red_sub_w + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = ld_x_i4(b0_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kRedBlocks; ++b) {
                            const int blk = red_sub_w + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], v[b]);
                        }
                    }
                    if (bias_1 != nullptr) {
                        const auto* b1_ptr = static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec;
                        int4_t v[kRedBlocks];
#pragma unroll
                        for (int b = 0; b < kRedBlocks; ++b) {
                            const int blk = red_sub_w + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = ld_x_i4(b1_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kRedBlocks; ++b) {
                            const int blk = red_sub_w + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], v[b]);
                        }
                    }
                }

                if (warp_idx == 0) {
                    if (lane_idx == 0) {
                        auto* ready_ptr = workspace_layout.get_direct_ll_combine_ready_epoch_ptr();
                        comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                            const int ready_epoch = atomic::ld_acquire(ready_ptr);
                            return static_cast<int>(static_cast<unsigned>(ready_epoch) - static_cast<unsigned>(epoch)) >= 0;
                        });
                    }
                    visa::sync_warp();
                    // Reducer SMs only invalidate private L1 (last sender SM already issued `invalidate.sysacq`)
                    visa::fence_acquire_tg();
                }
                if constexpr (kNumWarps > 1)
                    visa::sync_threads();

                if (active) {
                    for (uint32_t m = dedup_mask; m != 0; m &= m - 1) {
                        const int r = warp::exchange(dst_rank_idx, static_cast<int>(sycl::ctz(m)));
                        if (r == rank_idx) {
#pragma unroll
                            for (int b = 0; b < kRedBlocks; ++b) {
                                const int blk = red_sub_w + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    accumulate_bf16x8(acc[b], self_bf16[b]);
                            }
                        } else {
                            const auto* peer_ptr = static_cast<const int4_t*>(combine_layout.get_token_x_ptr(buf_idx, r, token_idx));
                            int4_t v[kRedBlocks];
#pragma unroll
                            for (int b = 0; b < kRedBlocks; ++b) {
                                const int blk = red_sub_w + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    v[b] = visa::ld_recv(peer_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kRedBlocks; ++b) {
                                const int blk = red_sub_w + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    accumulate_bf16x8(acc[b], v[b]);
                            }
                        }
                    }
                    auto* out_ptr = combined_x_int4 + token_i64_idx * kHiddenVec;
#pragma unroll
                    for (int b = 0; b < kRedBlocks; ++b) {
                        const int blk = red_sub_w + b * kRedWarpsPerToken;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            st_out_i4(out_ptr + idx, pack_bf16x8(acc[b]));
                    }
                    if constexpr (kHasTopkWeights) {
                        if (red_sub_w == 0 and lane_idx < kNumTopk) {
                            float w_out = 0.0f;
                            if (dst_rank_idx == rank_idx) {
                                w_out = self_w;
                            } else if (dst_rank_idx >= 0) {
                                const auto* w_ptr =
                                    reinterpret_cast<const int*>(combine_layout.get_token_w_ptr(buf_idx, dst_rank_idx, token_idx));
                                w_out = sycl::bit_cast<float>(visa::ld_recv(w_ptr + lane_idx));
                            }
                            combined_topk_weights[token_i64_idx * kNumTopk + lane_idx] = w_out;
                        }
                    }
                }
                return;
            }
        }

        // =========================================================================
        // Phase A: Local Multi-Expert Reduction + Remote P2P Send (0 self-copy!)
        // =========================================================================
        bool has_remote_writes = false;
        if constexpr (kNumRanks > 1) {
            const int send_group_idx = global_warp_idx / kSendWarpsPerItem;
            const int send_sub_idx = global_warp_idx % kSendWarpsPerItem;
            if (send_group_idx < kSendItemGroups and send_sub_idx < kNumHiddenBlocks) {
                for (int r_idx = send_group_idx; r_idx < num_remote_recv; r_idx += kSendItemGroups) {
                    has_remote_writes = true;
                    const int meta_i = (r_idx < self_start) ? r_idx : (r_idx + self_cnt);
                    const int global_tok = src_metadata[meta_i * kMetadataStride + 0];
                    const int dst_r = global_tok / meta_token_stride;
                    const int token_idx = global_tok % meta_token_stride;

                    const int slot = (lane_idx < kNumTopk) ? src_metadata[meta_i * kMetadataStride + 2 + lane_idx] : -1;
                    const uint32_t hit_mask = warp::gather(slot >= 0);
                    const int num_hits = static_cast<int>(sycl::popcount(hit_mask));

                    const uint64_t peer_delta = warp::exchange(lane_peer_delta, dst_r);
                    const uint64_t base_dst_addr = reinterpret_cast<uint64_t>(combine_layout.get_token_x_ptr(buf_idx, rank_idx, token_idx));
                    auto* dst_ptr = reinterpret_cast<int4_t*>(base_dst_addr + peer_delta);

                    if (num_hits == 1) {
                        // Direct batched P2P copy (no FP32 round-trip when not applying weights, zero stack array)
                        const int row0 = warp::exchange(slot, static_cast<int>(sycl::ctz(hit_mask)));
                        const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                        const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
                        for (int b0 = 0; b0 < kMySendBlocks; b0 += kSendBatch) {
                            int4_t vals[kSendBatch];
#pragma unroll
                            for (int b = 0; b < kSendBatch; ++b) {
                                const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    vals[b] = ld_x_i4(src_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kSendBatch; ++b) {
                                const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    st_remote_i4(dst_ptr + idx, kApplyWeights ? scale_bf16x8(vals[b], w0) : vals[b]);
                            }
                        }
                    } else if (num_hits > 1) {
                        // Local multi-expert FP32 sum in strict ascending top-k order -> BF16 -> burst P2P store
                        // Software-pipelined across expert rows so consecutive cold HBM reads overlap in flight!
                        for (int b0 = 0; b0 < kMySendBlocks; b0 += kSendRedBatch) {
                            float acc[kSendRedBatch][8] = {};
                            uint32_t hm = hit_mask;
                            int cur_row = warp::exchange(slot, static_cast<int>(sycl::ctz(hm)));
                            float cur_w = kApplyWeights ? topk_weights[cur_row] : 1.0f;
                            hm &= hm - 1;
                            int4_t cur_v[kSendRedBatch];
                            {
                                const auto* src_ptr = x_int4 + static_cast<int64_t>(cur_row) * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kSendRedBatch; ++b) {
                                    const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        cur_v[b] = ld_x_i4(src_ptr + idx);
                                }
                            }
                            while (hm != 0) {
                                const int nxt_row = warp::exchange(slot, static_cast<int>(sycl::ctz(hm)));
                                const float nxt_w = kApplyWeights ? topk_weights[nxt_row] : 1.0f;
                                hm &= hm - 1;
                                int4_t nxt_v[kSendRedBatch];
                                const auto* nxt_ptr = x_int4 + static_cast<int64_t>(nxt_row) * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kSendRedBatch; ++b) {
                                    const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        nxt_v[b] = ld_x_i4(nxt_ptr + idx);
                                }
#pragma unroll
                                for (int b = 0; b < kSendRedBatch; ++b) {
                                    const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                        if constexpr (kApplyWeights)
                                            accumulate_weighted_bf16x8(acc[b], cur_v[b], cur_w);
                                        else
                                            accumulate_bf16x8(acc[b], cur_v[b]);
                                        cur_v[b] = nxt_v[b];
                                    }
                                }
                                cur_w = nxt_w;
                            }
                            int4_t packed[kSendRedBatch];
#pragma unroll
                            for (int b = 0; b < kSendRedBatch; ++b) {
                                const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                    if constexpr (kApplyWeights)
                                        accumulate_weighted_bf16x8(acc[b], cur_v[b], cur_w);
                                    else
                                        accumulate_bf16x8(acc[b], cur_v[b]);
                                    packed[b] = pack_bf16x8(acc[b]);
                                }
                            }
#pragma unroll
                            for (int b = 0; b < kSendRedBatch; ++b) {
                                const int blk = send_sub_idx + (b0 + b) * kSendWarpsPerItem;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    st_remote_i4(dst_ptr + idx, packed[b]);
                            }
                        }
                    }

                    // Send top-k weights (once per remote item by `send_sub_idx == 0`)
                    if constexpr (kHasTopkWeights) {
                        if (send_sub_idx == 0 and lane_idx < kNumTopk) {
                            const float w_val = (slot >= 0) ? topk_weights[slot] : 0.0f;
                            const uint64_t base_w_addr =
                                reinterpret_cast<uint64_t>(combine_layout.get_token_w_ptr(buf_idx, rank_idx, token_idx));
                            st_remote_i32(reinterpret_cast<int*>(base_w_addr + peer_delta) + lane_idx, sycl::bit_cast<int>(w_val));
                        }
                    }
                }
            }
        }

        // Helper: find `meta_i` in `[self_start, self_end)` for `token_idx` (O(1) fast path + warp scan for any order)
        auto find_self_meta = [&](const int& token_idx) -> int {
            const int target_global_id = rank_idx * meta_token_stride + token_idx;
            if (self_start + token_idx < self_end and src_metadata[(self_start + token_idx) * kMetadataStride] == target_global_id)
                return self_start + token_idx;
            for (int base = self_start; base < self_end; base += 32) {
                const int i = base + lane_idx;
                const bool hit = (i < self_end) and (src_metadata[i * kMetadataStride] == target_global_id);
                const uint32_t m = warp::gather(hit);
                if (m != 0)
                    return base + static_cast<int>(sycl::ctz(m));
            }
            return -1;
        };

        // Pre-accumulation state (overlapped with PCIe signal RTT & sibling SM wait)
        // Keeps `bias_0 + bias_1` in `pre_acc` and local self-reduced BF16 partial in `pre_self_bf16`,
        // so Phase C accumulates ALL ranks in exact deduplicated top-k order (100% bit-exact with EP v2!).
        const int red_group_idx = kUseSLMPreAcc ? (sm_idx / kRedWarpsPerToken) : (global_warp_idx / kRedWarpsPerToken);
        const int red_sub_idx = kUseSLMPreAcc ? (sm_idx % kRedWarpsPerToken) : (global_warp_idx % kRedWarpsPerToken);
        const bool red_sm_active = (red_group_idx < kRedTokenGroups) and (red_sub_idx < kNumHiddenBlocks);
        const bool red_active = kUseSLMPreAcc ? (red_sm_active and (warp_idx == 0)) : red_sm_active;

        int pre_dst_rank = -1;
        uint32_t pre_dedup_mask = 0;
        float pre_acc[kCanPreAcc ? kMyRedBlocks : 1][8] = {};
        int4_t pre_self_bf16[kCanPreAcc ? kMyRedBlocks : 1] = {};
        float pre_self_weight = 0.0f;
        bool pre_ready = false;

        auto do_pre_accumulate = [&]() {
            if constexpr (kRedSingleToken) {
                if constexpr (kUseSLMPreAcc) {
                    // SLM cooperative expert-parallel pre-accumulate across all `kNumWarps` warps in the SM!
                    // Slots [0..kNumTopk-1]: self expert rows; [kNumTopk]: bias_0; [kNumTopk+1]: bias_1.
                    constexpr int kSLMSlots = kNumTopk + 2;
                    auto slm_buf_ptr =
                        sycl::ext::oneapi::group_local_memory_for_overwrite<int4_t[kSLMSlots][kMyRedBlocks][32]>(item.get_group());
                    auto& slm_buf = *slm_buf_ptr;

                    if (red_sm_active and red_group_idx < num_tokens) {
                        const int token_idx = red_group_idx;
                        const int64_t token_i64_idx = token_idx;
                        int dst_rank_idx = -1;
                        if (lane_idx < kNumTopk) {
                            const int dst_expert = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                            dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                        }
                        if (warp_idx == 0) {
                            pre_dst_rank = dst_rank_idx;
                            pre_dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);
                        }

                        const bool has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);
                        int num_self = 0;
                        int compact_row = -1;
                        if (has_self) {
                            const int self_meta_i = find_self_meta(token_idx);
                            const int self_slot = (self_meta_i >= 0 and lane_idx < kNumTopk)
                                ? src_metadata[self_meta_i * kMetadataStride + 2 + lane_idx]
                                : -1;
                            if constexpr (kHasTopkWeights) {
                                if (warp_idx == 0 and red_sub_idx == 0 and lane_idx < kNumTopk and self_slot >= 0)
                                    pre_self_weight = topk_weights[self_slot];
                            }
                            const uint32_t self_hits = warp::gather(self_slot >= 0);
                            num_self = static_cast<int>(sycl::popcount(self_hits));
                            // Compact hit row indices into lanes 0..num_self-1
                            uint32_t m = self_hits;
                            for (int e = 0; e < num_self; ++e) {
                                const int k = static_cast<int>(sycl::ctz(m));
                                m &= m - 1;
                                const int row = warp::exchange(self_slot, k);
                                if (lane_idx == e)
                                    compact_row = row;
                            }
                        }

                        const int has_b0 = (bias_0 != nullptr) ? 1 : 0;
                        const int has_b1 = (bias_1 != nullptr) ? 1 : 0;
                        const int total_loads = num_self + has_b0 + has_b1;

                        if (total_loads > 1) {
                            // All `kNumWarps` warps load expert rows + bias_0 + bias_1 in parallel into SLM!
                            for (int item_i = warp_idx; item_i < total_loads; item_i += kNumWarps) {
                                const int4_t* src_ptr = nullptr;
                                int slm_slot = item_i;
                                if (item_i < num_self) {
                                    const int row = warp::exchange(compact_row, item_i);
                                    src_ptr = x_int4 + static_cast<int64_t>(row) * kHiddenVec;
                                } else if (has_b0 and item_i == num_self) {
                                    src_ptr = static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec;
                                    slm_slot = kNumTopk;
                                } else {
                                    src_ptr = static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec;
                                    slm_slot = kNumTopk + 1;
                                }
                                int4_t tmp[kMyRedBlocks];
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        tmp[b] = ld_x_i4(src_ptr + idx);
                                }
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        slm_buf[slm_slot][b][lane_idx] = tmp[b];
                                }
                            }
                            visa::sync_threads();

                            if (warp_idx == 0) {
                                if (num_self == 1) {
                                    const int row0 = warp::exchange(compact_row, 0);
                                    const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                            const int4_t val = slm_buf[0][b][lane_idx];
                                            pre_self_bf16[b] = kApplyWeights ? scale_bf16x8(val, w0) : val;
                                        }
                                    }
                                } else if (num_self > 1) {
                                    float self_fp32[kMyRedBlocks][8] = {};
                                    for (int e = 0; e < num_self; ++e) {
                                        const int row_e = warp::exchange(compact_row, e);
                                        const float w_e = kApplyWeights ? topk_weights[row_e] : 1.0f;
#pragma unroll
                                        for (int b = 0; b < kMyRedBlocks; ++b) {
                                            const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                            const int idx = blk * 32 + lane_idx;
                                            if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                                if constexpr (kApplyWeights)
                                                    accumulate_weighted_bf16x8(self_fp32[b], slm_buf[e][b][lane_idx], w_e);
                                                else
                                                    accumulate_bf16x8(self_fp32[b], slm_buf[e][b][lane_idx]);
                                            }
                                        }
                                    }
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            pre_self_bf16[b] = pack_bf16x8(self_fp32[b]);
                                    }
                                }
                                if (has_b0) {
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            accumulate_bf16x8(pre_acc[b], slm_buf[kNumTopk][b][lane_idx]);
                                    }
                                }
                                if (has_b1) {
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            accumulate_bf16x8(pre_acc[b], slm_buf[kNumTopk + 1][b][lane_idx]);
                                    }
                                }
                            }
                        } else if (total_loads == 1 and warp_idx == 0) {
                            if (num_self == 1) {
                                const int row0 = warp::exchange(compact_row, 0);
                                const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                                const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                        const int4_t val = ld_x_i4(src_ptr + idx);
                                        pre_self_bf16[b] = kApplyWeights ? scale_bf16x8(val, w0) : val;
                                    }
                                }
                            } else if (has_b0) {
                                const auto* b0_ptr = static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        accumulate_bf16x8(pre_acc[b], ld_x_i4(b0_ptr + idx));
                                }
                            } else if (has_b1) {
                                const auto* b1_ptr = static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        accumulate_bf16x8(pre_acc[b], ld_x_i4(b1_ptr + idx));
                                }
                            }
                        }

                        if (warp_idx == 0)
                            pre_ready = true;
                    }
                } else if (red_active and red_group_idx < num_tokens) {
                    const int token_idx = red_group_idx;
                    const int64_t token_i64_idx = token_idx;
                    int dst_rank_idx = -1;
                    if (lane_idx < kNumTopk) {
                        const int dst_expert = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                        dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                    }
                    pre_dst_rank = dst_rank_idx;
                    pre_dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);

                    if constexpr (kCanPreAcc) {
                        const bool has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);
                        if (has_self) {
                            const int self_meta_i = find_self_meta(token_idx);
                            const int self_slot = (self_meta_i >= 0 and lane_idx < kNumTopk)
                                ? src_metadata[self_meta_i * kMetadataStride + 2 + lane_idx]
                                : -1;
                            if constexpr (kHasTopkWeights) {
                                if (red_sub_idx == 0 and lane_idx < kNumTopk and self_slot >= 0)
                                    pre_self_weight = topk_weights[self_slot];
                            }
                            const uint32_t self_hits = warp::gather(self_slot >= 0);
                            const int num_self = static_cast<int>(sycl::popcount(self_hits));
                            if (num_self == 1) {
                                const int row0 = warp::exchange(self_slot, static_cast<int>(sycl::ctz(self_hits)));
                                const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                                const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                        const int4_t val = ld_x_i4(src_ptr + idx);
                                        pre_self_bf16[b] = kApplyWeights ? scale_bf16x8(val, w0) : val;
                                    }
                                }
                            } else if (num_self > 1) {
                                float self_fp32[kMyRedBlocks][8] = {};
                                uint32_t sm = self_hits;
                                int cur_row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                float cur_w = kApplyWeights ? topk_weights[cur_row] : 1.0f;
                                sm &= sm - 1;
                                int4_t cur_v[kMyRedBlocks];
                                {
                                    const auto* src_ptr = x_int4 + static_cast<int64_t>(cur_row) * kHiddenVec;
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            cur_v[b] = ld_x_i4(src_ptr + idx);
                                    }
                                }
                                while (sm != 0) {
                                    const int nxt_row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                    const float nxt_w = kApplyWeights ? topk_weights[nxt_row] : 1.0f;
                                    sm &= sm - 1;
                                    int4_t nxt_v[kMyRedBlocks];
                                    const auto* nxt_ptr = x_int4 + static_cast<int64_t>(nxt_row) * kHiddenVec;
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            nxt_v[b] = ld_x_i4(nxt_ptr + idx);
                                    }
#pragma unroll
                                    for (int b = 0; b < kMyRedBlocks; ++b) {
                                        const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                            if constexpr (kApplyWeights)
                                                accumulate_weighted_bf16x8(self_fp32[b], cur_v[b], cur_w);
                                            else
                                                accumulate_bf16x8(self_fp32[b], cur_v[b]);
                                            cur_v[b] = nxt_v[b];
                                        }
                                    }
                                    cur_w = nxt_w;
                                }
#pragma unroll
                                for (int b = 0; b < kMyRedBlocks; ++b) {
                                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                        if constexpr (kApplyWeights)
                                            accumulate_weighted_bf16x8(self_fp32[b], cur_v[b], cur_w);
                                        else
                                            accumulate_bf16x8(self_fp32[b], cur_v[b]);
                                        pre_self_bf16[b] = pack_bf16x8(self_fp32[b]);
                                    }
                                }
                            }
                        }

                        if (bias_0 != nullptr) {
                            const auto* b0_ptr = static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec;
                            int4_t v[kMyRedBlocks];
#pragma unroll
                            for (int b = 0; b < kMyRedBlocks; ++b) {
                                const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    v[b] = ld_x_i4(b0_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kMyRedBlocks; ++b) {
                                const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    accumulate_bf16x8(pre_acc[b], v[b]);
                            }
                        }
                        if (bias_1 != nullptr) {
                            const auto* b1_ptr = static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec;
                            int4_t v[kMyRedBlocks];
#pragma unroll
                            for (int b = 0; b < kMyRedBlocks; ++b) {
                                const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    v[b] = ld_x_i4(b1_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kMyRedBlocks; ++b) {
                                const int blk = red_sub_idx + b * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    accumulate_bf16x8(pre_acc[b], v[b]);
                            }
                        }
                    }
                    pre_ready = true;
                }
            }
        };

        // =========================================================================
        // Phase B: Release Fence + SM Rendezvous + One-Way Epoch Signal & Poll
        // =========================================================================
        if constexpr (kNumRanks > 1) {
            constexpr bool kSingleFencePerSM = (kNumWarps > 1);
            constexpr bool kUseHierarchicalSysRelease = (kNumSMs > 1) and (not kUseUncachedRemote);
            if constexpr (not kSingleFencePerSM) {
                if (has_remote_writes) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else if constexpr (kUseHierarchicalSysRelease)
                        visa::fence_release_gpu();
                    else
                        visa::fence_release_sys();
                }
            }

            if constexpr (kNumWarps > 1) {
                if constexpr (kSingleFencePerSM) {
                    auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumWarps]>(item.get_group());
                    int* slm_has_remote = *slm_ptr;
                    if (lane_idx == 0)
                        slm_has_remote[warp_idx] = has_remote_writes ? 1 : 0;
                    visa::sync_threads();
                    if (warp_idx == 0) {
                        int any_remote = 0;
                        if (lane_idx < kNumWarps)
                            any_remote = slm_has_remote[lane_idx];
                        if (sycl::any_of_group(warp::get_sub_group(), any_remote != 0)) {
                            if constexpr (kUseUncachedRemote)
                                visa::fence_release_none_sys();
                            else if constexpr (kUseHierarchicalSysRelease)
                                visa::fence_release_gpu();
                            else
                                visa::fence_release_sys();
                        }
                    }
                } else {
                    visa::sync_threads();
                }
            }

            if (warp_idx == 0) {
                int is_last_sm = 1;
                if constexpr (kNumSMs > 1) {
                    is_last_sm = 0;
                    if (lane_idx == 0) {
                        const int prev = atomic::add_acq_rel(workspace_layout.get_direct_ll_combine_done_sms_ptr(), 1);
                        if (prev == kNumSMs - 1) {
                            atomic::st_relaxed(workspace_layout.get_direct_ll_combine_done_sms_ptr(), 0);
                            is_last_sm = 1;
                        }
                    }
                    is_last_sm = warp::exchange(is_last_sm, 0);
                }

                if (is_last_sm) {
                    if constexpr (kUseHierarchicalSysRelease)
                        visa::fence_release_sys();
                    if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                        auto* local_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + rank_idx;
                        auto* dst_done_ptr = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_done_ptr) + lane_peer_delta);
                        visa::st_relaxed_sys(dst_done_ptr, epoch);
                    }

                    // Overlap routing decode + local self reduction + bias load with PCIe signal RTT
                    do_pre_accumulate();

                    if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                        const auto* peer_done_ptr = workspace_layout.get_direct_ll_combine_peer_done_epoch_ptr(buf_idx) + lane_idx;
                        comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                            const int peer_epoch = visa::ld_volatile(peer_done_ptr);
                            if (static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0)
                                return true;
                            if (is_last_check) {
                                sycl::ext::oneapi::experimental::printf(
                                    "DeepEP direct_ll_combine_expanded timeout, rank: %d, peer: %d, peer_epoch: %d, expected: %d\n",
                                    rank_idx,
                                    lane_idx,
                                    peer_epoch,
                                    epoch);
                            }
                            return false;
                        });
                    }
                    visa::sync_warp();
                    // Single system-level acquire on `is_last_sm` before waking sibling SMs
                    visa::fence_acquire_sys();

                    if (lane_idx == 0) {
                        atomic::st_relaxed(workspace_layout.get_direct_ll_combine_epoch_ptr(), epoch);
                        if constexpr (kNumSMs > 1)
                            atomic::st_release(workspace_layout.get_direct_ll_combine_ready_epoch_ptr(), epoch);
                    }
                } else {
                    do_pre_accumulate();

                    if (lane_idx == 0) {
                        auto* ready_ptr = workspace_layout.get_direct_ll_combine_ready_epoch_ptr();
                        comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                            const int ready_epoch = atomic::ld_acquire(ready_ptr);
                            if (static_cast<int>(static_cast<unsigned>(ready_epoch) - static_cast<unsigned>(epoch)) >= 0)
                                return true;
                            if (is_last_check) {
                                sycl::ext::oneapi::experimental::printf(
                                    "DeepEP direct_ll_combine_expanded local wait timeout, rank: %d, sm: %d, ready: %d, expected: %d\n",
                                    rank_idx,
                                    sm_idx,
                                    ready_epoch,
                                    epoch);
                            }
                            return false;
                        });
                    }
                    visa::sync_warp();
                    // Sibling SMs only invalidate their private L1 (`is_last_sm` already issued `invalidate.sysacq`)
                    visa::fence_acquire_tg();
                }
            } else {
                do_pre_accumulate();
            }

            if constexpr (kNumWarps > 1 and not kUseSLMPreAcc)
                visa::sync_threads();
        } else {
            do_pre_accumulate();
        }

        // =========================================================================
        // Phase C: Parallel Bit-Exact FP32-Accumulated BF16 Reduction (+ Weights)
        // =========================================================================
        if (not red_active)
            return;

        if constexpr (kCanPreAcc) {
            if (pre_ready) {
                const int token_idx = red_group_idx;
                const int64_t token_i64_idx = token_idx;

                // Accumulate every hit rank in strict deduplicated top-k order (bit-exact with EP v2!)
                for (uint32_t m = pre_dedup_mask; m != 0; m &= m - 1) {
                    const int r = warp::exchange(pre_dst_rank, static_cast<int>(sycl::ctz(m)));
                    if (r == rank_idx) {
#pragma unroll
                        for (int b = 0; b < kMyRedBlocks; ++b) {
                            const int blk = red_sub_idx + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(pre_acc[b], pre_self_bf16[b]);
                        }
                    } else {
                        const auto* peer_ptr = static_cast<const int4_t*>(combine_layout.get_token_x_ptr(buf_idx, r, token_idx));
                        int4_t v[kMyRedBlocks];
#pragma unroll
                        for (int b = 0; b < kMyRedBlocks; ++b) {
                            const int blk = red_sub_idx + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = visa::ld_recv(peer_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kMyRedBlocks; ++b) {
                            const int blk = red_sub_idx + b * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(pre_acc[b], v[b]);
                        }
                    }
                }

                auto* out_ptr = combined_x_int4 + token_i64_idx * kHiddenVec;
#pragma unroll
                for (int b = 0; b < kMyRedBlocks; ++b) {
                    const int blk = red_sub_idx + b * kRedWarpsPerToken;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                        st_out_i4(out_ptr + idx, pack_bf16x8(pre_acc[b]));
                }

                if constexpr (kHasTopkWeights) {
                    if (red_sub_idx == 0 and lane_idx < kNumTopk) {
                        float w_out = 0.0f;
                        if (pre_dst_rank == rank_idx) {
                            w_out = pre_self_weight;
                        } else if (pre_dst_rank >= 0) {
                            const auto* w_ptr =
                                reinterpret_cast<const int*>(combine_layout.get_token_w_ptr(buf_idx, pre_dst_rank, token_idx));
                            w_out = sycl::bit_cast<float>(visa::ld_recv(w_ptr + lane_idx));
                        }
                        combined_topk_weights[token_idx * kNumTopk + lane_idx] = w_out;
                    }
                }
            }
        } else {
            // General multi-block / multi-token reduction path (exact same deduplicated order, zero stack arrays)
            for (int token_idx = red_group_idx; token_idx < num_tokens; token_idx += kRedTokenGroups) {
                const int64_t token_i64_idx = token_idx;
                int dst_rank_idx = -1;
                uint32_t dedup_mask = 0;
                if constexpr (kRedSingleToken) {
                    if (pre_ready) {
                        dst_rank_idx = pre_dst_rank;
                        dedup_mask = pre_dedup_mask;
                    } else {
                        if (lane_idx < kNumTopk) {
                            const int dst_expert = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                            dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                        }
                        dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);
                    }
                } else {
                    if (lane_idx < kNumTopk) {
                        const int dst_expert = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                        dst_rank_idx = dst_expert >= 0 ? (dst_expert / kNumExpertsPerRank) : -1;
                    }
                    dedup_mask = warp::gather(warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0);
                }

                const bool has_self = sycl::any_of_group(warp::get_sub_group(), dst_rank_idx == rank_idx);
                int self_slot = -1;
                uint32_t self_hits = 0;
                int num_self = 0;
                float self_w_val = 0.0f;
                if (has_self) {
                    const int self_meta_i = find_self_meta(token_idx);
                    self_slot =
                        (self_meta_i >= 0 and lane_idx < kNumTopk) ? src_metadata[self_meta_i * kMetadataStride + 2 + lane_idx] : -1;
                    if constexpr (kHasTopkWeights) {
                        if (red_sub_idx == 0 and lane_idx < kNumTopk and self_slot >= 0)
                            self_w_val = topk_weights[self_slot];
                    }
                    self_hits = warp::gather(self_slot >= 0);
                    num_self = static_cast<int>(sycl::popcount(self_hits));
                }

                const auto* b0_ptr = bias_0 != nullptr ? (static_cast<const int4_t*>(bias_0) + token_i64_idx * kHiddenVec) : nullptr;
                const auto* b1_ptr = bias_1 != nullptr ? (static_cast<const int4_t*>(bias_1) + token_i64_idx * kHiddenVec) : nullptr;
                auto* out_ptr = combined_x_int4 + token_i64_idx * kHiddenVec;

                for (int b0 = 0; b0 < kMyRedBlocks; b0 += kRedBatch) {
                    float acc[kRedBatch][8] = {};
                    if (b0_ptr != nullptr) {
                        int4_t v[kRedBatch];
#pragma unroll
                        for (int b = 0; b < kRedBatch; ++b) {
                            const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = ld_x_i4(b0_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kRedBatch; ++b) {
                            const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], v[b]);
                        }
                    }
                    if (b1_ptr != nullptr) {
                        int4_t v[kRedBatch];
#pragma unroll
                        for (int b = 0; b < kRedBatch; ++b) {
                            const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                v[b] = ld_x_i4(b1_ptr + idx);
                        }
#pragma unroll
                        for (int b = 0; b < kRedBatch; ++b) {
                            const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                accumulate_bf16x8(acc[b], v[b]);
                        }
                    }

                    for (uint32_t m = dedup_mask; m != 0; m &= m - 1) {
                        const int r = warp::exchange(dst_rank_idx, static_cast<int>(sycl::ctz(m)));
                        if (r == rank_idx) {
                            if (num_self == 1) {
                                const int row0 = warp::exchange(self_slot, static_cast<int>(sycl::ctz(self_hits)));
                                const float w0 = kApplyWeights ? topk_weights[row0] : 1.0f;
                                const auto* src_ptr = x_int4 + static_cast<int64_t>(row0) * kHiddenVec;
                                int4_t v[kRedBatch];
#pragma unroll
                                for (int b = 0; b < kRedBatch; ++b) {
                                    const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        v[b] = ld_x_i4(src_ptr + idx);
                                }
#pragma unroll
                                for (int b = 0; b < kRedBatch; ++b) {
                                    const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        accumulate_bf16x8(acc[b], kApplyWeights ? scale_bf16x8(v[b], w0) : v[b]);
                                }
                            } else if (num_self > 1) {
                                float self_fp32[kRedBatch][8] = {};
                                for (uint32_t sm = self_hits; sm != 0; sm &= sm - 1) {
                                    const int row = warp::exchange(self_slot, static_cast<int>(sycl::ctz(sm)));
                                    const float w_row = kApplyWeights ? topk_weights[row] : 1.0f;
                                    const auto* src_ptr = x_int4 + static_cast<int64_t>(row) * kHiddenVec;
                                    int4_t v[kRedBatch];
#pragma unroll
                                    for (int b = 0; b < kRedBatch; ++b) {
                                        const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                            v[b] = ld_x_i4(src_ptr + idx);
                                    }
#pragma unroll
                                    for (int b = 0; b < kRedBatch; ++b) {
                                        const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                        const int idx = blk * 32 + lane_idx;
                                        if (blk < kNumHiddenBlocks and idx < kHiddenVec) {
                                            if constexpr (kApplyWeights)
                                                accumulate_weighted_bf16x8(self_fp32[b], v[b], w_row);
                                            else
                                                accumulate_bf16x8(self_fp32[b], v[b]);
                                        }
                                    }
                                }
#pragma unroll
                                for (int b = 0; b < kRedBatch; ++b) {
                                    const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                        accumulate_bf16x8(acc[b], pack_bf16x8(self_fp32[b]));
                                }
                            }
                        } else {
                            const auto* peer_ptr = static_cast<const int4_t*>(combine_layout.get_token_x_ptr(buf_idx, r, token_idx));
                            int4_t v[kRedBatch];
#pragma unroll
                            for (int b = 0; b < kRedBatch; ++b) {
                                const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    v[b] = visa::ld_recv(peer_ptr + idx);
                            }
#pragma unroll
                            for (int b = 0; b < kRedBatch; ++b) {
                                const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                                    accumulate_bf16x8(acc[b], v[b]);
                            }
                        }
                    }

#pragma unroll
                    for (int b = 0; b < kRedBatch; ++b) {
                        const int blk = red_sub_idx + (b0 + b) * kRedWarpsPerToken;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kHiddenVec)
                            st_out_i4(out_ptr + idx, pack_bf16x8(acc[b]));
                    }
                }

                if constexpr (kHasTopkWeights) {
                    if (red_sub_idx == 0 and lane_idx < kNumTopk) {
                        float w_out = 0.0f;
                        if (dst_rank_idx == rank_idx) {
                            w_out = self_w_val;
                        } else if (dst_rank_idx >= 0) {
                            const auto* w_ptr =
                                reinterpret_cast<const int*>(combine_layout.get_token_w_ptr(buf_idx, dst_rank_idx, token_idx));
                            w_out = sycl::bit_cast<float>(visa::ld_recv(w_ptr + lane_idx));
                        }
                        combined_topk_weights[token_idx * kNumTopk + lane_idx] = w_out;
                    }
                }
            }
        }
    }
};

}  // namespace deep_symm::ep_v2::ep
