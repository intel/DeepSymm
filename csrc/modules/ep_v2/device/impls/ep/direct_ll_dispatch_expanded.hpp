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
#include <ep_v2/device/layout/ep/direct_ll.hpp>
#include <ep_v2/device/layout/ep/workspace.hpp>

#ifndef EP_DIRECT_LL_EXP_UNCACHED_REMOTE
// Auto-select uncached P2P stores (`uc.uc` + `lsc_fence.ugm.none.sysrel`) when max remote payload <= 120 KB
// (avoids `evict.sysrel` latency for small tokens), and write-back (`wb.wb` + `evict.sysrel`) for larger payloads.
#define EP_DIRECT_LL_EXP_UNCACHED_REMOTE -1
#endif

namespace deep_symm::ep_v2::ep {

// Fused Direct-Write Low-Latency (DW-LL) Expanded Dispatch (Phases 1-4 + optional zero padding):
//   - 0 prologue barrier (double-buffered AoS P2P staging by `epoch & 1`)
//   - 0 self-copy (local tokens read directly from input `x`/`sf`/`topk` during expanded scatter)
//   - 0 separate notify kernel, 0 `sync_grid()`, 0 post-epilogue launch gap
//   - Single-wave 64-bit packed `(epoch << 32) | mask_word32` completion signal
//   - 64B packed `(int16 topk_idx + float topk_weights)` P2P metadata cacheline for `kNumTopk <= 10`
//   - Phase 4 supports both `kSingleRecvTokenPerWarp` register handoff (large T) and `kPhase4WarpsPerToken`
//     sub-warp hidden-block splitting (small T)
template <int kNumSMs,
          int kNumWarps,
          int kNumRanks,
          int kNumHiddenBytes,
          int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          int kExpertAlignment,
          bool kDoZeroPadding,
          bool kWriteHostCounts,
          int64_t kNumTimeoutCycles>
struct direct_ll_dispatch_expanded_impl {
    void* x;
    sf_pack_t* sf;
    const topk_idx_t* topk_idx;
    const float* topk_weights;
    int* cumulative_local_expert_recv_stats;
    int* psum_num_recv_tokens_per_scaleup_rank;
    int* psum_num_recv_tokens_per_expert;
    int* num_unaligned_recv_tokens_per_expert;
    void* recv_x;
    sf_pack_t* recv_sf;
    float* recv_topk_weights;
    int* recv_src_metadata;
    int num_tokens;
    int meta_token_stride;
    int sf_token_stride;
    int sf_hidden_stride;
    comm::SymmHandle handle;
    void* buffer;
    void* workspace;
    void* mapped_host_workspace;
    int rank_idx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    void operator()(sycl::nd_item<1> item) const {
        EP_STATIC_ASSERT(kNumRanks <= 32, "Too many ranks");
        EP_STATIC_ASSERT(kNumTopk <= 32, "Too many top-k selections");
        EP_STATIC_ASSERT(kNumMaxTokensPerRank <= layout::EPSignals::kDirectLLExpMaxTokens,
                         "DW-LL expanded dispatch supports num_max_tokens_per_rank <= 8192");
        EP_STATIC_ASSERT(kNumHiddenBytes % static_cast<int>(sizeof(int4_t)) == 0, "Unaligned hidden bytes");
        EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

        constexpr bool kLargeTokens = (kNumMaxTokensPerRank > 64);
        constexpr int kNumMaskWords = math::constexpr_ceil_div(kNumMaxTokensPerRank, 32);
        constexpr int kNumMaskWaves = math::constexpr_ceil_div(kNumMaskWords, 32);

        constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
        EP_STATIC_ASSERT(kNumExpertsPerRank <= layout::EPSignals::kNumMaxExpertsPerRank, "Too many local experts");
        constexpr int kNumHiddenInt4s = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));
        constexpr int kNumHiddenBlocks = math::constexpr_ceil_div(kNumHiddenInt4s, 32);
        constexpr int kLoadBatch = 8;
        constexpr int kTotalWarps = kNumSMs * kNumWarps;
        constexpr int kMetadataStride = 2 + kNumTopk;

        // Limit Phase-1 sender warps per SM to avoid multi-writer PCIe contention while keeping all `kNumWarps`
        // active for Phase-3/4 parallel counting & expanded scatter.
        // For single-SM launches, pin to 4 sender warps to saturate the single Xe-Core LSC egress queue.
        constexpr int kDesiredSendWarpsPerSM = (kNumSMs == 1) ? 4 : math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumSMs);
        constexpr int kSendWarpsPerSM = (kNumWarps < kDesiredSendWarpsPerSM) ? kNumWarps : kDesiredSendWarpsPerSM;
        constexpr int kTotalSendWarps = kNumSMs * kSendWarpsPerSM;
        constexpr int kSendWarpsPerToken = (kTotalSendWarps > kNumMaxTokensPerRank) ? (kTotalSendWarps / kNumMaxTokensPerRank) : 1;
        constexpr int kSendTokenGroups = kTotalSendWarps / kSendWarpsPerToken;
        constexpr int kSendMetaSubWarp = kSendWarpsPerToken - 1;
        constexpr int kMySendHiddenBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSendWarpsPerToken);

        constexpr bool kPackMeta64 = layout::DirectLLExpandedCommLayout::can_pack_meta64(kNumTopk, kNumExperts);
        constexpr int kPackedIdxWords = math::constexpr_ceil_div(kNumTopk, 2);
        constexpr int kPackedMetaWords = kPackedIdxWords + kNumTopk;
        constexpr bool kNeedHiSignal = (not kLargeTokens) and (kNumMaxTokensPerRank > 32);
        constexpr int kNumSignalLanes = kNeedHiSignal ? (2 * kNumRanks) : kNumRanks;
        EP_STATIC_ASSERT(kLargeTokens or kNumSignalLanes <= 32, "Too many signal lanes for a single 32-lane warp");

        constexpr bool kUseUncachedRemote = (EP_DIRECT_LL_EXP_UNCACHED_REMOTE >= 0)
            ? (EP_DIRECT_LL_EXP_UNCACHED_REMOTE != 0)
            : (static_cast<int64_t>(kNumMaxTokensPerRank) * (kNumRanks > 1 ? (kNumRanks - 1) : 0) * kNumHiddenBytes <= 120 * 1024);

        auto st_remote_i4 = [](int4_t* p, const int4_t& v) {
            if constexpr (kUseUncachedRemote)
                visa::st_relaxed_sys(p, v);
            else
                visa::st_wb(p, v);
        };
        auto st_remote_i32 = [](int* p, const int& v) {
            if constexpr (kUseUncachedRemote)
                visa::st_relaxed_sys(p, v);
            else
                visa::st_wb(p, v);
        };

        const int sm_idx = static_cast<int>(item.get_group(0));
        const int warp_idx = warp::get_warp_idx();
        const int lane_idx = warp::get_lane_idx();
        const int thread_idx = warp_idx * 32 + lane_idx;
        const int global_warp_idx = sm_idx * kNumWarps + warp_idx;
        const int expert_start_idx = rank_idx * kNumExpertsPerRank;
        const int expert_end_idx = expert_start_idx + kNumExpertsPerRank;

        const auto comm_layout = layout::DirectLLExpandedCommLayout(
            kNumRanks, kNumMaxTokensPerRank, kNumHiddenBytes, kNumSFPacks, kNumTopk, kNumExperts, buffer);
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
        const auto host_workspace_layout =
            layout::EPWorkspaceLayout(kWriteHostCounts ? mapped_host_workspace : workspace, 1, kNumRanks, kNumExperts);

        const int epoch = *workspace_layout.get_direct_ll_exp_epoch_ptr() + 1;
        const int buf_idx = epoch & 1;

        // Single-SM fast path for EP2 T=1
        constexpr bool kUseEP2T1SingleSM = (kNumRanks == 2) and (kNumMaxTokensPerRank == 1) and (kNumTopk <= 10) and kPackMeta64 and
            (not kDoZeroPadding) and (kNumSMs == 1) and (kNumWarps >= 4);
        if constexpr (kUseEP2T1SingleSM) {
            constexpr int kSendWarps = (kNumWarps < kNumHiddenBlocks) ? kNumWarps : kNumHiddenBlocks;
            constexpr int kMetaSendWarp = (kNumWarps > kSendWarps) ? kSendWarps : (kSendWarps - 1);
            constexpr int kMySendBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSendWarps);
            const int peer_rank = 1 - rank_idx;
            const uint64_t peer_delta = reinterpret_cast<uint64_t>(handle.lsa_peer_base_ptrs[peer_rank]) - handle.lsa_base_ptr;

            auto p_mb = sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(item.get_group());
            int* slm_mb = *p_mb;

            const bool has_tok = (num_tokens > 0);
            int self_e_raw = -1;
            int self_r = -1;
            float self_w = 0.0f;
            if (has_tok and lane_idx < kNumTopk) {
                self_e_raw = static_cast<int>(topk_idx[lane_idx]);
                self_r = self_e_raw >= 0 ? (self_e_raw / kNumExpertsPerRank) : -1;
                if (topk_weights != nullptr)
                    self_w = topk_weights[lane_idx];
            }
            const uint32_t rank_mask =
                has_tok ? sycl::reduce_over_group(warp::get_sub_group(), self_r >= 0 ? (1u << self_r) : 0u, sycl::bit_or<uint32_t>()) : 0u;
            const bool send_remote = ((rank_mask >> peer_rank) & 1u) != 0u;
            const int self_e = (self_e_raw >= expert_start_idx and self_e_raw < expert_end_idx) ? (self_e_raw - expert_start_idx) : -1;

            int4_t self_x_regs[kMySendBlocks];
            if (has_tok and warp_idx < kSendWarps) {
                const auto* src_hidden_ptr = static_cast<const int4_t*>(x);
#pragma unroll
                for (int b = 0; b < kMySendBlocks; ++b) {
                    const int blk = warp_idx + b * kSendWarps;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                        self_x_regs[b] = src_hidden_ptr[idx];
                }
            }

            if (send_remote and warp_idx < kSendWarps) {
                const uint64_t base_x_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_x_ptr(buf_idx, rank_idx, 0));
                auto* dst_x_ptr = reinterpret_cast<int4_t*>(base_x_addr + peer_delta);
#pragma unroll
                for (int b = 0; b < kMySendBlocks; ++b) {
                    const int blk = warp_idx + b * kSendWarps;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                        st_remote_i4(dst_x_ptr + idx, self_x_regs[b]);
                }
            }
            if (send_remote and warp_idx == kMetaSendWarp) {
                if constexpr (kNumSFPacks > 0) {
                    const auto* gmem_sf_ptr = reinterpret_cast<const int*>(sf);
                    const uint64_t base_sf_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_sf_ptr(buf_idx, rank_idx, 0));
                    auto* dst_sf_ptr = reinterpret_cast<int*>(base_sf_addr + peer_delta);
                    for (int k = lane_idx; k < kNumSFPacks; k += 32)
                        st_remote_i32(dst_sf_ptr + k, gmem_sf_ptr[k * sf_hidden_stride]);
                }
                const int w_bits = sycl::bit_cast<int>(self_w);
                const int e0 = warp::exchange(self_e_raw, lane_idx < kPackedIdxWords ? (lane_idx * 2) : 0);
                const int e1_lane = (lane_idx < kPackedIdxWords and (lane_idx * 2 + 1) < kNumTopk) ? (lane_idx * 2 + 1) : 0;
                const int e1_raw = warp::exchange(self_e_raw, e1_lane);
                const int e1 = (lane_idx * 2 + 1 < kNumTopk) ? e1_raw : -1;
                const int w_lane = (lane_idx >= kPackedIdxWords and lane_idx < kPackedMetaWords) ? (lane_idx - kPackedIdxWords) : 0;
                const int w_word = warp::exchange(w_bits, w_lane);
                const int packed_word = (lane_idx < kPackedIdxWords)
                    ? static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e0))) |
                                       (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e1))) << 16))
                    : w_word;
                const uint64_t base_meta_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_meta_ptr(buf_idx, rank_idx, 0));
                auto* dst_meta_ptr = reinterpret_cast<int*>(base_meta_addr + peer_delta);
                if (lane_idx < kPackedMetaWords)
                    st_remote_i32(dst_meta_ptr + lane_idx, packed_word);
            }

            visa::sync_threads();

            if (warp_idx == 0) {
                if (send_remote) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else
                        visa::fence_release_sys();
                }

                const uint32_t self_has = ((rank_mask >> rank_idx) & 1u);
                const uint32_t rem_send = send_remote ? 1u : 0u;
                const uint64_t sig_val = (static_cast<uint64_t>(static_cast<uint32_t>(epoch)) << 32) | rem_send;
                uint32_t peer_has = 0;
                if (lane_idx == 0) {
                    auto* local_sig_ptr = workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, 0) + rank_idx;
                    auto* dst_sig_ptr = reinterpret_cast<int64_t*>(reinterpret_cast<uint64_t>(local_sig_ptr) + peer_delta);
                    visa::st_relaxed_sys(dst_sig_ptr, static_cast<int64_t>(sig_val));

                    const auto* src_sig_ptr =
                        reinterpret_cast<const int64_t*>(workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, 0) + peer_rank);
                    uint64_t observed = 0;
                    comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                        observed = static_cast<uint64_t>(visa::ld_volatile(src_sig_ptr));
                        const int peer_epoch = static_cast<int>(static_cast<uint32_t>(observed >> 32));
                        return static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0;
                    });
                    peer_has = static_cast<uint32_t>(observed & 1ull);
                    atomic::st_relaxed(workspace_layout.get_direct_ll_exp_epoch_ptr(), epoch);
                    const int cnt0 = (rank_idx == 0) ? static_cast<int>(self_has) : static_cast<int>(peer_has);
                    const int cnt1 = (rank_idx == 1) ? static_cast<int>(self_has) : static_cast<int>(peer_has);
                    slm_mb[31] = cnt0 | (cnt1 << 1);
                }
                visa::sync_warp();
                visa::fence_acquire_sys();

                peer_has = static_cast<uint32_t>(warp::exchange(static_cast<int>(peer_has), 0));
                if (peer_has) {
                    const auto* src_meta = comm_layout.get_token_meta_ptr(buf_idx, peer_rank, 0);
                    if (lane_idx < kPackedMetaWords)
                        slm_mb[lane_idx] = visa::ld_recv(src_meta + lane_idx);
                }
            }

            visa::sync_threads();

            const int rc_bits = slm_mb[31];
            const int has_r0 = rc_bits & 1;
            const int has_r1 = (rc_bits >> 1) & 1;
            const int self_has = (rank_idx == 0) ? has_r0 : has_r1;
            const int peer_has = (peer_rank == 0) ? has_r0 : has_r1;
            const int self_recv_i = (rank_idx == 0) ? 0 : has_r0;
            const int peer_recv_i = (peer_rank == 0) ? 0 : has_r0;

            int peer_e = -1;
            float peer_w = 0.0f;
            if (peer_has and lane_idx < kNumTopk) {
                const int packed_exp = slm_mb[lane_idx >> 1];
                const int e = static_cast<int>(static_cast<int16_t>((lane_idx & 1) ? (static_cast<uint32_t>(packed_exp) >> 16)
                                                                                   : (static_cast<uint32_t>(packed_exp) & 0xffffu)));
                if (e >= expert_start_idx and e < expert_end_idx)
                    peer_e = e - expert_start_idx;
                if (recv_topk_weights != nullptr and topk_weights != nullptr)
                    peer_w = sycl::bit_cast<float>(slm_mb[kPackedIdxWords + lane_idx]);
            }

            const int t0_e = (rank_idx == 0) ? self_e : peer_e;
            const int t1_e = (rank_idx == 0) ? peer_e : self_e;
            int h0[kNumTopk], h1[kNumTopk];
#pragma unroll
            for (int k = 0; k < kNumTopk; ++k) {
                h0[k] = warp::exchange(t0_e, k);
                h1[k] = warp::exchange(t1_e, k);
            }

            auto query_expert_off = [&](const int q, int& out_cnt) -> int {
                int cnt_q = 0;
                int excl = 0;
#pragma unroll
                for (int k = 0; k < kNumTopk; ++k) {
                    const int e0 = h0[k];
                    if (e0 == q) {
                        cnt_q += 1;
                    } else if (e0 >= 0 and e0 < q) {
                        int c_e0 = 1;
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (h1[j] == e0)
                                c_e0 += 1;
                        excl += math::align(c_e0, kExpertAlignment);
                    }
                }
#pragma unroll
                for (int k = 0; k < kNumTopk; ++k) {
                    const int e1 = h1[k];
                    if (e1 == q) {
                        cnt_q += 1;
                    } else if (e1 >= 0 and e1 < q) {
                        bool in_h0 = false;
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (h0[j] == e1)
                                in_h0 = true;
                        if (not in_h0)
                            excl += math::align(1, kExpertAlignment);
                    }
                }
                out_cnt = cnt_q;
                return excl;
            };

            constexpr int kNumExpertWaves = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
            constexpr bool kSplitScatterAndMeta = (kNumWarps >= kSendWarps + kNumExpertWaves);

            if (not kSplitScatterAndMeta or warp_idx < kSendWarps) {
                int self_dst_row = -1;
                if (self_has and self_e >= 0) {
                    int dummy = 0;
                    const int off = query_expert_off(self_e, dummy);
                    int pos = 0;
                    if (rank_idx == 1) {
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (h0[j] == self_e)
                                pos += 1;
                    }
                    self_dst_row = off + pos;
                }
                int peer_dst_row = -1;
                if (peer_has and peer_e >= 0) {
                    int dummy = 0;
                    const int off = query_expert_off(peer_e, dummy);
                    int pos = 0;
                    if (peer_rank == 1) {
#pragma unroll
                        for (int j = 0; j < kNumTopk; ++j)
                            if (h0[j] == peer_e)
                                pos += 1;
                    }
                    peer_dst_row = off + pos;
                }

                auto* recv_x_int4 = static_cast<int4_t*>(recv_x);
                if (self_has and warp_idx < kSendWarps) {
                    const uint32_t hm = warp::gather(self_dst_row >= 0);
                    if (hm != 0) {
#pragma unroll
                        for (int b = 0; b < kMySendBlocks; ++b) {
                            const int blk = warp_idx + b * kSendWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s) {
                                for (uint32_t m = hm; m != 0; m &= m - 1) {
                                    const int row = warp::exchange(self_dst_row, static_cast<int>(sycl::ctz(m)));
                                    visa::st_epilogue_l2(recv_x_int4 + static_cast<int64_t>(row) * kNumHiddenInt4s + idx, self_x_regs[b]);
                                }
                            }
                        }
                    }
                }
                if (peer_has and warp_idx < kSendWarps) {
                    const uint32_t hm = warp::gather(peer_dst_row >= 0);
                    if (hm != 0) {
                        const auto* src_x_ptr = static_cast<const int4_t*>(comm_layout.get_token_x_ptr(buf_idx, peer_rank, 0));
#pragma unroll
                        for (int b = 0; b < kMySendBlocks; ++b) {
                            const int blk = warp_idx + b * kSendWarps;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s) {
                                const int4_t val = visa::ld_recv(src_x_ptr + idx);
                                for (uint32_t m = hm; m != 0; m &= m - 1) {
                                    const int row = warp::exchange(peer_dst_row, static_cast<int>(sycl::ctz(m)));
                                    visa::st_epilogue_l2(recv_x_int4 + static_cast<int64_t>(row) * kNumHiddenInt4s + idx, val);
                                }
                            }
                        }
                    }
                }

                // Metadata + weights + SF (warp 0 = self, warp 1 = peer)
                if (warp_idx == 0 and self_has) {
                    const int master = warp::get_master_lane_idx(warp::gather(self_dst_row >= 0));
                    if (lane_idx == 0) {
                        recv_src_metadata[self_recv_i * kMetadataStride + 0] = rank_idx * meta_token_stride;
                        recv_src_metadata[self_recv_i * kMetadataStride + 1] = rank_idx * kNumTopk + master;
                    }
                    if (lane_idx < kNumTopk) {
                        recv_src_metadata[self_recv_i * kMetadataStride + 2 + lane_idx] = self_dst_row;
                        if (recv_topk_weights != nullptr and self_dst_row >= 0)
                            recv_topk_weights[self_dst_row] = self_w;
                    }
                    if constexpr (kNumSFPacks > 0) {
                        const auto* src_sf_ptr = reinterpret_cast<const int*>(sf);
                        auto* recv_sf_i32 = reinterpret_cast<int*>(recv_sf);
                        const uint32_t hm = warp::gather(self_dst_row >= 0);
                        for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                            const int val = src_sf_ptr[k * sf_hidden_stride];
                            for (uint32_t m = hm; m != 0; m &= m - 1) {
                                const int row = warp::exchange(self_dst_row, static_cast<int>(sycl::ctz(m)));
                                recv_sf_i32[static_cast<int64_t>(row) * kNumSFPacks + k] = val;
                            }
                        }
                    }
                }
                if (warp_idx == 1 and peer_has) {
                    const int master = warp::get_master_lane_idx(warp::gather(peer_dst_row >= 0));
                    if (lane_idx == 0) {
                        recv_src_metadata[peer_recv_i * kMetadataStride + 0] = peer_rank * meta_token_stride;
                        recv_src_metadata[peer_recv_i * kMetadataStride + 1] = peer_rank * kNumTopk + master;
                    }
                    if (lane_idx < kNumTopk) {
                        recv_src_metadata[peer_recv_i * kMetadataStride + 2 + lane_idx] = peer_dst_row;
                        if (recv_topk_weights != nullptr and peer_dst_row >= 0)
                            recv_topk_weights[peer_dst_row] = peer_w;
                    }
                    if constexpr (kNumSFPacks > 0) {
                        const auto* src_sf_ptr = reinterpret_cast<const int*>(comm_layout.get_token_sf_ptr(buf_idx, peer_rank, 0));
                        auto* recv_sf_i32 = reinterpret_cast<int*>(recv_sf);
                        const uint32_t hm = warp::gather(peer_dst_row >= 0);
                        for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                            const int val = visa::ld_recv(src_sf_ptr + k);
                            for (uint32_t m = hm; m != 0; m &= m - 1) {
                                const int row = warp::exchange(peer_dst_row, static_cast<int>(sycl::ctz(m)));
                                recv_sf_i32[static_cast<int64_t>(row) * kNumSFPacks + k] = val;
                            }
                        }
                    }
                }
            }

            if (not kSplitScatterAndMeta or warp_idx >= kSendWarps) {
                const int meta_w = kSplitScatterAndMeta ? (warp_idx - kSendWarps) : warp_idx;
                const int meta_stride = kSplitScatterAndMeta ? (kNumWarps - kSendWarps) : kNumWarps;
                auto* host_exp_i32 = reinterpret_cast<int*>(host_workspace_layout.get_direct_ll_exp_host_expert_counts_ptr());
                constexpr int kTotalI32 = math::constexpr_ceil_div(kNumExpertsPerRank, 2);

                if (meta_w == 0 and lane_idx == 0) {
                    psum_num_recv_tokens_per_scaleup_rank[0] = has_r0;
                    psum_num_recv_tokens_per_scaleup_rank[1] = has_r0 + has_r1;
                }
                if constexpr (kWriteHostCounts) {
                    if (meta_w == 0 and lane_idx == 0) {
                        const uint32_t c0 = static_cast<uint32_t>(has_r0 + 1);
                        const uint32_t c1 = static_cast<uint32_t>(has_r1 + 1);
                        visa::st_relaxed_sys(reinterpret_cast<int4_t*>(host_workspace_layout.get_direct_ll_exp_host_rank_counts_ptr()),
                                             int4_t{c0 | (c1 << 16), 0u, 0u, 0u});
                    }
                }

                for (int w = meta_w; w < kNumExpertWaves; w += meta_stride) {
                    const int e = w * 32 + lane_idx;
                    int c = 0;
                    int excl = 0;
                    if (e < kNumExpertsPerRank) {
                        excl = query_expert_off(e, c);
                        num_unaligned_recv_tokens_per_expert[e] = c;
                        psum_num_recv_tokens_per_expert[e] = excl + c;
                        if (cumulative_local_expert_recv_stats != nullptr and c > 0)
                            atomic::add(cumulative_local_expert_recv_stats + e, c);
                    }
                    if constexpr (kWriteHostCounts) {
                        const int aligned_p1 = (e < kNumExpertsPerRank) ? (math::align(c, kExpertAlignment) + 1) : 0;
                        const int lo = warp::exchange(aligned_p1, (lane_idx < 16) ? (lane_idx * 2) : 0);
                        const int hi = warp::exchange(aligned_p1, (lane_idx < 16) ? (lane_idx * 2 + 1) : 0);
                        if (lane_idx < 16) {
                            const int word_idx = w * 16 + lane_idx;
                            if (word_idx < kTotalI32) {
                                const int packed = static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
                                visa::st_relaxed_sys(host_exp_i32 + word_idx, packed);
                            }
                        }
                    }
                }
            }
            return;
        }

        // Single-SM fast path for EP3..EP4 T=1
        constexpr bool kUseEP4T1SingleSM = (kNumRanks > 2) and (kNumRanks <= 4) and (kNumMaxTokensPerRank == 1) and (kNumTopk <= 10) and
            kPackMeta64 and (not kDoZeroPadding) and (kNumSMs == 1) and (kNumWarps >= 4);
        if constexpr (kUseEP4T1SingleSM) {
            constexpr int kSendWarps = (kNumWarps < kNumHiddenBlocks) ? kNumWarps : kNumHiddenBlocks;
            constexpr int kMetaSendWarp = (kNumWarps > kSendWarps) ? kSendWarps : (kSendWarps - 1);
            constexpr int kMySendBlocks = math::constexpr_ceil_div(kNumHiddenBlocks, kSendWarps);
            constexpr int kNumExpertWaves = math::constexpr_ceil_div(kNumExpertsPerRank, 32);

            uint64_t lane_peer_delta = 0;
            if (lane_idx < kNumRanks and lane_idx != rank_idx)
                lane_peer_delta = reinterpret_cast<uint64_t>(handle.lsa_peer_base_ptrs[lane_idx]) - handle.lsa_base_ptr;

            auto p_cnt = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumExpertsPerRank]>(item.get_group());
            auto p_off = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumExpertsPerRank]>(item.get_group());
            auto p_dst = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumRanks * 16]>(item.get_group());
            auto p_w = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kNumRanks * 16]>(item.get_group());
            auto p_rc = sycl::ext::oneapi::group_local_memory_for_overwrite<int[1]>(item.get_group());
            int* slm_cnt = *p_cnt;
            int* slm_off = *p_off;
            int* slm_dst = *p_dst;
            float* slm_w = *p_w;
            int* slm_rc = *p_rc;

            const bool has_tok = (num_tokens > 0);
            int self_e_raw = -1;
            int self_r = -1;
            float self_w = 0.0f;
            if (has_tok and lane_idx < kNumTopk) {
                self_e_raw = static_cast<int>(topk_idx[lane_idx]);
                self_r = self_e_raw >= 0 ? (self_e_raw / kNumExpertsPerRank) : -1;
                if (topk_weights != nullptr)
                    self_w = topk_weights[lane_idx];
            }
            const uint32_t rank_mask =
                has_tok ? sycl::reduce_over_group(warp::get_sub_group(), self_r >= 0 ? (1u << self_r) : 0u, sycl::bit_or<uint32_t>()) : 0u;
            const uint32_t remote_mask = rank_mask & ~(1u << rank_idx);
            const bool any_remote = (remote_mask != 0u);
            const int self_e = (self_e_raw >= expert_start_idx and self_e_raw < expert_end_idx) ? (self_e_raw - expert_start_idx) : -1;

            int4_t self_x_regs[kMySendBlocks];
            if (has_tok and warp_idx < kSendWarps) {
                const auto* src_hidden_ptr = static_cast<const int4_t*>(x);
#pragma unroll
                for (int b = 0; b < kMySendBlocks; ++b) {
                    const int blk = warp_idx + b * kSendWarps;
                    const int idx = blk * 32 + lane_idx;
                    if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                        self_x_regs[b] = src_hidden_ptr[idx];
                }
            }

            if constexpr (kNumWarps > kSendWarps + 1) {
                if (warp_idx > kMetaSendWarp) {
                    const int helper_tid = (warp_idx - (kMetaSendWarp + 1)) * 32 + lane_idx;
                    const int helper_threads = (kNumWarps - (kMetaSendWarp + 1)) * 32;
                    for (int e = helper_tid; e < kNumExpertsPerRank; e += helper_threads)
                        slm_cnt[e] = 0;
                }
            } else {
                for (int e = thread_idx; e < kNumExpertsPerRank; e += kNumWarps * 32)
                    slm_cnt[e] = 0;
            }

            if (any_remote and warp_idx < kSendWarps) {
                const uint64_t base_x_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_x_ptr(buf_idx, rank_idx, 0));
                for (uint32_t rm = remote_mask; rm != 0u; rm &= rm - 1u) {
                    const int dst_r = static_cast<int>(sycl::ctz(rm));
                    const uint64_t delta = warp::exchange(lane_peer_delta, dst_r);
                    auto* dst_x_ptr = reinterpret_cast<int4_t*>(base_x_addr + delta);
#pragma unroll
                    for (int b = 0; b < kMySendBlocks; ++b) {
                        const int blk = warp_idx + b * kSendWarps;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                            st_remote_i4(dst_x_ptr + idx, self_x_regs[b]);
                    }
                }
            }
            if (any_remote and warp_idx == kMetaSendWarp) {
                const int w_bits = sycl::bit_cast<int>(self_w);
                const int e0 = warp::exchange(self_e_raw, lane_idx < kPackedIdxWords ? (lane_idx * 2) : 0);
                const int e1_lane = (lane_idx < kPackedIdxWords and (lane_idx * 2 + 1) < kNumTopk) ? (lane_idx * 2 + 1) : 0;
                const int e1_raw = warp::exchange(self_e_raw, e1_lane);
                const int e1 = (lane_idx * 2 + 1 < kNumTopk) ? e1_raw : -1;
                const int w_lane = (lane_idx >= kPackedIdxWords and lane_idx < kPackedMetaWords) ? (lane_idx - kPackedIdxWords) : 0;
                const int w_word = warp::exchange(w_bits, w_lane);
                const int packed_word = (lane_idx < kPackedIdxWords)
                    ? static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e0))) |
                                       (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e1))) << 16))
                    : w_word;
                const uint64_t base_meta_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_meta_ptr(buf_idx, rank_idx, 0));
                const uint64_t base_sf_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_sf_ptr(buf_idx, rank_idx, 0));

                for (uint32_t rm = remote_mask; rm != 0u; rm &= rm - 1u) {
                    const int dst_r = static_cast<int>(sycl::ctz(rm));
                    const uint64_t delta = warp::exchange(lane_peer_delta, dst_r);
                    if constexpr (kNumSFPacks > 0) {
                        const auto* gmem_sf_ptr = reinterpret_cast<const int*>(sf);
                        auto* dst_sf_ptr = reinterpret_cast<int*>(base_sf_addr + delta);
                        for (int k = lane_idx; k < kNumSFPacks; k += 32)
                            st_remote_i32(dst_sf_ptr + k, gmem_sf_ptr[k * sf_hidden_stride]);
                    }
                    auto* dst_meta_ptr = reinterpret_cast<int*>(base_meta_addr + delta);
                    if (lane_idx < kPackedMetaWords)
                        st_remote_i32(dst_meta_ptr + lane_idx, packed_word);
                }
            }

            visa::sync_threads();

            if (warp_idx == 0) {
                if (any_remote) {
                    if constexpr (kUseUncachedRemote)
                        visa::fence_release_none_sys();
                    else
                        visa::fence_release_sys();
                }

                uint32_t lane_has = 0;
                if (lane_idx < kNumRanks) {
                    if (lane_idx == rank_idx) {
                        lane_has = (rank_mask >> rank_idx) & 1u;
                    } else {
                        const uint32_t rem_send = (rank_mask >> lane_idx) & 1u;
                        const uint64_t sig_val = (static_cast<uint64_t>(static_cast<uint32_t>(epoch)) << 32) | rem_send;
                        auto* local_sig_ptr = workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, 0) + rank_idx;
                        auto* dst_sig_ptr = reinterpret_cast<int64_t*>(reinterpret_cast<uint64_t>(local_sig_ptr) + lane_peer_delta);
                        visa::st_relaxed_sys(dst_sig_ptr, static_cast<int64_t>(sig_val));

                        const auto* src_sig_ptr =
                            reinterpret_cast<const int64_t*>(workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, 0) + lane_idx);
                        uint64_t observed = 0;
                        comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                            observed = static_cast<uint64_t>(visa::ld_volatile(src_sig_ptr));
                            const int peer_epoch = static_cast<int>(static_cast<uint32_t>(observed >> 32));
                            return static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0;
                        });
                        lane_has = static_cast<uint32_t>(observed & 1ull);
                    }
                }
                const uint32_t rc_bits = sycl::reduce_over_group(
                    warp::get_sub_group(), (lane_idx < kNumRanks and lane_has != 0u) ? (1u << lane_idx) : 0u, sycl::bit_or<uint32_t>());
                if (lane_idx == 0) {
                    slm_rc[0] = static_cast<int>(rc_bits);
                    atomic::st_relaxed(workspace_layout.get_direct_ll_exp_epoch_ptr(), epoch);
                }

                visa::sync_warp();
                visa::fence_acquire_sys();

                int local_e[kNumRanks];
                int local_pos[kNumRanks];
#pragma unroll
                for (int r = 0; r < kNumRanks; ++r) {
                    local_e[r] = -1;
                    local_pos[r] = 0;
                    if (((rc_bits >> r) & 1u) != 0u) {
                        if (r == rank_idx) {
                            local_e[r] = self_e;
                            if (lane_idx < kNumTopk)
                                slm_w[r * 16 + lane_idx] = self_w;
                        } else {
                            const auto* src_meta = comm_layout.get_token_meta_ptr(buf_idx, r, 0);
                            const int word = (lane_idx < kPackedMetaWords) ? visa::ld_recv(src_meta + lane_idx) : 0;
                            const int packed_exp = warp::exchange(word, (lane_idx < kNumTopk) ? (lane_idx >> 1) : 0);
                            const int w_word = warp::exchange(word, (lane_idx < kNumTopk) ? (kPackedIdxWords + lane_idx) : 0);
                            if (lane_idx < kNumTopk) {
                                const int e =
                                    static_cast<int>(static_cast<int16_t>((lane_idx & 1) ? (static_cast<uint32_t>(packed_exp) >> 16)
                                                                                         : (static_cast<uint32_t>(packed_exp) & 0xffffu)));
                                if (e >= expert_start_idx and e < expert_end_idx)
                                    local_e[r] = e - expert_start_idx;
                                slm_w[r * 16 + lane_idx] = sycl::bit_cast<float>(w_word);
                            }
                        }
                        if (local_e[r] >= 0) {
                            const int prev = slm_cnt[local_e[r]];
                            local_pos[r] = prev;
                            slm_cnt[local_e[r]] = prev + 1;
                        }
                    }
                    visa::sync_warp();
                }

                int running_off = 0;
                for (int base = 0; base < kNumExpertsPerRank; base += 32) {
                    const int e = base + lane_idx;
                    const int c = (e < kNumExpertsPerRank) ? slm_cnt[e] : 0;
                    const int aligned_c = math::align(c, kExpertAlignment);
                    const int excl = sycl::exclusive_scan_over_group(warp::get_sub_group(), aligned_c, sycl::plus<int>());
                    if (e < kNumExpertsPerRank)
                        slm_off[e] = running_off + excl;
                    running_off += warp::exchange(excl + aligned_c, 31);
                }
                visa::sync_warp();

#pragma unroll
                for (int r = 0; r < kNumRanks; ++r) {
                    if (lane_idx < kNumTopk)
                        slm_dst[r * 16 + lane_idx] = (local_e[r] >= 0) ? (slm_off[local_e[r]] + local_pos[r]) : -1;
                }
            }

            visa::sync_threads();

            const uint32_t rc_bits = static_cast<uint32_t>(slm_rc[0]);
            constexpr bool kSplitScatterAndMeta = (kNumWarps >= kSendWarps + kNumExpertWaves);

            if (not kSplitScatterAndMeta or warp_idx < kSendWarps) {
                auto* recv_x_int4 = static_cast<int4_t*>(recv_x);
                if (warp_idx < kSendWarps) {
#pragma unroll
                    for (int r = 0; r < kNumRanks; ++r) {
                        if (((rc_bits >> r) & 1u) == 0u)
                            continue;
                        const int dst_r = (lane_idx < kNumTopk) ? slm_dst[r * 16 + lane_idx] : -1;
                        const uint32_t hm = warp::gather(dst_r >= 0);
                        if (hm == 0)
                            continue;
                        if (r == rank_idx) {
#pragma unroll
                            for (int b = 0; b < kMySendBlocks; ++b) {
                                const int blk = warp_idx + b * kSendWarps;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s) {
                                    for (uint32_t m = hm; m != 0; m &= m - 1) {
                                        const int row = warp::exchange(dst_r, static_cast<int>(sycl::ctz(m)));
                                        visa::st_epilogue_l2(recv_x_int4 + static_cast<int64_t>(row) * kNumHiddenInt4s + idx,
                                                             self_x_regs[b]);
                                    }
                                }
                            }
                        } else {
                            const auto* src_x_ptr = static_cast<const int4_t*>(comm_layout.get_token_x_ptr(buf_idx, r, 0));
#pragma unroll
                            for (int b = 0; b < kMySendBlocks; ++b) {
                                const int blk = warp_idx + b * kSendWarps;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s) {
                                    const int4_t val = visa::ld_recv(src_x_ptr + idx);
                                    for (uint32_t m = hm; m != 0; m &= m - 1) {
                                        const int row = warp::exchange(dst_r, static_cast<int>(sycl::ctz(m)));
                                        visa::st_epilogue_l2(recv_x_int4 + static_cast<int64_t>(row) * kNumHiddenInt4s + idx, val);
                                    }
                                }
                            }
                        }
                    }
                }

                if (warp_idx < kNumRanks) {
                    const int r = warp_idx;
                    if (((rc_bits >> r) & 1u) != 0u) {
                        const int recv_i = static_cast<int>(sycl::popcount(rc_bits & ((1u << r) - 1u)));
                        const int dst_r = (lane_idx < kNumTopk) ? slm_dst[r * 16 + lane_idx] : -1;
                        const uint32_t hm = warp::gather(dst_r >= 0);
                        const int master = warp::get_master_lane_idx(hm);
                        if (lane_idx == 0) {
                            recv_src_metadata[recv_i * kMetadataStride + 0] = r * meta_token_stride;
                            recv_src_metadata[recv_i * kMetadataStride + 1] = r * kNumTopk + master;
                        }
                        if (lane_idx < kNumTopk) {
                            recv_src_metadata[recv_i * kMetadataStride + 2 + lane_idx] = dst_r;
                            if (recv_topk_weights != nullptr and dst_r >= 0)
                                recv_topk_weights[dst_r] = slm_w[r * 16 + lane_idx];
                        }
                        if constexpr (kNumSFPacks > 0) {
                            auto* recv_sf_i32 = reinterpret_cast<int*>(recv_sf);
                            if (r == rank_idx) {
                                const auto* src_sf_ptr = reinterpret_cast<const int*>(sf);
                                for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                                    const int val = src_sf_ptr[k * sf_hidden_stride];
                                    for (uint32_t m = hm; m != 0; m &= m - 1) {
                                        const int row = warp::exchange(dst_r, static_cast<int>(sycl::ctz(m)));
                                        recv_sf_i32[static_cast<int64_t>(row) * kNumSFPacks + k] = val;
                                    }
                                }
                            } else {
                                const auto* src_sf_ptr = reinterpret_cast<const int*>(comm_layout.get_token_sf_ptr(buf_idx, r, 0));
                                for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                                    const int val = visa::ld_recv(src_sf_ptr + k);
                                    for (uint32_t m = hm; m != 0; m &= m - 1) {
                                        const int row = warp::exchange(dst_r, static_cast<int>(sycl::ctz(m)));
                                        recv_sf_i32[static_cast<int64_t>(row) * kNumSFPacks + k] = val;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (not kSplitScatterAndMeta or warp_idx >= kSendWarps) {
                const int meta_w = kSplitScatterAndMeta ? (warp_idx - kSendWarps) : warp_idx;
                const int meta_stride = kSplitScatterAndMeta ? (kNumWarps - kSendWarps) : kNumWarps;
                auto* host_exp_i32 = reinterpret_cast<int*>(host_workspace_layout.get_direct_ll_exp_host_expert_counts_ptr());
                constexpr int kTotalI32 = math::constexpr_ceil_div(kNumExpertsPerRank, 2);

                if (meta_w == 0 and lane_idx < kNumRanks) {
                    const int psum_r = static_cast<int>(sycl::popcount(rc_bits & ((2u << lane_idx) - 1u)));
                    psum_num_recv_tokens_per_scaleup_rank[lane_idx] = psum_r;
                }
                if constexpr (kWriteHostCounts) {
                    if (meta_w == 0 and lane_idx == 0) {
                        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
                        for (int r = 0; r < kNumRanks; ++r) {
                            const uint32_t cr = ((rc_bits >> r) & 1u) + 1u;
                            if (r < 2)
                                w0 |= (cr << (r * 16));
                            else
                                w1 |= (cr << ((r - 2) * 16));
                        }
                        visa::st_relaxed_sys(reinterpret_cast<int4_t*>(host_workspace_layout.get_direct_ll_exp_host_rank_counts_ptr()),
                                             int4_t{w0, w1, 0u, 0u});
                    }
                }

                for (int w = meta_w; w < kNumExpertWaves; w += meta_stride) {
                    const int e = w * 32 + lane_idx;
                    const int c = (e < kNumExpertsPerRank) ? slm_cnt[e] : 0;
                    if (e < kNumExpertsPerRank) {
                        num_unaligned_recv_tokens_per_expert[e] = c;
                        psum_num_recv_tokens_per_expert[e] = slm_off[e] + c;
                        if (cumulative_local_expert_recv_stats != nullptr and c > 0)
                            atomic::add(cumulative_local_expert_recv_stats + e, c);
                    }
                    if constexpr (kWriteHostCounts) {
                        const int aligned_p1 = (e < kNumExpertsPerRank) ? (math::align(c, kExpertAlignment) + 1) : 0;
                        const int lo = warp::exchange(aligned_p1, (lane_idx < 16) ? (lane_idx * 2) : 0);
                        const int hi = warp::exchange(aligned_p1, (lane_idx < 16) ? (lane_idx * 2 + 1) : 0);
                        if (lane_idx < 16) {
                            const int word_idx = w * 16 + lane_idx;
                            if (word_idx < kTotalI32) {
                                const int packed = static_cast<int>(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
                                visa::st_relaxed_sys(host_exp_i32 + word_idx, packed);
                            }
                        }
                    }
                }
            }
            return;
        }

        // Allocate work-group SLM uniformly across all work-items
        int* slm_expert_counts = nullptr;
        int* slm_expert_offsets = nullptr;
        uint64_t* slm_valid_mask = nullptr;
        int* slm_psum_rank = nullptr;
        if constexpr (kNumSMs == 1) {
            auto p_cnt = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumExpertsPerRank]>(item.get_group());
            auto p_off = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumExpertsPerRank]>(item.get_group());
            auto p_vm = sycl::ext::oneapi::group_local_memory_for_overwrite<uint64_t[kNumRanks]>(item.get_group());
            auto p_pr = sycl::ext::oneapi::group_local_memory_for_overwrite<int[kNumRanks]>(item.get_group());
            slm_expert_counts = *p_cnt;
            slm_expert_offsets = *p_off;
            slm_valid_mask = *p_vm;
            slm_psum_rank = *p_pr;

            // Non-sender warps (or all warps when single warp) zero SLM expert counters before Phase 3
            if constexpr (kNumWarps > kSendWarpsPerSM) {
                if (warp_idx >= kSendWarpsPerSM) {
                    const int helper_tid = (warp_idx - kSendWarpsPerSM) * 32 + lane_idx;
                    const int helper_threads = (kNumWarps - kSendWarpsPerSM) * 32;
                    for (int e = helper_tid; e < kNumExpertsPerRank; e += helper_threads)
                        slm_expert_counts[e] = 0;
                }
            } else {
                for (int e = thread_idx; e < kNumExpertsPerRank; e += kNumWarps * 32)
                    slm_expert_counts[e] = 0;
            }
        }

        uint64_t* slm_send_masks = nullptr;
        if constexpr (not kLargeTokens and kSendWarpsPerSM > 1) {
            auto p_sm = sycl::ext::oneapi::group_local_memory_for_overwrite<uint64_t[kSendWarpsPerSM * kNumRanks]>(item.get_group());
            slm_send_masks = *p_sm;
        }
        uint32_t* slm_large_send_masks = nullptr;
        if constexpr (kLargeTokens) {
            auto p_lsm = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[kNumRanks * kNumMaskWords]>(item.get_group());
            slm_large_send_masks = *p_lsm;
            for (int idx = thread_idx; idx < kNumRanks * kNumMaskWords; idx += kNumWarps * 32)
                slm_large_send_masks[idx] = 0u;
            visa::sync_threads();
        }

        // Cache remote peer symmetric base deltas once for sender warps (and SM warp 0)
        uint64_t lane_peer_delta = 0;
        if ((warp_idx < kSendWarpsPerSM or warp_idx == 0) and lane_idx < kNumRanks and lane_idx != rank_idx)
            lane_peer_delta = reinterpret_cast<uint64_t>(handle.lsa_peer_base_ptrs[lane_idx]) - handle.lsa_base_ptr;

        // =========================================================================
        // Phase 1: Direct P2P Send to REMOTE peers only
        // =========================================================================
        uint64_t lane_peer_mask = 0;
        bool has_remote_writes = false;

        if (warp_idx < kSendWarpsPerSM) {
            const int send_warp_id = sm_idx * kSendWarpsPerSM + warp_idx;
            const int send_token_group = send_warp_id / kSendWarpsPerToken;
            const int send_sub_warp = send_warp_id % kSendWarpsPerToken;
            const bool send_active = (send_token_group < kSendTokenGroups);
            const bool does_hidden = send_active and (send_sub_warp < kNumHiddenBlocks);
            const bool does_meta = send_active and (send_sub_warp == kSendMetaSubWarp);
            const bool does_mask = send_active and (send_sub_warp == 0);

            if (send_active) {
                for (int token_idx = send_token_group; token_idx < num_tokens; token_idx += kSendTokenGroups) {
                    const int64_t token_i64_idx = token_idx;
                    int dst_expert_idx = -1;
                    int dst_rank_idx = -1;
                    float weight = 0.0f;
                    if (lane_idx < kNumTopk) {
                        dst_expert_idx = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                        dst_rank_idx = dst_expert_idx >= 0 ? (dst_expert_idx / kNumExpertsPerRank) : -1;
                        if (does_meta and topk_weights != nullptr)
                            weight = topk_weights[token_idx * kNumTopk + lane_idx];
                    }

                    const uint32_t rank_mask = sycl::reduce_over_group(
                        warp::get_sub_group(), dst_rank_idx >= 0 ? (1u << dst_rank_idx) : 0u, sycl::bit_or<uint32_t>());
                    if (rank_mask == 0)
                        continue;

                    if (does_mask and lane_idx < kNumRanks and ((rank_mask >> lane_idx) & 1u)) {
                        if constexpr (kLargeTokens) {
                            const int w_idx = token_idx >> 5;
                            const uint32_t bit = 1u << (token_idx & 31);
                            atomic::local_ref_t<uint32_t>(slm_large_send_masks[lane_idx * kNumMaskWords + w_idx]).fetch_or(bit);
                        } else {
                            lane_peer_mask |= (1ull << token_idx);
                        }
                    }

                    const uint32_t remote_mask = rank_mask & ~(1u << rank_idx);
                    if (remote_mask == 0 or (not does_hidden and not does_meta))
                        continue;
                    has_remote_writes = true;

                    // Rotate peer traversal order by `(rank_idx + 1 + send_warp_id) % kNumRanks` to avoid
                    // cross-rank incast and multi-warp single-peer PCIe egress contention across all T / EP sizes.
                    const int peer_rot = (rank_idx + 1 + send_warp_id) % kNumRanks;
                    const uint32_t full_rank_bits = (kNumRanks == 32) ? 0xffffffffu : ((1u << kNumRanks) - 1u);
                    const uint32_t rot_remote_mask = ((remote_mask >> peer_rot) | (remote_mask << (kNumRanks - peer_rot))) & full_rank_bits;
                    auto rot_to_rank = [&](const int& bit_idx) {
                        const int sum = bit_idx + peer_rot;
                        return (sum >= kNumRanks) ? (sum - kNumRanks) : sum;
                    };

                    // Hidden payload (batch-loaded to prevent inline-asm clobber serialization)
                    if (does_hidden) {
                        const auto* src_hidden_ptr = math::advance_ptr<int4_t>(x, token_i64_idx * kNumHiddenBytes);
                        const uint64_t base_x_addr = reinterpret_cast<uint64_t>(comm_layout.get_token_x_ptr(buf_idx, rank_idx, token_idx));
                        for (int b0 = 0; b0 < kMySendHiddenBlocks; b0 += kLoadBatch) {
                            int4_t vals[kLoadBatch];
#pragma unroll
                            for (int b = 0; b < kLoadBatch; ++b) {
                                const int blk = send_sub_warp + (b0 + b) * kSendWarpsPerToken;
                                const int idx = blk * 32 + lane_idx;
                                if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                                    vals[b] = src_hidden_ptr[idx];
                            }
                            for (uint32_t m = rot_remote_mask; m != 0; m &= m - 1) {
                                const int r = rot_to_rank(static_cast<int>(sycl::ctz(m)));
                                auto* dst = reinterpret_cast<int4_t*>(base_x_addr + warp::exchange(lane_peer_delta, r));
#pragma unroll
                                for (int b = 0; b < kLoadBatch; ++b) {
                                    const int blk = send_sub_warp + (b0 + b) * kSendWarpsPerToken;
                                    const int idx = blk * 32 + lane_idx;
                                    if (blk < kNumHiddenBlocks and idx < kNumHiddenInt4s)
                                        st_remote_i4(dst + idx, vals[b]);
                                }
                            }
                        }
                    }

                    // Scale factors + packed 64B metadata (`topk_idx` + `topk_weights`)
                    if (does_meta) {
                        if constexpr (kNumSFPacks > 0) {
                            EP_STATIC_ASSERT(sizeof(sf_pack_t) == sizeof(int), "Unaligned SF element type");
                            const auto* gmem_sf_ptr = math::advance_ptr<int>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                            const uint64_t base_sf_addr =
                                reinterpret_cast<uint64_t>(comm_layout.get_token_sf_ptr(buf_idx, rank_idx, token_idx));
                            for (int k0 = 0; k0 < kNumSFPacks; k0 += 32) {
                                const int k = k0 + lane_idx;
                                const int val = k < kNumSFPacks ? gmem_sf_ptr[k * sf_hidden_stride] : 0;
                                for (uint32_t m = rot_remote_mask; m != 0; m &= m - 1) {
                                    const int r = rot_to_rank(static_cast<int>(sycl::ctz(m)));
                                    const uint64_t delta = warp::exchange(lane_peer_delta, r);
                                    if (k < kNumSFPacks)
                                        st_remote_i32(reinterpret_cast<int*>(base_sf_addr + delta) + k, val);
                                }
                            }
                        }

                        const int w_bits = sycl::bit_cast<int>(weight);
                        const uint64_t base_meta_addr =
                            reinterpret_cast<uint64_t>(comm_layout.get_token_meta_ptr(buf_idx, rank_idx, token_idx));
                        if constexpr (kPackMeta64) {
                            const int e0 = warp::exchange(dst_expert_idx, lane_idx < kPackedIdxWords ? (lane_idx * 2) : 0);
                            const int e1_lane = (lane_idx < kPackedIdxWords and (lane_idx * 2 + 1) < kNumTopk) ? (lane_idx * 2 + 1) : 0;
                            const int e1_raw = warp::exchange(dst_expert_idx, e1_lane);
                            const int e1 = (lane_idx * 2 + 1 < kNumTopk) ? e1_raw : -1;
                            const int w_lane =
                                (lane_idx >= kPackedIdxWords and lane_idx < kPackedMetaWords) ? (lane_idx - kPackedIdxWords) : 0;
                            const int w_word = warp::exchange(w_bits, w_lane);
                            const int packed_word = (lane_idx < kPackedIdxWords)
                                ? static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e0))) |
                                                   (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(e1))) << 16))
                                : w_word;
                            for (uint32_t m = rot_remote_mask; m != 0; m &= m - 1) {
                                const int r = rot_to_rank(static_cast<int>(sycl::ctz(m)));
                                const uint64_t delta = warp::exchange(lane_peer_delta, r);
                                if (lane_idx < kPackedMetaWords)
                                    st_remote_i32(reinterpret_cast<int*>(base_meta_addr + delta) + lane_idx, packed_word);
                            }
                        } else {
                            const uint64_t base_w_addr =
                                reinterpret_cast<uint64_t>(comm_layout.get_token_meta_weights_ptr(buf_idx, rank_idx, token_idx));
                            for (uint32_t m = rot_remote_mask; m != 0; m &= m - 1) {
                                const int r = rot_to_rank(static_cast<int>(sycl::ctz(m)));
                                const uint64_t delta = warp::exchange(lane_peer_delta, r);
                                if (lane_idx < kNumTopk) {
                                    st_remote_i32(reinterpret_cast<int*>(base_meta_addr + delta) + lane_idx, dst_expert_idx);
                                    if (topk_weights != nullptr)
                                        st_remote_i32(reinterpret_cast<int*>(base_w_addr + delta) + lane_idx, w_bits);
                                }
                            }
                        }
                    }
                }
            }
        }

        // =========================================================================
        // Phase 2: Release Fence + SM Tail Rendezvous + Packed 64-bit / Multi-Word Signal & Poll
        // =========================================================================
        // Hierarchical release:
        //   - On an Xe-Core, all sender warps share the same LSC egress queue: after `sync_threads()`,
        //     a single warp-0 fence (`none.sysrel` for `uc.uc`, `evict.gpu` for multi-SM cached, or
        //     `evict.sysrel` for single-SM cached) orders all sender warps' writes on that SM, avoiding
        //     concurrent multi-warp release-fence serialization.
        constexpr bool kSingleFencePerSM = (kSendWarpsPerSM > 1);
        constexpr bool kUseHierarchicalSysRelease = (kNumRanks > 1) and (kNumSMs > 1) and (not kUseUncachedRemote);
        if constexpr (kNumRanks > 1 and not kSingleFencePerSM) {
            if (warp_idx < kSendWarpsPerSM and has_remote_writes) {
                if constexpr (kUseUncachedRemote)
                    visa::fence_release_none_sys();
                else if constexpr (kUseHierarchicalSysRelease)
                    visa::fence_release_gpu();
                else
                    visa::fence_release_sys();
            }
        }

        uint64_t final_peer_mask = lane_peer_mask;
        if constexpr (kLargeTokens) {
            if constexpr (kNumWarps > 1)
                visa::sync_threads();
            if constexpr (kNumRanks > 1 and kSingleFencePerSM) {
                if (warp_idx == 0) {
                    bool sm_has_remote = false;
                    for (int r = 0; r < kNumRanks; ++r) {
                        if (r == rank_idx)
                            continue;
                        for (int w = lane_idx; w < kNumMaskWords; w += 32) {
                            if (slm_large_send_masks[r * kNumMaskWords + w] != 0u)
                                sm_has_remote = true;
                        }
                    }
                    if (sycl::any_of_group(warp::get_sub_group(), sm_has_remote)) {
                        if constexpr (kUseUncachedRemote)
                            visa::fence_release_none_sys();
                        else if constexpr (kUseHierarchicalSysRelease)
                            visa::fence_release_gpu();
                        else
                            visa::fence_release_sys();
                    }
                }
            }
        } else if constexpr (kSendWarpsPerSM > 1) {
            if (warp_idx < kSendWarpsPerSM and lane_idx < kNumRanks)
                slm_send_masks[warp_idx * kNumRanks + lane_idx] = lane_peer_mask;
            visa::sync_threads();

            if (warp_idx == 0 and lane_idx < kNumRanks) {
                uint64_t reduced = 0;
#pragma unroll
                for (int w = 0; w < kSendWarpsPerSM; ++w)
                    reduced |= slm_send_masks[w * kNumRanks + lane_idx];
                final_peer_mask = reduced;
            }
            if constexpr (kNumRanks > 1 and kSingleFencePerSM) {
                if (warp_idx == 0) {
                    const bool sm_has_remote =
                        sycl::any_of_group(warp::get_sub_group(), lane_idx < kNumRanks and lane_idx != rank_idx and final_peer_mask != 0);
                    if (sm_has_remote) {
                        if constexpr (kUseUncachedRemote)
                            visa::fence_release_none_sys();
                        else if constexpr (kUseHierarchicalSysRelease)
                            visa::fence_release_gpu();
                        else
                            visa::fence_release_sys();
                    }
                }
            }
        }

        if (warp_idx == 0) {
            int is_last_sm = 1;
            if constexpr (kNumSMs > 1) {
                if constexpr (kLargeTokens) {
                    for (int r = 0; r < kNumRanks; ++r) {
                        for (int w = lane_idx; w < kNumMaskWords; w += 32) {
                            const uint32_t w_val = slm_large_send_masks[r * kNumMaskWords + w];
                            if (w_val != 0u)
                                atomic::fetch_or(workspace_layout.get_direct_ll_exp_local_peer_mask_words_ptr(r) + w, w_val);
                        }
                    }
                } else {
                    if (lane_idx < kNumRanks and final_peer_mask != 0)
                        atomic::fetch_or(workspace_layout.get_direct_ll_exp_local_peer_mask_ptr() + lane_idx, final_peer_mask);
                }
                visa::sync_warp();

                is_last_sm = 0;
                if (lane_idx == 0) {
                    const int prev = atomic::add_acq_rel(workspace_layout.get_direct_ll_exp_done_sms_ptr(), 1);
                    if (prev == kNumSMs - 1) {
                        atomic::st_relaxed(workspace_layout.get_direct_ll_exp_done_sms_ptr(), 0);
                        is_last_sm = 1;
                    }
                }
                is_last_sm = warp::exchange(is_last_sm, 0);
            }

            if (is_last_sm) {
                int lane_recv_cnt = 0;
                if constexpr (kLargeTokens) {
                    // Send full `kNumMaskWords` bitmask to each remote peer (uncached sys), record self words locally
                    for (int r = 0; r < kNumRanks; ++r) {
                        if (r == rank_idx) {
                            int self_lane_cnt = 0;
                            for (int w = lane_idx; w < kNumMaskWords; w += 32) {
                                uint32_t w_val = 0u;
                                if constexpr (kNumSMs > 1) {
                                    auto* lp = workspace_layout.get_direct_ll_exp_local_peer_mask_words_ptr(r) + w;
                                    w_val = atomic::ld_relaxed(lp);
                                    if (w_val != 0u)
                                        atomic::st_relaxed<uint32_t>(lp, 0u);
                                } else {
                                    w_val = slm_large_send_masks[r * kNumMaskWords + w];
                                }
                                atomic::st_relaxed(workspace_layout.get_direct_ll_exp_recv_mask_words_ptr(rank_idx) + w, w_val);
                                self_lane_cnt += static_cast<int>(sycl::popcount(w_val));
                            }
                            const int self_cnt = warp::reduce_add(self_lane_cnt);
                            if (lane_idx == rank_idx)
                                lane_recv_cnt = self_cnt;
                        } else if constexpr (kNumRanks > 1) {
                            const uint64_t peer_delta = warp::exchange(lane_peer_delta, r);
                            for (int w = lane_idx; w < kNumMaskWords; w += 32) {
                                uint32_t w_val = 0u;
                                if constexpr (kNumSMs > 1) {
                                    auto* lp = workspace_layout.get_direct_ll_exp_local_peer_mask_words_ptr(r) + w;
                                    w_val = atomic::ld_relaxed(lp);
                                    if (w_val != 0u)
                                        atomic::st_relaxed<uint32_t>(lp, 0u);
                                } else {
                                    w_val = slm_large_send_masks[r * kNumMaskWords + w];
                                }
                                auto* local_dst = workspace_layout.get_direct_ll_exp_peer_mask_words_ptr(buf_idx, rank_idx) + w;
                                auto* remote_dst = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_dst) + peer_delta);
                                visa::st_relaxed_sys(remote_dst, static_cast<int>(w_val));
                            }
                        }
                    }

                    if constexpr (kNumRanks > 1) {
                        // Order cached L2 evictions (`evict.sysrel`) and uncached mask-word stores before publishing the peer epoch flag
                        if constexpr (kUseHierarchicalSysRelease)
                            visa::fence_release_sys();
                        else
                            visa::fence_release_none_sys();
                        if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                            auto* local_done_ptr = workspace_layout.get_direct_ll_exp_peer_done_epoch_ptr(buf_idx) + rank_idx;
                            auto* dst_done_ptr = reinterpret_cast<int*>(reinterpret_cast<uint64_t>(local_done_ptr) + lane_peer_delta);
                            visa::st_relaxed_sys(dst_done_ptr, epoch);
                        }
                        if (lane_idx < kNumRanks and lane_idx != rank_idx) {
                            const auto* src_done_ptr = workspace_layout.get_direct_ll_exp_peer_done_epoch_ptr(buf_idx) + lane_idx;
                            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                                const int peer_epoch = visa::ld_volatile(src_done_ptr);
                                if (static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0)
                                    return true;
                                if (is_last_check) {
                                    sycl::ext::oneapi::experimental::printf(
                                        "DeepEP direct_ll_dispatch_expanded (large) timeout, rank: %d, peer: %d, "
                                        "peer_epoch: %d, expected: %d\n",
                                        rank_idx,
                                        lane_idx,
                                        peer_epoch,
                                        epoch);
                                }
                                return false;
                            });
                        }
                        visa::sync_warp();

                        // Copy received remote bitmask words into L3 scratch via uncached `ld_volatile`
                        // (avoids full L1 invalidation `fence_acquire_sys()`).
                        for (int r = 0; r < kNumRanks; ++r) {
                            if (r == rank_idx)
                                continue;
                            int r_lane_cnt = 0;
                            for (int w = lane_idx; w < kNumMaskWords; w += 32) {
                                const auto* src_w =
                                    reinterpret_cast<const int*>(workspace_layout.get_direct_ll_exp_peer_mask_words_ptr(buf_idx, r) + w);
                                const uint32_t w_val = static_cast<uint32_t>(visa::ld_volatile(src_w));
                                atomic::st_relaxed(workspace_layout.get_direct_ll_exp_recv_mask_words_ptr(r) + w, w_val);
                                r_lane_cnt += static_cast<int>(sycl::popcount(w_val));
                            }
                            const int r_cnt = warp::reduce_add(r_lane_cnt);
                            if (lane_idx == r)
                                lane_recv_cnt = r_cnt;
                        }
                    }

                    const int lane_psum_rank = warp::warp_inclusive_sum(lane_recv_cnt, lane_idx);
                    if (lane_idx < kNumRanks) {
                        psum_num_recv_tokens_per_scaleup_rank[lane_idx] = lane_psum_rank;
                        if constexpr (kNumSMs == 1)
                            slm_psum_rank[lane_idx] = lane_psum_rank;
                        atomic::st_relaxed(workspace_layout.get_direct_ll_exp_psum_rank_ptr() + lane_idx, lane_psum_rank);
                    }
                    if (lane_idx == 0)
                        atomic::st_relaxed(workspace_layout.get_direct_ll_exp_epoch_ptr(), epoch);
                    visa::sync_warp();

                    if constexpr (kNumSMs > 1) {
                        if (lane_idx == 0)
                            atomic::st_release(workspace_layout.get_direct_ll_exp_ready_epoch1_ptr(), epoch);
                    }
                } else {
                    if constexpr (kNumSMs > 1) {
                        if (lane_idx < kNumRanks) {
                            auto* local_mask_ptr = workspace_layout.get_direct_ll_exp_local_peer_mask_ptr() + lane_idx;
                            final_peer_mask = atomic::ld_relaxed(local_mask_ptr);
                            atomic::st_relaxed<uint64_t>(local_mask_ptr, 0ull);
                        }
                    }

                    const uint64_t self_valid_mask = warp::exchange(final_peer_mask, rank_idx);
                    const int sig_word_idx = (kNeedHiSignal and lane_idx >= kNumRanks) ? 1 : 0;
                    const int sig_peer = lane_idx - sig_word_idx * kNumRanks;
                    const int sig_src_lane = sig_peer < kNumRanks ? sig_peer : 0;
                    const uint64_t sig_full_mask = kNeedHiSignal ? warp::exchange(final_peer_mask, sig_src_lane) : final_peer_mask;
                    const uint64_t sig_peer_delta = kNeedHiSignal ? warp::exchange(lane_peer_delta, sig_src_lane) : lane_peer_delta;
                    const uint32_t sig_mask_word = sig_word_idx == 0 ? static_cast<uint32_t>(sig_full_mask & 0xffffffffull)
                                                                     : static_cast<uint32_t>(sig_full_mask >> 32);
                    const uint64_t sig_epoch_hi = static_cast<uint64_t>(static_cast<uint32_t>(epoch)) << 32;

                    uint32_t recv_mask_word = 0;
                    if constexpr (kNumRanks > 1) {
                        if constexpr (kUseHierarchicalSysRelease)
                            visa::fence_release_sys();
                        if (lane_idx < kNumSignalLanes and sig_peer != rank_idx) {
                            auto* local_sig_ptr = workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, sig_word_idx) + rank_idx;
                            auto* dst_sig_ptr = reinterpret_cast<int64_t*>(reinterpret_cast<uint64_t>(local_sig_ptr) + sig_peer_delta);
                            visa::st_relaxed_sys(dst_sig_ptr, static_cast<int64_t>(sig_epoch_hi | static_cast<uint64_t>(sig_mask_word)));
                        }

                        if (lane_idx < kNumSignalLanes and sig_peer != rank_idx) {
                            const auto* src_sig_ptr = reinterpret_cast<const int64_t*>(
                                workspace_layout.get_direct_ll_exp_peer_signal_ptr(buf_idx, sig_word_idx) + sig_peer);
                            uint64_t observed = 0;
                            comm::timeout_while<kNumTimeoutCycles>([&](const bool& is_last_check) {
                                observed = static_cast<uint64_t>(visa::ld_volatile(src_sig_ptr));
                                const int peer_epoch = static_cast<int>(static_cast<uint32_t>(observed >> 32));
                                if (static_cast<int>(static_cast<unsigned>(peer_epoch) - static_cast<unsigned>(epoch)) >= 0)
                                    return true;
                                if (is_last_check) {
                                    sycl::ext::oneapi::experimental::printf(
                                        "DeepEP direct_ll_dispatch_expanded timeout, rank: %d, peer: %d, word: %d, "
                                        "peer_epoch: %d, expected: %d\n",
                                        rank_idx,
                                        sig_peer,
                                        sig_word_idx,
                                        peer_epoch,
                                        epoch);
                                }
                                return false;
                            });
                            recv_mask_word = static_cast<uint32_t>(observed & 0xffffffffull);
                        }
                        visa::sync_warp();
                    }

                    uint32_t recv_mask_hi = 0;
                    if constexpr (kNeedHiSignal) {
                        const int hi_lane = lane_idx < kNumRanks ? (lane_idx + kNumRanks) : 0;
                        recv_mask_hi = warp::exchange(recv_mask_word, hi_lane);
                    }

                    uint64_t lane_recv_mask = 0;
                    if (lane_idx < kNumRanks) {
                        lane_recv_mask = (lane_idx == rank_idx)
                            ? self_valid_mask
                            : ((static_cast<uint64_t>(recv_mask_hi) << 32) | static_cast<uint64_t>(recv_mask_word));
                    }
                    lane_recv_cnt = (lane_idx < kNumRanks) ? static_cast<int>(sycl::popcount(lane_recv_mask)) : 0;
                    const int lane_psum_rank = warp::warp_inclusive_sum(lane_recv_cnt, lane_idx);

                    if (lane_idx < kNumRanks) {
                        psum_num_recv_tokens_per_scaleup_rank[lane_idx] = lane_psum_rank;
                        if constexpr (kNumSMs == 1) {
                            slm_valid_mask[lane_idx] = lane_recv_mask;
                            slm_psum_rank[lane_idx] = lane_psum_rank;
                        } else {
                            atomic::st_relaxed(workspace_layout.get_direct_ll_exp_recv_mask_ptr() + lane_idx, lane_recv_mask);
                        }
                        if (lane_idx == 0)
                            atomic::st_relaxed(workspace_layout.get_direct_ll_exp_epoch_ptr(), epoch);
                        atomic::st_relaxed(workspace_layout.get_direct_ll_exp_psum_rank_ptr() + lane_idx, lane_psum_rank);
                    }
                    visa::sync_warp();

                    if constexpr (kNumSMs > 1) {
                        if (lane_idx == 0)
                            atomic::st_release(workspace_layout.get_direct_ll_exp_ready_epoch1_ptr(), epoch);
                    }
                }

                // Publish all per-rank counts (`uint16_t(cnt + 1)`) in ONE single 16B `int4_t` host write AFTER wake-up
                if constexpr (kWriteHostCounts) {
                    EP_STATIC_ASSERT(kNumRanks <= 8, "Packed host rank counts expect kNumRanks <= 8");
                    uint32_t words[4] = {};
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const uint32_t v = (r < kNumRanks) ? static_cast<uint32_t>(warp::exchange(lane_recv_cnt, r) + 1) : 0u;
                        words[r >> 1] |= (v << ((r & 1) * 16));
                    }
                    if (lane_idx == 0) {
                        visa::st_relaxed_sys(reinterpret_cast<int4_t*>(host_workspace_layout.get_direct_ll_exp_host_rank_counts_ptr()),
                                             int4_t{words[0], words[1], words[2], words[3]});
                    }
                }
            } else {
                // Sibling SM waits for `is_last_sm` to complete remote peer sync
                if (lane_idx == 0) {
                    auto* ready1_ptr = workspace_layout.get_direct_ll_exp_ready_epoch1_ptr();
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                        const int ready_epoch = atomic::ld_acquire(ready1_ptr);
                        if (static_cast<int>(static_cast<unsigned>(ready_epoch) - static_cast<unsigned>(epoch)) >= 0)
                            return true;
                        if (is_last_check) {
                            sycl::ext::oneapi::experimental::printf(
                                "DeepEP direct_ll_dispatch_expanded local wait1 timeout, rank: %d, sm: %d, ready: %d, expected: %d\n",
                                rank_idx,
                                sm_idx,
                                ready_epoch,
                                epoch);
                        }
                        return false;
                    });
                }
                visa::sync_warp();
            }
        }

        if constexpr (kNumWarps > 1)
            visa::sync_threads();

        // =========================================================================
        // Phase 3: Parallel Local Expert Counting + Aligned Prefix Sum
        // =========================================================================
        uint64_t lane_recv_mask = 0;
        int lane_psum_rank = 0;
        if (lane_idx < kNumRanks) {
            if constexpr (kNumSMs == 1) {
                if constexpr (not kLargeTokens)
                    lane_recv_mask = slm_valid_mask[lane_idx];
                lane_psum_rank = slm_psum_rank[lane_idx];
            } else {
                if constexpr (not kLargeTokens)
                    lane_recv_mask = atomic::ld_relaxed(workspace_layout.get_direct_ll_exp_recv_mask_ptr() + lane_idx);
                lane_psum_rank = atomic::ld_relaxed(workspace_layout.get_direct_ll_exp_psum_rank_ptr() + lane_idx);
            }
        }
        const int prev_psum_rank = (lane_idx > 0 and lane_idx < kNumRanks) ? warp::exchange(lane_psum_rank, lane_idx - 1) : 0;
        const int lane_rank_start = (lane_idx < kNumRanks) ? prev_psum_rank : 0;
        const int num_recv_tokens = warp::exchange(lane_psum_rank, kNumRanks - 1);

        // For `kLargeTokens` (`T > 64`): cache per-rank bitmask words & per-word inclusive popcount prefix sums
        // in SLM (once per SM) so `decode_recv_token` runs in O(1) warp instructions without L3 traffic.
        uint32_t* slm_recv_words = nullptr;
        uint16_t* slm_recv_word_psum = nullptr;
        if constexpr (kLargeTokens) {
            auto p_rw = sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[kNumRanks * kNumMaskWords]>(item.get_group());
            auto p_rp = sycl::ext::oneapi::group_local_memory_for_overwrite<uint16_t[kNumRanks * kNumMaskWords]>(item.get_group());
            slm_recv_words = *p_rw;
            slm_recv_word_psum = *p_rp;
            for (int r = warp_idx; r < kNumRanks; r += kNumWarps) {
                int running = 0;
                for (int w0 = 0; w0 < kNumMaskWords; w0 += 32) {
                    const int w_idx = w0 + lane_idx;
                    const uint32_t w = (w_idx < kNumMaskWords)
                        ? atomic::ld_relaxed(workspace_layout.get_direct_ll_exp_recv_mask_words_ptr(r) + w_idx)
                        : 0u;
                    const int w_cnt = (w_idx < kNumMaskWords) ? static_cast<int>(sycl::popcount(w)) : 0;
                    const int w_psum = running + warp::warp_inclusive_sum(w_cnt, lane_idx);
                    if (w_idx < kNumMaskWords) {
                        slm_recv_words[r * kNumMaskWords + w_idx] = w;
                        slm_recv_word_psum[r * kNumMaskWords + w_idx] = static_cast<uint16_t>(w_psum);
                    }
                    running = warp::exchange(w_psum, 31);
                }
            }
            if constexpr (kNumWarps > 1)
                visa::sync_threads();
        }

        auto decode_recv_token = [&](const int& recv_i, int& out_src_r, int& out_tok_idx) {
            const uint32_t ge_mask = warp::gather(lane_idx < kNumRanks and recv_i < lane_psum_rank);
            const int src_r = static_cast<int>(sycl::ctz(ge_mask));
            const int local_k = recv_i - warp::exchange(lane_rank_start, src_r);
            int tok_idx = 0;
            if constexpr (kLargeTokens) {
                int w_idx = 0;
                for (int w0 = 0; w0 < kNumMaskWords; w0 += 32) {
                    const int wi = w0 + lane_idx;
                    const int w_psum = (wi < kNumMaskWords) ? static_cast<int>(slm_recv_word_psum[src_r * kNumMaskWords + wi]) : 0;
                    const uint32_t w_ge = warp::gather(wi < kNumMaskWords and local_k < w_psum);
                    if (w_ge != 0u) {
                        w_idx = w0 + static_cast<int>(sycl::ctz(w_ge));
                        break;
                    }
                }
                const int prev_w_psum = (w_idx > 0) ? static_cast<int>(slm_recv_word_psum[src_r * kNumMaskWords + w_idx - 1]) : 0;
                const int k_in_w = local_k - prev_w_psum;
                const uint32_t word = slm_recv_words[src_r * kNumMaskWords + w_idx];
                const int bit = static_cast<int>((word >> lane_idx) & 1u);
                const int ex_sum = warp::warp_exclusive_sum(bit, lane_idx);
                tok_idx = w_idx * 32 + static_cast<int>(sycl::ctz(warp::gather(bit != 0 and ex_sum == k_in_w)));
            } else if constexpr (kNumMaxTokensPerRank <= 32) {
                const uint64_t r_mask = warp::exchange(lane_recv_mask, src_r);
                const uint32_t word = static_cast<uint32_t>(r_mask & 0xffffffffull);
                const int bit = static_cast<int>((word >> lane_idx) & 1u);
                const int ex_sum = warp::warp_exclusive_sum(bit, lane_idx);
                tok_idx = static_cast<int>(sycl::ctz(warp::gather(bit != 0 and ex_sum == local_k)));
            } else {
                const uint64_t r_mask = warp::exchange(lane_recv_mask, src_r);
                const uint32_t lo = static_cast<uint32_t>(r_mask & 0xffffffffull);
                const int pop_lo = static_cast<int>(sycl::popcount(lo));
                const bool in_lo = (local_k < pop_lo);
                const uint32_t word = in_lo ? lo : static_cast<uint32_t>(r_mask >> 32);
                const int k_in_w = in_lo ? local_k : (local_k - pop_lo);
                const int bit = static_cast<int>((word >> lane_idx) & 1u);
                const int ex_sum = warp::warp_exclusive_sum(bit, lane_idx);
                tok_idx = (in_lo ? 0 : 32) + static_cast<int>(sycl::ctz(warp::gather(bit != 0 and ex_sum == k_in_w)));
            }
            out_src_r = src_r;
            out_tok_idx = tok_idx;
        };

        constexpr int kMaxRecvTokens = kNumRanks * kNumMaxTokensPerRank;
        constexpr int kPhase4WarpsPerToken = (kTotalWarps > kMaxRecvTokens)
            ? ((kTotalWarps / kMaxRecvTokens) < kNumHiddenBlocks ? (kTotalWarps / kMaxRecvTokens) : kNumHiddenBlocks)
            : 1;
        constexpr bool kSingleRecvTokenPerWarp = (kMaxRecvTokens <= kTotalWarps) and (kPhase4WarpsPerToken == 1);

        // Register handoff from Phase 3 to Phase 4 when each warp handles at most 1 received token (zero metadata re-read)
        int reg_src_r = 0;
        int reg_tok_idx = 0;
        int reg_local_e = -1;
        int reg_local_pos = -1;
        float reg_weight = 0.0f;

        for (int i = global_warp_idx; i < num_recv_tokens; i += kTotalWarps) {
            int src_r = 0, tok_idx = 0;
            decode_recv_token(i, src_r, tok_idx);

            int dst_expert_idx = -1;
            float weight = 0.0f;
            if (src_r == rank_idx) {
                if (lane_idx < kNumTopk) {
                    dst_expert_idx = static_cast<int>(topk_idx[tok_idx * kNumTopk + lane_idx]);
                    if constexpr (kSingleRecvTokenPerWarp) {
                        if (recv_topk_weights != nullptr and topk_weights != nullptr)
                            weight = topk_weights[tok_idx * kNumTopk + lane_idx];
                    }
                }
            } else if constexpr (kPackMeta64) {
                // Uncached `ld_volatile` (`uc.uc`) bypasses L1/L2 for one-shot metadata reads,
                // eliminating the full-L1 `fence_acquire_sys()` invalidation before Phase 3.
                const auto* src_meta = comm_layout.get_token_meta_ptr(buf_idx, src_r, tok_idx);
                int meta_word = 0;
                if constexpr (kSingleRecvTokenPerWarp) {
                    const int load_words = (recv_topk_weights != nullptr and topk_weights != nullptr) ? kPackedMetaWords : kPackedIdxWords;
                    if (lane_idx < load_words)
                        meta_word = visa::ld_volatile(src_meta + lane_idx);
                } else {
                    if (lane_idx < kPackedIdxWords)
                        meta_word = visa::ld_volatile(src_meta + lane_idx);
                }
                const int packed_exp = warp::exchange(meta_word, lane_idx < kNumTopk ? (lane_idx >> 1) : 0);
                if (lane_idx < kNumTopk) {
                    dst_expert_idx = static_cast<int>(static_cast<int16_t>((lane_idx & 1) ? (static_cast<uint32_t>(packed_exp) >> 16)
                                                                                          : (static_cast<uint32_t>(packed_exp) & 0xffffu)));
                }
                if constexpr (kSingleRecvTokenPerWarp) {
                    if (recv_topk_weights != nullptr and topk_weights != nullptr) {
                        const int w_bits = warp::exchange(meta_word, lane_idx < kNumTopk ? (kPackedIdxWords + lane_idx) : 0);
                        if (lane_idx < kNumTopk)
                            weight = sycl::bit_cast<float>(w_bits);
                    }
                }
            } else {
                const auto* src_idx = comm_layout.get_token_meta_ptr(buf_idx, src_r, tok_idx);
                if (lane_idx < kNumTopk)
                    dst_expert_idx = visa::ld_volatile(src_idx + lane_idx);
                if constexpr (kSingleRecvTokenPerWarp) {
                    if (recv_topk_weights != nullptr and topk_weights != nullptr and lane_idx < kNumTopk) {
                        const auto* src_w = comm_layout.get_token_meta_weights_ptr(buf_idx, src_r, tok_idx);
                        weight = sycl::bit_cast<float>(visa::ld_volatile(src_w + lane_idx));
                    }
                }
            }

            const bool in_range = (lane_idx < kNumTopk) and (dst_expert_idx >= expert_start_idx) and (dst_expert_idx < expert_end_idx);
            const int local_e = in_range ? (dst_expert_idx - expert_start_idx) : -1;
            const int master_lane = warp::get_master_lane_idx(warp::gather(in_range));

            int local_pos = -1;
            if (in_range) {
                if constexpr (kNumSMs == 1)
                    local_pos = atomic::add_block(slm_expert_counts + local_e, 1);
                else
                    local_pos = atomic::add(workspace_layout.get_direct_ll_exp_expert_counts_ptr() + local_e, 1);
            }

            if (lane_idx == 0) {
                recv_src_metadata[i * kMetadataStride + 0] = src_r * meta_token_stride + tok_idx;
                recv_src_metadata[i * kMetadataStride + 1] = src_r * kNumTopk + master_lane;
            }
            if constexpr (kSingleRecvTokenPerWarp) {
                reg_src_r = src_r;
                reg_tok_idx = tok_idx;
                reg_local_e = local_e;
                reg_local_pos = local_pos;
                reg_weight = weight;
            } else {
                if (lane_idx < kNumTopk)
                    recv_src_metadata[i * kMetadataStride + 2 + lane_idx] = in_range ? ((local_e << 16) | local_pos) : -1;
            }
        }

        // Phase 3.5: Local Count Rendezvous + Aligned Expert Prefix Sum
        if constexpr (kNumWarps > 1)
            visa::sync_threads();

        constexpr int kNumExpertWaves = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
        uint16_t host_aligned_p1[kWriteHostCounts ? kNumExpertWaves : 1] = {};
        bool should_emit_host_experts = false;

        if (warp_idx == 0) {
            int is_last_count_sm = 1;
            if constexpr (kNumSMs > 1) {
                is_last_count_sm = 0;
                if (lane_idx == 0) {
                    const int prev = atomic::add_acq_rel(workspace_layout.get_direct_ll_exp_count_done_sms_ptr(), 1);
                    if (prev == kNumSMs - 1) {
                        atomic::st_relaxed(workspace_layout.get_direct_ll_exp_count_done_sms_ptr(), 0);
                        is_last_count_sm = 1;
                    }
                }
                is_last_count_sm = warp::exchange(is_last_count_sm, 0);
            }

            if (is_last_count_sm) {
                should_emit_host_experts = true;
                int running_aligned = 0;
#pragma unroll
                for (int w = 0; w < kNumExpertWaves; ++w) {
                    const int e = w * 32 + lane_idx;
                    int c = 0;
                    if (e < kNumExpertsPerRank) {
                        if constexpr (kNumSMs == 1) {
                            c = slm_expert_counts[e];
                        } else {
                            auto* cnt_ptr = workspace_layout.get_direct_ll_exp_expert_counts_ptr() + e;
                            c = atomic::ld_relaxed(cnt_ptr);
                            if (c != 0)
                                atomic::st_relaxed(cnt_ptr, 0);
                        }
                    }
                    const int aligned_c = (e < kNumExpertsPerRank) ? math::align(c, kExpertAlignment) : 0;
                    const int excl_off = running_aligned + warp::warp_exclusive_sum(aligned_c, lane_idx);
                    const int incl_aligned = excl_off + aligned_c;
                    running_aligned = warp::exchange(incl_aligned, 31);

                    if constexpr (kWriteHostCounts)
                        host_aligned_p1[w] = (e < kNumExpertsPerRank) ? static_cast<uint16_t>(aligned_c + 1) : uint16_t{0};

                    if (e < kNumExpertsPerRank) {
                        if constexpr (kNumSMs == 1) {
                            slm_expert_offsets[e] = excl_off;
                            num_unaligned_recv_tokens_per_expert[e] = c;
                        } else {
                            // Sparse L3 atomic publish: Phase 4 only reads `expert_offsets[e]` for hit experts (`c > 0`)
                            if (c != 0)
                                atomic::st_relaxed(workspace_layout.get_direct_ll_exp_expert_offsets_ptr() + e, excl_off);
                            if constexpr (kDoZeroPadding and kExpertAlignment > 1)
                                atomic::st_relaxed(num_unaligned_recv_tokens_per_expert + e, c);
                            else
                                num_unaligned_recv_tokens_per_expert[e] = c;
                        }
                        // EP v2 expanded invariant: `psum[e] = excl_aligned_psum[e] + unaligned_count[e]`
                        psum_num_recv_tokens_per_expert[e] = excl_off + c;
                        if (cumulative_local_expert_recv_stats != nullptr and c > 0)
                            atomic::add(cumulative_local_expert_recv_stats + e, c);
                    }
                }
                if constexpr (kNumSMs > 1) {
                    visa::sync_warp();
                    // Single system-level acquire on `is_last_sm` before waking sibling SMs into Phase 4
                    if constexpr (kNumRanks > 1)
                        visa::fence_acquire_sys();
                    if (lane_idx == 0)
                        atomic::st_release(workspace_layout.get_direct_ll_exp_ready_epoch2_ptr(), epoch);
                } else {
                    if constexpr (kNumRanks > 1)
                        visa::fence_acquire_sys();
                }
            } else {
                if (lane_idx == 0) {
                    auto* ready2_ptr = workspace_layout.get_direct_ll_exp_ready_epoch2_ptr();
                    comm::timeout_while<kNumTimeoutCycles>([=](const bool& is_last_check) {
                        const int ready_epoch = atomic::ld_acquire(ready2_ptr);
                        if (static_cast<int>(static_cast<unsigned>(ready_epoch) - static_cast<unsigned>(epoch)) >= 0)
                            return true;
                        if (is_last_check) {
                            sycl::ext::oneapi::experimental::printf(
                                "DeepEP direct_ll_dispatch_expanded local wait2 timeout, rank: %d, sm: %d, ready: %d, expected: %d\n",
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
                if constexpr (kNumRanks > 1)
                    visa::fence_acquire_tg();
            }
        }

        if constexpr (kNumWarps > 1)
            visa::sync_threads();

        // Publish packed `uint16_t` host expert counts AFTER sibling SMs & warps are already released into Phase 4!
        // Packs 2 x uint16_t per int32 across 2 waves (64 experts = 32 lanes x 4B = 128B coalesced store)
        // with only 2 shuffles per wave instead of 64 shuffles for int4_t.
        if constexpr (kWriteHostCounts) {
            if (should_emit_host_experts) {
                auto* host_exp_i32 = reinterpret_cast<int*>(host_workspace_layout.get_direct_ll_exp_host_expert_counts_ptr());
                constexpr int kTotalI32 = math::constexpr_ceil_div(kNumExpertsPerRank, 2);
#pragma unroll
                for (int w0 = 0; w0 < kNumExpertWaves; w0 += 2) {
                    const int v0 = static_cast<int>(host_aligned_p1[w0]);
                    const int lo0 = warp::exchange(v0, (lane_idx < 16) ? (lane_idx * 2) : 0);
                    const int hi0 = warp::exchange(v0, (lane_idx < 16) ? (lane_idx * 2 + 1) : 0);
                    int packed = static_cast<int>(static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(hi0) << 16));
                    if (w0 + 1 < kNumExpertWaves) {
                        const int v1 = static_cast<int>(host_aligned_p1[w0 + 1]);
                        const int q = (lane_idx >= 16) ? (lane_idx - 16) : 0;
                        const int lo1 = warp::exchange(v1, q * 2);
                        const int hi1 = warp::exchange(v1, q * 2 + 1);
                        if (lane_idx >= 16)
                            packed = static_cast<int>(static_cast<uint32_t>(lo1) | (static_cast<uint32_t>(hi1) << 16));
                    }
                    const int word_idx = w0 * 16 + lane_idx;
                    if (word_idx < kTotalI32)
                        visa::st_relaxed_sys(host_exp_i32 + word_idx, packed);
                }
            }
        }

        // =========================================================================
        // Phase 4: Parallel Expanded Scatter (`recv_x`, `recv_sf`, `recv_topk_weights`, `recv_src_metadata`)
        // =========================================================================
        // Expected per-rank expanded output size: `T * K * hidden_bytes`.
        // On CRI, `uc.wb` hits ~2.1 TB/s when output fits in L2 (<= 32 MB), while `wt.uc` avoids L2 eviction
        // thrashing and reaches ~766-792 GB/s when output exceeds L2 (> 32 MB).
        constexpr int64_t kExpectedRecvXBytes = static_cast<int64_t>(kNumMaxTokensPerRank) * kNumTopk * kNumHiddenBytes;
        constexpr bool kUseHbmEpilogueStore = (kExpectedRecvXBytes > 32ll * 1024 * 1024);
        auto st_recv_x = [](int4_t* ptr, const int4_t& val) {
            if constexpr (kUseHbmEpilogueStore)
                visa::st_epilogue_hbm(ptr, val);
            else
                visa::st_epilogue_l2(ptr, val);
        };

        auto* recv_x_int4 = static_cast<int4_t*>(recv_x);

        auto scatter_token = [&](const int& recv_i,
                                 const int& src_r,
                                 const int& tok_idx,
                                 const int& local_e,
                                 const int& local_pos,
                                 const float& weight,
                                 const int& sub_warp,
                                 const int& blk_start,
                                 const int& blk_end) {
            int dst_row = -1;
            if (local_e >= 0) {
                const int off = (kNumSMs == 1) ? slm_expert_offsets[local_e]
                                               : atomic::ld_relaxed(workspace_layout.get_direct_ll_exp_expert_offsets_ptr() + local_e);
                dst_row = off + local_pos;
            }

            if (sub_warp == 0 and lane_idx < kNumTopk) {
                recv_src_metadata[recv_i * kMetadataStride + 2 + lane_idx] = dst_row;
                if (recv_topk_weights != nullptr and dst_row >= 0)
                    recv_topk_weights[dst_row] = weight;
            }

            // Compact hit expanded row indices (uniform across warp; usually 1-2 hits on EP4/EP8)
            uint32_t hit_mask = warp::gather(dst_row >= 0);
            int hit_rows[kNumTopk];
            int num_hits = 0;
            for (uint32_t m = hit_mask; m != 0; m &= m - 1)
                hit_rows[num_hits++] = warp::exchange(dst_row, static_cast<int>(sycl::ctz(m)));
            if (num_hits == 0)
                return;

            const bool is_self = (src_r == rank_idx);
            const auto* src_x_ptr = is_self ? math::advance_ptr<int4_t>(x, static_cast<int64_t>(tok_idx) * kNumHiddenBytes)
                                            : static_cast<const int4_t*>(comm_layout.get_token_x_ptr(buf_idx, src_r, tok_idx));

            // Batched hidden copy into `hit_rows[0..num_hits-1]`
            if (num_hits == 1) {
                auto* dst0 = recv_x_int4 + static_cast<int64_t>(hit_rows[0]) * kNumHiddenInt4s;
                for (int k0 = blk_start; k0 < blk_end; k0 += kLoadBatch) {
                    int4_t vals[kLoadBatch];
#pragma unroll
                    for (int b = 0; b < kLoadBatch; ++b) {
                        const int blk = k0 + b;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < blk_end and idx < kNumHiddenInt4s)
                            vals[b] = is_self ? src_x_ptr[idx] : visa::ld_recv(src_x_ptr + idx);
                    }
#pragma unroll
                    for (int b = 0; b < kLoadBatch; ++b) {
                        const int blk = k0 + b;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < blk_end and idx < kNumHiddenInt4s)
                            st_recv_x(dst0 + idx, vals[b]);
                    }
                }
            } else if (num_hits == 2) {
                auto* dst0 = recv_x_int4 + static_cast<int64_t>(hit_rows[0]) * kNumHiddenInt4s;
                auto* dst1 = recv_x_int4 + static_cast<int64_t>(hit_rows[1]) * kNumHiddenInt4s;
                for (int k0 = blk_start; k0 < blk_end; k0 += kLoadBatch) {
                    int4_t vals[kLoadBatch];
#pragma unroll
                    for (int b = 0; b < kLoadBatch; ++b) {
                        const int blk = k0 + b;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < blk_end and idx < kNumHiddenInt4s)
                            vals[b] = is_self ? src_x_ptr[idx] : visa::ld_recv(src_x_ptr + idx);
                    }
#pragma unroll
                    for (int b = 0; b < kLoadBatch; ++b) {
                        const int blk = k0 + b;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < blk_end and idx < kNumHiddenInt4s) {
                            st_recv_x(dst0 + idx, vals[b]);
                            st_recv_x(dst1 + idx, vals[b]);
                        }
                    }
                }
            } else {
                for (int k0 = blk_start; k0 < blk_end; k0 += kLoadBatch) {
                    int4_t vals[kLoadBatch];
#pragma unroll
                    for (int b = 0; b < kLoadBatch; ++b) {
                        const int blk = k0 + b;
                        const int idx = blk * 32 + lane_idx;
                        if (blk < blk_end and idx < kNumHiddenInt4s)
                            vals[b] = is_self ? src_x_ptr[idx] : visa::ld_recv(src_x_ptr + idx);
                    }
                    for (int h = 0; h < num_hits; ++h) {
                        auto* dst = recv_x_int4 + static_cast<int64_t>(hit_rows[h]) * kNumHiddenInt4s;
#pragma unroll
                        for (int b = 0; b < kLoadBatch; ++b) {
                            const int blk = k0 + b;
                            const int idx = blk * 32 + lane_idx;
                            if (blk < blk_end and idx < kNumHiddenInt4s)
                                st_recv_x(dst + idx, vals[b]);
                        }
                    }
                }
            }

            // Scatter SF (if quantized)
            if constexpr (kNumSFPacks > 0) {
                if (sub_warp == 0) {
                    const auto* src_sf_ptr = is_self
                        ? math::advance_ptr<int>(sf, static_cast<int64_t>(tok_idx) * sf_token_stride * sizeof(sf_pack_t))
                        : reinterpret_cast<const int*>(comm_layout.get_token_sf_ptr(buf_idx, src_r, tok_idx));
                    auto* recv_sf_i32 = reinterpret_cast<int*>(recv_sf);
                    for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                        const int val = is_self ? src_sf_ptr[k * sf_hidden_stride] : visa::ld_recv(src_sf_ptr + k);
                        for (int h = 0; h < num_hits; ++h)
                            recv_sf_i32[static_cast<int64_t>(hit_rows[h]) * kNumSFPacks + k] = val;
                    }
                }
            }
        };

        if constexpr (kSingleRecvTokenPerWarp) {
            if (global_warp_idx < num_recv_tokens)
                scatter_token(global_warp_idx, reg_src_r, reg_tok_idx, reg_local_e, reg_local_pos, reg_weight, 0, 0, kNumHiddenBlocks);
        } else if constexpr (kPhase4WarpsPerToken > 1) {
            constexpr int kTokenGroups = kTotalWarps / kPhase4WarpsPerToken;
            constexpr int kBlocksPerSubWarp = math::constexpr_ceil_div(kNumHiddenBlocks, kPhase4WarpsPerToken);
            const int tok_group = global_warp_idx / kPhase4WarpsPerToken;
            const int sub_warp = global_warp_idx % kPhase4WarpsPerToken;
            const int blk_start = sub_warp * kBlocksPerSubWarp;
            const int blk_end = (blk_start + kBlocksPerSubWarp < kNumHiddenBlocks) ? (blk_start + kBlocksPerSubWarp) : kNumHiddenBlocks;

            if (tok_group < kTokenGroups) {
                for (int i = tok_group; i < num_recv_tokens; i += kTokenGroups) {
                    int src_r = 0, tok_idx = 0;
                    decode_recv_token(i, src_r, tok_idx);
                    const int packed = (lane_idx < kNumTopk) ? recv_src_metadata[i * kMetadataStride + 2 + lane_idx] : -1;
                    const int local_e = packed >= 0 ? (packed >> 16) : -1;
                    const int local_pos = packed >= 0 ? (packed & 0xffff) : -1;

                    float weight = 0.0f;
                    if (sub_warp == 0 and recv_topk_weights != nullptr and topk_weights != nullptr) {
                        if (src_r == rank_idx) {
                            if (lane_idx < kNumTopk)
                                weight = topk_weights[tok_idx * kNumTopk + lane_idx];
                        } else if constexpr (kPackMeta64) {
                            const auto* src_meta = comm_layout.get_token_meta_ptr(buf_idx, src_r, tok_idx);
                            if (lane_idx < kNumTopk)
                                weight = sycl::bit_cast<float>(visa::ld_recv(src_meta + kPackedIdxWords + lane_idx));
                        } else {
                            const auto* src_w = comm_layout.get_token_meta_weights_ptr(buf_idx, src_r, tok_idx);
                            if (lane_idx < kNumTopk)
                                weight = sycl::bit_cast<float>(visa::ld_recv(src_w + lane_idx));
                        }
                    }
                    scatter_token(i, src_r, tok_idx, local_e, local_pos, weight, sub_warp, blk_start, blk_end);
                }
            }
        } else {
            for (int i = global_warp_idx; i < num_recv_tokens; i += kTotalWarps) {
                int src_r = 0, tok_idx = 0;
                decode_recv_token(i, src_r, tok_idx);
                const int packed = (lane_idx < kNumTopk) ? recv_src_metadata[i * kMetadataStride + 2 + lane_idx] : -1;
                const int local_e = packed >= 0 ? (packed >> 16) : -1;
                const int local_pos = packed >= 0 ? (packed & 0xffff) : -1;

                float weight = 0.0f;
                if (recv_topk_weights != nullptr and topk_weights != nullptr) {
                    if (src_r == rank_idx) {
                        if (lane_idx < kNumTopk)
                            weight = topk_weights[tok_idx * kNumTopk + lane_idx];
                    } else if constexpr (kPackMeta64) {
                        const auto* src_meta = comm_layout.get_token_meta_ptr(buf_idx, src_r, tok_idx);
                        if (lane_idx < kNumTopk)
                            weight = sycl::bit_cast<float>(visa::ld_recv(src_meta + kPackedIdxWords + lane_idx));
                    } else {
                        const auto* src_w = comm_layout.get_token_meta_weights_ptr(buf_idx, src_r, tok_idx);
                        if (lane_idx < kNumTopk)
                            weight = sycl::bit_cast<float>(visa::ld_recv(src_w + lane_idx));
                    }
                }
                scatter_token(i, src_r, tok_idx, local_e, local_pos, weight, 0, 0, kNumHiddenBlocks);
            }
        }

        // Optional Zero Padding for Alignment Gaps (identical semantics to EP v2 `dispatch_copy_epilogue`)
        if constexpr (kDoZeroPadding and kExpertAlignment > 1) {
            constexpr int kNumWaves = math::constexpr_ceil_div(kNumExpertsPerRank, 32);
            int counts_per_wave[kNumWaves];
#pragma unroll
            for (int w = 0; w < kNumWaves; ++w) {
                const int e = w * 32 + lane_idx;
                if (e < kNumExpertsPerRank) {
                    counts_per_wave[w] =
                        (kNumSMs == 1) ? slm_expert_counts[e] : atomic::ld_relaxed(num_unaligned_recv_tokens_per_expert + e);
                } else {
                    counts_per_wave[w] = 0;
                }
            }

            int wave_idx = 0, wave_pad_psum = 0, wave_tensor_psum = 0, pad_idx = global_warp_idx;
            while (true) {
                int dst_tensor_idx = -1;
                while (wave_idx < kNumWaves) {
                    int wave_cnt = 0;
#pragma unroll
                    for (int w = 0; w < kNumWaves; ++w)
                        wave_cnt = (w == wave_idx) ? counts_per_wave[w] : wave_cnt;
                    int wave_pads = 0;
                    if (wave_idx * 32 + lane_idx < kNumExpertsPerRank) {
                        const int rem = wave_cnt % kExpertAlignment;
                        wave_pads = rem == 0 ? 0 : (kExpertAlignment - rem);
                    }
                    const int total_wave_pads = warp::reduce_add(wave_pads);
                    if (pad_idx < wave_pad_psum + total_wave_pads) {
                        const int local_pad = pad_idx - wave_pad_psum;
                        const int pad_psum = warp::warp_inclusive_sum(wave_pads, lane_idx);
                        const int owner_lane = warp::get_first_lane_idx(warp::gather(pad_psum > local_pad));
                        const int row_base =
                            warp::warp_exclusive_sum(wave_cnt + wave_pads, lane_idx) + wave_cnt + local_pad - (pad_psum - wave_pads);
                        dst_tensor_idx = wave_tensor_psum + warp::exchange(row_base, owner_lane);
                        break;
                    }
                    wave_idx++;
                    wave_pad_psum += total_wave_pads;
                    wave_tensor_psum += warp::reduce_add(wave_cnt + wave_pads);
                }
                if (wave_idx >= kNumWaves)
                    break;

                constexpr int4_t kZero = {0, 0, 0, 0};
                for (int k = lane_idx; k < kNumHiddenInt4s; k += 32)
                    st_recv_x(recv_x_int4 + static_cast<int64_t>(dst_tensor_idx) * kNumHiddenInt4s + k, kZero);

                if (recv_topk_weights != nullptr and warp::elect_one_sync())
                    recv_topk_weights[dst_tensor_idx] = 0.0f;

                if constexpr (kNumSFPacks > 0) {
                    auto* dst_sf = reinterpret_cast<int*>(recv_sf) + static_cast<int64_t>(dst_tensor_idx) * kNumSFPacks;
                    for (int k = lane_idx; k < kNumSFPacks; k += 32)
                        dst_sf[k] = 0;
                }
                pad_idx += kTotalWarps;
            }
        }
    }
};

}  // namespace deep_symm::ep_v2::ep
