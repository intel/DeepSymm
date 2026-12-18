#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/comm/barrier.hpp>
#include <ep_v2/device/common/atomic.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>
#include <ep_v2/device/common/named_barrier.hpp>
#include <ep_v2/device/common/visa.hpp>
#include <ep_v2/device/common/warp.hpp>
#include <ep_v2/device/layout/ep/token.hpp>
#include <ep_v2/device/layout/ep/workspace.hpp>

namespace deep_symm::ep_v2::ep {

#ifndef EP_V2_FORWARD_TAIL_BATCH
#define EP_V2_FORWARD_TAIL_BATCH 4
#endif

// Sender warps per work-group dedicated to same-NUMA writes (0: every sender warp writes both kinds)
#ifndef EP_V2_FORWARD_LOCAL_WARPS
#define EP_V2_FORWARD_LOCAL_WARPS 0
#endif

// Staging channels: part of the protocol between partners, so it must not depend on the launch config (ranks may
// pick different Xe core counts for their token counts)
#ifndef EP_V2_FORWARD_NUM_CHANNELS
#define EP_V2_FORWARD_NUM_CHANNELS 128
#endif

// Emit cross-NUMA partner `forward_metadata` during direct P2P dispatch (`not kForward`), so `combine` can run its
// cross-NUMA forwarder even when `dispatch` took the low-latency direct P2P path
#ifndef EP_V2_EMIT_FORWARD_METADATA
#define EP_V2_EMIT_FORWARD_METADATA 0
#endif

template <bool kIsScaleupPCIe,
          bool kDoCPUSync,
          bool kReuseSlotIndices,
          bool kForward,
          int kNumSMs,
          int kNumNotifyWarps,
          int kNumDispatchWarps,
          int kNumForwardWarps,
          int kNumRanks,
          int kNumHiddenBytes,
          int kNumSFPacks,
          int kNumMaxTokensPerRank,
          int kNumExperts,
          int kNumTopk,
          int kExpertAlignment,
          int kNumQPs,
          int64_t kNumTimeoutCycles,
          int kNumNotifyThreads = kNumNotifyWarps * 32,
          int kNumDispatchThreads = kNumDispatchWarps * 32,
          int kNumThreads = kNumNotifyThreads + kNumDispatchThreads + kNumForwardWarps * 32>
struct dispatch_impl {
    EP_STATIC_ASSERT(kIsScaleupPCIe, "Non-PCIe scaleup dispatch is not supported yet");
    static constexpr bool kEmitForwardMetadata = (EP_V2_EMIT_FORWARD_METADATA != 0) and not kForward;
    // Cross-NUMA forwarding: ranks `r` and `r ^ kNumNumaRanks` are partners in different NUMA domains. Every sender warp
    // is a channel owning a contiguous token range; a token for the other domain crosses it once, appended to the
    // channel's slice of the partner's staging region with a released tail, and the partner's forwarder warps stream it
    // to the destinations in their domain, all inside this kernel
    EP_STATIC_ASSERT(not(kForward or kEmitForwardMetadata) or ((kNumRanks == 4 or kNumRanks == 8) and not kReuseSlotIndices),
                     "Cross-NUMA forwarding needs 4 (emulated) or 8 ranks and no cached mode");
    static constexpr int kNumNumaRanks = kNumRanks / 2;
    static constexpr int kNumForwarders = kNumSMs * kNumForwardWarps;
    EP_STATIC_ASSERT(kForward == (kNumForwarders > 0), "Forwarder warps are exactly for cross-NUMA forwarding");
    // With a split, the first sender warps are channels streaming only cross-NUMA staging copies, the rest only write
    // same-NUMA destinations, so local stores never stall the cross-NUMA stream
    static constexpr int kNumLocalSendWarps = kForward ? EP_V2_FORWARD_LOCAL_WARPS : 0;
    static constexpr bool kSplitSenders = kNumLocalSendWarps > 0;
    static constexpr int kNumRemoteSendWarps = kNumDispatchWarps - kNumLocalSendWarps;
    EP_STATIC_ASSERT(kNumRemoteSendWarps > 0, "Remote sender warps are needed");
    static constexpr int kNumChannels =
        EP_V2_FORWARD_NUM_CHANNELS < kNumMaxTokensPerRank ? EP_V2_FORWARD_NUM_CHANNELS : kNumMaxTokensPerRank;
    static constexpr int kNumMaxTokensPerChannel = math::constexpr_ceil_div(kNumMaxTokensPerRank, kNumChannels);
    static constexpr int kForwardTailBatch = EP_V2_FORWARD_TAIL_BATCH;
    static constexpr int kForwardDoneBit = 1 << 30;
    EP_STATIC_ASSERT(not kForward or
                         (kNumChannels <= layout::EPSignals::kNumMaxChannels and
                          kNumMaxTokensPerRank <= layout::EPSignals::kNumMaxCombineTokens),
                     "Too many channels or tokens per rank for cross-NUMA forwarding");
    EP_STATIC_ASSERT(not kEmitForwardMetadata or kNumMaxTokensPerRank <= layout::EPSignals::kNumMaxCombineTokens,
                     "Too many tokens per rank for direct-dispatch forward metadata");
    EP_STATIC_ASSERT(kNumChannels* kNumMaxTokensPerChannel <= 2 * kNumMaxTokensPerRank, "Staging region overflow");

    // The kernel uses a fixed space of shared memory (notify warps only)
    static constexpr int kNumSmemBytesForNotify = kNumNotifyThreads > 0
        ? math::constexpr_align(kNumRanks + kNumExperts, kNumNotifyThreads) * static_cast<int>(sizeof(int))
        : 0;

    void* x;
    sf_pack_t* sf;
    topk_idx_t* topk_idx;
    float* topk_weights;
    int* cumulative_local_expert_recv_stats;
    int* psum_num_recv_tokens_per_scaleup_rank;
    int* psum_num_recv_tokens_per_expert;
    int* num_unaligned_recv_tokens_per_expert;
    int* dst_buffer_slot_idx;
    int* forward_metadata;
    int num_tokens;
    int max_peer_tokens;
    int sf_token_stride, sf_hidden_stride;
    comm::SymmHandle handle;
    void* buffer;
    void* workspace;
    void* mapped_host_workspace;
    int rank_idx;
    int* smem;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<32>};
    }

    // Forwarder warp: poll the partner's channel tails and stream newly staged tokens into region `[partner]` of each
    // destination in this NUMA domain, recording the combine metadata
    inline void forward_tokens(const int& forwarder_idx, const int& lane_idx, const layout::EPWorkspaceLayout& workspace_layout) const {
        constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
        constexpr int kNumHiddenInt4s = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));
        constexpr int kNumChannelsPerForwarder = math::constexpr_ceil_div(kNumChannels, kNumForwarders);
        const int partner_rank_idx = rank_idx ^ kNumNumaRanks;

        const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
        const auto all_buffer = layout::BufferLayout(token_layout, kNumRanks + 1, kNumMaxTokensPerRank, buffer);
        const auto staging_buffer = all_buffer.get_rank_buffer(kNumRanks);
        const auto forward_recv_buffer = all_buffer.get_rank_buffer(partner_rank_idx);
        int* partner_staged_slots = workspace_layout.get_dispatch_partner_staged_slot_ptr();

        const auto forward_token = [&](const int& staged_idx) {
            const auto src_token = staging_buffer.get_token_buffer(staged_idx);
            int dst_expert_idx = -1, stored_dst_rank_idx = -1, weight = 0;
            if (lane_idx < kNumTopk) {
                dst_expert_idx = visa::ld_recv(src_token.get_topk_idx_ptr() + lane_idx);
                weight = visa::ld_recv(reinterpret_cast<const int*>(src_token.get_topk_weights_ptr()) + lane_idx);
                stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
            }
            const bool in_domain = stored_dst_rank_idx >= 0 and stored_dst_rank_idx / kNumNumaRanks == rank_idx / kNumNumaRanks;
            const bool is_master = warp::deduplicate(stored_dst_rank_idx, lane_idx) and in_domain;
            uint64_t dst_token_ptr = 0;
            if (is_master) {
                const auto slot_idx = atomic::add(workspace_layout.get_forward_sender_counter() + stored_dst_rank_idx, 1);
                if (stored_dst_rank_idx == rank_idx) {
                    partner_staged_slots[slot_idx] = staged_idx;
                } else {
                    dst_token_ptr = reinterpret_cast<uint64_t>(
                        handle.get_sym_ptr(forward_recv_buffer.get_token_buffer(slot_idx).get_base_ptr(), stored_dst_rank_idx));
                }
            }

            // Combine metadata: the source token, the domain ranks holding it and the lane owning the forwarded sum
            const auto src_token_global_idx =
                warp::exchange(lane_idx == 0 ? visa::ld_recv(src_token.get_src_token_global_idx_ptr()) : 0, 0);
            const auto domain_mask = sycl::reduce_over_group(
                warp::get_sub_group(), is_master ? (1u << (stored_dst_rank_idx % kNumNumaRanks)) : 0u, sycl::bit_or<uint32_t>());
            const auto owner_lane_idx = warp::get_master_lane_idx(warp::gather(in_domain));
            if (lane_idx == 0) {
                const auto row_idx = atomic::add(workspace_layout.get_forward_row_counter_ptr(), 1) + 1;
                forward_metadata[row_idx * 3 + 0] = src_token_global_idx % kNumMaxTokensPerRank;
                forward_metadata[row_idx * 3 + 1] = static_cast<int>(domain_mask);
                forward_metadata[row_idx * 3 + 2] = owner_lane_idx;
            }

            // Compact valid peer destination pointers to the front so the inner vector loop emits zero null checks
            constexpr int kMaxPeerFwdDsts = kNumNumaRanks > 1 ? kNumNumaRanks - 1 : 1;
            const auto peer_dst_mask = warp::gather(dst_token_ptr != 0);
            if (peer_dst_mask == 0)
                return;
            uint64_t compact_ptrs[kMaxPeerFwdDsts] = {};
            int num_peer_dsts = 0;
            for (auto m = peer_dst_mask; m != 0; m &= m - 1)
                compact_ptrs[num_peer_dsts++] = warp::exchange(dst_token_ptr, static_cast<int>(sycl::ctz(m)));

            // Copy hidden, SF and metadata to same-NUMA peers only
            const auto src_hidden_ptr = static_cast<const int4_t*>(src_token.get_hidden_ptr());
            if (num_peer_dsts == 1) {
                auto* dst0 = reinterpret_cast<int4_t*>(compact_ptrs[0]);
#pragma unroll 4
                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                    const int idx = k * 32 + lane_idx;
                    if (idx < kNumHiddenInt4s)
                        visa::st_wb(dst0 + idx, visa::ld_recv(src_hidden_ptr + idx));
                }
            } else if (num_peer_dsts == 2 or kMaxPeerFwdDsts == 2) {
                auto* dst0 = reinterpret_cast<int4_t*>(compact_ptrs[0]);
                auto* dst1 = reinterpret_cast<int4_t*>(compact_ptrs[1]);
#pragma unroll 4
                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                    const int idx = k * 32 + lane_idx;
                    if (idx < kNumHiddenInt4s) {
                        const auto value = visa::ld_recv(src_hidden_ptr + idx);
                        visa::st_wb(dst0 + idx, value);
                        visa::st_wb(dst1 + idx, value);
                    }
                }
            } else {
                auto* dst0 = reinterpret_cast<int4_t*>(compact_ptrs[0]);
                auto* dst1 = reinterpret_cast<int4_t*>(compact_ptrs[1]);
                auto* dst2 = reinterpret_cast<int4_t*>(compact_ptrs[2 % kMaxPeerFwdDsts]);
#pragma unroll 4
                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                    const int idx = k * 32 + lane_idx;
                    if (idx < kNumHiddenInt4s) {
                        const auto value = visa::ld_recv(src_hidden_ptr + idx);
                        visa::st_wb(dst0 + idx, value);
                        visa::st_wb(dst1 + idx, value);
                        visa::st_wb(dst2 + idx, value);
                    }
                }
            }
            for (int d = 0; d < num_peer_dsts; ++d) {
                const auto dst_token = layout::TokenLayout(
                    token_layout.num_hidden_bytes, token_layout.num_sf_bytes, kNumTopk, true, reinterpret_cast<void*>(compact_ptrs[d]));
                if constexpr (kNumSFPacks > 0) {
                    for (int k = lane_idx; k < kNumSFPacks; k += 32)
                        visa::st_wb(reinterpret_cast<int*>(dst_token.get_sf_ptr()) + k,
                                    visa::ld_recv(reinterpret_cast<const int*>(src_token.get_sf_ptr()) + k));
                }
                if (lane_idx < kNumTopk) {
                    visa::st_wb(dst_token.get_topk_idx_ptr() + lane_idx, dst_expert_idx);
                    visa::st_wb(reinterpret_cast<int*>(dst_token.get_topk_weights_ptr()) + lane_idx, weight);
                }
                if (warp::elect_one_sync())
                    visa::st_wb(dst_token.get_src_token_global_idx_ptr(), src_token_global_idx);
            }
        };

        // Round-robin over the assigned channels until every one is done
        int head[kNumChannelsPerForwarder] = {};
        bool done[kNumChannelsPerForwarder] = {};
        const auto start_clock = visa::clock64();
        while (true) {
            bool all_done = true;
#pragma unroll
            for (int j = 0; j < kNumChannelsPerForwarder; ++j) {
                const int channel_idx = forwarder_idx + j * kNumForwarders;
                if (channel_idx >= kNumChannels or done[j])
                    continue;
                const auto tail_ptr = workspace_layout.get_forward_channel_tail_ptr(channel_idx);
                // Uncached polling: an acquire fence per spin would invalidate L1 under the sender warps of this core
                const int tail = warp::exchange(lane_idx == 0 ? visa::ld_volatile(tail_ptr) : 0, 0);
                const int num_staged = tail & ~kForwardDoneBit;
                if (num_staged > head[j]) {
                    // Drop stale lines of the staging slice once per new batch, not per spin
                    visa::fence_acquire_sys();
                    for (int k = head[j]; k < num_staged; ++k)
                        forward_token(channel_idx * kNumMaxTokensPerChannel + k);
                    head[j] = num_staged;
                }
                if (tail & kForwardDoneBit) {
                    done[j] = true;
                    // Ready for the next dispatch, whose sender writes come after its start barrier
                    if (lane_idx == 0)
                        visa::st_relaxed_sys(tail_ptr, 0);
                } else {
                    all_done = false;
                }
            }
            if (all_done)
                break;
            if (visa::clock64() - start_clock >= kNumTimeoutCycles) {
                if (lane_idx == 0)
                    sycl::ext::oneapi::experimental::printf(
                        "DeepEP dispatch forward timeout, rank: %d, forwarder: %d\n", rank_idx, forwarder_idx);
                EP_DEVICE_ASSERT(false and "Forward timeout");
                break;
            }
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        constexpr int kNumExpertsPerRank = kNumExperts / kNumRanks;
        EP_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
        EP_STATIC_ASSERT(kNumNotifyWarps % 4 == 0, "Invalid warpgroup size");
        EP_STATIC_ASSERT(kNumTopk <= 32, "Insufficient lanes");
        EP_STATIC_ASSERT(kNumHiddenBytes % sizeof(int4_t) == 0, "Unaligned hidden bytes");

        const auto sm_idx = static_cast<int>(item.get_group(0)), thread_idx = static_cast<int>(item.get_local_id(0));
        const auto warp_idx = warp::get_warp_idx(), lane_idx = warp::get_lane_idx();

        // Workspaces
        const auto workspace_layout = layout::EPWorkspaceLayout(workspace, 1, kNumRanks, kNumExperts);
        const auto host_workspace_layout = layout::EPWorkspaceLayout(mapped_host_workspace, 1, kNumRanks, kNumExperts);

        // Named barrier for notify warps (the handle must stay an SSA local of this function)
#if defined(__SYCL_DEVICE_ONLY__) and defined(__SPIR__)
        auto* notify_barrier = kNumNotifyWarps > 0 ? ::named_barrier_init(kNumNotifyWarps) : nullptr;
#define EP_NOTIFY_SYNC() ::work_group_named_barrier(notify_barrier, kNamedBarrierLocalGlobalFence)
#else
#define EP_NOTIFY_SYNC()
#endif

        // Barrier without store flush, without prologue grid sync
        comm::gpu_barrier<kIsScaleupPCIe,
                          1,
                          kNumRanks,
                          kNumSMs,
                          kNumThreads,
                          kNumQPs,
                          kNumTimeoutCycles,
                          comm::kDispatchTag0,
                          false,
                          false,
                          true>(handle, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

        // Different warp roles
        if (warp_idx < kNumNotifyWarps) {
            if constexpr (kNumNotifyWarps > 0) {
                constexpr int kNumAlignedElems = kNumSmemBytesForNotify / sizeof(int);
                const auto rank_expert_count = smem;

                // Clean initial counts
                int *rank_count = rank_expert_count, *expert_count = rank_expert_count + kNumRanks;
#pragma unroll
                for (int i = 0; i < kNumAlignedElems / kNumNotifyThreads; ++i)
                    rank_expert_count[i * kNumNotifyThreads + thread_idx] = 0;
                EP_NOTIFY_SYNC();

                const auto global_warp_idx = warp_idx * kNumSMs + sm_idx;
                for (int i = global_warp_idx; i < num_tokens; i += kNumNotifyWarps * kNumSMs) {
                    // no assertions here as they are expensive
                    const auto dst_expert_idx = lane_idx < kNumTopk ? static_cast<int>(topk_idx[i * kNumTopk + lane_idx]) : -1;
                    if (dst_expert_idx >= 0)
                        atomic::add_block(expert_count + dst_expert_idx, 1);

                    // Rank choice should do deduplication here
                    const auto dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                    if (warp::deduplicate(dst_rank_idx, lane_idx) and dst_rank_idx >= 0)
                        atomic::add_block(rank_count + dst_rank_idx, 1);
                }
                EP_NOTIFY_SYNC();

// Do full-grid reduction
#pragma unroll
                for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                    const int64_t counter = (1ll << 32ll) | rank_expert_count[i];
                    atomic::red_add(workspace_layout.get_notify_reduction_workspace_ptr() + i, counter);
                }

                // Do the remaining work by SM 0
                if (sm_idx == 0) {
#pragma unroll
                    for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                        comm::timeout_while<kNumTimeoutCycles>(true, [=, this](const bool& is_last_check) {
                            const auto ptr = workspace_layout.get_notify_reduction_workspace_ptr() + i;
                            const auto status = atomic::ld_relaxed(ptr);
                            if ((status >> 32) == kNumSMs) {
                                // Write into shared memory
                                rank_expert_count[i] = math::encode_decode_positive(static_cast<int>(status & 0xffffffffll));

                                // Clean for the next usage
                                atomic::st_relaxed<int64_t>(ptr, 0);
                                return true;
                            }

                            if (is_last_check) {
                                sycl::ext::oneapi::experimental::printf(
                                    "DeepEP notify (GPU reduction) timeout, rank: %d/%d, "
                                    "thread: %d, status: %d | %d, expected: %d\n",
                                    rank_idx,
                                    kNumRanks,
                                    thread_idx,
                                    static_cast<int>(status >> 32),
                                    static_cast<int>(status & 0xffffffff),
                                    kNumSMs);
                            }
                            return false;
                        });
                    }
                    EP_NOTIFY_SYNC();

                    // TODO: for further optimization, we can fuse rank and expert counters
                    for (int i = thread_idx; i < kNumRanks; i += kNumNotifyThreads) {
                        const auto dst_rank_counter = workspace_layout.get_scaleup_rank_count_ptr<false>() + rank_idx;
                        visa::st_relaxed_sys(handle.get_sym_ptr(dst_rank_counter, i), static_cast<int64_t>(rank_count[i]));
                    }
                    visa::sync_warp();

                    for (int i = thread_idx; i < kNumExperts; i += kNumNotifyThreads) {
                        const auto idx = kNumExpertsPerRank * rank_idx + (i % kNumExpertsPerRank);
                        visa::st_relaxed_sys(
                            handle.get_sym_ptr(workspace_layout.get_scaleup_expert_count_ptr<false>() + idx, i / kNumExpertsPerRank),
                            static_cast<int64_t>(expert_count[i]));
                    }

                    // This is necessary, as the waited results will rewrite the shared memory
                    EP_NOTIFY_SYNC();

                    // Wait for rank and expert count
                    const auto start_clock = visa::clock64();
                    for (int i = thread_idx; i < kNumRanks + kNumExperts; i += kNumNotifyThreads) {
                        comm::timeout_while<kNumTimeoutCycles>(
                            [=, this](const bool& is_last_check) {
                                // NOTES: the global memory type has 64 bits
                                const auto ptr = workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i;
                                const auto count = static_cast<int>(visa::ld_volatile(ptr));
                                const auto decoded = math::encode_decode_positive(count);
                                if (math::is_decoded_positive_ready(decoded)) {
                                    // Uncached, so that no stale cache line will overwrite peers' next writes
                                    visa::st_relaxed_sys(ptr, static_cast<int64_t>(0));
                                    rank_expert_count[i] = decoded;
                                    return true;
                                }

                                if (is_last_check)
                                    sycl::ext::oneapi::experimental::printf(
                                        "DeepEP notify timeout, rank: %d, thread: %d, count: %d\n", rank_idx, i, decoded);
                                return false;
                            },
                            start_clock);
                    }
                    EP_NOTIFY_SYNC();

                    // Reduce expert count and add stats
                    for (int i = thread_idx; i < kNumExpertsPerRank; i += kNumNotifyThreads) {
                        int sum = 0;
#pragma unroll
                        for (int j = 0; j < kNumRanks; ++j)
                            sum += expert_count[j * kNumExpertsPerRank + i];

                        // Write unaligned count before aligning
                        if (num_unaligned_recv_tokens_per_expert != nullptr)
                            num_unaligned_recv_tokens_per_expert[i] = sum;

                        expert_count[i] = math::align(sum, kExpertAlignment);

                        // Update statistics counters
                        if (cumulative_local_expert_recv_stats != nullptr)
                            atomic::add(cumulative_local_expert_recv_stats + i, sum);
                    }
                    EP_NOTIFY_SYNC();

                    // Write host workspace
                    if constexpr (kDoCPUSync) {
                        for (int i = thread_idx; i < kNumRanks + kNumExpertsPerRank; i += kNumNotifyThreads) {
                            visa::st_relaxed_sys(host_workspace_layout.get_scaleup_rank_expert_count_ptr<false>() + i,
                                                 static_cast<int64_t>(math::encode_decode_positive(rank_expert_count[i])));
                        }
                        visa::sync_warp();
                    }

                    // Do prefix sum by the warps
                    const auto do_psum = [=](const int* count, int* out, const int n, const int is_exclusive) {
                        int psum = 0;
                        for (int i = 0; i < math::ceil_div(n + is_exclusive, 32); ++i) {
                            const auto idx = i * 32 + lane_idx;
                            const auto mem_idx = idx - is_exclusive;
                            const auto value = (0 <= mem_idx and mem_idx < n) ? count[mem_idx] : 0;
                            const auto sum = psum + warp::warp_inclusive_sum(value, lane_idx);

                            // Store into global memory
                            if (idx < n + is_exclusive)
                                out[idx] = sum;

                            // Update `psum` by using the last lane's value
                            psum = warp::exchange(sum, 31);
                        }
                    };
                    if (warp_idx == 0) {
                        // Inclusive prefix sum
                        do_psum(rank_count, psum_num_recv_tokens_per_scaleup_rank, kNumRanks, 0);
                    } else if (warp_idx == 1) {
                        // Exclusive prefix sum for later expanding
                        do_psum(expert_count, psum_num_recv_tokens_per_expert, kNumExpertsPerRank, 1);
                    }
                }
            }
        }
#undef EP_NOTIFY_SYNC

        if (warp_idx >= kNumNotifyWarps and warp_idx < kNumNotifyWarps + kNumDispatchWarps) {
            const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;
            constexpr int kNumHiddenInt4s = kNumHiddenBytes / static_cast<int>(sizeof(int4_t));

            // Buffer layouts
            const auto token_layout = layout::TokenLayout(kNumHiddenBytes, kNumSFPacks * sizeof(sf_pack_t), kNumTopk, true);
            const auto recv_buffer = layout::BufferLayout(token_layout, kNumRanks, kNumMaxTokensPerRank, buffer).get_rank_buffer(rank_idx);
            // Staging region (after the per-source regions) receiving the partner's cross-NUMA tokens
            const auto staging_buffer =
                layout::BufferLayout(token_layout, kNumRanks + 1, kNumMaxTokensPerRank, buffer).get_rank_buffer(kNumRanks);

            // Iterate all tokens: strided, or with forwarding remote senders walk/claim channels (contiguous token
            // ranges) while split local senders stride over all tokens
            const int partner_rank_idx = rank_idx ^ kNumNumaRanks;
            const bool is_local_sender = kSplitSenders and dispatch_warp_idx >= kNumRemoteSendWarps;
            const bool do_remote = kForward and not is_local_sender;
            const bool do_local = not kSplitSenders or is_local_sender;
            constexpr int kTotalLocalSendWarps = kNumLocalSendWarps * kNumSMs;
            const int local_sender_id = (dispatch_warp_idx - kNumRemoteSendWarps) * kNumSMs + sm_idx;
            const int num_tokens_per_channel = math::ceil_div(num_tokens, kNumChannels);
            const int channel_start = do_remote ? sm_idx * kNumRemoteSendWarps + dispatch_warp_idx : 0;
            const int channel_end = do_remote ? kNumChannels : 1;
            const int channel_stride = do_remote ? kNumSMs * kNumRemoteSendWarps : 1;

            for (int channel_idx = channel_start; channel_idx < channel_end; channel_idx += channel_stride) {
                int token_start = dispatch_warp_idx * kNumSMs + sm_idx, token_end = num_tokens, token_stride = kNumDispatchWarps * kNumSMs;
                if (is_local_sender) {
                    token_start = local_sender_id;
                    token_stride = kTotalLocalSendWarps;
                } else if (kForward) {
                    token_start = sycl::min(channel_idx * num_tokens_per_channel, num_tokens);
                    token_end = sycl::min(token_start + num_tokens_per_channel, num_tokens);
                    token_stride = 1;
                }
                int num_staged = 0;
                const auto publish_staged = [&](const int& value) {
                    visa::fence_release_sys();
                    visa::sync_warp();
                    if (lane_idx == 0)
                        visa::st_relaxed_sys(
                            handle.get_sym_ptr(workspace_layout.get_forward_channel_tail_ptr(channel_idx), partner_rank_idx), value);
                };

                for (int token_idx = token_start; token_idx < token_end; token_idx += token_stride) {
                    const int64_t token_i64_idx = token_idx;
                    int dst_expert_idx = -1, stored_dst_rank_idx = -1;
                    float weight = 0.0f;
                    if (lane_idx < kNumTopk) {
                        dst_expert_idx = static_cast<int>(topk_idx[token_idx * kNumTopk + lane_idx]);
                        stored_dst_rank_idx = dst_expert_idx >= 0 ? dst_expert_idx / kNumExpertsPerRank : -1;
                        if (topk_weights != nullptr)
                            weight = topk_weights[token_idx * kNumTopk + lane_idx];
                    }

                    // Deduplicate ranks and assign slots
                    int stored_dst_slot_idx = -1, forward_lane_idx = -1;
                    // for cached notify dispatch
                    if constexpr (kReuseSlotIndices) {
                        if (lane_idx < kNumTopk)
                            stored_dst_slot_idx = dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx];
                        stored_dst_slot_idx = stored_dst_slot_idx >= 0 ? (stored_dst_slot_idx - rank_idx * kNumMaxTokensPerRank) : -1;
                    } else {
                        const bool is_remote =
                            kForward and stored_dst_rank_idx >= 0 and stored_dst_rank_idx / kNumNumaRanks != rank_idx / kNumNumaRanks;
                        forward_lane_idx = do_remote ? warp::get_master_lane_idx(warp::gather(is_remote)) : -1;
                        if (warp::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0 and not is_remote and do_local) {
                            stored_dst_slot_idx =
                                atomic::add(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);
                        }
                        if (kForward and lane_idx == forward_lane_idx) {
                            stored_dst_slot_idx = channel_idx * kNumMaxTokensPerChannel + num_staged;
                            stored_dst_rank_idx = partner_rank_idx;
                        }
                        if (do_local and lane_idx < kNumTopk) {
                            const auto value =
                                stored_dst_slot_idx >= 0 and not is_remote ? rank_idx * kNumMaxTokensPerRank + stored_dst_slot_idx : -1;
                            dst_buffer_slot_idx[token_idx * kNumTopk + lane_idx] = value;
                        }
                    }

                    const auto valid_dst_mask = warp::gather(stored_dst_slot_idx >= 0);
                    if (valid_dst_mask == 0)
                        continue;

                    // only for small token p2p dispatch, need to send metadata for combine
                    if constexpr (kEmitForwardMetadata) {
                        const bool in_remote_domain =
                            stored_dst_rank_idx >= 0 and stored_dst_rank_idx / kNumNumaRanks != rank_idx / kNumNumaRanks;
                        const auto remote_lane_mask = warp::gather(in_remote_domain);
                        if (remote_lane_mask != 0) {
                            const auto domain_mask =
                                sycl::reduce_over_group(warp::get_sub_group(),
                                                        in_remote_domain ? (1u << (stored_dst_rank_idx % kNumNumaRanks)) : 0u,
                                                        sycl::bit_or<uint32_t>());
                            const int owner_lane_idx = warp::get_master_lane_idx(remote_lane_mask);
                            if (lane_idx == 0) {
                                visa::st_relaxed_sys(
                                    handle.get_sym_ptr(workspace_layout.get_direct_forward_meta_ptr() + token_idx, partner_rank_idx),
                                    static_cast<int>(domain_mask) | (owner_lane_idx << 8));
                            }
                        }
                    }

                    // Broadcast destination token pointers; fast-path the single-destination remote staging stream
                    constexpr bool kSkipSelf = (EP_V2_SKIP_SELF_DISPATCH != 0) and (not kForward) and (not kReuseSlotIndices);
                    constexpr bool kPackMeta64 =
                        (EP_V2_PACK_META64 != 0) and (not kForward) and (math::constexpr_ceil_div(kNumTopk, 2) + kNumTopk + 1 <= 16);
                    uint64_t dst_token_ptr = 0;
                    if (stored_dst_slot_idx >= 0) {
                        const bool to_staging = kForward and lane_idx == forward_lane_idx;
                        if (kSkipSelf and not to_staging and stored_dst_rank_idx == rank_idx) {
                            auto self_token = recv_buffer.get_token_buffer(stored_dst_slot_idx);
                            visa::st_wb(self_token.get_src_token_global_idx_ptr(), rank_idx * kNumMaxTokensPerRank + token_idx);
                        } else {
                            const auto dst_buffer = to_staging ? staging_buffer : recv_buffer;
                            dst_token_ptr = reinterpret_cast<uint64_t>(
                                handle.get_sym_ptr(dst_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx));
                        }
                    }
                    const auto peer_dst_mask = kSkipSelf ? warp::gather(dst_token_ptr != 0) : valid_dst_mask;

                    if (peer_dst_mask != 0) {
                        const auto src_hidden_ptr = math::advance_ptr<int4_t>(x, token_i64_idx * kNumHiddenBytes);
                        if (kForward and kSplitSenders and do_remote) {
                            auto* stage_dst_ptr = reinterpret_cast<void*>(warp::exchange(dst_token_ptr, forward_lane_idx));
                            auto* stage_hidden_ptr = static_cast<int4_t*>(stage_dst_ptr);
#pragma unroll 4
                            for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                                const int idx = k * 32 + lane_idx;
                                if (idx < kNumHiddenInt4s)
                                    visa::st_wb(stage_hidden_ptr + idx, src_hidden_ptr[idx]);
                            }
                            const auto dst_token = layout::TokenLayout(
                                token_layout.num_hidden_bytes, token_layout.num_sf_bytes, kNumTopk, true, stage_dst_ptr);
                            if constexpr (kNumSFPacks > 0) {
                                const auto gmem_src_ptr = math::advance_ptr<int>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                                for (int k = lane_idx; k < kNumSFPacks; k += 32)
                                    visa::st_wb(reinterpret_cast<int*>(dst_token.get_sf_ptr()) + k, gmem_src_ptr[k * sf_hidden_stride]);
                            }
                            if (lane_idx < kNumTopk) {
                                visa::st_wb(dst_token.get_topk_idx_ptr() + lane_idx, dst_expert_idx);
                                if (topk_weights != nullptr)
                                    visa::st_wb(reinterpret_cast<int*>(dst_token.get_topk_weights_ptr()) + lane_idx,
                                                sycl::bit_cast<int>(weight));
                            }
                            if (warp::elect_one_sync())
                                visa::st_wb(dst_token.get_src_token_global_idx_ptr(), rank_idx * kNumMaxTokensPerRank + token_idx);
                        } else {
                            uint64_t compact_dst_ptrs[kNumTopk] = {};
                            int num_dsts = 0;
                            for (auto m = peer_dst_mask; m != 0; m &= m - 1)
                                compact_dst_ptrs[num_dsts++] = warp::exchange(dst_token_ptr, static_cast<int>(sycl::ctz(m)));

                            if (num_dsts == 1) {
                                auto* dst0 = reinterpret_cast<int4_t*>(compact_dst_ptrs[0]);
#pragma unroll 4
                                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                                    const int idx = k * 32 + lane_idx;
                                    if (idx < kNumHiddenInt4s)
                                        visa::st_wb(dst0 + idx, src_hidden_ptr[idx]);
                                }
                            } else if (num_dsts == 2) {
                                auto* dst0 = reinterpret_cast<int4_t*>(compact_dst_ptrs[0]);
                                auto* dst1 = reinterpret_cast<int4_t*>(compact_dst_ptrs[1]);
#pragma unroll 4
                                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                                    const int idx = k * 32 + lane_idx;
                                    if (idx < kNumHiddenInt4s) {
                                        const auto value = src_hidden_ptr[idx];
                                        visa::st_wb(dst0 + idx, value);
                                        visa::st_wb(dst1 + idx, value);
                                    }
                                }
                            } else {
#pragma unroll 4
                                for (int k = 0; k < math::constexpr_ceil_div(kNumHiddenInt4s, 32); ++k) {
                                    const int idx = k * 32 + lane_idx;
                                    if (idx < kNumHiddenInt4s) {
                                        const auto value = src_hidden_ptr[idx];
                                        for (int d = 0; d < num_dsts; ++d)
                                            visa::st_wb(reinterpret_cast<int4_t*>(compact_dst_ptrs[d]) + idx, value);
                                    }
                                }
                            }

                            if constexpr (kNumSFPacks > 0) {
                                EP_STATIC_ASSERT(sizeof(sf_pack_t) == sizeof(int), "Unaligned SF element type");
                                const auto gmem_src_ptr = math::advance_ptr<int>(sf, token_i64_idx * sf_token_stride * sizeof(sf_pack_t));
                                for (int k = lane_idx; k < kNumSFPacks; k += 32) {
                                    const auto value = gmem_src_ptr[k * sf_hidden_stride];
                                    for (int d = 0; d < num_dsts; ++d) {
                                        const auto dst_token = layout::TokenLayout(token_layout.num_hidden_bytes,
                                                                                   token_layout.num_sf_bytes,
                                                                                   kNumTopk,
                                                                                   true,
                                                                                   reinterpret_cast<void*>(compact_dst_ptrs[d]));
                                        visa::st_wb(reinterpret_cast<int*>(dst_token.get_sf_ptr()) + k, value);
                                    }
                                }
                            }

                            if constexpr (kPackMeta64) {
                                constexpr int kPackedIdxWords = math::constexpr_ceil_div(kNumTopk, 2);
                                const int even_exp = warp::exchange(dst_expert_idx, lane_idx < kPackedIdxWords ? lane_idx * 2 : 0);
                                const int odd_exp = warp::exchange(
                                    dst_expert_idx, (lane_idx < kPackedIdxWords and lane_idx * 2 + 1 < kNumTopk) ? (lane_idx * 2 + 1) : 0);
                                const int w_bits = warp::exchange(sycl::bit_cast<int>(weight),
                                                                  (lane_idx >= kPackedIdxWords and lane_idx < kPackedIdxWords + kNumTopk)
                                                                      ? (lane_idx - kPackedIdxWords)
                                                                      : 0);
                                int meta_word = 0;
                                if (lane_idx < kPackedIdxWords) {
                                    const uint32_t lo = static_cast<uint16_t>(static_cast<int16_t>(even_exp));
                                    const uint32_t hi = static_cast<uint16_t>(static_cast<int16_t>(odd_exp));
                                    meta_word = static_cast<int>(lo | (hi << 16));
                                } else if (lane_idx < kPackedIdxWords + kNumTopk) {
                                    meta_word = topk_weights != nullptr ? w_bits : 0;
                                } else if (lane_idx == kPackedIdxWords + kNumTopk) {
                                    meta_word = rank_idx * kNumMaxTokensPerRank + token_idx;
                                }
                                for (int d = 0; d < num_dsts; ++d) {
                                    const auto dst_token = layout::TokenLayout(token_layout.num_hidden_bytes,
                                                                               token_layout.num_sf_bytes,
                                                                               kNumTopk,
                                                                               true,
                                                                               reinterpret_cast<void*>(compact_dst_ptrs[d]));
                                    if (lane_idx < 16)
                                        visa::st_wb(dst_token.get_metadata_ptr() + lane_idx, meta_word);
                                }
                            } else {
                                for (int d = 0; d < num_dsts; ++d) {
                                    const auto dst_token = layout::TokenLayout(token_layout.num_hidden_bytes,
                                                                               token_layout.num_sf_bytes,
                                                                               kNumTopk,
                                                                               true,
                                                                               reinterpret_cast<void*>(compact_dst_ptrs[d]));
                                    if (lane_idx < kNumTopk) {
                                        visa::st_wb(dst_token.get_topk_idx_ptr() + lane_idx, dst_expert_idx);
                                        if (topk_weights != nullptr)
                                            visa::st_wb(reinterpret_cast<int*>(dst_token.get_topk_weights_ptr()) + lane_idx,
                                                        sycl::bit_cast<int>(weight));
                                    }
                                    if (warp::elect_one_sync())
                                        visa::st_wb(dst_token.get_src_token_global_idx_ptr(), rank_idx * kNumMaxTokensPerRank + token_idx);
                                }
                            }
                        }
                    }

                    // Release staged tokens to the partner's forwarders in small batches
                    if constexpr (kForward) {
                        if (forward_lane_idx >= 0 and ++num_staged % kForwardTailBatch == 0)
                            publish_staged(num_staged);
                    }
                }
                if constexpr (kForward) {
                    if (do_remote)
                        publish_staged(num_staged | kForwardDoneBit);
                }
            }
        } else if constexpr (kForward) {
            if (warp_idx >= kNumNotifyWarps + kNumDispatchWarps) {
                const int forwarder_idx = (warp_idx - kNumNotifyWarps - kNumDispatchWarps) * kNumSMs + sm_idx;
                forward_tokens(forwarder_idx, lane_idx, workspace_layout);
            }
        }

        // Final barrier to ensure data arrival (`kSyncAtStart = true` ensures all forwards finished)
        comm::gpu_barrier<kIsScaleupPCIe,
                          1,
                          kNumRanks,
                          kNumSMs,
                          kNumThreads,
                          kNumQPs,
                          kNumTimeoutCycles,
                          comm::kDispatchTag1,
                          true,
                          true,
                          false>(handle, workspace_layout.get_barrier_signals(), 0, rank_idx, sm_idx, thread_idx);

        // Clean atomic counters
        EP_STATIC_ASSERT(kNumRanks <= kNumThreads, "Insufficient threads");
        if (not kReuseSlotIndices and sm_idx == 0 and thread_idx < kNumRanks)
            atomic::st_relaxed(workspace_layout.get_scaleup_atomic_sender_counter() + thread_idx, 0);
        if (kForward and sm_idx == 0 and thread_idx < kNumRanks)
            atomic::st_relaxed(workspace_layout.get_forward_sender_counter() + thread_idx, 0);
        if (kForward and sm_idx == 0 and thread_idx == 0) {
            forward_metadata[0] = atomic::ld_relaxed(workspace_layout.get_forward_row_counter_ptr());
            atomic::st_relaxed(workspace_layout.get_forward_row_counter_ptr(), 0);
        }
        if constexpr (kEmitForwardMetadata) {
            if (sm_idx == 0 and warp_idx == 0) {
                int* staged_meta = workspace_layout.get_direct_forward_meta_ptr();
                const int scan_tokens = sycl::min(max_peer_tokens, kNumMaxTokensPerRank);
                int total_rows = 0;
                for (int base = 0; base < scan_tokens; base += 32) {
                    const int idx = base + lane_idx;
                    int packed = 0;
                    if (idx < scan_tokens) {
                        packed = visa::ld_volatile(staged_meta + idx);
                        if (packed != 0)
                            visa::st_relaxed_sys(staged_meta + idx, 0);
                    }
                    const int valid = packed != 0 ? 1 : 0;
                    const int inc_sum = warp::warp_inclusive_sum(valid, lane_idx);
                    if (valid) {
                        const int row_idx = total_rows + inc_sum;
                        forward_metadata[row_idx * 3 + 0] = idx;
                        forward_metadata[row_idx * 3 + 1] = packed & 0xff;
                        forward_metadata[row_idx * 3 + 2] = packed >> 8;
                    }
                    total_rows += warp::exchange(inc_sum, 31);
                }
                if (lane_idx == 0)
                    forward_metadata[0] = total_rows;
            }
        }
    }
};

}  // namespace deep_symm::ep_v2::ep
