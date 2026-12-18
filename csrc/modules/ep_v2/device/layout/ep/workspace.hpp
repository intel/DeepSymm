#pragma once

#include <cstdint>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/layout/common/barrier.hpp>

namespace deep_symm::ep_v2::layout {

// Same layout as upstream, including the hybrid-only (scaleout / channel) fields
struct alignas(kNumRDMAAlignmentBytes) EPSignals {
    static constexpr int kNumMaxExperts = 2048;
    static constexpr int kNumMaxExpertsPerRank = 512;
    static constexpr int kNumMaxChannels = 1280;
    // Combine forwarding workspace limits (up to 4 ranks per NUMA domain, up to 262144 tokens/rank)
    static constexpr int kNumMaxCombineTokens = 262144;
    static constexpr int kNumMaxCombineForwardFlags = 4 * kNumMaxCombineTokens;
    static constexpr int kNumMaxNumaPeers = 3;

    BarrierSignals barrier_signals;
    int64_t notify_reduction[kNumMaxRanks + kNumMaxExperts];
    int64_t scaleup_rank_expert_count[2][kNumMaxRanks + kNumMaxExperts];
    int scaleup_atomic_sender_count[kNumMaxRanks];
    int scaleout_rank_expert_count[2][kNumMaxRanks + kNumMaxExperts];
    int64_t scaleout_channel_signaled_tail[kNumMaxChannels][kNumMaxRanks];
    int channel_scaleup_tail[kNumMaxChannels][kNumMaxRanks];
    int lb_chunk_idx_counter;
    // Cross-NUMA forwarding: per-destination slot counters of the forwarder, its forwarded-row counter, the partner's
    // per-channel staging tails, the partner's self-staged slot redirection table, and the dynamic channel work queue
    int forward_sender_count[kNumMaxRanks];
    int forward_row_count;
    int forward_next_channel;
    int forward_channel_tail[kNumMaxChannels];
    int dispatch_partner_staged_slot[kNumMaxCombineTokens];
    int direct_forward_meta[kNumMaxCombineTokens];
    // Combine forwarding: per-token ready flags (with epoch), self-metadata lookup, and monotonic token-order maps
    int combine_forward_epoch;
    int combine_forward_flag[kNumMaxCombineForwardFlags];
    int combine_self_meta_idx[kNumMaxCombineTokens];
    int combine_staging_lookup[kNumMaxNumaPeers][kNumMaxCombineTokens];
    int combine_fwd_lookup[kNumMaxCombineTokens];
    // Direct-Write Low-Latency (DW-LL) dispatch signals (double-buffered, 0 barrier / 0 notify / 0 sync_grid)
    // Packed 64-bit signal per `(buf_idx, word_idx, src_rank)`: `(uint64_t(epoch) << 32) | mask_word32`
    // (`word_idx == 0` for tokens [0..31], `word_idx == 1` for tokens [32..63])
    // Monotonic epoch counter; selects double-buffer slot via `epoch & 1`
    int direct_ll_epoch;
    // Local warp completion counter to trigger remote peer signaling
    int direct_ll_done_warps;
    // Local staging of 64-bit sent-token bitmask per destination peer
    alignas(64) uint64_t direct_ll_local_peer_mask[kNumMaxScaleupRanks];
    // Double-buffered remote `(epoch << 32) | mask_word32` per `[buf][word][src_rank]`
    alignas(64) uint64_t direct_ll_peer_signal[2][2][kNumMaxScaleupRanks];
    // Direct-Write Low-Latency (DW-LL) combine signals (double-buffered, 0 prologue barrier / 0 sync_grid / fused reduce)
    // Device-side monotonic epoch counter (graph-replay safe: incremented inside the kernel, never baked into capture args)
    alignas(64) int direct_ll_combine_epoch;
    // Local SM completion counter for Phase 1 P2P sends
    alignas(64) int direct_ll_combine_done_sms;
    // Local ready-epoch flag waking peer SMs for Phase 2 fused reduce
    int direct_ll_combine_ready_epoch;
    // Double-buffered remote peer completion epoch per `[buf][src_rank]`
    alignas(64) int direct_ll_combine_peer_done_epoch[2][kNumMaxScaleupRanks];
    // Direct-Write Low-Latency (DW-LL) expanded dispatch signals & L3 scratch (0 prologue barrier / 0 epilogue kernel)
    // Supports up to `kDirectLLExpMaxTokens = 8192` tokens/rank (`256` 32-bit mask words per rank):
    //   - For `T <= 64`: fast single-wave 64-bit packed `(epoch << 32) | mask_word32` in `direct_ll_exp_peer_signal[2][2][rank]`
    //   - For `T > 64`: multi-word bitmask in `direct_ll_exp_peer_mask_words[2][rank][256]` + `direct_ll_exp_peer_done_epoch[2][rank]`
    static constexpr int kDirectLLExpMaxTokens = 8192;
    static constexpr int kDirectLLExpMaxMaskWords = kDirectLLExpMaxTokens / 32;
    // Device-side monotonic epoch counter for Expanded DW-LL dispatch (graph-replay safe)
    alignas(64) int direct_ll_exp_epoch;
    // Phase 1 (P2P send) local SM completion counter
    alignas(64) int direct_ll_exp_done_sms;
    // Phase 1 local ready-epoch flag after all peers finish P2P sends
    int direct_ll_exp_ready_epoch1;
    // Phase 2 (token/expert counting & prefix sum) local SM completion counter
    int direct_ll_exp_count_done_sms;
    // Phase 2 local ready-epoch flag before Phase 3 local expand/scatter
    int direct_ll_exp_ready_epoch2;
    // Fast-path (T <= 64) local 64-bit sent-token mask per peer
    alignas(64) uint64_t direct_ll_exp_local_peer_mask[kNumMaxScaleupRanks];
    // Fast-path (T <= 64) double-buffered remote `(epoch << 32) | mask_word32`
    alignas(64) uint64_t direct_ll_exp_peer_signal[2][2][kNumMaxScaleupRanks];
    // Fast-path (T <= 64) cached received 64-bit token mask per `src_rank`
    alignas(64) uint64_t direct_ll_exp_recv_mask[kNumMaxScaleupRanks];
    // Multi-word (T > 64) local sent-token bitmask per peer
    alignas(64) uint32_t direct_ll_exp_local_peer_mask_words[kNumMaxScaleupRanks][kDirectLLExpMaxMaskWords];
    // Multi-word (T > 64) double-buffered remote bitmask per `[buf][src_rank]`
    alignas(64) uint32_t direct_ll_exp_peer_mask_words[2][kNumMaxScaleupRanks][kDirectLLExpMaxMaskWords];
    // Multi-word (T > 64) double-buffered remote completion epoch per `[buf][src_rank]`
    alignas(64) int direct_ll_exp_peer_done_epoch[2][kNumMaxScaleupRanks];
    // Multi-word (T > 64) cached received bitmask per `src_rank`
    alignas(64) uint32_t direct_ll_exp_recv_mask_words[kNumMaxScaleupRanks][kDirectLLExpMaxMaskWords];
    // Exclusive prefix sum of received token counts across `src_rank`
    alignas(64) int direct_ll_exp_psum_rank[kNumMaxScaleupRanks];
    // Received token count per local expert
    alignas(64) int direct_ll_exp_expert_counts[kNumMaxExpertsPerRank];
    // Exclusive prefix sum (output offset) per local expert
    alignas(64) int direct_ll_exp_expert_offsets[kNumMaxExpertsPerRank];
    // Packed uint16_t host counts for Expanded DW-LL `do_cpu_sync=true` (`count + 1`, 0 = not ready; 8 per int4_t)
    // Host-readable per-rank token counts (`count + 1`, 0 = pending)
    alignas(64) uint16_t direct_ll_exp_host_rank_counts[32];
    // Host-readable per-local-expert token counts (`count + 1`, 0 = pending)
    alignas(64) uint16_t direct_ll_exp_host_expert_counts[kNumMaxExpertsPerRank];
};
EP_STATIC_ASSERT(sizeof(EPSignals) <= kNumMaxSignalBytes, "Too many signals");

struct EPWorkspaceLayout {
    EPSignals& signals;

    int num_ranks;
    int num_scaleout_ranks, num_scaleup_ranks;
    int num_experts, num_experts_per_rank;

    inline EPWorkspaceLayout(void* base, const int& num_scaleout_ranks, const int& num_scaleup_ranks, const int& num_experts)
        : signals(*static_cast<EPSignals*>(base)),
          num_ranks(num_scaleout_ranks * num_scaleup_ranks),
          num_scaleout_ranks(num_scaleout_ranks),
          num_scaleup_ranks(num_scaleup_ranks),
          num_experts(num_experts),
          num_experts_per_rank(num_experts / num_ranks) {
        EP_UNIFIED_ASSERT(num_experts % num_ranks == 0);
        EP_UNIFIED_ASSERT(num_ranks <= kNumMaxRanks);
        EP_UNIFIED_ASSERT(num_experts <= EPSignals::kNumMaxExperts);
        EP_UNIFIED_ASSERT(num_experts_per_rank <= EPSignals::kNumMaxExpertsPerRank);
    }

    static constexpr int64_t get_num_bytes() { return sizeof(EPSignals); }

    inline BarrierSignals& get_barrier_signals() const { return signals.barrier_signals; }

    inline int64_t* get_notify_reduction_workspace_ptr() const { return signals.notify_reduction; }

    template <bool kIsSendBuffer>
    inline int64_t* get_scaleup_rank_expert_count_ptr() const {
        return signals.scaleup_rank_expert_count[not kIsSendBuffer];
    }

    template <bool kIsSendBuffer>
    inline int64_t* get_scaleup_rank_count_ptr() const {
        return get_scaleup_rank_expert_count_ptr<kIsSendBuffer>();
    }

    template <bool kIsSendBuffer>
    inline int64_t* get_scaleup_expert_count_ptr() const {
        return get_scaleup_rank_expert_count_ptr<kIsSendBuffer>() + num_scaleup_ranks;
    }

    inline int* get_scaleup_atomic_sender_counter() const { return signals.scaleup_atomic_sender_count; }

    template <bool kIsSendBuffer>
    inline int* get_scaleout_rank_expert_count_ptr() const {
        return signals.scaleout_rank_expert_count[not kIsSendBuffer];
    }

    template <bool kIsSendBuffer>
    inline int* get_scaleout_rank_count_ptr(const int& scaleout_rank_idx = 0, const int& scaleup_rank_idx = 0) const {
        return get_scaleout_rank_expert_count_ptr<kIsSendBuffer>() + scaleout_rank_idx * num_scaleup_ranks + scaleup_rank_idx;
    }

    template <bool kIsSendBuffer>
    inline int* get_scaleout_expert_count_ptr(const int& scaleout_rank_idx = 0, const int& expert_idx = 0) const {
        return get_scaleout_rank_expert_count_ptr<kIsSendBuffer>() + num_ranks +
            scaleout_rank_idx * num_scaleup_ranks * num_experts_per_rank + expert_idx;
    }

    inline int64_t* get_scaleout_channel_signaled_tail_ptr(const int& channel_idx, const int& scaleout_rank_idx) const {
        return &signals.scaleout_channel_signaled_tail[channel_idx][scaleout_rank_idx];
    }

    inline int* get_channel_scaleup_tail_ptr(const int& channel_idx, const int& scaleup_rank_idx) const {
        return &signals.channel_scaleup_tail[channel_idx][scaleup_rank_idx];
    }

    inline int* get_lb_chunk_idx_counter_ptr() const { return &signals.lb_chunk_idx_counter; }

    inline int* get_forward_sender_counter() const { return signals.forward_sender_count; }

    inline int* get_forward_row_counter_ptr() const { return &signals.forward_row_count; }

    inline int* get_forward_next_channel_ptr() const { return &signals.forward_next_channel; }

    inline int* get_forward_channel_tail_ptr(const int& channel_idx) const { return &signals.forward_channel_tail[channel_idx]; }

    inline int* get_dispatch_partner_staged_slot_ptr() const { return signals.dispatch_partner_staged_slot; }

    inline int* get_direct_forward_meta_ptr() const { return signals.direct_forward_meta; }

    inline int* get_combine_forward_epoch_ptr() const { return &signals.combine_forward_epoch; }

    inline int* get_combine_forward_flag_ptr() const { return signals.combine_forward_flag; }

    inline int* get_combine_self_meta_idx_ptr() const { return signals.combine_self_meta_idx; }

    inline int* get_combine_staging_lookup_ptr(const int& peer_idx) const { return signals.combine_staging_lookup[peer_idx]; }

    inline int* get_combine_fwd_lookup_ptr() const { return signals.combine_fwd_lookup; }

    inline int* get_direct_ll_epoch_ptr() const { return &signals.direct_ll_epoch; }

    inline int* get_direct_ll_done_warps_ptr() const { return &signals.direct_ll_done_warps; }

    inline uint64_t* get_direct_ll_local_peer_mask_ptr() const { return signals.direct_ll_local_peer_mask; }

    inline uint64_t* get_direct_ll_peer_signal_ptr(const int& buf_idx, const int& word_idx = 0) const {
        return signals.direct_ll_peer_signal[buf_idx][word_idx];
    }

    inline int* get_direct_ll_combine_epoch_ptr() const { return &signals.direct_ll_combine_epoch; }

    inline int* get_direct_ll_combine_done_sms_ptr() const { return &signals.direct_ll_combine_done_sms; }

    inline int* get_direct_ll_combine_ready_epoch_ptr() const { return &signals.direct_ll_combine_ready_epoch; }

    inline int* get_direct_ll_combine_peer_done_epoch_ptr(const int& buf_idx) const {
        return signals.direct_ll_combine_peer_done_epoch[buf_idx];
    }

    inline int* get_direct_ll_exp_epoch_ptr() const { return &signals.direct_ll_exp_epoch; }

    inline int* get_direct_ll_exp_done_sms_ptr() const { return &signals.direct_ll_exp_done_sms; }

    inline int* get_direct_ll_exp_ready_epoch1_ptr() const { return &signals.direct_ll_exp_ready_epoch1; }

    inline int* get_direct_ll_exp_count_done_sms_ptr() const { return &signals.direct_ll_exp_count_done_sms; }

    inline int* get_direct_ll_exp_ready_epoch2_ptr() const { return &signals.direct_ll_exp_ready_epoch2; }

    inline uint64_t* get_direct_ll_exp_local_peer_mask_ptr() const { return signals.direct_ll_exp_local_peer_mask; }

    inline uint64_t* get_direct_ll_exp_peer_signal_ptr(const int& buf_idx, const int& word_idx = 0) const {
        return signals.direct_ll_exp_peer_signal[buf_idx][word_idx];
    }

    inline uint64_t* get_direct_ll_exp_recv_mask_ptr() const { return signals.direct_ll_exp_recv_mask; }

    inline uint32_t* get_direct_ll_exp_local_peer_mask_words_ptr(const int& peer_rank) const {
        return signals.direct_ll_exp_local_peer_mask_words[peer_rank];
    }

    inline uint32_t* get_direct_ll_exp_peer_mask_words_ptr(const int& buf_idx, const int& src_rank) const {
        return signals.direct_ll_exp_peer_mask_words[buf_idx][src_rank];
    }

    inline int* get_direct_ll_exp_peer_done_epoch_ptr(const int& buf_idx) const { return signals.direct_ll_exp_peer_done_epoch[buf_idx]; }

    inline uint32_t* get_direct_ll_exp_recv_mask_words_ptr(const int& src_rank) const {
        return signals.direct_ll_exp_recv_mask_words[src_rank];
    }

    inline int* get_direct_ll_exp_psum_rank_ptr() const { return signals.direct_ll_exp_psum_rank; }

    inline int* get_direct_ll_exp_expert_counts_ptr() const { return signals.direct_ll_exp_expert_counts; }

    inline int* get_direct_ll_exp_expert_offsets_ptr() const { return signals.direct_ll_exp_expert_offsets; }

    inline uint16_t* get_direct_ll_exp_host_rank_counts_ptr() const { return signals.direct_ll_exp_host_rank_counts; }

    inline uint16_t* get_direct_ll_exp_host_expert_counts_ptr() const { return signals.direct_ll_exp_host_expert_counts; }
};

}  // namespace deep_symm::ep_v2::layout
