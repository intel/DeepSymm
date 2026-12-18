#pragma once

#include <cstdint>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>

namespace deep_symm::ep_v2::layout {

// Rank-major double-buffered layout for Direct-Write Low-Latency (DW-LL) dispatch.
//   - recv_x            : [num_ranks, num_max_tokens_per_rank, num_hidden_bytes] (bytes)
//   - recv_sf           : [num_ranks, num_max_tokens_per_rank, num_sf_packs]     (sf_pack_t, optional)
//   - recv_topk_idx     : [num_ranks, num_max_tokens_per_rank, num_topk]         (topk_idx_t)
//   - recv_topk_weights : [num_ranks, num_max_tokens_per_rank, num_topk]         (float)
struct DirectLLDispatchLayout {
    int num_ranks;
    int num_max_tokens_per_rank;
    int num_hidden_bytes;
    int num_sf_packs;
    int num_topk;
    void* base;

    int64_t x_bytes;
    int64_t sf_bytes;
    int64_t topk_idx_bytes;
    int64_t topk_weights_bytes;
    int64_t single_buf_bytes;

    inline DirectLLDispatchLayout(const int& num_ranks,
                                  const int& num_max_tokens_per_rank,
                                  const int& num_hidden_bytes,
                                  const int& num_sf_packs,
                                  const int& num_topk,
                                  void* base = nullptr)
        : num_ranks(num_ranks),
          num_max_tokens_per_rank(num_max_tokens_per_rank),
          num_hidden_bytes(num_hidden_bytes),
          num_sf_packs(num_sf_packs),
          num_topk(num_topk),
          base(base) {
        EP_UNIFIED_ASSERT(num_hidden_bytes % kNumTokenAlignmentBytes == 0);
        const int64_t total_slots = static_cast<int64_t>(num_ranks) * num_max_tokens_per_rank;
        x_bytes = math::align<int64_t>(total_slots * num_hidden_bytes, kNumRDMAAlignmentBytes);
        sf_bytes = math::align<int64_t>(total_slots * num_sf_packs * static_cast<int64_t>(sizeof(sf_pack_t)), kNumRDMAAlignmentBytes);
        topk_idx_bytes = math::align<int64_t>(total_slots * num_topk * static_cast<int64_t>(sizeof(topk_idx_t)), kNumRDMAAlignmentBytes);
        topk_weights_bytes = math::align<int64_t>(total_slots * num_topk * static_cast<int64_t>(sizeof(float)), kNumRDMAAlignmentBytes);
        single_buf_bytes = x_bytes + sf_bytes + topk_idx_bytes + topk_weights_bytes;
    }

    inline int64_t get_total_bytes() const { return single_buf_bytes * 2; }

    inline void* get_buf_base(const int& buf_idx) const {
        return static_cast<uint8_t*>(base) + single_buf_bytes * static_cast<int64_t>(buf_idx);
    }

    inline void* get_recv_x_ptr(const int& buf_idx) const { return get_buf_base(buf_idx); }

    inline sf_pack_t* get_recv_sf_ptr(const int& buf_idx) const {
        return reinterpret_cast<sf_pack_t*>(static_cast<uint8_t*>(get_buf_base(buf_idx)) + x_bytes);
    }

    inline topk_idx_t* get_recv_topk_idx_ptr(const int& buf_idx) const {
        return reinterpret_cast<topk_idx_t*>(static_cast<uint8_t*>(get_buf_base(buf_idx)) + x_bytes + sf_bytes);
    }

    inline float* get_recv_topk_weights_ptr(const int& buf_idx) const {
        return reinterpret_cast<float*>(static_cast<uint8_t*>(get_buf_base(buf_idx)) + x_bytes + sf_bytes + topk_idx_bytes);
    }

    inline void* get_token_x_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return static_cast<uint8_t*>(get_recv_x_ptr(buf_idx)) + slot * num_hidden_bytes;
    }

    inline sf_pack_t* get_token_sf_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return get_recv_sf_ptr(buf_idx) + slot * num_sf_packs;
    }

    inline topk_idx_t* get_token_topk_idx_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return get_recv_topk_idx_ptr(buf_idx) + slot * num_topk;
    }

    inline float* get_token_topk_weights_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return get_recv_topk_weights_ptr(buf_idx) + slot * num_topk;
    }
};

// Rank-major double-buffered layout for Direct-Write Low-Latency (DW-LL) combine.
// Placed at the tail of the symmetric buffer so it does not overlap with dispatch buffers at offset 0.
// Each slot `[buf_idx][src_rank][token_idx]` holds BF16 hidden payload plus optional 64B-aligned top-k weights.
// When `num_topk_weights == 0`, each slot is strictly `num_hidden_bytes` (zero extra overhead).
struct DirectLLCombineLayout {
    int num_ranks;
    int num_max_tokens_per_rank;
    int num_hidden_bytes;
    int num_topk_weights;
    void* base;

    int64_t hidden_stride_bytes;
    int64_t token_stride_bytes;
    int64_t single_buf_bytes;

    inline DirectLLCombineLayout(const int& num_ranks,
                                 const int& num_max_tokens_per_rank,
                                 const int& num_hidden_bytes,
                                 void* base = nullptr,
                                 const int& num_topk_weights = 0)
        : num_ranks(num_ranks),
          num_max_tokens_per_rank(num_max_tokens_per_rank),
          num_hidden_bytes(num_hidden_bytes),
          num_topk_weights(num_topk_weights),
          base(base) {
        EP_UNIFIED_ASSERT(num_hidden_bytes % kNumTokenAlignmentBytes == 0);
        if (num_topk_weights > 0) {
            hidden_stride_bytes = math::align<int64_t>(num_hidden_bytes, kNumRDMAAlignmentBytes);
            const int64_t weights_bytes =
                math::align<int64_t>(static_cast<int64_t>(num_topk_weights) * static_cast<int64_t>(sizeof(float)), kNumRDMAAlignmentBytes);
            token_stride_bytes = hidden_stride_bytes + weights_bytes;
        } else {
            hidden_stride_bytes = num_hidden_bytes;
            token_stride_bytes = num_hidden_bytes;
        }
        const int64_t total_slots = static_cast<int64_t>(num_ranks) * num_max_tokens_per_rank;
        // Reserve a fixed half-buffer stride covering up to 32 top-k weights per slot (128 B) so `buf[0]` and `buf[1]`
        // stay strictly disjoint even when callers alternate with/without `topk_weights` across consecutive epochs.
        const int64_t max_slot_bytes = math::align<int64_t>(num_hidden_bytes, kNumRDMAAlignmentBytes) + 128;
        single_buf_bytes = math::align<int64_t>(total_slots * max_slot_bytes, kNumRDMAAlignmentBytes);
    }

    inline int64_t get_total_bytes() const { return single_buf_bytes * 2; }

    inline void* get_buf_base(const int& buf_idx) const {
        return static_cast<uint8_t*>(base) + single_buf_bytes * static_cast<int64_t>(buf_idx);
    }

    inline void* get_token_x_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return static_cast<uint8_t*>(get_buf_base(buf_idx)) + slot * token_stride_bytes;
    }

    inline float* get_token_w_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        return reinterpret_cast<float*>(static_cast<uint8_t*>(get_token_x_ptr(buf_idx, src_rank, token_idx)) + hidden_stride_bytes);
    }
};

// Internal AoS-per-token double-buffered P2P staging layout for Expanded DW-LL dispatch.
// Each `[buf_idx][src_rank][token_idx]` slot holds contiguous 64B-aligned fields:
//   [hidden (aligned to 64B) | sf (aligned to 64B) | meta (aligned to 64B)]
// When `ceil_div(num_topk, 2) + num_topk <= 16` (all `num_topk <= 10`) and `num_experts <= 32767`,
// `meta` packs `int16_t topk_idx[num_topk]` + `float topk_weights[num_topk]` into a single 64B cacheline.
// Otherwise `meta` stores `int32_t topk_idx[num_topk]` followed by `float topk_weights[num_topk]`.
struct DirectLLExpandedCommLayout {
    int num_ranks;
    int num_max_tokens_per_rank;
    int num_hidden_bytes;
    int num_sf_packs;
    int num_topk;
    void* base;

    int64_t hidden_bytes;
    int64_t sf_bytes;
    int64_t meta_idx_bytes;
    int64_t meta_bytes;
    int64_t token_stride_bytes;
    int64_t single_buf_bytes;

    static constexpr bool can_pack_meta64(const int& num_topk, const int& num_experts) {
        return math::constexpr_ceil_div(num_topk, 2) + num_topk <= 16 and num_experts <= 32767;
    }

    inline DirectLLExpandedCommLayout(const int& num_ranks,
                                      const int& num_max_tokens_per_rank,
                                      const int& num_hidden_bytes,
                                      const int& num_sf_packs,
                                      const int& num_topk,
                                      const int& num_experts,
                                      void* base = nullptr)
        : num_ranks(num_ranks),
          num_max_tokens_per_rank(num_max_tokens_per_rank),
          num_hidden_bytes(num_hidden_bytes),
          num_sf_packs(num_sf_packs),
          num_topk(num_topk),
          base(base) {
        EP_UNIFIED_ASSERT(num_hidden_bytes % kNumTokenAlignmentBytes == 0);
        hidden_bytes = math::align<int64_t>(num_hidden_bytes, kNumRDMAAlignmentBytes);
        sf_bytes =
            math::align<int64_t>(static_cast<int64_t>(num_sf_packs) * static_cast<int64_t>(sizeof(sf_pack_t)), kNumRDMAAlignmentBytes);
        if (can_pack_meta64(num_topk, num_experts)) {
            meta_idx_bytes = 0;
            meta_bytes = kNumRDMAAlignmentBytes;
        } else {
            meta_idx_bytes =
                math::align<int64_t>(static_cast<int64_t>(num_topk) * static_cast<int64_t>(sizeof(int)), kNumRDMAAlignmentBytes);
            const int64_t meta_w_bytes =
                math::align<int64_t>(static_cast<int64_t>(num_topk) * static_cast<int64_t>(sizeof(float)), kNumRDMAAlignmentBytes);
            meta_bytes = meta_idx_bytes + meta_w_bytes;
        }
        token_stride_bytes = hidden_bytes + sf_bytes + meta_bytes;
        const int64_t total_slots = static_cast<int64_t>(num_ranks) * num_max_tokens_per_rank;
        single_buf_bytes = math::align<int64_t>(total_slots * token_stride_bytes, kNumRDMAAlignmentBytes);
    }

    inline int64_t get_total_bytes() const { return single_buf_bytes * 2; }

    inline uint8_t* get_slot_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        const int64_t slot = static_cast<int64_t>(src_rank) * num_max_tokens_per_rank + token_idx;
        return static_cast<uint8_t*>(base) + single_buf_bytes * static_cast<int64_t>(buf_idx) + slot * token_stride_bytes;
    }

    inline void* get_token_x_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        return get_slot_ptr(buf_idx, src_rank, token_idx);
    }

    inline sf_pack_t* get_token_sf_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        return reinterpret_cast<sf_pack_t*>(get_slot_ptr(buf_idx, src_rank, token_idx) + hidden_bytes);
    }

    inline int* get_token_meta_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        return reinterpret_cast<int*>(get_slot_ptr(buf_idx, src_rank, token_idx) + hidden_bytes + sf_bytes);
    }

    inline int* get_token_meta_weights_ptr(const int& buf_idx, const int& src_rank, const int& token_idx) const {
        return reinterpret_cast<int*>(get_slot_ptr(buf_idx, src_rank, token_idx) + hidden_bytes + sf_bytes + meta_idx_bytes);
    }
};

}  // namespace deep_symm::ep_v2::layout
