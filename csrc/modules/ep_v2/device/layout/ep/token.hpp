#pragma once

#include <algorithm>
#include <cstdint>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>

namespace deep_symm::ep_v2::layout {

struct TokenLayout {
    int num_hidden_bytes, num_sf_bytes;
    bool with_metadata;
    int num_topk, num_metadata_bytes;
    void* base;

    inline TokenLayout(
        const int& num_hidden_bytes, const int& num_sf_bytes, const int& num_topk, const bool& with_metadata, void* base = nullptr)
        : num_hidden_bytes(num_hidden_bytes),
          num_sf_bytes(num_sf_bytes),
          with_metadata(with_metadata),
          num_topk(num_topk),
          num_metadata_bytes(num_topk * (sizeof(int) + sizeof(float)) + (with_metadata ? (1 + num_topk) * sizeof(int) : 0)),
          base(base) {
        EP_STATIC_ASSERT(sizeof(int) == sizeof(float), "Invalid size assumption");
        EP_UNIFIED_ASSERT(num_hidden_bytes % kNumTokenAlignmentBytes == 0);
    }

    template <typename dtype_t = int>
    inline dtype_t get_num_bytes() const {
        const auto num_data_bytes =
            math::align<int>(math::align(num_hidden_bytes, kNumRDMAAlignmentBytes) + math::align(num_sf_bytes, kNumRDMAAlignmentBytes) +
                                 math::align(std::max<int>(num_metadata_bytes, kNumRDMAAlignmentBytes), kNumRDMAAlignmentBytes),
                             kNumRDMAAlignmentBytes);
        return static_cast<dtype_t>(num_data_bytes);
    }

    inline void* get_base_ptr() const { return base; }

    inline void set_base_ptr(void* ptr) { base = ptr; }

    inline void* get_hidden_ptr() const { return get_base_ptr(); }

    inline sf_pack_t* get_sf_ptr() const {
        return math::advance_ptr<sf_pack_t>(base, math::align(num_hidden_bytes, kNumRDMAAlignmentBytes));
    }

    inline int* get_metadata_ptr() const { return math::advance_ptr<int>(get_sf_ptr(), math::align(num_sf_bytes, kNumRDMAAlignmentBytes)); }

    inline int* get_topk_idx_ptr() const { return get_metadata_ptr(); }

    inline float* get_topk_weights_ptr() const { return math::advance_ptr<float>(get_metadata_ptr(), num_topk * sizeof(int)); }

    inline int* get_src_token_global_idx_ptr() const { return math::advance_ptr<int>(get_topk_weights_ptr(), num_topk * sizeof(float)); }
};

struct BufferLayout {
    TokenLayout token_layout;
    int num_ranks;
    int num_max_tokens_per_rank;

    void* base;

    inline BufferLayout(const TokenLayout& token_layout, const int& num_ranks, const int& max_num_tokens_per_rank, void* base = nullptr)
        : token_layout(token_layout), num_ranks(num_ranks), num_max_tokens_per_rank(max_num_tokens_per_rank), base(base) {}

    inline int64_t get_num_bytes_per_token() const { return token_layout.get_num_bytes<int64_t>(); }

    inline int64_t get_num_bytes_per_rank() const { return num_max_tokens_per_rank * get_num_bytes_per_token(); }

    inline int64_t get_num_bytes() const { return get_num_bytes_per_rank() * num_ranks; }

    inline void* get_buffer_end_ptr() const { return math::advance_ptr(base, get_num_bytes()); }

    inline BufferLayout get_rank_buffer(const int& rank_idx) const {
        return BufferLayout(token_layout, 1, num_max_tokens_per_rank, static_cast<int8_t*>(base) + get_num_bytes_per_rank() * rank_idx);
    }

    inline TokenLayout get_token_buffer(const int& token_idx, const bool& global = false) const {
        EP_UNIFIED_ASSERT(num_ranks == 1 or global);
        return TokenLayout(token_layout.num_hidden_bytes,
                           token_layout.num_sf_bytes,
                           token_layout.num_topk,
                           token_layout.with_metadata,
                           static_cast<int8_t*>(base) + token_layout.get_num_bytes<int64_t>() * token_idx);
    }
};

// Dispatch token: hidden, scale factors and metadata (top-k indices and weights, source token index)
inline TokenLayout get_dispatch_token_layout(const int& num_hidden_bytes, const int& num_sf_packs, const int& num_topk) {
    return TokenLayout(num_hidden_bytes, num_sf_packs * static_cast<int>(sizeof(sf_pack_t)), num_topk, true);
}

// Combine token: hidden and top-k weights
inline TokenLayout get_combine_token_layout(const int& hidden, const int& elem_size, const int& num_topk) {
    return TokenLayout(hidden * elem_size, 0, num_topk, false);
}

}  // namespace deep_symm::ep_v2::layout
