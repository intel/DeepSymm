#include <torch/library.h>

#include <cstdlib>
#include <optional>
#include <type_traits>

#include "../collectives/RingISHMEMCommon.hpp"
#include "ring_config.hpp"

#ifndef AT_DISPATCH_NON_FP4_PERMUTE_DTYPES
#define AT_DISPATCH_NON_FP4_PERMUTE_DTYPES(scalar_type, name, ...)                                                                \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__);                                                                 \
                       AT_DISPATCH_CASE(at::kFloat8_e4m3fn, __VA_ARGS__);                                                         \
                       AT_DISPATCH_CASE(at::kFloat8_e5m2, __VA_ARGS__);                                                           \
                       AT_DISPATCH_CASE(at::kFloat8_e8m0fnu, __VA_ARGS__);                                                        \
                       AT_DISPATCH_CASE(at::kChar, __VA_ARGS__))
#endif

namespace deep_symm::ring_ishmem {
namespace {

// ===========================================================================
// Fused ring allgather + MoE permute over the dual-path iSHMEM ring.
//
// Communication mirrors RingAllgatherISHMEM.cpp / RingReduceScatterISHMEM.cpp
// (and shares their house style with AllreduceISHMEM.cpp):
//   * the direct-vs-NIC transport decision is made once per ring edge
//     (`right_uses_nic` / `left_uses_nic`, from `topology[rank]`/`topology[left]`)
//     rather than per work-group or per nic_fraction split;
//   * received blocks land in an internal symmetric iSHMEM workspace;
//   * the same per-step signal pad coordinates both transports.
//
// Local work mirrors RingAllgatherPermute.cpp:
//   * each completed block is written into gather_output;
//   * each gathered token is scattered into remap_output according to
//     scatter_idx;
//   * optional top-k weights / FP8 or MXFP4 scale metadata are relayed through
//     internal symmetric workspaces and materialized into global/permuted
//     outputs alongside the token data path.
// ===========================================================================

struct RingMetaPtrs {
    const int64_t* weights_rank_ptrs = nullptr;
    float* global_topk_weights = nullptr;
    int32_t topk_storage_stride = 0;
    const int64_t* scale_rank_ptrs = nullptr;
    void* global_scale = nullptr;
    void* permuted_scale = nullptr;
    int32_t scale_cols = 0;
    int32_t scale_elem_bytes = 0;
    bool has_scale = false;
};

inline size_t align_up(size_t value, size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

inline void compute_launch_tokens_ishmem(
    int64_t num_tokens_per_rank, int64_t hidden, int64_t element_size, int32_t threads, int32_t& num_wg, int64_t& tokens_per_wg) {
    const int32_t max_wg =
        std::min(max_work_groups("RING_ISHMEM_ALLGATHER_MAX_WG"), deep_symm::moe_tp::ring_allgather_permute_push_max_wg_runtime());
    const int64_t shard_bytes = num_tokens_per_rank * hidden * element_size;
    int32_t candidate_wg = 1;
    int64_t bytes_per_wg = shard_bytes;
    compute_launch(shard_bytes, threads, 16, max_wg, candidate_wg, bytes_per_wg);
    int64_t tpw = (num_tokens_per_rank + candidate_wg - 1) / candidate_wg;
    if (tpw < 1)
        tpw = 1;
    int64_t nwg = (num_tokens_per_rank + tpw - 1) / tpw;
    if (nwg < 1)
        nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    tokens_per_wg = tpw;
}

inline RingMetaPtrs extract_ring_meta(const char* who,
                                      int64_t num_tokens,
                                      int64_t topk,
                                      int64_t remap_rows,
                                      int64_t world_size,
                                      const std::optional<at::Tensor>& weights_rank_ptrs,
                                      const std::optional<at::Tensor>& global_topk_weights,
                                      int64_t topk_storage_stride,
                                      const std::optional<at::Tensor>& scale_rank_ptrs,
                                      const std::optional<at::Tensor>& global_scale,
                                      const std::optional<at::Tensor>& permuted_scale,
                                      int64_t scale_cols) {
    RingMetaPtrs m;
    if (global_topk_weights.has_value()) {
        TORCH_CHECK(weights_rank_ptrs.has_value(), who, ": global_topk_weights requires weights_rank_ptrs");
        TORCH_CHECK(
            weights_rank_ptrs->dim() == 1 && weights_rank_ptrs->size(0) == world_size && weights_rank_ptrs->scalar_type() == at::kLong,
            who,
            ": weights_rank_ptrs must be int64[world_size]");
        TORCH_CHECK(global_topk_weights->scalar_type() == at::kFloat && global_topk_weights->is_contiguous() &&
                        global_topk_weights->numel() == num_tokens * topk,
                    who,
                    ": global_topk_weights must be contiguous float[num_tokens*topk]");
        TORCH_CHECK(topk_storage_stride >= topk, who, ": topk_storage_stride must be >= topk");
        m.weights_rank_ptrs = weights_rank_ptrs->data_ptr<int64_t>();
        m.global_topk_weights = global_topk_weights->data_ptr<float>();
        m.topk_storage_stride = static_cast<int32_t>(topk_storage_stride);
    }
    if (scale_rank_ptrs.has_value() && scale_cols > 0 && (global_scale.has_value() || permuted_scale.has_value())) {
        TORCH_CHECK(scale_rank_ptrs->dim() == 1 && scale_rank_ptrs->size(0) == world_size && scale_rank_ptrs->scalar_type() == at::kLong,
                    who,
                    ": scale_rank_ptrs must be int64[world_size]");
        m.scale_rank_ptrs = scale_rank_ptrs->data_ptr<int64_t>();
        m.scale_cols = static_cast<int32_t>(scale_cols);
        m.has_scale = true;
        auto check_scale_dtype = [&](at::ScalarType st) {
            TORCH_CHECK(st == at::kFloat || st == at::kFloat8_e8m0fnu, who, ": scale dtype must be float32 or float8_e8m0fnu");
            return c10::elementSize(st);
        };
        if (global_scale.has_value()) {
            m.scale_elem_bytes = static_cast<int32_t>(check_scale_dtype(global_scale->scalar_type()));
            TORCH_CHECK(global_scale->is_contiguous() && global_scale->size(0) == num_tokens && global_scale->size(1) == scale_cols,
                        who,
                        ": global_scale must be contiguous [num_tokens, scale_cols]");
            m.global_scale = global_scale->data_ptr();
        }
        if (permuted_scale.has_value()) {
            const int32_t eb = static_cast<int32_t>(check_scale_dtype(permuted_scale->scalar_type()));
            if (m.scale_elem_bytes != 0) {
                TORCH_CHECK(eb == m.scale_elem_bytes, who, ": global_scale and permuted_scale must have the same dtype");
            } else {
                m.scale_elem_bytes = eb;
            }
            TORCH_CHECK(permuted_scale->is_contiguous() && permuted_scale->size(0) == remap_rows && permuted_scale->size(1) == scale_cols,
                        who,
                        ": permuted_scale must be contiguous [remap_rows, scale_cols]");
            m.permuted_scale = permuted_scale->data_ptr();
        }
    }
    return m;
}

// 16-byte-vectorized scale/metadata scatter, mirroring relay_scale_meta_16b
// in RingAllgatherPermute.cpp: one wide load per row-chunk instead of
// SCALE_BYTES*scale_cols scalar byte copies, fanned out to the global-scale
// output and (per top-k slot) the permuted-scale output. Falls back to the
// scalar byte-copy path (handled by the caller) whenever scale_cols*SCALE_BYTES
// or any pointer isn't 16-byte aligned.
template <int SCALE_BYTES, typename scale_elem_t>
inline bool relay_scale_meta_16b(const scale_elem_t* src,
                                 scale_elem_t* global_dst,
                                 scale_elem_t* permuted_dst,
                                 const int32_t* scatter_idx,
                                 int64_t global_token,
                                 int64_t topk_base,
                                 int32_t topk,
                                 int32_t scale_cols,
                                 int32_t lid,
                                 int32_t lsize) {
    constexpr int32_t kVecBytes = 16;
    using vec_t = sycl::vec<uint8_t, kVecBytes>;
    const int32_t row_bytes = scale_cols * SCALE_BYTES;
    const uintptr_t pointers =
        reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(global_dst) | reinterpret_cast<uintptr_t>(permuted_dst);
    if (row_bytes % kVecBytes != 0 || pointers % kVecBytes != 0)
        return false;

    const int32_t vecs_per_row = row_bytes / kVecBytes;
    auto src_vec = reinterpret_cast<const vec_t*>(src);
    auto global_vec =
        global_dst != nullptr ? reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(global_dst) + global_token * row_bytes) : nullptr;
    for (int32_t vi = lid; vi < vecs_per_row; vi += lsize) {
        const vec_t value = src_vec[vi];
        if (global_vec != nullptr)
            global_vec[vi] = value;
        if (permuted_dst != nullptr) {
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t dst_row = scatter_idx[topk_base + k];
                if (dst_row >= 0) {
                    auto dst_vec =
                        reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(permuted_dst) + static_cast<int64_t>(dst_row) * row_bytes);
                    dst_vec[vi] = value;
                }
            }
        }
    }
    return true;
}

template <typename scalar_t, int VEC_SIZE, int SCALE_BYTES = 4>
struct RingAllgatherISHMEMPermuteKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
    static_assert(SCALE_BYTES == 1 || SCALE_BYTES == 4, "SCALE_BYTES must be 1 or 4");

    const scalar_t* input_shard_ptr;
    scalar_t* buffer_ptr;
    scalar_t* output_ptr;
    scalar_t* remap_ptr;
    uint64_t* pad;
    uint64_t* tag_buf;
    scalar_t* right_buffer_direct;
    uint64_t* right_pad_direct;
    float* weights_buffer_ptr;
    float* right_weights_buffer_direct;
    scale_elem_t* scale_buffer_ptr;
    scale_elem_t* right_scale_buffer_direct;
    const int64_t* weights_rank_ptrs;
    float* global_topk_weights_out;
    int32_t topk_storage_stride;
    const int64_t* scale_rank_ptrs;
    scale_elem_t* global_scale_out;
    scale_elem_t* permuted_scale_out;
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_wg;
    int32_t topk;
    int32_t scale_cols;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_wg;
    bool right_uses_nic;
    bool left_uses_nic;
    bool has_weights;
    bool has_scale;
    uint64_t tag;
    const float* local_weights_ptr;

    inline const float* local_weight_row(int64_t local_t) const {
        if (local_weights_ptr != nullptr)
            return local_weights_ptr + local_t * topk;
        return reinterpret_cast<const float*>(weights_rank_ptrs[rank]) + local_t * topk_storage_stride;
    }

    inline const scale_elem_t* local_scale_row(int64_t local_t) const {
        return reinterpret_cast<const scale_elem_t*>(scale_rank_ptrs[rank]) + local_t * scale_cols;
    }

    inline void stage_local_meta_rows(int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        if (has_weights) {
            float* stage_block = weights_buffer_ptr + static_cast<int64_t>(rank) * num_tokens_per_rank * topk_storage_stride;
            for (int64_t lt = 0; lt < token_cnt; ++lt) {
                const int64_t local_t = token_base + lt;
                const float* src = local_weight_row(local_t);
                float* dst = stage_block + local_t * topk_storage_stride;
                for (int32_t k = lid; k < topk; k += lsize)
                    dst[k] = src[k];
            }
        }
        if (has_scale) {
            scale_elem_t* stage_block = scale_buffer_ptr + static_cast<int64_t>(rank) * num_tokens_per_rank * scale_cols;
            for (int64_t lt = 0; lt < token_cnt; ++lt) {
                const int64_t local_t = token_base + lt;
                const scale_elem_t* src = local_scale_row(local_t);
                scale_elem_t* dst = stage_block + local_t * scale_cols;
                for (int32_t c = lid; c < scale_cols; c += lsize)
                    dst[c] = src[c];
            }
        }
    }

    inline void write_meta_outputs(int32_t block, int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        const int64_t block_token_base = static_cast<int64_t>(block) * num_tokens_per_rank;
        const float* weight_block = has_weights ? weights_buffer_ptr + block_token_base * topk_storage_stride : nullptr;
        const scale_elem_t* scale_block = has_scale ? scale_buffer_ptr + block_token_base * scale_cols : nullptr;

        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = block_token_base + local_t;
            const int64_t topk_base = gt * topk;

            if (weight_block != nullptr) {
                const float* src_w = weight_block + local_t * topk_storage_stride;
                for (int32_t k = lid; k < topk; k += lsize)
                    global_topk_weights_out[topk_base + k] = src_w[k];
            }

            if (scale_block != nullptr) {
                const scale_elem_t* src_s = scale_block + local_t * scale_cols;
                if (relay_scale_meta_16b<SCALE_BYTES>(
                        src_s, global_scale_out, permuted_scale_out, scatter_idx_ptr, gt, topk_base, topk, scale_cols, lid, lsize))
                    continue;

                if (global_scale_out != nullptr) {
                    scale_elem_t* dst_g = global_scale_out + gt * scale_cols;
                    for (int32_t c = lid; c < scale_cols; c += lsize)
                        dst_g[c] = src_s[c];
                }
                if (permuted_scale_out != nullptr) {
                    for (int32_t k = lid; k < topk; k += lsize) {
                        const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                        if (dst_row < 0)
                            continue;
                        scale_elem_t* dst = permuted_scale_out + static_cast<int64_t>(dst_row) * scale_cols;
                        for (int32_t c = 0; c < scale_cols; ++c)
                            dst[c] = src_s[c];
                    }
                }
            }
        }
    }

    const int32_t* scatter_idx_ptr;

    inline void permute_block_rows(
        const scalar_t* src_block, int32_t block, int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const bool vectorizable =
            ((reinterpret_cast<uintptr_t>(src_block) | reinterpret_cast<uintptr_t>(remap_ptr)) % (VEC_SIZE * sizeof(scalar_t)) == 0) &&
            (hidden % VEC_SIZE == 0);
        const int64_t block_token_base = static_cast<int64_t>(block) * num_tokens_per_rank;

        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = block_token_base + local_t;
            const int64_t topk_base = gt * topk;
            const scalar_t* src_row = src_block + local_t * hidden;
            if (vectorizable) {
                auto src_vec = reinterpret_cast<const vec_t*>(src_row);
                for (int64_t i = lid; i < hidden_vecs; i += lsize) {
                    const vec_t value = src_vec[i];
                    for (int32_t k = 0; k < topk; ++k) {
                        const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                        if (dst_row < 0)
                            continue;
                        auto* dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden);
                        dst_vec[i] = value;
                    }
                }
            } else {
                for (int64_t i = lid; i < hidden; i += lsize) {
                    const scalar_t value = src_row[i];
                    for (int32_t k = 0; k < topk; ++k) {
                        const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                        if (dst_row < 0)
                            continue;
                        remap_ptr[static_cast<int64_t>(dst_row) * hidden + i] = value;
                    }
                }
            }
        }
    }

    // Pin sub-group size explicitly: without it IGC is free to pick
    // SIMD8/SIMD16 for this gather-heavy kernel, which has been observed to
    // crash the IGC JIT translator at first kernel launch.
    void operator() [[sycl::reqd_sub_group_size(32)]] (sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const uint32_t qp = static_cast<uint32_t>(wg);

        const int64_t token_base = static_cast<int64_t>(wg) * tokens_per_wg;
        int64_t token_cnt = num_tokens_per_rank - token_base;
        if (token_cnt > tokens_per_wg)
            token_cnt = tokens_per_wg;
        if (token_cnt < 0)
            token_cnt = 0;

        const int64_t chunk = num_tokens_per_rank * hidden;
        const int64_t elem_base = token_base * hidden;
        const int64_t elem_count = token_cnt * hidden;
        uint64_t* my_pad = pad;

        if (world_size == 1) {
            copy_work_group(input_shard_ptr + elem_base, output_ptr + elem_base, elem_count, lid, lsize);
            stage_local_meta_rows(token_base, token_cnt, lid, lsize);
            item.barrier(sycl::access::fence_space::local_space);
            write_meta_outputs(rank, token_base, token_cnt, lid, lsize);
            permute_block_rows(input_shard_ptr, rank, token_base, token_cnt, lid, lsize);
            return;
        }

        for (int32_t step = 0; step < world_size; ++step) {
            const int32_t block = (rank - step + world_size) % world_size;
            const bool forward = step < world_size - 1;
            const int64_t block_offset = static_cast<int64_t>(block) * chunk + elem_base;
            const int64_t signal_slot = static_cast<int64_t>(step) * num_wg + wg;
            const scalar_t* src_block = nullptr;
            bool staged_local_meta = false;
            bool staged_local_token = false;

            if (step == 0) {
                src_block = input_shard_ptr;
                if (right_uses_nic && elem_count > 0) {
                    copy_work_group(input_shard_ptr + elem_base, buffer_ptr + block_offset, elem_count, lid, lsize);
                    staged_local_token = true;
                }
                if ((has_weights || has_scale) && token_cnt > 0) {
                    stage_local_meta_rows(token_base, token_cnt, lid, lsize);
                    staged_local_meta = true;
                }
            } else {
                if (left_uses_nic) {
                    ishmemx_signal_wait_until_work_group_qp(
                        my_pad + (static_cast<int64_t>(step - 1) * num_wg + wg), ISHMEM_CMP_GE, tag, right, item.get_group(), qp);
                } else if (lid == 0) {
                    wait_for_signal(my_pad + (static_cast<int64_t>(step - 1) * num_wg + wg), tag, false);
                }
                item.barrier(sycl::access::fence_space::local_space);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                src_block = buffer_ptr + static_cast<int64_t>(block) * chunk;
            }

            if ((staged_local_token || staged_local_meta) && right_uses_nic) {
                item.barrier(sycl::access::fence_space::local_space);
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            } else if (staged_local_meta) {
                item.barrier(sycl::access::fence_space::local_space);
            }

            if (forward) {
                if (right_uses_nic) {
                    if (elem_count > 0) {
                        ishmemx_putmem_nbi_work_group_qp(buffer_ptr + block_offset,
                                                         buffer_ptr + block_offset,
                                                         static_cast<size_t>(elem_count * sizeof(scalar_t)),
                                                         right,
                                                         item.get_group(),
                                                         qp);
                    }
                    if (has_weights && token_cnt > 0) {
                        const int64_t weight_offset =
                            (static_cast<int64_t>(block) * num_tokens_per_rank + token_base) * topk_storage_stride;
                        ishmemx_putmem_nbi_work_group_qp(weights_buffer_ptr + weight_offset,
                                                         weights_buffer_ptr + weight_offset,
                                                         static_cast<size_t>(token_cnt * topk_storage_stride * sizeof(float)),
                                                         right,
                                                         item.get_group(),
                                                         qp);
                    }
                    if (has_scale && token_cnt > 0) {
                        const int64_t scale_offset = (static_cast<int64_t>(block) * num_tokens_per_rank + token_base) * scale_cols;
                        ishmemx_putmem_nbi_work_group_qp(scale_buffer_ptr + scale_offset,
                                                         scale_buffer_ptr + scale_offset,
                                                         static_cast<size_t>(token_cnt * scale_cols * sizeof(scale_elem_t)),
                                                         right,
                                                         item.get_group(),
                                                         qp);
                    }
                    signal_nic(item, my_pad + signal_slot, tag_buf, tag, right, qp);
                } else {
                    if (elem_count > 0) {
                        copy_two_work_group(
                            src_block + elem_base, output_ptr + block_offset, right_buffer_direct + block_offset, elem_count, lid, lsize);
                    }
                    if (has_weights && token_cnt > 0) {
                        const int64_t weight_offset =
                            (static_cast<int64_t>(block) * num_tokens_per_rank + token_base) * topk_storage_stride;
                        copy_work_group(weights_buffer_ptr + weight_offset,
                                        right_weights_buffer_direct + weight_offset,
                                        token_cnt * topk_storage_stride,
                                        lid,
                                        lsize,
                                        true);
                    }
                    if (has_scale && token_cnt > 0) {
                        const int64_t scale_offset = (static_cast<int64_t>(block) * num_tokens_per_rank + token_base) * scale_cols;
                        copy_work_group(scale_buffer_ptr + scale_offset,
                                        right_scale_buffer_direct + scale_offset,
                                        token_cnt * scale_cols,
                                        lid,
                                        lsize,
                                        true);
                    }
                    signal_direct(item, right_pad_direct + signal_slot, tag);
                }
            }

            if (!forward && elem_count > 0) {
                copy_work_group(src_block + elem_base, output_ptr + block_offset, elem_count, lid, lsize);
            } else if (forward && right_uses_nic && elem_count > 0) {
                copy_work_group(src_block + elem_base, output_ptr + block_offset, elem_count, lid, lsize);
            }

            write_meta_outputs(block, token_base, token_cnt, lid, lsize);
            permute_block_rows(src_block, block, token_base, token_cnt, lid, lsize);
        }

        if (right_uses_nic) {
            ishmemx_quiet_work_group_qp(right, item.get_group(), qp);
        }
    }
};

}  // namespace

at::Tensor ring_allgather_ishmem_permute(const at::Tensor& input_shard,
                                         at::Tensor gather_output,
                                         at::Tensor remap_output,
                                         const at::Tensor& scatter_idx,
                                         int64_t rank,
                                         int64_t world_size,
                                         const std::vector<int64_t>& rdma_edges,
                                         const std::optional<at::Tensor>& weights_rank_ptrs,
                                         const std::optional<at::Tensor>& global_topk_weights,
                                         int64_t topk_storage_stride,
                                         const std::optional<at::Tensor>& scale_rank_ptrs,
                                         const std::optional<at::Tensor>& global_scale,
                                         const std::optional<at::Tensor>& permuted_scale,
                                         int64_t scale_cols,
                                         const std::optional<at::Tensor>& local_weights) {
    TORCH_CHECK(input_shard.is_xpu() && gather_output.is_xpu() && remap_output.is_xpu(),
                "ring_allgather_ishmem_permute: tensors must be XPU tensors");
    TORCH_CHECK(input_shard.dim() == 2 && input_shard.is_contiguous(),
                "ring_allgather_ishmem_permute: input_shard must be contiguous [tokens, hidden]");
    TORCH_CHECK(gather_output.dim() == 1 && gather_output.is_contiguous(),
                "ring_allgather_ishmem_permute: gather_output must be contiguous 1D");
    TORCH_CHECK(remap_output.dim() == 2 && remap_output.is_contiguous(),
                "ring_allgather_ishmem_permute: remap_output must be contiguous 2D");
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous(),
                "ring_allgather_ishmem_permute: scatter_idx must be contiguous int32[num_tokens, topk]");
    TORCH_CHECK(input_shard.scalar_type() == gather_output.scalar_type() && input_shard.scalar_type() == remap_output.scalar_type(),
                "ring_allgather_ishmem_permute: input/gather/remap must have same dtype");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_allgather_ishmem_permute: invalid rank");
    TORCH_CHECK(world_size > 0, "ring_allgather_ishmem_permute: world_size must be positive");
    const auto topology = validate_topology(rdma_edges, world_size, "ring_allgather_ishmem_permute");

    const int64_t num_tokens_per_rank = input_shard.size(0);
    const int64_t hidden = input_shard.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;
    TORCH_CHECK(gather_output.numel() == chunk * world_size,
                "ring_allgather_ishmem_permute: gather_output.numel() must equal input_shard.numel() * world_size");
    TORCH_CHECK(remap_output.size(1) == hidden, "ring_allgather_ishmem_permute: remap_output hidden must match input_shard");
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size,
                "ring_allgather_ishmem_permute: scatter_idx first dim must equal world_size * tokens");

    if (chunk == 0) {
        return remap_output;
    }

    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    const RingMetaPtrs meta = extract_ring_meta("ring_allgather_ishmem_permute",
                                                num_tokens_per_rank * world_size,
                                                topk,
                                                remap_output.size(0),
                                                world_size,
                                                weights_rank_ptrs,
                                                global_topk_weights,
                                                topk_storage_stride,
                                                scale_rank_ptrs,
                                                global_scale,
                                                permuted_scale,
                                                scale_cols);

    const float* local_weights_raw = nullptr;
    if (local_weights.has_value()) {
        TORCH_CHECK(local_weights->scalar_type() == at::kFloat && local_weights->is_contiguous() &&
                        local_weights->size(0) == num_tokens_per_rank && local_weights->size(1) == topk,
                    "ring_allgather_ishmem_permute: local_weights must be contiguous float[num_tokens_per_rank, topk]");
        TORCH_CHECK(meta.weights_rank_ptrs != nullptr, "ring_allgather_ishmem_permute: local_weights requires weights_rank_ptrs");
        local_weights_raw = local_weights->data_ptr<float>();
    }

    const int device_index = input_shard.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    const size_t token_bytes = static_cast<size_t>(chunk * world_size * input_shard.element_size());
    const size_t weights_offset = align_up(token_bytes, 16);
    const size_t weights_bytes = meta.global_topk_weights != nullptr
        ? static_cast<size_t>(num_tokens_per_rank * world_size) * static_cast<size_t>(meta.topk_storage_stride) * sizeof(float)
        : 0;
    const size_t scale_offset = align_up(weights_offset + weights_bytes, 16);
    const size_t scale_bytes = meta.has_scale ? static_cast<size_t>(num_tokens_per_rank * world_size) *
            static_cast<size_t>(meta.scale_cols) * static_cast<size_t>(meta.scale_elem_bytes)
                                              : 0;
    auto& allocation = runtime_state().allgather_permute;
    ensure_allocation(allocation, scale_offset + scale_bytes, world_size, queue);

    auto* base = static_cast<uint8_t*>(allocation.data);
    const int32_t right = static_cast<int32_t>((rank + 1) % world_size);
    const int32_t left = static_cast<int32_t>((rank - 1 + world_size) % world_size);
    const bool right_uses_nic = topology[static_cast<size_t>(rank)] != 0;
    const bool left_uses_nic = topology[static_cast<size_t>(left)] != 0;
    auto* right_base = static_cast<uint8_t*>(ishmem_ptr(base, right));
    auto* right_pad_direct = static_cast<uint64_t*>(ishmem_ptr(allocation.pad, right));

    const int32_t threads = threads_per_work_group();
    int32_t num_wg = 1;
    int64_t tokens_per_wg = num_tokens_per_rank;

    auto launch_typed = [&](auto* scalar_tag) {
        using scalar_t = std::remove_pointer_t<decltype(scalar_tag)>;
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        compute_launch_tokens_ishmem(num_tokens_per_rank, hidden, static_cast<int64_t>(sizeof(scalar_t)), threads, num_wg, tokens_per_wg);

        const uint64_t tag = next_tag(allocation);
        const int32_t scale_bytes_local = meta.has_scale ? meta.scale_elem_bytes : 4;
        auto launch = [&](auto scale_bytes_ic) {
            constexpr int SCALE_BYTES = decltype(scale_bytes_ic)::value;
            using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
            auto ring = queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(threads)),
                                                   sycl::range<1>(static_cast<size_t>(threads))),
                                 RingAllgatherISHMEMPermuteKernel<scalar_t, VEC_SIZE, SCALE_BYTES>{
                                     static_cast<const scalar_t*>(input_shard.data_ptr()),
                                     reinterpret_cast<scalar_t*>(base),
                                     static_cast<scalar_t*>(gather_output.data_ptr()),
                                     static_cast<scalar_t*>(remap_output.data_ptr()),
                                     allocation.pad,
                                     allocation.tag_buf,
                                     reinterpret_cast<scalar_t*>(right_base),
                                     right_pad_direct,
                                     meta.global_topk_weights != nullptr ? reinterpret_cast<float*>(base + weights_offset) : nullptr,
                                     meta.global_topk_weights != nullptr ? reinterpret_cast<float*>(right_base + weights_offset) : nullptr,
                                     meta.has_scale ? reinterpret_cast<scale_elem_t*>(base + scale_offset) : nullptr,
                                     meta.has_scale ? reinterpret_cast<scale_elem_t*>(right_base + scale_offset) : nullptr,
                                     meta.weights_rank_ptrs,
                                     meta.global_topk_weights,
                                     meta.topk_storage_stride,
                                     meta.scale_rank_ptrs,
                                     static_cast<scale_elem_t*>(meta.global_scale),
                                     static_cast<scale_elem_t*>(meta.permuted_scale),
                                     hidden,
                                     num_tokens_per_rank,
                                     tokens_per_wg,
                                     topk,
                                     meta.scale_cols,
                                     static_cast<int32_t>(rank),
                                     static_cast<int32_t>(world_size),
                                     right,
                                     num_wg,
                                     right_uses_nic,
                                     left_uses_nic,
                                     meta.global_topk_weights != nullptr,
                                     meta.has_scale,
                                     tag,
                                     local_weights_raw,
                                     scatter_idx.data_ptr<int32_t>()});
            });
            ring.wait_and_throw();
        };
        if (scale_bytes_local == 1) {
            launch(std::integral_constant<int, 1>{});
        } else {
            launch(std::integral_constant<int, 4>{});
        }
    };

    if (remap_output.scalar_type() == at::kFloat4_e2m1fn_x2) {
        AT_DISPATCH_SWITCH(remap_output.scalar_type(), "ring_allgather_ishmem_permute_fp4", AT_DISPATCH_CASE(at::kFloat4_e2m1fn_x2, [&]() {
                               launch_typed(static_cast<scalar_t*>(nullptr));
                           }));
    } else {
        AT_DISPATCH_NON_FP4_PERMUTE_DTYPES(
            remap_output.scalar_type(), "ring_allgather_ishmem_permute", [&]() { launch_typed(static_cast<scalar_t*>(nullptr)); });
    }

    return remap_output;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "ring_allgather_ishmem_permute(Tensor input_shard, Tensor(a!) gather_output, Tensor(b!) remap_output, "
        "Tensor scatter_idx, int rank, int world_size, int[] rdma_edges, "
        "Tensor? weights_rank_ptrs=None, Tensor(c!)? global_topk_weights=None, "
        "int topk_storage_stride=0, Tensor? scale_rank_ptrs=None, "
        "Tensor(d!)? global_scale=None, Tensor(e!)? permuted_scale=None, "
        "int scale_cols=0, Tensor? local_weights=None) -> Tensor(b!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("ring_allgather_ishmem_permute", TORCH_FN(deep_symm::ring_ishmem::ring_allgather_ishmem_permute));
}
