#include "dispatch.hpp"

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <limits>

#ifndef AT_DISPATCH_FLOAT_AND_BFLOAT16
#define AT_DISPATCH_FLOAT_AND_BFLOAT16(scalar_type, name, ...) \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

namespace deep_ep {
namespace mega_moe {

template <typename Kernel>
void submit_ep_dispatch_kernel(sycl::range<1> global_range, sycl::range<1> local_range, sycl::queue& queue, Kernel kernel) {
    queue.submit([&](sycl::handler& cgh) { cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), kernel); });
}

template <typename T, typename idx_out_t, typename weight_t>
struct EpDispatchRingScalarKernel {
    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    T* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int64_t num_tokens_per_rank;
    int64_t hidden_size;
    int64_t topk;
    int64_t topk_weight_stride;
    int64_t rank;
    int64_t world_size;
    int32_t base_experts;
    int32_t rem_experts;
    int32_t boundary;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        const int64_t total = world_size * num_tokens_per_rank * hidden_size;
        if (idx >= total)
            return;

        const int64_t h = idx % hidden_size;
        const int64_t pair_idx = idx / hidden_size;
        const int64_t step = pair_idx % world_size;
        const int64_t local_token_idx = pair_idx / world_size;
        const int64_t src_rank = (rank + step + 1) % world_size;
        const int64_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;

        const T* src = reinterpret_cast<const T*>(rank_ptrs[src_rank]);
        const T val = src[local_token_idx * hidden_size + h];

        for (int64_t k = 0; k < topk; ++k) {
            const int32_t expert = topk_idx_ptr[global_token_idx * topk + k];
            const int32_t owner = expert < boundary ? expert / (base_experts + 1) : rem_experts + (expert - boundary) / base_experts;
            if (owner != static_cast<int32_t>(rank))
                continue;

            const int64_t dst_row = static_cast<int64_t>(scatter_idx_ptr[global_token_idx * topk + k]);
            if (dst_row < 0 || dst_row >= remap_rows)
                continue;

            remap_ptr[dst_row * hidden_size + h] = val;

            const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
            const weight_t w = src_topk_weight[local_token_idx * topk_weight_stride + k];
            recv_topk_idx_ptr[dst_row * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
            recv_topk_weights_ptr[dst_row * recv_weight_cols + k] = w;
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE>
struct EpDispatchRingVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int32_t hidden_vecs;
    int32_t base_experts;
    int32_t rem_experts;
    int32_t boundary;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        const int32_t total = num_tokens_per_rank * world_size * hidden_vecs;
        if (idx >= total)
            return;

        const int32_t vec_h = idx % hidden_vecs;
        const int32_t pair_idx = idx / hidden_vecs;
        const int32_t step = pair_idx % world_size;
        const int32_t local_token_idx = pair_idx / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;
        const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
        const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

        bool has_owned = false;
        for (int32_t k = 0; k < topk; ++k) {
            const int32_t expert = topk_idx_ptr[topk_base + k];
            const int32_t owner = expert < boundary ? expert / (base_experts + 1) : rem_experts + (expert - boundary) / base_experts;
            if (owner == rank) {
                has_owned = true;
                break;
            }
        }
        if (!has_owned)
            return;

        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);
        auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
        vec_t v = src_vec[vec_h];

        for (int32_t k = 0; k < topk; ++k) {
            const int32_t expert = topk_idx_ptr[topk_base + k];
            const int32_t owner = expert < boundary ? expert / (base_experts + 1) : rem_experts + (expert - boundary) / base_experts;
            if (owner != rank)
                continue;

            const int32_t dst_row = scatter_idx_ptr[topk_base + k];
            if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                continue;

            auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
            dst_vec[vec_h] = v;

            if (vec_h == 0) {
                const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                const weight_t w = src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + k];
                recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
                recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + k] = w;
            }
        }
    }
};

template <typename idx_out_t, typename weight_t>
struct EpDispatchBuildOwnedKernel {
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    int32_t* owned_dst_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int64_t num_tokens;
    int64_t num_tokens_per_rank;
    int64_t topk;
    int64_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int32_t base_experts;
    int32_t rem_experts;
    int32_t boundary;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        const int64_t total = num_tokens * topk;
        if (idx >= total)
            return;

        const int64_t token = idx / topk;
        const int64_t k = idx - token * topk;
        const int32_t expert = topk_idx_ptr[idx];
        const int32_t owner = expert < boundary ? expert / (base_experts + 1) : rem_experts + (expert - boundary) / base_experts;

        int32_t dst = -1;
        if (owner == rank) {
            const int32_t candidate = scatter_idx_ptr[idx];
            if (candidate >= 0 && static_cast<int64_t>(candidate) < remap_rows) {
                dst = candidate;
                recv_topk_idx_ptr[static_cast<int64_t>(dst) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);

                const int64_t src_rank = token / num_tokens_per_rank;
                const int64_t local_token_idx = token - src_rank * num_tokens_per_rank;
                const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                recv_topk_weights_ptr[static_cast<int64_t>(dst) * recv_weight_cols + k] =
                    src_topk_weight[local_token_idx * topk_weight_stride + k];
            }
        }
        owned_dst_ptr[idx] = dst;
    }
};

template <typename T>
struct EpDispatchPreparedScalarKernel {
    const int64_t* rank_ptrs;
    const int32_t* owned_dst_ptr;
    T* remap_ptr;
    int64_t num_tokens_per_rank;
    int64_t hidden_size;
    int64_t topk;
    int64_t rank;
    int64_t world_size;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        const int64_t total = world_size * num_tokens_per_rank * hidden_size;
        if (idx >= total)
            return;

        const int64_t h = idx % hidden_size;
        const int64_t pair_idx = idx / hidden_size;
        const int64_t step = pair_idx % world_size;
        const int64_t local_token_idx = pair_idx / world_size;
        const int64_t src_rank = (rank + step + 1) % world_size;
        const int64_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
        const int64_t topk_base = global_token_idx * topk;

        int64_t first_k = -1;
        int32_t first_dst = -1;
        for (int64_t k = 0; k < topk; ++k) {
            const int32_t dst = owned_dst_ptr[topk_base + k];
            if (dst >= 0) {
                first_k = k;
                first_dst = dst;
                break;
            }
        }
        if (first_dst < 0)
            return;

        const T* src = reinterpret_cast<const T*>(rank_ptrs[src_rank]);
        const T val = src[local_token_idx * hidden_size + h];
        remap_ptr[static_cast<int64_t>(first_dst) * hidden_size + h] = val;

        for (int64_t k = first_k + 1; k < topk; ++k) {
            const int32_t dst = owned_dst_ptr[topk_base + k];
            if (dst >= 0) {
                remap_ptr[static_cast<int64_t>(dst) * hidden_size + h] = val;
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE, int CHUNKS_PER_ITEM, int TOKENS_PER_ITEM>
struct EpDispatchPreparedVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* owned_dst_ptr;
    scalar_t* remap_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t hidden_vecs;
    int32_t hidden_groups;
    int32_t token_groups;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        const int32_t total = token_groups * world_size * hidden_groups;
        if (idx >= total)
            return;

        const int32_t chunk_group = idx % hidden_groups;
        const int32_t pair_idx = idx / hidden_groups;
        const int32_t step = pair_idx % world_size;
        const int32_t token_group = pair_idx / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;

        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);

        for (int32_t token_i = 0; token_i < TOKENS_PER_ITEM; ++token_i) {
            const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
            if (local_token_idx >= num_tokens_per_rank)
                break;

            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

            int32_t first_k = -1;
            int32_t first_dst = -1;
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t dst = owned_dst_ptr[topk_base + k];
                if (dst >= 0) {
                    first_k = k;
                    first_dst = dst;
                    break;
                }
            }
            if (first_dst < 0)
                continue;

            auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
            auto first_dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(first_dst) * hidden_size);

            for (int32_t chunk_i = 0; chunk_i < CHUNKS_PER_ITEM; ++chunk_i) {
                const int32_t vec_h = chunk_group * CHUNKS_PER_ITEM + chunk_i;
                if (vec_h >= hidden_vecs)
                    break;

                vec_t v = src_vec[vec_h];
                first_dst_vec[vec_h] = v;

                for (int32_t k = first_k + 1; k < topk; ++k) {
                    const int32_t dst = owned_dst_ptr[topk_base + k];
                    if (dst >= 0) {
                        auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst) * hidden_size);
                        dst_vec[vec_h] = v;
                    }
                }
            }
        }
    }
};

template <typename T>
struct EpDispatchOnlyScalarKernel {
    const int64_t* rank_ptrs;
    T* remap_ptr;
    int64_t num_tokens_per_rank;
    int64_t hidden_size;
    int64_t rank;
    int64_t world_size;
    int64_t remap_rows;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t idx = static_cast<int64_t>(item.get_global_id(0));
        const int64_t total = world_size * num_tokens_per_rank * hidden_size;
        if (idx >= total)
            return;

        const int64_t h = idx % hidden_size;
        const int64_t pair_idx = idx / hidden_size;
        const int64_t step = pair_idx % world_size;
        const int64_t local_token_idx = pair_idx / world_size;
        const int64_t src_rank = (rank + step + 1) % world_size;
        const int64_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
        if (global_token_idx >= remap_rows)
            return;

        const T* src = reinterpret_cast<const T*>(rank_ptrs[src_rank]);
        remap_ptr[global_token_idx * hidden_size + h] = src[local_token_idx * hidden_size + h];
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE, int SG_SIZE>
struct EpDispatch256WgSubgroupVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int32_t hidden_vecs;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t wg_id = static_cast<int32_t>(item.get_group(0));
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int32_t sg_id = local_id / SG_SIZE;
        const int32_t lane = local_id - sg_id * SG_SIZE;
        const int32_t num_wgs = static_cast<int32_t>(item.get_group_range(0));
        const int32_t subgroups_per_wg = static_cast<int32_t>(item.get_local_range(0)) / SG_SIZE;
        const int32_t tokens_per_wg = (num_tokens + num_wgs - 1) / num_wgs;
        const int32_t token_begin = wg_id * tokens_per_wg;
        const int32_t token_end = sycl::min(token_begin + tokens_per_wg, num_tokens);

        for (int32_t logical_token = token_begin + sg_id; logical_token < token_end; logical_token += subgroups_per_wg) {
            const int32_t step = logical_token / num_tokens_per_rank;
            const int32_t local_token_idx = logical_token - step * num_tokens_per_rank;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;
            for (int32_t k = lane; k < topk; k += SG_SIZE) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                if (dst_row >= 0 && static_cast<int64_t>(dst_row) < remap_rows) {
                    const int32_t expert = topk_idx_ptr[topk_base + k];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + k] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + k];
                }
            }

            const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);
            auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
            for (int32_t vec_h = lane; vec_h < hidden_vecs; vec_h += SG_SIZE) {
                const vec_t v = src_vec[vec_h];
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                    if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                        continue;
                    auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
                    dst_vec[vec_h] = v;
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int SG_SIZE>
struct EpDispatch256WgSubgroupScalarKernel {
    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t wg_id = static_cast<int32_t>(item.get_group(0));
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int32_t sg_id = local_id / SG_SIZE;
        const int32_t lane = local_id - sg_id * SG_SIZE;
        const int32_t num_wgs = static_cast<int32_t>(item.get_group_range(0));
        const int32_t subgroups_per_wg = static_cast<int32_t>(item.get_local_range(0)) / SG_SIZE;
        const int32_t tokens_per_wg = (num_tokens + num_wgs - 1) / num_wgs;
        const int32_t token_begin = wg_id * tokens_per_wg;
        const int32_t token_end = sycl::min(token_begin + tokens_per_wg, num_tokens);

        for (int32_t logical_token = token_begin + sg_id; logical_token < token_end; logical_token += subgroups_per_wg) {
            const int32_t step = logical_token / num_tokens_per_rank;
            const int32_t local_token_idx = logical_token - step * num_tokens_per_rank;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;
            const scalar_t* src =
                reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]) + static_cast<int64_t>(local_token_idx) * hidden_size;

            for (int32_t k = lane; k < topk; k += SG_SIZE) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                if (dst_row >= 0 && static_cast<int64_t>(dst_row) < remap_rows) {
                    const int32_t expert = topk_idx_ptr[topk_base + k];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + k] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + k];
                }
            }

            for (int32_t h = lane; h < hidden_size; h += SG_SIZE) {
                const scalar_t v = src[h];
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                    if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                        continue;
                    remap_ptr[static_cast<int64_t>(dst_row) * hidden_size + h] = v;
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE>
struct EpDispatch256WgTokenSliceVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens;
    int32_t num_tokens_per_rank;
    int32_t tokens_per_wg;
    int32_t hidden_size;
    int32_t hidden_vecs;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        auto sg = item.get_sub_group();
        const int32_t sg_lid = static_cast<int32_t>(sg.get_local_linear_id());
        const int32_t token_begin = wg * tokens_per_wg;
        const int32_t token_end = sycl::min(token_begin + tokens_per_wg, num_tokens);

        for (int32_t logical_token = token_begin; logical_token < token_end; ++logical_token) {
            const int32_t step = logical_token / num_tokens_per_rank;
            const int32_t local_token_idx = logical_token - step * num_tokens_per_rank;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

            if (lid < topk) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + lid];
                if (dst_row >= 0 && static_cast<int64_t>(dst_row) < remap_rows) {
                    const int32_t expert = topk_idx_ptr[topk_base + lid];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + lid] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + lid] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + lid];
                }
            }

            const scalar_t* src =
                reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]) + static_cast<int64_t>(local_token_idx) * hidden_size;
            auto src_vec = reinterpret_cast<const vec_t*>(src);
            for (int32_t i = lid; i < hidden_vecs; i += lsize) {
                const vec_t v = src_vec[i];
                for (int32_t k = 0; k < topk; ++k) {
                    int32_t dst_row = -1;
                    if (sg_lid == 0) {
                        dst_row = scatter_idx_ptr[topk_base + k];
                    }
                    dst_row = sycl::group_broadcast(sg, dst_row, 0);
                    if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                        continue;
                    auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
                    dst_vec[i] = v;
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t>
struct EpDispatch256WgTokenSliceScalarKernel {
    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens;
    int32_t num_tokens_per_rank;
    int32_t tokens_per_wg;
    int32_t hidden_size;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        auto sg = item.get_sub_group();
        const int32_t sg_lid = static_cast<int32_t>(sg.get_local_linear_id());
        const int32_t token_begin = wg * tokens_per_wg;
        const int32_t token_end = sycl::min(token_begin + tokens_per_wg, num_tokens);

        for (int32_t logical_token = token_begin; logical_token < token_end; ++logical_token) {
            const int32_t step = logical_token / num_tokens_per_rank;
            const int32_t local_token_idx = logical_token - step * num_tokens_per_rank;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

            if (lid < topk) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + lid];
                if (dst_row >= 0 && static_cast<int64_t>(dst_row) < remap_rows) {
                    const int32_t expert = topk_idx_ptr[topk_base + lid];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + lid] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + lid] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + lid];
                }
            }

            const scalar_t* src =
                reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]) + static_cast<int64_t>(local_token_idx) * hidden_size;
            for (int32_t i = lid; i < hidden_size; i += lsize) {
                const scalar_t v = src[i];
                for (int32_t k = 0; k < topk; ++k) {
                    int32_t dst_row = -1;
                    if (sg_lid == 0) {
                        dst_row = scatter_idx_ptr[topk_base + k];
                    }
                    dst_row = sycl::group_broadcast(sg, dst_row, 0);
                    if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                        continue;
                    remap_ptr[static_cast<int64_t>(dst_row) * hidden_size + i] = v;
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE>
struct EpDispatch256WgTokenBatchVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens;
    int32_t num_tokens_per_rank;
    int32_t tokens_per_wg;
    int32_t hidden_size;
    int32_t hidden_vecs;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int32_t token_begin = wg * tokens_per_wg;
        const int32_t token_end = sycl::min(token_begin + tokens_per_wg, num_tokens);
        const int32_t tokens_per_iter = sycl::max(1, lsize / hidden_vecs);

        for (int32_t batch = token_begin; batch < token_end; batch += tokens_per_iter) {
            int32_t logical_token;
            int32_t vec_h;
            int32_t vec_stride;
            if (hidden_vecs <= lsize) {
                const int32_t token_i = lid / hidden_vecs;
                if (token_i >= tokens_per_iter)
                    continue;
                logical_token = batch + token_i;
                vec_h = lid - token_i * hidden_vecs;
                vec_stride = hidden_vecs;
            } else {
                logical_token = batch;
                vec_h = lid;
                vec_stride = lsize;
            }
            if (logical_token >= token_end)
                continue;

            const int32_t step = logical_token / num_tokens_per_rank;
            const int32_t local_token_idx = logical_token - step * num_tokens_per_rank;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

            if (vec_h < topk) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + vec_h];
                if (dst_row >= 0 && static_cast<int64_t>(dst_row) < remap_rows) {
                    const int32_t expert = topk_idx_ptr[topk_base + vec_h];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + vec_h] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + vec_h] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + vec_h];
                }
            }

            const scalar_t* src =
                reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]) + static_cast<int64_t>(local_token_idx) * hidden_size;
            auto src_vec = reinterpret_cast<const vec_t*>(src);
            for (int32_t i = vec_h; i < hidden_vecs; i += vec_stride) {
                const vec_t v = src_vec[i];
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                    if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                        continue;
                    auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
                    dst_vec[i] = v;
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE, int TOKENS_PER_ITEM>
struct EpDispatch256WgGroupedVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t hidden_vecs;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int32_t token_groups;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        const int32_t total = world_size * token_groups * hidden_vecs;
        if (idx >= total)
            return;

        const int32_t vec_h = idx % hidden_vecs;
        const int32_t pair_idx = idx / hidden_vecs;
        const int32_t step = pair_idx % world_size;
        const int32_t token_group = pair_idx / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;
        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);

        for (int32_t token_i = 0; token_i < TOKENS_PER_ITEM; ++token_i) {
            const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
            if (local_token_idx >= num_tokens_per_rank)
                break;

            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;
            auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
            const vec_t v = src_vec[vec_h];

            for (int32_t k = 0; k < topk; ++k) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                if (dst_row < 0 || static_cast<int64_t>(dst_row) >= remap_rows)
                    continue;
                auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
                dst_vec[vec_h] = v;

                if (vec_h == 0) {
                    const int32_t expert = topk_idx_ptr[topk_base + k];
                    const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                    recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
                    recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + k] =
                        src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + k];
                }
            }
        }
    }
};

template <typename scalar_t, typename idx_out_t, typename weight_t, int VEC_SIZE, int TOKENS_PER_ITEM>
struct EpDispatch256WgGroupedSlmVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    const int32_t* topk_idx_ptr;
    const int64_t* topk_weight_rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    idx_out_t* recv_topk_idx_ptr;
    weight_t* recv_topk_weights_ptr;
    sycl::local_accessor<int32_t, 1> dst_cache;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t hidden_vecs;
    int32_t topk;
    int32_t topk_weight_stride;
    int32_t rank;
    int32_t world_size;
    int32_t token_groups;
    int32_t total_pairs;
    int32_t pairs_per_wg;
    int64_t remap_rows;
    int64_t recv_idx_cols;
    int64_t recv_weight_cols;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int32_t cache_elems = pairs_per_wg * TOKENS_PER_ITEM * topk;

        for (int32_t i = lid; i < cache_elems; i += lsize) {
            const int32_t pair_slot = i / (TOKENS_PER_ITEM * topk);
            const int32_t token_k = i - pair_slot * TOKENS_PER_ITEM * topk;
            const int32_t token_i = token_k / topk;
            const int32_t k = token_k - token_i * topk;
            const int32_t pair_idx = wg * pairs_per_wg + pair_slot;

            int32_t dst_row = -1;
            if (pair_idx < total_pairs) {
                const int32_t step = pair_idx % world_size;
                const int32_t token_group = pair_idx / world_size;
                const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
                if (local_token_idx < num_tokens_per_rank) {
                    const int32_t src_rank = (rank + step + 1) % world_size;
                    const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
                    const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;
                    const int32_t candidate = scatter_idx_ptr[topk_base + k];
                    if (candidate >= 0 && static_cast<int64_t>(candidate) < remap_rows) {
                        dst_row = candidate;
                        const int32_t expert = topk_idx_ptr[topk_base + k];
                        const weight_t* src_topk_weight = reinterpret_cast<const weight_t*>(topk_weight_rank_ptrs[src_rank]);
                        recv_topk_idx_ptr[static_cast<int64_t>(dst_row) * recv_idx_cols + k] = static_cast<idx_out_t>(expert);
                        recv_topk_weights_ptr[static_cast<int64_t>(dst_row) * recv_weight_cols + k] =
                            src_topk_weight[static_cast<int64_t>(local_token_idx) * topk_weight_stride + k];
                    }
                }
            }
            dst_cache[i] = dst_row;
        }

        item.barrier(sycl::access::fence_space::local_space);

        const int32_t active_vecs = pairs_per_wg * hidden_vecs;
        for (int32_t linear = lid; linear < active_vecs; linear += lsize) {
            const int32_t pair_slot = linear / hidden_vecs;
            const int32_t vec_h = linear - pair_slot * hidden_vecs;
            const int32_t pair_idx = wg * pairs_per_wg + pair_slot;
            if (pair_idx >= total_pairs)
                continue;

            const int32_t step = pair_idx % world_size;
            const int32_t token_group = pair_idx / world_size;
            const int32_t src_rank = (rank + step + 1) % world_size;
            const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);

            for (int32_t token_i = 0; token_i < TOKENS_PER_ITEM; ++token_i) {
                const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
                if (local_token_idx >= num_tokens_per_rank)
                    break;

                auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
                const vec_t v = src_vec[vec_h];
                const int32_t dst_base = (pair_slot * TOKENS_PER_ITEM + token_i) * topk;
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = dst_cache[dst_base + k];
                    if (dst_row < 0)
                        continue;
                    auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size);
                    dst_vec[vec_h] = v;
                }
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE, int CHUNKS_PER_ITEM, int TOKENS_PER_ITEM>
struct EpDispatchOnlyVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    scalar_t* remap_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t rank;
    int32_t world_size;
    int32_t hidden_vecs;
    int32_t hidden_groups;
    int32_t token_groups;
    int64_t remap_rows;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        const int32_t total = token_groups * world_size * hidden_groups;
        if (idx >= total)
            return;

        const int32_t chunk_group = idx % hidden_groups;
        const int32_t pair_idx = idx / hidden_groups;
        const int32_t step = pair_idx % world_size;
        const int32_t token_group = pair_idx / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;

        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);

        for (int32_t token_i = 0; token_i < TOKENS_PER_ITEM; ++token_i) {
            const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
            if (local_token_idx >= num_tokens_per_rank)
                break;

            const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;
            if (static_cast<int64_t>(global_token_idx) >= remap_rows)
                continue;

            auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
            auto dst_vec = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(global_token_idx) * hidden_size);

            for (int32_t chunk_i = 0; chunk_i < CHUNKS_PER_ITEM; ++chunk_i) {
                const int32_t vec_h = chunk_group * CHUNKS_PER_ITEM + chunk_i;
                if (vec_h >= hidden_vecs)
                    break;
                dst_vec[vec_h] = src_vec[vec_h];
            }
        }
    }
};

// FP8 tokens (e4m3, 16 per vec) plus packed UE8M0 scales (int32 [T, H / 128]).
// Scale byte kb of row r goes to remap_sf[sf_index[r].offset + kb * sf_index[r].pitch],
// the MN-major A-scale surface consumed by the W4A8 grouped GEMM.
template <int TOKENS_PER_ITEM>
struct EpDispatchFp8PreparedKernel {
    using vec_t = sycl::vec<uint32_t, 4>;

    const int64_t* rank_ptrs;
    const int64_t* rank_sf_ptrs;
    const int32_t* owned_dst_ptr;
    const int32_t* sf_index_ptr;
    uint8_t* remap_ptr;
    uint8_t* remap_sf_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t x_vecs;
    int32_t sf_words;
    int32_t token_groups;

    void operator()(sycl::nd_item<1> item) const {
        const int32_t chunks = x_vecs + sf_words;
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= token_groups * world_size * chunks)
            return;

        const int32_t chunk = idx % chunks;
        const int32_t pair_idx = idx / chunks;
        const int32_t step = pair_idx % world_size;
        const int32_t token_group = pair_idx / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(rank_ptrs[src_rank]);
        const uint32_t* src_sf = reinterpret_cast<const uint32_t*>(rank_sf_ptrs[src_rank]);

        for (int32_t token_i = 0; token_i < TOKENS_PER_ITEM; ++token_i) {
            const int32_t local_token_idx = token_group * TOKENS_PER_ITEM + token_i;
            if (local_token_idx >= num_tokens_per_rank)
                break;
            const int64_t topk_base = static_cast<int64_t>(src_rank * num_tokens_per_rank + local_token_idx) * topk;

            bool owned = false;
            for (int32_t k = 0; k < topk; ++k)
                owned |= owned_dst_ptr[topk_base + k] >= 0;
            if (!owned)
                continue;

            if (chunk < x_vecs) {
                const vec_t v = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size)[chunk];
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst = owned_dst_ptr[topk_base + k];
                    if (dst >= 0) {
                        reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst) * hidden_size)[chunk] = v;
                    }
                }
            } else {
                const int32_t word = chunk - x_vecs;
                const uint32_t packed = src_sf[static_cast<int64_t>(local_token_idx) * sf_words + word];
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst = owned_dst_ptr[topk_base + k];
                    if (dst < 0)
                        continue;
                    const int64_t offset = sf_index_ptr[2 * static_cast<int64_t>(dst)];
                    const int64_t pitch = sf_index_ptr[2 * static_cast<int64_t>(dst) + 1];
#pragma unroll
                    for (int32_t b = 0; b < 4; ++b) {
                        remap_sf_ptr[offset + (4 * word + b) * pitch] = static_cast<uint8_t>(packed >> (8 * b));
                    }
                }
            }
        }
    }
};

torch::Tensor ep_dispatch(const torch::Tensor& rank_buffers_ptr,
                          const torch::Tensor& topk_idx,
                          const torch::Tensor& topk_weight_rank_buffers_ptr,
                          const torch::Tensor& scatter_idx,
                          torch::Tensor remap_hidden_states,
                          torch::Tensor recv_topk_idx,
                          torch::Tensor recv_topk_weights,
                          int64_t topk_weight_stride,
                          int64_t num_experts,
                          int64_t rank,
                          int64_t world_size) {
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ep_dispatch: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ep_dispatch: rank_buffers_ptr must be int64");
    TORCH_CHECK(topk_idx.dim() == 2, "ep_dispatch: topk_idx must be 2D");
    TORCH_CHECK(topk_idx.scalar_type() == at::kInt, "ep_dispatch: topk_idx must be int32");
    TORCH_CHECK(topk_weight_rank_buffers_ptr.dim() == 1 && topk_weight_rank_buffers_ptr.size(0) == world_size,
                "ep_dispatch: topk_weight_rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(topk_weight_rank_buffers_ptr.scalar_type() == at::kLong, "ep_dispatch: topk_weight_rank_buffers_ptr must be int64");
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.sizes() == topk_idx.sizes(),
                "ep_dispatch: scatter_idx must be 2D with same shape as topk_idx");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "ep_dispatch: scatter_idx must be int32");
    TORCH_CHECK(remap_hidden_states.dim() == 2 && remap_hidden_states.is_contiguous(),
                "ep_dispatch: remap_hidden_states must be contiguous 2D");
    TORCH_CHECK(recv_topk_idx.dim() == 2 && recv_topk_idx.is_contiguous(), "ep_dispatch: recv_topk_idx must be contiguous 2D");
    TORCH_CHECK(recv_topk_weights.dim() == 2 && recv_topk_weights.is_contiguous(), "ep_dispatch: recv_topk_weights must be contiguous 2D");
    TORCH_CHECK(recv_topk_weights.scalar_type() == at::kFloat || recv_topk_weights.scalar_type() == at::kHalf ||
                    recv_topk_weights.scalar_type() == at::kBFloat16,
                "ep_dispatch: recv_topk_weights must be float/half/bfloat16");
    TORCH_CHECK(recv_topk_idx.scalar_type() == at::kInt || recv_topk_idx.scalar_type() == at::kLong,
                "ep_dispatch: recv_topk_idx must be int32 or int64");

    const int64_t num_tokens = topk_idx.size(0);
    const int64_t topk = topk_idx.size(1);
    const int64_t hidden_size = remap_hidden_states.size(1);
    TORCH_CHECK(topk_weight_stride >= topk, "ep_dispatch: topk_weight_stride must be >= topk");
    TORCH_CHECK(recv_topk_idx.size(1) == topk, "ep_dispatch: recv_topk_idx second dim must equal topk");
    TORCH_CHECK(recv_topk_weights.size(1) == topk, "ep_dispatch: recv_topk_weights second dim must equal topk");
    TORCH_CHECK(recv_topk_weights.size(0) == recv_topk_idx.size(0), "ep_dispatch: recv_topk_weights and recv_topk_idx must have same rows");
    TORCH_CHECK(num_tokens % world_size == 0, "ep_dispatch: num_tokens must be divisible by world_size");
    TORCH_CHECK(remap_hidden_states.size(0) == num_tokens * topk, "ep_dispatch: remap_hidden_states first dim mismatch");
    TORCH_CHECK(recv_topk_idx.size(0) == remap_hidden_states.size(0),
                "ep_dispatch: recv_topk_idx rows must equal remap_hidden_states rows");
    TORCH_CHECK(recv_topk_weights.size(0) == remap_hidden_states.size(0),
                "ep_dispatch: recv_topk_weights rows must equal remap_hidden_states rows");

    if (num_tokens * topk * hidden_size == 0)
        return remap_hidden_states;

    const int64_t num_tokens_per_rank = num_tokens / world_size;
    const int32_t base_experts = static_cast<int32_t>(num_experts / world_size);
    const int32_t rem_experts = static_cast<int32_t>(num_experts % world_size);
    const int32_t boundary = rem_experts * (base_experts + 1);
    constexpr int VEC_SIZE = 8;
    constexpr int CHUNKS_PER_ITEM = 1;
    constexpr int TOKENS_PER_ITEM = 8;
    constexpr int64_t threads = 512;

    c10::Device device(c10::DeviceType::XPU, remap_hidden_states.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int64_t recv_idx_cols = recv_topk_idx.size(1);
    const int64_t recv_weight_cols = recv_topk_weights.size(1);
    const int64_t remap_rows = remap_hidden_states.size(0);
    auto owned_dst = torch::empty_like(scatter_idx);

    AT_DISPATCH_FLOAT_AND_BFLOAT16(remap_hidden_states.scalar_type(), "ep_dispatch", [&]() {
        using remap_t = scalar_t;
        AT_DISPATCH_SWITCH(
            recv_topk_idx.scalar_type(),
            "ep_dispatch_recv_idx",
            AT_DISPATCH_CASE(
                at::kInt,
                [&]() {
                    using idx_out_t = int32_t;
                    AT_DISPATCH_FLOATING_TYPES_AND2(
                        at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_recv_weight", [&]() {
                            using weight_t = scalar_t;
                            const int64_t metadata_total = num_tokens * topk;
                            const int64_t metadata_blocks = (metadata_total + threads - 1) / threads;
                            auto build_kfn =
                                EpDispatchBuildOwnedKernel<idx_out_t, weight_t>{topk_idx.data_ptr<int32_t>(),
                                                                                topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                                                                scatter_idx.data_ptr<int32_t>(),
                                                                                owned_dst.data_ptr<int32_t>(),
                                                                                recv_topk_idx.data_ptr<idx_out_t>(),
                                                                                recv_topk_weights.data_ptr<weight_t>(),
                                                                                num_tokens,
                                                                                num_tokens_per_rank,
                                                                                topk,
                                                                                topk_weight_stride,
                                                                                static_cast<int32_t>(rank),
                                                                                static_cast<int32_t>(world_size),
                                                                                base_experts,
                                                                                rem_experts,
                                                                                boundary,
                                                                                remap_rows,
                                                                                recv_idx_cols,
                                                                                recv_weight_cols};
                            submit_ep_dispatch_kernel(sycl::range<1>(metadata_blocks * threads), sycl::range<1>(threads), queue, build_kfn);
                            if (hidden_size % VEC_SIZE == 0) {
                                const int64_t hidden_vecs = hidden_size / VEC_SIZE;
                                const int64_t hidden_groups = (hidden_vecs + CHUNKS_PER_ITEM - 1) / CHUNKS_PER_ITEM;
                                const int64_t token_groups = (num_tokens_per_rank + TOKENS_PER_ITEM - 1) / TOKENS_PER_ITEM;
                                const int64_t total = world_size * token_groups * hidden_groups;
                                const int64_t blocks = (total + threads - 1) / threads;
                                auto kfn = EpDispatchPreparedVecKernel<remap_t, VEC_SIZE, CHUNKS_PER_ITEM, TOKENS_PER_ITEM>{
                                    rank_buffers_ptr.data_ptr<int64_t>(),
                                    owned_dst.data_ptr<int32_t>(),
                                    remap_hidden_states.data_ptr<remap_t>(),
                                    static_cast<int32_t>(num_tokens_per_rank),
                                    static_cast<int32_t>(hidden_size),
                                    static_cast<int32_t>(topk),
                                    static_cast<int32_t>(rank),
                                    static_cast<int32_t>(world_size),
                                    static_cast<int32_t>(hidden_vecs),
                                    static_cast<int32_t>(hidden_groups),
                                    static_cast<int32_t>(token_groups)};
                                submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                            } else {
                                const int64_t total = world_size * num_tokens_per_rank * hidden_size;
                                const int64_t blocks = (total + threads - 1) / threads;
                                auto kfn = EpDispatchPreparedScalarKernel<remap_t>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                                                   owned_dst.data_ptr<int32_t>(),
                                                                                   remap_hidden_states.data_ptr<remap_t>(),
                                                                                   num_tokens_per_rank,
                                                                                   hidden_size,
                                                                                   topk,
                                                                                   rank,
                                                                                   world_size};
                                submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                            }
                        });
                });
            AT_DISPATCH_CASE(at::kLong, [&]() {
                using idx_out_t = int64_t;
                AT_DISPATCH_FLOATING_TYPES_AND2(
                    at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_recv_weight", [&]() {
                        using weight_t = scalar_t;
                        const int64_t metadata_total = num_tokens * topk;
                        const int64_t metadata_blocks = (metadata_total + threads - 1) / threads;
                        auto build_kfn = EpDispatchBuildOwnedKernel<idx_out_t, weight_t>{topk_idx.data_ptr<int32_t>(),
                                                                                         topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                                                                         scatter_idx.data_ptr<int32_t>(),
                                                                                         owned_dst.data_ptr<int32_t>(),
                                                                                         recv_topk_idx.data_ptr<idx_out_t>(),
                                                                                         recv_topk_weights.data_ptr<weight_t>(),
                                                                                         num_tokens,
                                                                                         num_tokens_per_rank,
                                                                                         topk,
                                                                                         topk_weight_stride,
                                                                                         static_cast<int32_t>(rank),
                                                                                         static_cast<int32_t>(world_size),
                                                                                         base_experts,
                                                                                         rem_experts,
                                                                                         boundary,
                                                                                         remap_rows,
                                                                                         recv_idx_cols,
                                                                                         recv_weight_cols};
                        submit_ep_dispatch_kernel(sycl::range<1>(metadata_blocks * threads), sycl::range<1>(threads), queue, build_kfn);
                        if (hidden_size % VEC_SIZE == 0) {
                            const int64_t hidden_vecs = hidden_size / VEC_SIZE;
                            const int64_t hidden_groups = (hidden_vecs + CHUNKS_PER_ITEM - 1) / CHUNKS_PER_ITEM;
                            const int64_t token_groups = (num_tokens_per_rank + TOKENS_PER_ITEM - 1) / TOKENS_PER_ITEM;
                            const int64_t total = world_size * token_groups * hidden_groups;
                            const int64_t blocks = (total + threads - 1) / threads;
                            auto kfn = EpDispatchPreparedVecKernel<remap_t, VEC_SIZE, CHUNKS_PER_ITEM, TOKENS_PER_ITEM>{
                                rank_buffers_ptr.data_ptr<int64_t>(),
                                owned_dst.data_ptr<int32_t>(),
                                remap_hidden_states.data_ptr<remap_t>(),
                                static_cast<int32_t>(num_tokens_per_rank),
                                static_cast<int32_t>(hidden_size),
                                static_cast<int32_t>(topk),
                                static_cast<int32_t>(rank),
                                static_cast<int32_t>(world_size),
                                static_cast<int32_t>(hidden_vecs),
                                static_cast<int32_t>(hidden_groups),
                                static_cast<int32_t>(token_groups)};
                            submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                        } else {
                            const int64_t total = world_size * num_tokens_per_rank * hidden_size;
                            const int64_t blocks = (total + threads - 1) / threads;
                            auto kfn = EpDispatchPreparedScalarKernel<remap_t>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                                               owned_dst.data_ptr<int32_t>(),
                                                                               remap_hidden_states.data_ptr<remap_t>(),
                                                                               num_tokens_per_rank,
                                                                               hidden_size,
                                                                               topk,
                                                                               rank,
                                                                               world_size};
                            submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                        }
                    });
            }));
    });

    return remap_hidden_states;
}

torch::Tensor ep_dispatch_fp8(const torch::Tensor& rank_buffers_ptr,
                              const torch::Tensor& rank_sf_buffers_ptr,
                              const torch::Tensor& topk_idx,
                              const torch::Tensor& topk_weight_rank_buffers_ptr,
                              const torch::Tensor& scatter_idx,
                              torch::Tensor remap_hidden_states,
                              torch::Tensor remap_sf,
                              const torch::Tensor& sf_index,
                              torch::Tensor recv_topk_idx,
                              torch::Tensor recv_topk_weights,
                              int64_t topk_weight_stride,
                              int64_t num_experts,
                              int64_t rank,
                              int64_t world_size) {
    for (const auto* ptrs : {&rank_buffers_ptr, &rank_sf_buffers_ptr, &topk_weight_rank_buffers_ptr}) {
        TORCH_CHECK(ptrs->dim() == 1 && ptrs->size(0) == world_size && ptrs->scalar_type() == at::kLong,
                    "ep_dispatch_fp8: rank pointer tensors must be int64 [world_size]");
    }
    TORCH_CHECK(topk_idx.dim() == 2 && topk_idx.scalar_type() == at::kInt && topk_idx.is_contiguous(),
                "ep_dispatch_fp8: topk_idx must be contiguous int32 2D");
    TORCH_CHECK(scatter_idx.sizes() == topk_idx.sizes() && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous(),
                "ep_dispatch_fp8: scatter_idx must be contiguous int32 with topk_idx's shape");
    TORCH_CHECK(remap_hidden_states.dim() == 2 && remap_hidden_states.is_contiguous() &&
                    (remap_hidden_states.scalar_type() == at::kFloat8_e4m3fn || remap_hidden_states.scalar_type() == at::kByte),
                "ep_dispatch_fp8: remap_hidden_states must be contiguous float8_e4m3fn/uint8 2D");
    TORCH_CHECK(remap_sf.scalar_type() == at::kByte && remap_sf.is_contiguous(), "ep_dispatch_fp8: remap_sf must be contiguous uint8");
    TORCH_CHECK(sf_index.dim() == 2 && sf_index.size(1) == 2 && sf_index.scalar_type() == at::kInt && sf_index.is_contiguous(),
                "ep_dispatch_fp8: sf_index must be contiguous int32 [rows, 2]");
    TORCH_CHECK(recv_topk_idx.dim() == 2 && recv_topk_idx.is_contiguous() &&
                    (recv_topk_idx.scalar_type() == at::kInt || recv_topk_idx.scalar_type() == at::kLong),
                "ep_dispatch_fp8: recv_topk_idx must be contiguous int32/int64 2D");
    TORCH_CHECK(recv_topk_weights.dim() == 2 && recv_topk_weights.is_contiguous() &&
                    (recv_topk_weights.scalar_type() == at::kFloat || recv_topk_weights.scalar_type() == at::kHalf ||
                     recv_topk_weights.scalar_type() == at::kBFloat16),
                "ep_dispatch_fp8: recv_topk_weights must be contiguous float/half/bfloat16 2D");

    const int64_t num_tokens = topk_idx.size(0);
    const int64_t topk = topk_idx.size(1);
    const int64_t hidden_size = remap_hidden_states.size(1);
    const int64_t remap_rows = remap_hidden_states.size(0);
    TORCH_CHECK(hidden_size % 128 == 0, "ep_dispatch_fp8: hidden must be divisible by 128");
    TORCH_CHECK(topk_weight_stride >= topk, "ep_dispatch_fp8: topk_weight_stride must be >= topk");
    TORCH_CHECK(num_tokens % world_size == 0, "ep_dispatch_fp8: num_tokens must be divisible by world_size");
    TORCH_CHECK(sf_index.size(0) == remap_rows, "ep_dispatch_fp8: sf_index rows must equal remap rows");
    TORCH_CHECK(recv_topk_idx.size(0) == remap_rows && recv_topk_idx.size(1) == topk && recv_topk_weights.sizes() == recv_topk_idx.sizes(),
                "ep_dispatch_fp8: recv_topk_idx/weights must be [remap rows, topk]");
    TORCH_CHECK(num_tokens * world_size * (hidden_size / 16 + hidden_size / 128) < std::numeric_limits<int32_t>::max(),
                "ep_dispatch_fp8: problem too large for 32-bit indexing");

    if (num_tokens * topk == 0 || remap_rows == 0)
        return remap_hidden_states;

    const int64_t num_tokens_per_rank = num_tokens / world_size;
    const int32_t base_experts = static_cast<int32_t>(num_experts / world_size);
    const int32_t rem_experts = static_cast<int32_t>(num_experts % world_size);
    const int32_t boundary = rem_experts * (base_experts + 1);
    constexpr int TOKENS_PER_ITEM = 8;
    constexpr int64_t threads = 512;

    c10::Device device(c10::DeviceType::XPU, remap_hidden_states.device().index());
    c10::DeviceGuard guard(device);
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    auto owned_dst = torch::empty_like(scatter_idx);

    AT_DISPATCH_SWITCH(
        recv_topk_idx.scalar_type(), "ep_dispatch_fp8_recv_idx", AT_DISPATCH_CASE(at::kInt, [&]() {
            using idx_out_t = int32_t;
            AT_DISPATCH_FLOATING_TYPES_AND2(
                at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_fp8_recv_weight", [&]() {
                    auto kfn = EpDispatchBuildOwnedKernel<idx_out_t, scalar_t>{topk_idx.data_ptr<int32_t>(),
                                                                               topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                                                               scatter_idx.data_ptr<int32_t>(),
                                                                               owned_dst.data_ptr<int32_t>(),
                                                                               recv_topk_idx.data_ptr<idx_out_t>(),
                                                                               recv_topk_weights.data_ptr<scalar_t>(),
                                                                               num_tokens,
                                                                               num_tokens_per_rank,
                                                                               topk,
                                                                               topk_weight_stride,
                                                                               static_cast<int32_t>(rank),
                                                                               static_cast<int32_t>(world_size),
                                                                               base_experts,
                                                                               rem_experts,
                                                                               boundary,
                                                                               remap_rows,
                                                                               topk,
                                                                               topk};
                    const int64_t blocks = (num_tokens * topk + threads - 1) / threads;
                    submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                });
        }) AT_DISPATCH_CASE(at::kLong, [&]() {
            using idx_out_t = int64_t;
            AT_DISPATCH_FLOATING_TYPES_AND2(
                at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_fp8_recv_weight", [&]() {
                    auto kfn = EpDispatchBuildOwnedKernel<idx_out_t, scalar_t>{topk_idx.data_ptr<int32_t>(),
                                                                               topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                                                               scatter_idx.data_ptr<int32_t>(),
                                                                               owned_dst.data_ptr<int32_t>(),
                                                                               recv_topk_idx.data_ptr<idx_out_t>(),
                                                                               recv_topk_weights.data_ptr<scalar_t>(),
                                                                               num_tokens,
                                                                               num_tokens_per_rank,
                                                                               topk,
                                                                               topk_weight_stride,
                                                                               static_cast<int32_t>(rank),
                                                                               static_cast<int32_t>(world_size),
                                                                               base_experts,
                                                                               rem_experts,
                                                                               boundary,
                                                                               remap_rows,
                                                                               topk,
                                                                               topk};
                    const int64_t blocks = (num_tokens * topk + threads - 1) / threads;
                    submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
                });
        }));

    const int32_t x_vecs = static_cast<int32_t>(hidden_size / 16);
    const int32_t sf_words = static_cast<int32_t>(hidden_size / 128);
    const int32_t token_groups = static_cast<int32_t>((num_tokens_per_rank + TOKENS_PER_ITEM - 1) / TOKENS_PER_ITEM);
    auto kfn = EpDispatchFp8PreparedKernel<TOKENS_PER_ITEM>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                            rank_sf_buffers_ptr.data_ptr<int64_t>(),
                                                            owned_dst.data_ptr<int32_t>(),
                                                            sf_index.data_ptr<int32_t>(),
                                                            static_cast<uint8_t*>(remap_hidden_states.data_ptr()),
                                                            remap_sf.data_ptr<uint8_t>(),
                                                            static_cast<int32_t>(num_tokens_per_rank),
                                                            static_cast<int32_t>(hidden_size),
                                                            static_cast<int32_t>(topk),
                                                            static_cast<int32_t>(rank),
                                                            static_cast<int32_t>(world_size),
                                                            x_vecs,
                                                            sf_words,
                                                            token_groups};
    const int64_t total = static_cast<int64_t>(token_groups) * world_size * (x_vecs + sf_words);
    const int64_t blocks = (total + threads - 1) / threads;
    submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
    return remap_hidden_states;
}

torch::Tensor ep_dispatch_256wg_subgroup(const torch::Tensor& rank_buffers_ptr,
                                         const torch::Tensor& topk_idx,
                                         const torch::Tensor& topk_weight_rank_buffers_ptr,
                                         const torch::Tensor& scatter_idx,
                                         torch::Tensor remap_hidden_states,
                                         torch::Tensor recv_topk_idx,
                                         torch::Tensor recv_topk_weights,
                                         int64_t topk_weight_stride,
                                         int64_t num_experts,
                                         int64_t rank,
                                         int64_t world_size) {
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ep_dispatch_256wg_subgroup: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ep_dispatch_256wg_subgroup: rank_buffers_ptr must be int64");
    TORCH_CHECK(topk_idx.dim() == 2, "ep_dispatch_256wg_subgroup: topk_idx must be 2D");
    TORCH_CHECK(topk_idx.scalar_type() == at::kInt, "ep_dispatch_256wg_subgroup: topk_idx must be int32");
    TORCH_CHECK(topk_weight_rank_buffers_ptr.dim() == 1 && topk_weight_rank_buffers_ptr.size(0) == world_size,
                "ep_dispatch_256wg_subgroup: topk_weight_rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(topk_weight_rank_buffers_ptr.scalar_type() == at::kLong,
                "ep_dispatch_256wg_subgroup: topk_weight_rank_buffers_ptr must be int64");
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.sizes() == topk_idx.sizes(),
                "ep_dispatch_256wg_subgroup: scatter_idx must be 2D with same shape as topk_idx");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "ep_dispatch_256wg_subgroup: scatter_idx must be int32");
    TORCH_CHECK(remap_hidden_states.dim() == 2 && remap_hidden_states.is_contiguous(),
                "ep_dispatch_256wg_subgroup: remap_hidden_states must be contiguous 2D");
    TORCH_CHECK(recv_topk_idx.dim() == 2 && recv_topk_idx.is_contiguous(),
                "ep_dispatch_256wg_subgroup: recv_topk_idx must be contiguous 2D");
    TORCH_CHECK(recv_topk_weights.dim() == 2 && recv_topk_weights.is_contiguous(),
                "ep_dispatch_256wg_subgroup: recv_topk_weights must be contiguous 2D");
    TORCH_CHECK(recv_topk_weights.scalar_type() == at::kFloat || recv_topk_weights.scalar_type() == at::kHalf ||
                    recv_topk_weights.scalar_type() == at::kBFloat16,
                "ep_dispatch_256wg_subgroup: recv_topk_weights must be float/half/bfloat16");
    TORCH_CHECK(recv_topk_idx.scalar_type() == at::kInt || recv_topk_idx.scalar_type() == at::kLong,
                "ep_dispatch_256wg_subgroup: recv_topk_idx must be int32 or int64");

    const int64_t num_tokens = topk_idx.size(0);
    const int64_t topk = topk_idx.size(1);
    const int64_t hidden_size = remap_hidden_states.size(1);
    TORCH_CHECK(topk_weight_stride >= topk, "ep_dispatch_256wg_subgroup: topk_weight_stride must be >= topk");
    TORCH_CHECK(recv_topk_idx.size(1) == topk, "ep_dispatch_256wg_subgroup: recv_topk_idx second dim must equal topk");
    TORCH_CHECK(recv_topk_weights.size(1) == topk, "ep_dispatch_256wg_subgroup: recv_topk_weights second dim must equal topk");
    TORCH_CHECK(recv_topk_weights.size(0) == recv_topk_idx.size(0),
                "ep_dispatch_256wg_subgroup: recv_topk_weights and recv_topk_idx must have same rows");
    TORCH_CHECK(num_tokens % world_size == 0, "ep_dispatch_256wg_subgroup: num_tokens must be divisible by world_size");
    TORCH_CHECK(remap_hidden_states.size(0) == num_tokens * topk, "ep_dispatch_256wg_subgroup: remap_hidden_states first dim mismatch");
    TORCH_CHECK(recv_topk_idx.size(0) == remap_hidden_states.size(0),
                "ep_dispatch_256wg_subgroup: recv_topk_idx rows must equal remap_hidden_states rows");
    TORCH_CHECK(recv_topk_weights.size(0) == remap_hidden_states.size(0),
                "ep_dispatch_256wg_subgroup: recv_topk_weights rows must equal remap_hidden_states rows");

    if (num_tokens * topk * hidden_size == 0)
        return remap_hidden_states;

    const int64_t num_tokens_per_rank = num_tokens / world_size;
    constexpr int VEC_SIZE = 8;
    constexpr int SG_SIZE = 32;
    constexpr int64_t num_wgs = 256;
    constexpr int64_t threads = 1024;

    c10::Device device(c10::DeviceType::XPU, remap_hidden_states.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int64_t recv_idx_cols = recv_topk_idx.size(1);
    const int64_t recv_weight_cols = recv_topk_weights.size(1);
    const int64_t remap_rows = remap_hidden_states.size(0);

    AT_DISPATCH_FLOAT_AND_BFLOAT16(remap_hidden_states.scalar_type(), "ep_dispatch_256wg_subgroup", [&]() {
        using remap_t = scalar_t;
        AT_DISPATCH_SWITCH(
            recv_topk_idx.scalar_type(),
            "ep_dispatch_256wg_subgroup_recv_idx",
            AT_DISPATCH_CASE(
                at::kInt,
                [&]() {
                    using idx_out_t = int32_t;
                    AT_DISPATCH_FLOATING_TYPES_AND2(
                        at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_256wg_subgroup_recv_weight", [&]() {
                            using weight_t = scalar_t;
                            if (hidden_size % VEC_SIZE == 0) {
                                const int64_t hidden_vecs = hidden_size / VEC_SIZE;
                                auto kfn = EpDispatch256WgSubgroupVecKernel<remap_t, idx_out_t, weight_t, VEC_SIZE, SG_SIZE>{
                                    rank_buffers_ptr.data_ptr<int64_t>(),
                                    topk_idx.data_ptr<int32_t>(),
                                    topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                    scatter_idx.data_ptr<int32_t>(),
                                    remap_hidden_states.data_ptr<remap_t>(),
                                    recv_topk_idx.data_ptr<idx_out_t>(),
                                    recv_topk_weights.data_ptr<weight_t>(),
                                    static_cast<int32_t>(num_tokens),
                                    static_cast<int32_t>(num_tokens_per_rank),
                                    static_cast<int32_t>(hidden_size),
                                    static_cast<int32_t>(topk),
                                    static_cast<int32_t>(topk_weight_stride),
                                    static_cast<int32_t>(rank),
                                    static_cast<int32_t>(world_size),
                                    static_cast<int32_t>(hidden_vecs),
                                    remap_rows,
                                    recv_idx_cols,
                                    recv_weight_cols};
                                submit_ep_dispatch_kernel(sycl::range<1>(num_wgs * threads), sycl::range<1>(threads), queue, kfn);
                            } else {
                                auto kfn = EpDispatch256WgSubgroupScalarKernel<remap_t, idx_out_t, weight_t, SG_SIZE>{
                                    rank_buffers_ptr.data_ptr<int64_t>(),
                                    topk_idx.data_ptr<int32_t>(),
                                    topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                    scatter_idx.data_ptr<int32_t>(),
                                    remap_hidden_states.data_ptr<remap_t>(),
                                    recv_topk_idx.data_ptr<idx_out_t>(),
                                    recv_topk_weights.data_ptr<weight_t>(),
                                    static_cast<int32_t>(num_tokens),
                                    static_cast<int32_t>(num_tokens_per_rank),
                                    static_cast<int32_t>(hidden_size),
                                    static_cast<int32_t>(topk),
                                    static_cast<int32_t>(topk_weight_stride),
                                    static_cast<int32_t>(rank),
                                    static_cast<int32_t>(world_size),
                                    remap_rows,
                                    recv_idx_cols,
                                    recv_weight_cols};
                                submit_ep_dispatch_kernel(sycl::range<1>(num_wgs * threads), sycl::range<1>(threads), queue, kfn);
                            }
                        });
                });
            AT_DISPATCH_CASE(at::kLong, [&]() {
                using idx_out_t = int64_t;
                AT_DISPATCH_FLOATING_TYPES_AND2(
                    at::kHalf, at::kBFloat16, recv_topk_weights.scalar_type(), "ep_dispatch_256wg_subgroup_recv_weight", [&]() {
                        using weight_t = scalar_t;
                        if (hidden_size % VEC_SIZE == 0) {
                            const int64_t hidden_vecs = hidden_size / VEC_SIZE;
                            auto kfn = EpDispatch256WgSubgroupVecKernel<remap_t, idx_out_t, weight_t, VEC_SIZE, SG_SIZE>{
                                rank_buffers_ptr.data_ptr<int64_t>(),
                                topk_idx.data_ptr<int32_t>(),
                                topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                scatter_idx.data_ptr<int32_t>(),
                                remap_hidden_states.data_ptr<remap_t>(),
                                recv_topk_idx.data_ptr<idx_out_t>(),
                                recv_topk_weights.data_ptr<weight_t>(),
                                static_cast<int32_t>(num_tokens),
                                static_cast<int32_t>(num_tokens_per_rank),
                                static_cast<int32_t>(hidden_size),
                                static_cast<int32_t>(topk),
                                static_cast<int32_t>(topk_weight_stride),
                                static_cast<int32_t>(rank),
                                static_cast<int32_t>(world_size),
                                static_cast<int32_t>(hidden_vecs),
                                remap_rows,
                                recv_idx_cols,
                                recv_weight_cols};
                            submit_ep_dispatch_kernel(sycl::range<1>(num_wgs * threads), sycl::range<1>(threads), queue, kfn);
                        } else {
                            auto kfn = EpDispatch256WgSubgroupScalarKernel<remap_t, idx_out_t, weight_t, SG_SIZE>{
                                rank_buffers_ptr.data_ptr<int64_t>(),
                                topk_idx.data_ptr<int32_t>(),
                                topk_weight_rank_buffers_ptr.data_ptr<int64_t>(),
                                scatter_idx.data_ptr<int32_t>(),
                                remap_hidden_states.data_ptr<remap_t>(),
                                recv_topk_idx.data_ptr<idx_out_t>(),
                                recv_topk_weights.data_ptr<weight_t>(),
                                static_cast<int32_t>(num_tokens),
                                static_cast<int32_t>(num_tokens_per_rank),
                                static_cast<int32_t>(hidden_size),
                                static_cast<int32_t>(topk),
                                static_cast<int32_t>(topk_weight_stride),
                                static_cast<int32_t>(rank),
                                static_cast<int32_t>(world_size),
                                remap_rows,
                                recv_idx_cols,
                                recv_weight_cols};
                            submit_ep_dispatch_kernel(sycl::range<1>(num_wgs * threads), sycl::range<1>(threads), queue, kfn);
                        }
                    });
            }));
    });

    return remap_hidden_states;
}

torch::Tensor ep_dispatch_only(const torch::Tensor& rank_buffers_ptr, torch::Tensor remap_hidden_states, int64_t rank, int64_t world_size) {
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ep_dispatch_only: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ep_dispatch_only: rank_buffers_ptr must be int64");
    TORCH_CHECK(remap_hidden_states.dim() == 2 && remap_hidden_states.is_contiguous(),
                "ep_dispatch_only: remap_hidden_states must be contiguous 2D");

    const int64_t num_tokens = remap_hidden_states.size(0);
    const int64_t hidden_size = remap_hidden_states.size(1);
    TORCH_CHECK(num_tokens % world_size == 0, "ep_dispatch_only: num_tokens must be divisible by world_size");

    if (num_tokens * hidden_size == 0)
        return remap_hidden_states;

    const int64_t num_tokens_per_rank = num_tokens / world_size;
    constexpr int VEC_SIZE = 16;
    constexpr int CHUNKS_PER_ITEM = 1;
    constexpr int TOKENS_PER_ITEM = 8;
    constexpr int64_t threads = 1024;

    c10::Device device(c10::DeviceType::XPU, remap_hidden_states.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int64_t remap_rows = remap_hidden_states.size(0);

    AT_DISPATCH_FLOAT_AND_BFLOAT16(remap_hidden_states.scalar_type(), "ep_dispatch_only", [&]() {
        using remap_t = scalar_t;
        if (hidden_size % VEC_SIZE == 0) {
            const int64_t hidden_vecs = hidden_size / VEC_SIZE;
            const int64_t hidden_groups = (hidden_vecs + CHUNKS_PER_ITEM - 1) / CHUNKS_PER_ITEM;
            const int64_t token_groups = (num_tokens_per_rank + TOKENS_PER_ITEM - 1) / TOKENS_PER_ITEM;
            const int64_t total = world_size * token_groups * hidden_groups;
            const int64_t blocks = (total + threads - 1) / threads;
            auto kfn =
                EpDispatchOnlyVecKernel<remap_t, VEC_SIZE, CHUNKS_PER_ITEM, TOKENS_PER_ITEM>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                                                             remap_hidden_states.data_ptr<remap_t>(),
                                                                                             static_cast<int32_t>(num_tokens_per_rank),
                                                                                             static_cast<int32_t>(hidden_size),
                                                                                             static_cast<int32_t>(rank),
                                                                                             static_cast<int32_t>(world_size),
                                                                                             static_cast<int32_t>(hidden_vecs),
                                                                                             static_cast<int32_t>(hidden_groups),
                                                                                             static_cast<int32_t>(token_groups),
                                                                                             remap_rows};
            submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
        } else {
            const int64_t total = world_size * num_tokens_per_rank * hidden_size;
            const int64_t blocks = (total + threads - 1) / threads;
            auto kfn = EpDispatchOnlyScalarKernel<remap_t>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                           remap_hidden_states.data_ptr<remap_t>(),
                                                           num_tokens_per_rank,
                                                           hidden_size,
                                                           rank,
                                                           world_size,
                                                           remap_rows};
            submit_ep_dispatch_kernel(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
        }
    });

    return remap_hidden_states;
}

}  // namespace mega_moe
}  // namespace deep_ep
