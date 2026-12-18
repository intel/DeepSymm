#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include <algorithm>
#include <climits>

#ifndef AT_DISPATCH_FLOAT_AND_BFLOAT16
#define AT_DISPATCH_FLOAT_AND_BFLOAT16(scalar_type, name, ...) \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

// allgather + permute moves hidden vectors by pure byte copies (no arithmetic),
// so it is dtype-agnostic and additionally supports FP16, the two 1-byte FP8
// formats (e4m3fn / e5m2), packed FP4 (e2m1fn_x2), MXFP4 scale (e8m0fnu), and int8 (kChar).
#ifndef AT_DISPATCH_PERMUTE_DTYPES
#define AT_DISPATCH_PERMUTE_DTYPES(scalar_type, name, ...)                                                                        \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__);                                                                 \
                       AT_DISPATCH_CASE(at::kFloat8_e4m3fn, __VA_ARGS__);                                                         \
                       AT_DISPATCH_CASE(at::kFloat8_e5m2, __VA_ARGS__);                                                           \
                       AT_DISPATCH_CASE(at::kFloat8_e8m0fnu, __VA_ARGS__);                                                        \
                       AT_DISPATCH_CASE(at::kFloat4_e2m1fn_x2, __VA_ARGS__);                                                      \
                       AT_DISPATCH_CASE(at::kChar, __VA_ARGS__))
#endif

// Scalar fallback kernel for non-aligned hidden_size.
// Uses scatter_idx to write each (token, k) to its expert-sorted position.
template <typename T>
struct LocalPermuteCopyScalarKernel {
    const T* src_ptr;
    T* dst_ptr;
    const int32_t* scatter_idx_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t remote_token_offset;

    LocalPermuteCopyScalarKernel(const T* src_ptr_,
                                 T* dst_ptr_,
                                 const int32_t* scatter_idx_ptr_,
                                 int32_t num_tokens_per_rank_,
                                 int32_t hidden_size_,
                                 int32_t topk_,
                                 int32_t remote_token_offset_)
        : src_ptr(src_ptr_),
          dst_ptr(dst_ptr_),
          scatter_idx_ptr(scatter_idx_ptr_),
          num_tokens_per_rank(num_tokens_per_rank_),
          hidden_size(hidden_size_),
          topk(topk_),
          remote_token_offset(remote_token_offset_) {}

    void operator()(sycl::nd_item<1> item) const {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        const int32_t total = num_tokens_per_rank * hidden_size;
        if (idx >= total)
            return;

        const int32_t h = idx % hidden_size;
        const int32_t local_token_idx = idx / hidden_size;
        const int32_t global_token_idx = remote_token_offset + local_token_idx;
        const T val = src_ptr[local_token_idx * hidden_size + h];
        const int32_t scatter_base = global_token_idx * topk;
        for (int32_t k = 0; k < topk; ++k) {
            int32_t dst_row = scatter_idx_ptr[scatter_base + k];
            if (dst_row < 0)
                continue;
            dst_ptr[dst_row * hidden_size + h] = val;
        }
    }
};

// Group-per-route kernel, ported from applications.ai.gpu.vllm-xpu-kernels'
// torch.ops._moe_C.remap_hidden_states (its RemapHiddenStates kernel class).
//
// Unlike LocalPermuteCopyVecKernel (one thread handles one hidden-vector slice
// and loops over all topk destinations), this kernel assigns one *workgroup*
// per single (token, k) route: group_id = local_token_idx * topk + k. The
// whole group cooperatively copies that token's entire hidden row to its
// single destination using subgroup-collective group_load/group_store with a
// 128-bit (4xuint32) aligned access pattern, which compiles down to more
// efficient block-load/store instructions than a per-thread vector load. Since
// neighbouring groups (same local_token_idx, different k) re-read the same
// source row, those reads are served from L2 with high hit rate.
//
// Only used when hidden_size is a multiple of (16 / sizeof(scalar_t)) --
// the scalar fallback kernel above still handles unaligned hidden sizes.
template <typename scalar_t>
struct LocalPermuteCopyGroupKernel {
    static constexpr int WARP_SIZE = 32;
    static constexpr int GroupWorkItem = 256;
    static constexpr int CopyWords = 4;  // 4x uint32 = 16 bytes per lane
    static constexpr int VEC = CopyWords * sizeof(uint32_t) / sizeof(scalar_t);

    const scalar_t* src_ptr;  // windowed source: [num_tokens_per_rank, hidden_size]
    scalar_t* dst_ptr;        // full destination buffer, indexed by scatter_idx
    const int32_t* scatter_idx_ptr;
    int32_t hidden_size;
    int32_t topk;
    int32_t remote_token_offset;

    static inline int32_t pick_local_num(int32_t hidden_size) {
        int32_t local_num = GroupWorkItem;
        if (local_num * VEC > hidden_size) {
            local_num = std::max(WARP_SIZE, ((hidden_size + VEC * WARP_SIZE - 1) / (VEC * WARP_SIZE)) * WARP_SIZE);
        }
        return local_num;
    }

    void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_range = static_cast<int32_t>(item.get_local_range(0));
        const int32_t group_id = static_cast<int32_t>(item.get_group(0));
        auto subgroup = item.get_sub_group();

        const int32_t local_token_idx = group_id / topk;
        const int32_t k = group_id % topk;
        const int32_t global_token_idx = remote_token_offset + local_token_idx;
        const int32_t dst_row = scatter_idx_ptr[global_token_idx * topk + k];
        if (dst_row < 0)
            return;

        const int32_t copy_stride = local_range * VEC;
        const int32_t loop_count = (hidden_size + copy_stride - 1) / copy_stride;
        const scalar_t* src_row = src_ptr + static_cast<int64_t>(local_token_idx) * hidden_size;
        scalar_t* dst_row_ptr = dst_ptr + static_cast<int64_t>(dst_row) * hidden_size;

        for (int32_t l = 0; l < loop_count; ++l) {
            const int32_t subgroup_start = l * copy_stride + (local_id / WARP_SIZE) * WARP_SIZE * VEC;
            if (subgroup_start + WARP_SIZE * VEC <= hidden_size) {
                using CopyVector = sycl::vec<uint32_t, CopyWords>;
                namespace syclex = sycl::ext::oneapi::experimental;
                constexpr auto properties = syclex::properties{syclex::contiguous_memory, syclex::alignment<sizeof(CopyVector)>};
                CopyVector values;
                const auto* source = reinterpret_cast<const uint32_t*>(src_row + subgroup_start);
                auto* destination = reinterpret_cast<uint32_t*>(dst_row_ptr + subgroup_start);
                syclex::group_load(subgroup, source, values, properties);
                syclex::group_store(subgroup, values, destination, properties);
                continue;
            }
            // Tail: fewer than WARP_SIZE*VEC elements remain in this loop
            // iteration; fall back to a plain per-lane vector load/store.
            using load_type = sycl::vec<scalar_t, VEC>;
            const int32_t offset = subgroup_start + (local_id % WARP_SIZE) * VEC;
            if (offset >= hidden_size)
                continue;
            load_type data = *reinterpret_cast<const load_type*>(src_row + offset);
            *reinterpret_cast<load_type*>(dst_row_ptr + offset) = data;
        }
    }
};

at::Tensor local_permute_copy_(const at::Tensor& src_hidden,
                               const at::Tensor& scatter_idx,
                               int64_t remote_token_offset,
                               at::Tensor remap_hidden_states) {
    TORCH_CHECK(src_hidden.dim() == 2, "local_permute_copy_: src_hidden must be 2D");
    TORCH_CHECK(scatter_idx.dim() == 2, "local_permute_copy_: scatter_idx must be 2D [num_tokens, topk]");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "local_permute_copy_: scatter_idx must be int32");
    TORCH_CHECK(scatter_idx.is_contiguous(), "local_permute_copy_: scatter_idx must be contiguous");
    TORCH_CHECK(src_hidden.scalar_type() == remap_hidden_states.scalar_type(), "local_permute_copy_: src and remap dtype must match");
    TORCH_CHECK(src_hidden.is_contiguous(), "local_permute_copy_: src_hidden must be contiguous");
    TORCH_CHECK(remap_hidden_states.is_contiguous(), "local_permute_copy_: remap_hidden_states must be contiguous");

    const int64_t num_tokens_per_rank = src_hidden.size(0);
    const int64_t hidden_size = src_hidden.size(1);
    const int64_t num_tokens = scatter_idx.size(0);
    const int64_t topk = scatter_idx.size(1);

    TORCH_CHECK(remote_token_offset >= 0, "local_permute_copy_: remote_token_offset must be >= 0");
    TORCH_CHECK(remote_token_offset + num_tokens_per_rank <= num_tokens, "local_permute_copy_: remote token range out of bounds");
    TORCH_CHECK(remap_hidden_states.size(1) == hidden_size, "local_permute_copy_: remap_hidden_states hidden size mismatch");

    if (num_tokens_per_rank == 0) {
        return remap_hidden_states;
    }

    // Runtime int32 overflow guard
    TORCH_CHECK(remap_hidden_states.size(0) * hidden_size <= INT32_MAX, "local_permute_copy_: total output elements exceed int32 range");

    c10::Device device(c10::DeviceType::XPU, src_hidden.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    constexpr int64_t threads = 128;

    AT_DISPATCH_PERMUTE_DTYPES(src_hidden.scalar_type(), "local_permute_copy_", [&]() {
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        const int32_t n = static_cast<int32_t>(num_tokens_per_rank);
        const int32_t h = static_cast<int32_t>(hidden_size);
        const int32_t tk = static_cast<int32_t>(topk);
        const int32_t off = static_cast<int32_t>(remote_token_offset);

        if (hidden_size % VEC_SIZE == 0) {
            // One workgroup per (token, k) route; see LocalPermuteCopyGroupKernel.
            using GroupKernel = LocalPermuteCopyGroupKernel<scalar_t>;
            const int32_t local_num = GroupKernel::pick_local_num(h);
            const int64_t num_groups = static_cast<int64_t>(n) * tk;
            auto kfn = GroupKernel{static_cast<const scalar_t*>(src_hidden.data_ptr()),
                                   static_cast<scalar_t*>(remap_hidden_states.data_ptr()),
                                   scatter_idx.data_ptr<int32_t>(),
                                   h,
                                   tk,
                                   off};
            sycl_kernel_submit(sycl::range<1>(num_groups * local_num), sycl::range<1>(local_num), queue, kfn);
        } else {
            // Scalar fallback for non-aligned hidden_size.
            const int64_t total = static_cast<int64_t>(n) * h;
            const int64_t blocks = (total + threads - 1) / threads;
            auto kfn = LocalPermuteCopyScalarKernel<scalar_t>(static_cast<const scalar_t*>(src_hidden.data_ptr()),
                                                              static_cast<scalar_t*>(remap_hidden_states.data_ptr()),
                                                              scatter_idx.data_ptr<int32_t>(),
                                                              n,
                                                              h,
                                                              tk,
                                                              off);
            sycl_kernel_submit(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
        }
    });

    return remap_hidden_states;
}

// ---------------------------------------------------------------------------
// Fused allgather+permute kernel: single kernel reads from all ranks'
// symmetric memory via rank_buffers_ptr and writes ALL (token, k) positions.
//
// Same ring-ordered decomposition as EpDispatch, but without ownership
// filtering — every token contributes to all topk destinations.
//
// Decomposition: idx → (local_token_idx, step, vec_h)
//   vec_h = idx % hidden_vecs           (innermost: coalesced access)
//   step = (idx / hidden_vecs) % world_size  (interleaved: overlap reads)
//   local_token_idx = idx / (hidden_vecs * world_size)
//   src_rank = (rank + step + 1) % world_size
// ---------------------------------------------------------------------------

// Scalar fallback for non-aligned hidden_size.
template <typename T, int SCALE_BYTES = 4>
struct AllgatherPermuteRingScalarKernel {
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
    static_assert(SCALE_BYTES == 1 || SCALE_BYTES == 4, "SCALE_BYTES must be 1 or 4");

    const int64_t* rank_ptrs;
    const int32_t* scatter_idx_ptr;
    T* remap_ptr;
    int64_t num_tokens_per_rank;
    int64_t hidden_size;
    int64_t topk;
    int64_t rank;
    int64_t world_size;
    const int64_t* weights_rank_ptrs;
    float* global_topk_weights_out;
    int64_t topk_storage_stride;
    const int64_t* scale_rank_ptrs;
    scale_elem_t* global_scale_out;
    scale_elem_t* permuted_scale_out;
    int64_t scale_cols;
    bool has_scale;

    inline void gather_token_meta(int64_t gt, int64_t local_t, int64_t src_rank) const {
        const int64_t topk_base = gt * topk;
        const float* src_w = reinterpret_cast<const float*>(weights_rank_ptrs[src_rank]);
        for (int64_t k = 0; k < topk; ++k) {
            global_topk_weights_out[topk_base + k] = src_w[local_t * topk_storage_stride + k];
        }
        if (has_scale) {
            const scale_elem_t* srow = reinterpret_cast<const scale_elem_t*>(scale_rank_ptrs[src_rank]) + local_t * scale_cols;
            if (global_scale_out != nullptr) {
                scale_elem_t* grow = global_scale_out + gt * scale_cols;
                for (int64_t c = 0; c < scale_cols; ++c)
                    grow[c] = srow[c];
            }
            for (int64_t k = 0; k < topk; ++k) {
                const int32_t dst = scatter_idx_ptr[topk_base + k];
                if (dst < 0)
                    continue;
                scale_elem_t* prow = permuted_scale_out + static_cast<int64_t>(dst) * scale_cols;
                for (int64_t c = 0; c < scale_cols; ++c)
                    prow[c] = srow[c];
            }
        }
    }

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
            const int32_t dst_row = scatter_idx_ptr[global_token_idx * topk + k];
            if (dst_row < 0)
                continue;
            remap_ptr[static_cast<int64_t>(dst_row) * hidden_size + h] = val;
        }

        if (h == 0)
            gather_token_meta(global_token_idx, local_token_idx, src_rank);
    }
};

// Group-per-(token, ring-step) kernel, ported from applications.ai.gpu.vllm-xpu-kernels'
// torch.ops._moe_C.remap_hidden_states copy strategy (see LocalPermuteCopyGroupKernel
// above for the non-distributed counterpart). Each *workgroup* handles one
// (local_token_idx, step) pair -- i.e. one incoming token from one source
// rank in the ring -- and cooperatively reads its whole hidden row once via
// subgroup-collective group_load, then fans that row out to all of its valid
// topk destinations via group_store. This keeps the "read once, write topk
// times" structure of the original per-thread kernel (good for read
// bandwidth) while upgrading the actual memory access pattern to 128-bit
// subgroup block load/store, and assigns a whole workgroup's worth of
// parallelism to a single token instead of splitting it across unrelated
// grid blocks of interleaved (token, vec) slices.
template <typename scalar_t, int SCALE_BYTES = 4>
struct AllgatherPermuteGroupKernel {
    static constexpr int WARP_SIZE = 32;
    static constexpr int GroupWorkItem = 256;
    static constexpr int CopyWords = 4;  // 4x uint32 = 16 bytes per lane
    static constexpr int VEC = CopyWords * sizeof(uint32_t) / sizeof(scalar_t);
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
    static_assert(SCALE_BYTES == 1 || SCALE_BYTES == 4, "SCALE_BYTES must be 1 or 4");

    const int64_t* rank_ptrs;
    const int32_t* scatter_idx_ptr;
    scalar_t* remap_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    const int64_t* weights_rank_ptrs;
    float* global_topk_weights_out;
    int32_t topk_storage_stride;
    const int64_t* scale_rank_ptrs;
    scale_elem_t* global_scale_out;
    scale_elem_t* permuted_scale_out;
    int32_t scale_cols;
    bool has_scale;

    static inline int32_t pick_local_num(int32_t hidden_size) {
        int32_t local_num = GroupWorkItem;
        if (local_num * VEC > hidden_size) {
            local_num = std::max(WARP_SIZE, ((hidden_size + VEC * WARP_SIZE - 1) / (VEC * WARP_SIZE)) * WARP_SIZE);
        }
        return local_num;
    }

    inline void gather_token_meta(int32_t gt, int32_t local_t, int32_t src_rank) const {
        const int64_t topk_base = static_cast<int64_t>(gt) * topk;
        const float* src_w = reinterpret_cast<const float*>(weights_rank_ptrs[src_rank]);
        for (int32_t k = 0; k < topk; ++k) {
            global_topk_weights_out[topk_base + k] = src_w[static_cast<int64_t>(local_t) * topk_storage_stride + k];
        }
        if (has_scale) {
            const scale_elem_t* srow =
                reinterpret_cast<const scale_elem_t*>(scale_rank_ptrs[src_rank]) + static_cast<int64_t>(local_t) * scale_cols;
            if (global_scale_out != nullptr) {
                scale_elem_t* grow = global_scale_out + static_cast<int64_t>(gt) * scale_cols;
                for (int32_t c = 0; c < scale_cols; ++c)
                    grow[c] = srow[c];
            }
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t dst = scatter_idx_ptr[topk_base + k];
                if (dst < 0)
                    continue;
                scale_elem_t* prow = permuted_scale_out + static_cast<int64_t>(dst) * scale_cols;
                for (int32_t c = 0; c < scale_cols; ++c)
                    prow[c] = srow[c];
            }
        }
    }

    void operator() [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_range = static_cast<int32_t>(item.get_local_range(0));
        const int32_t group_id = static_cast<int32_t>(item.get_group(0));
        auto subgroup = item.get_sub_group();

        const int32_t step = group_id % world_size;
        const int32_t local_token_idx = group_id / world_size;
        const int32_t src_rank = (rank + step + 1) % world_size;
        const int32_t global_token_idx = src_rank * num_tokens_per_rank + local_token_idx;

        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);
        const scalar_t* src_row = src + static_cast<int64_t>(local_token_idx) * hidden_size;
        const int64_t topk_base = static_cast<int64_t>(global_token_idx) * topk;

        const int32_t copy_stride = local_range * VEC;
        const int32_t loop_count = (hidden_size + copy_stride - 1) / copy_stride;

        for (int32_t l = 0; l < loop_count; ++l) {
            const int32_t subgroup_start = l * copy_stride + (local_id / WARP_SIZE) * WARP_SIZE * VEC;
            if (subgroup_start + WARP_SIZE * VEC <= hidden_size) {
                using CopyVector = sycl::vec<uint32_t, CopyWords>;
                namespace syclex = sycl::ext::oneapi::experimental;
                constexpr auto properties = syclex::properties{syclex::contiguous_memory, syclex::alignment<sizeof(CopyVector)>};
                CopyVector values;
                const auto* source = reinterpret_cast<const uint32_t*>(src_row + subgroup_start);
                syclex::group_load(subgroup, source, values, properties);
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                    if (dst_row < 0)
                        continue;
                    auto* destination =
                        reinterpret_cast<uint32_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size + subgroup_start);
                    syclex::group_store(subgroup, values, destination, properties);
                }
                continue;
            }
            // Tail: fewer than WARP_SIZE*VEC elements remain in this loop iteration.
            using load_type = sycl::vec<scalar_t, VEC>;
            const int32_t offset = subgroup_start + (local_id % WARP_SIZE) * VEC;
            if (offset >= hidden_size)
                continue;
            load_type data = *reinterpret_cast<const load_type*>(src_row + offset);
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                if (dst_row < 0)
                    continue;
                *reinterpret_cast<load_type*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden_size + offset) = data;
            }
        }

        if (local_id == 0)
            gather_token_meta(global_token_idx, local_token_idx, src_rank);
    }
};

at::Tensor allgather_permute(const at::Tensor& rank_buffers_ptr,
                             const at::Tensor& scatter_idx,
                             at::Tensor remap_hidden_states,
                             int64_t rank,
                             int64_t world_size,
                             const at::Tensor& weights_rank_ptrs,
                             at::Tensor global_topk_weights,
                             int64_t topk_storage_stride,
                             const std::optional<at::Tensor>& scale_rank_ptrs,
                             const std::optional<at::Tensor>& global_scale,
                             const std::optional<at::Tensor>& permuted_scale,
                             int64_t scale_cols) {
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "allgather_permute: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "allgather_permute: rank_buffers_ptr must be int64");
    TORCH_CHECK(scatter_idx.dim() == 2, "allgather_permute: scatter_idx must be 2D [num_tokens, topk]");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "allgather_permute: scatter_idx must be int32");
    TORCH_CHECK(scatter_idx.is_contiguous(), "allgather_permute: scatter_idx must be contiguous");
    TORCH_CHECK(remap_hidden_states.dim() == 2, "allgather_permute: remap_hidden_states must be 2D");
    TORCH_CHECK(remap_hidden_states.is_contiguous(), "allgather_permute: remap_hidden_states must be contiguous");
    TORCH_CHECK(rank >= 0 && rank < world_size, "allgather_permute: rank must be in [0, world_size)");

    const int64_t num_tokens = scatter_idx.size(0);
    const int64_t topk = scatter_idx.size(1);
    const int64_t hidden_size = remap_hidden_states.size(1);

    TORCH_CHECK(num_tokens % world_size == 0, "allgather_permute: num_tokens must be divisible by world_size");
    const int64_t num_tokens_per_rank = num_tokens / world_size;

    TORCH_CHECK(remap_hidden_states.size(0) == num_tokens * topk,
                "allgather_permute: remap_hidden_states first dim must be num_tokens * topk");

    if (num_tokens == 0 || topk == 0 || hidden_size == 0) {
        return remap_hidden_states;
    }

    TORCH_CHECK(weights_rank_ptrs.dim() == 1 && weights_rank_ptrs.size(0) == world_size && weights_rank_ptrs.scalar_type() == at::kLong,
                "allgather_permute: weights_rank_ptrs must be int64[world_size]");
    TORCH_CHECK(global_topk_weights.scalar_type() == at::kFloat && global_topk_weights.is_contiguous() &&
                    global_topk_weights.numel() == num_tokens * topk,
                "allgather_permute: global_topk_weights must be contiguous float[num_tokens*topk]");
    TORCH_CHECK(topk_storage_stride >= topk, "allgather_permute: topk_storage_stride must be >= topk");

    const int64_t* weights_rank_ptrs_data = weights_rank_ptrs.data_ptr<int64_t>();
    float* global_topk_weights_data = global_topk_weights.data_ptr<float>();
    const int64_t topk_stride = topk_storage_stride;
    const int64_t* scale_rank_ptrs_data = nullptr;
    void* global_scale_data = nullptr;
    void* permuted_scale_data = nullptr;
    bool has_scale = false;
    int32_t scale_elem_bytes = 4;  // default fp32
    if (scale_rank_ptrs.has_value()) {
        TORCH_CHECK(scale_cols > 0, "allgather_permute: scale_cols must be > 0 when scale_rank_ptrs is provided");
        TORCH_CHECK(permuted_scale.has_value(), "allgather_permute: permuted_scale is required when scale_rank_ptrs is provided");
        TORCH_CHECK(scale_rank_ptrs->dim() == 1 && scale_rank_ptrs->size(0) == world_size && scale_rank_ptrs->scalar_type() == at::kLong,
                    "allgather_permute: scale_rank_ptrs must be int64[world_size]");
        scale_rank_ptrs_data = scale_rank_ptrs->data_ptr<int64_t>();
        has_scale = true;
        auto check_scale_dtype = [](at::ScalarType st) {
            TORCH_CHECK(st == at::kFloat || st == at::kFloat8_e8m0fnu, "allgather_permute: scale dtype must be float32 or float8_e8m0fnu");
            return static_cast<int32_t>(c10::elementSize(st));
        };
        if (global_scale.has_value()) {
            scale_elem_bytes = check_scale_dtype(global_scale->scalar_type());
            TORCH_CHECK(global_scale->is_contiguous() && global_scale->size(0) == num_tokens && global_scale->size(1) == scale_cols,
                        "allgather_permute: global_scale must be contiguous [num_tokens, scale_cols]");
            global_scale_data = global_scale->data_ptr();
        }
        const int32_t eb_p = check_scale_dtype(permuted_scale->scalar_type());
        if (global_scale.has_value()) {
            TORCH_CHECK(eb_p == scale_elem_bytes, "allgather_permute: global_scale and permuted_scale must have the same dtype");
        } else {
            scale_elem_bytes = eb_p;
        }
        TORCH_CHECK(permuted_scale->is_contiguous() && permuted_scale->size(0) == remap_hidden_states.size(0) &&
                        permuted_scale->size(1) == scale_cols,
                    "allgather_permute: permuted_scale must be contiguous [remap_rows, scale_cols]");
        permuted_scale_data = permuted_scale->data_ptr();
    }

    constexpr int64_t threads = 256;

    c10::Device device(c10::DeviceType::XPU, remap_hidden_states.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    AT_DISPATCH_PERMUTE_DTYPES(remap_hidden_states.scalar_type(), "allgather_permute", [&]() {
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        auto launch = [&](auto scale_bytes_ic) {
            constexpr int SCALE_BYTES = decltype(scale_bytes_ic)::value;
            using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
            if (hidden_size % VEC_SIZE == 0) {
                // One workgroup per (local_token_idx, ring step); see
                // AllgatherPermuteGroupKernel for the subgroup-collective copy.
                using GroupKernel = AllgatherPermuteGroupKernel<scalar_t, SCALE_BYTES>;
                const int32_t local_num = GroupKernel::pick_local_num(static_cast<int32_t>(hidden_size));
                const int64_t num_groups = world_size * num_tokens_per_rank;
                auto kfn = GroupKernel{rank_buffers_ptr.data_ptr<int64_t>(),
                                       scatter_idx.data_ptr<int32_t>(),
                                       static_cast<scalar_t*>(remap_hidden_states.data_ptr()),
                                       static_cast<int32_t>(num_tokens_per_rank),
                                       static_cast<int32_t>(hidden_size),
                                       static_cast<int32_t>(topk),
                                       static_cast<int32_t>(rank),
                                       static_cast<int32_t>(world_size),
                                       weights_rank_ptrs_data,
                                       global_topk_weights_data,
                                       static_cast<int32_t>(topk_stride),
                                       scale_rank_ptrs_data,
                                       static_cast<scale_elem_t*>(global_scale_data),
                                       static_cast<scale_elem_t*>(permuted_scale_data),
                                       static_cast<int32_t>(scale_cols),
                                       has_scale};
                sycl_kernel_submit(sycl::range<1>(num_groups * local_num), sycl::range<1>(local_num), queue, kfn);
            } else {
                const int64_t total = world_size * num_tokens_per_rank * hidden_size;
                const int64_t blocks = (total + threads - 1) / threads;
                auto kfn = AllgatherPermuteRingScalarKernel<scalar_t, SCALE_BYTES>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                                                   scatter_idx.data_ptr<int32_t>(),
                                                                                   static_cast<scalar_t*>(remap_hidden_states.data_ptr()),
                                                                                   num_tokens_per_rank,
                                                                                   hidden_size,
                                                                                   topk,
                                                                                   rank,
                                                                                   world_size,
                                                                                   weights_rank_ptrs_data,
                                                                                   global_topk_weights_data,
                                                                                   topk_stride,
                                                                                   scale_rank_ptrs_data,
                                                                                   static_cast<scale_elem_t*>(global_scale_data),
                                                                                   static_cast<scale_elem_t*>(permuted_scale_data),
                                                                                   scale_cols,
                                                                                   has_scale};
                sycl_kernel_submit(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
            }
        };
        if (scale_elem_bytes == 1) {
            launch(std::integral_constant<int, 1>{});
        } else {
            launch(std::integral_constant<int, 4>{});
        }
    });

    return remap_hidden_states;
}

// ---------------------------------------------------------------------------
// Pure allgather kernel: single kernel reads from all ranks' symmetric
// memory via rank_buffers_ptr and writes contiguously to the output buffer.
// No permutation — rank r's data lands at output[r * tokens_per_rank, :].
//
// Same ring-ordered decomposition as allgather_permute for PCIe overlap,
// but without scatter_idx / topk indirection.
//
// Decomposition: idx → (local_token_idx, step, vec_h)
//   vec_h = idx % hidden_vecs
//   step = (idx / hidden_vecs) % world_size
//   local_token_idx = idx / (hidden_vecs * world_size)
//   src_rank = (rank + step + 1) % world_size
//   dst_row  = src_rank * num_tokens_per_rank + local_token_idx
// ---------------------------------------------------------------------------

// Scalar fallback for non-aligned hidden_size.
template <typename T>
struct AllgatherRingScalarKernel {
    const int64_t* rank_ptrs;
    T* dst_ptr;
    int64_t num_tokens_per_rank;
    int64_t hidden_size;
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

        const T* src = reinterpret_cast<const T*>(rank_ptrs[src_rank]);
        const T val = src[local_token_idx * hidden_size + h];

        const int64_t dst_row = src_rank * num_tokens_per_rank + local_token_idx;
        dst_ptr[dst_row * hidden_size + h] = val;
    }
};

// Vectorized ring-ordered kernel.
template <typename scalar_t, int VEC_SIZE>
struct AllgatherRingVecKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const int64_t* rank_ptrs;
    scalar_t* dst_ptr;
    int32_t num_tokens_per_rank;
    int32_t hidden_size;
    int32_t rank;
    int32_t world_size;
    int32_t hidden_vecs;  // hidden_size / VEC_SIZE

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

        // Coalesced vectorized read from source rank's symmetric memory
        const scalar_t* src = reinterpret_cast<const scalar_t*>(rank_ptrs[src_rank]);
        auto src_vec = reinterpret_cast<const vec_t*>(src + static_cast<int64_t>(local_token_idx) * hidden_size);
        vec_t v = src_vec[vec_h];

        // Contiguous write: rank r's tokens go to [r * tokens_per_rank, ...]
        const int32_t dst_row = src_rank * num_tokens_per_rank + local_token_idx;
        auto dst_vec = reinterpret_cast<vec_t*>(dst_ptr + static_cast<int64_t>(dst_row) * hidden_size);
        dst_vec[vec_h] = v;
    }
};

at::Tensor allgather(const at::Tensor& rank_buffers_ptr, at::Tensor output, int64_t rank, int64_t world_size) {
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "allgather: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "allgather: rank_buffers_ptr must be int64");
    TORCH_CHECK(output.dim() == 2, "allgather: output must be 2D [num_tokens, hidden_size]");
    TORCH_CHECK(output.is_contiguous(), "allgather: output must be contiguous");
    TORCH_CHECK(rank >= 0 && rank < world_size, "allgather: rank must be in [0, world_size)");

    const int64_t num_tokens = output.size(0);
    const int64_t hidden_size = output.size(1);

    TORCH_CHECK(num_tokens % world_size == 0, "allgather: num_tokens must be divisible by world_size");
    const int64_t num_tokens_per_rank = num_tokens / world_size;

    if (num_tokens == 0 || hidden_size == 0) {
        return output;
    }

    constexpr int VEC_SIZE = 8;
    constexpr int64_t threads = 256;

    c10::Device device(c10::DeviceType::XPU, output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    AT_DISPATCH_FLOAT_AND_BFLOAT16(output.scalar_type(), "allgather", [&]() {
        if (hidden_size % VEC_SIZE == 0) {
            const int64_t hidden_vecs = hidden_size / VEC_SIZE;
            const int64_t total = world_size * num_tokens_per_rank * hidden_vecs;
            const int64_t blocks = (total + threads - 1) / threads;
            auto kfn = AllgatherRingVecKernel<scalar_t, VEC_SIZE>{rank_buffers_ptr.data_ptr<int64_t>(),
                                                                  output.data_ptr<scalar_t>(),
                                                                  static_cast<int32_t>(num_tokens_per_rank),
                                                                  static_cast<int32_t>(hidden_size),
                                                                  static_cast<int32_t>(rank),
                                                                  static_cast<int32_t>(world_size),
                                                                  static_cast<int32_t>(hidden_vecs)};
            sycl_kernel_submit(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
        } else {
            const int64_t total = world_size * num_tokens_per_rank * hidden_size;
            const int64_t blocks = (total + threads - 1) / threads;
            auto kfn = AllgatherRingScalarKernel<scalar_t>{
                rank_buffers_ptr.data_ptr<int64_t>(), output.data_ptr<scalar_t>(), num_tokens_per_rank, hidden_size, rank, world_size};
            sycl_kernel_submit(sycl::range<1>(blocks * threads), sycl::range<1>(threads), queue, kfn);
        }
    });

    return output;
}

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "local_permute_copy_(Tensor src_hidden, Tensor scatter_idx, int remote_token_offset, Tensor(a!) remap_hidden_states) -> "
        "Tensor(a!)");
    m.def(
        "allgather_permute(Tensor rank_buffers_ptr, Tensor scatter_idx, "
        "Tensor(a!) remap_hidden_states, int rank, int world_size, "
        "Tensor weights_rank_ptrs, Tensor(b!) global_topk_weights, "
        "int topk_storage_stride, Tensor? scale_rank_ptrs=None, "
        "Tensor(c!)? global_scale=None, Tensor(d!)? permuted_scale=None, "
        "int scale_cols=0) -> Tensor(a!)");
    m.def(
        "allgather(Tensor rank_buffers_ptr, "
        "Tensor(a!) output, int rank, int world_size) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("local_permute_copy_", local_permute_copy_);
    m.impl("allgather_permute", allgather_permute);
    m.impl("allgather", allgather);
}
