#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

namespace {

constexpr int32_t WG_SIZE = 256;
constexpr int32_t MAX_EXPERTS = 512;

// ---------------------------------------------------------------------------
// V2 Kernel: single multi-WG kernel that merges K1 (count+prefix-sum) and
// K2 (assign scatter_idx) into one pass over symmetric memory.
//
// Follows vllm RowsPerExpertCount 4-phase pattern:
//   Phase 1: zero SLM histogram
//   Phase 2: local atomic count + assign local offset + write global_topk_idx/weights
//   Phase 3: global atomic reserve chunk from rows_per_expert
//   Phase 4: fix up scatter_idx with global base
//
// Output scatter_idx values are EXPERT-RELATIVE (not absolute).
// Downstream v2 kernels convert to absolute via SLM prefix-sum of rows_per_expert.
// ---------------------------------------------------------------------------
struct NotifyDispatchV2Kernel : __SYCL_KER_CONFIG_CONVENTION__ {
    const int64_t* topk_rank_ptrs;
    int32_t* global_topk_idx;
    int32_t* scatter_idx;
    int32_t* rows_per_expert;  // [num_experts], zero-initialized by caller
    int32_t num_tokens_per_rank;
    int32_t topk;
    int32_t topk_storage_stride;
    int32_t num_experts;
    int32_t world_size;
    int64_t total_pairs;
    // Optional expert-parallel map [num_global_experts]: global expert id ->
    // local expert id in [0, num_experts), or -1 if not owned by this rank.
    // Applied after the cross-rank gather so every rank keeps only the tokens
    // routed to its local experts. nullptr when EP is disabled.
    const int32_t* expert_map;
    const int64_t* weights_rank_ptrs;  // nullable
    float* global_topk_weights_out;    // nullable

    // SLM layout: [0..num_experts) = histogram/counter
    //             [MAX_EXPERTS..2*MAX_EXPERTS) = reserved base offset
    sycl::local_accessor<int32_t, 1> slm;

    void sycl_ker_config_convention(sycl::handler& cgh) { slm = sycl::local_accessor<int32_t, 1>(2 * MAX_EXPERTS, cgh); }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t wg_start = static_cast<int64_t>(item.get_group(0)) * lsize;
        const int64_t wg_end = (wg_start + lsize < total_pairs) ? wg_start + lsize : total_pairs;

        // Phase 1: Zero SLM histogram
        for (int32_t e = lid; e < num_experts; e += lsize)
            slm[e] = 0;
        item.barrier(sycl::access::fence_space::local_space);

        // Phase 2: Count + assign local offset + write global_topk_idx/weights.
        // Each thread caches its expert_id for reuse in Phase 4.
        int32_t my_expert = -1;
        int32_t my_out_idx = -1;
        const int64_t my_idx = wg_start + lid;
        if (my_idx < wg_end) {
            const int32_t token_idx = static_cast<int32_t>(my_idx / topk);
            const int32_t k = static_cast<int32_t>(my_idx % topk);
            const int32_t src_rank = token_idx / num_tokens_per_rank;
            const int32_t src_token = token_idx % num_tokens_per_rank;
            my_out_idx = token_idx * topk + k;

            const int16_t* src_topk = reinterpret_cast<const int16_t*>(topk_rank_ptrs[src_rank]);
            int32_t expert = static_cast<int32_t>(src_topk[src_token * topk_storage_stride + k]);
            // Expert-parallel remap: translate the global expert id to this
            // rank's local id (or -1 to drop) after the cross-rank gather.
            if (expert_map != nullptr && expert >= 0) {
                expert = expert_map[expert];
            }
            my_expert = expert;
            global_topk_idx[my_out_idx] = expert;

            if (expert >= 0 && expert < num_experts) {
                sycl::atomic_ref<int32_t,
                                 sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    ref(slm[expert]);
                scatter_idx[my_out_idx] = ref.fetch_add(1);  // local offset within WG
            } else {
                scatter_idx[my_out_idx] = -1;
            }

            // Gather weights from symm_mem
            if (weights_rank_ptrs != nullptr) {
                const float* src_weights = reinterpret_cast<const float*>(weights_rank_ptrs[src_rank]);
                global_topk_weights_out[my_out_idx] = src_weights[src_token * topk_storage_stride + k];
            }
        }
        item.barrier(sycl::access::fence_space::local_space);

        // Phase 3: Reserve chunk from global rows_per_expert
        for (int32_t e = lid; e < num_experts; e += lsize) {
            const int32_t count = slm[e];
            if (count > 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> gref(rows_per_expert[e]);
                slm[MAX_EXPERTS + e] = gref.fetch_add(count);
            } else {
                slm[MAX_EXPERTS + e] = 0;
            }
        }
        item.barrier(sycl::access::fence_space::local_space);

        // Phase 4: Fix up scatter_idx with global base offset
        if (my_expert >= 0 && my_expert < num_experts) {
            scatter_idx[my_out_idx] += slm[MAX_EXPERTS + my_expert];
        }
    }
};

// ---------------------------------------------------------------------------
// AbsScatterIdx Kernel: convert expert-relative scatter_idx into absolute
// expert-sorted row indices in a single pass.
//
// Replaces the multi-op host sequence (zeros + shift + cumsum + gather + add)
// with one kernel launch.  Each work-group loads rows_per_expert into SLM and
// computes its exclusive prefix sum (expert base offsets), then every thread
// emits abs = base[expert] + relative for its (token, k) slot.
// ---------------------------------------------------------------------------
struct AbsScatterIdxKernel : __SYCL_KER_CONFIG_CONVENTION__ {
    const int32_t* global_topk_idx;  // [total_pairs] expert ids
    const int32_t* scatter_idx_rel;  // [total_pairs] expert-relative offsets
    const int32_t* rows_per_expert;  // [num_experts]
    int32_t* abs_scatter_idx;        // [total_pairs] output
    int32_t num_experts;
    int64_t total_pairs;

    sycl::local_accessor<int32_t, 1> slm;  // [num_experts] exclusive prefix sum

    void sycl_ker_config_convention(sycl::handler& cgh) { slm = sycl::local_accessor<int32_t, 1>(MAX_EXPERTS, cgh); }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));

        // Exclusive prefix sum of rows_per_expert into SLM: each thread owns a
        // contiguous chunk of experts, chunk totals are scanned across the group.
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int32_t chunk = (num_experts + lsize - 1) / lsize;
        const int32_t begin = lid * chunk;
        const int32_t end = (begin + chunk < num_experts) ? begin + chunk : num_experts;
        int32_t local_sum = 0;
        for (int32_t e = begin; e < end; ++e)
            local_sum += rows_per_expert[e];
        int32_t acc = sycl::exclusive_scan_over_group(item.get_group(), local_sum, sycl::plus<int32_t>());
        for (int32_t e = begin; e < end; ++e) {
            slm[e] = acc;
            acc += rows_per_expert[e];
        }
        item.barrier(sycl::access::fence_space::local_space);

        const int64_t idx = static_cast<int64_t>(item.get_group(0)) * item.get_local_range(0) + lid;
        if (idx < total_pairs) {
            const int32_t e = global_topk_idx[idx];
            const int32_t rel = scatter_idx_rel[idx];
            abs_scatter_idx[idx] = (e >= 0 && e < num_experts) ? (slm[e] + rel) : rel;
        }
    }
};

}  // namespace

at::Tensor notify_dispatch_v2_impl(const at::Tensor& topk_rank_ptrs,
                                   at::Tensor global_topk_idx,
                                   at::Tensor scatter_idx,
                                   at::Tensor rows_per_expert,
                                   int64_t num_tokens_per_rank,
                                   int64_t topk,
                                   int64_t topk_storage_stride,
                                   int64_t num_experts,
                                   int64_t rank,
                                   int64_t world_size,
                                   const std::optional<at::Tensor>& weights_rank_ptrs,
                                   const std::optional<at::Tensor>& global_topk_weights,
                                   const std::optional<at::Tensor>& expert_map) {
    TORCH_CHECK(topk_rank_ptrs.dim() == 1 && topk_rank_ptrs.size(0) == world_size,
                "notify_dispatch_v2: topk_rank_ptrs must be 1D with size == world_size");
    TORCH_CHECK(topk_rank_ptrs.scalar_type() == at::kLong, "notify_dispatch_v2: topk_rank_ptrs must be int64");
    TORCH_CHECK(global_topk_idx.dim() == 2, "notify_dispatch_v2: global_topk_idx must be 2D");
    TORCH_CHECK(global_topk_idx.scalar_type() == at::kInt, "notify_dispatch_v2: global_topk_idx must be int32");
    TORCH_CHECK(global_topk_idx.is_contiguous(), "notify_dispatch_v2: global_topk_idx must be contiguous");
    TORCH_CHECK(scatter_idx.dim() == 2, "notify_dispatch_v2: scatter_idx must be 2D");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "notify_dispatch_v2: scatter_idx must be int32");
    TORCH_CHECK(scatter_idx.is_contiguous(), "notify_dispatch_v2: scatter_idx must be contiguous");
    TORCH_CHECK(rows_per_expert.dim() == 1 && rows_per_expert.size(0) == num_experts,
                "notify_dispatch_v2: rows_per_expert must be 1D with size == num_experts");
    TORCH_CHECK(rows_per_expert.scalar_type() == at::kInt, "notify_dispatch_v2: rows_per_expert must be int32");
    TORCH_CHECK(rank >= 0 && rank < world_size, "notify_dispatch_v2: rank must be in [0, world_size)");
    TORCH_CHECK(num_tokens_per_rank >= 0, "notify_dispatch_v2: num_tokens_per_rank must be >= 0");
    TORCH_CHECK(topk >= 0, "notify_dispatch_v2: topk must be >= 0");
    TORCH_CHECK(topk_storage_stride >= topk, "notify_dispatch_v2: topk_storage_stride must be >= topk");
    TORCH_CHECK(num_experts > 0 && num_experts <= MAX_EXPERTS, "notify_dispatch_v2: num_experts must be in (0, ", MAX_EXPERTS, "]");

    const int64_t num_tokens = num_tokens_per_rank * world_size;
    TORCH_CHECK(global_topk_idx.size(0) == num_tokens && global_topk_idx.size(1) == topk,
                "notify_dispatch_v2: global_topk_idx shape mismatch");
    TORCH_CHECK(scatter_idx.size(0) == num_tokens && scatter_idx.size(1) == topk, "notify_dispatch_v2: scatter_idx shape mismatch");

    if (num_tokens == 0 || topk == 0) {
        global_topk_idx.zero_();
        scatter_idx.zero_();
        rows_per_expert.zero_();
        return scatter_idx;
    }

    c10::Device device(c10::DeviceType::XPU, scatter_idx.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    // Zero rows_per_expert (used as global atomic counter)
    queue.memset(rows_per_expert.data_ptr<int32_t>(), 0, num_experts * sizeof(int32_t));

    const int64_t total_pairs = static_cast<int64_t>(world_size) * num_tokens_per_rank * topk;

    // Extract optional weights pointers
    const int64_t* w_rank_ptrs = nullptr;
    float* w_out_ptr = nullptr;
    if (weights_rank_ptrs.has_value() && global_topk_weights.has_value()) {
        TORCH_CHECK(weights_rank_ptrs->dim() == 1 && weights_rank_ptrs->size(0) == world_size,
                    "notify_dispatch_v2: weights_rank_ptrs must be 1D with size == world_size");
        TORCH_CHECK(weights_rank_ptrs->scalar_type() == at::kLong, "notify_dispatch_v2: weights_rank_ptrs must be int64");
        TORCH_CHECK(global_topk_weights->dim() == 2 && global_topk_weights->size(0) == num_tokens && global_topk_weights->size(1) == topk,
                    "notify_dispatch_v2: global_topk_weights shape mismatch");
        TORCH_CHECK(global_topk_weights->scalar_type() == at::kFloat, "notify_dispatch_v2: global_topk_weights must be float32");
        TORCH_CHECK(global_topk_weights->is_contiguous(), "notify_dispatch_v2: global_topk_weights must be contiguous");
        w_rank_ptrs = weights_rank_ptrs->data_ptr<int64_t>();
        w_out_ptr = global_topk_weights->data_ptr<float>();
    }

    const int32_t* expert_map_ptr = nullptr;
    if (expert_map.has_value()) {
        TORCH_CHECK(expert_map->scalar_type() == at::kInt, "notify_dispatch_v2: expert_map must be int32");
        TORCH_CHECK(expert_map->is_contiguous(), "notify_dispatch_v2: expert_map must be contiguous");
        expert_map_ptr = expert_map->data_ptr<int32_t>();
    }

    // Single multi-WG kernel
    const int64_t num_wgs = (total_pairs + WG_SIZE - 1) / WG_SIZE;
    const int64_t global_range = num_wgs * WG_SIZE;
    auto kfn = NotifyDispatchV2Kernel{{},
                                      topk_rank_ptrs.data_ptr<int64_t>(),
                                      global_topk_idx.data_ptr<int32_t>(),
                                      scatter_idx.data_ptr<int32_t>(),
                                      rows_per_expert.data_ptr<int32_t>(),
                                      static_cast<int32_t>(num_tokens_per_rank),
                                      static_cast<int32_t>(topk),
                                      static_cast<int32_t>(topk_storage_stride),
                                      static_cast<int32_t>(num_experts),
                                      static_cast<int32_t>(world_size),
                                      total_pairs,
                                      expert_map_ptr,
                                      w_rank_ptrs,
                                      w_out_ptr,
                                      {}};
    sycl_kernel_submit(sycl::range<1>(global_range), sycl::range<1>(WG_SIZE), queue, kfn);

    return scatter_idx;
}

at::Tensor compute_abs_scatter_idx_impl(const at::Tensor& global_topk_idx,
                                        const at::Tensor& scatter_idx,
                                        const at::Tensor& rows_per_expert,
                                        at::Tensor abs_scatter_idx,
                                        int64_t num_experts) {
    TORCH_CHECK(global_topk_idx.scalar_type() == at::kInt && scatter_idx.scalar_type() == at::kInt &&
                    rows_per_expert.scalar_type() == at::kInt && abs_scatter_idx.scalar_type() == at::kInt,
                "compute_abs_scatter_idx: all tensors must be int32");
    TORCH_CHECK(global_topk_idx.is_contiguous() && scatter_idx.is_contiguous() && abs_scatter_idx.is_contiguous(),
                "compute_abs_scatter_idx: idx tensors must be contiguous");
    TORCH_CHECK(num_experts > 0 && num_experts <= MAX_EXPERTS, "compute_abs_scatter_idx: num_experts must be in (0, ", MAX_EXPERTS, "]");
    TORCH_CHECK(rows_per_expert.numel() >= num_experts, "compute_abs_scatter_idx: rows_per_expert too small");

    const int64_t total_pairs = global_topk_idx.numel();
    TORCH_CHECK(scatter_idx.numel() == total_pairs && abs_scatter_idx.numel() == total_pairs,
                "compute_abs_scatter_idx: scatter_idx/abs_scatter_idx numel mismatch");

    if (total_pairs == 0) {
        return abs_scatter_idx;
    }

    c10::Device device(c10::DeviceType::XPU, abs_scatter_idx.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int64_t num_wgs = (total_pairs + WG_SIZE - 1) / WG_SIZE;
    const int64_t global_range = num_wgs * WG_SIZE;
    auto kfn = AbsScatterIdxKernel{{},
                                   global_topk_idx.data_ptr<int32_t>(),
                                   scatter_idx.data_ptr<int32_t>(),
                                   rows_per_expert.data_ptr<int32_t>(),
                                   abs_scatter_idx.data_ptr<int32_t>(),
                                   static_cast<int32_t>(num_experts),
                                   total_pairs,
                                   {}};
    sycl_kernel_submit(sycl::range<1>(global_range), sycl::range<1>(WG_SIZE), queue, kfn);

    return abs_scatter_idx;
}

// Combined entry: run notify_dispatch_v2 then convert to absolute scatter_idx
// in a single op call (both kernels submit to the same queue, saving a Python
// dispatch and keeping the two dependent kernels back-to-back on device).
at::Tensor notify_dispatch_v2_abs(const at::Tensor& topk_rank_ptrs,
                                  at::Tensor global_topk_idx,
                                  at::Tensor scatter_idx,
                                  at::Tensor rows_per_expert,
                                  at::Tensor abs_scatter_idx,
                                  int64_t num_tokens_per_rank,
                                  int64_t topk,
                                  int64_t topk_storage_stride,
                                  int64_t num_experts,
                                  int64_t rank,
                                  int64_t world_size,
                                  const std::optional<at::Tensor>& weights_rank_ptrs,
                                  const std::optional<at::Tensor>& global_topk_weights,
                                  const std::optional<at::Tensor>& expert_map) {
    notify_dispatch_v2_impl(topk_rank_ptrs,
                            global_topk_idx,
                            scatter_idx,
                            rows_per_expert,
                            num_tokens_per_rank,
                            topk,
                            topk_storage_stride,
                            num_experts,
                            rank,
                            world_size,
                            weights_rank_ptrs,
                            global_topk_weights,
                            expert_map);
    compute_abs_scatter_idx_impl(global_topk_idx, scatter_idx, rows_per_expert, abs_scatter_idx, num_experts);
    return abs_scatter_idx;
}

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "notify_dispatch_v2_abs(Tensor topk_rank_ptrs, Tensor(a!) global_topk_idx, "
        "Tensor(a!) scatter_idx, Tensor(a!) rows_per_expert, Tensor(a!) abs_scatter_idx, "
        "int num_tokens_per_rank, int topk, int topk_storage_stride, "
        "int num_experts, int rank, int world_size, "
        "Tensor? weights_rank_ptrs=None, Tensor? global_topk_weights=None, "
        "Tensor? expert_map=None) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("notify_dispatch_v2_abs", notify_dispatch_v2_abs);
}
