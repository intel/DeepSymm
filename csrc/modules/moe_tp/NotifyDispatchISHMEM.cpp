#include <torch/library.h>

#include "../collectives/RingISHMEMCommon.hpp"

namespace deep_symm::ring_ishmem {
namespace {

constexpr int32_t kWorkGroupSize = 256;
constexpr int32_t kMaxExperts = 512;

struct NotifyDispatchISHMEMKernel {
    const int16_t* local_topk;
    const float* local_weights;
    uint8_t* buffer;
    uint64_t* pad;
    uint8_t* right_buffer_direct;
    uint64_t* right_pad_direct;
    int32_t* global_topk_idx;
    int32_t* scatter_idx;
    int32_t* rows_per_expert;
    int32_t* abs_scatter_idx;
    float* global_topk_weights;
    int64_t topk_shard_bytes;
    int64_t weights_offset;
    int64_t payload_bytes;
    int64_t total_pairs;
    int32_t num_tokens_per_rank;
    int32_t topk;
    int32_t topk_storage_stride;
    int32_t num_experts;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    bool right_uses_nic;
    bool left_uses_nic;
    uint64_t tag;
    sycl::local_accessor<int32_t, 1> slm;

    void push(sycl::nd_item<1> item, int64_t offset, int32_t signal_slot) const {
        if (right_uses_nic) {
            ishmemx_putmem_signal_nbi_work_group(buffer + offset,
                                                 buffer + offset,
                                                 static_cast<size_t>(payload_bytes),
                                                 pad + signal_slot,
                                                 tag,
                                                 ISHMEM_SIGNAL_SET,
                                                 right,
                                                 item.get_group());
        } else {
            copy_work_group(buffer + offset,
                            right_buffer_direct + offset,
                            payload_bytes,
                            static_cast<int32_t>(item.get_local_id(0)),
                            static_cast<int32_t>(item.get_local_range(0)),
                            true);
            signal_direct(item, right_pad_direct + signal_slot, tag);
        }
    }

    // Pin sub-group size explicitly: shares the same vectorized
    // copy_work_group() store path as the other ring kernels, which has
    // been observed to crash the IGC JIT translator at first kernel
    // launch when the compiler is free to pick SIMD8/SIMD16.
    void operator() [[sycl::reqd_sub_group_size(32)]] (sycl::nd_item<1> item) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t own_offset = static_cast<int64_t>(rank) * payload_bytes;

        copy_work_group(reinterpret_cast<const uint8_t*>(local_topk), buffer + own_offset, topk_shard_bytes, lid, local_size);
        if (local_weights != nullptr) {
            copy_work_group(reinterpret_cast<const uint8_t*>(local_weights),
                            buffer + own_offset + weights_offset,
                            payload_bytes - weights_offset,
                            lid,
                            local_size);
        }
        item.barrier(sycl::access::fence_space::global_space);

        push(item, own_offset, 0);
        for (int32_t step = 1; step < world_size; ++step) {
            if (left_uses_nic) {
                ishmemx_signal_wait_until_work_group(pad + step - 1, ISHMEM_CMP_GE, tag, item.get_group());
            } else if (lid == 0) {
                wait_for_signal(pad + step - 1, tag, false);
            }
            item.barrier(sycl::access::fence_space::global_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            if (step < world_size - 1) {
                const int32_t block = (rank - step + world_size) % world_size;
                push(item, static_cast<int64_t>(block) * payload_bytes, step);
            }
        }

        for (int32_t expert = lid; expert < num_experts; expert += local_size) {
            slm[expert] = 0;
        }
        item.barrier(sycl::access::fence_space::local_space);

        const int64_t total_tokens = total_pairs / topk;
        for (int64_t token = lid; token < total_tokens; token += local_size) {
            const int32_t token_idx = static_cast<int32_t>(token);
            const int32_t src_rank = token_idx / num_tokens_per_rank;
            const int32_t src_token = token_idx % num_tokens_per_rank;
            const uint8_t* block = buffer + static_cast<int64_t>(src_rank) * payload_bytes;
            const auto* src_topk = reinterpret_cast<const int16_t*>(block);
            const int64_t src_base = static_cast<int64_t>(src_token) * topk_storage_stride;
            const int64_t output_base = token * topk;
            const float* src_weights = nullptr;
            if (global_topk_weights != nullptr) {
                src_weights = reinterpret_cast<const float*>(block + weights_offset);
            }

            for (int32_t k = 0; k < topk; ++k) {
                const int64_t src_idx = src_base + k;
                const int64_t output_idx = output_base + k;
                const int32_t expert = static_cast<int32_t>(src_topk[src_idx]);
                global_topk_idx[output_idx] = expert;

                if (expert >= 0 && expert < num_experts) {
                    sycl::atomic_ref<int32_t,
                                     sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        counter(slm[expert]);
                    scatter_idx[output_idx] = counter.fetch_add(1);
                } else {
                    scatter_idx[output_idx] = -1;
                }

                if (src_weights != nullptr) {
                    global_topk_weights[output_idx] = src_weights[src_idx];
                }
            }
        }
        item.barrier(sycl::access::fence_space::local_space);

        if (lid == 0) {
            int32_t prefix = 0;
            for (int32_t expert = 0; expert < num_experts; ++expert) {
                const int32_t count = slm[expert];
                rows_per_expert[expert] = count;
                slm[kMaxExperts + expert] = prefix;
                prefix += count;
            }
        }
        item.barrier(sycl::access::fence_space::local_space);

        for (int64_t token = lid; token < total_tokens; token += local_size) {
            const int64_t output_base = token * topk;
            for (int32_t k = 0; k < topk; ++k) {
                const int64_t idx = output_base + k;
                const int32_t expert = global_topk_idx[idx];
                const int32_t relative = scatter_idx[idx];
                abs_scatter_idx[idx] = expert >= 0 && expert < num_experts ? slm[kMaxExperts + expert] + relative : relative;
            }
        }

        if (right_uses_nic) {
            ishmemx_quiet_work_group(item.get_group());
        }
    }
};

}  // namespace

at::Tensor notify_dispatch_v2_abs_ishmem(const at::Tensor& local_topk_idx,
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
                                         const std::vector<int64_t>& rdma_edges,
                                         const std::optional<at::Tensor>& local_topk_weights,
                                         const std::optional<at::Tensor>& global_topk_weights) {
    constexpr const char* op_name = "notify_dispatch_v2_abs_ishmem";
    TORCH_CHECK(local_topk_idx.is_xpu() && local_topk_idx.scalar_type() == at::kShort && local_topk_idx.is_contiguous(),
                op_name,
                ": local_topk_idx must be a contiguous int16 XPU tensor");
    TORCH_CHECK(local_topk_idx.dim() == 2 && local_topk_idx.size(0) == num_tokens_per_rank && local_topk_idx.size(1) == topk_storage_stride,
                op_name,
                ": local_topk_idx shape mismatch");
    TORCH_CHECK(global_topk_idx.dim() == 2 && global_topk_idx.scalar_type() == at::kInt && global_topk_idx.is_contiguous(),
                op_name,
                ": global_topk_idx must be contiguous int32 2D");
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous(),
                op_name,
                ": scatter_idx must be contiguous int32 2D");
    TORCH_CHECK(abs_scatter_idx.dim() == 2 && abs_scatter_idx.scalar_type() == at::kInt && abs_scatter_idx.is_contiguous(),
                op_name,
                ": abs_scatter_idx must be contiguous int32 2D");
    TORCH_CHECK(rows_per_expert.dim() == 1 && rows_per_expert.size(0) == num_experts && rows_per_expert.scalar_type() == at::kInt,
                op_name,
                ": rows_per_expert must be int32[num_experts]");
    TORCH_CHECK(rank >= 0 && rank < world_size, op_name, ": rank must be in [0, world_size)");
    TORCH_CHECK(num_tokens_per_rank >= 0, op_name, ": num_tokens_per_rank must be >= 0");
    TORCH_CHECK(topk >= 0 && topk_storage_stride >= topk, op_name, ": topk_storage_stride must be >= topk >= 0");
    TORCH_CHECK(num_experts > 0 && num_experts <= kMaxExperts, op_name, ": num_experts must be in (0, ", kMaxExperts, "]");

    const int64_t num_tokens = num_tokens_per_rank * world_size;
    TORCH_CHECK(global_topk_idx.sizes() == at::IntArrayRef({num_tokens, topk}) &&
                    scatter_idx.sizes() == at::IntArrayRef({num_tokens, topk}) &&
                    abs_scatter_idx.sizes() == at::IntArrayRef({num_tokens, topk}),
                op_name,
                ": output shape mismatch");
    TORCH_CHECK(
        local_topk_weights.has_value() == global_topk_weights.has_value(), op_name, ": local and global weights must be provided together");

    const bool has_weights = local_topk_weights.has_value();
    if (has_weights) {
        TORCH_CHECK(local_topk_weights->is_xpu() && local_topk_weights->scalar_type() == at::kFloat &&
                        local_topk_weights->is_contiguous() && local_topk_weights->sizes() == local_topk_idx.sizes(),
                    op_name,
                    ": local_topk_weights must match local_topk_idx");
        TORCH_CHECK(global_topk_weights->is_xpu() && global_topk_weights->scalar_type() == at::kFloat &&
                        global_topk_weights->is_contiguous() && global_topk_weights->sizes() == global_topk_idx.sizes(),
                    op_name,
                    ": global_topk_weights must match global_topk_idx");
    }

    const auto topology = validate_topology(rdma_edges, world_size, op_name);
    if (num_tokens == 0 || topk == 0) {
        global_topk_idx.zero_();
        scatter_idx.zero_();
        rows_per_expert.zero_();
        abs_scatter_idx.zero_();
        if (global_topk_weights.has_value()) {
            global_topk_weights->zero_();
        }
        return abs_scatter_idx;
    }

    const int device_index = local_topk_idx.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    const int64_t topk_shard_bytes = num_tokens_per_rank * topk_storage_stride * static_cast<int64_t>(sizeof(int16_t));
    const int64_t weights_offset = (topk_shard_bytes + alignof(float) - 1) & -static_cast<int64_t>(alignof(float));
    const int64_t weights_bytes = has_weights ? num_tokens_per_rank * topk_storage_stride * static_cast<int64_t>(sizeof(float)) : 0;
    const int64_t payload_bytes = has_weights ? weights_offset + weights_bytes : topk_shard_bytes;
    auto& allocation = runtime_state().notify_dispatch;
    ensure_allocation(allocation, static_cast<size_t>(payload_bytes * world_size), world_size, queue);

    auto* buffer = static_cast<uint8_t*>(allocation.data);
    const int32_t right = static_cast<int32_t>((rank + 1) % world_size);
    const int32_t left = static_cast<int32_t>((rank - 1 + world_size) % world_size);
    const bool right_uses_nic = topology[static_cast<size_t>(rank)] != 0;
    const bool left_uses_nic = topology[static_cast<size_t>(left)] != 0;
    auto* right_buffer_direct = static_cast<uint8_t*>(ishmem_ptr(buffer, right));
    auto* right_pad_direct = static_cast<uint64_t*>(ishmem_ptr(allocation.pad, right));
    const uint64_t tag = next_tag(allocation);

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(kWorkGroupSize), sycl::range<1>(kWorkGroupSize)),
                         NotifyDispatchISHMEMKernel{local_topk_idx.data_ptr<int16_t>(),
                                                    has_weights ? local_topk_weights->data_ptr<float>() : nullptr,
                                                    buffer,
                                                    allocation.pad,
                                                    right_buffer_direct,
                                                    right_pad_direct,
                                                    global_topk_idx.data_ptr<int32_t>(),
                                                    scatter_idx.data_ptr<int32_t>(),
                                                    rows_per_expert.data_ptr<int32_t>(),
                                                    abs_scatter_idx.data_ptr<int32_t>(),
                                                    has_weights ? global_topk_weights->data_ptr<float>() : nullptr,
                                                    topk_shard_bytes,
                                                    weights_offset,
                                                    payload_bytes,
                                                    num_tokens * topk,
                                                    static_cast<int32_t>(num_tokens_per_rank),
                                                    static_cast<int32_t>(topk),
                                                    static_cast<int32_t>(topk_storage_stride),
                                                    static_cast<int32_t>(num_experts),
                                                    static_cast<int32_t>(rank),
                                                    static_cast<int32_t>(world_size),
                                                    right,
                                                    right_uses_nic,
                                                    left_uses_nic,
                                                    tag,
                                                    sycl::local_accessor<int32_t, 1>(2 * kMaxExperts, cgh)});
    });
    return abs_scatter_idx;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "notify_dispatch_v2_abs_ishmem(Tensor local_topk_idx, "
        "Tensor(a!) global_topk_idx, Tensor(a!) scatter_idx, "
        "Tensor(a!) rows_per_expert, Tensor(a!) abs_scatter_idx, "
        "int num_tokens_per_rank, int topk, int topk_storage_stride, "
        "int num_experts, int rank, int world_size, int[] rdma_edges, "
        "Tensor? local_topk_weights=None, "
        "Tensor? global_topk_weights=None) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("notify_dispatch_v2_abs_ishmem", TORCH_FN(deep_symm::ring_ishmem::notify_dispatch_v2_abs_ishmem));
}
