#include <torch/library.h>

#include "RingISHMEMCommon.hpp"

namespace deep_symm::ring_ishmem {
namespace {

#ifndef AT_DISPATCH_FLOAT_AND_BFLOAT16
#define AT_DISPATCH_FLOAT_AND_BFLOAT16(scalar_type, name, ...) \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

// Signal slots and QPs are indexed by the work-group id.
template <typename scalar_t>
struct RingReduceScatterISHMEMKernel {
    static constexpr int32_t kVectorElements = 16 / static_cast<int32_t>(sizeof(scalar_t));
    using VectorElement = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using Vector = sycl::vec<VectorElement, kVectorElements>;

    const scalar_t* input;
    scalar_t* acc;
    scalar_t* output;
    uint64_t* pad;
    uint64_t* tag_buf;
    RingLink link;
    int64_t acc_offset_bytes;
    int64_t chunk;
    int64_t elements_per_wg;
    int32_t rank;
    int32_t world_size;
    int32_t num_wg;
    uint64_t tag;

    inline void add_work_group(const scalar_t* lhs,
                               const scalar_t* rhs,
                               scalar_t* dst,
                               int64_t count,
                               int32_t lid,
                               int32_t local_size,
                               bool remote_store = false) const {
        const uintptr_t alignment = reinterpret_cast<uintptr_t>(lhs) | reinterpret_cast<uintptr_t>(rhs) | reinterpret_cast<uintptr_t>(dst);
        if ((alignment % sizeof(Vector)) == 0 && count >= kVectorElements) {
            const int64_t vectors = count / kVectorElements;
            auto* lhs_vec = reinterpret_cast<const Vector*>(lhs);
            auto* rhs_vec = reinterpret_cast<const Vector*>(rhs);
            auto* dst_vec = reinterpret_cast<Vector*>(dst);
            for (int64_t i = lid; i < vectors; i += local_size) {
                const Vector lhs_value = lhs_vec[i];
                const Vector rhs_value = rhs_vec[i];
                Vector result;
#pragma unroll
                for (int32_t lane = 0; lane < kVectorElements; ++lane) {
                    const VectorElement lhs_bits = lhs_value[lane];
                    const VectorElement rhs_bits = rhs_value[lane];
                    const scalar_t lhs_scalar = *reinterpret_cast<const scalar_t*>(&lhs_bits);
                    const scalar_t rhs_scalar = *reinterpret_cast<const scalar_t*>(&rhs_bits);
                    const scalar_t sum = static_cast<scalar_t>(static_cast<float>(lhs_scalar) + static_cast<float>(rhs_scalar));
                    result[lane] = *reinterpret_cast<const VectorElement*>(&sum);
                }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                if (remote_store) {
                    store_vector(dst_vec + i, result, true);
                } else {
                    dst_vec[i] = result;
                }
#else
                dst_vec[i] = result;
#endif
            }
            for (int64_t i = (count / kVectorElements) * kVectorElements + lid; i < count; i += local_size) {
                dst[i] = static_cast<scalar_t>(static_cast<float>(lhs[i]) + static_cast<float>(rhs[i]));
            }
            return;
        }

        for (int64_t i = lid; i < count; i += local_size) {
            dst[i] = static_cast<scalar_t>(static_cast<float>(lhs[i]) + static_cast<float>(rhs[i]));
        }
    }

    void push(sycl::nd_item<1> item, const scalar_t* src, int64_t offset, int64_t count, int32_t signal_slot) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const uint32_t qp = static_cast<uint32_t>(item.get_group(0));
        if (link.right_uses_nic) {
            ishmemx_putmem_nbi_work_group_qp(
                acc + offset, src, static_cast<size_t>(count * sizeof(scalar_t)), link.right, item.get_group(), qp);
            signal_nic(item, pad + signal_slot, tag_buf, tag, link.right, qp);
        } else {
            auto* right_acc = reinterpret_cast<scalar_t*>(link.right_data + acc_offset_bytes);
            copy_work_group(src, right_acc + offset, count, lid, local_size, true);
            signal_direct(item, link.right_pad + signal_slot, tag);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t base = static_cast<int64_t>(wg) * elements_per_wg;
        const int64_t count = std::max<int64_t>(0, std::min(elements_per_wg, chunk - base));

        const int32_t first_block = (rank - 1 + world_size) % world_size;
        const int64_t first_offset = static_cast<int64_t>(first_block) * chunk + base;
        push(item, input + first_offset, first_offset, count, wg);

        for (int32_t step = 1; step < world_size; ++step) {
            if (link.left_uses_nic) {
                ishmemx_signal_wait_until_work_group_qp(
                    pad + (step - 1) * num_wg + wg, ISHMEM_CMP_GE, tag, link.right, item.get_group(), static_cast<uint32_t>(wg));
            } else if (lid == 0) {
                wait_for_signal(pad + (step - 1) * num_wg + wg, tag, false);
            }
            acquire_payload(item);

            const int32_t block = (rank - 1 - step + 2 * world_size) % world_size;
            const int64_t offset = static_cast<int64_t>(block) * chunk + base;
            if (step < world_size - 1) {
                if (link.right_uses_nic) {
                    add_work_group(input + offset, acc + offset, acc + offset, count, lid, local_size);
                    release_payload(item);
                    push(item, acc + offset, offset, count, step * num_wg + wg);
                } else {
                    auto* right_acc = reinterpret_cast<scalar_t*>(link.right_data + acc_offset_bytes);
                    add_work_group(input + offset, acc + offset, right_acc + offset, count, lid, local_size, true);
                    signal_direct(item, link.right_pad + step * num_wg + wg, tag);
                }
            } else {
                add_work_group(input + offset, acc + offset, output + base, count, lid, local_size);
            }
        }

        if (link.right_uses_nic) {
            ishmemx_quiet_work_group_qp(link.right, item.get_group(), static_cast<uint32_t>(wg));
        }
    }
};

}  // namespace

at::Tensor ring_reduce_scatter_ishmem(
    const at::Tensor& input, at::Tensor output, int64_t rank, int64_t world_size, const std::vector<int64_t>& rdma_edges) {
    TORCH_CHECK(input.is_xpu() && output.is_xpu(), "ring_reduce_scatter_ishmem: tensors must be XPU tensors");
    TORCH_CHECK(input.is_contiguous(), "ring_reduce_scatter_ishmem: input must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "ring_reduce_scatter_ishmem: output must be contiguous");
    TORCH_CHECK(input.scalar_type() == output.scalar_type(), "ring_reduce_scatter_ishmem: dtype mismatch");
    TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16,
                "ring_reduce_scatter_ishmem: only float32 and bfloat16 are supported");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_reduce_scatter_ishmem: invalid rank");
    TORCH_CHECK(world_size > 0, "ring_reduce_scatter_ishmem: world_size must be positive");
    TORCH_CHECK(input.numel() == output.numel() * world_size,
                "ring_reduce_scatter_ishmem: input.numel() must equal output.numel() * world_size");
    TORCH_CHECK(static_cast<int64_t>(rdma_edges.size()) == world_size,
                "ring_reduce_scatter_ishmem: rdma_edges must have one entry per rank");

    if (world_size == 1) {
        output.copy_(input.reshape(output.sizes()));
        return output;
    }
    if (output.numel() == 0) {
        return output;
    }

    const int device_index = input.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    const size_t input_bytes = static_cast<size_t>(input.numel() * input.element_size());
    auto& allocation = runtime_state().reduce_scatter;
    ensure_allocation(allocation, input_bytes * 2, world_size, queue);

    auto* input_bytes_ptr = static_cast<uint8_t*>(allocation.data);
    auto* acc_bytes = input_bytes_ptr + input_bytes;
    const RingLink link = build_ring_link(rank, world_size, rdma_edges, input_bytes_ptr, allocation.pad, "ring_reduce_scatter_ishmem");

    constexpr int64_t kVectorWidth = 8;
    const int32_t threads = threads_per_work_group();
    int32_t num_wg = 1;
    int64_t elements_per_wg = output.numel();
    compute_launch(output.numel(),
                   threads,
                   kVectorWidth,
                   max_work_groups("RING_ISHMEM_REDUCE_SCATTER_MAX_WG", kDefaultRingWorkGroups),
                   num_wg,
                   elements_per_wg);
    TORCH_CHECK(num_wg <= kMaxWorkGroups, "ring_reduce_scatter_ishmem: too many work groups");
    const uint64_t tag = next_tag(allocation);

    AT_DISPATCH_FLOAT_AND_BFLOAT16(output.scalar_type(), "ring_reduce_scatter_ishmem", [&] {
        auto seed = queue.memcpy(input_bytes_ptr, input.data_ptr(), input_bytes);
        RingReduceScatterISHMEMKernel<scalar_t> kernel{reinterpret_cast<scalar_t*>(input_bytes_ptr),
                                                       reinterpret_cast<scalar_t*>(acc_bytes),
                                                       output.data_ptr<scalar_t>(),
                                                       allocation.pad,
                                                       allocation.tag_buf,
                                                       link,
                                                       static_cast<int64_t>(input_bytes),
                                                       output.numel(),
                                                       elements_per_wg,
                                                       static_cast<int32_t>(rank),
                                                       static_cast<int32_t>(world_size),
                                                       num_wg,
                                                       tag};
        auto event = queue.submit([&](sycl::handler& cgh) {
            cgh.depends_on(seed);
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(threads)),
                                               sycl::range<1>(static_cast<size_t>(threads))),
                             kernel);
        });
        event.wait_and_throw();
    });
    return output;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "ring_reduce_scatter_ishmem(Tensor input, Tensor(a!) output, int rank, "
        "int world_size, int[] rdma_edges) -> "
        "Tensor(a!)");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("ring_reduce_scatter_ishmem", TORCH_FN(deep_symm::ring_ishmem::ring_reduce_scatter_ishmem));
}
