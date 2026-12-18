#include <torch/library.h>

#include "RingISHMEMCommon.hpp"

namespace deep_symm::ring_ishmem {
namespace {

// Signal slots and QPs are indexed by the work-group id.
struct RingAllgatherISHMEMKernel {
    const uint8_t* input;
    uint8_t* buffer;
    uint8_t* output;
    uint64_t* pad;
    uint64_t* tag_buf;
    RingLink link;
    int64_t shard_bytes;
    int64_t bytes_per_wg;
    int32_t rank;
    int32_t world_size;
    int32_t num_wg;
    uint64_t tag;

    void push(sycl::nd_item<1> item, int64_t offset, int64_t count, int32_t signal_slot) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const uint32_t qp = static_cast<uint32_t>(item.get_group(0));
        if (link.right_uses_nic) {
            copy_work_group(buffer + offset, output + offset, count, lid, local_size);
            sycl::group_barrier(item.get_group());
            ishmemx_putmem_nbi_work_group_qp(
                buffer + offset, buffer + offset, static_cast<size_t>(count), link.right, item.get_group(), qp);
            signal_nic(item, pad + signal_slot, tag_buf, tag, link.right, qp);
        } else {
            copy_work_group(buffer + offset, link.right_data + offset, count, lid, local_size, true);
            signal_direct(item, link.right_pad + signal_slot, tag);
            copy_work_group(buffer + offset, output + offset, count, lid, local_size);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t base = static_cast<int64_t>(wg) * bytes_per_wg;
        const int64_t count = std::max<int64_t>(0, std::min(bytes_per_wg, shard_bytes - base));

        const int64_t own_offset = static_cast<int64_t>(rank) * shard_bytes + base;
        if (link.right_uses_nic) {
            push(item, own_offset, count, wg);
        } else {
            copy_work_group(input + base, link.right_data + own_offset, count, lid, local_size, true);
            signal_direct(item, link.right_pad + wg, tag);
            copy_work_group(input + base, output + own_offset, count, lid, local_size);
        }

        for (int32_t step = 1; step < world_size; ++step) {
            if (link.left_uses_nic) {
                ishmemx_signal_wait_until_work_group_qp(
                    pad + (step - 1) * num_wg + wg, ISHMEM_CMP_GE, tag, link.right, item.get_group(), static_cast<uint32_t>(wg));
            } else if (lid == 0) {
                wait_for_signal(pad + (step - 1) * num_wg + wg, tag, false);
            }
            acquire_payload(item);

            const int32_t block = (rank - step + world_size) % world_size;
            const int64_t offset = static_cast<int64_t>(block) * shard_bytes + base;
            if (step < world_size - 1) {
                push(item, offset, count, step * num_wg + wg);
            } else {
                copy_work_group(buffer + offset, output + offset, count, lid, local_size);
            }
        }

        if (link.right_uses_nic) {
            ishmemx_quiet_work_group_qp(link.right, item.get_group(), static_cast<uint32_t>(wg));
        }
    }
};

}  // namespace

at::Tensor ring_allgather_ishmem(
    const at::Tensor& input_shard, at::Tensor output, int64_t rank, int64_t world_size, const std::vector<int64_t>& rdma_edges) {
    TORCH_CHECK(input_shard.is_xpu() && output.is_xpu(), "ring_allgather_ishmem: tensors must be XPU tensors");
    TORCH_CHECK(input_shard.is_contiguous(), "ring_allgather_ishmem: input_shard must be contiguous");
    TORCH_CHECK(output.is_contiguous(), "ring_allgather_ishmem: output must be contiguous");
    TORCH_CHECK(input_shard.scalar_type() == output.scalar_type(), "ring_allgather_ishmem: dtype mismatch");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_allgather_ishmem: invalid rank");
    TORCH_CHECK(world_size > 0, "ring_allgather_ishmem: world_size must be positive");
    TORCH_CHECK(output.numel() == input_shard.numel() * world_size,
                "ring_allgather_ishmem: output.numel() must equal input_shard.numel() * world_size");
    TORCH_CHECK(static_cast<int64_t>(rdma_edges.size()) == world_size, "ring_allgather_ishmem: rdma_edges must have one entry per rank");

    if (world_size == 1) {
        output.copy_(input_shard.reshape(output.sizes()));
        return output;
    }
    if (input_shard.numel() == 0) {
        return output;
    }

    const int device_index = input_shard.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    const size_t shard_bytes = static_cast<size_t>(input_shard.numel() * input_shard.element_size());
    const size_t total_bytes = shard_bytes * static_cast<size_t>(world_size);
    auto& allocation = runtime_state().allgather;
    ensure_allocation(allocation, total_bytes, world_size, queue);

    auto* buffer = static_cast<uint8_t*>(allocation.data);
    const RingLink link = build_ring_link(rank, world_size, rdma_edges, buffer, allocation.pad, "ring_allgather_ishmem");

    const int32_t threads = threads_per_work_group();
    int32_t num_wg = 1;
    int64_t bytes_per_wg = static_cast<int64_t>(shard_bytes);
    compute_launch(static_cast<int64_t>(shard_bytes),
                   threads,
                   16,
                   max_work_groups("RING_ISHMEM_ALLGATHER_MAX_WG", kDefaultRingWorkGroups),
                   num_wg,
                   bytes_per_wg);
    TORCH_CHECK(num_wg <= kMaxWorkGroups, "ring_allgather_ishmem: too many work groups");
    const uint64_t tag = next_tag(allocation);
    const int64_t local_offset = rank * static_cast<int64_t>(shard_bytes);
    sycl::event seed;
    if (link.right_uses_nic) {
        seed = queue.memcpy(buffer + local_offset, input_shard.data_ptr(), shard_bytes);
    }
    RingAllgatherISHMEMKernel kernel{static_cast<const uint8_t*>(input_shard.data_ptr()),
                                     buffer,
                                     static_cast<uint8_t*>(output.data_ptr()),
                                     allocation.pad,
                                     allocation.tag_buf,
                                     link,
                                     static_cast<int64_t>(shard_bytes),
                                     bytes_per_wg,
                                     static_cast<int32_t>(rank),
                                     static_cast<int32_t>(world_size),
                                     num_wg,
                                     tag};
    auto event = queue.submit([&](sycl::handler& cgh) {
        if (link.right_uses_nic) {
            cgh.depends_on(seed);
        }
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(threads)),
                                           sycl::range<1>(static_cast<size_t>(threads))),
                         kernel);
    });
    event.wait_and_throw();
    return output;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "ring_allgather_ishmem(Tensor input_shard, Tensor(a!) output, int rank, "
        "int world_size, int[] rdma_edges) -> "
        "Tensor(a!)");
    m.def("ring_ishmem_finalize() -> ()");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("ring_allgather_ishmem", TORCH_FN(deep_symm::ring_ishmem::ring_allgather_ishmem));
}

TORCH_LIBRARY_IMPL(deep_symm, CompositeImplicitAutograd, m) {
    m.impl("ring_ishmem_finalize", TORCH_FN(deep_symm::ring_ishmem::finalize));
}
