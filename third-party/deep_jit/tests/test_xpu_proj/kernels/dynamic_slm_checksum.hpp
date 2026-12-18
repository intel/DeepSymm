#pragma once

#include <kernels/common.hpp>

TEST_XPU_KERNEL
void dynamic_slm_checksum_kernel(
    uint32_t* output,
    uint32_t num_bytes,
    sycl::ext::oneapi::experimental::work_group_memory<uint8_t[]> slm) {
    const auto item = test_xpu::get_item();
    const auto local_index = static_cast<uint32_t>(item.get_local_id(2));
    const auto local_size = static_cast<uint32_t>(item.get_local_range(2));
    auto* bytes = slm.get_multi_ptr().get();

    for (uint32_t offset = local_index; offset < num_bytes; offset += local_size)
        bytes[offset] = static_cast<uint8_t>(offset);
    sycl::group_barrier(item.get_group());

    if (local_index == 0) {
        uint32_t checksum = 0;
        for (uint32_t offset = 0; offset < num_bytes; ++ offset)
            checksum += bytes[offset];
        output[0] = num_bytes;
        output[1] = checksum;
    }
}
