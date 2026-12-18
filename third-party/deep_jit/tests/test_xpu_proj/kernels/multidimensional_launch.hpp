#pragma once

#include <kernels/common.hpp>

// Encodes every work-item's group and local identifiers so that the host can
// verify how `grid_dim`/`block_dim` map onto SYCL's reversed range order
TEST_XPU_KERNEL
void multidimensional_launch_kernel(int* output, int num_groups_x, int num_groups_y,
                                    int block_x, int block_y, int block_z) {
    const auto item = test_xpu::get_item();
    const int group_x = static_cast<int>(item.get_group(2));
    const int group_y = static_cast<int>(item.get_group(1));
    const int group_z = static_cast<int>(item.get_group(0));
    const int local_x = static_cast<int>(item.get_local_id(2));
    const int local_y = static_cast<int>(item.get_local_id(1));
    const int local_z = static_cast<int>(item.get_local_id(0));

    const int group = (group_z * num_groups_y + group_y) * num_groups_x + group_x;
    const int local = (local_z * block_y + local_y) * block_x + local_x;
    const int index = group * (block_x * block_y * block_z) + local;
    output[index] = ((((group_z * 10 + group_y) * 10 + group_x) * 10 + local_z) * 10 + local_y) * 10 + local_x;
}
