#pragma once

#include <kernels/common.hpp>

#include <test_xpu/detail/tracked_offset.hpp>

TEST_XPU_KERNEL
void tracked_vector_add_kernel(const float* lhs, const float* rhs, float* output, int count) {
    const int index = test_xpu::get_global_index();
    if (index < count)
        output[index] = lhs[index] + rhs[index] + static_cast<float>(kTrackedOffset);
}
