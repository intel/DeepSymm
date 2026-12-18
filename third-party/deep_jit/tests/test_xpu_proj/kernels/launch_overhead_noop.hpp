#pragma once

#include <kernels/common.hpp>

TEST_XPU_KERNEL
void launch_overhead_noop_kernel(int* output, int value) {
    if (value != 0)
        output[0] = value;
}
