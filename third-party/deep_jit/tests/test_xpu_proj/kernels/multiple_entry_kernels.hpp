#pragma once

#include <kernels/common.hpp>

TEST_XPU_KERNEL
void first_entry_kernel(int* output) {
    output[0] = 1;
}

TEST_XPU_KERNEL
void second_entry_kernel(int* output) {
    output[0] = 2;
}
