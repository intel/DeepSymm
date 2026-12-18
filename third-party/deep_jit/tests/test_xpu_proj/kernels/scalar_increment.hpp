#pragma once

#include <kernels/common.hpp>

#ifndef TEST_BIAS
#define TEST_BIAS 0
#endif

TEST_XPU_KERNEL
void scalar_increment_kernel(int* output, int input) {
    output[0] = input + TEST_BIAS;
}
