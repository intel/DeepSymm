#pragma once

#include <kernels/common.hpp>

#ifndef TEST_FLOAT_VALUE
#define TEST_FLOAT_VALUE 0.0f
#endif

TEST_XPU_KERNEL
void generated_float_literal_kernel(float* output) {
    output[0] = TEST_FLOAT_VALUE;
}
