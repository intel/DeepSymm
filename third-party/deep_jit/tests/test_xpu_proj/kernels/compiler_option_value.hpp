#pragma once

#include <kernels/common.hpp>

#ifndef TEST_COMPILER_OPTION
#define TEST_COMPILER_OPTION 0
#endif

TEST_XPU_KERNEL
void compiler_option_value_kernel(int* output) {
    output[0] = TEST_COMPILER_OPTION;
}
