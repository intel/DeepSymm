#pragma once

#include <kernels/common.hpp>

#ifdef TEST_WIDE_ARGUMENT
using TestArgument = int64_t;
#else
using TestArgument = int32_t;
#endif

TEST_XPU_KERNEL
void macro_selected_argument_kernel(int64_t* output, TestArgument input) {
    output[0] = static_cast<int64_t>(input);
}
