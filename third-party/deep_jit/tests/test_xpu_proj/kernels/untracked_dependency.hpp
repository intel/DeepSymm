#pragma once

#include <kernels/common.hpp>
#include <third_party/dependency_value.hpp>

TEST_XPU_KERNEL
void untracked_dependency_kernel(int* output) {
    output[0] = kThirdPartyValue;
}
