#pragma once

#include <kernels/common.hpp>

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<3>))
void linear_index_dim3_kernel(int* output, int num_values) {
    const auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const auto linear = static_cast<int>(item.get_global_linear_id());
    if (linear < num_values)
        output[linear] = linear;
}
