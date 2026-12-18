#pragma once

#include <kernels/common.hpp>

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<2>))
void linear_index_dim2_kernel(int* output, int num_values) {
    const auto item = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
    const auto linear = static_cast<int>(item.get_global_linear_id());
    if (linear < num_values)
        output[linear] = linear;
}
