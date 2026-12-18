#pragma once

#include <sycl/sycl.hpp>

namespace test_xpu {

namespace syclex = sycl::ext::oneapi::experimental;

inline auto get_item() {
    return sycl::ext::oneapi::this_work_item::get_nd_item<3>();
}

inline int get_global_index() {
    return static_cast<int>(get_item().get_global_id(2));
}

}  // namespace test_xpu

// DeepJIT always launches a three-dimensional range, so every test kernel is
// declared as a free function kernel over `nd_range<3>`
#define TEST_XPU_KERNEL \
    extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((sycl::ext::oneapi::experimental::nd_range_kernel<3>))
