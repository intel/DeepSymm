#pragma once

#include <kernels/common.hpp>

#ifndef TEST_WRAPPER_BIAS
#define TEST_WRAPPER_BIAS 0
#endif

namespace test_xpu {

template <int kBias>
struct WrapperIncrement {
    int* output;
    int input;

    inline void operator()(sycl::nd_item<1> item) const {
        if (item.get_global_id(0) == 0)
            output[0] = input + kBias;
    }
};

}  // namespace test_xpu

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>))
void template_wrapper_increment_kernel(int* output, const int input) {
    test_xpu::WrapperIncrement<TEST_WRAPPER_BIAS>{output, input}(
        sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
