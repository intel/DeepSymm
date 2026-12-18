#pragma once

#include <cmath>
#include <cstdint>

#include <sycl/ext/intel/math.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <kernels/common.hpp>

// Each call below is resolved from a SYCL device library rather than lowered
// to a SPIR-V instruction: bfloat16 conversion, imf, and cmath.
// `TEST_NO_BF16` leaves out the bfloat16 conversion.
TEST_XPU_KERNEL
void device_lib_functions_kernel(const float* input, uint16_t* bf16_bits, float* saturated, float* erfc_values, int count) {
    const int index = test_xpu::get_global_index();
    if (index >= count)
        return;
    const float value = input[index];
#ifndef TEST_NO_BF16
    bf16_bits[index] = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(value));
#endif
    saturated[index] = sycl::ext::intel::math::saturate(value);
    erfc_values[index] = std::erfc(value);
}
