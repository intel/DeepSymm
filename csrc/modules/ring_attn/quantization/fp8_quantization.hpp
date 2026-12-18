#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>

#include "cutlass/cutlass.h"
#include "cute/config.hpp"
#include <sycl/sycl.hpp>
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"

namespace deep_symm::quantization::fp8 {

class AmaxQKVKernel;
class QuantizeQKVKernel;

using SyclBf16 = sycl::ext::oneapi::bfloat16;
using SyclFp8E4M3 = sycl::ext::oneapi::experimental::fp8_e4m3;

CUTLASS_DEVICE
uint8_t to_e4m3_hw(SyclBf16 value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(XPU_ENABLED_XE3P)
    uint16_t const magnitude = sycl::bit_cast<uint16_t>(value) & 0x7fff;
    if (magnitude <= 0x43e0) {
        sycl::half const input = static_cast<sycl::half>(value);
        uint8_t output;
        asm("{\n"
                ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
                ".decl OUT_B v_type=G type=B num_elts=32 alias=<%0,0>\n"
                "fcvt (M1_NM, 32) OUT_B(0,0)<1> IN_HF(0,0)<1;1,0>\n"
                "}\n"
                : "=rw"(output)
                : "rw"(input));
        return output;
    }
#endif
    return static_cast<uint8_t>(SyclFp8E4M3(value).vals[0]);
}

CUTLASS_DEVICE
uint32_t quantize_bf16x4_e4m3(uint64_t source, SyclBf16 inverse) {
    uint32_t packed = 0;
    CUTE_UNROLL
    for (int offset = 0; offset < 4; ++offset) {
        SyclBf16 const value =
            sycl::bit_cast<SyclBf16>(uint16_t(source >> (offset * 16)));
        packed |= uint32_t(to_e4m3_hw(SyclBf16(value * inverse))) <<
                  (offset * 8);
    }
    return packed;
}

inline float bf16_bits_to_float(uint32_t bits) {
    uint32_t fp32_bits = bits << 16;
    float value;
    std::memcpy(&value, &fp32_bits, sizeof(value));
    return value;
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, float, float, float>
quantize_qkv(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const c10::optional<at::Tensor>& k_output,
                         const c10::optional<at::Tensor>& v_output, sycl::queue& queue) {
    auto fp8_options = q.options().dtype(at::kFloat8_e4m3fn);
    at::Tensor q_quant = at::empty(q.sizes(), fp8_options);
    at::Tensor k_quant = k_output.has_value() ? *k_output : at::empty(k.sizes(), fp8_options);
    at::Tensor v_quant = v_output.has_value() ? *v_output : at::empty(v.sizes(), fp8_options);

    auto validate_output = [&](const at::Tensor& output, const at::Tensor& input,
                                                         const char* name) {
        TORCH_CHECK(output.device() == input.device() &&
                                        output.scalar_type() == at::kFloat8_e4m3fn &&
                                        output.is_contiguous() && output.sizes() == input.sizes(),
                                name, " must be contiguous E4M3 with the input shape and device");
    };
    validate_output(q_quant, q, "q output");
    validate_output(k_quant, k, "k output");
    validate_output(v_quant, v, "v output");

    at::Tensor amax_bits = at::zeros({3}, q.options().dtype(at::kInt));
    auto* maxima = reinterpret_cast<uint32_t*>(amax_bits.data_ptr<int>());
    auto const* q_src = reinterpret_cast<uint16_t const*>(q.data_ptr());
    auto const* k_src = reinterpret_cast<uint16_t const*>(k.data_ptr());
    auto const* v_src = reinterpret_cast<uint16_t const*>(v.data_ptr());
    int64_t const q_size = q.numel();
    int64_t const k_size = k.numel();
    int64_t const v_size = v.numel();
        int64_t const max_size = std::max({q_size, k_size, v_size});
        constexpr size_t kLocalSize = 256;
        constexpr int kValuesPerWorkItem = 8;
        size_t const reduction_items = size_t(
                (max_size + kValuesPerWorkItem - 1) / kValuesPerWorkItem);
        size_t const reduction_global =
                (reduction_items + kLocalSize - 1) / kLocalSize * kLocalSize;

        queue.submit([&](sycl::handler& handler) {
            constexpr size_t kSubgroupSize = 32;
            constexpr size_t kSubgroups = kLocalSize / kSubgroupSize;
            sycl::local_accessor<uint16_t, 1> local_maxima(3 * kSubgroups, handler);
            namespace syclex = sycl::ext::oneapi::experimental;
            syclex::properties properties{syclex::sub_group_size<kSubgroupSize>};
            handler.parallel_for<AmaxQKVKernel>(
                    sycl::nd_range<1>(reduction_global, kLocalSize),
                    properties,
                    [=](sycl::nd_item<1> item) {
                        size_t const local_id = item.get_local_linear_id();
                        int64_t const begin =
                                int64_t(item.get_global_linear_id()) * kValuesPerWorkItem;
                        auto reduce_values = [&](uint16_t const* source, int64_t size) {
                            uint16_t maximum = 0;
                            CUTE_UNROLL
                            for (int offset = 0; offset < kValuesPerWorkItem; ++offset) {
                                int64_t const index = begin + offset;
                                if (index < size) {
                                    maximum = sycl::max(
                                            maximum, uint16_t(source[index] & 0x7fff));
                                }
                            }
                            return maximum;
                        };
                        uint16_t maxima_per_tensor[3] = {
                                reduce_values(q_src, q_size),
                                reduce_values(k_src, k_size),
                                reduce_values(v_src, v_size)};
                        auto subgroup = item.get_sub_group();
                        size_t const subgroup_id =
                                local_id / kSubgroupSize;
                        CUTE_UNROLL
                        for (int tensor = 0; tensor < 3; ++tensor) {
                            maxima_per_tensor[tensor] = sycl::reduce_over_group(
                                    subgroup, maxima_per_tensor[tensor],
                                    sycl::maximum<uint16_t>());
                            if (subgroup.get_local_linear_id() == 0) {
                                local_maxima[tensor * kSubgroups + subgroup_id] =
                                        maxima_per_tensor[tensor];
                            }
                        }
                        item.barrier(sycl::access::fence_space::local_space);

                        if (subgroup_id == 0) {
                            CUTE_UNROLL
                            for (int tensor = 0; tensor < 3; ++tensor) {
                                uint16_t maximum =
                                        local_id < kSubgroups
                                                ? local_maxima[tensor * kSubgroups + local_id]
                                                : uint16_t(0);
                                maximum = sycl::reduce_over_group(
                                        subgroup, maximum, sycl::maximum<uint16_t>());
                                if (local_id == 0) {
                                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                                     sycl::memory_scope::device,
                                                                     sycl::access::address_space::global_space>
                                            global_maximum(maxima[tensor]);
                                    global_maximum.fetch_max(maximum);
                                }
                            }
                        }
                    });
    });

    uint32_t host_maxima[3];
    queue.memcpy(host_maxima, maxima, sizeof(host_maxima)).wait();
    float scales[3];
    for (int index = 0; index < 3; ++index) {
        float const amax = bf16_bits_to_float(host_maxima[index]);
        TORCH_CHECK(std::isfinite(amax),
                                "pure FP8 ring attention requires finite Q/K/V values");
        scales[index] = amax > 0.0f ? amax / 448.0f : 1.0f;
    }

    auto* q_dst = reinterpret_cast<uint8_t*>(q_quant.data_ptr());
    auto* k_dst = reinterpret_cast<uint8_t*>(k_quant.data_ptr());
    auto* v_dst = reinterpret_cast<uint8_t*>(v_quant.data_ptr());
    SyclBf16 const q_inv(1.0f / scales[0]);
    SyclBf16 const k_inv(1.0f / scales[1]);
    SyclBf16 const v_inv(1.0f / scales[2]);
    size_t const conversion_items = size_t(
        (max_size + kValuesPerWorkItem - 1) / kValuesPerWorkItem);
    size_t const conversion_global =
        (conversion_items + kLocalSize - 1) / kLocalSize * kLocalSize;
    queue.parallel_for<QuantizeQKVKernel>(
        sycl::nd_range<1>(conversion_global, kLocalSize),
        [=](sycl::nd_item<1> item) {
        int64_t const group_begin = int64_t(item.get_group_linear_id()) *
                                    kLocalSize * kValuesPerWorkItem;
        auto convert = [&](uint16_t const* source, uint8_t* destination,
                                             int64_t size, SyclBf16 inverse) {
            CUTE_UNROLL
            for (int chunk = 0; chunk < 2; ++chunk) {
                int64_t const index = group_begin +
                    int64_t(chunk * kLocalSize + item.get_local_linear_id()) * 4;
                if (index + 4 <= size) {
                    uint64_t const values =
                        *reinterpret_cast<uint64_t const*>(source + index);
                    *reinterpret_cast<uint32_t*>(destination + index) =
                        quantize_bf16x4_e4m3(values, inverse);
                } else {
                    CUTE_UNROLL
                    for (int offset = 0; offset < 4; ++offset) {
                        if (index + offset < size) {
                            SyclBf16 const value = sycl::bit_cast<SyclBf16>(
                                source[index + offset]);
                            destination[index + offset] =
                                to_e4m3_hw(SyclBf16(value * inverse));
                        }
                    }
                }
            }
        };
        convert(q_src, q_dst, q_size, q_inv);
        convert(k_src, k_dst, k_size, k_inv);
        convert(v_src, v_dst, v_size, v_inv);
    });

    return {q_quant, k_quant, v_quant, scales[0], scales[1], scales[2]};
}

}  // namespace deep_symm::quantization::fp8