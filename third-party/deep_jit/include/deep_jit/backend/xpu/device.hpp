#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <sycl/sycl.hpp>

#include <c10/xpu/XPUFunctions.h>

#include <deep_jit/backend/xpu/driver.hpp>
#include <deep_jit/utils/exception.hpp>

namespace deep_jit::xpu {

// All JIT kernels are created in, and launched on, the PyTorch XPU context.
inline sycl::device& get_current_sycl_device() {
    return c10::xpu::get_raw_device(c10::xpu::current_device());
}

inline sycl::context& get_current_sycl_context() {
    return c10::xpu::get_device_context();
}

// Mirrors how the SYCL runtime chooses between the native and the fallback
// bfloat16 conversion device library: the Level Zero driver extension, or the
// device IDs the Level Zero adapter treats as natively supported
inline bool query_native_bf16_conversions(const sycl::device& device) {
    if (device.get_backend() != sycl::backend::ext_oneapi_level_zero)
        return false;

    driver::ensure_initialized();
    const auto ze_driver = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device.get_platform());
    uint32_t num_extensions = 0;
    if (driver::lazy_zeDriverGetExtensionProperties(ze_driver, &num_extensions, nullptr) == ZE_RESULT_SUCCESS) {
        std::vector<ze_driver_extension_properties_t> extensions(num_extensions);
        if (driver::lazy_zeDriverGetExtensionProperties(ze_driver, &num_extensions, extensions.data()) == ZE_RESULT_SUCCESS) {
            for (const auto& extension: extensions) {
                if (std::string_view(extension.name) == ZE_BFLOAT16_CONVERSIONS_EXT_NAME)
                    return true;
            }
        }
    }

    if (device.has(sycl::aspect::ext_intel_device_id)) {
        const auto device_id = device.get_info<sycl::ext::intel::info::device::device_id>();
        return (device_id & 0xfff) == 0x201 or (device_id & 0xff0) == 0xbd0;
    }
    return false;
}

struct DeviceProperties {
    std::string name;
    std::string driver_version;
    // PCI device ID, also the AOT target accepted by `ocloc -device`
    std::string device_id;
    int num_xe_cores = 0;
    int num_eus = 0;
    int num_max_threads_per_work_group = 0;
    int num_max_sub_group_size = 0;
    int64_t num_slm_bytes = 0;
    int64_t num_l2_cache_bytes = 0;
    int64_t num_total_global_mem_bytes = 0;
    int64_t clock_rate = 0;
    bool native_bf16_conversions = false;
};

class Device {
    DeviceProperties prop{};
    bool initialized = false;

public:
    const DeviceProperties& get_prop() {
        if (not initialized) {
            const auto& device = get_current_sycl_device();
            prop.name = device.get_info<sycl::info::device::name>();
            prop.driver_version = device.get_info<sycl::info::device::driver_version>();
            prop.num_max_threads_per_work_group =
                static_cast<int>(device.get_info<sycl::info::device::max_work_group_size>());
            prop.num_slm_bytes =
                static_cast<int64_t>(device.get_info<sycl::info::device::local_mem_size>());
            prop.num_l2_cache_bytes =
                static_cast<int64_t>(device.get_info<sycl::info::device::global_mem_cache_size>());
            prop.num_total_global_mem_bytes =
                static_cast<int64_t>(device.get_info<sycl::info::device::global_mem_size>());
            prop.clock_rate =
                static_cast<int64_t>(device.get_info<sycl::info::device::max_clock_frequency>()) * 1000000;

            const auto sub_group_sizes = device.get_info<sycl::info::device::sub_group_sizes>();
            DJ_HOST_ASSERT(not sub_group_sizes.empty(), "XPU device reported no sub-group size");
            prop.num_max_sub_group_size = static_cast<int>(std::ranges::max(sub_group_sizes));

            if (device.has(sycl::aspect::ext_intel_device_id)) {
                prop.device_id = std::format(
                    "0x{:04x}", device.get_info<sycl::ext::intel::info::device::device_id>());
            }
            if (device.has(sycl::aspect::ext_intel_gpu_slices) and
                device.has(sycl::aspect::ext_intel_gpu_subslices_per_slice)) {
                prop.num_xe_cores = static_cast<int>(
                    device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                    device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
            }
            if (device.has(sycl::aspect::ext_intel_gpu_eu_count)) {
                prop.num_eus = static_cast<int>(
                    device.get_info<sycl::ext::intel::info::device::gpu_eu_count>());
            }
            prop.native_bf16_conversions = query_native_bf16_conversions(device);
            initialized = true;
        }
        return prop;
    }

    const std::string& get_name() { return get_prop().name; }

    // Xe-cores (sub-slices) are the closest analogue of a CUDA SM
    int get_num_xe_cores() { return get_prop().num_xe_cores; }

    int get_num_sms() { return get_num_xe_cores(); }

    int get_num_eus() { return get_prop().num_eus; }

    int get_max_work_group_size() { return get_prop().num_max_threads_per_work_group; }

    int get_max_sub_group_size() { return get_prop().num_max_sub_group_size; }

    int64_t get_num_slm_bytes() { return get_prop().num_slm_bytes; }

    int64_t get_num_l2_cache_bytes() { return get_prop().num_l2_cache_bytes; }

    int64_t get_num_total_global_mem_bytes() { return get_prop().num_total_global_mem_bytes; }

    int64_t get_clock_rate() { return get_prop().clock_rate; }

    // Whether the native bfloat16 conversion device library can be linked
    bool supports_native_bf16_conversions() { return get_prop().native_bf16_conversions; }

    // AOT target for `ocloc -device`, e.g. `0x0bd5` for Ponte Vecchio
    const std::string& get_arch() { return get_prop().device_id; }
};

}  // namespace deep_jit::xpu
