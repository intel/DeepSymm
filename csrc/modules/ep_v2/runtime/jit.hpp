#pragma once

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/pybind11.h>
#include <sycl/sycl.hpp>

#include <deep_jit/backend/xpu/backend.hpp>
#include <deep_jit/python_api.hpp>

#include "../device/common/compiled.hpp"
#include "device.hpp"

// Runtime JIT for EP v2 kernels, mirroring DeepEP's `csrc/runtime/jit.hpp` but
// targeting the DeepJIT XPU backend. A single process-local lazy runtime is
// shared by every kernel launch file; `init_jit` installs its factory and
// `get_jit()` (registered through DeepJIT) initializes it on first use.
namespace deep_symm::ep_v2 {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::XPU>> jit(nullptr);

inline sycl::ext::oneapi::experimental::architecture get_device_architecture() {
    namespace syclex = sycl::ext::oneapi::experimental;
    const auto& raw_device = deep_jit::xpu::get_current_sycl_device();
    return raw_device.get_info<syclex::info::device::architecture>();
}

inline std::string get_ep_v2_platform_flag(deep_jit::xpu::Device& device) {
    const auto arch = get_device_architecture();

    // Keep CRI explicit to avoid falling through to BMG defaults (`ri.ri`) on CRI.
    if (runtime::is_cri_arch(arch))
        return "-DEP_V2_PLATFORM=EP_V2_PLATFORM_CRI";

    // Battlemage variants (G21 / G31) are grouped under BMG tuning policy.
    if (runtime::is_bmg_arch(arch))
        return "-DEP_V2_PLATFORM=EP_V2_PLATFORM_BMG";

    throw std::runtime_error(
        "EP v2 JIT cannot map the current XPU device to an EP_V2_PLATFORM "
        "(name=\"" +
        device.get_prop().name + "\", device_id=\"" + device.get_prop().device_id + "\")");
}

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);

    // The device kernel headers live under `<library_root>/csrc/modules`, so the JIT
    // include root is `csrc/modules` and tracked angle-bracket includes use the
    // `ep_v2/` prefix (for example `<ep_v2/device/entries/ep/dispatch.hpp>`).
    const auto include_dir = library_root / "csrc" / "modules";
    const auto config = deep_jit::Config(library_root, "EP_V2", {}, {include_dir}, {"ep_v2/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::XPU>>([config] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::XPU>>(config);

        // Match the AOT extension's device compilation so the JIT-compiled
        // kernels behave identically. These flags participate in the cache key.
        const auto platform_flag = get_ep_v2_platform_flag(runtime->device);
        runtime->default_compiler_options.extra_build_flags.emplace_back(
            platform_flag == "-DEP_V2_PLATFORM=EP_V2_PLATFORM_CRI" ? "-cl-intel-512-GRF-per-thread" : "-cl-intel-256-GRF-per-thread");
        auto& sycl_flags = runtime->default_compiler_options.extra_sycl_flags;
        sycl_flags.emplace_back("-fsycl-default-sub-group-size=32");
        sycl_flags.emplace_back("-DUSE_XPU");
        sycl_flags.emplace_back("-DEP_NUM_TOPK_IDX_BITS=" + std::to_string(EP_NUM_TOPK_IDX_BITS));
        // Device asserts must stay enabled (the AOT build passes `-UNDEBUG`).
        sycl_flags.emplace_back("-UNDEBUG");
        sycl_flags.emplace_back("-Wno-deprecated-declarations");
        sycl_flags.emplace_back("-Wno-unused-variable");
        sycl_flags.emplace_back("-Wno-sign-compare");
        sycl_flags.emplace_back("-Wno-reorder");
        sycl_flags.emplace_back("-Wno-attributes");
        sycl_flags.emplace_back(platform_flag);

        // BF16/FP4 device code and SPIR-V named barriers need the matching
        // translator extensions that the AOT device-link step also enables.
        sycl_flags.emplace_back("-Xspirv-translator");
        sycl_flags.emplace_back(
            "-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,"
            "+SPV_INTEL_subgroup_matrix_multiply_accumulate,"
            "+SPV_KHR_bfloat16,+SPV_INTEL_float4");
        return runtime;
    });
}

inline void register_apis(pybind11::module_& module) {
    deep_jit::register_python_api(module, jit);
    module.def("init_jit", &init_jit);
}

}  // namespace deep_symm::ep_v2
