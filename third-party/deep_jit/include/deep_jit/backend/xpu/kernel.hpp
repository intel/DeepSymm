#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/device.hpp>
#include <deep_jit/backend/xpu/driver.hpp>
#include <deep_jit/backend/xpu/options.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/no_ref_ptr.hpp>

namespace deep_jit::xpu {

template <typename T>
inline void set_kernel_arg(sycl::handler& handler, const int index, const T& value) {
    DJ_STATIC_ASSERT((not std::is_base_of_v<NoRefPtr, std::decay_t<T>>),
                     "NoRefPtr kernel arguments are not supported by the XPU backend");
    handler.set_arg(index, value);
}

inline std::string get_module_build_log(const ze_module_build_log_handle_t build_log) {
    if (build_log == nullptr)
        return "unavailable";

    size_t num_bytes = 0;
    if (driver::lazy_zeModuleBuildLogGetString(build_log, &num_bytes, nullptr) != ZE_RESULT_SUCCESS)
        return "unavailable";

    std::string log(num_bytes, '\0');
    if (driver::lazy_zeModuleBuildLogGetString(build_log, &num_bytes, log.data()) != ZE_RESULT_SUCCESS)
        return "unavailable";
    if (const auto end = log.find('\0'); end != std::string::npos)
        log.resize(end);
    return log;
}

// Compiles SYCL source into a SPIR-V module with `sycl_ext_oneapi_kernel_compiler`,
// so that the result is cached and loaded like an externally compiled one.
// NOTES: the bundle is released here on purpose, as the DPC++ runtime aborts in
// ProgramManager::removeImages() if one is alive during static destruction
inline std::string compile_sycl_source_to_spirv(const std::string& source,
                                                const std::string& kernel_name,
                                                const std::vector<std::string>& build_options) {
    namespace syclexp = sycl::ext::oneapi::experimental;

    auto& device = get_current_sycl_device();
    DJ_HOST_ASSERT(device.ext_oneapi_can_build(syclexp::source_language::sycl),
                   "the SYCL runtime does not support building SYCL source for this device");

    std::vector<std::byte> content;
    try {
        auto source_bundle = syclexp::create_kernel_bundle_from_source(
            get_current_sycl_context(), syclexp::source_language::sycl, source);
        auto executable_bundle = syclexp::build(
            source_bundle, std::vector{device},
            syclexp::properties{syclexp::build_options{build_options}});
        DJ_HOST_ASSERT(executable_bundle.ext_oneapi_has_kernel(kernel_name),
                       "XPU kernel {} was not found in the compiled source", kernel_name);

        int num_images = 0;
        for (const auto& image: executable_bundle) {
            content = image.ext_oneapi_get_backend_content();
            num_images += 1;
        }
        DJ_HOST_ASSERT(num_images == 1,
                       "expected exactly one device image for XPU kernel {}, found {}",
                       kernel_name, num_images);
    } catch (const sycl::exception& exception) {
        DJ_PANIC("the SYCL kernel compiler failed for kernel {}: {}", kernel_name, exception.what());
    }

    // The backend content is backend defined, so check the little endian SPIR-V
    // magic. A program that the SYCL runtime links with separate device
    // library images, e.g. bfloat16 conversions without `link_device_libs`,
    // has no backend content at all.
    const auto* bytes = reinterpret_cast<const unsigned char*>(content.data());
    DJ_HOST_ASSERT((content.size() > 4 and bytes[0] == 0x03 and bytes[1] == 0x02 and
                    bytes[2] == 0x23 and bytes[3] == 0x07),
                   "the SYCL kernel compiler did not produce a SPIR-V module for XPU kernel {} "
                   "({} bytes; a kernel that needs a runtime-linked device library such as "
                   "bfloat16 conversions requires `link_device_libs`)",
                   kernel_name, content.size());
    return std::string(reinterpret_cast<const char*>(content.data()), content.size());
}

// Immutable XPU kernel handles with shared ownership. The Level Zero module and
// kernel are owned by the SYCL interoperability objects, so they are released
// when the last shared owner is destroyed.
class Kernel {
public:
    std::string name;
    int num_args = 0;
    std::optional<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
    std::optional<sycl::kernel> kernel;

    Kernel(std::string name,
           sycl::kernel_bundle<sycl::bundle_state::executable> bundle,
           sycl::kernel kernel)
        : name(std::move(name)), bundle(std::move(bundle)), kernel(std::move(kernel)) {
        num_args = static_cast<int>(this->kernel->get_info<sycl::info::kernel::num_args>());
    }

    ~Kernel() { unload(); }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    Kernel(Kernel&&) = delete;
    Kernel& operator=(Kernel&&) = delete;

    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_load_time = debug or env.get<bool>("JIT_PRINT_LOAD_TIME", false);
        const auto start_time = print_load_time ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};

        auto loaded = load_from_binary(dir, debug);

        if (print_load_time) {
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start_time;
            std::fputs(std::format("Load time ({}): {:.2f} ms\n", dir.string(), elapsed.count()).c_str(), stdout);
        }
        return loaded;
    }

    static std::shared_ptr<Kernel> load_from_binary(const std::filesystem::path& dir, const bool debug) {
        struct ModuleInputs {
            bool is_native = false;
            std::filesystem::path binary_path;
            std::string binary;
            std::string build_flags;
        };
        auto module_inputs = run_in_iothread([dir] {
            const auto native_path = dir / "kernel.bin";
            const auto spirv_path = dir / "kernel.spv";
            const bool is_native = std::filesystem::is_regular_file(native_path);
            const auto binary_path = is_native ? native_path : spirv_path;
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(binary_path),
                           "missing XPU device binary: {}", spirv_path.string());
            auto binary = read_bytes(binary_path);
            DJ_HOST_ASSERT(not binary.empty(), "empty XPU device binary: {}", binary_path.string());
            const auto build_flags_path = dir / "build_flags.txt";
            const auto build_flags = std::filesystem::is_regular_file(build_flags_path)
                ? read(build_flags_path)
                : std::string();
            return ModuleInputs{is_native, binary_path, std::move(binary), std::move(build_flags)};
        });
        if (debug)
            std::fputs(std::format("Loading XPU binary: {}\n", module_inputs.binary_path.string()).c_str(), stdout);

        // Create the Level Zero module in the PyTorch XPU context
        driver::ensure_initialized();
        const auto ze_device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
            get_current_sycl_device());
        auto& context = get_current_sycl_context();
        const auto ze_context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(context);

        ze_module_desc_t module_description{};
        module_description.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        module_description.format = module_inputs.is_native ? ZE_MODULE_FORMAT_NATIVE : ZE_MODULE_FORMAT_IL_SPIRV;
        module_description.inputSize = module_inputs.binary.size();
        module_description.pInputModule = reinterpret_cast<const uint8_t*>(module_inputs.binary.data());
        module_description.pBuildFlags = module_inputs.build_flags.c_str();

        ze_module_handle_t module_handle{};
        ze_module_build_log_handle_t build_log{};
        const auto build_result = driver::lazy_zeModuleCreate(
            ze_context, ze_device, &module_description, &module_handle, &build_log);
        if (build_result != ZE_RESULT_SUCCESS) {
            const auto log = get_module_build_log(build_log);
            if (build_log != nullptr)
                driver::lazy_zeModuleBuildLogDestroy(build_log);
            DJ_PANIC("failed to build XPU module {} with Level Zero error {} ({}):\n{}",
                     module_inputs.binary_path.string(),
                     static_cast<int>(build_result),
                     driver::get_ze_result_name(build_result),
                     log);
        }
        if (build_log != nullptr)
            driver::lazy_zeModuleBuildLogDestroy(build_log);

        // Resolve the single kernel of the module and hand both over to SYCL
        ze_kernel_handle_t kernel_handle{};
        std::string kernel_name;
        try {
            uint32_t num_kernels = 0;
            DJ_ZE_CHECK(driver::lazy_zeModuleGetKernelNames(module_handle, &num_kernels, nullptr));
            DJ_HOST_ASSERT(num_kernels > 0, "expected at least one kernel in {}", module_inputs.binary_path.string());

            std::vector<const char*> kernel_names(num_kernels);
            DJ_ZE_CHECK(driver::lazy_zeModuleGetKernelNames(module_handle, &num_kernels, kernel_names.data()));

            auto pick_kernel_name = [&]() -> std::string {
                if (num_kernels == 1) {
                    DJ_HOST_ASSERT(kernel_names.front() != nullptr, "Level Zero returned a null kernel name");
                    return kernel_names.front();
                }

                std::vector<std::string> names;
                names.reserve(num_kernels);
                for (const auto* ptr: kernel_names) {
                    DJ_HOST_ASSERT(ptr != nullptr, "Level Zero returned a null kernel name");
                    names.emplace_back(ptr);
                }

                std::vector<std::string> sycl_kernel_names;
                for (const auto& value: names) {
                    if (value.rfind("__sycl_kernel_", 0) == 0)
                        sycl_kernel_names.push_back(value);
                }
                if (sycl_kernel_names.size() == 1)
                    return sycl_kernel_names.front();

                std::string names_joined;
                for (size_t i = 0; i < names.size(); ++ i) {
                    if (i > 0)
                        names_joined += ", ";
                    names_joined += names[i];
                }
                DJ_PANIC("expected exactly one kernel in {}, found {} ({})",
                         module_inputs.binary_path.string(), num_kernels, names_joined);
            };
            kernel_name = pick_kernel_name();

            ze_kernel_desc_t kernel_description{};
            kernel_description.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
            kernel_description.flags = ZE_KERNEL_FLAG_FORCE_RESIDENCY;
            kernel_description.pKernelName = kernel_name.c_str();
            DJ_ZE_CHECK(driver::lazy_zeKernelCreate(module_handle, &kernel_description, &kernel_handle));
        } catch (...) {
            driver::lazy_zeModuleDestroy(module_handle);
            throw;
        }

        std::shared_ptr<Kernel> loaded;
        try {
            auto kernel_bundle = sycl::make_kernel_bundle<
                sycl::backend::ext_oneapi_level_zero, sycl::bundle_state::executable>(
                {module_handle, sycl::ext::oneapi::level_zero::ownership::transfer}, context);
            auto sycl_kernel = sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
                {kernel_bundle, kernel_handle, sycl::ext::oneapi::level_zero::ownership::transfer},
                context);
            loaded = std::make_shared<Kernel>(kernel_name, std::move(kernel_bundle), std::move(sycl_kernel));
        } catch (const sycl::exception& exception) {
            driver::lazy_zeKernelDestroy(kernel_handle);
            driver::lazy_zeModuleDestroy(module_handle);
            DJ_PANIC("failed to import XPU kernel {}: {}", kernel_name, exception.what());
        }
        return loaded;
    }

    template <typename... Args>
    void launch(const LaunchOptions& launch_options, const Args&... args) const {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        // Checks
        DJ_HOST_ASSERT(kernel.has_value(), "kernel must be loaded before launch");
        DJ_HOST_ASSERT(launch_options.num_slm_bytes.has_value(), "XPU shared local memory size must be specified");
        DJ_HOST_ASSERT(launch_options.grid_dim.has_value(), "XPU grid dimension must be specified");
        DJ_HOST_ASSERT(launch_options.block_dim.has_value(), "XPU block dimension must be specified");
        DJ_HOST_ASSERT(*launch_options.num_slm_bytes >= 0, "XPU shared local memory size must not be negative");
        DJ_HOST_ASSERT(launch_options.grid_dim->x > 0 and launch_options.grid_dim->y > 0 and launch_options.grid_dim->z > 0,
                       "XPU grid dimensions must be positive");
        DJ_HOST_ASSERT(launch_options.block_dim->x > 0 and launch_options.block_dim->y > 0 and launch_options.block_dim->z > 0,
                       "XPU block dimensions must be positive");
        DJ_HOST_ASSERT(not launch_options.stream.has_value() or *launch_options.stream != nullptr,
                       "XPU stream must not be null");

        const auto num_slm_bytes = *launch_options.num_slm_bytes;
        const int num_launch_args = sizeof...(Args) + (num_slm_bytes > 0 ? 1 : 0);
        DJ_HOST_ASSERT(num_launch_args == num_args,
                       "XPU kernel {} expects {} arguments but {} were given",
                       name, num_args, num_launch_args);

        const int num_dims = launch_options.num_dims.value_or(3);
        DJ_HOST_ASSERT(num_dims == 1 or num_dims == 2 or num_dims == 3,
                       "XPU launch dimension must be 1, 2, or 3, got {}", num_dims);
        const bool cooperative = launch_options.cooperative.value_or(false);

        const auto& grid_dim = *launch_options.grid_dim;
        const auto& block_dim = *launch_options.block_dim;

        sycl::queue& queue = launch_options.stream
            ? **launch_options.stream
            : c10::xpu::getCurrentXPUStream().queue();

        try {
            // SYCL ranges are ordered from the slowest to the fastest dimension,
            // so the CUDA-order x component always maps to the last range index
            if (num_dims == 1) {
                const sycl::nd_range<1> nd_range(
                    sycl::range<1>(static_cast<size_t>(grid_dim.x) * block_dim.x),
                    sycl::range<1>(block_dim.x));
                submit_launch(queue, nd_range, cooperative, num_slm_bytes, args...);
            } else if (num_dims == 2) {
                const sycl::nd_range<2> nd_range(
                    sycl::range<2>(static_cast<size_t>(grid_dim.y) * block_dim.y,
                                   static_cast<size_t>(grid_dim.x) * block_dim.x),
                    sycl::range<2>(block_dim.y, block_dim.x));
                submit_launch(queue, nd_range, cooperative, num_slm_bytes, args...);
            } else {
                const sycl::nd_range<3> nd_range(
                    sycl::range<3>(static_cast<size_t>(grid_dim.z) * block_dim.z,
                                   static_cast<size_t>(grid_dim.y) * block_dim.y,
                                   static_cast<size_t>(grid_dim.x) * block_dim.x),
                    sycl::range<3>(block_dim.z, block_dim.y, block_dim.x));
                submit_launch(queue, nd_range, cooperative, num_slm_bytes, args...);
            }
            if (launch_options.launch_blocking.value_or(false))
                queue.wait_and_throw();
        } catch (const sycl::exception& exception) {
            DJ_PANIC("failed to launch XPU kernel {}: {}", name, exception.what());
        }
    }

private:
    // Binds the explicit arguments, appends the optional dynamic shared local
    // memory as the trailing argument, and submits the loaded kernel over the
    // given range. A cooperative launch adds the `use_root_sync` property
    // through `launch_config`, so that the kernel can synchronize across the
    // whole launch via `get_root_group()`.
    template <int Dims, typename... Args>
    void submit_launch(sycl::queue& queue, const sycl::nd_range<Dims>& nd_range,
                       const bool cooperative, const int num_slm_bytes, const Args&... args) const {
        namespace syclex = sycl::ext::oneapi::experimental;
        queue.submit([&](sycl::handler& handler) {
            int index = 0;
            (set_kernel_arg(handler, index ++, args), ...);
            if (num_slm_bytes > 0) {
                syclex::work_group_memory<uint8_t[]> slm(
                    static_cast<size_t>(num_slm_bytes), handler);
                handler.set_arg(index, slm);
            }
            if (cooperative) {
                syclex::nd_launch(
                    handler,
                    syclex::launch_config(nd_range, syclex::properties{syclex::use_root_sync}),
                    *kernel);
            } else {
                handler.parallel_for(nd_range, *kernel);
            }
        });
    }

public:
    void unload() noexcept {
        kernel.reset();
        bundle.reset();
    }
};

}  // namespace deep_jit::xpu
