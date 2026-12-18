#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include <deep_jit/backend/xpu/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit::xpu {

// CUDA-style launch geometry; SYCL's reversed range order is applied at launch
struct Dim3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;

    constexpr Dim3() = default;

    constexpr Dim3(const uint32_t x, const uint32_t y = 1, const uint32_t z = 1)
        : x(x), y(y), z(z) {}
};

// Per-compile SYCL compiler options. Unset fields inherit from backend defaults.
struct CompilerOptions {
    std::optional<std::string> optimize_level;
    std::optional<bool> fast_math;
    std::optional<bool> debug_info;
    std::optional<bool> dump_llvm_ir;

    // Compile in-process with `sycl_ext_oneapi_kernel_compiler` instead of
    // driving `icpx` as an external command
    std::optional<bool> use_kernel_compiler;

    // The extension has no kernel enumeration API, so the kernel to retrieve
    // must be named; required when `use_kernel_compiler` is set
    std::optional<std::string> kernel_name;

    // Compile the SPIR-V module to a native binary with `ocloc` instead of
    // letting the Level Zero driver compile it at load time
    std::optional<bool> aot;
    std::optional<std::string> arch;

    // 256 registers per thread instead of the default 128
    std::optional<bool> large_grf;

    // Link the SYCL device libraries (C runtime, cmath, imf, bfloat16, ...)
    // into the module like `icpx -fsycl` does for host+device builds; with
    // `-fsycl-device-only` their functions are otherwise left unresolved
    std::optional<bool> link_device_libs;

    // `native` or `fallback` bfloat16 conversion device library
    std::optional<std::string> bf16_device_lib;

    // Additional user-provided LLVM bitcode device libraries (.bc), linked as
    // `-Xclang -mlink-builtin-bitcode -Xclang <path>`. Environment form:
    // JIT_SYCL_USER_DEVICE_LIBS as a colon-separated path list.
    std::optional<std::vector<std::string>> user_device_libs;

    std::optional<std::vector<std::string>> sycl_flags;
    std::optional<std::vector<std::string>> ocloc_flags;
    std::optional<std::vector<std::string>> build_flags;
    std::optional<std::vector<std::string>> ext_build_options;

    std::vector<std::string> extra_sycl_flags;
    std::vector<std::string> extra_ocloc_flags;
    std::vector<std::string> extra_build_flags;
    std::vector<std::string> extra_ext_build_options;

    static CompilerOptions default_options(const Env& env, Device& device) {
        const bool debug = env.get<bool>("JIT_DEBUG", false);
        return {
            .optimize_level = "3",
            .fast_math = false,
            .debug_info = debug or env.get<bool>("JIT_KERNEL_DEBUG_INFO", false),
            .dump_llvm_ir = debug or env.get<bool>("JIT_DUMP_ASM", false),
            .use_kernel_compiler = env.get<bool>("JIT_SYCL_EXT_KERNEL_COMPILER", false),
            .kernel_name = std::nullopt,
            .aot = env.get<bool>("JIT_AOT", false),
            .arch = device.get_arch(),
            .large_grf = env.get<bool>("JIT_LARGE_GRF", false),
            .link_device_libs = env.get<bool>("JIT_SYCL_LINK_DEVICE_LIBS", true),
            .bf16_device_lib = env.get<std::string>("JIT_SYCL_BF16_DEVICE_LIB")
                .value_or(device.supports_native_bf16_conversions() ? "native" : "fallback"),
            .user_device_libs = [&env]() -> std::optional<std::vector<std::string>> {
                const auto list = env.get<std::string>("JIT_SYCL_USER_DEVICE_LIBS");
                if (not list or list->empty())
                    return std::nullopt;
                std::vector<std::string> values;
                size_t begin = 0;
                while (true) {
                    const auto end = list->find(':', begin);
                    const auto item = list->substr(begin, end - begin);
                    DJ_HOST_ASSERT(not item.empty(),
                                   "JIT_SYCL_USER_DEVICE_LIBS contains an empty path: {}", list.value());
                    values.emplace_back(item);
                    if (end == std::string::npos)
                        break;
                    begin = end + 1;
                }
                return values;
            }(),
            .sycl_flags = std::vector<std::string> {
                std::format("-std=c++{}", env.get<int>("JIT_CPP_STANDARD", 20)),
                "-fsycl",
                "-fsycl-device-only",
                "-fsycl-device-obj=spirv",
                "-fno-sycl-instrument-device-code",
            },
            .ocloc_flags = std::vector<std::string>{},
            .build_flags = std::vector<std::string>{},
            .ext_build_options = std::vector<std::string>{},
        };
    }

    [[nodiscard]] CompilerOptions override_with(const CompilerOptions& overrides) const {
        CompilerOptions result = *this;
        if (overrides.optimize_level)
            result.optimize_level = overrides.optimize_level;
        if (overrides.fast_math)
            result.fast_math = overrides.fast_math;
        if (overrides.debug_info)
            result.debug_info = overrides.debug_info;
        if (overrides.dump_llvm_ir)
            result.dump_llvm_ir = overrides.dump_llvm_ir;
        if (overrides.use_kernel_compiler)
            result.use_kernel_compiler = overrides.use_kernel_compiler;
        if (overrides.kernel_name)
            result.kernel_name = overrides.kernel_name;
        if (overrides.aot)
            result.aot = overrides.aot;
        if (overrides.arch)
            result.arch = overrides.arch;
        if (overrides.large_grf)
            result.large_grf = overrides.large_grf;
        if (overrides.link_device_libs)
            result.link_device_libs = overrides.link_device_libs;
        if (overrides.bf16_device_lib)
            result.bf16_device_lib = overrides.bf16_device_lib;
        if (overrides.user_device_libs)
            result.user_device_libs = overrides.user_device_libs;
        if (overrides.sycl_flags)
            result.sycl_flags = overrides.sycl_flags;
        if (overrides.ocloc_flags)
            result.ocloc_flags = overrides.ocloc_flags;
        if (overrides.build_flags)
            result.build_flags = overrides.build_flags;
        if (overrides.ext_build_options)
            result.ext_build_options = overrides.ext_build_options;
        result.extra_sycl_flags.insert(
            result.extra_sycl_flags.end(),
            overrides.extra_sycl_flags.begin(), overrides.extra_sycl_flags.end());
        result.extra_ocloc_flags.insert(
            result.extra_ocloc_flags.end(),
            overrides.extra_ocloc_flags.begin(), overrides.extra_ocloc_flags.end());
        result.extra_build_flags.insert(
            result.extra_build_flags.end(),
            overrides.extra_build_flags.begin(), overrides.extra_build_flags.end());
        result.extra_ext_build_options.insert(
            result.extra_ext_build_options.end(),
            overrides.extra_ext_build_options.begin(), overrides.extra_ext_build_options.end());
        return result;
    }

    [[nodiscard]] std::vector<std::string> get_sycl_flags() const {
        DJ_HOST_ASSERT(optimize_level.has_value() and not optimize_level->empty(),
                       "optimization level must be specified");
        std::vector flags = {"-O" + *optimize_level};

        if (fast_math.value_or(false))
            flags.emplace_back("-ffast-math");
        if (debug_info.value_or(false)) {
            flags.emplace_back("-g");
            flags.emplace_back("-gline-tables-only");
        }
        if (sycl_flags)
            flags.insert(flags.end(), sycl_flags->begin(), sycl_flags->end());
        flags.insert(flags.end(), extra_sycl_flags.begin(), extra_sycl_flags.end());
        return flags;
    }

    // Device compiler (IGC) options, used by `ocloc` for AOT and by
    // `zeModuleCreate` when the module is compiled at load time
    [[nodiscard]] std::vector<std::string> get_build_flags() const {
        std::vector<std::string> flags;
        if (large_grf.value_or(false))
            flags.emplace_back("-ze-opt-large-register-file");
        if (debug_info.value_or(false))
            flags.emplace_back("-g");
        if (build_flags)
            flags.insert(flags.end(), build_flags->begin(), build_flags->end());
        flags.insert(flags.end(), extra_build_flags.begin(), extra_build_flags.end());
        return flags;
    }

    [[nodiscard]] std::vector<std::string> get_ocloc_flags() const {
        DJ_HOST_ASSERT(arch.has_value() and not arch->empty(),
                       "XPU architecture must be specified for AOT compilation");
        std::vector<std::string> flags = {"-device", *arch, "-spirv_input"};
        if (ocloc_flags)
            flags.insert(flags.end(), ocloc_flags->begin(), ocloc_flags->end());
        flags.insert(flags.end(), extra_ocloc_flags.begin(), extra_ocloc_flags.end());
        return flags;
    }

    [[nodiscard]] std::string get_bf16_device_lib() const {
        const auto value = bf16_device_lib.value_or("fallback");
        DJ_HOST_ASSERT(value == "native" or value == "fallback",
                       "XPU bfloat16 device library must be `native` or `fallback`: {}", value);
        return value;
    }

    // Whether `icpx` instruments device code with ITT annotations, in which
    // case the ITT device libraries are linked as well
    [[nodiscard]] bool instruments_device_code() const {
        bool instrument = true;
        for (const auto& flag: get_sycl_flags()) {
            if (flag == "-fsycl-instrument-device-code")
                instrument = true;
            else if (flag == "-fno-sycl-instrument-device-code")
                instrument = false;
        }
        return instrument;
    }

    // Build options for `sycl_ext_oneapi_kernel_compiler`. The runtime compiler
    // rejects options that drive its pipeline (`-c`, `-o`, `-fsycl-targets`,
    // ...), so the `icpx` command-line flags are deliberately not reused here.
    // Device compiler options are applied by `zeModuleCreate` at load time.
    [[nodiscard]] std::vector<std::string> get_ext_build_options() const {
        std::vector<std::string> options;
        if (fast_math.value_or(false))
            options.emplace_back("-ffast-math");
        if (debug_info.value_or(false))
            options.emplace_back("-g");
        options.insert(options.end(), extra_sycl_flags.begin(), extra_sycl_flags.end());
        if (ext_build_options)
            options.insert(options.end(), ext_build_options->begin(), ext_build_options->end());
        options.insert(options.end(), extra_ext_build_options.begin(), extra_ext_build_options.end());
        return options;
    }

    void update_hash(hash::FNV1a& hasher) const {
        if (use_kernel_compiler.value_or(false)) {
            DJ_HOST_ASSERT(kernel_name.has_value() and not kernel_name->empty(),
                           "XPU kernel name must be specified when the SYCL kernel compiler is used");
            hasher.update("kernel-compiler " + *kernel_name);
            hasher.update(str::join(get_ext_build_options()));
        } else {
            hasher.update(str::join(get_sycl_flags()));
        }
        hasher.update(link_device_libs.value_or(false)
            ? "device-libs " + get_bf16_device_lib()
            : std::string("no-device-libs"));
        if (user_device_libs)
            hasher.update("user-device-libs " + str::join(*user_device_libs));
        hasher.update(str::join(get_build_flags()));
        hasher.update(aot.value_or(false) ? "aot " + str::join(get_ocloc_flags()) : "jit");
    }

    [[nodiscard]] std::string get_post_hook_hash(const Config&) const { return {}; }

    [[nodiscard]] json to_json() const {
        return json::object_t {
            {"optimize_level", optimize_level},
            {"fast_math", fast_math},
            {"debug_info", debug_info},
            {"dump_llvm_ir", dump_llvm_ir},
            {"use_kernel_compiler", use_kernel_compiler},
            {"kernel_name", kernel_name},
            {"aot", aot},
            {"arch", arch},
            {"large_grf", large_grf},
            {"link_device_libs", link_device_libs},
            {"bf16_device_lib", bf16_device_lib},
            {"user_device_libs", user_device_libs},
            {"sycl_flags", sycl_flags},
            {"ocloc_flags", ocloc_flags},
            {"build_flags", build_flags},
            {"ext_build_options", ext_build_options},
            {"extra_sycl_flags", extra_sycl_flags},
            {"extra_ocloc_flags", extra_ocloc_flags},
            {"extra_build_flags", extra_build_flags},
            {"extra_ext_build_options", extra_ext_build_options},
        };
    }
};

// Per-launch XPU options. Unset fields inherit from runtime defaults.
struct LaunchOptions {
    // Use the current PyTorch XPU queue if unset
    std::optional<sycl::queue*> stream;

    // Dynamic shared local memory, bound as the trailing kernel argument
    std::optional<int> num_slm_bytes;

    // Work-group counts and work-group size
    std::optional<Dim3> grid_dim;
    std::optional<Dim3> block_dim;

    // Number of launch dimensions (1, 2, or 3). The kernel must be declared with
    // the matching `nd_range_kernel<num_dims>`. Only the leading `num_dims`
    // components of `grid_dim`/`block_dim` (x first, in CUDA order) are used.
    std::optional<int> num_dims;

    // Launch the kernel as a cooperative kernel so that work-items can
    // synchronize across the whole launch via `get_root_group()`. The property
    // is applied through `launch_config`, mirroring CUDA's `.cooperative`.
    std::optional<bool> cooperative;

    std::optional<bool> launch_blocking;

    static LaunchOptions default_options(const Env& env) {
        return {
            .stream = std::nullopt,
            .num_slm_bytes = 0,
            .grid_dim = std::nullopt,
            .block_dim = std::nullopt,
            .num_dims = 3,
            .cooperative = false,
            .launch_blocking = env.get<bool>("JIT_LAUNCH_BLOCKING", false),
        };
    }

    [[nodiscard]] LaunchOptions override_with(const LaunchOptions& overrides) const {
        LaunchOptions result = *this;
        if (overrides.stream)
            result.stream = overrides.stream;
        if (overrides.num_slm_bytes)
            result.num_slm_bytes = overrides.num_slm_bytes;
        if (overrides.grid_dim)
            result.grid_dim = overrides.grid_dim;
        if (overrides.block_dim)
            result.block_dim = overrides.block_dim;
        if (overrides.num_dims)
            result.num_dims = overrides.num_dims;
        if (overrides.cooperative)
            result.cooperative = overrides.cooperative;
        if (overrides.launch_blocking)
            result.launch_blocking = overrides.launch_blocking;
        return result;
    }
};

}  // namespace deep_jit::xpu
