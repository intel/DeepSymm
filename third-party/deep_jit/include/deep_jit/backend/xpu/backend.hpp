#pragma once

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <link.h>

#include <deep_jit/backend/xpu/device.hpp>
#include <deep_jit/backend/xpu/kernel.hpp>
#include <deep_jit/backend/xpu/options.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit {

class XPU {
public:
    using Device = xpu::Device;
    using Kernel = xpu::Kernel;
    using CompilerOptions = xpu::CompilerOptions;
    using LaunchOptions = xpu::LaunchOptions;

    struct CompilerInfo {
        std::filesystem::path path;
        std::string version;
        std::filesystem::path ocloc_path;
        std::string ocloc_version;
        std::filesystem::path device_lib_dir;
        // Device libraries that are found, so that a build without them never
        // shares a cache entry with one that links them
        std::string device_lib_signature;

        [[nodiscard]] std::string get_hash() const {
            return hash::FNV1a().update(version).update(ocloc_version).update(device_lib_signature).get_hex_digest();
        }

        [[nodiscard]] json to_json() const {
            return json::object_t {
                {"path", path.string()},
                {"version", version},
                {"ocloc_path", ocloc_path.string()},
                {"ocloc_version", ocloc_version},
                {"device_lib_dir", device_lib_dir.string()},
            };
        }
    };

    struct Toolkit {
        std::filesystem::path icpx;
        std::optional<std::filesystem::path> ocloc;

        // Device libraries and SPIR-V compiler-rt builtins of the same release
        // as `icpx`, linked into device-only builds
        std::optional<std::filesystem::path> device_lib_dir;
        std::optional<std::filesystem::path> clang_rt_builtins;

        // Device libraries of the SYCL runtime that hosts the kernel compiler
        std::optional<std::filesystem::path> kernel_compiler_device_lib_dir;
    };

    Toolkit toolkit;
    CompilerInfo compiler_info;

    explicit XPU(const Env& env)
        : toolkit(find_xpu_toolkit(env)),
          compiler_info(get_compiler_info()) {}

    [[nodiscard]] CompilerInfo get_compiler_info() const {
        // The kernel compiler is part of the SYCL runtime, so there is no
        // external compiler to query when `icpx` was not required
        if (toolkit.icpx.empty()) {
#ifdef __SYCL_COMPILER_VERSION
            const auto version = std::format("sycl_ext_oneapi_kernel_compiler {}", __SYCL_COMPILER_VERSION);
#else
            const std::string version = "sycl_ext_oneapi_kernel_compiler";
#endif
            return {.path = {}, .version = version, .ocloc_path = {}, .ocloc_version = {},
                    .device_lib_dir = {}, .device_lib_signature = get_device_lib_signature()};
        }

        const auto version = call_external_command(toolkit.icpx.string() + " --version");

        // Only enforce a minimum release for the Intel oneAPI compiler, other
        // DPC++ builds report a plain Clang version
        std::smatch match;
        if (std::regex_search(version, match, std::regex(R"(oneAPI DPC\+\+/C\+\+ Compiler (\d{4})\.(\d+))"))) {
            DJ_HOST_ASSERT(std::stoi(match[1].str()) >= 2024,
                           "Intel oneAPI DPC++ compiler must be at least 2024.0:\n{}", version);
        }

        return {
            .path = toolkit.icpx,
            .version = version,
            .ocloc_path = toolkit.ocloc.value_or(std::filesystem::path{}),
            .ocloc_version = toolkit.ocloc
                ? call_external_command(toolkit.ocloc->string() + " --version")
                : std::string{},
            .device_lib_dir = toolkit.device_lib_dir.value_or(std::filesystem::path{}),
            .device_lib_signature = get_device_lib_signature(),
        };
    }

    [[nodiscard]] std::string get_device_lib_signature() const {
        const auto list_libs = [](const std::optional<std::filesystem::path>& dir) {
            std::vector<std::string> names;
            if (dir) {
                std::error_code error;
                for (const auto& entry: std::filesystem::directory_iterator(*dir, error)) {
                    if (entry.path().extension() == ".bc")
                        names.emplace_back(entry.path().filename().string());
                }
                std::ranges::sort(names);
            }
            return str::join(names);
        };
        return std::format("icpx: {} {} kernel-compiler: {}",
                           list_libs(toolkit.device_lib_dir),
                           toolkit.clang_rt_builtins ? toolkit.clang_rt_builtins->filename().string() : "",
                           list_libs(toolkit.kernel_compiler_device_lib_dir));
    }

    // The kernel compiler links the C runtime, cmath, and imf libraries
    // itself, but wraps the bfloat16 libraries into separate device images
    // that the SYCL runtime links when the program is built. The resulting
    // program has no backend content to extract, so the chosen bfloat16
    // library is linked into the module instead.
    [[nodiscard]] std::vector<std::filesystem::path> get_kernel_compiler_device_libs(const CompilerOptions& options) const {
        auto libs = get_user_device_libs(options);
        if (not options.link_device_libs.value_or(false) or not toolkit.kernel_compiler_device_lib_dir)
            return libs;
        const auto path = *toolkit.kernel_compiler_device_lib_dir /
                          ("libsycl-" + options.get_bf16_device_lib() + "-bfloat16.bc");
        if (std::filesystem::is_regular_file(path))
            libs.emplace_back(path);
        return libs;
    }

    // The bitcode device libraries to link for the given options. Libraries
    // that are absent from this compiler release are skipped.
    [[nodiscard]] std::vector<std::filesystem::path> get_device_libs(const CompilerOptions& options) const {
        auto libs = get_user_device_libs(options);
        if (not options.link_device_libs.value_or(false) or not toolkit.device_lib_dir)
            return libs;

        // The same libraries `icpx -fsycl` links for SPIR-V targets, plus
        // the ones older releases split out
        std::vector<std::string> names = {
            "libsycl-crt",
            "libsycl-complex",
            "libsycl-complex-fp64",
            "libsycl-cmath",
            "libsycl-cmath-fp64",
            "libsycl-imf",
            "libsycl-imf-fp64",
            "libsycl-imf-bf16",
        };
        if (options.instruments_device_code())
            names.insert(names.end(), {"libsycl-itt-user-wrappers", "libsycl-itt-compiler-wrappers", "libsycl-itt-stubs"});
        names.emplace_back("libsycl-" + options.get_bf16_device_lib() + "-bfloat16");

        for (const auto& name: names) {
            if (const auto path = *toolkit.device_lib_dir / (name + ".bc"); std::filesystem::is_regular_file(path))
                libs.emplace_back(path);
        }
        if (toolkit.clang_rt_builtins)
            libs.emplace_back(*toolkit.clang_rt_builtins);
        return libs;
    }

    [[nodiscard]] static std::vector<std::filesystem::path> get_user_device_libs(const CompilerOptions& options) {
        if (not options.user_device_libs)
            return {};
        std::vector<std::filesystem::path> libs;
        libs.reserve(options.user_device_libs->size());
        for (const auto& path_str: *options.user_device_libs) {
            DJ_HOST_ASSERT(not path_str.empty(), "XPU user device library path must not be empty");
            const auto path = std::filesystem::path(path_str);
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(path),
                           "XPU user device library does not exist: {}", path.string());
            DJ_HOST_ASSERT(path.extension() == ".bc",
                           "XPU user device library must be LLVM bitcode (.bc): {}", path.string());
            libs.emplace_back(path);
        }
        return libs;
    }

    // Clang links builtin bitcode before optimization and keeps only the
    // functions the kernel uses, which matches `llvm-link --only-needed`
    static std::vector<std::string> get_device_lib_flags(const std::vector<std::filesystem::path>& libs) {
        if (libs.empty())
            return {};

        // compiler-rt is built for `spirv64`, so silence the triple mismatch
        // warning like the driver does for its own device link
        std::vector<std::string> flags = {"-Wno-linker-warnings"};
        for (const auto& lib: libs)
            flags.insert(flags.end(), {"-Xclang", "-mlink-builtin-bitcode", "-Xclang", lib.string()});
        return flags;
    }

    void compile(const std::string& source,
                 std::filesystem::path dir,
                 const Env& env,
                 const Config& config,
                 const CompilerOptions& options) const {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_compiler_command = debug or env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false);
        const bool dump_llvm_ir = options.dump_llvm_ir.value_or(false);
        const bool aot = options.aot.value_or(false);

        // Prepare inputs in one IO task. Own captures in case the task times out.
        dir = run_in_iothread([dir, source] {
            const auto path = std::filesystem::absolute(dir).lexically_normal();
            write_file_sync(path / "kernel.cpp", source);
            return path;
        });
        const auto source_path = dir / "kernel.cpp";
        const auto spirv_path = dir / "kernel.spv";
        const auto native_path = dir / "kernel.bin";

        // NOTES: change directory into a temporary empty directory to prevent same name include files
        const auto cd_command = "cd " + dir.string() + " && ";

        // Both modes produce a SPIR-V module, so an entry is loaded the same way
        // no matter which compiler built it
        std::string command;
        std::vector<std::filesystem::path> device_libs;
        if (options.use_kernel_compiler.value_or(false)) {
            DJ_HOST_ASSERT(options.kernel_name.has_value() and not options.kernel_name->empty(),
                           "XPU kernel name must be specified when the SYCL kernel compiler is used");
            DJ_HOST_ASSERT(not options.dump_llvm_ir.value_or(false),
                           "the SYCL kernel compiler cannot dump device LLVM IR");
            auto build_options = options.get_ext_build_options();
            for (const auto& include_dir: config.include_dirs)
                build_options.emplace_back("-I" + include_dir.string());
            device_libs = get_kernel_compiler_device_libs(options);
            for (const auto& lib: device_libs)
                build_options.insert(build_options.end(), {"-Xclang", "-mlink-builtin-bitcode", "-Xclang", lib.string()});

            command = "sycl_ext_oneapi_kernel_compiler " + str::join(build_options);
            if (print_compiler_command)
                std::printf("%s\n", command.c_str());
            auto spirv = xpu::compile_sycl_source_to_spirv(source, *options.kernel_name, build_options);
            run_in_iothread([spirv_path, spirv = std::move(spirv)] {
                write_file_sync(spirv_path, spirv);
            });
        } else {
            // Build the device-only compilation command
            DJ_HOST_ASSERT(is_executable(toolkit.icpx),
                           "the SYCL compiler is not executable: {}", toolkit.icpx.string());
            std::vector<std::string> base_args = {toolkit.icpx.string()};
            const auto sycl_flags = options.get_sycl_flags();
            base_args.insert(base_args.end(), sycl_flags.begin(), sycl_flags.end());
            for (const auto& include_dir: config.include_dirs)
                base_args.emplace_back("-I" + include_dir.string());
            device_libs = get_device_libs(options);
            const auto device_lib_flags = get_device_lib_flags(device_libs);
            base_args.insert(base_args.end(), device_lib_flags.begin(), device_lib_flags.end());

            auto args = base_args;
            args.insert(args.end(), {
                source_path.string(),
                "-o",
                spirv_path.string(),
            });
            command = str::join(args);

            // Compile SYCL source into a SPIR-V module
            call_external_command(cd_command + command, print_compiler_command);

            // Dump device LLVM IR
            if (dump_llvm_ir) {
                const auto ir_path = dir / "kernel.bc";
                auto ir_args = base_args;
                ir_args.insert(ir_args.end(), {
                    "-fsycl-device-obj=llvmir",
                    source_path.string(),
                    "-o",
                    ir_path.string(),
                });
                call_external_command(cd_command + str::join(ir_args), print_compiler_command);
            }
        }

        // Either compile the module ahead of time, or keep the device compiler
        // options for the Level Zero driver to use when the module is loaded
        const auto build_flags = options.get_build_flags();
        std::string ocloc_command;
        if (aot) {
            DJ_HOST_ASSERT(toolkit.ocloc.has_value(),
                           "ocloc is required for XPU ahead-of-time compilation but was not found");
            std::vector<std::string> ocloc_args = {toolkit.ocloc->string(), "compile", "-file", spirv_path.string()};
            const auto ocloc_flags = options.get_ocloc_flags();
            ocloc_args.insert(ocloc_args.end(), ocloc_flags.begin(), ocloc_flags.end());
            ocloc_args.insert(ocloc_args.end(), {"-output", "kernel", "-output_no_suffix"});
            if (not build_flags.empty()) {
                ocloc_args.emplace_back("-options");
                ocloc_args.emplace_back(quote_build_flags(build_flags));
            }
            ocloc_command = str::join(ocloc_args);
            call_external_command(cd_command + ocloc_command, print_compiler_command);
        }

        // Validate outputs and finish writes in one IO task.
        json::array_t device_lib_names;
        for (const auto& lib: device_libs)
            device_lib_names.emplace_back(lib.filename().string());
        const json metadata = json::object_t {
            {"command", ocloc_command.empty() ? command : command + " && " + ocloc_command},
            {"config", config.to_json()},
            {"compiler_info", compiler_info.to_json()},
            {"compiler_options", options.to_json()},
            {"device_libs", device_lib_names},
        };
        run_in_iothread([dir, spirv_path, native_path, dump_llvm_ir, aot,
                         build_flags, data = metadata.dump()] {
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(spirv_path) and std::filesystem::file_size(spirv_path) != 0,
                           "the compilation did not produce a valid SPIR-V module: {}", spirv_path.string());
            if (dump_llvm_ir) {
                const auto ir_path = dir / "kernel.bc";
                DJ_HOST_ASSERT(std::filesystem::is_regular_file(ir_path) and std::filesystem::file_size(ir_path) != 0,
                               "the SYCL compiler did not produce valid device LLVM IR: {}", ir_path.string());
            }
            if (aot) {
                DJ_HOST_ASSERT(std::filesystem::is_regular_file(native_path) and std::filesystem::file_size(native_path) != 0,
                               "ocloc did not produce a valid native binary: {}", native_path.string());
            } else if (not build_flags.empty()) {
                write_file_sync(dir / "build_flags.txt", str::join(build_flags));
            }
            write_file_sync(dir / "meta.json", data);
        });
    }

    [[nodiscard]] static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        return Kernel::load(dir, env);
    }

    // `ocloc` takes all device compiler options as a single argument
    static std::string quote_build_flags(const std::vector<std::string>& build_flags) {
        const auto joined = str::join(build_flags);
        DJ_HOST_ASSERT(joined.find('\'') == std::string::npos,
                       "XPU device compiler options must not contain quotes: {}", joined);
        return "'" + joined + "'";
    }

    static Toolkit find_xpu_toolkit(const Env& env) {
        // The SYCL kernel compiler runs in-process, so an external compiler is
        // only required when it is not used
        const bool use_kernel_compiler = env.get<bool>("JIT_SYCL_EXT_KERNEL_COMPILER", false);

        // Find the SYCL compiler
        // 1. `JIT_SYCL_COMPILER`
        std::filesystem::path icpx;
        if (const auto path = env.get<std::string>("JIT_SYCL_COMPILER"); path and not path->empty()) {
            icpx = std::filesystem::absolute(*path).lexically_normal();
        } else {
            // 2. `which icpx`
            icpx = which("icpx");

            // 3. oneAPI installation roots
            if (icpx.empty()) {
                std::vector<std::filesystem::path> candidates;
                if (const auto root = get_env<std::string>("CMPLR_ROOT"); not root.empty())
                    candidates.emplace_back(std::filesystem::path(root) / "bin/icpx");
                if (const auto root = get_env<std::string>("ONEAPI_ROOT"); not root.empty())
                    candidates.emplace_back(std::filesystem::path(root) / "compiler/latest/bin/icpx");
                candidates.emplace_back("/opt/intel/oneapi/compiler/latest/bin/icpx");
                for (const auto& candidate: candidates) {
                    if (is_executable(candidate)) {
                        icpx = std::filesystem::absolute(candidate).lexically_normal();
                        break;
                    }
                }
            }
        }
        DJ_HOST_ASSERT(use_kernel_compiler or (not icpx.empty() and is_executable(icpx)),
                       "the SYCL compiler is not executable: {}", icpx.string());
        if (not icpx.empty() and not is_executable(icpx))
            icpx.clear();

        // Try to find `ocloc`, which is only required for ahead-of-time compilation
        auto ocloc = which("ocloc");
        if (ocloc.empty() and not icpx.empty() and is_executable(icpx.parent_path() / "ocloc"))
            ocloc = icpx.parent_path() / "ocloc";
        auto device_lib_dir = find_sycl_device_lib_dir(env, icpx);
        auto clang_rt_builtins = find_clang_rt_builtins(icpx);
        auto kernel_compiler_device_lib_dir = find_sycl_device_lib_dir(env, find_sycl_runtime_library());
        return {
            .icpx = std::move(icpx),
            .ocloc = ocloc.empty() ? std::nullopt : std::optional(std::move(ocloc)),
            .device_lib_dir = std::move(device_lib_dir),
            .clang_rt_builtins = std::move(clang_rt_builtins),
            .kernel_compiler_device_lib_dir = std::move(kernel_compiler_device_lib_dir),
        };
    }

    // The loaded SYCL runtime library (`<root>/lib/libsycl.so.<n>`), which
    // also hosts the kernel compiler
    static std::filesystem::path find_sycl_runtime_library() {
        std::filesystem::path result;
        dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) -> int {
            if (info->dlpi_name == nullptr)
                return 0;
            const std::filesystem::path path(info->dlpi_name);
            const auto name = path.filename().string();
            if (not name.starts_with("libsycl.so") and not name.starts_with("libsycl-preview.so"))
                return 0;
            *static_cast<std::filesystem::path*>(data) = path;
            return 1;
        }, &result);
        return result;
    }

    // Installation roots for a binary in `<root>/bin` or a library in
    // `<root>/lib`, both as found and with symlinks resolved, e.g.
    // `/usr/bin/icpx -> /opt/intel/oneapi/compiler/<v>/bin/icpx`
    static std::vector<std::filesystem::path> get_install_roots(const std::filesystem::path& anchor) {
        std::vector<std::filesystem::path> roots;
        const auto add_root = [&](const std::filesystem::path& path) {
            auto root = path.parent_path().parent_path().lexically_normal();
            if (not root.empty() and std::ranges::find(roots, root) == roots.end())
                roots.emplace_back(std::move(root));
        };
        add_root(anchor);
        std::error_code error;
        if (const auto resolved = std::filesystem::canonical(anchor, error); not error)
            add_root(resolved);
        return roots;
    }

    static bool is_sycl_device_lib_dir(const std::filesystem::path& dir) {
        return std::filesystem::is_regular_file(dir / "libsycl-crt.bc");
    }

    static std::filesystem::path resolve_dir(const std::filesystem::path& dir) {
        std::error_code error;
        auto resolved = std::filesystem::canonical(dir, error);
        return error ? dir : resolved;
    }

    static std::optional<std::filesystem::path> find_sycl_device_lib_dir(const Env& env, const std::filesystem::path& anchor) {
        // 1. `JIT_SYCL_DEVICE_LIB_DIR`
        if (const auto path = env.get<std::string>("JIT_SYCL_DEVICE_LIB_DIR"); path and not path->empty()) {
            const auto dir = std::filesystem::absolute(*path).lexically_normal();
            DJ_HOST_ASSERT(is_sycl_device_lib_dir(dir),
                           "the SYCL device library directory does not contain libsycl-crt.bc: {}", dir.string());
            return resolve_dir(dir);
        }

        // 2. Relative to the compiler or the SYCL runtime, so that the
        // libraries always match its release. Like the driver,
        // `<root>/lib/dpcpp-<major>/sycl` (oneAPI) is searched before
        // `<root>/lib` (open-source DPC++)
        if (anchor.empty())
            return std::nullopt;
        for (const auto& root: get_install_roots(anchor)) {
            std::vector<std::filesystem::path> candidates;
            std::error_code error;
            for (const auto& entry: std::filesystem::directory_iterator(root / "lib", error)) {
                if (entry.path().filename().string().starts_with("dpcpp-"))
                    candidates.emplace_back(entry.path() / "sycl");
            }
            std::ranges::sort(candidates, std::greater{});
            candidates.emplace_back(root / "lib");
            for (const auto& candidate: candidates) {
                if (is_sycl_device_lib_dir(candidate))
                    return resolve_dir(candidate);
            }
        }
        return std::nullopt;
    }

    // The compiler reports its own resource directory, which holds the
    // compiler-rt builtins for SPIR-V devices
    static std::optional<std::filesystem::path> find_clang_rt_builtins(const std::filesystem::path& icpx) {
        if (icpx.empty())
            return std::nullopt;
        try {
            auto resource_dir = call_external_command(icpx.string() + " -print-resource-dir");
            while (not resource_dir.empty() and (resource_dir.back() == '\r' or resource_dir.back() == '\n'))
                resource_dir.pop_back();
            const auto path = std::filesystem::path(resource_dir) / "lib/spirv64-unknown-unknown/libclang_rt.builtins.bc";
            if (std::filesystem::is_regular_file(path))
                return std::filesystem::absolute(path).lexically_normal();
        } catch (...) {}
        return std::nullopt;
    }

    static std::filesystem::path which(const std::string& name) {
        try {
            auto path = call_external_command("which " + name);
            while (not path.empty() and (path.back() == '\r' or path.back() == '\n'))
                path.pop_back();
            if (not path.empty() and is_executable(path))
                return std::filesystem::absolute(path).lexically_normal();
        } catch (...) {}
        return {};
    }
};

}  // namespace deep_jit
