#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <pybind11/pybind11.h>
#include <sycl/sycl.hpp>
#include <unistd.h>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/backend.hpp>
#include <deep_jit/cache/memory.hpp>
#include <deep_jit/python_api.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/lazy.hpp>
#include <deep_jit/utils/parser.hpp>
#include <deep_jit/utils/str.hpp>
#include <deep_jit/utils/uuid.hpp>

namespace {

using Runtime = deep_jit::Runtime<deep_jit::XPU>;
using CompilerOptions = deep_jit::xpu::CompilerOptions;
using LaunchOptions = deep_jit::xpu::LaunchOptions;
using Dim3 = deep_jit::xpu::Dim3;
namespace fs = std::filesystem;

deep_jit::LazyInit<Runtime> python_api_jit(nullptr);
int python_api_num_initializations = 0;
std::shared_ptr<Runtime> process_runtime;
std::shared_ptr<Runtime> gil_runtime;

void init_python_api_jit(const std::string& library_root);

const fs::path& get_test_project_dir() {
    static const fs::path path = [] {
        const char* value = std::getenv("DEEP_JIT_XPU_TEST_SOURCE_DIR");
        DJ_HOST_ASSERT(value != nullptr, "DEEP_JIT_XPU_TEST_SOURCE_DIR must be set");
        return fs::absolute(value).lexically_normal();
    }();
    return path;
}

template <typename Function>
void run_test(const std::string_view name, Function&& function) {
    std::printf("[ RUN      ] %.*s\n", static_cast<int>(name.size()), name.data());
    std::fflush(stdout);
    function();
    std::printf("[       OK ] %.*s\n", static_cast<int>(name.size()), name.data());
    std::fflush(stdout);
}

template <typename Function>
void expect_failure(Function&& function, const std::string_view expected_message) {
    try {
        function();
    } catch (const std::exception& exception) {
        DJ_HOST_ASSERT(std::string_view(exception.what()).find(expected_message) != std::string_view::npos,
                       "unexpected exception: {}", exception.what());
        return;
    }
    DJ_PANIC("expected failure containing: {}", expected_message);
}

void set_env(const std::string& name, const std::string& value) {
    DJ_HOST_ASSERT(::setenv(name.c_str(), value.c_str(), 1) == 0,
                   "failed to set environment variable: {}", name);
}

void unset_env(const std::string& name) {
    DJ_HOST_ASSERT(::unsetenv(name.c_str()) == 0,
                   "failed to unset environment variable: {}", name);
}

std::string get_source(const std::string& name) {
    return std::format("#include <kernels/{}>\n", name);
}

std::string get_increment_source(const int bias) {
    return std::format("#define TEST_BIAS {}\n#include <kernels/scalar_increment.hpp>\n", bias);
}

std::string get_template_wrapper_source(const int bias) {
    return std::format(
        "#define TEST_WRAPPER_BIAS {}\n#include <kernels/template_wrapper_increment.hpp>\n",
        bias);
}

std::shared_ptr<Runtime> make_runtime(const fs::path& include_dir,
                                      const std::string& env_prefix = "XPU_TEST",
                                      const std::string& extra_signature = "xpu-test-signature",
                                      const fs::path& third_party_dir = {}) {
    std::vector include_dirs = {include_dir, get_test_project_dir()};
    if (not third_party_dir.empty())
        include_dirs.emplace_back(third_party_dir);
    return std::make_shared<Runtime>(deep_jit::Config(
        get_test_project_dir(), env_prefix, extra_signature,
        include_dirs, {"test_xpu/", "kernels/"}));
}

void check_artifact(const fs::path& artifact_dir, const std::string& source) {
    DJ_HOST_ASSERT(fs::is_regular_file(artifact_dir / ".committed"),
                   "missing commit marker: {}", artifact_dir.string());
    DJ_HOST_ASSERT(fs::is_regular_file(artifact_dir / "kernel.cpp"),
                   "missing SYCL source: {}", artifact_dir.string());
    DJ_HOST_ASSERT(fs::is_regular_file(artifact_dir / "kernel.spv"),
                   "missing SPIR-V module: {}", artifact_dir.string());
    DJ_HOST_ASSERT(fs::file_size(artifact_dir / "kernel.spv") > 0,
                   "empty SPIR-V module: {}", artifact_dir.string());
    DJ_HOST_ASSERT(fs::is_regular_file(artifact_dir / "meta.json"),
                   "missing metadata: {}", artifact_dir.string());
    DJ_HOST_ASSERT(deep_jit::read(artifact_dir / "kernel.cpp") == source,
                   "cached source mismatch: {}", artifact_dir.string());
}

void check_tmp_is_empty(const fs::path& cache_root) {
    const auto tmp_dir = cache_root / "tmp";
    DJ_HOST_ASSERT(not fs::exists(tmp_dir) or fs::directory_iterator(tmp_dir) == fs::directory_iterator(),
                   "temporary artifacts were not cleaned: {}", tmp_dir.string());
}

sycl::queue& get_queue() {
    return c10::xpu::getCurrentXPUStream().queue();
}

class DeviceBuffer {
public:
    void* data = nullptr;
    size_t num_bytes = 0;

    explicit DeviceBuffer(const size_t num_bytes): num_bytes(num_bytes) {
        data = sycl::malloc_device(num_bytes, get_queue());
        DJ_HOST_ASSERT(data != nullptr, "failed to allocate {} XPU bytes", num_bytes);
        get_queue().memset(data, 0, num_bytes).wait();
    }

    ~DeviceBuffer() {
        if (data != nullptr)
            sycl::free(data, get_queue());
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    template <typename T>
    T* as() const { return static_cast<T*>(data); }
};

template <typename T>
void copy_to_device(DeviceBuffer& output, const std::vector<T>& input) {
    DJ_HOST_ASSERT(output.num_bytes == input.size() * sizeof(T));
    get_queue().memcpy(output.data, input.data(), output.num_bytes).wait();
}

template <typename T>
std::vector<T> copy_from_device(const DeviceBuffer& input) {
    std::vector<T> output(input.num_bytes / sizeof(T));
    get_queue().memcpy(output.data(), input.data, input.num_bytes).wait();
    return output;
}

int launch_increment(Runtime& runtime,
                     const std::shared_ptr<deep_jit::xpu::Kernel>& kernel,
                     const int input) {
    DeviceBuffer output(sizeof(int));
    runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int>(), input);
    get_queue().wait_and_throw();
    return copy_from_device<int>(output).front();
}

void test_environment(const fs::path& cache_root) {
    set_env("DJ_TEST_VALUE", "global");
    set_env("XPU_ENV_TEST_VALUE", "library");
    set_env("TEST_VALUE", "unprefixed");
    set_env("XPU_ENV_BOOL", "YeS");

    const deep_jit::Env env("XPU_ENV");
    DJ_HOST_ASSERT(env.get<std::string>("TEST_VALUE") == "library");
    DJ_HOST_ASSERT(env.get<bool>("BOOL") == true);
    unset_env("XPU_ENV_TEST_VALUE");
    DJ_HOST_ASSERT(env.get<std::string>("TEST_VALUE") == "global");
    unset_env("DJ_TEST_VALUE");
    DJ_HOST_ASSERT(not env.get<std::string>("TEST_VALUE").has_value());
    unset_env("XPU_ENV_BOOL");
    unset_env("TEST_VALUE");

    set_env("DJ_JIT_LAUNCH_BLOCKING", "0");
    set_env("XPU_ENV_JIT_LAUNCH_BLOCKING", "1");
    DJ_HOST_ASSERT(LaunchOptions::default_options(env).launch_blocking == true);
    unset_env("XPU_ENV_JIT_LAUNCH_BLOCKING");
    DJ_HOST_ASSERT(LaunchOptions::default_options(env).launch_blocking == false);
    unset_env("DJ_JIT_LAUNCH_BLOCKING");

    const auto first_cache = cache_root / "first";
    const auto second_cache = cache_root / "second";
    set_env("XPU_ENV_JIT_CACHE_DIR", first_cache.string() + ":" + second_cache.string());
    const auto disk_cache = deep_jit::DiskCache::from_env(env);
    DJ_HOST_ASSERT((disk_cache.paths == std::vector<fs::path>{first_cache, second_cache}));
    unset_env("XPU_ENV_JIT_CACHE_DIR");
}

void test_config() {
    const auto root = get_test_project_dir();
    const deep_jit::Config config(
        root, "XPU_CONFIG", "dependency-version",
        {root / "include_original"}, {"test_xpu/"});
    DJ_HOST_ASSERT(config.python_library_root == root);
    DJ_HOST_ASSERT(config.include_dirs == std::vector<fs::path>{root / "include_original"});
    const auto serialized = config.to_json().dump();
    DJ_HOST_ASSERT(serialized.find("\"extra_signature\":\"dependency-version\"") != std::string::npos);
    DJ_HOST_ASSERT(serialized.find("\"include_prefixes\":[\"test_xpu/\"]") != std::string::npos);

    expect_failure([] { deep_jit::Config({}, "XPU_CONFIG"); }, "root must not be empty");
    expect_failure([] { deep_jit::Config("relative", "XPU_CONFIG"); }, "root must be absolute");
    expect_failure([&] { deep_jit::Config(root, ""); }, "prefix must not be empty");
    expect_failure([&] { deep_jit::Config(root, "DJ"); }, "reserved for global environment variables");
    expect_failure([&] { deep_jit::Config(root, "XPU_CONFIG", {}, {fs::path{}}); },
                   "include directory must not be empty");
    expect_failure([&] { deep_jit::Config(root, "XPU_CONFIG", {}, {"relative"}); },
                   "include directory must be absolute");
}

void test_filesystem_and_command(const fs::path& cache_root) {
    deep_jit::make_dirs(cache_root);
    const auto path = cache_root / "binary_data";
    const std::string expected("a\0b", 3);
    deep_jit::write_file_sync(path, expected);
    DJ_HOST_ASSERT(deep_jit::read(path) == expected);
    deep_jit::safe_remove_all(path);
    DJ_HOST_ASSERT(not fs::exists(path));
    DJ_HOST_ASSERT(deep_jit::is_executable("/bin/sh"));

    DJ_HOST_ASSERT(deep_jit::call_external_command("sh -c 'printf stdout; printf stderr >&2'") == "stdoutstderr");
    expect_failure([] { deep_jit::call_external_command("sh -c 'exit 7'"); }, "exit code 7");

    const auto prefix = std::to_string(::getpid()) + "-";
    const auto first = deep_jit::get_uuid();
    const auto second = deep_jit::get_uuid();
    DJ_HOST_ASSERT(first.starts_with(prefix) and second.starts_with(prefix) and first != second);
}

void test_disk_and_memory_cache(const fs::path& cache_root) {
    const auto primary = cache_root / "disk_primary";
    const auto secondary = cache_root / "disk_secondary";
    deep_jit::DiskCache cache({primary, secondary});

    fs::path abandoned_path;
    {
        auto entry = cache.entry("abandoned", "digest");
        abandoned_path = entry.path;
        deep_jit::write_file_sync(entry.path / "partial", "partial");
    }
    DJ_HOST_ASSERT(not fs::exists(abandoned_path));

    fs::path committed_path;
    {
        auto entry = cache.entry("committed", "digest");
        deep_jit::write_file_sync(entry.path / "payload", "complete");
        committed_path = entry.commit();
    }
    DJ_HOST_ASSERT(deep_jit::read(committed_path / "payload") == "complete");
    DJ_HOST_ASSERT(cache.entry("committed", "digest").hit);
    expect_failure([&] { (void)cache.entry("invalid/tag", "digest"); }, "cache tag must contain only");

    struct Value { int number; };
    deep_jit::MemCache<std::string, Value> memory_cache;
    int num_factory_calls = 0;
    const auto first = memory_cache.get_or_create("same", [&] {
        ++ num_factory_calls;
        return std::make_shared<Value>(Value{7});
    });
    const auto second = memory_cache.get_or_create("same", [&] {
        ++ num_factory_calls;
        return std::make_shared<Value>(Value{8});
    });
    DJ_HOST_ASSERT(first == second and first->number == 7 and num_factory_calls == 1);
}

void test_json_and_lazy() {
    const deep_jit::json value = deep_jit::json::object_t {
        {"integer", 10},
        {"boolean", false},
        {"string", "line\n\"quoted\""},
        {"optional", std::optional<int>()},
        {"array", std::vector<int>{1, 2, 3}},
    };
    DJ_HOST_ASSERT(value.dump() == R"({"integer":10,"boolean":false,"string":"line\n\"quoted\"","optional":null,"array":[1,2,3]})");

    struct Value { int number; };
    int num_initializations = 0;
    deep_jit::LazyInit<Value> lazy([&] {
        ++ num_initializations;
        return std::make_shared<Value>(Value{17});
    });
    DJ_HOST_ASSERT(num_initializations == 0);
    DJ_HOST_ASSERT(lazy->number == 17 and num_initializations == 1);
    deep_jit::LazyInit<Value> empty(nullptr);
    expect_failure([&] { empty.get(); }, "lazy object must be initialized before use");
}

void test_parser(const fs::path& cache_root) {
    const auto root = get_test_project_dir();
    const auto source = std::string("#include <test_xpu/tracked_vector_add.hpp>\n");
    deep_jit::Parser original({root / "include_original"}, {"test_xpu/"});
    deep_jit::Parser same({root / "include_same_content"}, {"test_xpu/"});
    deep_jit::Parser changed({root / "include_changed_content"}, {"test_xpu/"});
    DJ_HOST_ASSERT(original.parse_into_hash(source) == same.parse_into_hash(source));
    DJ_HOST_ASSERT(original.parse_into_hash(source) != changed.parse_into_hash(source));
    DJ_HOST_ASSERT(original.parse_include(" # include <test_xpu/tracked_vector_add.hpp>") ==
                   "test_xpu/tracked_vector_add.hpp");
    expect_failure([&] { original.parse_into_hash("#include \"test_xpu/tracked_vector_add.hpp\"\n"); },
                   "non-standard include");

    deep_jit::Parser cycle({root / "include_cycle"}, {"test_xpu/"});
    expect_failure([&] { cycle.parse_into_hash("#include <test_xpu/circular_include_entry.hpp>\n"); },
                   "circular include");
    DJ_HOST_ASSERT(cycle.visiting.empty());

    const auto generated_root = cache_root / "generated_include";
    deep_jit::make_dirs(generated_root / "generated");
    deep_jit::write_file_sync(generated_root / "generated/dependency.hpp", "#pragma once\nconstexpr int kValue = 1;\n");
    deep_jit::Parser generated({generated_root}, {"generated/"});
    DJ_HOST_ASSERT(not generated.parse_into_hash("#include <generated/dependency.hpp>\n").empty());
}

void test_device(Runtime& runtime) {
    const auto& prop = runtime.device.get_prop();
    std::printf("  device: %s, arch: %s, Xe cores: %d, EUs: %d, max work-group: %d, SLM: %ld\n",
                prop.name.c_str(), prop.device_id.c_str(), prop.num_xe_cores, prop.num_eus,
                prop.num_max_threads_per_work_group, prop.num_slm_bytes);
    std::fflush(stdout);

    DJ_HOST_ASSERT(not prop.name.empty());
    DJ_HOST_ASSERT(not prop.driver_version.empty());
    DJ_HOST_ASSERT(not runtime.device.get_arch().empty(), "XPU device ID was not reported");
    DJ_HOST_ASSERT(runtime.device.get_max_work_group_size() > 0);
    DJ_HOST_ASSERT(runtime.device.get_max_sub_group_size() > 0);
    DJ_HOST_ASSERT(runtime.device.get_num_slm_bytes() > 0);
    DJ_HOST_ASSERT(runtime.device.get_num_xe_cores() >= 0);
    DJ_HOST_ASSERT(runtime.device.get_num_eus() >= 0);
    DJ_HOST_ASSERT(runtime.device.get_num_l2_cache_bytes() >= 0);
    DJ_HOST_ASSERT(runtime.device.get_num_total_global_mem_bytes() >= 0);
    DJ_HOST_ASSERT(runtime.device.get_clock_rate() >= 0);
    DJ_HOST_ASSERT(runtime.device.get_num_sms() == runtime.device.get_num_xe_cores());
}

void test_options(Runtime& runtime) {
    const auto& defaults = runtime.default_compiler_options;
    DJ_HOST_ASSERT(defaults.optimize_level == "3");
    DJ_HOST_ASSERT(defaults.fast_math == false);
    DJ_HOST_ASSERT(defaults.aot == false);
    DJ_HOST_ASSERT(defaults.large_grf == false);
    DJ_HOST_ASSERT(defaults.arch == runtime.device.get_arch());
    DJ_HOST_ASSERT(defaults.sycl_flags.has_value());

    const auto default_flags = defaults.get_sycl_flags();
    DJ_HOST_ASSERT(default_flags.front() == "-O3");
    for (const auto& expected : {"-fsycl", "-fsycl-device-only", "-fsycl-device-obj=spirv"})
        DJ_HOST_ASSERT(std::ranges::find(default_flags, expected) != default_flags.end(),
                       "missing default SYCL flag: {}", expected);
    DJ_HOST_ASSERT(defaults.get_build_flags().empty());
    expect_failure([&] { (void)CompilerOptions{.arch = ""}.get_ocloc_flags(); },
                   "architecture must be specified");

    const auto overridden = defaults.override_with(CompilerOptions {
        .optimize_level = "2",
        .fast_math = true,
        .large_grf = true,
        .extra_sycl_flags = {"-DTEST_OPTION=1"},
        .extra_build_flags = {"-ze-test-option"},
    });
    const auto sycl_flags = overridden.get_sycl_flags();
    DJ_HOST_ASSERT(sycl_flags.front() == "-O2");
    DJ_HOST_ASSERT(std::ranges::find(sycl_flags, "-ffast-math") != sycl_flags.end());
    DJ_HOST_ASSERT(std::ranges::find(sycl_flags, "-DTEST_OPTION=1") != sycl_flags.end());
    const auto build_flags = overridden.get_build_flags();
    DJ_HOST_ASSERT(build_flags.front() == "-ze-opt-large-register-file");
    DJ_HOST_ASSERT(build_flags.back() == "-ze-test-option");
    DJ_HOST_ASSERT(defaults.get_sycl_flags() == default_flags, "override_with mutated the runtime defaults");

    const auto source = get_increment_source(1);
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) != runtime.cache_key(source, overridden));
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) !=
                       runtime.cache_key(source, defaults.override_with(CompilerOptions{.aot = true})),
                   "ahead-of-time compilation must affect the cache key");
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) ==
                       runtime.cache_key(source, defaults.override_with(CompilerOptions{
                           .dump_llvm_ir = true})),
                   "dump options must not affect the cache key");

    auto sycl_boundary = defaults;
    sycl_boundary.sycl_flags = std::vector<std::string>{"-DTEST_BOUNDARY=1", "-ze-boundary"};
    sycl_boundary.build_flags = std::vector<std::string>{};
    auto build_boundary = defaults;
    build_boundary.sycl_flags = std::vector<std::string>{"-DTEST_BOUNDARY=1"};
    build_boundary.build_flags = std::vector<std::string>{"-ze-boundary"};
    DJ_HOST_ASSERT(runtime.cache_key(source, sycl_boundary) != runtime.cache_key(source, build_boundary),
                   "compiler and device option boundaries must affect the cache key");

    DJ_HOST_ASSERT(defaults.link_device_libs == true);
    DJ_HOST_ASSERT(not defaults.user_device_libs.has_value());
    DJ_HOST_ASSERT(defaults.get_bf16_device_lib() ==
                   (runtime.device.supports_native_bf16_conversions() ? "native" : "fallback"));
    DJ_HOST_ASSERT(not defaults.instruments_device_code());
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) !=
                       runtime.cache_key(source, defaults.override_with(CompilerOptions{.link_device_libs = false})),
                   "device library linking must affect the cache key");
    const auto other_bf16 = defaults.get_bf16_device_lib() == "native" ? "fallback" : "native";
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) !=
                       runtime.cache_key(source, defaults.override_with(CompilerOptions{.bf16_device_lib = other_bf16})),
                   "the bfloat16 device library must affect the cache key");
    expect_failure([&] { (void)CompilerOptions{.bf16_device_lib = "invalid"}.get_bf16_device_lib(); },
                   "must be `native` or `fallback`");
    DJ_HOST_ASSERT(runtime.cache_key(source, defaults) !=
                       runtime.cache_key(source, defaults.override_with(CompilerOptions{
                           .user_device_libs = std::vector<std::string>{"/tmp/user_device_lib.bc"}})),
                   "user device libraries must affect the cache key");

    const auto launch_defaults = LaunchOptions::default_options(runtime.env);
    DJ_HOST_ASSERT(launch_defaults.num_slm_bytes == 0);
    DJ_HOST_ASSERT(launch_defaults.launch_blocking == false);
    DJ_HOST_ASSERT(not launch_defaults.grid_dim.has_value());
    const auto launch_overridden = launch_defaults.override_with(LaunchOptions {
        .num_slm_bytes = 1024,
        .grid_dim = Dim3(2, 3, 4),
        .block_dim = Dim3(8),
        .launch_blocking = true,
    });
    DJ_HOST_ASSERT(launch_overridden.num_slm_bytes == 1024);
    DJ_HOST_ASSERT(launch_overridden.grid_dim->x == 2 and launch_overridden.grid_dim->y == 3 and
                   launch_overridden.grid_dim->z == 4);
    DJ_HOST_ASSERT(launch_overridden.block_dim->x == 8 and launch_overridden.block_dim->y == 1 and
                   launch_overridden.block_dim->z == 1);
    DJ_HOST_ASSERT(launch_overridden.launch_blocking == true);
}

void test_toolkit_discovery(const fs::path& cache_root) {
    set_env("TOOLKIT_TEST_JIT_CACHE_DIR", (cache_root / "toolkit").string());
    const auto compiler = make_runtime(
        get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test")->backend.toolkit.icpx;
    DJ_HOST_ASSERT(deep_jit::is_executable(compiler));

    set_env("TOOLKIT_TEST_JIT_SYCL_COMPILER", (cache_root / "missing_compiler").string());
    expect_failure([&] { (void)make_runtime(get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test"); },
                   "the SYCL compiler is not executable");

    set_env("TOOLKIT_TEST_JIT_SYCL_COMPILER", compiler.string());
    const auto overridden = make_runtime(
        get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test");
    DJ_HOST_ASSERT(overridden->backend.toolkit.icpx == compiler);
    DJ_HOST_ASSERT(not overridden->backend.compiler_info.version.empty());

    // Device libraries are discovered relative to the compiler, including
    // through a symlink that lives outside of the installation
    const auto device_lib_dir = overridden->backend.toolkit.device_lib_dir;
    if (device_lib_dir) {
        DJ_HOST_ASSERT(fs::is_regular_file(*device_lib_dir / "libsycl-crt.bc"));
        const auto link_dir = cache_root / "toolkit_symlink" / "bin";
        fs::create_directories(link_dir);
        fs::remove(link_dir / "icpx");
        fs::create_symlink(fs::canonical(compiler), link_dir / "icpx");
        set_env("TOOLKIT_TEST_JIT_SYCL_COMPILER", (link_dir / "icpx").string());
        const auto linked = make_runtime(get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test");
        DJ_HOST_ASSERT(linked->backend.toolkit.device_lib_dir == device_lib_dir,
                       "device libraries were not found through a compiler symlink");
        set_env("TOOLKIT_TEST_JIT_SYCL_COMPILER", compiler.string());
    } else {
        std::puts("  device library discovery skipped: no device libraries next to the compiler");
    }

    set_env("TOOLKIT_TEST_JIT_SYCL_DEVICE_LIB_DIR", cache_root.string());
    expect_failure([&] { (void)make_runtime(get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test"); },
                   "does not contain libsycl-crt.bc");
    if (device_lib_dir) {
        set_env("TOOLKIT_TEST_JIT_SYCL_DEVICE_LIB_DIR", device_lib_dir->string());
        const auto explicit_dir = make_runtime(get_test_project_dir() / "include_original", "TOOLKIT_TEST", "toolkit-test");
        DJ_HOST_ASSERT(explicit_dir->backend.toolkit.device_lib_dir == device_lib_dir);
    }
    unset_env("TOOLKIT_TEST_JIT_SYCL_DEVICE_LIB_DIR");
    unset_env("TOOLKIT_TEST_JIT_SYCL_COMPILER");
    unset_env("TOOLKIT_TEST_JIT_CACHE_DIR");
}

void test_artifact_and_metadata(Runtime& runtime) {
    const auto source = get_increment_source(3);
    const auto artifact = runtime.compile_without_load("artifact_metadata", source);
    check_artifact(artifact, source);
    DJ_HOST_ASSERT(not fs::exists(artifact / "kernel.bin"), "a non-AOT build produced a native binary");
    const auto metadata = deep_jit::read(artifact / "meta.json");
    DJ_HOST_ASSERT(metadata.find("\"command\":") != std::string::npos);
    DJ_HOST_ASSERT(metadata.find("\"compiler_info\":") != std::string::npos);
    DJ_HOST_ASSERT(metadata.find("\"compiler_options\":") != std::string::npos);
    DJ_HOST_ASSERT(metadata.find("-fsycl-device-only") != std::string::npos);
    DJ_HOST_ASSERT(metadata.find("ocloc compile") == std::string::npos,
                   "a non-AOT build recorded an ocloc command");
}

void test_increment_and_cache(Runtime& runtime) {
    const auto first_source = get_increment_source(3);
    const auto second_source = get_increment_source(4);
    const auto first_kernel = runtime.compile("scalar_increment", first_source);
    const auto first_kernel_again = runtime.compile("scalar_increment", first_source);
    const auto second_kernel = runtime.compile("scalar_increment", second_source);
    DJ_HOST_ASSERT(first_kernel == first_kernel_again);
    DJ_HOST_ASSERT(first_kernel != second_kernel);
    DJ_HOST_ASSERT(first_kernel->name == "__sycl_kernel_scalar_increment_kernel",
                   "unexpected kernel name: {}", first_kernel->name);
    DJ_HOST_ASSERT(first_kernel->num_args == 2);
    DJ_HOST_ASSERT(launch_increment(runtime, first_kernel, 9) == 12);
    DJ_HOST_ASSERT(launch_increment(runtime, first_kernel, 17) == 20);
    DJ_HOST_ASSERT(launch_increment(runtime, second_kernel, 9) == 13);
}

void test_template_wrapper_entry(Runtime& runtime) {
    const auto first_source = get_template_wrapper_source(5);
    const auto second_source = get_template_wrapper_source(9);
    const auto first_kernel = runtime.compile("template_wrapper_increment", first_source);
    const auto first_kernel_again = runtime.compile("template_wrapper_increment", first_source);
    const auto second_kernel = runtime.compile("template_wrapper_increment", second_source);

    DJ_HOST_ASSERT(first_kernel == first_kernel_again);
    DJ_HOST_ASSERT(first_kernel != second_kernel);
    DJ_HOST_ASSERT(first_kernel->name == "__sycl_kernel_template_wrapper_increment_kernel",
                   "unexpected wrapper kernel name: {}", first_kernel->name);
    DJ_HOST_ASSERT(first_kernel->num_args == 2);
    DJ_HOST_ASSERT(launch_increment(runtime, first_kernel, 7) == 12);
    DJ_HOST_ASSERT(launch_increment(runtime, second_kernel, 7) == 16);
}

void test_launch_validation(Runtime& runtime) {
    const auto kernel = runtime.compile("launch_validation", get_increment_source(3));
    DeviceBuffer output(sizeof(int));
    expect_failure([&] { runtime.launch(kernel, {}, output.as<int>(), 1); },
                   "grid dimension must be specified");
    expect_failure([&] { runtime.launch(kernel, {.grid_dim = Dim3(1)}, output.as<int>(), 1); },
                   "block dimension must be specified");
    expect_failure([&] {
        runtime.launch(kernel, {.num_slm_bytes = -1, .grid_dim = Dim3(1), .block_dim = Dim3(1)},
                       output.as<int>(), 1);
    }, "shared local memory size must not be negative");
    expect_failure([&] {
        runtime.launch(kernel, {.grid_dim = Dim3(0), .block_dim = Dim3(1)}, output.as<int>(), 1);
    }, "grid dimensions must be positive");
    expect_failure([&] {
        runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1, 0, 1)}, output.as<int>(), 1);
    }, "block dimensions must be positive");
    expect_failure([&] {
        runtime.launch(kernel, {.stream = nullptr, .grid_dim = Dim3(1), .block_dim = Dim3(1)},
                       output.as<int>(), 1);
    }, "stream must not be null");
    expect_failure([&] {
        runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int>());
    }, "expects 2 arguments but 1 were given");
    expect_failure([&] {
        runtime.launch(kernel, {.num_slm_bytes = 64, .grid_dim = Dim3(1), .block_dim = Dim3(1)},
                       output.as<int>(), 1);
    }, "expects 2 arguments but 3 were given");
    expect_failure([&] {
        runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1), .num_dims = 0},
                       output.as<int>(), 1);
    }, "launch dimension must be 1, 2, or 3");
    expect_failure([&] {
        runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1), .num_dims = 4},
                       output.as<int>(), 1);
    }, "launch dimension must be 1, 2, or 3");
}

void test_explicit_stream(Runtime& runtime) {
    const auto kernel = runtime.compile("explicit_stream", get_increment_source(5));
    DeviceBuffer output(sizeof(int));
    auto& queue = get_queue();
    runtime.launch(kernel, {.stream = &queue, .grid_dim = Dim3(1), .block_dim = Dim3(1)},
                   output.as<int>(), 6);
    queue.wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int>(output).front() == 11);
}

void test_launch_blocking(Runtime& runtime) {
    const auto kernel = runtime.compile("launch_blocking", get_increment_source(8));
    DeviceBuffer output(sizeof(int));
    runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1), .launch_blocking = true},
                   output.as<int>(), 3);
    DJ_HOST_ASSERT(copy_from_device<int>(output).front() == 11,
                   "a blocking launch returned before the kernel completed");
}

void test_mixed_arguments(Runtime& runtime) {
    const auto kernel = runtime.compile("mixed_arguments", get_source("mixed_argument_echo.hpp"));
    DJ_HOST_ASSERT(kernel->num_args == 8);
    DeviceBuffer output_i8(sizeof(int8_t));
    DeviceBuffer output_f32(sizeof(float));
    DeviceBuffer output_i64(sizeof(int64_t));
    DeviceBuffer output_f64(sizeof(double));
    const int8_t value_i8 = -7;
    const float value_f32 = 1.5f;
    const int64_t value_i64 = 1234567890123ll;
    const double value_f64 = 0.25;
    runtime.launch(
        kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)},
        output_i8.as<int8_t>(), value_i8,
        output_f32.as<float>(), value_f32,
        output_i64.as<int64_t>(), value_i64,
        output_f64.as<double>(), value_f64);
    get_queue().wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int8_t>(output_i8).front() == value_i8);
    DJ_HOST_ASSERT(copy_from_device<float>(output_f32).front() == value_f32);
    DJ_HOST_ASSERT(copy_from_device<int64_t>(output_i64).front() == value_i64);
    DJ_HOST_ASSERT(copy_from_device<double>(output_f64).front() == value_f64);
}

void test_multidimensional_launch(Runtime& runtime) {
    constexpr Dim3 grid_dim(2, 3, 2);
    constexpr Dim3 block_dim(4, 2, 2);
    constexpr int num_groups = grid_dim.x * grid_dim.y * grid_dim.z;
    constexpr int group_size = block_dim.x * block_dim.y * block_dim.z;
    constexpr int num_values = num_groups * group_size;

    const auto kernel = runtime.compile("multidimensional_launch", get_source("multidimensional_launch.hpp"));
    DeviceBuffer output(num_values * sizeof(int));
    runtime.launch(
        kernel, {.grid_dim = grid_dim, .block_dim = block_dim},
        output.as<int>(),
        static_cast<int>(grid_dim.x), static_cast<int>(grid_dim.y),
        static_cast<int>(block_dim.x), static_cast<int>(block_dim.y), static_cast<int>(block_dim.z));
    get_queue().wait_and_throw();

    const auto result = copy_from_device<int>(output);
    for (uint32_t group_z = 0; group_z < grid_dim.z; ++ group_z)
    for (uint32_t group_y = 0; group_y < grid_dim.y; ++ group_y)
    for (uint32_t group_x = 0; group_x < grid_dim.x; ++ group_x)
    for (uint32_t local_z = 0; local_z < block_dim.z; ++ local_z)
    for (uint32_t local_y = 0; local_y < block_dim.y; ++ local_y)
    for (uint32_t local_x = 0; local_x < block_dim.x; ++ local_x) {
        const auto group = (group_z * grid_dim.y + group_y) * grid_dim.x + group_x;
        const auto local = (local_z * block_dim.y + local_y) * block_dim.x + local_x;
        const auto index = group * group_size + local;
        const auto expected = static_cast<int>(
            ((((group_z * 10 + group_y) * 10 + group_x) * 10 + local_z) * 10 + local_y) * 10 + local_x);
        DJ_HOST_ASSERT(result[index] == expected,
                       "multidimensional launch produced {} instead of {} at {}",
                       result[index], expected, index);
    }
}

void test_launch_dimensions(Runtime& runtime) {
    {
        constexpr Dim3 grid_dim(5);
        constexpr Dim3 block_dim(7);
        constexpr int num_values = grid_dim.x * block_dim.x;
        DeviceBuffer output(num_values * sizeof(int));
        const auto kernel = runtime.compile("linear_index_dim1", get_source("linear_index_dim1.hpp"));
        runtime.launch(
            kernel, {.grid_dim = grid_dim, .block_dim = block_dim, .num_dims = 1},
            output.as<int>(), num_values);
        get_queue().wait_and_throw();
        const auto result = copy_from_device<int>(output);
        for (int index = 0; index < num_values; ++ index)
            DJ_HOST_ASSERT(result[index] == index, "dim1 linear index mismatch at {}", index);
    }

    {
        constexpr Dim3 grid_dim(3, 4);
        constexpr Dim3 block_dim(5, 2);
        constexpr int num_values = grid_dim.x * grid_dim.y * block_dim.x * block_dim.y;
        DeviceBuffer output(num_values * sizeof(int));
        const auto kernel = runtime.compile("linear_index_dim2", get_source("linear_index_dim2.hpp"));
        runtime.launch(
            kernel, {.grid_dim = grid_dim, .block_dim = block_dim, .num_dims = 2},
            output.as<int>(), num_values);
        get_queue().wait_and_throw();
        const auto result = copy_from_device<int>(output);
        for (int index = 0; index < num_values; ++ index)
            DJ_HOST_ASSERT(result[index] == index, "dim2 linear index mismatch at {}", index);
    }

    {
        constexpr Dim3 grid_dim(2, 3, 4);
        constexpr Dim3 block_dim(3, 2, 5);
        constexpr int num_values = grid_dim.x * grid_dim.y * grid_dim.z *
                                   block_dim.x * block_dim.y * block_dim.z;
        DeviceBuffer output(num_values * sizeof(int));
        const auto kernel = runtime.compile("linear_index_dim3", get_source("linear_index_dim3.hpp"));
        runtime.launch(
            kernel, {.grid_dim = grid_dim, .block_dim = block_dim, .num_dims = 3},
            output.as<int>(), num_values);
        get_queue().wait_and_throw();
        const auto result = copy_from_device<int>(output);
        for (int index = 0; index < num_values; ++ index)
            DJ_HOST_ASSERT(result[index] == index, "dim3 linear index mismatch at {}", index);
    }
}

void test_dynamic_slm(Runtime& runtime) {
    const auto kernel = runtime.compile("dynamic_slm", get_source("dynamic_slm_checksum.hpp"));
    DJ_HOST_ASSERT(kernel->num_args == 3);
    const auto max_slm_bytes = runtime.device.get_num_slm_bytes();
    for (const int num_bytes : {32, 1024, 8192, 65536}) {
        if (num_bytes > max_slm_bytes)
            continue;
        DeviceBuffer output(2 * sizeof(uint32_t));
        runtime.launch(
            kernel, {.num_slm_bytes = num_bytes, .grid_dim = Dim3(1), .block_dim = Dim3(32)},
            output.as<uint32_t>(), static_cast<uint32_t>(num_bytes));
        get_queue().wait_and_throw();

        const auto result = copy_from_device<uint32_t>(output);
        uint32_t expected_checksum = 0;
        for (int offset = 0; offset < num_bytes; ++ offset)
            expected_checksum += static_cast<uint8_t>(offset);
        DJ_HOST_ASSERT(result[0] == static_cast<uint32_t>(num_bytes));
        DJ_HOST_ASSERT(result[1] == expected_checksum,
                       "shared local memory checksum mismatch for {} bytes", num_bytes);
    }
}

void test_macro_selected_argument(Runtime& runtime) {
    const auto source = get_source("macro_selected_argument.hpp");
    const auto narrow_kernel = runtime.compile("macro_argument_narrow", source);
    const auto wide_kernel = runtime.compile("macro_argument_wide", source, CompilerOptions {
        .extra_sycl_flags = {"-DTEST_WIDE_ARGUMENT=1"},
    });
    DJ_HOST_ASSERT(narrow_kernel != wide_kernel);

    DeviceBuffer output(sizeof(int64_t));
    const int32_t narrow_value = -12345;
    runtime.launch(narrow_kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int64_t>(), narrow_value);
    get_queue().wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int64_t>(output).front() == narrow_value);

    const int64_t wide_value = 0x123456789abcdefll;
    runtime.launch(wide_kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int64_t>(), wide_value);
    get_queue().wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int64_t>(output).front() == wide_value);
}

void test_generated_float_literals(Runtime& runtime) {
    const auto make_source = [](const float value) {
        const auto literal = std::format("{}0x{:a}f", std::signbit(value) ? "-" : "", std::abs(value));
        return std::format("#define TEST_FLOAT_VALUE {}\n#include <kernels/generated_float_literal.hpp>\n", literal);
    };
    for (const float value : {0.1f, 1.0f, -3.5f, 1e-8f}) {
        const auto kernel = runtime.compile("generated_float_literal", make_source(value));
        DeviceBuffer output(sizeof(float));
        runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<float>());
        get_queue().wait_and_throw();
        DJ_HOST_ASSERT(copy_from_device<float>(output).front() == value,
                       "generated float literal was not preserved");
    }
}

void test_compiler_options(Runtime& runtime) {
    const auto source = get_source("compiler_option_value.hpp");
    const auto first = runtime.compile("compiler_option", source, CompilerOptions {
        .extra_sycl_flags = {"-DTEST_COMPILER_OPTION=31"},
    });
    const auto second = runtime.compile("compiler_option", source, CompilerOptions {
        .extra_sycl_flags = {"-DTEST_COMPILER_OPTION=47"},
    });
    DJ_HOST_ASSERT(first != second);

    DeviceBuffer output(sizeof(int));
    runtime.launch(first, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int>());
    get_queue().wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int>(output).front() == 31);
    runtime.launch(second, {.grid_dim = Dim3(1), .block_dim = Dim3(1)}, output.as<int>());
    get_queue().wait_and_throw();
    DJ_HOST_ASSERT(copy_from_device<int>(output).front() == 47);
}

void test_ahead_of_time_compilation(Runtime& runtime) {
    if (not runtime.backend.toolkit.ocloc) {
        std::puts("  skipped: ocloc was not found");
        return;
    }

    const auto source = get_increment_source(11);
    const auto jit_artifact = runtime.compile_without_load("aot_compilation", source);
    const auto aot_artifact = runtime.compile_without_load(
        "aot_compilation", source, CompilerOptions {.aot = true});
    DJ_HOST_ASSERT(jit_artifact != aot_artifact, "AOT compilation reused the load-time compiled artifact");
    check_artifact(aot_artifact, source);
    DJ_HOST_ASSERT(fs::is_regular_file(aot_artifact / "kernel.bin") and
                   fs::file_size(aot_artifact / "kernel.bin") > 0,
                   "ocloc did not produce a native binary");
    DJ_HOST_ASSERT(not fs::exists(aot_artifact / "build_flags.txt"),
                   "device compiler options were stored for an AOT artifact");
    DJ_HOST_ASSERT(deep_jit::read(aot_artifact / "meta.json").find("ocloc compile") != std::string::npos);

    const auto kernel = runtime.compile("aot_compilation", source, CompilerOptions {.aot = true});
    DJ_HOST_ASSERT(launch_increment(runtime, kernel, 4) == 15);
}

void test_sycl_kernel_compiler(Runtime& runtime) {
    const auto source = get_increment_source(9);
    const CompilerOptions options {
        .use_kernel_compiler = true,
        .kernel_name = "scalar_increment_kernel",
    };

    // No external compiler ran, but the entry is an ordinary SPIR-V entry
    const auto artifact = runtime.compile_without_load("kernel_compiler", source, options);
    check_artifact(artifact, source);
    DJ_HOST_ASSERT(deep_jit::read(artifact / "meta.json").find("sycl_ext_oneapi_kernel_compiler") != std::string::npos,
                   "the kernel compiler was not recorded: {}", artifact.string());

    // `load()` resolves the SPIR-V entry point, not the name given to compile
    const auto kernel = runtime.compile("kernel_compiler", source, options);
    DJ_HOST_ASSERT(kernel->name == "__sycl_kernel_scalar_increment_kernel",
                   "unexpected kernel name: {}", kernel->name);
    DJ_HOST_ASSERT(kernel->num_args == 2);
    DJ_HOST_ASSERT(launch_increment(runtime, kernel, 4) == 13);

    DJ_HOST_ASSERT(runtime.cache_key(source, runtime.default_compiler_options.override_with(options)) !=
                       runtime.cache_key(source, runtime.default_compiler_options),
                   "the kernel compiler must use its own cache entries");
    expect_failure([&] {
        runtime.compile("kernel_compiler", source, CompilerOptions {.use_kernel_compiler = true});
    }, "kernel name must be specified");
}

// Launches `device_lib_functions_kernel` and checks every device library call
// against the host, skipping the bfloat16 result when it was left out
void check_device_lib_functions(Runtime& runtime,
                                const std::shared_ptr<deep_jit::xpu::Kernel>& kernel,
                                const bool check_bf16 = true) {
    const std::vector<float> input = {1.5f, -2.25f, 0.375f, 3.0f};
    const int count = static_cast<int>(input.size());
    DeviceBuffer input_buffer(input.size() * sizeof(float));
    DeviceBuffer bf16_buffer(input.size() * sizeof(uint16_t));
    DeviceBuffer saturated_buffer(input.size() * sizeof(float));
    DeviceBuffer erfc_buffer(input.size() * sizeof(float));
    copy_to_device(input_buffer, input);
    runtime.launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(count)},
                   input_buffer.as<float>(), bf16_buffer.as<uint16_t>(),
                   saturated_buffer.as<float>(), erfc_buffer.as<float>(), count);
    get_queue().wait_and_throw();
    const auto bf16_bits = copy_from_device<uint16_t>(bf16_buffer);
    const auto saturated = copy_from_device<float>(saturated_buffer);
    const auto erfc_values = copy_from_device<float>(erfc_buffer);
    for (int i = 0; i < count; ++i) {
        // Every input is exactly representable in bfloat16
        const auto expected_bits = static_cast<uint16_t>(std::bit_cast<uint32_t>(input[i]) >> 16);
        DJ_HOST_ASSERT(not check_bf16 or bf16_bits[i] == expected_bits,
                       "bfloat16 conversion of {}: {:#06x}", input[i], bf16_bits[i]);
        DJ_HOST_ASSERT(saturated[i] == std::clamp(input[i], 0.0f, 1.0f), "saturate({}) = {}", input[i], saturated[i]);
        DJ_HOST_ASSERT(std::abs(erfc_values[i] - std::erfc(input[i])) <= 1e-5f, "erfc({}) = {}", input[i], erfc_values[i]);
    }
}

void test_device_libraries(Runtime& runtime) {
    if (not runtime.backend.toolkit.device_lib_dir) {
        std::puts("  skipped: SYCL device libraries were not found");
        return;
    }

    const auto source = get_source("device_lib_functions.hpp");
    const auto artifact = runtime.compile_without_load("device_libs", source);
    const auto metadata = deep_jit::read(artifact / "meta.json");
    for (const auto& expected : {"-mlink-builtin-bitcode", "libsycl-crt.bc", "libsycl-cmath.bc", "libsycl-imf.bc"})
        DJ_HOST_ASSERT(metadata.find(expected) != std::string::npos, "device library not linked: {}", expected);

    check_device_lib_functions(runtime, runtime.compile("device_libs", source));
    check_device_lib_functions(runtime, runtime.compile(
        "device_libs", source, CompilerOptions{.bf16_device_lib = "fallback"}));

    // User-provided bitcode libraries are appended to the built-in list.
    const auto cmath_lib = *runtime.backend.toolkit.device_lib_dir / "libsycl-cmath.bc";
    DJ_HOST_ASSERT(fs::is_regular_file(cmath_lib), "missing test input device library: {}", cmath_lib.string());
    const auto temp_dir = fs::temp_directory_path() / ("deep_jit_xpu_user_lib_" + deep_jit::get_uuid());
    fs::create_directories(temp_dir);
    const auto user_lib = temp_dir / "user_cmath_copy.bc";
    fs::copy_file(cmath_lib, user_lib, fs::copy_options::overwrite_existing);
    const auto user_artifact = runtime.compile_without_load(
        "device_libs_with_user_lib", source, CompilerOptions {
            .user_device_libs = std::vector<std::string>{user_lib.string()},
        });
    const auto user_metadata = deep_jit::read(user_artifact / "meta.json");
    DJ_HOST_ASSERT(user_metadata.find("user_cmath_copy.bc") != std::string::npos,
                   "user device library not linked: {}", user_lib.string());
    fs::remove_all(temp_dir);

    // Without the device libraries the module still imports their functions
    expect_failure([&] {
        (void)runtime.compile("device_libs", source, CompilerOptions{.link_device_libs = false});
    }, "ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED");
}

void test_kernel_compiler_device_libraries(Runtime& runtime) {
    const auto source = get_source("device_lib_functions.hpp");
    const CompilerOptions options {
        .use_kernel_compiler = true,
        .kernel_name = "device_lib_functions_kernel",
    };

    // The kernel compiler links the C runtime, cmath, and imf libraries itself
    auto without_bf16 = options;
    without_bf16.link_device_libs = false;
    without_bf16.extra_sycl_flags = {"-DTEST_NO_BF16"};
    check_device_lib_functions(runtime, runtime.compile("kernel_compiler_device_libs", source, without_bf16), false);

    // The bfloat16 libraries are only linked when the program is built, which
    // leaves no SPIR-V module to extract unless DeepJIT links one in
    auto without_libs = options;
    without_libs.link_device_libs = false;
    expect_failure([&] {
        (void)runtime.compile("kernel_compiler_device_libs", source, without_libs);
    }, "did not produce a SPIR-V module");

    if (not runtime.backend.toolkit.kernel_compiler_device_lib_dir) {
        std::puts("  skipped bfloat16: the SYCL runtime device libraries were not found");
        return;
    }
    const auto artifact = runtime.compile_without_load("kernel_compiler_device_libs", source, options);
    const auto metadata = deep_jit::read(artifact / "meta.json");
    const auto bf16_lib = "libsycl-" + runtime.default_compiler_options.get_bf16_device_lib() + "-bfloat16.bc";
    DJ_HOST_ASSERT(metadata.find(bf16_lib) != std::string::npos, "bfloat16 device library not linked: {}", bf16_lib);
    check_device_lib_functions(runtime, runtime.compile("kernel_compiler_device_libs", source, options));

    auto fallback = options;
    fallback.bf16_device_lib = "fallback";
    check_device_lib_functions(runtime, runtime.compile("kernel_compiler_device_libs", source, fallback));
}

void test_large_grf(Runtime& runtime) {
    const auto source = get_increment_source(13);
    const auto artifact = runtime.compile_without_load(
        "large_grf", source, CompilerOptions {.large_grf = true});
    DJ_HOST_ASSERT(deep_jit::read(artifact / "build_flags.txt") == "-ze-opt-large-register-file");
    const auto kernel = runtime.compile("large_grf", source, CompilerOptions {.large_grf = true});
    DJ_HOST_ASSERT(launch_increment(runtime, kernel, 2) == 15);
}

void test_arch_override(const fs::path& cache_root) {
    set_env("ARCH_TEST_JIT_CACHE_DIR", (cache_root / "architecture").string());
    const auto runtime = make_runtime(
        get_test_project_dir() / "include_original", "ARCH_TEST", "architecture-test");
    const auto arch = runtime->device.get_arch();
    const auto artifact = runtime->compile_without_load(
        "architecture", get_increment_source(2), CompilerOptions {.arch = arch});
    const auto metadata = deep_jit::read(artifact / "meta.json");
    DJ_HOST_ASSERT(metadata.find(std::format("\"arch\":\"{}\"", arch)) != std::string::npos);
    unset_env("ARCH_TEST_JIT_CACHE_DIR");
}

void test_include_contents(const fs::path& cache_root) {
    const auto root = get_test_project_dir();
    set_env("INCLUDE_ORIGINAL_JIT_CACHE_DIR", (cache_root / "include_shared").string());
    set_env("INCLUDE_SAME_JIT_CACHE_DIR", (cache_root / "include_shared").string());
    set_env("INCLUDE_CHANGED_JIT_CACHE_DIR", (cache_root / "include_shared").string());
    const auto source = std::string("#include <test_xpu/tracked_vector_add.hpp>\n");
    const auto original = make_runtime(root / "include_original", "INCLUDE_ORIGINAL");
    const auto same = make_runtime(root / "include_same_content", "INCLUDE_SAME");
    const auto changed = make_runtime(root / "include_changed_content", "INCLUDE_CHANGED");
    const auto original_artifact = original->compile_without_load("tracked_include", source);
    const auto same_artifact = same->compile_without_load("tracked_include", source);
    const auto changed_artifact = changed->compile_without_load("tracked_include", source);
    DJ_HOST_ASSERT(original_artifact == same_artifact);
    DJ_HOST_ASSERT(original_artifact != changed_artifact);
    unset_env("INCLUDE_ORIGINAL_JIT_CACHE_DIR");
    unset_env("INCLUDE_SAME_JIT_CACHE_DIR");
    unset_env("INCLUDE_CHANGED_JIT_CACHE_DIR");
}

void test_relocated_wheel_include_dir(const fs::path& cache_root) {
    const auto root = get_test_project_dir();
    const auto wheel_cache = cache_root / "wheel_include_relocation";
    const auto environment_a_include = cache_root / "environment_a/site-packages/deep_jit/include";
    const auto environment_b_include = cache_root / "environment_b/site-packages/deep_jit/include";
    const auto header = fs::path("deep_jit/wheel_marker.hpp");
    deep_jit::make_dirs((environment_a_include / header).parent_path());
    deep_jit::make_dirs((environment_b_include / header).parent_path());
    deep_jit::write_file_sync(environment_a_include / header, "#pragma once\n");
    deep_jit::write_file_sync(environment_b_include / header, "#pragma once\n");

    const auto source = "#include <deep_jit/wheel_marker.hpp>\n" + get_increment_source(73);
    const auto make_environment_runtime = [&](const fs::path& include_dir) {
        return std::make_shared<Runtime>(deep_jit::Config(
            root, "WHEEL_INCLUDE", "xpu-test-signature",
            std::vector<fs::path>{include_dir, root},
            std::vector<std::string>{"deep_jit/", "kernels/"}));
    };

    set_env("WHEEL_INCLUDE_JIT_CACHE_DIR", wheel_cache.string());
    const auto environment_a = make_environment_runtime(environment_a_include);
    const auto first_artifact = environment_a->compile_without_load("wheel_include_relocation", source);
    check_artifact(first_artifact, source);
    const auto first_metadata = deep_jit::read(first_artifact / "meta.json");
    DJ_HOST_ASSERT(first_metadata.find(environment_a_include.string()) != std::string::npos);

    const auto environment_b = make_environment_runtime(environment_b_include);
    DJ_HOST_ASSERT(environment_a->cache_key(source, environment_a->default_compiler_options) ==
                       environment_b->cache_key(source, environment_b->default_compiler_options),
                   "relocating an identical wheel include directory changed the XPU cache key");
    environment_b->backend.toolkit.icpx = cache_root / "compiler_must_not_run";
    const auto second_artifact = environment_b->compile_without_load("wheel_include_relocation", source);
    DJ_HOST_ASSERT(second_artifact == first_artifact,
                   "relocating an identical wheel include directory triggered XPU compilation");
    DJ_HOST_ASSERT(deep_jit::read(second_artifact / "meta.json") == first_metadata,
                   "an XPU cache hit rewrote metadata after the wheel include directory moved");
    check_tmp_is_empty(wheel_cache);
    unset_env("WHEEL_INCLUDE_JIT_CACHE_DIR");
}

void test_untracked_dependency() {
    const auto root = get_test_project_dir();
    const auto source = get_source("untracked_dependency.hpp");
    const auto original = make_runtime(
        root / "include_original", "UNTRACKED_ORIGINAL", "untracked",
        root / "third_party_original");
    const auto changed = make_runtime(
        root / "include_original", "UNTRACKED_CHANGED", "untracked",
        root / "third_party_changed_content");
    DJ_HOST_ASSERT(original->cache_key(source, original->default_compiler_options) ==
                   changed->cache_key(source, changed->default_compiler_options));
}

void test_kernel_count(Runtime& runtime) {
    const auto no_kernel_source = get_source("no_entry_kernel.hpp");
    check_artifact(runtime.compile_without_load("no_entry", no_kernel_source), no_kernel_source);
    expect_failure([&] { runtime.compile("no_entry", no_kernel_source); }, "expected at least one kernel");

    const auto multiple_source = get_source("multiple_entry_kernels.hpp");
    check_artifact(runtime.compile_without_load("multiple_entries", multiple_source), multiple_source);
    expect_failure([&] { runtime.compile("multiple_entries", multiple_source); }, "expected exactly one kernel");
}

void test_kernel_lifecycle(const fs::path& cache_root) {
    const auto include_dir = get_test_project_dir() / "include_original";
    set_env("KERNEL_LIFECYCLE_JIT_CACHE_DIR", (cache_root / "kernel_lifecycle").string());
    const auto runtime = make_runtime(include_dir, "KERNEL_LIFECYCLE", "kernel-lifecycle");

    const auto missing_dir = cache_root / "missing_module";
    deep_jit::make_dirs(missing_dir);
    expect_failure([&] { (void)deep_jit::XPU::load(missing_dir, runtime->env); }, "missing XPU device binary");

    // NOTES: a malformed SPIR-V module is not tested here because the Level Zero
    // compiler terminates the process instead of failing `zeModuleCreate`
    const auto source = get_increment_source(34);
    const auto kernel = runtime->compile("kernel_lifecycle", source);
    DJ_HOST_ASSERT(launch_increment(*runtime, kernel, 1) == 35);
    kernel->unload();
    kernel->unload();
    expect_failure([&] {
        runtime->launch(kernel, {.grid_dim = Dim3(1), .block_dim = Dim3(1)});
    }, "kernel must be loaded before launch");

    const auto reloaded = make_runtime(include_dir, "KERNEL_LIFECYCLE", "kernel-lifecycle");
    DJ_HOST_ASSERT(launch_increment(*reloaded, reloaded->compile("kernel_lifecycle", source), 2) == 36,
                   "kernel could not be reloaded from the disk cache after unload");
    unset_env("KERNEL_LIFECYCLE_JIT_CACHE_DIR");
}

void test_multiple_runtimes(const fs::path& cache_root) {
    set_env("MULTI_A_JIT_CACHE_DIR", (cache_root / "multiple_runtimes").string());
    set_env("MULTI_B_JIT_CACHE_DIR", (cache_root / "multiple_runtimes").string());
    const auto first = make_runtime(get_test_project_dir() / "include_original", "MULTI_A", "multi-runtime");
    const auto second = make_runtime(get_test_project_dir() / "include_original", "MULTI_B", "multi-runtime");
    const auto source = get_increment_source(6);
    const auto first_artifact = first->compile_without_load("multiple_runtimes", source);
    const auto second_artifact = second->compile_without_load("multiple_runtimes", source);
    DJ_HOST_ASSERT(first_artifact == second_artifact);
    DJ_HOST_ASSERT(first->compile("multiple_runtimes", source) != second->compile("multiple_runtimes", source));
    unset_env("MULTI_A_JIT_CACHE_DIR");
    unset_env("MULTI_B_JIT_CACHE_DIR");
}

void test_secondary_cache(const fs::path& cache_root) {
    const auto primary = cache_root / "secondary_primary";
    const auto secondary = cache_root / "secondary_lookup";
    set_env("SECONDARY_WRITER_JIT_CACHE_DIR", secondary.string());
    const auto writer = make_runtime(
        get_test_project_dir() / "include_original", "SECONDARY_WRITER", "secondary-cache");
    const auto source = get_increment_source(12);
    const auto secondary_artifact = writer->compile_without_load("secondary_cache", source);
    set_env("SECONDARY_READER_JIT_CACHE_DIR", primary.string() + ":" + secondary.string());
    const auto reader = make_runtime(
        get_test_project_dir() / "include_original", "SECONDARY_READER", "secondary-cache");
    DJ_HOST_ASSERT(reader->compile_without_load("secondary_cache", source) == secondary_artifact);
    DJ_HOST_ASSERT(not fs::exists(primary / "cache"));
    unset_env("SECONDARY_WRITER_JIT_CACHE_DIR");
    unset_env("SECONDARY_READER_JIT_CACHE_DIR");
}

void test_lazy_runtime(const fs::path& cache_root) {
    const auto lazy_cache = cache_root / "lazy_runtime";
    set_env("LAZY_RUNTIME_JIT_CACHE_DIR", lazy_cache.string());
    int num_initializations = 0;
    auto lazy = deep_jit::create_lazy_jit<deep_jit::XPU>(deep_jit::Config(
        get_test_project_dir(), "LAZY_RUNTIME", "lazy-runtime",
        {get_test_project_dir() / "include_original", get_test_project_dir()},
        {"test_xpu/", "kernels/"}));
    DJ_HOST_ASSERT(not fs::exists(lazy_cache), "the lazy runtime touched the cache before first use");
    const auto first = lazy.get();
    const auto second = lazy.get();
    DJ_HOST_ASSERT(first == second and first != nullptr);
    DJ_HOST_ASSERT(launch_increment(*first, first->compile("lazy_runtime", get_increment_source(14)), 1) == 15);
    DJ_HOST_ASSERT(num_initializations == 0);
    unset_env("LAZY_RUNTIME_JIT_CACHE_DIR");
}

void test_invalid_tag(Runtime& runtime) {
    expect_failure([&] { runtime.compile("invalid/tag", get_increment_source(1)); },
                   "cache tag must contain only letters, digits, or underscores");
    expect_failure([&] { runtime.compile("", get_increment_source(1)); },
                   "cache tag must contain only letters, digits, or underscores");
}

void test_compiler_failure_cleanup(Runtime& runtime, const fs::path& cache_root) {
    expect_failure(
        [&] { runtime.compile_without_load("invalid_source", "this is not valid SYCL source\n"); },
        "command failed");
    check_tmp_is_empty(cache_root);
}

void test_dump_llvm_ir(const fs::path& cache_root) {
    set_env("DUMP_TEST_JIT_CACHE_DIR", (cache_root / "dump").string());
    const auto runtime = make_runtime(
        get_test_project_dir() / "include_original", "DUMP_TEST", "dump-test");
    runtime->default_compiler_options.dump_llvm_ir = true;
    const auto source = get_increment_source(5);
    const auto artifact = runtime->compile_without_load("dump_llvm_ir", source);
    DJ_HOST_ASSERT(fs::is_regular_file(artifact / "kernel.bc") and fs::file_size(artifact / "kernel.bc") > 0,
                   "device LLVM IR dump was not generated");

    const auto artifact_without_dump = runtime->compile_without_load(
        "dump_cache_hit", source, CompilerOptions {.dump_llvm_ir = false});
    DJ_HOST_ASSERT(not fs::exists(artifact_without_dump / "kernel.bc"));
    DJ_HOST_ASSERT(runtime->compile_without_load("dump_cache_hit", source) == artifact_without_dump);
    DJ_HOST_ASSERT(not fs::exists(artifact_without_dump / "kernel.bc"),
                   "dump option unexpectedly rebuilt an existing cache entry");
    unset_env("DUMP_TEST_JIT_CACHE_DIR");
}

void test_launch_overhead(Runtime& runtime) {
    const auto kernel = runtime.compile("launch_overhead", get_source("launch_overhead_noop.hpp"));
    DeviceBuffer output(sizeof(int));
    constexpr int num_warmups = 100;
    constexpr int num_launches = 2000;
    const LaunchOptions options {.grid_dim = Dim3(1), .block_dim = Dim3(1)};
    for (int index = 0; index < num_warmups; ++ index)
        runtime.launch(kernel, options, output.as<int>(), 0);
    get_queue().wait_and_throw();

    const auto begin = std::chrono::steady_clock::now();
    for (int index = 0; index < num_launches; ++ index)
        runtime.launch(kernel, options, output.as<int>(), 0);
    get_queue().wait_and_throw();
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    std::printf("  XPU launch overhead: %.3f us\n", elapsed / num_launches);
    std::fflush(stdout);
}

void test_python_api(pybind11::module_& module, const std::shared_ptr<Runtime>& runtime) {
    const auto initialized_runtime = python_api_jit.get();
    const auto first = module.attr("get_jit")().cast<std::shared_ptr<Runtime>>();
    const auto second = module.attr("get_jit")().cast<std::shared_ptr<Runtime>>();
    DJ_HOST_ASSERT(first == initialized_runtime and second == initialized_runtime,
                   "Python get_jit() did not return the registered runtime");

    python_api_jit = deep_jit::LazyInit<Runtime>([runtime] {
        ++ python_api_num_initializations;
        return runtime;
    });
    const auto third = module.attr("get_jit")().cast<std::shared_ptr<Runtime>>();
    DJ_HOST_ASSERT(third == runtime and third != first, "Python get_jit() did not follow lazy runtime reassignment");
    DJ_HOST_ASSERT(first == initialized_runtime, "reassigning the Python JIT invalidated an existing runtime reference");
    DJ_HOST_ASSERT(python_api_num_initializations == 1, "replacement runtime was initialized more than once");
}

void run_tests(pybind11::module_ module) {
    const char* cache_root_env = std::getenv("DEEP_JIT_XPU_TEST_CACHE_ROOT");
    DJ_HOST_ASSERT(cache_root_env != nullptr, "DEEP_JIT_XPU_TEST_CACHE_ROOT must be set");
    const auto cache_root = fs::absolute(cache_root_env).lexically_normal();

    run_test("environment precedence", [&] { test_environment(cache_root); });
    run_test("configuration", test_config);
    run_test("filesystem and command utilities", [&] { test_filesystem_and_command(cache_root); });
    run_test("disk and memory cache", [&] { test_disk_and_memory_cache(cache_root); });
    run_test("JSON and lazy init", test_json_and_lazy);
    run_test("include parser", [&] { test_parser(cache_root); });

    const auto runtime = make_runtime(get_test_project_dir() / "include_original");
    run_test("XPU device", [&] { test_device(*runtime); });
    run_test("compiler and launch options", [&] { test_options(*runtime); });
    run_test("SYCL toolkit discovery", [&] { test_toolkit_discovery(cache_root); });
    run_test("artifact and metadata", [&] { test_artifact_and_metadata(*runtime); });
    run_test("source variants and cache key", [&] { test_increment_and_cache(*runtime); });
    run_test("template-wrapper free-function entry", [&] { test_template_wrapper_entry(*runtime); });
    run_test("launch option validation", [&] { test_launch_validation(*runtime); });
    run_test("explicit stream", [&] { test_explicit_stream(*runtime); });
    run_test("launch blocking", [&] { test_launch_blocking(*runtime); });
    run_test("mixed kernel arguments", [&] { test_mixed_arguments(*runtime); });
    run_test("launch dimensions 1/2/3", [&] { test_launch_dimensions(*runtime); });
    run_test("multidimensional launch", [&] { test_multidimensional_launch(*runtime); });
    run_test("dynamic shared local memory", [&] { test_dynamic_slm(*runtime); });
    run_test("macro-selected argument ABI", [&] { test_macro_selected_argument(*runtime); });
    run_test("generated float literals", [&] { test_generated_float_literals(*runtime); });
    run_test("compiler options", [&] { test_compiler_options(*runtime); });
    run_test("ahead-of-time compilation", [&] { test_ahead_of_time_compilation(*runtime); });
    run_test("SYCL kernel compiler", [&] { test_sycl_kernel_compiler(*runtime); });
    run_test("SYCL device libraries", [&] { test_device_libraries(*runtime); });
    run_test("SYCL kernel compiler device libraries", [&] { test_kernel_compiler_device_libraries(*runtime); });
    run_test("large GRF build flags", [&] { test_large_grf(*runtime); });
    run_test("architecture override", [&] { test_arch_override(cache_root); });
    run_test("tracked include contents", [&] { test_include_contents(cache_root); });
    run_test("relocated wheel include directory", [&] { test_relocated_wheel_include_dir(cache_root); });
    run_test("untracked dependency", test_untracked_dependency);
    run_test("kernel count", [&] { test_kernel_count(*runtime); });
    run_test("kernel lifecycle", [&] { test_kernel_lifecycle(cache_root); });
    run_test("multiple runtimes", [&] { test_multiple_runtimes(cache_root); });
    run_test("secondary disk cache", [&] { test_secondary_cache(cache_root); });
    run_test("lazy runtime", [&] { test_lazy_runtime(cache_root); });
    run_test("invalid cache tag", [&] { test_invalid_tag(*runtime); });
    run_test("compiler failure cleanup", [&] { test_compiler_failure_cleanup(*runtime, cache_root); });
    run_test("device LLVM IR dump", [&] { test_dump_llvm_ir(cache_root); });
    run_test("launch overhead", [&] { test_launch_overhead(*runtime); });
    run_test("Python API", [&] { test_python_api(module, runtime); });
    check_tmp_is_empty(cache_root);

    std::puts("All DeepJIT XPU tests passed");
}

void init_python_api_jit(const std::string& library_root) {
    const auto root = fs::absolute(library_root).lexically_normal();
    python_api_jit = deep_jit::create_lazy_jit<deep_jit::XPU>(deep_jit::Config(
        root, "XPU_PYTHON_API", "python-api-test",
        {root / "include_original", root}, {"test_xpu/", "kernels/"}));
}

void prepare_process_runtime() {
    process_runtime = make_runtime(
        get_test_project_dir() / "include_original", "XPU_PROCESS", "process-test");
}

std::string compile_for_process(const std::string& tag, const int bias) {
    DJ_HOST_ASSERT(process_runtime != nullptr);
    return process_runtime->compile_without_load(tag, get_increment_source(bias)).string();
}

int launch_for_process(const std::string& tag, const int bias) {
    DJ_HOST_ASSERT(process_runtime != nullptr);
    const auto kernel = process_runtime->compile(tag, get_increment_source(bias));
    return launch_increment(*process_runtime, kernel, 1);
}

std::string publish_disk_cache_entry(const std::string& cache_root,
                                     const std::string& owner,
                                     const std::string& ready_path,
                                     const std::string& start_path) {
    deep_jit::DiskCache cache({fs::absolute(cache_root).lexically_normal()});
    auto entry = cache.entry("atomic_publication", "digest");
    DJ_HOST_ASSERT(not entry.hit);
    deep_jit::write_file_sync(entry.path / "owner_a", owner);
    deep_jit::write_file_sync(entry.path / "owner_b", owner);
    deep_jit::write_file_sync(ready_path, "ready");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (not fs::exists(start_path)) {
        DJ_HOST_ASSERT(std::chrono::steady_clock::now() < deadline,
                       "cache writer did not leave the commit barrier");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto published_path = entry.commit();
    const auto winner = deep_jit::read(published_path / "owner_a");
    DJ_HOST_ASSERT(deep_jit::read(published_path / "owner_b") == winner);
    return winner;
}

void prepare_gil_runtime() {
    gil_runtime = make_runtime(
        get_test_project_dir() / "include_original", "XPU_GIL", "gil-test");
}

std::string compile_for_gil_test() {
    DJ_HOST_ASSERT(gil_runtime != nullptr);
    return gil_runtime->compile_without_load("gil_compile", get_increment_source(21)).string();
}

int run_registered_jit(const int bias) {
    auto runtime = python_api_jit.get();
    const auto kernel = runtime->compile("python_api", get_increment_source(bias));
    return launch_increment(*runtime, kernel, 1);
}

std::string get_registered_jit_arch() {
    return *python_api_jit->default_compiler_options.arch;
}

void compile_invalid_registered_jit() {
    python_api_jit->compile_without_load("python_api_invalid", "this is not valid SYCL source\n");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    deep_jit::register_python_api(module, python_api_jit);
    module.def("init_jit", &init_python_api_jit);
    module.def("run_tests", &run_tests);
    module.def("prepare_process_runtime", &prepare_process_runtime);
    module.def("compile_for_process", &compile_for_process);
    module.def("launch_for_process", &launch_for_process);
    module.def("publish_disk_cache_entry", &publish_disk_cache_entry);
    module.def("prepare_gil_runtime", &prepare_gil_runtime);
    module.def("compile_for_gil_test", &compile_for_gil_test);
    module.def("run_registered_jit", &run_registered_jit);
    module.def("get_registered_jit_arch", &get_registered_jit_arch);
    module.def("compile_invalid_registered_jit", &compile_invalid_registered_jit);
}
