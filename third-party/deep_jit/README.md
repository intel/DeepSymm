# DeepJIT

DeepJIT is a lightweight, header-only C++20 JIT runtime for **NVIDIA CUDA GPUs**, **Intel GPUs (XPU)**, and **HUAWEI Ascend (昇腾) NPUs**. It gives C++/Python extension authors a shared interface for compiling kernel source at runtime, caching the resulting binaries, loading them onto the device, and launching them with backend-specific options.

DeepJIT handles the JIT infrastructure so that kernel libraries can focus on their device code. All backends share runtime configuration, source and include hashing, in-memory and on-disk caches, and lazy initialization. Kernel source and compiler/launch options remain specific to the selected backend.

**Main authors:** [@guyan364](https://github.com/guyan364), [@kurisu6912](https://github.com/kurisu6912), [@LyricZhao](https://github.com/LyricZhao).

## Features

- **CUDA, XPU, and Ascend backends:** use `deep_jit::Runtime<deep_jit::CUDA>`, `deep_jit::Runtime<deep_jit::XPU>`, or `deep_jit::Runtime<deep_jit::Ascend>` with the same compile/load/launch workflow.
- **Kernel caching:** reuse loaded kernels in memory and compiled artifacts on disk. Cache keys account for source, tracked includes, compiler versions, effective compiler options, and an application-provided dependency signature.
- **Distributed filesystems and shared caches:** share one cache directory across users, processes, and nodes to reuse compiled kernels. All backends support local and distributed filesystems with the required POSIX filesystem semantics; see [Shared cache](#shared-cache) for configuration.
- **Lazy initialization:** defer device and compiler discovery until the runtime is first used.
- **PyTorch integration:** use the current PyTorch CUDA stream, XPU queue, or `torch_npu` stream by default, and expose the configured runtime through pybind11 with `get_jit()`.
- **Compilation controls and diagnostics:** configure runtime defaults and per-kernel overrides, inspect compilation metadata, and dump CUDA PTX/SASS, XPU device LLVM IR, or Ascend assembly. CUDA also supports a Python post-compilation hook.

### In development (WIP)

- **Cache warmup from history:** use historical cache entries to anticipate kernels that future runs may need and warm up their cache in advance, reducing compilation delays during execution. This feature is under development and is not yet available.
- **Python compilation API:** pass kernel source code directly from Python to compile CUDA, XPU, or Ascend kernels. This feature is under development and is not yet available.

## Supported backends

| Backend | Device toolchain and runtime | Integration requirements |
| --- | --- | --- |
| **CUDA** | NVCC compiles CUDA source to CUBIN; the CUDA Driver API loads and launches kernels. | CUDA headers 12.4+, NVCC 12.9+, and PyTorch with CUDA support. |
| **XPU** | `icpx` compiles SYCL source to a SPIR-V module, optionally translated ahead of time by `ocloc`; Level Zero loads the module and SYCL interoperability launches the kernel. | Intel oneAPI DPC++ 2024.0+ (`icpx`), Level Zero headers and `libze_loader.so.1`, `ocloc` for ahead-of-time compilation, and PyTorch with XPU support. |
| **Ascend** | Bisheng and ld.lld compile and link Ascend kernel source; ACL loads and launches kernels. | CANN with `bin/bisheng`, `bin/ld.lld`, and the Ascend `adv_api` headers; ACL and `torch_npu` headers and runtime. |

The host environment must provide Linux, a C++20 compiler and standard library with `std::format` support, and the dependencies for the selected backend. The default GIL support also requires Python and pybind11; consumers that manage the GIL themselves can disable it as described under [Integration](#integration). DeepJIT is intended to be embedded into your extension as a header-only dependency. CUDA consumers should compile with `TORCH_TARGET_VERSION=0x020a000000000000` and `USE_CUDA`; this targets PyTorch's stable ABI with PyTorch 2.10 as the minimum runtime version. XPU consumers must build the host target with `icpx -fsycl`, because the backend headers include `<sycl/sycl.hpp>`.

See [Integration](#integration) for setup, [CUDA](#cuda) for GPU usage, [XPU](#xpu) for Intel GPU usage, and [Ascend](#ascend) for NPU usage.

## Shared cache

CUDA and Ascend use the same disk-cache implementation. It supports local and distributed filesystems that provide atomic directory rename within a filesystem and file/directory `fsync`. Builds use unique temporary directories, synchronize their contents, and publish complete entries through an atomic rename. Concurrent processes can compile the same entry and reuse the published result.

Multiple users, processes, and nodes can point to the same cache directory:

```bash
export DJ_JIT_CACHE_DIR=/shared/deep_jit
```

For multi-user access, set the shared cache root's group and SGID bit as shown below. DeepJIT reads the selected root's SGID bit when creating a cache entry. If set, it applies directory permissions `0775` and file permissions `0664`, ignoring umask to prevent access problems. It preserves inherited SGID on directories. Use a trusted group and configure existing directories separately.

Have the administrator run these commands, with `$GROUP` set to a group that includes all participating users:

```bash
mkdir -p /shared/deep_jit
chgrp "$GROUP" /shared/deep_jit
chmod 2775 /shared/deep_jit
```

Without SGID, normal umask rules apply.

You can also combine a writable personal cache with a shared lookup cache:

```bash
export DJ_JIT_CACHE_DIR="$HOME/.dj:/shared/deep_jit"
```

DeepJIT searches all roots in order and writes cache misses to the first usable root. If lookup, writing, publication, compilation, or loading fails, it logs the error and tries the next root. Later roots also serve as write fallbacks; a read-only root can still supply cache hits. To configure a single consumer library, use its prefix instead, for example `MYLIB_JIT_CACHE_DIR`.

Cache filesystem operations run on an I/O worker with a separate timeout for each operation. Set `DJ_FS_TIMEOUT_MS` to change the default 10000 ms timeout; `0` disables it. Set `DJ_DISABLE_CACHE_FALLBACK=1` (default `0`) to run cache I/O directly on the calling thread without starting an I/O worker or falling back across cache roots. Both values are read once on first use. Queueing time and compiler subprocess execution are excluded. Compiler subprocesses use `posix_spawn` with a 5-minute default timeout and receive `SIGKILL` on timeout without blocking on reap. A timed-out worker is detached, and subsequent operations use a new worker. After three I/O timeouts, a root is skipped for the lifetime of that runtime. Timed-out operations leave their temporary directories in place because background I/O or compiler processes can still be using them. If every root fails, the request raises an error; existing in-memory cache hits remain usable.

## Repository layout

| Path | Contents |
| --- | --- |
| [`include/deep_jit/runtime/`](include/deep_jit/runtime/) | Shared runtime and configuration. |
| [`include/deep_jit/backend/cuda/`](include/deep_jit/backend/cuda/) | CUDA compiler, device queries, kernel loading, and launch options. |
| [`include/deep_jit/backend/xpu/`](include/deep_jit/backend/xpu/) | SYCL compiler integration, device queries, Level Zero module loading, and launch options. |
| [`include/deep_jit/backend/ascend/`](include/deep_jit/backend/ascend/) | Ascend compiler/linker integration, device queries, kernel loading, and launch options. |
| [`include/deep_jit/cache/`](include/deep_jit/cache/) | In-memory and on-disk kernel caches. |
| [`include/deep_jit/python_api.hpp`](include/deep_jit/python_api.hpp) | pybind11 registration for a consumer library's runtime. |
| [`tests/`](tests/) | CUDA, XPU, and Ascend integration tests, example extensions, and device kernels. |

The root `CMakeLists.txt` is for debugging and IDE indexing. Integrate the headers into your own extension as described below; the projects under [`tests/test_cuda_proj/`](tests/test_cuda_proj/), [`tests/test_xpu_proj/`](tests/test_xpu_proj/), and [`tests/test_ascend_proj/`](tests/test_ascend_proj/) provide working integration examples.

## Integration

GIL management is enabled by default and includes pybind11. Consumers that manage
the GIL themselves, such as kernels called through `torch.ops`, can compile with
`-DDJ_DISABLE_GIL=1` to make `deep_jit::GilScopedRelease` a no-op without including
pybind11 or the Python C API from this helper. In CMake, use
`target_compile_definitions(my_target PRIVATE DJ_DISABLE_GIL=1)`. Set the macro
consistently for every source file compiled into the consumer target.

Add `DeepJIT/include` to the include path of the host target, then include:

```cmake
target_include_directories(my_target PRIVATE third-party/deep_jit/include)
```

Include exactly one backend entry header. For CUDA:

```cpp
#include <deep_jit/backend/cuda/backend.hpp>
```

For XPU:

```cpp
#include <deep_jit/backend/xpu/backend.hpp>
```

For Ascend:

```cpp
#include <deep_jit/backend/ascend/backend.hpp>
```

The selected header exposes its backend type:

```cpp
using JIT = deep_jit::Runtime<deep_jit::CUDA>;
```

For the XPU and Ascend headers, use `deep_jit::Runtime<deep_jit::XPU>` or `deep_jit::Runtime<deep_jit::Ascend>` instead.

`create_lazy_jit` delays construction of the runtime until its first use. This also delays device and compiler discovery:

```cpp
inline auto jit = deep_jit::create_lazy_jit<deep_jit::CUDA>(
    deep_jit::Config("/absolute/path/to/my_library", "MYLIB"));
```

If configuration is only known during library initialization, start with an empty lazy object and assign its factory later:

```cpp
#include <filesystem>
#include <string>

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>

namespace my_library {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>> jit(nullptr);

inline void init_jit(const std::string& library_root) {
    const auto library_root_path = std::filesystem::absolute(library_root);
    const auto include_dir = library_root_path / "include";

    jit = deep_jit::create_lazy_jit<deep_jit::CUDA>(
        deep_jit::Config(
            library_root_path,
            "MYLIB",
            "cutlass-" + std::to_string(CUTLASS_VERSION),
            {include_dir},
            {"my_library/"}));
}

}  // namespace my_library
```

The lazy object must receive a factory before `jit->...` or Python `get_jit()` is called.

### Config

`deep_jit::Config` has the following constructor:

```cpp
Config(std::filesystem::path python_library_root,
       std::string env_prefix,
       std::string extra_signature = {},
       std::vector<std::filesystem::path> include_dirs = {},
       std::vector<std::string> include_prefixes = {});
```

- `python_library_root` resolves relative `post_hook` paths. It must be non-empty and absolute.
- `env_prefix` selects the library-specific environment-variable prefix. It must be non-empty and cannot be `DJ`, which is reserved for global defaults.
- `extra_signature` represents dependencies that affect generated code but are not tracked by the include parser. Change it when such a dependency changes, for example `"cutlass-" + std::to_string(CUTLASS_VERSION)`.
- `include_dirs` are passed to the compiler and searched by the include parser. Every path must be absolute.
- `include_prefixes` select which angle-bracket includes are recursively tracked. For example, `"my_library/"` tracks `#include <my_library/kernel.cuh>`.

Configuration is snapshotted when `Runtime` is constructed. Do not mutate `config`, `backend`, `parser`, `disk_cache`, or `hash_base` afterward. The supported mutable per-runtime settings are `default_compiler_options` and `default_launch_options`.

Compiler, cache, include, and hook paths, as well as free-form compiler flags, are currently passed through a simple shell command and therefore must not contain whitespace or shell metacharacters.

### Registering `get_jit()`

For a pybind11 extension, DeepJIT can register the runtime type and `get_jit()` directly. The host library does not need to implement its own `get_jit` binding:

```cpp
#include <pybind11/pybind11.h>

#include <deep_jit/python_api.hpp>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    deep_jit::register_python_api(module, my_library::jit);
}
```

Python can then obtain the same process-local runtime object:

```python
jit = my_library._C.get_jit()
```

Calling `get_jit()` initializes the lazy runtime if it has not already been initialized.

## CUDA

The CUDA backend requires CUDA headers 12.4 or newer and NVCC 12.9 or newer. It uses NVCC to generate a CUBIN. Loading through `compile()` requires exactly one CUDA kernel; `compile_without_load()` only builds the artifact and does not perform that check.

### Compile and launch

```cpp
const auto kernel = jit->compile("scale", R"(
extern "C" __global__ void scale(float* output, const float* input, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count)
        output[index] = input[index] * 2.0f;
}
)");

jit->launch(
    kernel,
    {
        .grid_dim = dim3((count + 255) / 256, 1, 1),
        .block_dim = dim3(256, 1, 1),
    },
    output,
    input,
    count);
```

The compile tag must contain only letters, digits, and underscores. `compile()` compiles on a cache miss, loads the CUBIN, and returns a process-cached `std::shared_ptr<deep_jit::cuda::Kernel>`. `compile_without_load()` only returns the artifact directory.

Unset `deep_jit::cuda::CompilerOptions` fields inherit from the runtime defaults:

```cpp
deep_jit::cuda::CompilerOptions options {
    .optimize_level = "3",
    .fast_math = true,
    .check_no_spills = true,
    .arch = jit->device.get_arch(/* use_arch_family = */ false),
    .extra_nvcc_flags = {"-DMY_OPTION=1"},
    .post_hook = "hooks/hook_1.py",
};

const auto kernel = jit->compile("scale", source, options);
```

`nvcc_flags` replaces the default free-form NVCC flag list; structured options such as `optimize_level` are generated separately. `extra_nvcc_flags` appends per-kernel flags such as `-D` definitions. To extend the runtime defaults, append flags directly to `*jit->default_compiler_options.nvcc_flags` during initialization.

CUDA launch options include the stream, dynamic shared-memory size, grid, block, cluster, cooperative-launch, PDL, and non-portable cluster controls. Unset fields inherit from `jit->default_launch_options`, following the same override model as compiler options. Do not clear the initialized runtime defaults back to `std::nullopt`. Grid and block dimensions are required and must be positive; dynamic shared-memory size cannot be negative. An unset effective stream uses the current PyTorch CUDA stream; an explicitly supplied null stream remains the CUDA default stream.

Only one-dimensional clusters are supported (`cluster_dim.y == cluster_dim.z == 1`). Enabling `nonportable_cluster_size_allowed` sets a persistent CUDA function attribute; later launches with the option disabled do not reset that attribute.

Compile and load kernels before CUDA Graph capture. Launching an already loaded kernel is capture-compatible, including when the stream is inherited from the current PyTorch stream.

Library-wide launch defaults can be changed once during initialization:

```cpp
jit->default_launch_options.enable_pdl = true;
```

Device information is available from `jit->device`:

```cpp
const int num_sms = jit->device.get_num_sms();
const int l2_bytes = jit->device.get_num_l2_cache_bytes();
const int smem_bytes = jit->device.get_num_smem_bytes();
const int64_t clock_rate = jit->device.get_clock_rate();
const auto [major, minor] = jit->device.get_arch_pair();
const std::string family_arch = jit->device.get_arch();
const std::string concrete_arch = jit->device.get_arch(false);
```

A runtime snapshots the current CUDA device when its default architecture is initialized. Use a separate runtime per CUDA device, construct and use it while that device is current, and do not move a loaded kernel between device contexts.

### Post hook

`CompilerOptions::post_hook` selects one optional Python file under `Config::python_library_root`. For example:

```text
my_library/hooks/hook_1.py
```

Pass the file's relative path through the compiler options:

```cpp
const auto kernel = jit->compile("scale", source, {
    .post_hook = "hooks/hook_1.py",
});
```

`post_hook` inherits from `jit->default_compiler_options` like every other compiler option and is unset by default. Only `std::nullopt` disables it; an empty string is still treated as a configured hook. Once a default hook is set, the current override model cannot disable it for one kernel. The caller must provide a trusted relative path. When set, it runs after NVCC produces the CUBIN and before the artifact is published:

```bash
cd <temporary-artifact-directory>
python <absolute-python-library-root>/hooks/hook_1.py <absolute-cubin-path>
```

The script receives the absolute CUBIN path as its only argument and must modify that file in place. The configured relative `post_hook` path and file-content hash are included in the kernel cache digest; the path is also recorded in `meta.json`. Hook hashes are cached per thread, so restart the process after changing a hook file.

A hook must be deterministic for a given input CUBIN and tracked signature. Imported Python modules, auxiliary files, Python/package versions, environment variables, random state, time, and network data are not discovered automatically; represent every such dependency in `extra_signature` if it can affect output.

### Cache-key and artifact rules

The CUDA cache digest is built, in order, from:

1. `Config::extra_signature`.
2. The hash of the complete `nvcc --version` output.
3. The effective compiler flags returned by `CompilerOptions::get_flags()`. Paths in `Config::include_dirs` are intentionally excluded, while any `-I...` placed directly in `nvcc_flags` or `extra_nvcc_flags` remains part of the digest.
4. The selected `post_hook` path and file-content hash.
5. The parser digest of the source and its tracked include tree.

Each component is prefixed by its fixed-width byte length before it is added to the two-state FNV-1a hash, so boundaries remain unambiguous even for binary strings containing zero bytes. The final digest is a 32-character hexadecimal string. This is a fast cache checksum, not a cryptographic hash.

The compile tag is not part of the digest. A disk entry is stored as:

```text
<cache-root>/cache/<tag>.<digest>/
```

Cache roots must be trusted. A directory carrying a `.committed` marker is treated as a completed artifact and its CUBIN may be loaded directly.

An entry contains `kernel.cu`, `kernel.cubin`, `meta.json`, `.committed`, and optional `kernel.ptx` or `kernel.sass` files. `meta.json` records the NVCC command arguments used in the temporary build directory, config fields, compiler information, and effective compiler options, including the selected `post_hook` path. Temporary paths in that command may no longer exist after publication. It does not record the surrounding `cd`, stderr redirection, post-hook command, or dump commands.

`dump_ptx` and `dump_sass` control extra artifacts but do not affect the cache digest. They only run when compilation actually occurs; a pre-existing cache hit is not rebuilt to add missing dumps.

The cache key assumes the external compiler environment is stable. Variables such as `NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`, `CPATH`, host-compiler selection, and transitive third-party header changes are not discovered automatically. Avoid such implicit inputs or represent them in `extra_signature`/explicit compiler flags. Excluding tracked include-directory paths is safe only when moving the same header contents does not change compilation behavior such as embedded `__FILE__` strings.

### Include parser

The root source is always hashed. An included file is recursively tracked only when both of the following are true:

- The directive uses a literal angle-bracket include: `#include <...>`.
- The included filename starts with one of `Config::include_prefixes`.

The parser is intentionally a line-oriented scanner, not a C preprocessor. A tracked directive must use the canonical single-line form `#include <...>` (whitespace around `#`, `include`, and the filename is allowed). It does not interpret comments between tokens, macro-expanded includes, backslash continuations, or conditional compilation; an include inside `#if 0` is still scanned.

Tracked files are resolved by checking `include_dirs` in order and using the first matching path. A tracked file that cannot be found is an error. The same rules are applied recursively to includes inside tracked files.

Quoted includes such as `#include "kernel.cuh"` are rejected. Macro-based includes are not tracked. Angle-bracket includes that do not match any configured prefix are accepted by the compiler but ignored by the parser.

For example, with:

```cpp
deep_jit::Config(
    std::filesystem::path("/opt/my_library"),
    "MYLIB",
    "cutlass-40000",
    {std::filesystem::path("/opt/my_library/include")},
    {"my_library/"});
```

`#include <my_library/kernel.cuh>` is tracked, while `#include <cutlass/cutlass.h>` is not. The CUTLASS version is instead represented by `extra_signature`.

Tracked include graphs must not contain cycles. Header digests are cached for the lifetime of a runtime, so recreate the runtime after changing tracked header files.

### Environment variables

For `Config("/absolute/path/to/my_library", "MYLIB")`, every DeepJIT setting is resolved in this order:

```text
MYLIB_<SUFFIX> > DJ_<SUFFIX> > built-in default
```

For example:

```text
MYLIB_JIT_CACHE_DIR > DJ_JIT_CACHE_DIR > $HOME/.dj
```

The library prefix therefore allows one consumer to be configured independently, while the reserved `DJ_` prefix provides process-wide defaults. Boolean values accept `true`/`false`, `yes`/`no`, or any integer, case-insensitively.

Only the library-prefixed and `DJ_` forms are read. An unprefixed variable such as `JIT_CACHE_DIR` or `JIT_DEBUG` has no effect.

Set JIT environment variables before the first runtime construction (normally before the first `get_jit()` or `jit->...`). Cache roots, compiler selection, C++ standard, and default compiler options are snapshotted then. Compiler-command printing and load-time diagnostics are read again when compile/load runs; changing variables after initialization can therefore produce a mixed configuration and is unsupported.

| Suffix | Default                         | Behavior |
| --- |---------------------------------| --- |
| `JIT_CACHE_DIR` | `$HOME/.dj`                     | Cache root, or a colon-separated list. Roots are searched in order and later roots serve as write fallbacks on failure. Empty values or empty list elements are rejected. |
| `JIT_DEBUG` | `0`                             | Enables compiler-command and load diagnostics. CUDA also enables PTXAS output, line info, and PTX/SASS dumps; XPU also enables kernel debug information and the device LLVM IR dump. |
| `JIT_NVCC_COMPILER` | `<discovered-toolkit>/bin/nvcc` | Overrides the NVCC executable. |
| `JIT_SYCL_COMPILER` | `<discovered>/bin/icpx`         | Overrides the SYCL compiler executable. |
| `JIT_SYCL_EXT_KERNEL_COMPILER` | `0`                             | Compiles XPU kernels in-process with `sycl_ext_oneapi_kernel_compiler` instead of running `icpx`. |
| `JIT_SYCL_LINK_DEVICE_LIBS` | `1`                             | Links the SYCL device libraries into XPU kernels compiled by `icpx`. |
| `JIT_SYCL_BF16_DEVICE_LIB` | `<device-dependent>`            | Selects the `native` or `fallback` bfloat16 conversion device library; by default `native` when the device supports bfloat16 conversions. |
| `JIT_SYCL_USER_DEVICE_LIBS` | _unset_                         | Colon-separated list of additional user LLVM bitcode device libraries (`.bc`) to link with `-mlink-builtin-bitcode`. |
| `JIT_SYCL_DEVICE_LIB_DIR` | `<discovered next to icpx>`     | Overrides the directory that contains the SYCL device libraries (`libsycl-crt.bc`, ...). |
| `JIT_CPP_STANDARD` | `20`                            | Selects the C++ standard passed to NVCC or `icpx` as `-std=c++<value>`. |
| `JIT_KERNEL_DEBUG_INFO` | `0`                             | Adds Bisheng or SYCL kernel debug information. |
| `JIT_AOT` | `0`                             | Compiles the XPU SPIR-V module to a native binary with `ocloc` instead of letting the Level Zero driver compile it at load time. |
| `JIT_LARGE_GRF` | `0`                             | Builds XPU kernels with 256 registers per thread. |
| `JIT_LAUNCH_BLOCKING` | `0`                             | Waits for the XPU queue after every launch. |
| `JIT_LAUNCH_TIMEOUT` | `300`                           | Sets the Ascend kernel launch timeout in seconds; `0` disables it. |
| `JIT_PRINT_COMPILER_COMMAND` | `0`                             | Prints compiler and disassembler commands. |
| `JIT_PTXAS_VERBOSE` | `0`                             | Adds verbose PTXAS output and prints it after compilation. |
| `JIT_CHECK_NO_SPILLS` | `0`                             | Adds `--warn-on-spills` and rejects register spills. |
| `JIT_CHECK_NO_LOCAL_MEMORY` | `0`                             | Adds `--warn-on-local-memory-usage` and rejects any local-memory usage. |
| `JIT_PRINT_LOAD_TIME` | `0`                             | Prints kernel-binary loading time. |
| `JIT_WITH_LINEINFO` | `0`                             | Adds CUDA source line information. |
| `JIT_DUMP_ASM` | `0`                             | Generates CUDA PTX/SASS, XPU device LLVM IR, or Ascend assembly artifacts on a cache miss. |
| `JIT_DUMP_PTX` | `0`                             | Generates a PTX artifact on a cache miss. |
| `JIT_DUMP_SASS` | `0`                             | Generates a SASS artifact on a cache miss. |

CUDA toolkit and cache discovery also use these standard environment variables:

| Variable | Behavior |
| --- | --- |
| `HOME` | Required for the default `$HOME/.dj` cache path. |
| `CUDA_HOME` | First CUDA toolkit-root candidate. |
| `CUDA_PATH` | CUDA toolkit-root fallback when `CUDA_HOME` is unset or empty. |
| `PATH` | Used by `which nvcc` when neither CUDA root variable identifies a toolkit. |

If both CUDA root variables are unset or empty and `which nvcc` fails, DeepJIT tries `/usr/local/cuda`. A non-empty but invalid `CUDA_HOME` or `CUDA_PATH` is treated as an error rather than skipped.

`JIT_NVCC_COMPILER` overrides the executable after CUDA-home discovery. A valid CUDA root must still be discoverable through `CUDA_HOME`, `CUDA_PATH`, `PATH`, or `/usr/local/cuda`. SASS dumping additionally requires an executable `cuobjdump` under that discovered toolkit root.

## XPU

The XPU backend requires Intel oneAPI DPC++ 2024.0 or newer, Level Zero, and PyTorch with XPU support. `icpx` compiles the kernel source to a SPIR-V module with `-fsycl-device-only`, `ocloc` optionally translates that module into a native binary ahead of time, and `zeModuleCreate`/`zeKernelCreate` load it into the PyTorch XPU context. The Level Zero module and kernel are then handed to SYCL through `make_kernel_bundle`/`make_kernel`, so launches are ordinary submissions to a `sycl::queue`. Loading through `compile()` requires exactly one kernel, or exactly one __sycl_kernel_-prefixed kernel in the module; `compile_without_load()` only builds the artifact and does not perform that check.

Kernels are written as SYCL free-function kernels. DeepJIT always launches a three-dimensional `nd_range`, so declare them with `nd_range_kernel<3>`:

```cpp
#include <sycl/sycl.hpp>

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<3>))
void scale(float* output, const float* input, int count) {
    const auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const auto index = static_cast<int>(item.get_global_id(2));
    if (index < count)
        output[index] = input[index] * 2.0f;
}
```

### Compile and launch

```cpp
inline auto jit = deep_jit::create_lazy_jit<deep_jit::XPU>(
    deep_jit::Config(
        "/absolute/path/to/my_library",
        "MYLIB",
        {},
        {"/absolute/path/to/my_library/include"},
        {"my_library/"}));

const auto kernel = jit->compile("scale", source);

jit->launch(
    kernel,
    {
        .grid_dim = deep_jit::xpu::Dim3((count + 255) / 256),
        .block_dim = deep_jit::xpu::Dim3(256),
    },
    output,
    input,
    count);
```

`grid_dim` is the number of work-groups and `block_dim` is the work-group size, both in CUDA order. DeepJIT reverses them into SYCL's slowest-to-fastest range order, so `x` maps to the fastest `nd_item` dimension. Both are required and must be positive.

`num_dims` selects a one-, two-, or three-dimensional launch and defaults to `3`. The kernel must be declared with the matching `nd_range_kernel<num_dims>`, and only the leading `num_dims` components of `grid_dim`/`block_dim` (`x` first, in CUDA order) are used; the `x` component always maps to the fastest `nd_item` dimension. `cooperative` launches the kernel as a cooperative kernel through `launch_config` with the `use_root_sync` property (the XPU counterpart of CUDA's `.cooperative`), so that work-items can synchronize across the whole launch via `sycl::ext::oneapi::experimental::this_work_item::get_root_group()`; it defaults to `false`.

Kernel arguments are bound positionally with `sycl::handler::set_arg`; pointer arguments must be USM device pointers. `deep_jit::NoRefPtr` arguments are rejected at compile time, and the number of bound arguments is checked against the loaded kernel before every launch. `num_slm_bytes` binds a trailing `sycl::ext::oneapi::experimental::work_group_memory<uint8_t[]>` after the explicit arguments, so a kernel that uses dynamic shared local memory must declare a matching trailing parameter:

```cpp
extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<3>))
void reduce(float* output, const float* input, int count, syclex::work_group_memory<uint8_t[]> slm) {
    auto* values = reinterpret_cast<float*>(slm.get_multi_ptr().get());
    ...
}
```

An unset stream uses the current PyTorch XPU queue; `launch_blocking` waits on that queue after every launch and defaults to `JIT_LAUNCH_BLOCKING`.

`deep_jit::xpu::CompilerOptions` supports the optimization level, fast math, debug information, device LLVM IR dumping, ahead-of-time compilation with its target architecture, the large-GRF mode, SYCL device library linking, and replace/append lists for `icpx`, `ocloc`, and device compiler (IGC) flags:

```cpp
const auto kernel = jit->compile("scale", source, {
    .fast_math = true,
    .aot = true,
    .large_grf = true,
    .extra_sycl_flags = {"-DMY_OPTION=1"},
});
```

`sycl_flags` replaces the default free-form `icpx` flag list (`-fsycl`, `-fsycl-device-only`, `-fsycl-device-obj=spirv`, `-fno-sycl-instrument-device-code`, and `-std=c++<JIT_CPP_STANDARD>`), while structured options such as `optimize_level` are generated separately. `build_flags` are the device compiler options; with `aot` they are passed to `ocloc -options`, and otherwise they are stored in `build_flags.txt` and passed to `zeModuleCreate` at load time. `arch` defaults to the PCI device ID of the current device, which `ocloc -device` accepts directly.

Device queries are available through `jit->device`, including `get_num_sms()`/`get_num_xe_cores()`, `get_num_eus()`, `get_max_work_group_size()`, `get_max_sub_group_size()`, `get_num_slm_bytes()`, `get_num_l2_cache_bytes()`, `get_clock_rate()`, `supports_native_bf16_conversions()`, and `get_arch()`.

A cache entry contains `kernel.cpp`, `kernel.spv`, `meta.json`, `.committed`, and optional `kernel.bin`, `build_flags.txt`, or `kernel.bc` files. Loading prefers `kernel.bin` over `kernel.spv`. Like CUDA's PTX/SASS dumps, `dump_llvm_ir` does not change the cache digest and only runs on a cache miss.

Compiler discovery checks `JIT_SYCL_COMPILER`, `which icpx`, `$CMPLR_ROOT/bin/icpx`, `$ONEAPI_ROOT/compiler/latest/bin/icpx`, and `/opt/intel/oneapi/compiler/latest/bin/icpx`, in that order. `ocloc` is looked up on `PATH` and next to the compiler, and is only required when `aot` is enabled.

### SYCL device libraries

`icpx -fsycl` links the SYCL device libraries into the device image of a host+device build, but `-fsycl-device-only` does not. Functions that are implemented in those libraries rather than lowered to SPIR-V instructions, such as `sycl::ext::oneapi::bfloat16` conversions, `sycl::ext::intel::math` (imf) functions, and some `<cmath>` functions like `std::erfc`, would otherwise remain unresolved imports, and Level Zero would reject the module with `ZE_RESULT_ERROR_INVALID_MODULE_UNLINKED`. `printf` and most SYCL math functions compile to SPIR-V instructions and do not need the libraries.

By default, DeepJIT therefore links the same libraries that the driver links for SPIR-V targets: `libsycl-crt`, `libsycl-cmath`, `libsycl-imf`, one bfloat16 conversion library, and the SPIR-V compiler-rt builtins, plus the ITT libraries when device code instrumentation is enabled. Libraries split out by older releases (`libsycl-complex`, `*-fp64`, `libsycl-imf-bf16`) are linked when present, and libraries absent from a release are skipped. They are passed to `icpx` as `-Xclang -mlink-builtin-bitcode <lib>.bc`, so Clang links them before optimization and keeps only the functions the kernel uses, like `llvm-link --only-needed`; the driver's own SPIR-V translation is unchanged, and the result is a self-contained module for both load-time and `ocloc` ahead-of-time compilation. The linked library names are recorded under `device_libs` in `meta.json`.

```cpp
const auto kernel = jit->compile("convert", source, {
    .bf16_device_lib = "fallback",
});
```

`link_device_libs` (default `JIT_SYCL_LINK_DEVICE_LIBS`) enables linking, and `bf16_device_lib` (default `JIT_SYCL_BF16_DEVICE_LIB`) selects the `native` or `fallback` bfloat16 conversion library. Like the SYCL runtime, the default is `native` when the Level Zero driver reports `ZE_extension_bfloat16_conversions` or the device is known to convert natively, and `fallback` otherwise; select `fallback` explicitly when compiling ahead of time for an `arch` without native conversions. `user_device_libs` (default `JIT_SYCL_USER_DEVICE_LIBS`) adds user-provided `.bc` libraries to that link set, in list order. All three options are part of the cache digest, and so are the names of the discovered libraries, so a build without them never shares an entry with one that links them. They also apply to the SYCL kernel compiler, as described below.

The libraries must come from the same release as the compiler, so they are only searched relative to it. Discovery checks `JIT_SYCL_DEVICE_LIB_DIR`, then, for the installation root of the discovered compiler (`<root>/bin/icpx`) both as found and with symlinks resolved, `<root>/lib/dpcpp-<major>/sycl` (oneAPI) and `<root>/lib` (open-source DPC++), using the first directory that contains `libsycl-crt.bc`. A `JIT_SYCL_DEVICE_LIB_DIR` without `libsycl-crt.bc` is an error; if nothing is found otherwise, kernels are compiled without the libraries. The compiler-rt builtins are located through `icpx -print-resource-dir`.

### SYCL kernel compiler

Setting `JIT_SYCL_EXT_KERNEL_COMPILER` (or `use_kernel_compiler`) compiles the source in-process with [`sycl_ext_oneapi_kernel_compiler`](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_kernel_compiler.asciidoc) instead of running `icpx` as an external command. No external compiler is required in this mode.

The extension has no kernel-enumeration API, so the kernel must be named:

```cpp
const auto kernel = jit->compile("scale", source, {
    .use_kernel_compiler = true,
    .kernel_name = "scale",
});
```

The name is the one in the source — for an `extern "C"` free function kernel that is the function name. It is only needed to compile: the built module is stored as `kernel.spv`, extracted with `ext_oneapi_get_backend_content()`, so a cache entry has the same shape as an externally compiled one and `load()` takes the same Level Zero path and resolves the `__sycl_kernel_`-prefixed entry point itself. The mode and the kernel name are part of the cache digest, so the two modes never share an entry.

The runtime compiler rejects options that drive its own pipeline (`-c`, `-o`, `-fsycl-targets`, `-fsycl-link`, `-fsanitize`), so the `icpx` command-line flags are not reused. `ext_build_options` and `extra_ext_build_options` replace and extend the option list, `extra_sycl_flags` still supplies `-D` definitions, and include directories are passed as `-I`. Device compiler options are not forwarded to the runtime compiler: `large_grf` and `build_flags` are applied by `zeModuleCreate` at load time as in the default path, and `aot` works as usual because `ocloc` consumes the stored SPIR-V. `dump_llvm_ir` requires `icpx` and is rejected in this mode.

The kernel compiler links `libsycl-crt`, `libsycl-cmath`, and `libsycl-imf` into the module by itself, so imf and cmath functions work without any option. It does not link the bfloat16 conversion libraries: like a host+device build, it adds both as separate device images that the SYCL runtime links when the program is built, and such a linked program has no backend content to extract. DeepJIT therefore passes the library selected by `bf16_device_lib` as `-Xclang -mlink-builtin-bitcode <lib>.bc` when `link_device_libs` is set, which yields a single self-contained SPIR-V module. The library is taken from the SYCL runtime that hosts the kernel compiler: `JIT_SYCL_DEVICE_LIB_DIR`, or `<root>/lib/dpcpp-<major>/sycl` and `<root>/lib` next to the loaded `<root>/lib/libsycl.so`. Without it, a kernel that converts to or from bfloat16 fails to compile with "did not produce a SPIR-V module".

## Ascend

The Ascend backend requires ACL and torch_npu headers plus a CANN toolkit containing `bin/bisheng` and `bin/ld.lld`. It compiles `kernel.asc` to `kernel.rel.o`, links `kernel.o`, parses the unique `.ascend.meta.*` kernel name, and loads it through ACL.

```cpp
inline auto jit = deep_jit::create_lazy_jit<deep_jit::Ascend>(
    deep_jit::Config(
        "/absolute/path/to/my_library",
        "MYLIB",
        {},
        {"/absolute/path/to/my_library/include"},
        {"my_library/"}));

const auto kernel = jit->compile("scale", source);
jit->launch(kernel, {.num_blocks = num_blocks}, output, input, count);
```

An unset stream uses the current torch_npu stream. `num_blocks` is required. `num_ubuf_bytes` controls dynamic UB size, and `num_launch_timeout_secs` defaults to `JIT_LAUNCH_TIMEOUT`.
When `ASCEND_LAUNCH_BLOCKING` is enabled, DeepJIT synchronizes the device after every launch.

`deep_jit::ascend::CompilerOptions` supports the optimization level, `dav-*` architecture, debug information, assembly dumping, and replace/append lists for Bisheng and linker flags. The defaults are `-O2`, `--cce-aicore-only`, VF loop unrolling, and `ld.lld -m aicorelinux -Ttext 0 --no-mmap-output-file`. `<toolkit>/aarch64-linux/asc/include/adv_api` is required and added automatically.

Assembly dumping writes Bisheng saved intermediates under the artifact's `asm/` directory. Like CUDA's PTX/SASS dumps, it does not change the cache digest and only runs on a cache miss.

Device queries are available through `jit->device`, including `get_npu_arch()`, `get_num_sms()`/`get_num_aicore_cores()`, vector and cube core counts, UB size, and L2 size.

Toolkit discovery checks `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`, `/usr/local/Ascend/ascend-toolkit/latest`, and `/usr/local/Ascend/cann`, in that order.

For AICPU kernels, use the same `Runtime<Ascend>` with `.aicpu = true`:

```cpp
const auto kernel = jit->compile("store", source, {.aicpu = true});
jit->launch(kernel, {}, output, value);
```

The source must define one `__aicpu__ __global__` kernel returning `unsigned int`. AICPU uses `aicpu_flags` / `aicpu_linker_flags` from `CompilerOptions::default_options()` and ignores `arch`, `num_blocks`, and `num_ubuf_bytes`. Stream, timeout, and launch-blocking options still apply. The first AICPU load of each Runtime takes some time to set up device resources for future AICPU kernels. The bootstrap loader is compiled once and published to the disk cache, so later processes with the same toolkit and compiler reuse the cached build.

Append AICPU compiler/linker options with `extra_aicpu_flags` / `extra_aicpu_linker_flags`; `extra_bisheng_flags` / `extra_linker_flags` apply only to AICore. Runtime defaults and per-compile extra flags are concatenated in that order.
