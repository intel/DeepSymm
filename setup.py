import os
import shutil
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

import setuptools
import torch
import torch.utils.cpp_extension as torch_cpp_extension
from setuptools import Extension
from torch.utils.cpp_extension import BuildExtension, SyclExtension

THIS_DIR = Path(__file__).resolve().parent
# Build directory (setuptools build_base); override with DEEPSYMM_BUILD_DIR.
BUILD_DIR = Path(os.getenv('DEEPSYMM_BUILD_DIR') or 'build')


def _purge_stale_sycl_dlink_objects():
    for obj in BUILD_DIR.glob('temp*/**/sycl_dlink.o'):
        with suppress(OSError):
            obj.unlink()


def assert_ishmem_archive_fresh(archive_path, ishmem_dir):
    if os.getenv('DEEP_EP_ALLOW_STALE_ISHMEM', '0') == '1':
        return
    src_env = os.getenv('ISHMEM_SRC_DIR')
    candidates = [Path(src_env)] if src_env else [Path(ishmem_dir).parent.parent / 'src']
    src_root = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if src_root is None:
        return
    archive_mtime = Path(archive_path).stat().st_mtime_ns
    newest_mtime, newest_file = 0, None
    for extension in ('*.cpp', '*.cc', '*.c', '*.h', '*.hpp', '*.cuh', '*.cu'):
        for source in src_root.rglob(extension):
            source_mtime = source.stat().st_mtime_ns
            if source_mtime > newest_mtime:
                newest_mtime, newest_file = source_mtime, source
    if newest_file is not None and newest_mtime > archive_mtime:
        raise RuntimeError(
            f'STALE iSHMEM archive detected: {archive_path} is older than {newest_file}. '
            f'Rebuild and install iSHMEM under {Path(ishmem_dir).parent}, or set '
            'DEEP_EP_ALLOW_STALE_ISHMEM=1 to bypass this check.')


def check_ishmem_bnxt_inlinable(ishmem_dir):
    # iSHMEM's bnxt IBGDA device helpers in src/ibgda_device_impl.h are marked
    # ISHMEMI_IBGDA_BNXT_NOINLINE, which the iSHMEM CMake defines as
    # __attribute__((noinline)) unless configured with -DISHMEMI_IBGDA_BNXT_NOINLINE=OFF.
    # That macro is baked into libishmem.a at iSHMEM build time and DeepEP cannot
    # override it here. It matters because noinline forces IGC to outline those
    # helpers as vISA stack calls and stamp `.kernel_attr NBarrierCnt=N` on each
    # one, so any DeepEP kernel that uses SPIR-V named barriers alongside iSHMEM
    # dies at module finalization with "More than 1 kernel attribute defined
    # NBarrierCnt" -> "parsing vISA inline assembly failed" at runtime.
    if os.getenv('DEEP_EP_ALLOW_BNXT_NOINLINE', '0') == '1':
        return
    cache = Path(ishmem_dir).parent / 'CMakeCache.txt'
    if not cache.is_file():
        return
    try:
        for line in cache.read_text(errors='ignore').splitlines():
            if line.startswith('ISHMEMI_IBGDA_BNXT_NOINLINE:'):
                if line.strip().split('=', 1)[-1].strip().upper() in ('ON', 'TRUE', '1', 'YES'):
                    print(
                        '\n' + '=' * 78 + '\n'
                        'WARNING: libishmem.a was built with ISHMEMI_IBGDA_BNXT_NOINLINE=ON.\n'
                        f'  cmake cache: {cache}\n'
                        'The bnxt IBGDA device helpers therefore carry __attribute__((noinline)),\n'
                        'so IGC will outline them as vISA stack calls and stamp NBarrierCnt on each.\n'
                        'Any kernel combining SPIR-V named barriers with iSHMEM will then fail with\n'
                        '  "More than 1 kernel attribute defined NBarrierCnt"\n'
                        '  -> runtime: "error: parsing vISA inline assembly failed"\n'
                        'Rebuild iSHMEM with -DISHMEMI_IBGDA_BNXT_NOINLINE=OFF then remove\n'
                        f'{BUILD_DIR}/ishmem-sycl-dlink and rebuild DeepSymm.\n'
                        'Silence this check with DEEP_EP_ALLOW_BNXT_NOINLINE=1.\n' + '=' * 78 + '\n')
                return
    except OSError:
        return


def assert_ishmem_has_nbi_amo(archive_path, ishmem_dir):
    # csrc/modules/moe_ep/internode_ll.cpp calls ishmemx_long_atomic_add_nbi_qp() (the
    # low-latency combine flag post). That symbol only exists in an iSHMEM build
    # carrying the NBI AMO API; against an older archive the failure surfaces
    # only at SYCL DEVICE-LINK time as an unresolved-symbol error with no hint
    # about which archive is at fault. Fail early and name the fix instead.
    try:
        out = subprocess.run(['nm', '-g', str(archive_path)],
                             capture_output=True, text=True, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return
    if not out or 'atomic_add_nbi_qp' in out:
        return
    raise SystemExit(
        '\n' + '=' * 78 + '\n'
        'iSHMEM archive lacks the NBI AMO API (ishmemx_*_atomic_add_nbi_qp).\n'
        f'  archive:    {archive_path}\n'
        f'  ISHMEM_DIR: {ishmem_dir}\n'
        'The low-latency combine flag post needs it: the blocking atomic polls a CQE per\n'
        'flag, and at E=384 that is 288 serialized round-trips per rank per iteration\n'
        '(~10-20 ms, a ~14x avg_t/min_t blow-up). Point ISHMEM_DIR at an iSHMEM build that\n'
        'includes the NBI AMO, then force re-extraction:\n'
        f'  rm -rf {BUILD_DIR}/ishmem-sycl-dlink\n'
        + '=' * 78 + '\n')


def extract_archive_objects_for_sycl_dlink(archive_path, output_dir):
    archive_path = Path(archive_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = output_dir / '.archive-stamp'
    archive_state = f'{archive_path}:{archive_path.stat().st_mtime_ns}:{archive_path.stat().st_size}\n'
    objects = sorted(output_dir.glob('*.o'))
    if objects and stamp.exists() and stamp.read_text() == archive_state:
        return [str(path) for path in objects]

    for path in objects:
        path.unlink()
    subprocess.check_call(['ar', 'x', str(archive_path)], cwd=output_dir)
    objects = sorted(output_dir.glob('*.o'))
    if not objects:
        raise RuntimeError(
            f'No object files were extracted from {archive_path}')
    stamp.write_text(archive_state)
    _purge_stale_sycl_dlink_objects()
    return [str(path) for path in objects]


class _NonMutatingFlags(list):
    def __iadd__(self, other):
        return _NonMutatingFlags(list(self) + list(other))


# Some torch versions build each extension's dlink flags with
# `flags = _SYCL_DLINK_FLAGS; flags += _get_sycl_device_flags()`, which mutates
# the module global so later extensions inherit earlier device objects and the
# SYCL device link fails with "symbol multiply defined".
if isinstance(getattr(torch_cpp_extension, '_SYCL_DLINK_FLAGS', None), list):
    torch_cpp_extension._SYCL_DLINK_FLAGS = _NonMutatingFlags(
        torch_cpp_extension._SYCL_DLINK_FLAGS)


def append_sycl_dlink_objects(object_paths):
    original_get_sycl_device_flags = torch_cpp_extension._get_sycl_device_flags

    def patched_get_sycl_device_flags(*args, **kwargs):
        return original_get_sycl_device_flags(*args, **kwargs) + object_paths

    torch_cpp_extension._get_sycl_device_flags = patched_get_sycl_device_flags


def register_cpp_sycl_sources(source_paths):
    sycl_source_paths = {str(Path(path).resolve()) for path in source_paths}
    original_is_sycl_file = torch_cpp_extension._is_sycl_file

    def patched_is_sycl_file(path):
        return original_is_sycl_file(path) or str(
            Path(path).resolve()) in sycl_source_paths

    torch_cpp_extension._is_sycl_file = patched_is_sycl_file


_SPIRV_EXT_PROBE_SOURCE = '''\
#include <sycl/sycl.hpp>
void deepsymm_spirv_ext_probe(sycl::queue &q) {
    q.submit([&](sycl::handler &h) { h.single_task([=]() {}); });
}
'''


def _spirv_ext_supported(sycl_compiler, extension, aot_target):
    # Query the installed llvm-spirv translator for whether it recognizes a
    # given -spirv-ext extension name, rather than hardcoding.
    # Probe by compiling a trivial SYCL translation unit and attempting a
    # real -fsycl-link device dlink with '-spirv-ext=+<extension>'; if
    # llvm-spirv rejects the name specifically, report unsupported. Any
    # other failure (e.g. broken toolchain) fails open (True) so the probe
    # never masks or replaces a genuine build error elsewhere.
    with tempfile.TemporaryDirectory(prefix='deepsymm_spirv_probe_') as tmp_dir:
        src_path = os.path.join(tmp_dir, 'probe.cpp')
        obj_path = os.path.join(tmp_dir, 'probe.o')
        dlink_path = os.path.join(tmp_dir, 'probe_dlink.o')
        with open(src_path, 'w') as f:
            f.write(_SPIRV_EXT_PROBE_SOURCE)
        try:
            subprocess.run(
                [sycl_compiler, '-fsycl', '-c', '-std=c++20',
                 '-fsycl-targets=spir64_gen', src_path, '-o', obj_path],
                check=True, capture_output=True, text=True)
            result = subprocess.run(
                [sycl_compiler, obj_path, '-o', dlink_path,
                 '-fsycl', '-fsycl-link', '-fsycl-targets=spir64_gen',
                 '-Xs', f'-device {aot_target}',
                 '-Xspirv-translator', f'-spirv-ext=+{extension}'],
                capture_output=True, text=True)
        except (subprocess.CalledProcessError, OSError):
            return True
        if result.returncode == 0:
            return True
        return f"Unknown extension '{extension}'" not in (result.stderr or '')


def patch_sycl_dlink_spirv_ext(sycl_compiler='icpx'):
    # Torch's default -spirv-ext allow-list for the spir64_gen device-link
    # step (-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,...) does
    # not include the extensions used by BF16 and FP4 device code. Query the
    # installed compiler for whether flags are supported
    original_get_sycl_device_flags = torch_cpp_extension._get_sycl_device_flags
    aot_target = os.getenv('XPU_AOT_TARGETS', 'bmg')
    required_extensions = ['SPV_KHR_bfloat16']
    if _spirv_ext_supported(sycl_compiler, 'SPV_INTEL_float4', aot_target):
        required_extensions.append('SPV_INTEL_float4')
    required_extensions = tuple(required_extensions)

    def patched_get_sycl_device_flags(*args, **kwargs):
        flags = list(original_get_sycl_device_flags(*args, **kwargs))
        found_extension_list = False
        for i, flag in enumerate(flags):
            if flag.startswith('-spirv-ext='):
                found_extension_list = True
                missing = [
                    extension for extension in required_extensions
                    if extension not in flag
                ]
                if missing:
                    flags[i] = flag + ''.join(
                        f',+{extension}' for extension in missing
                    )
        if not found_extension_list:
            base_extensions = ('SPV_INTEL_split_barrier', 'SPV_INTEL_2d_block_io',
                               'SPV_INTEL_subgroup_matrix_multiply_accumulate')
            all_extensions = base_extensions + required_extensions
            flags += ['-Xspirv-translator',
                      '-spirv-ext=' + ','.join(f'+{ext}' for ext in all_extensions)]
        return flags

    torch_cpp_extension._get_sycl_device_flags = patched_get_sycl_device_flags


def disable_sycl_host_compiler_split():
    # Existing DeepSymm DeepEP kernels use unnamed SYCL lambdas. Torch's
    # -fsycl-host-compiler wrapper conflicts with -fsycl-unnamed-lambda, so use
    # a unified icpx host/device compile while retaining SyclExtension dlink.
    torch_cpp_extension._wrap_sycl_host_flags = lambda cflags: []


def pin_pkg_config_libs(flags):
    # Resolve each `-lNAME` to the shared library in the `-L` dirs pkg-config emitted
    # with it. The extension link line puts the Python LIBDIR (/usr/lib/x86_64-linux-gnu)
    # first, where libmpi.so is the Open MPI alternative, so an Intel MPI iSHMEM
    # (`Requires: impi`) would otherwise link the wrong libmpi.
    lib_dirs = [f[2:] for f in flags if f.startswith('-L')]
    pinned = []
    for flag in flags:
        if flag.startswith('-l') and not flag.startswith('-l:'):
            hit = next((os.path.join(d, f'lib{flag[2:]}.so') for d in lib_dirs
                        if os.path.exists(os.path.join(d, f'lib{flag[2:]}.so'))), None)
            pinned.append(hit or flag)
        else:
            pinned.append(flag)
    return pinned


def env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ('1', 'true', 'yes', 'on'):
        return True
    if normalized in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError(
        f'Invalid {name}={value!r}; expected one of 1/0, true/false, yes/no, or on/off'
    )


SYCL_TLA_SUBMODULE = Path('third-party') / 'sycl-tla'


def resolve_sycl_tla_dir():
    # SYCL_TLA_DIR points at an existing checkout and takes precedence.
    sycl_tla_dir = os.getenv('SYCL_TLA_DIR', '')
    if sycl_tla_dir:
        return sycl_tla_dir

    # Otherwise use the SYCL-TLA submodule at the SHA pinned in the
    # superproject. DEEPSYMM_SYCL_TLA_REF (branch/tag/SHA) checks out another
    # ref after the sync; without it `git submodule update` resets the
    # submodule to the pinned SHA on every build.
    submodule_dir = THIS_DIR / SYCL_TLA_SUBMODULE
    if (THIS_DIR / '.git').exists():
        subprocess.run(['git', 'submodule', 'update', '--init', os.fspath(SYCL_TLA_SUBMODULE)],
                       cwd=THIS_DIR, check=True)
        sycl_tla_ref = os.getenv('DEEPSYMM_SYCL_TLA_REF', '')
        if sycl_tla_ref:
            subprocess.run(['git', 'fetch', 'origin', sycl_tla_ref], cwd=submodule_dir, check=True)
            subprocess.run(['git', 'checkout', '--detach', 'FETCH_HEAD'], cwd=submodule_dir, check=True)
    return os.fspath(submodule_dir)


if __name__ == '__main__':
    enable_mega_moe = env_flag('DEEPSYMM_ENABLE_MEGA_MOE', default=False)
    use_internode = env_flag('DEEPSYMM_USE_INTERNODE', default=False)
    enable_async_tp = env_flag('DEEPSYMM_ENABLE_ASYNC_TP', default=False)
    # Ring attention targets Xe3 only, so it defaults on for CRI builds: a CRI
    # wheel built without it imports fine but fails on the first ring call.
    # DEEPSYMM_ENABLE_RING_ATTN=0 still opts out.
    aot_targets = [t.strip() for t in os.getenv('XPU_AOT_TARGETS', 'bmg').split(',')]
    enable_ring_attn = env_flag('DEEPSYMM_ENABLE_RING_ATTN', default='cri' in aot_targets)
    print(f'DeepSymm: ring attention {"enabled" if enable_ring_attn else "disabled"} '
          f'(XPU_AOT_TARGETS={",".join(aot_targets)}, '
          f'DEEPSYMM_ENABLE_RING_ATTN={os.getenv("DEEPSYMM_ENABLE_RING_ATTN", "<unset>")})')
    enable_ep_v2 = env_flag('DEEPSYMM_ENABLE_EP_V2', default=True)
    sycl_compiler = os.getenv('SYCL_CXX', 'icpx')
    try:
        subprocess.run([sycl_compiler, '--version'], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit(
            f"Error: SYCL compiler '{sycl_compiler}' not found. "
            "Please install a SYCL compiler (e.g., icpx from Intel oneAPI toolkit) "
            "or set SYCL_CXX to point to a valid SYCL compiler."
        ) from None

    patch_sycl_dlink_spirv_ext(sycl_compiler)

    # Detect icpx's own include path to ensure it takes priority over conda's SYCL headers
    sycl_compiler_path = subprocess.check_output(['which', sycl_compiler], text=True).strip()
    sycl_compiler_include = str(Path(sycl_compiler_path).resolve().parent.parent / 'include')

    # Override CFLAGS/CXXFLAGS to prevent conda from injecting incompatible SYCL headers
    # The conda env embeds -isystem paths to its own (stale) sycl headers via sysconfig;
    # we strip those and only keep safe flags.
    for envvar in ('CFLAGS', 'CXXFLAGS'):
        os.environ[envvar] = '-fPIC -O2 -DNDEBUG'

    # --- deep_symm_cpp extension (symm_mem + modules) ---
    symm_sources = [
        'csrc/bindings.cpp',
        'csrc/symm_mem/bindings.cpp',
        'csrc/symm_mem/IPCSymmetricMemory.cpp',
        'csrc/modules/collectives/Collectives.cpp',
        'csrc/modules/collectives/experimental/MailboxAllReduce.cpp',
        'csrc/modules/moe_tp/LocalPermuteCopy.cpp',
        'csrc/modules/moe_tp/NotifyDispatch.cpp',
        'csrc/modules/collectives/RingAllgather.cpp',
        'csrc/modules/moe_tp/RingAllgatherPermute.cpp',
        'csrc/modules/collectives/RingReduceScatter.cpp',
        'csrc/modules/moe_tp/RingReduceScatterUnpermute.cpp',
        'csrc/modules/moe_tp/UnpermuteReduceScatter.cpp',
        'csrc/modules/moe_tp/MoeGather.cpp',
    ]
    csrc_include_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'csrc')
    symm_include_dirs = [sycl_compiler_include]
    symm_include_dirs.extend(torch.utils.cpp_extension.include_paths())
    symm_libraries = ['torch_cpu', 'torch', 'torch_python', 'c10']

    aot_target = os.getenv('XPU_AOT_TARGETS', 'bmg')
    use_aot = os.getenv('DEEP_SYMM_AOT', '1') == '1'

    symm_compile_args = ['-fsycl', '-O3', '-DUSE_XPU',
                         # Force libsycl's newer plain-array sycl::vec<DataT, N>
                         # storage (the default since oneAPI 2026.1) instead of
                         # the legacy ext_vector_type-based layout that is still
                         # the default on older oneAPI releases (e.g. 2025.x)
                         '-D__SYCL_USE_LIBSYCL8_VEC_IMPL=0',
                         '-include', 'sycl/sycl.hpp',
                         '-idirafter', csrc_include_dir,
                         '-Wno-deprecated-declarations', '-Wno-unused-variable',
                         '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes',
                         '-std=c++20',
                         '-fsycl-default-sub-group-size=32']
    if use_aot:
        symm_compile_args.append('-fsycl-targets=spir64_gen')
        symm_link_args = ['-fsycl', '-fsycl-targets=spir64_gen',
                          '-Xs', f'-device {aot_target}', '-lze_loader']
    else:
        symm_link_args = ['-fsycl', '-lze_loader']

    ishmem_dir_symm = os.getenv('ISHMEM_DIR') or os.getenv('ISHMEM_ROOT')
    if not ishmem_dir_symm and Path('/opt/intel/ishmem').is_dir():
        ishmem_dir_symm = '/opt/intel/ishmem'
    if use_internode:
        symm_sources.append('csrc/symm_mem/ISHMEMSymmetricMemory.cpp')
        symm_compile_args.append('-DDEEPSYMM_USE_INTERNODE')
    if use_internode and ishmem_dir_symm:
        symm_include_dirs.append(os.path.join(ishmem_dir_symm, 'include'))
        symm_compile_args.append('-DDEEP_SYMM_USE_ISHMEM')
        # Recent iSHMEM installs no longer ship a plain libishmem.{a,so}; the
        # actual link flags (e.g. -l:libishmem_host.so plus the device
        # archive) are only known via pkg-config, so resolve them from there
        # instead of hardcoding `-lishmem`.
        ishmem_pkg_config_symm = Path(ishmem_dir_symm) / 'lib' / 'pkgconfig'
        symm_ishmem_libs = None
        if ishmem_pkg_config_symm.exists():
            env = os.environ.copy()
            env['PKG_CONFIG_PATH'] = f'{ishmem_pkg_config_symm}:{env.get("PKG_CONFIG_PATH", "")}'
            try:
                symm_ishmem_libs = subprocess.check_output(
                    ['pkg-config', '--libs', 'ishmem'], env=env,
                    text=True).split()
            except (subprocess.CalledProcessError, FileNotFoundError):
                symm_ishmem_libs = None
        if symm_ishmem_libs:
            symm_link_args.extend(pin_pkg_config_libs(symm_ishmem_libs))
        else:
            symm_link_args.extend(
                [f'-L{os.path.join(ishmem_dir_symm, "lib")}', '-lishmem'])

    # Optionally include the Async TP kernels when explicitly enabled.
    if enable_async_tp:
        sycl_tla_dir = resolve_sycl_tla_dir()
        if not sycl_tla_dir or not Path(sycl_tla_dir, 'include').is_dir():
            raise SystemExit(
                'Async TP requires a SYCL-TLA checkout. '
                f'Run `git submodule update --init {SYCL_TLA_SUBMODULE}` '
                'or set SYCL_TLA_DIR to its root directory.'
            )
        sycl_tla_include = os.path.join(sycl_tla_dir, 'include')
        sycl_tla_examples = os.path.join(sycl_tla_dir, 'examples', 'common')
        symm_sources.append('csrc/modules/async_tp/AllgatherGemmOps.cpp')
        symm_include_dirs.extend([sycl_tla_include, sycl_tla_examples])
        symm_compile_args.extend([
            '-DDEEP_SYMM_ENABLE_ASYNC_TP',
            '-DCUTLASS_ENABLE_SYCL',
        ])

    torch_lib_path = torch_cpp_extension.library_paths()[0]

    # --- deep_symm_ring_attn_cpp extension (Xe3P/CRI-only Ring Attention) ---
    # Kept as a separate extension AOT-targeted only to CRI (XE3_AOT_TARGETS)
    # so multi-target builds such as XPU_AOT_TARGETS=cri,bmg can bundle CRI
    # ring attention alongside cri,bmg shared modules without trying to AOT
    # compile Xe3P/SPV_INTEL_float4 kernels for BMG.
    ring_attn_extensions = []
    if enable_ring_attn:
        sycl_tla_dir = resolve_sycl_tla_dir()
        if not sycl_tla_dir or not Path(sycl_tla_dir, 'include').is_dir():
            raise SystemExit(
                'XE3 FP8 ring requires a SYCL-TLA checkout. '
                f'Run `git submodule update --init {SYCL_TLA_SUBMODULE}` '
                'or set SYCL_TLA_DIR to its root directory.'
            )
        ring_aot_target = os.getenv('XE3_AOT_TARGETS', 'cri')
        ring_sources = [
            'csrc/modules/ring_attn/bindings.cpp',
            'csrc/modules/ring_attn/transport/ipc.cpp',
            'csrc/modules/ring_attn/kernels/bf16/attention.cpp',
            'csrc/modules/ring_attn/kernels/fp8/attention.cpp',
            'csrc/modules/ring_attn/kernels/fp8_mixed/attention.cpp',
            'csrc/modules/ring_attn/kernels/mxfp4/attention.cpp',
            'csrc/modules/ring_attn/kernels/mxfp8/attention.cpp',
            'csrc/modules/ring_attn/kernels/phhybrid/attention.cpp',
        ]
        ring_include_dirs = [
            sycl_compiler_include,
            *torch.utils.cpp_extension.include_paths(),
            os.fspath(THIS_DIR / 'csrc/modules/ring_attn'),
            os.path.join(sycl_tla_dir, 'include'),
            os.path.join(sycl_tla_dir, 'tools', 'util', 'include'),
            os.path.join(sycl_tla_dir, 'applications'),
            # The public FA v2 headers include each other with paths relative
            # to the flash_attention_v2 directory itself (e.g. mha_fwd_mainloop.hpp
            # does #include "utils/mha_varlen.hpp"), so that directory must be
            # an include root as well.
            os.path.join(sycl_tla_dir, 'applications', 'flash_attention_v2'),
        ]
        ring_compile_args = [
            '-fsycl', '-O3', '-DUSE_XPU',
            '-D__SYCL_USE_LIBSYCL8_VEC_IMPL=0',
            '-include', 'sycl/sycl.hpp',
            '-idirafter', csrc_include_dir,
            '-Wno-deprecated-declarations', '-Wno-unused-variable',
            '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes',
            '-std=c++20',
            '-DDEEP_SYMM_ENABLE_XE3_FP8_RING',
            '-DDEEP_SYMM_USE_BF16_TO_E2M1_BUILTIN',
            '-DCUTLASS_ENABLE_SYCL',
            '-DCUTLASS_ENABLE_HEADERS_ONLY',
            '-DCUTLASS_VERSIONS_GENERATED',
            '-D__SYCL_TARGET_INTEL_GPU_CRI__=1',
            '-DSYCL_TARGET_INTEL_GPU_CRI=1',
            '-DSYCL_INTEL_TARGET=35',
            '-DXPU_ENABLED_XE3P=1',
            '-ftemplate-backtrace-limit=0',
            '-fno-sycl-instrument-device-code',
        ]
        if use_aot:
            ring_compile_args.append('-fsycl-targets=spir64_gen')
            ring_link_args = [
                '-fsycl',
                '-fsycl-targets=spir64_gen',
                '-fno-sycl-instrument-device-code',
                '-Xspirv-translator',
                '-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_KHR_bfloat16,+SPV_INTEL_float4',
                '-flink-huge-device-code',
                '-Xs', f'-device {ring_aot_target}',
                '-lze_loader',
            ]
        else:
            ring_link_args = [
                '-fsycl',
                '-fno-sycl-instrument-device-code',
                '-Xspirv-translator',
                '-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_KHR_bfloat16,+SPV_INTEL_float4',
                '-flink-huge-device-code',
                '-lze_loader',
            ]
        ring_attn_extensions.append(Extension(
            name='deep_symm_ring_attn_cpp',
            include_dirs=ring_include_dirs,
            library_dirs=[torch_lib_path],
            sources=ring_sources,
            extra_compile_args=ring_compile_args,
            extra_link_args=ring_link_args,
            libraries=['torch_cpu', 'torch', 'torch_python', 'c10',
                       'c10_xpu', 'torch_xpu', 'sycl'],
            language='c++'))

    # --- deep_symm.moe_ep._C extension (DeepEP MoE dispatch/combine kernels) ---
    deep_ep_aot_target = os.getenv('XPU_AOT_TARGETS', 'bmg')
    intranode_cxx_flags = [
        '-O3',
        '-fsycl',
        '-fsycl-rdc',
        '-fsycl-targets=spir64_gen',
        '-fsycl-unnamed-lambda',
        '-fsycl-default-sub-group-size=32',
        '-Wno-deprecated-declarations',
        '-Wno-unused-variable',
        '-Wno-sign-compare',
        '-Wno-reorder',
        '-Wno-attributes',
        '-DUSE_XPU',
        '-DDEEP_EP_XPU',
        '-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING',
        '-std=c++20',
    ]
    host_cxx_flags = [
        '-O3',
        '-Wno-deprecated-declarations',
        '-Wno-unused-variable',
        '-Wno-sign-compare',
        '-Wno-reorder',
        '-Wno-attributes',
        '-DUSE_XPU',
        '-DDEEP_EP_XPU',
        '-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING',
        '-std=c++20',
    ]
    sycl_flags = [
        '-O3',
        '-fsycl',
        '-fsycl-rdc',
        '-fsycl-targets=spir64',
        '-fsycl-unnamed-lambda',
        '-Wno-deprecated-declarations',
        '-Wno-unused-variable',
        '-Wno-sign-compare',
        '-Wno-reorder',
        '-Wno-attributes',
        '-DUSE_XPU',
        '-DDEEP_EP_XPU',
        '-DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING',
        '-std=c++20',
    ]
    sources = [
        'csrc/modules/moe_ep/deep_ep.cpp', 'csrc/modules/moe_ep/intranode.cpp', 'csrc/modules/moe_ep/intranode_ll.cpp',
        'csrc/modules/moe_ep/layout.cpp'
    ]
    if use_internode:
        sources.append('csrc/modules/moe_ep/internode_ll.cpp')
        sources.append('csrc/modules/moe_ep/internode.cpp')
        host_cxx_flags.append('-DDEEPSYMM_USE_INTERNODE')
        sycl_flags.append('-DDEEPSYMM_USE_INTERNODE')
        register_cpp_sycl_sources(sources)
        disable_sycl_host_compiler_split()
    include_dirs = [sycl_compiler_include] + torch_cpp_extension.include_paths()
    library_dirs = []
    extra_link_args = ['-lze_loader', '-lhwloc']
    if not use_internode:
        extra_link_args = [
            '-fsycl',
            '-fsycl-targets=spir64_gen',
            '-Xs',
            f'-device {deep_ep_aot_target}',
            '-lze_loader',
            '-lhwloc',
        ]
    sycl_dlink_objects = []

    ishmem_dir = os.getenv('ISHMEM_DIR') or os.getenv('ISHMEM_ROOT') or '/opt/intel/ishmem'
    ishmem_pkg_config = Path(ishmem_dir) / 'lib' / 'pkgconfig'
    ishmem_enabled = False
    if use_internode and ishmem_pkg_config.exists():
        env = os.environ.copy()
        env['PKG_CONFIG_PATH'] = f'{ishmem_pkg_config}:{env.get("PKG_CONFIG_PATH", "")}'
        try:
            ishmem_cflags = subprocess.check_output(
                ['pkg-config', '--cflags', 'ishmem'], env=env,
                text=True).split()
            ishmem_libs = subprocess.check_output(
                ['pkg-config', '--libs', 'ishmem'], env=env,
                text=True).split()
        except (subprocess.CalledProcessError, FileNotFoundError):
            ishmem_cflags, ishmem_libs = [], []
        if ishmem_cflags and ishmem_libs:
            ishmem_enabled = True
            host_cxx_flags.append('-DDEEP_EP_ENABLE_ISHMEM')
            sycl_flags.append('-DDEEP_EP_ENABLE_ISHMEM')
            for flag in ishmem_cflags:
                if flag.startswith('-I'):
                    include_dirs.append(flag[2:])
                else:
                    host_cxx_flags.append(flag)
                    sycl_flags.append(flag)
            for flag in ishmem_libs:
                if flag.startswith('-L'):
                    library_dirs.append(flag[2:])
                else:
                    extra_link_args.append(flag)
            # iSHMEM's ishmem.pc emits `-l:libishmem_host.a` (a plain static
            # archive) without --whole-archive. Under the linker's default
            # extraction rules, only object files that satisfy currently
            # undefined symbols are pulled in; the SYCL kernel-registration
            # global constructors (which nothing directly references) get
            # pruned, leaving deep_symm/moe_ep/_C.so with ISHMEM's device-kernel-info
            # descriptors but not the ProgramManager registration ctors. At
            # runtime ishmemi_proxy_init() then calls getDeviceKernelInfo()
            # which returns a null entry -> SEGV inside
            # sycl::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded.
            # Wrap the host archive in --whole-archive so every .o (and thus
            # every global ctor) survives the link.
            _wrapped = []
            _in_group = False
            for flag in extra_link_args:
                if flag == '-l:libishmem_host.a' or flag.endswith('/libishmem_host.a'):
                    if not _in_group:
                        _wrapped.append('-Wl,--whole-archive')
                        _in_group = True
                    _wrapped.append(flag)
                else:
                    if _in_group:
                        _wrapped.append('-Wl,--no-whole-archive')
                        _in_group = False
                    _wrapped.append(flag)
            if _in_group:
                _wrapped.append('-Wl,--no-whole-archive')
            extra_link_args = _wrapped
            ishmem_archive = Path(ishmem_dir) / 'lib' / 'libishmem.a'
            if ishmem_archive.exists():
                assert_ishmem_archive_fresh(ishmem_archive, ishmem_dir)
                check_ishmem_bnxt_inlinable(ishmem_dir)
                assert_ishmem_has_nbi_amo(ishmem_archive, ishmem_dir)
                sycl_dlink_objects = extract_archive_objects_for_sycl_dlink(
                    ishmem_archive,
                    BUILD_DIR / 'ishmem-sycl-dlink')
                append_sycl_dlink_objects(sycl_dlink_objects)
            else:
                # Modern iSHMEM installs (>= 1.5) ship split libishmem_host.a /
                # libishmem_device.a instead of a unified libishmem.a.  The
                # host archive is already linked via pkg-config's -l:...  The
                # device archive holds the SPIR-V device images that back the
                # iSHMEM SYCL kernels; without merging its object files into
                # DeepSymm's -fsycl-link step, ishmemi_proxy_init()'s runtime
                # lookup via ProgramManager::getDeviceKernelInfo returns a
                # null entry and setCompileTimeInfoIfNeeded SEGVs.  Feed those
                # objects into the sycl-dlink phase the same way the legacy
                # libishmem.a path does.
                device_archive = Path(ishmem_dir) / 'lib' / 'libishmem_device.a'
                if device_archive.exists():
                    sycl_dlink_objects = extract_archive_objects_for_sycl_dlink(
                        device_archive,
                        BUILD_DIR / 'ishmem-device-sycl-dlink')
                    append_sycl_dlink_objects(sycl_dlink_objects)
        else:
            raise RuntimeError(
                f'DEEPSYMM_USE_INTERNODE=1, but iSHMEM pkg-config flags could not be resolved from {ishmem_pkg_config}'
            )
    elif use_internode:
        raise RuntimeError(
            f'DEEPSYMM_USE_INTERNODE=1, but iSHMEM was not found at {ishmem_dir}; '
            'set ISHMEM_DIR to an iSHMEM installation containing lib/pkgconfig/ishmem.pc'
        )

    if use_internode and not ishmem_enabled:
        raise RuntimeError('DEEPSYMM_USE_INTERNODE=1 requires iSHMEM support')

    if "TOPK_IDX_BITS" in os.environ:
        topk_idx_bits = int(os.environ['TOPK_IDX_BITS'])
        if topk_idx_bits not in (32, 64):
            raise ValueError(
                f'Unsupported TOPK_IDX_BITS={topk_idx_bits}, expected 32 or 64'
            )
        host_cxx_flags.append(f'-DTOPK_IDX_BITS={topk_idx_bits}')
        sycl_flags.append(f'-DTOPK_IDX_BITS={topk_idx_bits}')
        intranode_cxx_flags.append(f'-DTOPK_IDX_BITS={topk_idx_bits}')

    torch_lib_path = torch_cpp_extension.library_paths()[0]
    library_dirs.append(torch_lib_path)

    # --- deep_symm_topology extension (hwloc-backed topology checker) ---
    topology_sources = [
        'csrc/topology/Topology.cpp',
        'csrc/topology/TopologyBindings.cpp',
    ]
    topology_include_dirs = [sycl_compiler_include]
    topology_include_dirs.extend(torch_cpp_extension.include_paths())
    topology_compile_args = [
        '-O3',
        '-fsycl',
        '-DUSE_XPU',
        '-include', 'sycl/sycl.hpp',
        '-idirafter', csrc_include_dir,
        '-Wno-deprecated-declarations',
        '-Wno-unused-variable',
        '-Wno-sign-compare',
        '-Wno-reorder',
        '-Wno-attributes',
        '-std=c++20',
    ]
    topology_link_args = ['-fsycl', '-lze_loader', '-lhwloc']

    # --- deep_ep_v2_cpp extension (DeepEP V2 port, enabled by default) ---
    ep_v2_extensions = []
    if enable_ep_v2:
        # Dispatch / combine / barrier kernels are JIT-compiled at runtime (DeepJIT, csrc/modules/ep_v2/runtime/jit.hpp);
        # tuned model shapes and Xe core counts: csrc/modules/ep_v2/config/ep.hpp
        # Tuning policy (cache controls, warps per work-group) is selected at runtime per active XPU architecture
        # (csrc/modules/ep_v2/runtime/device.hpp and runtime/jit.hpp), so a single build can target multiple platforms
        # (e.g. XPU_AOT_TARGETS=cri,bmg).
        deep_jit_include_dir = os.fspath(THIS_DIR / 'third-party' / 'deep_jit' / 'include')
        csrc_modules_include_dir = os.fspath(THIS_DIR / 'csrc' / 'modules')
        ep_v2_extensions.append(Extension(
            name='deep_ep_v2_cpp',
            # `csrc/modules` resolves the `<ep_v2/...>` includes shared with the JIT-compiled device code
            include_dirs=[sycl_compiler_include, deep_jit_include_dir, csrc_modules_include_dir]
            + torch_cpp_extension.include_paths(),
            library_dirs=[torch_lib_path],
            sources=['csrc/modules/ep_v2/python_api.cpp',
                     'csrc/modules/ep_v2/kernels/comm/context.cpp'],
            # Header-only changes must trigger a rebuild as well
            depends=sorted(str(p) for p in Path('csrc/modules/ep_v2').rglob('*.hpp')),
            extra_compile_args=[
                '-O3', '-fsycl', '-fsycl-targets=spir64_gen',
                # The inline vISA helpers assume 32-wide sub-groups
                '-fsycl-default-sub-group-size=32',
                # One device module per kernel (the EP kernels are instantiated for many shapes)
                '-fsycl-device-code-split=per_kernel',
                '-DUSE_XPU', '-std=c++20',
                # Device asserts must stay enabled; CFLAGS above injects -DNDEBUG
                '-UNDEBUG',
                '-Wno-deprecated-declarations', '-Wno-unused-variable',
                '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes',
            ],
            extra_link_args=['-fsycl', '-fsycl-targets=spir64_gen', '-fsycl-device-code-split=per_kernel',
                             '-Xs', f'-device {aot_target}', '-lze_loader'],
            libraries=['torch_cpu', 'torch', 'torch_python', 'c10',
                       'c10_xpu', 'torch_xpu', 'sycl'],
            language='c++'))

    try:
        cmd = ['git', 'rev-parse', '--short', 'HEAD']
        revision = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
    except Exception:
        revision = ''

    os.environ['CXX'] = os.getenv('SYCL_CXX', 'icpx')

    if use_internode:
        deep_ep_extension = SyclExtension(
            name='deep_symm.moe_ep._C',
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            sources=sources,
            extra_compile_args={
                'cxx': host_cxx_flags,
                'sycl': sycl_flags,
            },
            extra_link_args=extra_link_args,
            libraries=[
                'torch_cpu', 'torch', 'torch_python', 'c10',
                'c10_xpu', 'torch_xpu', 'sycl'
            ],
            language='c++')
    else:
        deep_ep_extension = Extension(
            name='deep_symm.moe_ep._C',
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            sources=sources,
            extra_compile_args=intranode_cxx_flags,
            extra_link_args=extra_link_args,
            libraries=[
                'torch_cpu', 'torch', 'torch_python', 'c10',
                'c10_xpu', 'torch_xpu', 'sycl'
            ],
            language='c++')

    # --- deep_symm_ishmem extension (iSHMEM ring/all-reduce collectives) ---
    # Kept separate from the AOT-compiled deep_symm_cpp: these sources need a
    # JIT (spir64) -fsycl-link step that merges in iSHMEM's device objects.
    ishmem_collectives_extension = None
    if ishmem_dir_symm:
        ishmem_collectives_sources = [
            'csrc/modules/collectives/RingAllgatherISHMEM.cpp',
            'csrc/modules/collectives/RingReduceScatterISHMEM.cpp',
            'csrc/modules/collectives/AllreduceISHMEM.cpp',
            'csrc/modules/collectives/ISHMEMRuntime.cpp',
            'csrc/modules/async_tp/CrossNicExchange.cpp',
            'csrc/modules/moe_tp/RingAllgatherISHMEMPermute.cpp',
            'csrc/modules/moe_tp/RingReduceScatterISHMEMUnpermute.cpp',
            'csrc/modules/moe_tp/NotifyDispatchISHMEM.cpp',
        ]
        register_cpp_sycl_sources(ishmem_collectives_sources)
        disable_sycl_host_compiler_split()
        ishmem_lib_dir = Path(ishmem_dir_symm) / 'lib'
        ishmem_host_lib = ishmem_lib_dir / 'libishmem_host.so'
        ishmem_device_archive = ishmem_lib_dir / 'libishmem_device.a'
        if not (ishmem_host_lib.exists() and ishmem_device_archive.exists()):
            raise RuntimeError(
                f'deep_symm_ishmem requires {ishmem_host_lib} and {ishmem_device_archive}')
        # These kernels call iSHMEM's SYCL_EXTERNAL device functions, so the
        # device archive objects must be merged into the -fsycl-link step or
        # they fail at runtime JIT with "Unresolved Symbol <ishmemx_...>".
        # The hook is global, so skip it if deep_symm.moe_ep._C already registered them.
        if not sycl_dlink_objects:
            append_sycl_dlink_objects(extract_archive_objects_for_sycl_dlink(
                ishmem_device_archive,
                BUILD_DIR / 'ishmem-device-sycl-dlink',
            ))
        ishmem_collectives_flags = ['-DDEEP_SYMM_USE_ISHMEM']
        ishmem_collectives_extension = SyclExtension(
            name='deep_symm_ishmem',
            include_dirs=[*symm_include_dirs, os.path.join(ishmem_dir_symm, 'include')],
            library_dirs=[torch_lib_path],
            sources=ishmem_collectives_sources,
            extra_compile_args={
                'cxx': [*host_cxx_flags, *ishmem_collectives_flags],
                'sycl': [*sycl_flags, *ishmem_collectives_flags],
            },
            # Link iSHMEM's host runtime dynamically: libishmem_host.so carries
            # its own runtime dependencies (e.g. MPI), so DeepSymm doesn't.
            extra_link_args=[
                '-lze_loader',
                f'-L{ishmem_lib_dir}', '-l:libishmem_host.so',
                f'-Wl,-rpath,{ishmem_lib_dir}',
            ],
            libraries=[
                'torch_cpu', 'torch', 'torch_python', 'c10',
                'c10_xpu', 'torch_xpu', 'sycl',
            ],
            language='c++',
        )

    # Mega EP LL (push dispatch / combine) is standalone: it needs no CUTLASS and is not
    # gated by DEEPSYMM_ENABLE_MEGA_MOE. It is always built.
    mega_moe_extensions = []
    mega_moe_extensions.append(Extension(
        name='deep_symm.mega._C_ep_ll',
        sources=[f'csrc/modules/mega/{n}.cpp' for n in ('ep_ll_pybind', 'ep_dispatch', 'ep_combine', 'quantize', 'mega_routing')],
        depends=['csrc/modules/mega/ep_dispatch.hpp', 'csrc/modules/mega/ep_combine.hpp', 'csrc/modules/mega/quantize.hpp',
                 'csrc/modules/mega/mega_routing.hpp',
                 'csrc/modules/moe_tp/ring_signal.hpp', 'csrc/modules/moe_tp/MoeGatherKernel.hpp'],
        include_dirs=[sycl_compiler_include, str(THIS_DIR), str(THIS_DIR / 'csrc/modules/mega/vllm_quant'), *torch_cpp_extension.include_paths()],
        library_dirs=[torch_lib_path],
        extra_compile_args=[
            '-fsycl', '-O3', '-DNDEBUG', '-std=c++20', '-fsycl-targets=spir64_gen',
            '-fvisibility=hidden', '-fno-sycl-instrument-device-code',
            '-D__SYCL_TARGET_INTEL_GPU_CRI__=1', '-DSYCL_INTEL_TARGET=35',
            '-Wno-deprecated-declarations', '-Wno-unused-variable', '-Wno-sign-compare',
        ],
        extra_link_args=[
            '-fsycl', '-fsycl-targets=spir64_gen',
            '-Xsycl-target-backend=spir64_gen',
            f"-device {os.getenv('XE3_AOT_TARGETS', 'cri')}",
            '-Xspirv-translator',
            '-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,'
            '+SPV_INTEL_subgroup_matrix_multiply_accumulate',
            '-lze_loader',
        ],
        libraries=['torch_cpu', 'torch', 'torch_python', 'c10',
                   'c10_xpu', 'torch_xpu', 'sycl'],
        language='c++'))

    if enable_mega_moe:
        cutlass_root = Path(resolve_sycl_tla_dir())
        mega_moe_extensions.append(Extension(
            name='deep_symm.mega._C',
            sources=[f'csrc/modules/mega/{n}.cpp' for n in (
                'xe3_fused_pybind', 'dispatch', 'gc_ep_dispatch', 'gc_ep_combine', 'dispatch_gemm',
                'dispatch_gemm_kernel', 'dispatch_gemm_kernel_fp4', 'l1_baseline', 'l2_forward')] + [
                f'csrc/modules/mega/grouped_gemm/xe_3/runner/{n}.cpp'
                for n in ('greedy_w4a8', 'greedy_mxfp4', 'greedy_mxfp4_aligned', 'greedy_mxfp4_w2', 'greedy_mxfp4_w2_prefill', 'greedy_mxfp4_decode', 'greedy_bf16', 'greedy_tuned_bf16', 'mid_mask_mlp')] + [
                # Fused L2 + unpermute + combine (the `l2x` submodule)
                'csrc/modules/mega/l2x.cpp'],
            include_dirs=[
                sycl_compiler_include, str(THIS_DIR),
                str(cutlass_root / 'include'), str(cutlass_root / 'tools/util/include'),
                *torch_cpp_extension.include_paths(),
            ],
            library_dirs=[torch_lib_path],
            extra_compile_args=[
                '-fsycl', '-O3', '-std=c++20', '-fsycl-targets=spir64_gen',
                '-fvisibility=hidden', '-fsycl-device-code-split=per_kernel',
                '-DCUTLASS_ENABLE_HEADERS_ONLY', '-DCUTLASS_ENABLE_SYCL',
                '-DCUTLASS_VERSIONS_GENERATED', '-D__SYCL_TARGET_INTEL_GPU_CRI__',
                '-DSYCL_INTEL_TARGET=35', '-DMOE_PREPACKED_B_LOAD_BF16=0',
                '-DVLLM_GRF_SIZE=512', '-fno-sycl-instrument-device-code',
                '-Wno-deprecated-declarations', '-Wno-unused-variable', '-Wno-sign-compare',
            ],
            extra_link_args=[
                '-fsycl', '-fsycl-targets=spir64_gen', '-fsycl-device-code-split=per_kernel',
                '-Xsycl-target-backend=spir64_gen',
                f"-device {os.getenv('XE3_AOT_TARGETS', 'cri')}",
                '-Xspirv-translator',
                '-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,'
                '+SPV_INTEL_subgroup_matrix_multiply_accumulate',
                '-lze_loader',
            ],
            libraries=['torch_cpu', 'torch', 'torch_python', 'c10',
                       'c10_xpu', 'torch_xpu', 'sycl'],
            language='c++'))
        # W4A8 (fp8_fp4_mega_moe) fused L2 as its own module, built without IGC's spill retry (see l2x.cpp).
        mega_c = mega_moe_extensions[-1]
        device_arg = f"-device {os.getenv('XE3_AOT_TARGETS', 'cri')}"
        assert device_arg in mega_c.extra_link_args
        mega_moe_extensions.append(Extension(
            name='deep_symm.mega._C_l2x_w4a8',
            sources=['csrc/modules/mega/l2x_w4a8.cpp',
                     'csrc/modules/mega/grouped_gemm/xe_3/runner/mid_mask_mlp.cpp'],
            depends=['csrc/modules/mega/l2x.cpp'],
            include_dirs=mega_c.include_dirs,
            library_dirs=mega_c.library_dirs,
            extra_compile_args=list(mega_c.extra_compile_args),
            extra_link_args=[device_arg + " -options \"-igc_opts 'DisableRecompilation=1'\"" if arg == device_arg else arg
                             for arg in mega_c.extra_link_args],
            libraries=mega_c.libraries,
            language='c++'))
        # Main module: AOT through the intel_gpu_<arch> target, like vllm-xpu-kernels' grouped GEMM.
        aot_target = f"-fsycl-targets=intel_gpu_{os.getenv('XE3_AOT_TARGETS', 'cri')}"
        mega_c.extra_compile_args = [aot_target if arg == '-fsycl-targets=spir64_gen' else arg
                                     for arg in mega_c.extra_compile_args]
        mega_c.extra_link_args = [aot_target if arg == '-fsycl-targets=spir64_gen' else arg
                                  for arg in mega_c.extra_link_args
                                  if arg not in ('-Xsycl-target-backend=spir64_gen', device_arg)]
        # Same IGC option vllm-xpu-kernels passes for its xe_3 grouped GEMM (vector-alias spill workaround).
        mega_c.extra_link_args += ['-Xs', "-options \"-igc_opts 'VectorAliasBBThreshold=10000'\""]

    # The EP v2 device kernels are JIT-compiled at runtime from `<library_root>/csrc/modules/ep_v2`; ship the headers
    # inside the wheel so it works without a source tree (see deep_symm/ep_v2/__init__.py).
    ep_v2_package_data = {}
    if enable_ep_v2:
        jit_root = THIS_DIR / 'deep_symm' / 'ep_v2' / '_jit_root'
        shutil.rmtree(jit_root, ignore_errors=True)
        shutil.copytree(THIS_DIR / 'csrc' / 'modules' / 'ep_v2', jit_root / 'csrc' / 'modules' / 'ep_v2',
                        ignore=shutil.ignore_patterns('*.cpp'))
        ep_v2_package_data = {'deep_symm.ep_v2': [
            os.path.relpath(os.path.join(d, f), THIS_DIR / 'deep_symm' / 'ep_v2')
            for d, _, files in os.walk(jit_root) for f in files]}

    setuptools.setup(
        name='deep_symm',
        version='1.0.0' + revision,
        packages=setuptools.find_packages(include=['deep_symm', 'deep_symm.*']),
        package_data=ep_v2_package_data,
        ext_modules=[
            Extension(
                name='deep_symm_cpp',
                include_dirs=symm_include_dirs,
                library_dirs=[torch_lib_path],
                sources=symm_sources,
                extra_compile_args=symm_compile_args,
                extra_link_args=symm_link_args,
                libraries=symm_libraries,
                language='c++'),
            *ring_attn_extensions,
            deep_ep_extension,
            Extension(name='deep_symm_topology',
                      include_dirs=topology_include_dirs,
                      sources=topology_sources,
                      extra_compile_args=topology_compile_args,
                      extra_link_args=topology_link_args,
                      language='c++'),
            *([ishmem_collectives_extension] if ishmem_collectives_extension is not None else []),
            *mega_moe_extensions,
        ] + ep_v2_extensions,
        options={'build': {'build_base': str(BUILD_DIR)}},
        cmdclass={'build_ext': BuildExtension})
