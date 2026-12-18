import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths as torch_include_paths
from torch.utils.cpp_extension import library_paths as torch_library_paths
from torch.utils.cpp_extension import load


if not __debug__:
    raise RuntimeError('DeepJIT tests require Python assertions to be enabled')


ROOT = Path(__file__).resolve().parent.parent
TEST_XPU_PROJECT = ROOT / 'tests' / 'test_xpu_proj'


def get_sycl_compiler():
    candidates = []
    explicit = os.environ.get('DJ_JIT_SYCL_COMPILER')
    if explicit:
        candidates.append(Path(explicit))
    discovered = shutil.which('icpx')
    if discovered:
        candidates.append(Path(discovered))
    for variable, suffix in (('CMPLR_ROOT', 'bin/icpx'), ('ONEAPI_ROOT', 'compiler/latest/bin/icpx')):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root) / suffix)
    candidates.append(Path('/opt/intel/oneapi/compiler/latest/bin/icpx'))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise RuntimeError('the Intel oneAPI SYCL compiler (icpx) was not found')


def clear_external_jit_environment():
    suffixes = {
        'JIT_AOT',
        'JIT_CACHE_DIR',
        'JIT_CPP_STANDARD',
        'JIT_DEBUG',
        'JIT_DUMP_ASM',
        'JIT_KERNEL_DEBUG_INFO',
        'JIT_LARGE_GRF',
        'JIT_LAUNCH_BLOCKING',
        'JIT_PRINT_COMPILER_COMMAND',
        'JIT_PRINT_LOAD_TIME',
        'JIT_SYCL_BF16_DEVICE_LIB',
        'JIT_SYCL_COMPILER',
        'JIT_SYCL_DEVICE_LIB_DIR',
        'JIT_SYCL_USER_DEVICE_LIBS',
        'JIT_SYCL_LINK_DEVICE_LIBS',
    }
    for name in tuple(os.environ):
        if name in suffixes or any(name.endswith('_' + suffix) for suffix in suffixes):
            os.environ.pop(name)
    for name in ('CPATH', 'CPLUS_INCLUDE_PATH', 'C_INCLUDE_PATH'):
        os.environ.pop(name, None)


def validate_header_self_containment(temporary_dir, compiler, include_paths):
    include_root = ROOT / 'include'
    headers = sorted(
        path.relative_to(include_root)
        for path in (include_root / 'deep_jit').rglob('*.hpp')
        if 'backend/cuda/' not in path.as_posix() and 'backend/ascend/' not in path.as_posix()
    )
    source_path = temporary_dir / 'header_self_containment.cpp'
    for header in headers:
        source_path.write_text(f'#include <{header.as_posix()}>\n', encoding='utf-8')
        command = [
            str(compiler), '-fsycl', '-std=c++20', '-fsyntax-only', '-Werror',
            '-Wno-attributes', '-Wno-deprecated-declarations', '-Wno-unused-function',
            '-Wno-unused-template', '-Wno-missing-field-initializers',
            '-Wno-missing-designated-field-initializers', str(source_path),
        ]
        for include_path in include_paths:
            command.extend(['-isystem', str(include_path)])
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, f'{header}:\n{result.stdout}{result.stderr}'
    print(f'validated {len(headers)} self-contained XPU/public headers', flush=True)


def validate_lazy_import(module_path, temporary_dir):
    code = '''
import importlib.util
import os
import sys
from pathlib import Path

import torch

os.environ['DJ_JIT_SYCL_COMPILER'] = '/path/that/does/not/exist'
spec = importlib.util.spec_from_file_location('deep_jit_xpu_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
try:
    module.get_jit()
except RuntimeError as exception:
    assert 'lazy object must be initialized before use' in str(exception)
else:
    raise AssertionError('empty lazy JIT unexpectedly initialized')

module.init_jit(sys.argv[2])
assert not Path(sys.argv[3]).exists()
try:
    module.get_jit()
except RuntimeError as exception:
    assert 'lazy object must be initialized before use' not in str(exception)
else:
    raise AssertionError('runtime unexpectedly initialized with an invalid compiler')
'''
    lazy_cache = temporary_dir / 'lazy_import_cache'
    env = os.environ.copy()
    env['DJ_JIT_CACHE_DIR'] = str(lazy_cache)
    subprocess.run(
        [sys.executable, '-c', code, str(module_path), str(TEST_XPU_PROJECT), str(lazy_cache)],
        env=env, check=True, timeout=300,
    )
    assert not lazy_cache.exists(), 'importing the extension initialized the lazy runtime'


def validate_compile_releases_gil(module, temporary_dir, compiler):
    delayed_compiler = temporary_dir / 'delayed_icpx'
    shutil.copy2(TEST_XPU_PROJECT / 'scripts' / 'delayed_icpx.py', delayed_compiler)
    delayed_compiler.chmod(0o755)

    cache_root = temporary_dir / 'gil_cache'
    barrier_dir = temporary_dir / 'sycl_barrier'
    progress_path = temporary_dir / 'python_progress'
    environment = {
        'XPU_GIL_JIT_CACHE_DIR': str(cache_root),
        'XPU_GIL_JIT_SYCL_COMPILER': str(delayed_compiler),
        'DEEP_JIT_TEST_REAL_SYCL_COMPILER': str(compiler),
        'DEEP_JIT_TEST_SYCL_BARRIER_DIR': str(barrier_dir),
        'DEEP_JIT_TEST_PYTHON_PROGRESS_PATH': str(progress_path),
    }
    saved = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    module.prepare_gil_runtime()

    finished = threading.Event()
    progress = [0]

    def worker():
        while not barrier_dir.exists() and not finished.is_set():
            time.sleep(0.001)
        if finished.is_set():
            return
        while not any(barrier_dir.iterdir()) and not finished.is_set():
            time.sleep(0.001)
        if finished.is_set():
            return
        progress_path.touch()
        while not finished.is_set():
            progress[0] += 1

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        artifact = Path(module.compile_for_gil_test())
    finally:
        finished.set()
        thread.join(timeout=5)
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    assert not thread.is_alive()
    assert progress_path.is_file()
    assert progress[0] > 0
    assert (artifact / '.committed').is_file()
    print(f'validated compile-time GIL release ({progress[0]} observer iterations)', flush=True)


def validate_direct_cache_publication(module_path, temporary_dir):
    cache_root = temporary_dir / 'direct_cache'
    coordination = temporary_dir / 'direct_cache_coordination'
    coordination.mkdir()
    start_path = coordination / 'start'
    processes = []
    for index in range(4):
        processes.append(subprocess.Popen(
            [
                sys.executable,
                str(TEST_XPU_PROJECT / 'scripts/cache_publication_worker.py'),
                str(module_path), str(cache_root), str(index),
                str(coordination / f'ready_{index}'), str(start_path),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True,
        ))
    deadline = time.monotonic() + 120
    while len(list(coordination.glob('ready_*'))) != len(processes):
        assert time.monotonic() < deadline
        assert all(process.poll() is None for process in processes)
        time.sleep(0.01)
    start_path.touch()
    winners = []
    for process in processes:
        output, _ = process.communicate(timeout=120)
        assert process.returncode == 0, output
        lines = [line for line in output.splitlines() if line.startswith('WINNER=')]
        assert len(lines) == 1, output
        winners.append(lines[0].removeprefix('WINNER='))
    assert len(set(winners)) == 1
    final_path = cache_root / 'cache/atomic_publication.digest'
    assert (final_path / '.committed').is_file()
    assert (final_path / 'owner_a').read_text() == winners[0]
    assert (final_path / 'owner_b').read_text() == winners[0]
    print('validated direct 4-process atomic publication', flush=True)


def validate_multiprocess_compile(module_path, temporary_dir):
    cache_root = temporary_dir / 'process_cache'
    env = os.environ.copy()
    env['XPU_PROCESS_JIT_CACHE_DIR'] = str(cache_root)
    cases = [('shared_process_kernel', 13)] * 4
    processes = [subprocess.Popen(
        [
            sys.executable,
            str(TEST_XPU_PROJECT / 'scripts/process_worker.py'),
            str(module_path), 'compile', tag, str(bias),
        ],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    ) for tag, bias in cases]
    artifacts = []
    for process in processes:
        output, _ = process.communicate(timeout=600)
        assert process.returncode == 0, output
        lines = [line for line in output.splitlines() if line.startswith('ARTIFACT=')]
        assert len(lines) == 1, output
        artifacts.append(Path(lines[0].removeprefix('ARTIFACT=')))
    assert len(set(artifacts)) == 1
    assert (artifacts[0] / '.committed').is_file()

    launch = subprocess.run(
        [
            sys.executable,
            str(TEST_XPU_PROJECT / 'scripts/process_worker.py'),
            str(module_path), 'launch', 'shared_process_kernel', '13',
        ],
        env=env, capture_output=True, text=True, timeout=300,
    )
    assert launch.returncode == 0, launch.stdout + launch.stderr
    assert 'RESULT=14' in launch.stdout
    print('validated 4-process same-key compilation and cache-hit launch', flush=True)


def validate_diagnostic_output(module_path, temporary_dir):
    code = '''
import importlib.util
import sys

import torch

torch.xpu.set_device(0)
spec = importlib.util.spec_from_file_location('deep_jit_xpu_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.init_jit(sys.argv[2])
print(f'RESULT={module.run_registered_jit(37)}')
'''
    env = os.environ.copy()
    env['XPU_PYTHON_API_JIT_CACHE_DIR'] = str(temporary_dir / 'diagnostic_cache')
    env['XPU_PYTHON_API_JIT_PRINT_COMPILER_COMMAND'] = '1'
    env['XPU_PYTHON_API_JIT_PRINT_LOAD_TIME'] = '1'
    result = subprocess.run(
        [sys.executable, '-c', code, str(module_path), str(TEST_XPU_PROJECT)],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'Running command:' in result.stdout
    assert 'Load time (' in result.stdout
    assert 'RESULT=38' in result.stdout
    print('validated compiler and load diagnostics', flush=True)


def validate_artifacts(temporary_dir):
    metadata_paths = sorted(temporary_dir.rglob('meta.json'))
    assert metadata_paths
    for metadata_path in metadata_paths:
        artifact = metadata_path.parent
        assert (artifact / '.committed').is_file(), artifact
        assert (artifact / 'kernel.cpp').is_file(), artifact
        assert (artifact / 'kernel.spv').stat().st_size > 0, artifact
        metadata = json.loads(metadata_path.read_text())
        assert set(metadata) == {'command', 'config', 'compiler_info', 'compiler_options', 'device_libs'}
        assert set(metadata['compiler_info']) == {'path', 'version', 'ocloc_path', 'ocloc_version', 'device_lib_dir'}
        assert set(metadata['compiler_options']) == {
            'optimize_level', 'fast_math', 'debug_info', 'dump_llvm_ir',
            'use_kernel_compiler', 'kernel_name', 'aot', 'arch', 'large_grf',
            'link_device_libs', 'bf16_device_lib', 'user_device_libs',
            'sycl_flags', 'ocloc_flags', 'build_flags', 'ext_build_options',
            'extra_sycl_flags', 'extra_ocloc_flags', 'extra_build_flags', 'extra_ext_build_options',
        }
        assert metadata['compiler_info']['path']
        assert metadata['compiler_info']['version']
        assert metadata['compiler_options']['arch']
        assert metadata['command']
    print(f'validated {len(metadata_paths)} XPU artifacts', flush=True)


def run_worker():
    clear_external_jit_environment()
    compiler = get_sycl_compiler()
    os.environ['CXX'] = str(compiler)
    include_paths = [
        ROOT / 'include',
        Path(sysconfig.get_paths()['include']),
        *map(Path, torch_include_paths()),
    ]
    library_paths = [*map(Path, torch_library_paths())]
    torch_lib_dir = Path(torch.__file__).resolve().parent / 'lib'

    temporary_parent = os.environ.get('DEEP_JIT_TEST_TMPDIR')
    with tempfile.TemporaryDirectory(prefix='deep-jit-xpu-', dir=temporary_parent) as temporary_dir, \
            tempfile.TemporaryDirectory(prefix='deep-jit-xpu-build-') as build_dir:
        temporary_dir = Path(temporary_dir)
        build_dir = Path(build_dir)
        cache_root = temporary_dir / 'cache'
        os.environ['DEEP_JIT_XPU_TEST_SOURCE_DIR'] = str(TEST_XPU_PROJECT)
        os.environ['DEEP_JIT_XPU_TEST_CACHE_ROOT'] = str(cache_root)
        os.environ['DJ_JIT_CACHE_DIR'] = str(temporary_dir / 'global_cache')
        os.environ['XPU_TEST_JIT_CACHE_DIR'] = str(cache_root)
        os.environ['XPU_TEST_JIT_AOT'] = '0'
        os.environ['XPU_TEST_JIT_DEBUG'] = '0'
        os.environ['XPU_TEST_JIT_DUMP_ASM'] = '0'
        os.environ['XPU_TEST_JIT_KERNEL_DEBUG_INFO'] = '0'
        os.environ['XPU_TEST_JIT_LARGE_GRF'] = '0'
        os.environ['XPU_TEST_JIT_LAUNCH_BLOCKING'] = '0'
        os.environ['XPU_TEST_JIT_PRINT_COMPILER_COMMAND'] = '0'
        os.environ['XPU_TEST_JIT_PRINT_LOAD_TIME'] = '0'
        os.environ.setdefault('MAX_JOBS', '8')

        extra_ldflags = ['-fsycl']
        for library_path in library_paths:
            extra_ldflags.append(f'-L{library_path}')
        extra_ldflags.extend(['-ldl', '-lc10_xpu', '-ltorch_xpu', f'-Wl,-rpath,{torch_lib_dir}'])
        module = load(
            name='deep_jit_xpu_test',
            sources=[str(TEST_XPU_PROJECT / 'main.cpp')],
            extra_cflags=[
                '-std=c++20', '-O3', '-fPIC', '-fsycl', '-Wall', '-Wextra', '-Werror',
                '-Wno-attributes', '-Wno-deprecated-declarations',
                '-Wno-missing-field-initializers', '-Wno-missing-designated-field-initializers',
                '-Wno-unused-function', '-Wno-unused-template',
            ],
            extra_include_paths=[str(path) for path in include_paths],
            extra_ldflags=extra_ldflags,
            build_directory=str(build_dir),
            with_cuda=False,
            verbose=True,
        )

        validate_header_self_containment(temporary_dir, compiler, include_paths)

        # NOTES: validations that drive the device from a child process run before this
        # process opens its own device context, so that only one client is connected at
        # a time; a client disconnect tears down the shared context on the simulator
        validate_lazy_import(module.__file__, temporary_dir)
        validate_diagnostic_output(module.__file__, temporary_dir)

        torch.xpu.set_device(0)
        os.environ['XPU_PYTHON_API_JIT_CACHE_DIR'] = str(temporary_dir / 'python_api_cache')
        module.init_jit(str(TEST_XPU_PROJECT))
        assert module.get_jit() is not None
        assert module.run_registered_jit(31) == 32
        try:
            module.compile_invalid_registered_jit()
        except RuntimeError as exception:
            assert 'command failed with exit code' in str(exception)
        else:
            raise AssertionError('invalid SYCL source unexpectedly compiled')
        assert module.run_registered_jit(33) == 34
        validate_compile_releases_gil(module, temporary_dir, compiler)
        validate_direct_cache_publication(module.__file__, temporary_dir)
        module.run_tests(module)
        # Temporary disable multiprocess compile and artifact validation for now
        # validate_multiprocess_compile(module.__file__, temporary_dir)
        # validate_artifacts(temporary_dir)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == '--worker':
        run_worker()
        return

    assert len(sys.argv) == 1, sys.argv
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), '--worker'],
        start_new_session=True,
    )
    try:
        return_code = process.wait(timeout=3600)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    if return_code != 0:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        raise subprocess.CalledProcessError(return_code, process.args)


if __name__ == '__main__':
    main()
