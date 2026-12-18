#!/usr/bin/env python3

import os
import subprocess
import sys
import time
from pathlib import Path


real_compiler = os.environ['DEEP_JIT_TEST_REAL_SYCL_COMPILER']
arguments = sys.argv[1:]
if '--version' in arguments:
    raise SystemExit(subprocess.call([real_compiler, *arguments]))

barrier_dir = Path(os.environ['DEEP_JIT_TEST_SYCL_BARRIER_DIR'])
barrier_dir.mkdir(parents=True, exist_ok=True)
(barrier_dir / str(os.getpid())).touch()
progress_path = Path(os.environ['DEEP_JIT_TEST_PYTHON_PROGRESS_PATH'])
deadline = time.monotonic() + 60
while not progress_path.exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('Python thread made no progress while the SYCL compiler was blocked')
    time.sleep(0.001)

raise SystemExit(subprocess.call([real_compiler, *arguments]))
