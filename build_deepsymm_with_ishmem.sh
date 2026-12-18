#!/bin/bash
set -e

usage() {
    cat <<USAGE
Usage: $0 [-b|--build-dir DIR]

  -b, --build-dir DIR   setuptools build directory (default: build, relative to the
                        repo root; also settable via DEEPSYMM_BUILD_DIR). It is
                        wiped before building.
  -h, --help            show this help
USAGE
}

BUILD_DIR="${DEEPSYMM_BUILD_DIR:-build}"
while [ $# -gt 0 ]; do
    case "$1" in
        -b|--build-dir)
            [ -n "${2:-}" ] || { echo "error: $1 requires a directory" >&2; usage >&2; exit 1; }
            BUILD_DIR="$2"; shift 2 ;;
        --build-dir=*) BUILD_DIR="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

echo "START $(date)"
if [ -f "${GFX_BASE:-/opt/gfx-deps}/env.sh" ]; then
    source "${GFX_BASE:-/opt/gfx-deps}/env.sh"
else
    source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
fi
export PIP_BREAK_SYSTEM_PACKAGES=1
export DEEP_EP_TARGET=xpu
export ISHMEM_DIR="${ISHMEM_DIR:-/opt/intel/ishmem}"
# An iSHMEM built with Intel MPI has "Requires: impi" in ishmem.pc; impi.pc is only
# on PKG_CONFIG_PATH after Intel MPI's vars.sh (gfx-deps env.sh sets a bogus I_MPI_ROOT).
if grep -qE '^Requires:.*\bimpi\b' "$ISHMEM_DIR/lib/pkgconfig/ishmem.pc" 2>/dev/null; then
    # shellcheck source=/dev/null
    source "${I_MPI_VARS:-/opt/intel/oneapi/mpi/latest/env/vars.sh}"
fi
export DEEPSYMM_USE_INTERNODE="${DEEPSYMM_USE_INTERNODE:-1}"

cd "$(dirname "$0")"
REPO_DIR="$(pwd -P)"
BUILD_DIR="$(realpath -m "$BUILD_DIR")"
case "$BUILD_DIR" in
    /|"$REPO_DIR"|"$HOME") echo "error: refusing to use '$BUILD_DIR' as build dir (it is wiped)" >&2; exit 1 ;;
esac
export DEEPSYMM_BUILD_DIR="$BUILD_DIR"
echo "BUILD_DIR=$BUILD_DIR"
# remove stale device link file and existing build
rm -rf "$BUILD_DIR"
python3 setup.py build_ext --inplace
echo "EXIT_CODE=$? END $(date)"
