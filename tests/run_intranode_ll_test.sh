#!/usr/bin/env bash
# Intranode (single-node, PCIe/IPC) DeepEP low-latency test.
#
# No iSHMEM, no IBGDA, no MPI: every rank-to-rank transfer is a PCIe P2P
# access through a Level-Zero-IPC-mapped peer buffer. See
# docs/intranode_ll_design.md.
#
# Usage:
#   bash tests/run_intranode_ll_test.sh [extra test args...]
#
# Environment:
#   ZE_AFFINITY_MASK   GPUs to use (default 4,5,6,7)
#   NUM_PROCESSES      ranks to spawn (default: number of GPUs in the mask)
#   CPUSET             CPUs to pin to, e.g. 64-95. GPUs 4-7 are on NUMA node 1
#                      here, whose CPUs are 64-127,192-255. Pinning only helps
#                      run-to-run stability -- the data path is EU stores and
#                      never touches host memory (see docs, section 7.5).
#   NUMA_NODE          memory node to bind to when CPUSET is set (default 1)
set -euo pipefail

cd "$(dirname "$0")/.."

export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-4,5,6,7}"
NUM_PROCESSES="${NUM_PROCESSES:-$(awk -F, '{print NF}' <<<"$ZE_AFFINITY_MASK")}"

export PYTHONPATH="$PWD:$PWD/tests:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29610}"
PIN=()
if [[ -n "${CPUSET:-}" ]]; then
    if command -v numactl >/dev/null 2>&1; then
        PIN=(numactl --physcpubind="$CPUSET" --membind="${NUMA_NODE:-1}")
    else
        PIN=(taskset -c "$CPUSET")
    fi
fi

exec "${PIN[@]}" python -u tests/test_low_latency.py \
    --mode intranode \
    --num-processes "$NUM_PROCESSES" \
    --num-tokens "${NUM_TOKENS:-128}" \
    --hidden "${HIDDEN:-7168}" \
    --num-topk "${NUM_TOPK:-2}" \
    --num-experts "${NUM_EXPERTS:-4}" \
    "$@"
