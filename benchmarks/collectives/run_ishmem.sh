#!/usr/bin/env bash
# Launch an iSHMEM (IBGDA) collective benchmark with the tuned environment.
#
#   PERF_SCRIPT=<script> benchmarks/collectives/run_ishmem.sh   # sweep + write perf.md (PERF_SCRIPT required; PERF_SIZES_KB, PERF_MD)
#   benchmarks/collectives/run_ishmem.sh <ranks> <script> [script args...]
#
# Prerequisites: /dev/nic_bar_bridge present (insmod nic_bar_bridge.ko), Intel MPI runtime under /opt/impi.
# Ranks are launched with torchrun; iSHMEM bootstraps its MPI runtime via a unique ID.
# Tunables (override from the environment): TWO_SHOT_WG, RING_WG, QPS_PER_PE.
set -euo pipefail

# No arguments: kernel time (PTI) with iSHMEM and without it, written to perf.md.
if [[ $# -eq 0 ]]; then
    sizes=${PERF_SIZES_KB:-1,4,16,64,256,1024,2048,4096,16384}
    md=${PERF_MD:-$(dirname "$0")/perf.md}
    test_script=${PERF_SCRIPT:?set PERF_SCRIPT to the benchmark script (no default)}
    {
        "$0" 8 "$test_script" --sizes-kb "$sizes" --pti-profile --profile-filter ishmem --port 29601
        "$0" 8 "$test_script" --sizes-kb "$sizes" --pti-profile --profile-filter deepsymm --port 29602
    } | tee /dev/stderr | awk '
        /kineto XPU/ { f = 1; next }
        f && $3 == "KiB" { t[$2, $1] = $4; if (!($2 in seen)) { seen[$2] = 1; order[++n] = $2 } }
        END {
            print "# All-reduce kernel time (PTI, us), 8 ranks: iSHMEM vs. deepsymm\n"
            print "| size (KiB) | ishmem one-shot | ishmem two-shot | deepsymm one-shot | deepsymm two-shot |"
            print "| ---: | ---: | ---: | ---: | ---: |"
            for (i = 1; i <= n; i++) { k = order[i]
                print "| " k " | " t[k, "ishmem_one_shot"] " | " t[k, "ishmem_two_shot"] " | " t[k, "deepsymm_one_shot"] " | " t[k, "deepsymm_two_shot"] " |" }
        }' >"$md"
    exit 0
fi

ranks=${1:?usage: run_ishmem.sh <ranks> <script> [args...]}
ISHMEM_BENCH_SCRIPT=${2:?usage: run_ishmem.sh <ranks> <script> [args...]}
shift 2
ISHMEM_BENCH_ARGS=("$@")
ISHMEM_BENCH_DIR=$(cd "$(dirname "$0")" && pwd)
ISHMEM_BENCH_REPO=$(cd "$ISHMEM_BENCH_DIR/../.." && pwd)
if [[ -f "$ISHMEM_BENCH_SCRIPT" ]]; then
    ISHMEM_BENCH_SCRIPT=$(realpath -- "$ISHMEM_BENCH_SCRIPT")
elif [[ "$ISHMEM_BENCH_SCRIPT" != /* ]]; then
    ISHMEM_BENCH_SCRIPT="$ISHMEM_BENCH_DIR/$ISHMEM_BENCH_SCRIPT"
fi

# env.sh consumes positional args, so source it with none.
set --
# shellcheck disable=SC1091
source /opt/gfx-deps/env.sh -- >/dev/null 2>&1
export PATH=/opt/impi/bin:$PATH LD_LIBRARY_PATH=/opt/impi/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1

export ISHMEM_IB_ENABLE_IBGDA=1 ISHMEM_ENABLE_GPU_IPC=0 ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=0
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 I_MPI_FABRICS=shm
export ISHMEM_IBGDA_DB_BATCH_SIZE=1 ISHMEM_IB_TRAFFIC_CLASS=96 ISHMEM_IBGDA_DIRECT_DOORBELL=1
# QPS_PER_PE must be >= the total number of work groups of any collective.
export ISHMEM_IBGDA_QPS_PER_PE=${QPS_PER_PE:-64}
export RING_ISHMEM_TWO_SHOT_ALLREDUCE_MAX_WG=${TWO_SHOT_WG:-14}
export RING_ISHMEM_ONE_SHOT_ALLREDUCE_MAX_WG=${TWO_SHOT_WG:-14}
export RING_ISHMEM_ALLGATHER_MAX_WG=${RING_WG:-32}
export RING_ISHMEM_REDUCE_SCATTER_MAX_WG=${RING_WG:-32}
# Make the public all_reduce_out_of_place API take the iSHMEM path between switches.
export TOPO_TRANSPORT_SAME_NUMA=${TOPO_TRANSPORT_SAME_NUMA:-nic} TOPO_TRANSPORT_SAME_NODE=${TOPO_TRANSPORT_SAME_NODE:-nic}
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-$(seq -s, 0 $((ranks - 1)))}

cd "$ISHMEM_BENCH_REPO"
exec "${TORCHRUN:-torchrun}" --standalone --nproc-per-node="$ranks" "$ISHMEM_BENCH_SCRIPT" "${ISHMEM_BENCH_ARGS[@]}"
