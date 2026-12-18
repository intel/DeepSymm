#!/usr/bin/env bash
# Tune one shared classic DeepEP XPU dispatch/combine Config.
#
# Each candidate is used unchanged by both dispatch and combine. This keeps the
# Xe-core count and PCIe send/receive buffer chunk sizes identical across the
# two stages and avoids channel-metadata remapping.
set -uo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR" || exit

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
        cat <<'EOF'
Usage: tests/tune_xpu_dispatch_combine_config.sh

Grid-search one shared classic DeepEP dispatch/combine Config, retest the
leading candidates, and recommend the best round-trip configuration.

Common environment overrides:
    PYTHON, NUM_RANKS, ZE_AFFINITY_MASK, TIMEOUT_SECONDS, BASE_PORT
    SMS_VALUES, SEND_VALUES, RECV_VALUES, TOP_K
    SWEEP_WARMUP, SWEEP_REPEAT, RETEST_WARMUP, RETEST_REPEAT
    NUM_TOKENS, HIDDEN, NUM_TOPK, NUM_EXPERTS, SEED, PCIE_BYTES, OUT_DIR

Example quick smoke sweep (still launches GPUs):
    SMS_VALUES="6 12" SEND_VALUES="16 32" RECV_VALUES="128 256" \
    SWEEP_REPEAT=2 RETEST_REPEAT=3 TOP_K=1 \
    tests/tune_xpu_dispatch_combine_config.sh
EOF
        exit 0
fi
if (( $# != 0 )); then
        echo "error: unexpected arguments; use --help" >&2
        exit 2
fi

PYTHON=${PYTHON:-python3}
NUM_RANKS=${NUM_RANKS:-4}
ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0,1,2,3}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-180}
BASE_PORT=${BASE_PORT:-32000}
SWEEP_WARMUP=${SWEEP_WARMUP:-3}
SWEEP_REPEAT=${SWEEP_REPEAT:-5}
RETEST_WARMUP=${RETEST_WARMUP:-5}
RETEST_REPEAT=${RETEST_REPEAT:-20}
TOP_K=${TOP_K:-5}

NUM_TOKENS=${NUM_TOKENS:-4096}
HIDDEN=${HIDDEN:-7168}
NUM_TOPK=${NUM_TOPK:-6}
NUM_EXPERTS=${NUM_EXPERTS:-384}
SEED=${SEED:-1234}
PCIE_BYTES=${PCIE_BYTES:-1000000000}

SMS_VALUES=${SMS_VALUES:-"4 6 8 10 12"}
SEND_VALUES=${SEND_VALUES:-"16 32 64 128 256"}
RECV_VALUES=${RECV_VALUES:-"32 64 128 256 512"}

RUN_ID=$(date +%Y%m%d-%H%M%S)
OUT_DIR=${OUT_DIR:-"build/legacy-config-autotune-${RUN_ID}"}
SWEEP_DIR="$OUT_DIR/sweep"
RETEST_DIR="$OUT_DIR/retest"
SWEEP_RESULTS="$SWEEP_DIR/results.tsv"
RETEST_RESULTS="$RETEST_DIR/results.tsv"
RECOMMENDATION="$OUT_DIR/recommended_config.txt"
mkdir -p "$SWEEP_DIR" "$RETEST_DIR"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: PYTHON is not executable or not on PATH: $PYTHON" >&2
    exit 2
fi
if (( NUM_EXPERTS % NUM_RANKS != 0 )); then
    echo "error: NUM_EXPERTS ($NUM_EXPERTS) must be divisible by NUM_RANKS ($NUM_RANKS)" >&2
    exit 2
fi
if (( BASE_PORT < 1024 || BASE_PORT + 1000 > 65535 )); then
    echo "error: BASE_PORT must be in [1024, 64535]" >&2
    exit 2
fi

# The experimental 8-warp path was removed; keep stale caller environments
# from affecting older builds when this script is reused there.
unset DEEPEP_DISPATCH_8W
export ZE_AFFINITY_MASK
export RenderCompressedBuffersEnabled=${RenderCompressedBuffersEnabled:-0}
export NEOReadDebugKeys=${NEOReadDebugKeys:-1}
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

HEADER=$'sms\tsend\trecv\tstatus\tmax_dispatch_avg_ms\tdispatch_GBps\tmax_combine_avg_ms\tcombine_GBps\tmax_roundtrip_avg_ms\troundtrip_GBps'
printf '%s\n' "$HEADER" > "$SWEEP_RESULTS"
printf '%s\n' "$HEADER" > "$RETEST_RESULTS"

# Fixed random routing gives 40,627 cross-rank token copies for the default
# workload. Derive payload bytes from the test log instead of hard-coding it.
STAGE_BYTES=""

next_free_port() {
    local port=$1
    while (( port <= 65535 )); do
        if "$PYTHON" - "$port" 2>/dev/null <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(('127.0.0.1', port))
PY
        then
            printf '%d\n' "$port"
            return 0
        fi
        port=$((port + 1))
    done
    echo "error: no free TCP port found" >&2
    return 1
}

run_candidate() {
    local sms=$1 send=$2 recv=$3 warmup=$4 repeat=$5 port=$6 log=$7 results=$8
    local rc dispatch_ms combine_ms roundtrip_ms dispatch_bw combine_bw roundtrip_bw

    timeout --signal=TERM --kill-after=10s "${TIMEOUT_SECONDS}s" \
        "$PYTHON" -m torch.distributed.run --standalone \
        --nproc-per-node "$NUM_RANKS" --master-port "$port" \
        tests/test_xpu_random_dispatch_combine_stress.py \
        --num-tokens "$NUM_TOKENS" --hidden "$HIDDEN" \
        --num-topk "$NUM_TOPK" --num-experts "$NUM_EXPERTS" \
        --num-sms "$sms" --send-tokens "$send" --recv-tokens "$recv" \
        --warmup "$warmup" --repeat "$repeat" \
        --dtype bfloat16 --mode perf --measure-mode stages \
        --pcie-bytes "$PCIE_BYTES" --seed "$SEED" --port "$port" \
        >"$log" 2>&1
    rc=$?

    if (( rc == 124 || rc == 137 )); then
        printf '%d\t%d\t%d\tTIMEOUT\t\t\t\t\t\t\n' "$sms" "$send" "$recv" >> "$results"
        echo "TIMEOUT"
        return
    fi
    if (( rc != 0 )); then
        printf '%d\t%d\t%d\tFAIL_%d\t\t\t\t\t\t\n' "$sms" "$send" "$recv" "$rc" >> "$results"
        echo "FAIL(rc=$rc)"
        return
    fi

    if [[ -z "$STAGE_BYTES" ]]; then
        STAGE_BYTES=$(sed -n 's/^\[matrix\]   total=[0-9][0-9]* tokens (\([0-9][0-9]*\) bytes.*/\1/p' "$log" | head -1)
    fi
    dispatch_ms=$(sed -n 's/.*dispatch: avg=\([0-9.]*\)ms.*/\1/p' "$log" | sort -nr | head -1)
    combine_ms=$(sed -n 's/.*combine: avg=\([0-9.]*\)ms.*/\1/p' "$log" | sort -nr | head -1)
    roundtrip_ms=$(sed -n 's/.*round_trip: avg=\([0-9.]*\)ms.*/\1/p' "$log" | sort -nr | head -1)
    if [[ -z "$STAGE_BYTES" || -z "$dispatch_ms" || -z "$combine_ms" || -z "$roundtrip_ms" ]]; then
        printf '%d\t%d\t%d\tNO_SUMMARY\t\t\t\t\t\t\n' "$sms" "$send" "$recv" >> "$results"
        echo "NO_SUMMARY"
        return
    fi

    dispatch_bw=$(awk -v b="$STAGE_BYTES" -v ms="$dispatch_ms" 'BEGIN {printf "%.3f", b/ms/1e6}')
    combine_bw=$(awk -v b="$STAGE_BYTES" -v ms="$combine_ms" 'BEGIN {printf "%.3f", b/ms/1e6}')
    roundtrip_bw=$(awk -v b="$((2 * STAGE_BYTES))" -v ms="$roundtrip_ms" 'BEGIN {printf "%.3f", b/ms/1e6}')
    printf '%d\t%d\t%d\tPASS\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$sms" "$send" "$recv" "$dispatch_ms" "$dispatch_bw" \
        "$combine_ms" "$combine_bw" "$roundtrip_ms" "$roundtrip_bw" >> "$results"
    echo "PASS dispatch=${dispatch_ms}ms combine=${combine_ms}ms"
}

valid_count=0
for sms in $SMS_VALUES; do
    for send in $SEND_VALUES; do
        for recv in $RECV_VALUES; do
            (( send < recv )) && valid_count=$((valid_count + 1))
        done
    done
done

printf 'Classic DeepEP matched-config sweep: %d candidates\n' "$valid_count"
printf 'Output: %s\n' "$OUT_DIR"
printf 'Ranks=%d GPUs=%s timeout=%ss sweep=%dx%d retest=%dx%d\n\n' \
    "$NUM_RANKS" "$ZE_AFFINITY_MASK" "$TIMEOUT_SECONDS" \
    "$SWEEP_WARMUP" "$SWEEP_REPEAT" "$RETEST_WARMUP" "$RETEST_REPEAT"

index=0
for sms in $SMS_VALUES; do
    for send in $SEND_VALUES; do
        for recv in $RECV_VALUES; do
            (( send >= recv )) && continue
            index=$((index + 1))
            port=$(next_free_port $((BASE_PORT + index))) || exit 1
            log="$SWEEP_DIR/sm${sms}_send${send}_recv${recv}.log"
            printf '[sweep %02d/%02d] sm=%d send=%d recv=%d ... ' \
                "$index" "$valid_count" "$sms" "$send" "$recv"
            run_candidate "$sms" "$send" "$recv" \
                "$SWEEP_WARMUP" "$SWEEP_REPEAT" "$port" "$log" "$SWEEP_RESULTS"
        done
    done
done

pass_count=$(awk -F '\t' '$4 == "PASS" {count++} END {print count+0}' "$SWEEP_RESULTS")
if (( pass_count == 0 )); then
    echo "error: no candidate completed successfully; inspect $SWEEP_DIR" >&2
    exit 1
fi

# Retest the top-K round-trip candidates.
declare -A finalists=()
while IFS=$'\t' read -r sms send recv _; do
    finalists["$sms $send $recv"]=1
done < <(awk -F '\t' '$4 == "PASS"' "$SWEEP_RESULTS" | sort -t $'\t' -k10,10nr | head -n "$TOP_K")

printf '\nRetesting %d round-trip finalists...\n' "${#finalists[@]}"
index=0
for cfg in "${!finalists[@]}"; do
    read -r sms send recv <<< "$cfg"
    index=$((index + 1))
    port=$(next_free_port $((BASE_PORT + 500 + index))) || exit 1
    log="$RETEST_DIR/sm${sms}_send${send}_recv${recv}.log"
    printf '[retest %02d/%02d] sm=%d send=%d recv=%d ... ' \
        "$index" "${#finalists[@]}" "$sms" "$send" "$recv"
    run_candidate "$sms" "$send" "$recv" \
        "$RETEST_WARMUP" "$RETEST_REPEAT" "$port" "$log" "$RETEST_RESULTS"
done

best_roundtrip=$(awk -F '\t' '$4 == "PASS"' "$RETEST_RESULTS" | sort -t $'\t' -k10,10nr | head -1)
if [[ -z "$best_roundtrip" ]]; then
    echo "error: no finalist completed successfully; inspect $RETEST_DIR" >&2
    exit 1
fi

IFS=$'\t' read -r sms send recv _ dispatch_ms dispatch_bw combine_ms combine_bw roundtrip_ms roundtrip_bw <<< "$best_roundtrip"

{
    echo "Classic DeepEP XPU autotuning recommendation"
    echo "Generated: $(date --iso-8601=seconds)"
    echo "Workload: ranks=$NUM_RANKS tokens=$NUM_TOKENS hidden=$HIDDEN topk=$NUM_TOPK experts=$NUM_EXPERTS dtype=bfloat16"
    echo
    echo "Shared Config: Config($sms, $send, $recv)"
    echo "  dispatch slowest-rank average: ${dispatch_ms} ms (${dispatch_bw} GB/s)"
    echo "  combine slowest-rank average: ${combine_ms} ms (${combine_bw} GB/s)"
    echo "  round-trip slowest-rank average: ${roundtrip_ms} ms (${roundtrip_bw} GB/s)"
    echo
    echo "Python:"
    echo "  config = deep_ep.Config($sms, $send, $recv)"
    echo "  buffer.dispatch(..., config=config)"
    echo "  buffer.combine(..., config=config)"
    echo
    echo "Sweep results: $SWEEP_RESULTS"
    echo "Retest results: $RETEST_RESULTS"
} | tee "$RECOMMENDATION"

printf '\nRecommendation saved to %s\n' "$RECOMMENDATION"
