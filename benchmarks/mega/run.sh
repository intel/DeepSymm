#!/usr/bin/env bash
set -euo pipefail

# Directory containing this script, resolved before any `cd`. model_config.yaml
# lives next to run.sh and is the single source of truth for test cases.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-$SCRIPT_DIR/model_config.yaml}"
MODEL_CONFIG_PRINTER="$SCRIPT_DIR/tools/print_model_config.py"

# Repo root is two levels above benchmarks/mega/.
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -f "$MODEL_CONFIG_PATH" ]]; then
    echo "model_config.yaml not found at: $MODEL_CONFIG_PATH" >&2
    echo "Set MODEL_CONFIG_PATH to override its location." >&2
    exit 1
fi

if ! python3 -c "import yaml" >/dev/null 2>&1; then
    echo "PyYAML is required to parse $MODEL_CONFIG_PATH (pip install pyyaml)" >&2
    exit 1
fi

TORCHRUN="${TORCHRUN:-torchrun}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# Optional filters:
#   NRANKS      only run cases with this rank count (e.g. NRANKS=4)
#   WORKLOAD    only run cases whose workload contains this substring
#   MMA_TYPES   only run these mma types (space-separated: fp8xfp4 fp4xfp4)
#   TOKENS      override the tokens-per-rank list (space-separated)
#   WARMUP / ITERS  warmup and timed iterations (default 10 / 50)
#   CASE_TIMEOUT  per-launch timeout in seconds (default 900)
#   EXTRA_ARGS  appended to every tests/mega/test_mega_moe.py command
#   TORCHRUN    torchrun executable (default: torchrun)
#   ZE_AFFINITY_MASK  select the XPUs, e.g. ZE_AFFINITY_MASK=0,1,2,3 (symmetric
#               memory needs all GPUs visible on some hosts; prefer leaving it unset)
NRANKS="${NRANKS:-}"
WORKLOAD="${WORKLOAD:-}"
MMA_TYPES="${MMA_TYPES:-}"
TOKENS="${TOKENS:-}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-50}"
CASE_TIMEOUT="${CASE_TIMEOUT:-900}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

PERF_MD_PATH="${PERF_MD_PATH:-$SCRIPT_DIR/perf.md}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_LOG_DIR="$LOG_ROOT/$RUN_ID"
mkdir -p "$RUN_LOG_DIR"

TOTAL_CASES=0
PASSED_CASES=0
FAILED_CASES=0
FAILED_LIST=""

{
    echo "# Mega MoE Benchmark Report"
    echo
    echo "## Run $RUN_ID"
    echo
    echo "- start_time: $(date '+%F %T')"
    echo "- repo_root: $REPO_ROOT"
    echo "- nranks_filter: ${NRANKS:-all}"
    echo "- workload_filter: ${WORKLOAD:-all}"
    echo "- warmup/iters: $WARMUP/$ITERS"
    echo "- ze_affinity_mask: ${ZE_AFFINITY_MASK:-unset}"
    echo "- log_dir: $RUN_LOG_DIR"
    echo
    echo "Times of one *_mega_moe call (dispatch + L1 + SiLU + L2 + combine) in us, mean over ranks of the wall time over the timed iterations (tests/mega/test_mega_moe.py --skip-check). Each stage is timed standalone, so the stage sum can differ from e2e."
} > "$PERF_MD_PATH"

RESULTS_TSV="$RUN_LOG_DIR/results.tsv"
: > "$RESULTS_TSV"

format_cmd() {
    local out="" arg
    for arg in "$@"; do
        [[ -n "$out" ]] && out+=" "
        out+="$(printf '%q' "$arg")"
    done
    echo "$out"
}

# run_case <title> <mma_type> <tokens> <cmd...>
run_case() {
    local title="$1" mma="$2" tokens="$3"
    shift 3
    local idx=$((TOTAL_CASES + 1))
    local case_log="$RUN_LOG_DIR/case_${idx}.log"
    local line rc=0 status="PASS"

    echo
    echo "================================================================"
    echo "[CASE] $title"
    echo "[CMD ] $(format_cmd "$@")"
    echo "================================================================"

    TOTAL_CASES=$((TOTAL_CASES + 1))
    # Unique port per case so back-to-back runs don't hit TIME_WAIT sockets.
    export MASTER_PORT=$((29700 + TOTAL_CASES))
    timeout -k 10 "$CASE_TIMEOUT" "$@" < /dev/null > "$case_log" 2>&1 || rc=$?
    line="$(grep -E "^\[MEGA\]" "$case_log" | tail -n 1 || true)"
    [[ -n "$line" ]] && echo "$line"
    if [[ "$rc" -eq 0 && -n "$line" && "$line" == *"finite=True"* ]]; then
        PASSED_CASES=$((PASSED_CASES + 1))
    else
        status="FAIL"
        [[ "$rc" -eq 124 || "$rc" -eq 137 ]] && status="TIMEOUT"
        FAILED_CASES=$((FAILED_CASES + 1))
        FAILED_LIST+="- $title ($status, rc=$rc)\n"
        sleep 1
    fi
    echo "[$status] $title"

    local fields="-"
    [[ -n "$line" ]] && fields="${line#*| }"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$CUR_WORKLOAD" "$CUR_NRANKS" "$CUR_HIDDEN" \
        "$CUR_INTERMEDIATE" "$CUR_EXPERTS" "$CUR_TOPK" "$mma" "$tokens" "$status" "$fields" "$case_log" >> "$RESULTS_TSV"
}

echo "Running mega moe benchmarks..."
while IFS=$'\t' read -r -u 3 workload nranks script hidden intermediate topk num_experts tokens mma_types extra_args note; do
    [[ -n "$NRANKS" && "$nranks" != "$NRANKS" ]] && continue
    [[ -n "$WORKLOAD" && "$workload" != *"$WORKLOAD"* ]] && continue

    extra_args_arr=()
    if [[ "$extra_args" != "-" ]]; then
        IFS=' ' read -r -a extra_args_arr <<< "$extra_args"
    fi
    read -r -a tokens_arr <<< "${TOKENS:-$tokens}"
    read -r -a mma_arr <<< "${MMA_TYPES:-$mma_types}"
    extra_cli=()
    [[ -n "$EXTRA_ARGS" ]] && read -r -a extra_cli <<< "$EXTRA_ARGS"

    CUR_WORKLOAD="$workload" CUR_NRANKS="$nranks" CUR_HIDDEN="$hidden" CUR_INTERMEDIATE="$intermediate"
    CUR_EXPERTS="$num_experts" CUR_TOPK="$topk"

    for mma in "${mma_arr[@]}"; do
        case "$mma" in
            fp8xfp4 | fp4xfp4) ;;
            *) echo "Unknown mma type: $mma (valid: fp8xfp4 fp4xfp4)" >&2; exit 1 ;;
        esac
        for t in "${tokens_arr[@]}"; do
            title="${workload} | EP${nranks} | hidden=${hidden} intermediate=${intermediate} experts=${num_experts} topk=${topk} | ${mma} | tokens=${t}"
            [[ "$note" != "-" ]] && title="${title} (${note})"
            run_case "$title" "$mma" "$t" \
                "$TORCHRUN" --nproc-per-node "$nranks" "$script" --mma-type "$mma" --skip-check \
                --tokens "$t" --hidden "$hidden" --intermediate "$intermediate" \
                --topk "$topk" --experts "$num_experts" --warmup "$WARMUP" --iters "$ITERS" \
                "${extra_cli[@]}" "${extra_args_arr[@]}"
        done
    done
done 3< <(python3 "$MODEL_CONFIG_PRINTER" "$MODEL_CONFIG_PATH" mega)

python3 "$SCRIPT_DIR/tools/make_report.py" "$RESULTS_TSV" >> "$PERF_MD_PATH"

PASS_RATE="0.00"
if (( TOTAL_CASES > 0 )); then
    PASS_RATE="$(awk -v p="$PASSED_CASES" -v t="$TOTAL_CASES" 'BEGIN { printf "%.2f", (p * 100.0) / t }')"
fi

{
    echo
    echo "### Summary"
    echo
    echo "- end_time: $(date '+%F %T')"
    echo "- total_runs: $TOTAL_CASES"
    echo "- passed_runs: $PASSED_CASES"
    echo "- failed_runs: $FAILED_CASES"
    echo "- pass_rate_percent: $PASS_RATE"
    if (( FAILED_CASES > 0 )); then
        echo
        echo "### Failed Cases"
        echo
        printf "%b" "$FAILED_LIST"
    fi
} >> "$PERF_MD_PATH"

echo
echo "Summary: total_runs=$TOTAL_CASES failed_runs=$FAILED_CASES"
echo "[USAGE] bash benchmarks/mega/run.sh                                         # all cases"
echo "        NRANKS=4 MMA_TYPES=fp4xfp4 bash benchmarks/mega/run.sh              # 4-rank FP4 only"
echo "        WORKLOAD=GLM-5.3 TOKENS='1 16' bash benchmarks/mega/run.sh          # one workload, two token counts"
echo "Report written to: $PERF_MD_PATH"
(( FAILED_CASES == 0 ))
