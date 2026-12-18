#!/usr/bin/env bash
set -euo pipefail

# Directory containing this script, resolved before any `cd`. model_config.yaml
# lives next to run.sh and is the single source of truth for test cases.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-$SCRIPT_DIR/model_config.yaml}"
MODEL_CONFIG_PRINTER="$SCRIPT_DIR/tools/print_model_config.py"

# Repo root is two levels above benchmarks/ep/.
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

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# Optional filters:
#   NRANKS      only run cases with this rank count (e.g. NRANKS=4)
#   WORKLOAD    only run cases whose workload contains this substring
#   FORMATS     only run these dispatch formats (space-separated: mxfp8 mxfp4)
#   TOKENS      override the tokens-per-rank list (space-separated)
#   SKIP_CHECK  1 (default) skips the correctness checks of test_ep.py;
#               set 0 to run them as well
#   CASE_TIMEOUT  per-launch timeout in seconds (default 900)
#   EXTRA_ARGS  appended to every test_ep.py command
#   ZE_AFFINITY_MASK  select the XPUs, e.g. ZE_AFFINITY_MASK=0,1,2,3
NRANKS="${NRANKS:-}"
WORKLOAD="${WORKLOAD:-}"
FORMATS="${FORMATS:-}"
TOKENS="${TOKENS:-}"
SKIP_CHECK="${SKIP_CHECK:-1}"
CASE_TIMEOUT="${CASE_TIMEOUT:-900}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# The report is written (overwritten) next to run.sh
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
    echo "# EP Benchmark Report"
    echo
    echo "## Run $RUN_ID"
    echo
    echo "- start_time: $(date '+%F %T')"
    echo "- repo_root: $REPO_ROOT"
    echo "- nranks_filter: ${NRANKS:-all}"
    echo "- workload_filter: ${WORKLOAD:-all}"
    echo "- ze_affinity_mask: ${ZE_AFFINITY_MASK:-unset}"
    echo "- skip_check: $SKIP_CHECK"
    echo "- log_dir: $RUN_LOG_DIR"
    echo
    echo "Kernel times in us and bus BW in GB/s (total scale-up bytes / total kernel time of all ranks); times are the mean over ranks (PTI/kineto); combine is the BF16 expanded combine (the only combine layout test_ep.py supports)."
} > "$PERF_MD_PATH"

# start_table <title>: one table per model
start_table() {
    {
        echo
        echo "### $1"
        echo
        echo "| dispatch | tokens | status | dispatch_us | dispatch_busbw | expanded_dispatch_us | expanded_dispatch_busbw | expanded_combine_us | expanded_combine_busbw | log |"
        echo "|---|---:|---|---:|---:|---:|---:|---:|---:|---|"
    } >> "$PERF_MD_PATH"
}

format_cmd() {
    local out="" arg
    for arg in "$@"; do
        [[ -n "$out" ]] && out+=" "
        out+="$(printf '%q' "$arg")"
    done
    echo "$out"
}

# mean_us <log> <regex>: mean of the "<x> us," values on the lines matching <regex>
mean_us() {
    awk -v pat="$2" '
        $0 ~ pat && match($0, /[0-9.]+ us,/) {
            sum += substr($0, RSTART, RLENGTH - 4); cnt++
        }
        END { if (cnt) printf "%.1f", sum / cnt; else printf "NA" }
    ' "$1"
}

# busbw <log> <regex>: bus BW in GB/s, total "<bytes> bytes" over total "<t> us," of the ranks on the lines matching <regex>
busbw() {
    awk -v pat="$2" '
        $0 ~ pat && match($0, /[0-9.]+ us, [0-9]+ bytes/) {
            split(substr($0, RSTART, RLENGTH), f, " ")
            us += f[1]; bytes += f[3]
        }
        END { if (us > 0) printf "%.1f", bytes / us / 1e3; else printf "NA" }
    ' "$1"
}

# run_case <title> <report_prefix> <cmd...>
# Runs one launch with a per-case MASTER_PORT / timeout and appends one row to perf.md.
run_case() {
    local title="$1" prefix="$2"
    shift 2
    local idx=$((TOTAL_CASES + 1))
    local case_log="$RUN_LOG_DIR/case_${idx}.log"
    local rc=0 status="PASS"

    echo
    echo "================================================================"
    echo "[CASE] $title"
    echo "[CMD ] $(format_cmd "$@")"
    echo "================================================================"

    TOTAL_CASES=$((TOTAL_CASES + 1))
    # Unique port per case so back-to-back runs don't hit TIME_WAIT sockets.
    export MASTER_PORT=$((29600 + TOTAL_CASES))
    timeout -k 10 "$CASE_TIMEOUT" "$@" < /dev/null > "$case_log" 2>&1 || rc=$?
    grep -E "^ +[*@+-] EP:|Error" "$case_log" || true
    if [[ "$rc" -eq 0 ]]; then
        PASSED_CASES=$((PASSED_CASES + 1))
    else
        status="FAIL"
        [[ "$rc" -eq 124 || "$rc" -eq 137 ]] && status="TIMEOUT"
        FAILED_CASES=$((FAILED_CASES + 1))
        FAILED_LIST+="- $title ($status)\n"
        sleep 1
    fi
    echo "[$status] $title"

    local cols="" pat
    for pat in '[*] EP:.*\| dispatch:' '- EP:.*expanded dispatch:' '[+] EP:.*reduced combine:'; do
        cols+=" $(mean_us "$case_log" "$pat") | $(busbw "$case_log" "$pat") |"
    done
    echo "| $prefix | $status |$cols $case_log |" >> "$PERF_MD_PATH"
}

echo "Running ep benchmarks..."
while IFS=$'\t' read -r -u 3 workload nranks script hidden topk num_experts tokens formats extra_args note; do
    [[ -n "$NRANKS" && "$nranks" != "$NRANKS" ]] && continue
    [[ -n "$WORKLOAD" && "$workload" != *"$WORKLOAD"* ]] && continue

    extra_args_arr=()
    if [[ "$extra_args" != "-" ]]; then
        IFS=' ' read -r -a extra_args_arr <<< "$extra_args"
    fi
    read -r -a tokens_arr <<< "${TOKENS:-$tokens}"
    read -r -a formats_arr <<< "${FORMATS:-$formats}"
    extra_cli=()
    [[ -n "$EXTRA_ARGS" ]] && read -r -a extra_cli <<< "$EXTRA_ARGS"
    skip_check=()
    [[ "$SKIP_CHECK" == "1" ]] && skip_check=(--skip-check)
    # One table per (model, ranks)
    table_key="${workload}|${nranks}"
    if [[ "$table_key" != "${LAST_TABLE_KEY:-}" ]]; then
        start_table "${workload} EP${nranks} (hidden=${hidden} experts=${num_experts} topk=${topk})"
        LAST_TABLE_KEY="$table_key"
    fi

    for fmt in "${formats_arr[@]}"; do
        # Both quantized formats use the FP8 dispatch mode of test_ep.py; mxfp4 swaps the quantization
        case "$fmt" in
            mxfp8) fmt_args=(--fp8-dispatch-only) ;;
            mxfp4) fmt_args=(--fp8-dispatch-only --mxfp4-dispatch) ;;
            *) echo "Unknown format: $fmt (valid: mxfp8 mxfp4)" >&2; exit 1 ;;
        esac
        for t in "${tokens_arr[@]}"; do
            title="${workload} | EP${nranks} | hidden=${hidden} experts=${num_experts} topk=${topk} | ${fmt} | tokens=${t}"
            [[ "$note" != "-" ]] && title="${title} (${note})"
            run_case "$title" "${fmt} | ${t}" \
                python -u "$script" --num-processes "$nranks" --hidden "$hidden" \
                --num-topk "$topk" --num-experts "$num_experts" --num-tokens "$t" \
                --test-first-only --ignore-local-traffic --allow-hybrid-mode 0 --defer-epilogue 0 \
                "${fmt_args[@]}" "${skip_check[@]}" "${extra_cli[@]}" "${extra_args_arr[@]}"
        done
    done
done 3< <(python3 "$MODEL_CONFIG_PRINTER" "$MODEL_CONFIG_PATH" ep)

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
echo "[USAGE] bash benchmarks/ep/run.sh                                  # all cases"
echo "        NRANKS=4 FORMATS=mxfp4 bash benchmarks/ep/run.sh           # 4-rank FP4 only"
echo "        WORKLOAD=GLM-5.3 TOKENS='1 256' bash benchmarks/ep/run.sh  # one workload, two token counts"
echo "Report written to: $PERF_MD_PATH"
(( FAILED_CASES == 0 ))
