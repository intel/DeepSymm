#!/usr/bin/env bash
set -euo pipefail

# Directory containing this script, resolved before any `cd`. model_config.yaml
# lives next to run.sh and is the single source of truth for test cases.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_CONFIG_PATH="${MODEL_CONFIG_PATH:-$SCRIPT_DIR/model_config.yaml}"
MODEL_CONFIG_PRINTER="$SCRIPT_DIR/tools/print_model_config.py"

# Repo root is two levels above benchmarks/tp/.
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [[ ! -f "$MODEL_CONFIG_PATH" ]]; then
    echo "model_config.yaml not found at: $MODEL_CONFIG_PATH" >&2
    echo "Set MODEL_CONFIG_PATH to override its location." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 is required to parse $MODEL_CONFIG_PATH" >&2
    exit 1
fi

if ! python3 -c "import yaml" >/dev/null 2>&1; then
    echo "PyYAML is required to parse $MODEL_CONFIG_PATH (pip install pyyaml)" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"


TORCHRUN="${TORCHRUN:-torchrun}"

# Optional: select which test suite to run
# MODE can be: "all" (default), "async_tp", or "moe_tp"
MODE="${MODE:-all}"

# Per-case timeout in seconds; timed-out cases are killed and skipped.
CASE_TIMEOUT="${CASE_TIMEOUT:-600}"

# Ring policy:
#   RING_POLICY can be "default" (default: run ring=default only for both
#   async_tp and moe_tp, including TP8) or "all" (also run push+pull for moe_tp).

if [[ ! "$MODE" =~ ^(all|async_tp|moe_tp)$ ]]; then
    echo "Invalid MODE: $MODE"
    echo "Valid options: all, async_tp, moe_tp"
    exit 1
fi

RING_POLICY="${RING_POLICY:-default}"
if [[ ! "$RING_POLICY" =~ ^(default|all)$ ]]; then
    echo "Invalid RING_POLICY: $RING_POLICY"
    echo "Valid options: default, all"
    exit 1
fi

TOTAL_CASES=0
FAILED_CASES=0
RING_DEFAULT_CASES=0
RING_PUSH_CASES=0
RING_PULL_CASES=0
PASSED_CASES=0

PERF_MD_PATH="${PERF_MD_PATH:-$SCRIPT_DIR/perf.md}"
LOG_ROOT="${LOG_ROOT:-$SCRIPT_DIR/logs}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_LOG_DIR="$LOG_ROOT/$RUN_ID"
mkdir -p "$RUN_LOG_DIR"

FAILED_LIST=""
REPORT_GROUP=""

if [[ ! -f "$PERF_MD_PATH" ]]; then
    touch "$PERF_MD_PATH"
fi

{
    echo
    echo "## Run $RUN_ID (MODE=$MODE, RING_POLICY=$RING_POLICY)"
    echo
    echo "- start_time: $(date '+%F %T')"
    echo "- repo_root: $REPO_ROOT"
    echo "- launch: $TORCHRUN --standalone"
    echo "- mode: $MODE"
    echo "- ring_policy: $RING_POLICY (default=ring=default only for async_tp and moe_tp including TP8)"
    echo "- log_dir: $RUN_LOG_DIR"
} >> "$PERF_MD_PATH"

escape_md() {
    local s="$1"
    s="${s//|/\\|}"
    echo "$s"
}

format_cmd() {
    local out=""
    local arg
    for arg in "$@"; do
        if [[ -n "$out" ]]; then
            out+=" "
        fi
        out+="$(printf '%q' "$arg")"
    done
    echo "$out"
}

extract_avg_ms() {
    local file="$1"
    local line_pattern="$2"
    local value_pattern="$3"
    awk -v line_pattern="$line_pattern" -v value_pattern="$value_pattern" '
        $0 ~ line_pattern {
            if (match($0, value_pattern)) {
                val = substr($0, RSTART, RLENGTH)
                gsub(/[^0-9.]/, "", val)
                if (val != "") {
                    sum += val
                    cnt += 1
                }
            }
        }
        END {
            if (cnt > 0) {
                printf "%.6f", sum / cnt
            } else {
                printf "NA"
            }
        }
    ' "$file"
}

extract_section_avg_ms() {
    local file="$1"
    local section_text="$2"
    extract_section_metric_ms "$file" "$section_text" "SymmBuffer"
}

extract_section_metric_ms() {
    local file="$1"
    local section_text="$2"
    local metric_label="$3"
    awk -v section_text="$section_text" -v metric_label="$metric_label" '
        index($0, section_text) > 0 {
            in_section = 1
            next
        }
        in_section && /^=+$/ {
            in_section = 0
        }
        in_section && index($0, metric_label ":") > 0 && /avg= ?[0-9.]+/ {
            if (match($0, /avg= ?[0-9.]+/)) {
                val = substr($0, RSTART, RLENGTH)
                gsub(/[^0-9.]/, "", val)
                if (val != "") {
                    sum += val
                    cnt += 1
                }
            }
            in_section = 0
        }
        END {
            if (cnt > 0) {
                printf "%.6f", sum / cnt
            } else {
                printf "NA"
            }
        }
    ' "$file"
}

extract_section_tensor_info() {
    local file="$1"
    local section_text="$2"
    awk -v section_text="$section_text" '
        index($0, section_text) > 0 {
            in_section = 1
            next
        }
        in_section && /^=+$/ {
            in_section = 0
        }
        in_section && /dtype=/ && /element_size=/ {
            line = $0
            sub(/^[[:space:]]+/, "", line)
            if (out != "") {
                out = out "; " line
            } else {
                out = line
            }
        }
        END {
            if (out != "") {
                print out
            } else {
                print "NA"
            }
        }
    ' "$file"
}

extract_labeled_avg_ms() {
    local file="$1"
    local label_pattern="$2"
    awk -v label_pattern="$label_pattern" '
        $0 ~ label_pattern && match($0, /average time = [0-9.]+/) {
            val = substr($0, RSTART, RLENGTH)
            gsub(/[^0-9.]/, "", val)
            if (val != "") {
                sum += val
                cnt += 1
            }
        }
        END {
            if (cnt > 0) {
                printf "%.6f", sum / cnt
            } else {
                printf "NA"
            }
        }
    ' "$file"
}

emit_moe_perf_row() {
    local idx="$1"
    local title="$2"
    local status="$3"
    local rc="$4"
    local duration_s="$5"
    local allgather_tensor_info="$6"
    local allgather_avg="$7"
    local allgather_fallback_avg="$8"
    local allgather_collective_avg="$9"
    local allgather_ring_avg="${10}"
    local unpermute_tensor_info="${11}"
    local unpermute_avg="${12}"
    local unpermute_fallback_avg="${13}"
    local reduce_scatter_collective_avg="${14}"
    local reduce_scatter_ring_avg="${15}"
    local case_log="${16}"
    local cmd_str="${17}"

    if [[ "$allgather_avg" == "NA" && "$allgather_fallback_avg" == "NA" && "$allgather_collective_avg" == "NA" && "$allgather_ring_avg" == "NA" && "$unpermute_avg" == "NA" && "$unpermute_fallback_avg" == "NA" && "$reduce_scatter_collective_avg" == "NA" && "$reduce_scatter_ring_avg" == "NA" ]]; then
        return
    fi

    echo "| $idx | $(escape_md "$title") | $status | $rc | $duration_s | $(escape_md "$allgather_tensor_info") | $allgather_avg | $allgather_fallback_avg | $allgather_collective_avg | $allgather_ring_avg | $(escape_md "$unpermute_tensor_info") | $unpermute_avg | $unpermute_fallback_avg | $reduce_scatter_collective_avg | $reduce_scatter_ring_avg | $(escape_md "$case_log") | $(escape_md "$cmd_str") |"
}

run_case() {
    local title="$1"
    local config="$2"
    shift 2
    local idx=$((TOTAL_CASES + 1))
    local case_log="$RUN_LOG_DIR/case_${idx}.log"
    local start_ts
    local end_ts
    local duration_s
    local rc=0
    local status="PASS"
    local fallback_avg="NA"
    local allgather_permute_avg="NA"
    local unpermute_rs_avg="NA"
    local fallback_allgather_permute_avg="NA"
    local fallback_unpermute_rs_avg="NA"
    local collective_allgather_avg="NA"
    local collective_reduce_scatter_avg="NA"
    local ring_allgather_avg="NA"
    local ring_reduce_scatter_avg="NA"
    local extra_allgather_permute_avg="NA"
    local extra_fallback_allgather_permute_avg="NA"
    local extra_collective_allgather_avg="NA"
    local extra_ring_allgather_avg="NA"
    local extra_unpermute_rs_avg="NA"
    local extra_fallback_unpermute_rs_avg="NA"
    local extra_collective_reduce_scatter_avg="NA"
    local extra_ring_reduce_scatter_avg="NA"
    local allgather_tensor_info="NA"
    local unpermute_tensor_info="NA"
    local extra_allgather_tensor_info="NA"
    local extra_unpermute_tensor_info="NA"
    local allgather_section="[Allgather + Permute Fusion]"
    local unpermute_section="[Unpermute + Reduce-Scatter Fusion]"
    local extra_allgather_section="[Allgather + Permute Fusion — FP8 dispatch, no scale]"
    local extra_unpermute_section="[Unpermute + Reduce-Scatter — BF16 combine after FP8 dispatch]"
    local symm_avg="NA"
    local cmd_str
    cmd_str="$(format_cmd "$@")"
    echo
    echo "================================================================"
    echo "[CASE] $title"
    echo "[CFG ] $config"
    echo "[CMD ] $cmd_str"
    echo "================================================================"

    if [[ "$title" == *"ring=push"* ]]; then
        RING_PUSH_CASES=$((RING_PUSH_CASES + 1))
    elif [[ "$title" == *"ring=pull"* ]]; then
        RING_PULL_CASES=$((RING_PULL_CASES + 1))
    elif [[ "$title" == *"ring=default"* ]]; then
        RING_DEFAULT_CASES=$((RING_DEFAULT_CASES + 1))
    fi

    start_ts="$(date +%s)"
    TOTAL_CASES=$((TOTAL_CASES + 1))
    if timeout -k 10 "$CASE_TIMEOUT" "$@" < /dev/null 2>&1 | tee "$case_log"; then
        rc=0
        status="PASS"
        PASSED_CASES=$((PASSED_CASES + 1))
        echo "[PASS] $title"
    else
        rc=$?
        status="FAIL"
        FAILED_CASES=$((FAILED_CASES + 1))
        if [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
            status="TIMEOUT"
            echo "[TIMEOUT] $title (>${CASE_TIMEOUT}s), skipping"
        fi
        echo "[FAIL] $title (exit_code=$rc)"
        echo "[NEXT] sleep 1s then continue..."
        FAILED_LIST+="- $title (exit_code=$rc)\n"
        sleep 1
    fi

    end_ts="$(date +%s)"
    duration_s=$((end_ts - start_ts))

    fallback_avg="$(extract_avg_ms "$case_log" "Fallback time in rank" "average time = [0-9.]+")"
    allgather_permute_avg="$(extract_section_avg_ms "$case_log" "$allgather_section")"
    if [[ "$allgather_permute_avg" == "NA" ]]; then
        allgather_section="[Allgather + Permute with Scale Fusion]"
        allgather_permute_avg="$(extract_section_avg_ms "$case_log" "$allgather_section")"
    fi
    unpermute_rs_avg="$(extract_section_avg_ms "$case_log" "$unpermute_section")"
    if [[ "$unpermute_rs_avg" == "NA" ]]; then
        unpermute_section="[Unpermute + Reduce-Scatter Fusion (with Scale)]"
        unpermute_rs_avg="$(extract_section_avg_ms "$case_log" "$unpermute_section")"
    fi
    fallback_allgather_permute_avg="$(extract_section_metric_ms "$case_log" "$allgather_section" "Fallback")"
    fallback_unpermute_rs_avg="$(extract_section_metric_ms "$case_log" "$unpermute_section" "Fallback")"
    collective_allgather_avg="$(extract_section_metric_ms "$case_log" "$allgather_section" "Collective")"
    collective_reduce_scatter_avg="$(extract_section_metric_ms "$case_log" "$unpermute_section" "Collective")"
    ring_allgather_avg="$(extract_section_metric_ms "$case_log" "$allgather_section" "Ring")"
    ring_reduce_scatter_avg="$(extract_section_metric_ms "$case_log" "$unpermute_section" "Ring")"
    allgather_tensor_info="$(extract_section_tensor_info "$case_log" "$allgather_section")"
    unpermute_tensor_info="$(extract_section_tensor_info "$case_log" "$unpermute_section")"
    extra_allgather_permute_avg="$(extract_section_metric_ms "$case_log" "$extra_allgather_section" "SymmBuffer")"
    extra_fallback_allgather_permute_avg="$(extract_section_metric_ms "$case_log" "$extra_allgather_section" "Fallback")"
    extra_collective_allgather_avg="$(extract_section_metric_ms "$case_log" "$extra_allgather_section" "Collective")"
    extra_unpermute_rs_avg="$(extract_section_metric_ms "$case_log" "$extra_unpermute_section" "SymmBuffer")"
    extra_fallback_unpermute_rs_avg="$(extract_section_metric_ms "$case_log" "$extra_unpermute_section" "Fallback")"
    extra_collective_reduce_scatter_avg="$(extract_section_metric_ms "$case_log" "$extra_unpermute_section" "Collective")"
    extra_ring_allgather_avg="$(extract_section_metric_ms "$case_log" "$extra_allgather_section" "Ring")"
    extra_ring_reduce_scatter_avg="$(extract_section_metric_ms "$case_log" "$extra_unpermute_section" "Ring")"
    extra_allgather_tensor_info="$(extract_section_tensor_info "$case_log" "$extra_allgather_section")"
    extra_unpermute_tensor_info="$(extract_section_tensor_info "$case_log" "$extra_unpermute_section")"
    symm_avg="$(extract_avg_ms "$case_log" "Symm ops time in rank|SymmBuffer:[[:space:]]+avg=" "avg= ?[0-9.]+|average time = [0-9.]+")"

    if [[ "$REPORT_GROUP" == "moe_tp" ]]; then
        echo "[STAT] duration_s=$duration_s fallback_avg_ms=$fallback_avg primary_allgather_permute=($allgather_permute_avg,$fallback_allgather_permute_avg,$collective_allgather_avg,$ring_allgather_avg) primary_unpermute_reduce_scatter=($unpermute_rs_avg,$fallback_unpermute_rs_avg,$collective_reduce_scatter_avg,$ring_reduce_scatter_avg) extra_allgather_permute=($extra_allgather_permute_avg,$extra_fallback_allgather_permute_avg,$extra_collective_allgather_avg,$extra_ring_allgather_avg) extra_unpermute_reduce_scatter=($extra_unpermute_rs_avg,$extra_fallback_unpermute_rs_avg,$extra_collective_reduce_scatter_avg,$extra_ring_reduce_scatter_avg) symm_avg_ms=$symm_avg"
    else
        echo "[STAT] duration_s=$duration_s fallback_avg_ms=$fallback_avg symm_avg_ms=$symm_avg"
    fi

    if [[ "$REPORT_GROUP" == "moe_tp" ]]; then
        {
            emit_moe_perf_row "$idx" "$title" "$status" "$rc" "$duration_s" \
                "$allgather_tensor_info" "$allgather_permute_avg" "$fallback_allgather_permute_avg" "$collective_allgather_avg" "$ring_allgather_avg" \
                "$unpermute_tensor_info" "$unpermute_rs_avg" "$fallback_unpermute_rs_avg" "$collective_reduce_scatter_avg" "$ring_reduce_scatter_avg" \
                "$case_log" "$cmd_str"
            if [[ "$extra_allgather_tensor_info" != "$allgather_tensor_info" || "$extra_unpermute_tensor_info" != "$unpermute_tensor_info" ]]; then
                # The extra row comes from the in-UT sub-benchmark
                # "FP8 dispatch (no scale) + BF16 combine" that
                # test_symm_buffer_fusion_perf.py always runs by internally
                # casting the hidden tensor to torch.float8_e4m3fn — it is NOT
                # driven by SYMM_DTYPE on the command line. Annotate the title
                # and command so the row is self-explanatory in perf.md.
                local extra_title="${title} [in-UT sub-bench: fp8_dispatch+bf16_combine]"
                local extra_cmd_str="${cmd_str} # in-UT sub-bench: hidden cast to float8_e4m3fn (not via SYMM_DTYPE)"
                emit_moe_perf_row "$idx" "$extra_title" "$status" "$rc" "$duration_s" \
                    "$extra_allgather_tensor_info" "$extra_allgather_permute_avg" "$extra_fallback_allgather_permute_avg" "$extra_collective_allgather_avg" "$extra_ring_allgather_avg" \
                    "$extra_unpermute_tensor_info" "$extra_unpermute_rs_avg" "$extra_fallback_unpermute_rs_avg" "$extra_collective_reduce_scatter_avg" "$extra_ring_reduce_scatter_avg" \
                    "$case_log" "$extra_cmd_str"
            fi
        } >> "$PERF_MD_PATH"
    else
        {
            echo "| $idx | $(escape_md "$title") | $status | $rc | $duration_s | $fallback_avg | $symm_avg | $(escape_md "$case_log") | $(escape_md "$cmd_str") |"
        } >> "$PERF_MD_PATH"
    fi
}

run_case_default_ring() {
    local title="$1"
    local base_config="$2"
    shift 2

    run_case "$title | ring=default" "$base_config | ring=default" env \
        -u FUSION_RING_DISPATCH \
        -u FUSION_RING_COMBINE \
        "$@"
}

# async_tp UTs do not consume FUSION_RING_DISPATCH/COMBINE, so a single
# ring=default run is sufficient.
run_async_tp_case() {
    local title="$1"
    local base_config="$2"
    shift 2

    run_case_default_ring "$title" "$base_config" "$@"
}

# moe_tp (SymmBuffer) cases are driven by FUSION_RING_DISPATCH/COMBINE.
# By default (RING_POLICY=default), run ring=default only for all TP sizes
# (including TP8, where env.py defaults to ring push; TP<=4 defaults to ring pull).
run_moe_tp_case() {
    local title="$1"
    local base_config="$2"
    local nranks="$3"
    shift 3

    run_case_default_ring "$title" "$base_config" "$@"

    if [[ "$RING_POLICY" == "all" ]]; then
        run_case "$title | ring=push" "$base_config | ring=push" env \
            FUSION_RING_DISPATCH=push \
            FUSION_RING_COMBINE=push \
            "$@"

        run_case "$title | ring=pull" "$base_config | ring=pull" env \
            FUSION_RING_DISPATCH=pull \
            FUSION_RING_COMBINE=pull \
            "$@"
    fi
}

# extract_config_table <async_tp|moe_tp>
# Prints one TSV line per test case by delegating to
# tools/print_model_config.py, which reads model_config.yaml.
extract_config_table() {
    local table="$1"
    python3 "$MODEL_CONFIG_PRINTER" "$MODEL_CONFIG_PATH" "$table"
}

# ---------------------------------------------------------------------------
# 1) async_tp APIs, data-driven from model_config.yaml (async_tp table)
# ---------------------------------------------------------------------------
# Note: some MXFP4 workloads use float8_e8m0fnu (MXFP8/BlockWise1x32) scales.
# XCCL currently lacks float8_e8m0fnu collective support, so those rows
# substitute BlockWise1x128 with FP32 scales (v2 UT: block-wise-sharded /
# block-fp8), the closest working recipe; see model_config.yaml for details.
if [[ "$MODE" == "all" || "$MODE" == "async_tp" ]]; then
    echo "Running async_tp tests..."
    REPORT_GROUP="async_tp"
    {
        echo
        echo "### async_tp Performance"
        echo
        echo "| idx | case | status | exit_code | duration_s | fallback_avg_ms | symm_avg_ms | log_file | command |"
        echo "|---:|---|---|---:|---:|---:|---:|---|---|"
    } >> "$PERF_MD_PATH"

    while IFS=$'\t' read -r -u 3 api workload parallelism nranks script m n k extra_args a b a_scale b_scale output note; do
        short_api="${api#deep_symm.async_tp.}"
        workload_tag="${workload// /_}"
        tp_tag="${parallelism,,}"
        tp_tag="${tp_tag#tp}"
        if [[ "$note" == run_n=* ]]; then
            tp_tag="${tp_tag}(${note})"
        fi

        title="${short_api} | ${workload} | ${parallelism} | A[${m},${k}] B[${k},${n}]"
        base_config="api=${api} workload=${workload_tag} tp=${tp_tag} A=${a} B=${b} A_scale=${a_scale} B_scale=${b_scale} out_local=${output}"

        extra_args_arr=()
        if [[ "$extra_args" != "-" ]]; then
            IFS=' ' read -r -a extra_args_arr <<< "$extra_args"
        fi

        run_async_tp_case "$title" "$base_config" "$TORCHRUN" --standalone --nproc-per-node="$nranks" \
            "$script" "$m" "$n" "$k" "${extra_args_arr[@]}"
    done 3< <(extract_config_table "async_tp")
fi  # end of async_tp mode
# ---------------------------------------------------------------------------
# 2) MoE SymmBuffer APIs, data-driven from model_config.yaml (moe_tp table)
# ---------------------------------------------------------------------------
# Note:
# - Current MoE SymmBuffer UTs do not expose full CLI args for hidden/topk/experts;
#   they are driven via SYMM_* env vars instead (see model_config.yaml).
# - test_symm_buffer_fusion_perf.py covers:
#     allgather_local_permute_fusion + unpermute_reducescatter_fusion
# - test_symm_buffer_with_scale.py covers:
#     allgather_local_permute_fusion_with_scale (plain MXFP4 / MXFP8 / Block-FP8)
if [[ "$MODE" == "all" || "$MODE" == "moe_tp" ]]; then
    echo "Running moe_tp tests..."
    REPORT_GROUP="moe_tp"
    {
        echo
        echo "### moe_tp Performance"
        echo
        echo "| idx | case | status | exit_code | duration_s | allgather_tensor | allgather_permute_avg_ms | allgather_permute_fallback_avg_ms | allgather_collective_avg_ms | allgather_ring_avg_ms | unpermute_tensor | unpermute_rs_avg_ms | unpermute_rs_fallback_avg_ms | reduce_scatter_collective_avg_ms | reduce_scatter_ring_avg_ms | log_file | command |"
        echo "|---:|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|"
    } >> "$PERF_MD_PATH"

    while IFS=$'\t' read -r -u 3 api workload parallelism nranks script extra_args tokens hidden topk experts dtype input_hidden topk_weight topk_ids scales_input num_experts output note; do
        if [[ "$api" == *with_scale* ]]; then
            op_desc="allgather+permute_with_scale"
        else
            op_desc="allgather+permute+unpermute"
        fi

        workload_tag="${workload// /_}"
        tp_tag="${parallelism,,}"
        tp_tag="${tp_tag#tp}"

        title="SymmBuffer ${op_desc} | ${workload} | ${parallelism}"
        if [[ "$note" != "-" ]]; then
            title="${title} (${note})"
        fi
        base_config="api=${api} workload=${workload_tag} tp=${tp_tag} input=${input_hidden} topk_weight=${topk_weight} topk_ids=${topk_ids} scales_input=${scales_input} num_experts=${num_experts} out_local=${output}"

        env_args=(
            "SYMM_TOKENS_PER_RANK=${tokens}"
            "SYMM_HIDDEN_SIZE=${hidden}"
            "SYMM_TOPK=${topk}"
            "SYMM_NUM_EXPERTS=${experts}"
        )
        if [[ "$dtype" != "-" ]]; then
            env_args+=("SYMM_DTYPE=${dtype}")
        fi

        extra_args_arr=()
        if [[ "$extra_args" != "-" ]]; then
            IFS=' ' read -r -a extra_args_arr <<< "$extra_args"
        fi

        run_moe_tp_case "$title" "$base_config" "$nranks" env "${env_args[@]}" \
            "$TORCHRUN" --standalone --nproc-per-node="$nranks" "$script" "${extra_args_arr[@]}"
    done 3< <(extract_config_table "moe_tp")
fi  # end of moe_tp mode

echo
echo "All configured UT commands finished."
echo "Summary: total_runs=$TOTAL_CASES failed_runs=$FAILED_CASES"
echo
if [[ "$MODE" == "all" ]]; then
    echo "[INFO] Ran all tests (async_tp + moe_tp)"
elif [[ "$MODE" == "async_tp" ]]; then
    echo "[INFO] Ran only async_tp tests"
elif [[ "$MODE" == "moe_tp" ]]; then
    echo "[INFO] Ran only moe_tp tests"
fi
echo "[INFO] Ring policy: $RING_POLICY (default: ring=default only for all TP sizes including TP8)"
echo
echo "[USAGE] To run specific test suites:"
echo "        bash benchmarks/tp/run.sh                                     # Run all tests (ring=default only)"
echo "        MODE=async_tp bash benchmarks/tp/run.sh                       # Run only async_tp tests (ring=default)"
echo "        MODE=moe_tp bash benchmarks/tp/run.sh                         # Run only moe_tp tests (ring=default only, including TP8)"
echo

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
    echo "- ring_default_runs: $RING_DEFAULT_CASES"
    echo "- ring_push_runs: $RING_PUSH_CASES"
    echo "- ring_pull_runs: $RING_PULL_CASES"
    if (( FAILED_CASES > 0 )); then
        echo
        echo "### Failed Cases"
        echo
        printf "%b" "$FAILED_LIST"
    fi
} >> "$PERF_MD_PATH"

echo "Report written to: $PERF_MD_PATH"

# Cases keep running after a failure; report it via the exit code at the end.
# Zero executed cases (e.g. empty/mismatched config) is treated as an error.
if (( TOTAL_CASES == 0 )); then
    echo "[ERROR] No cases were executed" >&2
    exit 2
fi
if (( FAILED_CASES > 0 )); then
    echo "[ERROR] $FAILED_CASES of $TOTAL_CASES cases failed" >&2
    exit 1
fi
