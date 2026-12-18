#!/usr/bin/env python3
"""Emit TSV rows from model_config.yaml for run.sh to loop over.

Usage:
    print_model_config.py <model_config.yaml> <async_tp|moe_tp>

Each output line is one test case, tab-separated, in a fixed column order
that run.sh's `while IFS=$'\t' read -r ...` loops expect. A missing/empty
value is printed as "-".
"""
import sys

try:
    import yaml
except ImportError:
    sys.exit(
        "PyYAML is required to parse model_config.yaml (pip install pyyaml)"
    )

ASYNC_TP_COLUMNS = [
    "api", "workload", "parallelism", "nranks", "script",
    "m", "n", "k", "extra_args",
    "a", "b", "a_scale", "b_scale", "output", "note",
]

# "env" expands into 5 TSV fields (tokens, hidden, topk, experts, dtype) in
# that fixed order, matching run.sh's moe_tp read variable list.
MOE_TP_COLUMNS = [
    "api", "workload", "parallelism", "nranks", "script", "extra_args",
    "env", "input_hidden", "topk_weight", "topk_ids", "scales_input",
    "num_experts", "output", "note",
]

ENV_KEYS = [
    "SYMM_TOKENS_PER_RANK",
    "SYMM_HIDDEN_SIZE",
    "SYMM_TOPK",
    "SYMM_NUM_EXPERTS",
    "SYMM_DTYPE",
]


def esc(value):
    """Render a scalar value as a TSV field; missing values become "-"."""
    if value is None or value == "":
        return "-"
    return str(value)


def render_row(row, columns):
    fields = []
    for col in columns:
        if col == "extra_args":
            extra = row.get("extra_args") or []
            fields.append(" ".join(str(a) for a in extra) if extra else "-")
        elif col == "env":
            env = row.get("env") or {}
            fields.extend(esc(env.get(k)) for k in ENV_KEYS)
        else:
            fields.append(esc(row.get(col)))
    return "\t".join(fields)


def main(argv):
    if len(argv) != 3:
        sys.exit(f"usage: {argv[0]} <model_config.yaml> <async_tp|moe_tp>")

    config_path, table = argv[1], argv[2]
    if table == "async_tp":
        columns = ASYNC_TP_COLUMNS
    elif table == "moe_tp":
        columns = MOE_TP_COLUMNS
    else:
        sys.exit(f"unknown table: {table!r} (expected 'async_tp' or 'moe_tp')")

    with open(config_path) as f:
        data = yaml.safe_load(f) or {}

    rows = data.get(table) or []
    for row in rows:
        print(render_row(row, columns))


if __name__ == "__main__":
    main(sys.argv)
