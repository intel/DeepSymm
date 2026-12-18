#!/usr/bin/env python3
"""Emit TSV rows from model_config.yaml for run.sh to loop over.

Usage:
    print_model_config.py <model_config.yaml> mega

Each output line is one test case, tab-separated, in a fixed column order
that run.sh's `while IFS=$'\t' read -r ...` loop expects. A missing/empty
value is printed as "-"; list values are space-joined.
"""
import sys

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required to parse model_config.yaml (pip install pyyaml)")

MEGA_COLUMNS = [
    "workload", "nranks", "script", "hidden", "intermediate", "topk", "num_experts",
    "tokens", "mma_types", "extra_args", "note",
]


def esc(value):
    """Render a value as a TSV field; missing values become "-"."""
    if value is None or value == "" or value == []:
        return "-"
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def main(argv):
    if len(argv) != 3:
        sys.exit(f"usage: {argv[0]} <model_config.yaml> mega")

    config_path, table = argv[1], argv[2]
    if table != "mega":
        sys.exit(f"unknown table: {table!r} (expected 'mega')")

    with open(config_path) as f:
        data = yaml.safe_load(f) or {}

    for row in data.get(table) or []:
        print("\t".join(esc(row.get(col)) for col in MEGA_COLUMNS))


if __name__ == "__main__":
    main(sys.argv)
