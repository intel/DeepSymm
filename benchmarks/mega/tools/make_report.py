#!/usr/bin/env python3
"""Render the per-case results of benchmarks/mega/run.sh as markdown tables.

Usage:
    make_report.py <results.tsv>

Each results.tsv line (tab-separated): workload, nranks, hidden, intermediate, experts, topk,
mma_type, tokens, status, key=value fields of the test's "[MEGA]" line (or "-"), log path.
Per model it prints (1) the end-to-end / per-stage breakdown, (2) fused vs unfused
dispatch + L1 + SiLU, (3) dispatch / combine bus BW and (4) fp4xfp4 vs fp8xfp4.
"""
import contextlib
import sys
from collections import OrderedDict

STAGES = [
    ("dispatch_l1_us", "fused dispatch+L1+SiLU"),
    ("quantize_us", "quantize"),
    ("fused_l2_combine_us", "fused L2+combine"),
]


def fmt(value, digits=1):
    return "NA" if value is None else f"{value:.{digits}f}"


def parse(line):
    cols = line.rstrip("\n").split("\t")
    workload, nranks, hidden, inter, experts, topk, mma, tokens, status, kv, log = cols[:11]
    fields = {}
    if kv != "-":
        for item in kv.split():
            key, _, value = item.partition("=")
            with contextlib.suppress(ValueError):
                fields[key] = float(value)
    shape = (workload, nranks, hidden, inter, experts, topk)
    return shape, {"mma": mma, "tokens": int(tokens), "status": status, "f": fields, "log": log}


def ratio(a, b):
    return None if a is None or not b else a / b


def main(path):
    models = OrderedDict()
    with open(path) as f:
        for line in f:
            if line.strip():
                shape, row = parse(line)
                models.setdefault(shape, []).append(row)

    for (workload, nranks, hidden, inter, experts, topk), rows in models.items():
        title = f"{workload} EP{nranks} (hidden={hidden} intermediate={inter} experts={experts} topk={topk})"
        print(f"\n### {title}\n")
        print("#### End-to-end and per-stage time (us, mean over ranks; stages timed standalone)\n")
        print("| mma_type | tokens/rank | status | e2e | e2e max | " + " | ".join(n for _, n in STAGES)
              + " | stage sum | e2e - sum | log |")
        print("|---|---:|---|---:|---:|" + "---:|" * (len(STAGES) + 2) + "---|")
        for r in rows:
            f = r["f"]
            stage_values = [f.get(k) for k, _ in STAGES]
            total = sum(stage_values) if all(v is not None for v in stage_values) else None
            gap = None if total is None or f.get("e2e_us") is None else f["e2e_us"] - total
            cells = [fmt(f.get("e2e_us")), fmt(f.get("e2e_max_us"))] + [fmt(v) for v in stage_values]
            cells += [fmt(total), fmt(gap)]
            print(f"| {r['mma']} | {r['tokens']} | {r['status']} | " + " | ".join(cells) + f" | {r['log']} |")

        print("\n#### Equivalent BW (GB/s; remote bytes per rank / time the fused kernel adds over its compute, "
              "incl. local permute/unpermute time)\n")
        print("| mma_type | tokens/rank | dispatch MB | dispatch equiv BW | combine MB | combine equiv BW |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            f = r["f"]
            print(
                f"| {r['mma']} | {r['tokens']} | {fmt(f.get('dispatch_mb'), 2)} | {fmt(f.get('dispatch_eq_bw'), 2)} | "
                f"{fmt(f.get('combine_mb'), 2)} | {fmt(f.get('combine_eq_bw'), 2)} |"
            )

        by_key = {(r["mma"], r["tokens"]): r for r in rows}
        pairs = sorted({t for m, t in by_key if m == "fp4xfp4" and ("fp8xfp4", t) in by_key})
        if pairs:
            print("\n#### fp4xfp4 vs fp8xfp4 (us; speedup = fp8xfp4 / fp4xfp4)\n")
            print("| tokens/rank | e2e fp8xfp4 | e2e fp4xfp4 | e2e speedup | dispatch+L1 speedup | L2 speedup | combine speedup |")
            print("|---:|---:|---:|---:|---:|---:|---:|")
            for t in pairs:
                a, b = by_key[("fp8xfp4", t)]["f"], by_key[("fp4xfp4", t)]["f"]
                print(
                    f"| {t} | {fmt(a.get('e2e_us'))} | {fmt(b.get('e2e_us'))} | "
                    f"{fmt(ratio(a.get('e2e_us'), b.get('e2e_us')), 2)}x | "
                    f"{fmt(ratio(a.get('dispatch_l1_us'), b.get('dispatch_l1_us')), 2)}x | "
                    f"{fmt(ratio(a.get('l2_us'), b.get('l2_us')), 2)}x | "
                    f"{fmt(ratio(a.get('fused_l2_combine_us'), b.get('fused_l2_combine_us')), 2)}x |"
                )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <results.tsv>")
    main(sys.argv[1])
