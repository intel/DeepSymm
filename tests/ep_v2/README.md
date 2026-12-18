# EP V2 Tests

All scripts in this directory require the `deep_ep_v2_cpp` extension (enabled by default; controlled by `DEEPSYMM_ENABLE_EP_V2=1`).

## Functional Correctness & Benchmark Entry

| Script | Type | Launcher | GPUs | Build Flag | Pass Criteria |
|---|---|---|---|---|---|
| `tests/ep_v2/test_ep.py` | Functional correctness + optional perf | `python` (`torch.multiprocessing`) | 2, 4, or 8 (intranode PCIe P2P) | `DEEPSYMM_ENABLE_EP_V2=1` | Exit code 0; dispatch / expanded dispatch / reduced combine match reference tensors |

Example (4-rank functional check only):

```bash
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
export PYTHONPATH=$PWD:$PYTHONPATH
python tests/ep_v2/test_ep.py --num-processes 4 --allow-hybrid-mode 0 --skip-perf-test
```

Notes:
- Pass `--skip-perf-test` for correctness-only CI runs.
- Pass `--skip-check` only when running performance sweeps separately; always validate correctness first.
- Use `--ignore-local-traffic` when reporting intranode bus bandwidth so self-traffic bytes are excluded.

## Benchmark Runner

For multi-workload EP V2 sweeps, see `benchmarks/ep/run.sh`. By default `SKIP_CHECK=1` skips correctness checks for faster benchmarking; set `SKIP_CHECK=0` to enable correctness checks. The runner exits non-zero if any case fails.
