# DeepSymm Expert Parallel (EP v2) Guide (Build + test_ep.py)

`DeepSymm Expert Parallel (EP v2)` (`deep_symm.ep_v2`) is a DeepEP v2-style implementation for Intel XPU/SYCL, informed by upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT License; upstream copyright and attribution retained).

Intranode PCIe P2P only (no hybrid / relay / RDMA).

## Eight-rank backend selection

By default, `deep_symm.ep_v2.buffers.ep.EPBuffer(group, ...)` uses the native
EP V2 backend across supported intranode group sizes (including 8 ranks).

To opt into the Mega EP backend for 8-rank groups, set `EP_CUSTOMIZED_IMPL`
(the `EPBuffer` retains its own object type and delegates `dispatch`, `combine`,
and `destroy` to `deep_symm.mega.ep.MegaEPBuffer`). When using the Mega
backend, build both the EP V2 extension and `deep_symm.mega._C_ep_ll`, and note
that Mega-specific constraints apply (compact CPU-sync dispatch, no deferred
epilogues or native `barrier()`, and `num_bytes` is not supported).

## Build

The `deep_ep_v2_cpp` extension is enabled by default (`DEEPSYMM_ENABLE_EP_V2=1`;
set `DEEPSYMM_ENABLE_EP_V2=0` to disable). Set `XPU_AOT_TARGETS` and
`TORCH_XPU_ARCH_LIST` to your target Intel GPU architecture (`cri`, `bmg`, or
comma-separated `cri,bmg`):

```bash
source /opt/intel/oneapi/setvars.sh   # icpx in PATH
cd <repo-root>

export XPU_AOT_TARGETS=cri,bmg TORCH_XPU_ARCH_LIST=cri,bmg
python setup.py build_ext --inplace
```

This produces `deep_ep_v2_cpp.cpython-*.so` in the repository root (along with
the other DeepSymm extensions).

Check:

```bash
python -c "import torch, deep_ep_v2_cpp; print(deep_ep_v2_cpp.topk_idx_t)"
```

## Run test_ep.py

[tests/ep_v2/test_ep.py](../tests/ep_v2/test_ep.py) is a port of upstream DeepEP `tests/ep/test_ep.py`. It checks
dispatch / expanded dispatch / reduced combine against a reference, then benchmarks them.

```bash
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
export PYTHONPATH=$PWD:$PYTHONPATH
python tests/ep_v2/test_ep.py --num-processes 8 --allow-hybrid-mode 0
```

Default shape: 8 ranks, 4096 tokens per rank, hidden 7168, 256 experts, top-6, BF16 and FP8 dispatch (the native backend also supports MXFP4 dispatch).

Useful options:

| Option | Meaning |
|---|---|
| `--num-tokens N` | Tokens per rank (defaults to `--num-max-tokens` when omitted) |
| `--hidden / --num-experts / --num-topk` | MoE shape (tuned shapes in `config/ep.hpp` or fallback for `num_sms=0`) |
| `--fp8-dispatch-only` | Skip the BF16 dispatch cases |
| `--test-first-only` | Run only the first test case |
| `--skip-check` / `--skip-perf-test` | Skip correctness / performance part |
| `--num-sms N` | Force the Xe core count (0 = automatic from `config/ep.hpp` or fallback) |
| `--dump-profile-traces DIR` | Dump kineto traces |

Required values (other values are rejected by `check_supported()`): `--allow-hybrid-mode 0`,
no `--deterministic`, and `--num-tokens <= --num-max-tokens`.

Output lines per rank (`SU` = intranode bandwidth, `SO` = internode, always 0 here):

```
   * EP: r/8 | dispatch:          ... GB/s (SU), <us>, <bytes> | copy:   ...   # dispatch_impl + copy epilogue
   - EP: r/8 | expanded dispatch: ... GB/s (SU), <us>, <bytes> | copy:   ...   # do_expand=True
   + EP: r/8 | reduced combine:   ... GB/s (SU), <us>, <bytes> | reduce: ...   # combine_impl + reduce epilogue
```

## Configured shapes

The dispatch / combine / barrier kernels are JIT-compiled (DeepJIT, [csrc/modules/ep_v2/runtime/jit.hpp](../csrc/modules/ep_v2/runtime/jit.hpp))
for the launch configuration on first use and cached on disk (`EP_V2_JIT_CACHE_DIR`). The JIT reads the device headers
from `<library root>/csrc/modules`, where the library root defaults to the source tree that contains `deep_symm` and can be
overridden with `EP_V2_JIT_LIBRARY_ROOT`. Pre-configured shapes in
[csrc/modules/ep_v2/config/ep.hpp](../csrc/modules/ep_v2/config/ep.hpp) use their tuned Xe core counts when `num_sms=0`;
unlisted shapes fall back automatically by EP size and token count (or accept an explicit `num_sms`).

Receive buffer capacity (`num_max_tokens_per_rank`, configurable via `--num-max-tokens` / `--num-tokens` in `test_ep.py`)
supports any positive token count. Small decode capacities (EP2/EP4 `<= 256`, EP8 `<= 64`) automatically route to the
direct low-latency P2P path.

Example for the h7168 / 384 / top-8 shape:

```bash
python tests/ep_v2/test_ep.py --num-processes 8 --allow-hybrid-mode 0 --hidden 7168 --num-experts 384 --num-topk 8
```

### Without CPU sync

`do_cpu_sync=False` (expert alignment 1) is supported for decode, using a device-side
root-rank synchronization path instead of CPU sync. Use CPU sync (`do_cpu_sync=True`, expert alignment 128)
for standard high-throughput workloads.

To add a new tuned shape, append an entry to `kEPConfigs` in [csrc/modules/ep_v2/config/ep.hpp](../csrc/modules/ep_v2/config/ep.hpp)
with its launch tables, then rebuild.
