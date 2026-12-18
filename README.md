# DeepSymm — Symmetric Memory Communication Library for Intel GPU

DeepSymm provides high-performance communication primitives for Intel GPUs (like Battlemage) using symmetric memory (IPC / ISHMEM), targeting MoE (Mixture of Experts) parallelism workloads and some fused distributed ops.

## Requirements

| Category | Requirement |
|----------|-------------|
| **OS** | Linux (Ubuntu 24.04+ recommended) |
| **GPU** | Intel GPU, like Battlemage |
| **Compiler** | Intel oneAPI DPC++ (`icpx`) with SYCL support |
| **Python** | 3.10+ |
| **PyTorch** | PyTorch with XPU backend (`torch.xpu`) |
| **ISHMEM** | Intel SHMEM with IBGDA backend (required only for the internode / low-latency path). See [Building iSHMEM (internode / low-latency path)](#build-internode-with-ishmem) below. |
| **SYCL-TLA** | Compute kernel based implementations |

## Environment Setup

```bash
# Manual setup
source /path/to/oneapi/setvars.sh
conda activate <your_env>
export XPU_AOT_TARGETS=bmg TORCH_XPU_ARCH_LIST=bmg
```

## Build

```bash
cd /path/to/DeepSymm
python setup.py build_ext --inplace
```

The default build produces the core `deep_symm_cpp`, DeepSymm Expert Parallel (EP v1) (`deep_symm.moe_ep._C`), DeepSymm Expert Parallel (EP v2) (`deep_ep_v2_cpp`), and `deep_symm_topology` extensions (plus `deep_symm_ring_attn_cpp` when `XPU_AOT_TARGETS` includes `cri`), as well as optional extensions such as iSHMEM internode (`DEEPSYMM_USE_INTERNODE=1`). The `XPU_AOT_TARGETS` environment variable controls the target GPU architecture (default: `bmg`; supports comma-separated targets such as `cri,bmg`).

### Build DeepSymm Expert Parallel (EP v2) (`deep_ep_v2_cpp`)

The intranode EP V2 extension (`deep_ep_v2_cpp`) is enabled by default (`DEEPSYMM_ENABLE_EP_V2=1`; set `DEEPSYMM_ENABLE_EP_V2=0` to disable):

```bash
export XPU_AOT_TARGETS=cri,bmg TORCH_XPU_ARCH_LIST=cri,bmg
python setup.py build_ext --inplace
```

This builds `deep_ep_v2_cpp` using the vendored `third-party/deep_jit` headers. See [docs/EP V2 BKC.md](docs/EP%20V2%20BKC.md) for usage and test instructions.

### Build Internode with iSHMEM

The internode path is opt-in and is gated by the environment variable
`DEEPSYMM_USE_INTERNODE=1`. When it is set, `setup.py` resolves iSHMEM via `pkg-config`
and links `deep_symm_ishmem` against it.

Without a usable archive, or without `ISHMEM_DIR` pointing at a complete install, the
build fails fast with an actionable message.

Prerequisites:

- **Build, install, and verify iSHMEM first** — see
  [Building iSHMEM from Source](https://github.com/oneapi-src/ishmem/blob/main/docs/ibgda/IBGDA_ENV_SETUP_AND_PERF_TUNING.md#3-building-ishmem-with-ibgda), which also
  covers how to verify the install before building DeepSymm against it.
- The following must all be present under `$ISHMEM_DIR` once iSHMEM is installed:
  - `include/ishmem.h`
  - `lib/pkgconfig/ishmem.pc` (used to resolve `-I` / `-L` / `-l` flags via `pkg-config`)
  - Either `lib/libishmem.a` (legacy unified archive) or
    `lib/libishmem_host.a`/`.so` + `lib/libishmem_device.a` (modern split archives) — a
    shared-only `libishmem.so` with no device archive is not enough.

Default install location is `/opt/intel/ishmem`; override it with `ISHMEM_DIR`
(or the legacy alias `ISHMEM_ROOT`).

Recommended one-shot build using the helper script in the repo root:

```bash
# use ISHMEM_DIR to point to your customized ishmem install
# if it's not in /opt/intel/ishmem
    bash build_deepsymm_with_ishmem.sh
# optional: use a custom build directory instead of ./build (it is wiped first)
    bash build_deepsymm_with_ishmem.sh --build-dir /path/to/build
```

## Modules

See [Features Overview](docs/Features%20Overview.md) for the API summary. Default build flags are defined in [setup.py](setup.py); consult each module guide for detailed supported configurations and compatibility limitations.

| Module | Default Build / Flag | Target Device & Scope | Description | Docs |
|--------|----------------------|-----------------------|-------------|------|
| `deep_symm.moe_ep` | On by default (`DEEPSYMM_USE_INTERNODE=1` for internode/iSHMEM) | BMG, CRI; intranode IPC, optional internode iSHMEM | DeepSymm Expert Parallel (EP v1) — Intel XPU/SYCL port of upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) (intranode / internode / low-latency) | [docs/DeepEP.md](docs/DeepEP.md) |
| `deep_symm.ep_v2` | On by default (`DEEPSYMM_ENABLE_EP_V2=1`) | BMG, CRI; intranode PCIe P2P only | DeepSymm Expert Parallel (EP v2) — DeepEP v2-style implementation | [docs/EP V2 BKC.md](docs/EP%20V2%20BKC.md) |
| `deep_symm.moe_tp` | On by default | BMG, CRI; intranode IPC | MoE Tensor Parallelism allgather-permute / unpermute-reduce-scatter fusion | [docs/MOE TP.md](docs/MOE%20TP.md) |
| `deep_symm.async_tp` | Off by default (`DEEPSYMM_ENABLE_ASYNC_TP=1` for native ops) | BMG, CRI; intranode IPC | Tensor Parallelism allgather-Gemm / Gemm-reduce-scatter fusion | [docs/Async TP.md](docs/Async%20TP.md) |
| `deep_symm.ring_attn` | On when `cri` in `XPU_AOT_TARGETS` (`DEEPSYMM_ENABLE_RING_ATTN`) | CRI (Xe3) only; single-node, non-causal inference | Sequence-parallel Ring Attention over an IPC ring | [docs/Ring Attention.md](docs/Ring%20Attention.md) |
| `deep_symm.mega` | Off by default (`DEEPSYMM_ENABLE_MEGA_MOE=1`; `_C_ep_ll` always built) | CRI (Xe3) only; intranode decode | Xe3 fused MoE (dispatch + L1 + SwiGLU + L2 + combine) and low-latency EP primitives | [docs/Mega.md](docs/Mega.md) |
| `deep_symm.collectives` | On by default (`DEEPSYMM_USE_INTERNODE=1` for iSHMEM) | BMG, CRI; intranode IPC, optional internode iSHMEM | One-/two-shot all-reduce and ring collectives | [docs/Collectives.md](docs/Collectives.md) |

## Project Structure

```
csrc/
├── modules/
│   ├── moe_ep/          # DeepSymm Expert Parallel (EP v1) dispatch/combine kernels (DeepEP port)
│   ├── ep_v2/           # DeepSymm Expert Parallel (EP v2) native backend (buffers, kernels, runtime)
│   ├── moe_tp/          # MoE TP fusion kernels
│   ├── async_tp/        # Async TP fused kernels (allgather+gemm / gemm+rs)
│   ├── ring_attn/       # IPC ring attention kernels
│   ├── collectives/     # All-reduce collectives (IPC / iSHMEM)
│   └── mega/            # Xe3 fused MoE kernels and grouped GEMM
├── symm_mem/            # SymmetricMemory (IPC / ISHMEM) native bindings
├── topology/            # Topology native bindings
├── comm/                # Shared SYCL helpers
└── xpu/                 # XPU/SYCL helpers

deep_symm/
├── _C.py                # Native extension bridge
├── env.py               # Distributed environment setup
├── workspace.py         # Symmetric memory lifecycle (module-as-singleton)
├── async_tp/            # Public Async TP fused ops API
├── moe_ep/              # MoE EP Python API
├── ep_v2/               # EP V2 Python API
├── moe_tp/              # MoE TP Python API
├── ring_attn/           # Ring Attention and quantized local attention APIs
├── collectives/         # All-reduce collectives
├── mega/                # Mega MoE SymmBuffer and fused MoE API
└── tools/               # Topology, logging and profiler helpers

docs/                    # Module docs, design notes and BKCs
benchmarks/              # Benchmarks (ep, tp, mega, collectives, ring attention) and results
tests/                   # Correctness & performance tests
tools/                   # Linters and trace analysis scripts
third-party/             # Submodules and vendored deps (sycl-tla, deep_jit)
```

## Acknowledgements & Attribution

- **DeepSymm Expert Parallel (EP v1)** (`deep_symm.moe_ep`) is an Intel XPU/SYCL port of upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT License). Upstream copyright notices, license terms, and attribution are retained.
- **DeepSymm Expert Parallel (EP v2)** (`deep_symm.ep_v2`) is a DeepEP v2-style implementation for Intel XPU/SYCL, informed by upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT License), with upstream copyright and attribution retained.
