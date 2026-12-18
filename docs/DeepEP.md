# DeepSymm Expert Parallel — MoE Communication Primitives

DeepSymm provides expert-parallel communication for Intel GPUs. Its EP v1 module (`deep_symm.moe_ep`) is an Intel XPU/SYCL port of the upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) project; its EP v2 module (`deep_symm.ep_v2`) provides a DeepEP v2-style interface. Please consult the module guides for supported configurations and compatibility limitations.

## Python API
The public XPU package is `deep_symm.moe_ep`; the normal `Buffer` API below is the
high-throughput layout → dispatch → combine path.

```python
import deep_symm.moe_ep as deep_ep

deep_ep.Buffer       # Communication buffer
deep_ep.Config       # Kernel-launch tuning configuration
deep_ep.EventOverlap # Optional async completion wrapper
deep_ep.topk_idx_t   # torch.int64 on the current XPU implementation
```

### Key Methods

| Method | Description |
|--------|-------------|
| `Buffer(group, num_pcie_bytes, num_rdma_bytes=0, ...)` | Creates and synchronizes the IPC/RDMA runtime. Use a dedicated buffer for each communication mode. |
| `buffer.get_dispatch_layout(topk_idx, num_experts)` | Produces the layout tensors required by normal dispatch. |
| `buffer.dispatch(...)` | Sends BF16 or supported FP8 tokens to their selected experts and returns received token metadata plus a handle. |
| `buffer.combine(recv_x, handle, ...)` | Returns expert results to source ranks and reduces them. |
| `Buffer.get_dispatch_config(num_ranks)` | Returns the default normal-dispatch `Config` for the rank count. |
| `Buffer.get_combine_config(num_ranks)` | Returns the default normal-combine `Config` for the rank count. |

`get_dispatch_layout`, `dispatch`, and `combine` are collective: all ranks in
the group must call them in the same order with compatible routing and shapes.
For a single-node PCIe-only normal path, set `num_rdma_bytes=0`. The constructor
exchanges IPC information and synchronizes the runtime; no separate `sync()` call
is exposed at Python level.

## Usage and Tests

For the complete normal intranode high-throughput usage, including process-group
initialization, random top-k routing, `get_dispatch_layout`, `dispatch`, and
`combine`, refer to [tests/test_xpu_random_dispatch_combine_stress.py](../tests/test_xpu_random_dispatch_combine_stress.py).

### Build

The build uses Intel `icpx` to compile the in-place Python extensions (including
`deep_symm_cpp`, `deep_symm.moe_ep._C` built as `deep_symm/moe_ep/_C*.so`,
`deep_ep_v2_cpp`, and `deep_symm_topology`). It supports ahead-of-time (AOT)
compilation for Intel BMG and CRI GPUs: set `XPU_AOT_TARGETS` and
`TORCH_XPU_ARCH_LIST` to the target architecture (`bmg`, `cri`, or `cri,bmg`).

Load the oneAPI compiler environment, activate a Python environment with the
XPU PyTorch packages installed, then run:

```bash
source /opt/intel/oneapi/setvars.sh

export XPU_AOT_TARGETS=cri,bmg      # or bmg / cri
export TORCH_XPU_ARCH_LIST=cri,bmg  # or bmg / cri
python setup.py build_ext --inplace
```

### Test

The benchmark uses the random-routing test above. Set `ZE_AFFINITY_MASK` to the
GPUs participating in the run, select `torchrun`, and run the desired number of
local ranks. The examples below reproduce the measured BF16 performance workload.

```bash
export ZE_AFFINITY_MASK=0,1,2,3,4,5,6,7
export RenderCompressedBuffersEnabled=0
export NEOReadDebugKeys=1
export DEEPEP_LAUNCHER=torchrun

# BF16 performance, 8 ranks
torchrun --standalone --nproc_per_node=8 \
    tests/test_xpu_random_dispatch_combine_stress.py \
    --dtype bfloat16 --mode perf --measure-mode stages \
    --num-tokens 4096 --hidden 7168 --num-topk 6 --num-experts 384 \
    --num-sms 20 --send-tokens 16 --recv-tokens 64 \
    --warmup 10 --repeat 30

# INT32 correctness for the same routing and communication configuration
torchrun --standalone --nproc_per_node=8 \
    tests/test_xpu_random_dispatch_combine_stress.py \
    --dtype int32 --mode verify --measure-mode stages \
    --num-tokens 4096 --hidden 7168 --num-topk 6 --num-experts 384 \
    --num-sms 20 --send-tokens 16 --recv-tokens 64 \
    --warmup 3 --repeat 1
```

## Supported dtypes

The current implementation supports:

- `int32` — accuracy testing only.
- `bfloat16` — supported for normal use and performance testing.
- FP8 — supported for normal use and performance testing.

## Current Progress

1. **Intranode high-throughput dispatch and combine:** ready.
2. **Internode high-throughput dispatch and combine:** functional; performance tuning is in progress. See [internode_normal_design.md](internode_normal_design.md).
3. **Low-latency intranode and internode:** both paths are functionally ready (see [intranode_ll_design.md](intranode_ll_design.md) and [internode_ll_design.md](internode_ll_design.md)). They still need a unified frontend matching the upstream DeepEP interface.
4. **DeepSymm Expert Parallel (EP v2 style):** DeepEP v2-style intranode PCIe dispatch and combine with DeepJIT compilation are available in `deep_symm.ep_v2`. See [EP V2 BKC.md](EP%20V2%20BKC.md) for details.
