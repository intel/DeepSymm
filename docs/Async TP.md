# Async TP — Fused Matmul + Collective Ops

## Feature Description

Async TP provides fused operators for matmul and collective communication, using micro-pipelining to overlap computation and communication for linear layers in Tensor Parallelism:

1. **All-gather + Matmul Fusion** — All-gathers activation shards from each rank via symmetric memory, and simultaneously pipelines the matmul computation chunk-by-chunk.

2. **Matmul + Reduce-Scatter Fusion** — Computes matmul partials chunk-by-chunk, and pipelines reduce-scatter of completed chunks in parallel with computation of remaining chunks.

When the leading dimension is small (at or below `_MIN_M_FOR_ASYNC_TP = 128`), the APIs automatically fall back to plain `all_gather + matmul` / `matmul + reduce_scatter`.

Virtual-node grouping is disabled by default: `ASYNC_TP_MIN_GEMM_M` defaults to
`_MIN_M_FOR_ASYNC_TP - 1` (`127`), and values below the fallback threshold disable
grouping. Set `ASYNC_TP_MIN_GEMM_M=512` to enable combining adjacent small shards
into balanced compute virtual nodes in the cross-UPI ring paths. This applies
to both all-gather + matmul and matmul + reduce-scatter, including their scaled
variants. The setting must be a positive integer. Each virtual node contains at
most four contiguous shards. If the requested minimum cannot be satisfied
within that limit, the existing per-shard cross-UPI path is used instead.

On groups spanning multiple PCIe/NIC domains, set
`ASYNC_TP_CROSS_NIC_AG=1` to use the topology-aware cross-NIC all-gather
ring. Topology and transport policy are read through
`deep_symm.tools.topology`. The native cross-NIC step requires rebuilding with
`ISHMEM_DIR` or `ISHMEM_ROOT` pointing to an iSHMEM installation. Cross-NIC
paths use a single iSHMEM symmetric workspace for NIC transfers, switch-local
IPC reads, and GEMM inputs. The switch-local path calls `ishmemx_ipc_ptr`
explicitly; `ISHMEM_ENABLE_GPU_IPC=0` may remain set so ordinary iSHMEM RMA
continues to use the NIC transport.

Set `ASYNC_TP_RANKS_PER_SWITCH` to the number of process-group ranks in each
switch-local PCIe domain; it defaults to `4`. The group size must be divisible
by this value and contain at least two switch groups. Ranks with the same
switch-local index first form a NIC ring and all-gather their shards into a
contiguous bundle. Each switch then runs a PCIe pull ring over those bundles
while GEMMs consume previously completed bundles. The 2-switch case retains
the optimized point-to-point NIC pair exchange.

Set `ASYNC_TP_CROSS_NIC_RS=1` to enable the corresponding hierarchical
matmul + reduce-scatter path. If it is unset, it inherits
`ASYNC_TP_CROSS_NIC_AG`. Reduce-scatter runs the hierarchy in reverse: each
switch first performs a switch-local PCIe reduce-scatter over bundled output
panels, then ranks with the same switch-local index reduce those bundles over
the NIC. The 2-switch case uses a direct pair exchange; larger switch counts
use a NIC ring. The same path supports BF16 and the scaled matmul APIs.
Because the hierarchical reduction order differs from a backend collective,
BF16 results can differ by normal low-precision rounding error even when the
block ownership and mathematical reduction are identical.

Six fused operators are provided. `_v2` variants take explicit `ScalingType` recipes and dispatch to `aten._scaled_mm_v2.out`, enabling additional FP8 scaling recipes (row-wise, block-wise, MXFP8 E8M0). The non-v2 variants keep the original signature and dispatch to `aten._scaled_mm.out` (tensor-wise / row-wise only):

| Op | Description |
|----|-------------|
| `fused_all_gather_matmul` | All-gather A then matmul with B |
| `fused_all_gather_scaled_matmul` | All-gather A then FP8 scaled matmul (`_scaled_mm`) |
| `fused_all_gather_scaled_matmul_v2` | All-gather A then FP8 scaled matmul with explicit `ScalingType` recipes (`_scaled_mm_v2`) |
| `fused_matmul_reduce_scatter` | A @ B then reduce-scatter |
| `fused_scaled_matmul_reduce_scatter` | FP8 scaled matmul then reduce-scatter |
| `fused_scaled_matmul_v2_reduce_scatter` | FP8 scaled matmul with explicit `ScalingType` recipes then reduce-scatter |

## Python API

```python
from deep_symm.async_tp import (
    ScalingType,
    fused_all_gather_matmul,
    fused_all_gather_scaled_matmul,
    fused_all_gather_scaled_matmul_v2,
    fused_matmul_reduce_scatter,
    fused_scaled_matmul_reduce_scatter,
    fused_scaled_matmul_v2_reduce_scatter,
)
```

### `ScalingType`

Enum describing an FP8 scaling recipe passed to the `_v2` APIs. Values are strings so they can be passed as either the enum member or the raw string.

The members mirror upstream PyTorch's `torch._C._ScalingType`, which is registered in [`torch/csrc/Module.cpp`](https://github.com/pytorch/pytorch/blob/main/torch/csrc/Module.cpp#L3121) and consumed by `aten._scaled_mm_v2`. Keeping the names aligned lets DeepSymm forward the recipe straight through to the underlying kernel without translation.

| Member | Scale dtype | Notes |
|--------|-------------|-------|
| `ScalingType.TensorWise` | FP32 | One scalar per tensor |
| `ScalingType.RowWise` | FP32 | One scale per row |
| `ScalingType.BlockWise1x16` | FP8 E4M3FN | 1×16 blocks |
| `ScalingType.BlockWise1x32` | FP8 E8M0FNU (MXFP8) | 1×32 blocks |
| `ScalingType.BlockWise1x128` | FP32 | 1×128 blocks (Block FP8) |
| `ScalingType.BlockWise128x128` | FP32 | 128×128 blocks (Block FP8) |

## Key Methods

### `fused_all_gather_matmul`

```python
fused_all_gather_matmul(
    A_shard: Tensor,          # [M/world_size, K] local shard for this rank
    B: Tensor,                # [K, N] weight matrix
    gather_dim: int,          # dimension to all-gather along
    group_name: str,          # process group name
    *,
    return_A: bool = False,   # also return the gathered A tensor
    out_dtype: dtype | None = None,
) -> Tensor | tuple[Tensor, Tensor]
```

| Parameter | Description |
|-----------|-------------|
| `A_shard` | Local activation shard, shape `[M/world_size, K]` |
| `B` | Weight matrix, `[K, N]` |
| `gather_dim` | Dimension along which to all-gather |
| `group_name` | Process group name |
| `return_A` | If `True`, return `(gathered_A, output)`. Only supported when `gather_dim=0` |
| `out_dtype` | Optional matmul output dtype. If omitted, the output uses `B.dtype`; for BF16/FP16 inputs, callers may specify `torch.float32` for FP32 output. |

Equivalent to `all_gather(A_shard, gather_dim) @ B`, but with pipelined computation/communication overlap. When `return_A=True` and `gather_dim=0`, the gathered A tensor is emitted alongside the matmul output at no extra communication cost.

### `fused_all_gather_scaled_matmul`

```python
fused_all_gather_scaled_matmul(
    A_shard: Tensor,           # [M/world_size, K] FP8 input shard
    B: Tensor,                 # [K, N] FP8 weight
    A_scale: Tensor,           # scale for A (tensor-wise or row-wise)
    B_scale: Tensor,           # scale for B
    gather_dim: int,
    group_name: str,
    bias: Tensor | None = None,
    result_scale: Tensor | None = None,
    out_dtype: dtype | None = None,
    use_fast_accum: bool = False,
    *,
    return_A: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]
```

| Parameter | Description |
|-----------|-------------|
| `A_shard` | Local FP8 activation shard |
| `B` | FP8 weight matrix |
| `A_scale` | Scale for A — supports tensor-wise, row-wise-sharded, and row-wise-replicated layouts |
| `B_scale` | Scale for B |
| `bias` | Optional bias |
| `result_scale` | Optional result scale |
| `out_dtype` | Output dtype |
| `use_fast_accum` | Whether to use fast accumulation |
| `return_A` | If `True`, return `(gathered_A, gathered_A_scale, output)`. Only supported when `gather_dim=0`. `gathered_A_scale` matches `gathered_A`: for sharded scales it is the gathered scale (no extra communication cost in the pipelined paths); for tensor-wise / replicated scales it is the input `A_scale` unchanged. |

Dispatches to `aten._scaled_mm.out`. Row-wise-sharded scales are gathered alongside A through the cross-UPI ring push (no separate all-gather call).

### `fused_all_gather_scaled_matmul_v2`

```python
fused_all_gather_scaled_matmul_v2(
    A_shard: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    recipe_a: ScalingType | str,   # scaling recipe for A
    recipe_b: ScalingType | str,   # scaling recipe for B
    gather_dim: int,
    group_name: str,
    bias: Tensor | None = None,
    result_scale: Tensor | None = None,
    out_dtype: dtype | None = None,
    use_fast_accum: bool = False,
    *,
    return_A: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]
```

Same behavior as `fused_all_gather_scaled_matmul`, but takes explicit `ScalingType` recipes and dispatches to `aten._scaled_mm_v2.out`. Required for Block FP8 (`BlockWise1x128`, `BlockWise128x128`) and MXFP8 (`BlockWise1x32`) recipes. When `recipe_a` selects a block-wise recipe, `gather_dim` must be `0`; last-dim gather with non-tensor-wise scaling falls back to the plain path.

| Parameter | Description |
|-----------|-------------|
| `recipe_a`, `recipe_b` | `ScalingType` enum member or matching string (e.g. `"RowWise"`, `"BlockWise1x32"`) |
| Others | Same as `fused_all_gather_scaled_matmul` |

### `fused_matmul_reduce_scatter`

```python
fused_matmul_reduce_scatter(
    A: Tensor,                 # [M, K] input matrix
    B: Tensor,                 # [K, N] weight matrix
    reduce_op: str,            # "sum" or "avg"
    scatter_dim: int,          # dimension to reduce-scatter along
    group_name: str,
) -> Tensor                    # [M/world_size, N]
```

| Parameter | Description |
|-----------|-------------|
| `A` | Full input activation, shape `[M, K]` |
| `B` | Weight matrix, shape `[K, N]` |
| `reduce_op` | Reduction operation: `"sum"` or `"avg"` |
| `scatter_dim` | Dimension to reduce-scatter along |
| `group_name` | Process group name |

Equivalent to `reduce_scatter(A @ B, reduce_op, scatter_dim)`, with pipelined overlap.

### `fused_scaled_matmul_reduce_scatter`

```python
fused_scaled_matmul_reduce_scatter(
    A: Tensor,                 # [M, K] FP8 input
    B: Tensor,                 # [K, N] FP8 weight
    A_scale: Tensor,           # scale for A
    B_scale: Tensor,           # scale for B
    reduce_op: str,            # "sum" or "avg"
    orig_scatter_dim: int,     # scatter dim of the original output tensor
    scatter_dim_after_maybe_reshape: int,  # scatter dim after reshaping to 2D
    group_name: str,
    output_shape: list[int],   # original output shape
    bias: Tensor | None = None,
    result_scale: Tensor | None = None,
    out_dtype: dtype | None = None,
    use_fast_accum: bool = False,
) -> Tensor
```

| Parameter | Description |
|-----------|-------------|
| `A` | FP8 input activation |
| `B` | FP8 weight matrix |
| `A_scale` | Scale for A (tensor-wise or row-wise) |
| `B_scale` | Scale for B |
| `reduce_op` | Reduction operation |
| `orig_scatter_dim` | Scatter dim of the original (possibly >2D) output tensor |
| `scatter_dim_after_maybe_reshape` | Scatter dim after reshaping to 2D for the matmul |
| `output_shape` | Original output shape (before scatter) |
| `bias` | Optional bias |
| `result_scale` | Optional result scale |
| `out_dtype` | Output dtype |
| `use_fast_accum` | Whether to use fast accumulation |

Dispatches to `aten._scaled_mm.out`. Returns the reduce-scattered output shard with shape derived from `output_shape`, with dimension `orig_scatter_dim` divided by `world_size`.

### `fused_scaled_matmul_v2_reduce_scatter`

```python
fused_scaled_matmul_v2_reduce_scatter(
    A: Tensor,
    B: Tensor,
    A_scale: Tensor,
    B_scale: Tensor,
    recipe_a: ScalingType | str,
    recipe_b: ScalingType | str,
    reduce_op: str,
    orig_scatter_dim: int,
    scatter_dim_after_maybe_reshape: int,
    group_name: str,
    output_shape: list[int],
    bias: Tensor | None = None,
    result_scale: Tensor | None = None,
    out_dtype: dtype | None = None,
    use_fast_accum: bool = False,
) -> Tensor
```

Same behavior as `fused_scaled_matmul_reduce_scatter`, but takes explicit `ScalingType` recipes and dispatches to `aten._scaled_mm_v2.out`. Required for Block FP8 and MXFP8 recipes. Block-wise recipes require `scatter_dim_after_maybe_reshape=0`; `BlockWise128x128` additionally requires the reduce-scatter dim to be divisible by `128 * world_size`. Non-conforming cases fall back to the plain path.

## End-to-End Example

```python
import torch
import torch.distributed as dist
from deep_symm.async_tp import (
    ScalingType,
    fused_all_gather_matmul,
    fused_all_gather_scaled_matmul_v2,
    fused_matmul_reduce_scatter,
)

# --- Initialization ---
dist.init_process_group(backend="xccl")
rank = dist.get_rank()
world_size = dist.get_world_size()
torch.xpu.set_device(rank)
device = f"xpu:{rank}"
group = dist.group.WORLD
group_name = group.group_name

# --- Parameters ---
M = 4096          # global sequence length
K = 4096          # input dimension
N = 4096          # output dimension
M_local = M // world_size

# --- Column Parallel Linear: all-gather A, then matmul ---
A_shard = torch.randn(M_local, K, device=device, dtype=torch.bfloat16)
B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

# Plain fused all-gather + matmul.
output = fused_all_gather_matmul(
    A_shard, B, gather_dim=0, group_name=group_name,
)
# output: [M, N]

# Same op, but also emit the gathered A tensor (useful when a follow-up
# op — e.g. an attention QKV projection — needs the full A). Only supported
# for gather_dim=0.
gathered_A, output = fused_all_gather_matmul(
    A_shard, B, gather_dim=0, group_name=group_name,
    return_A=True,
)
# gathered_A: [M, K], output: [M, N]

# --- Column Parallel Linear with Block FP8 activations ---
A_fp8 = torch.randn(M_local, K, device=device).to(torch.float8_e4m3fn)
B_fp8 = torch.randn(N, K, device=device).to(torch.float8_e4m3fn).T
# 1x128 block scales for both A and B.
A_scale = torch.ones(M_local, K // 128, device=device, dtype=torch.float32)
B_scale = torch.ones(K // 128, N // 128, device=device, dtype=torch.float32)

output = fused_all_gather_scaled_matmul_v2(
    A_fp8, B_fp8, A_scale, B_scale,
    recipe_a=ScalingType.BlockWise1x128,
    recipe_b=ScalingType.BlockWise128x128,
    gather_dim=0,
    group_name=group_name,
    out_dtype=torch.bfloat16,
)
# output: [M, N] in bfloat16

# Same op with return_A=True: also emit the gathered A and its gathered
# A_scale so a downstream scaled op can reuse them (sharded scale layouts
# are gathered through the same pipelined ring at no extra cost).
gathered_A, gathered_A_scale, output = fused_all_gather_scaled_matmul_v2(
    A_fp8, B_fp8, A_scale, B_scale,
    recipe_a=ScalingType.BlockWise1x128,
    recipe_b=ScalingType.BlockWise128x128,
    gather_dim=0,
    group_name=group_name,
    out_dtype=torch.bfloat16,
    return_A=True,
)
# gathered_A: [M, K], gathered_A_scale: [M, K // 128], output: [M, N]

# --- Row Parallel Linear: matmul, then reduce-scatter ---
A_full_local = torch.randn(M, K, device=device, dtype=torch.bfloat16)
B_row = torch.randn(K, N, device=device, dtype=torch.bfloat16)

output_shard = fused_matmul_reduce_scatter(
    A_full_local, B_row,
    reduce_op="sum",
    scatter_dim=0,
    group_name=group_name,
)
# output_shard: [M/world_size, N]

dist.destroy_process_group()
```
