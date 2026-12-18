
# MOE TP — Tensor Parallelism Fusion for MoE

## Feature Description

MOE TP provides two fused operators built on symmetric memory for the MoE forward pass in Tensor Parallelism scenario with prefill stage:

1. **Allgather + Local Permute Fusion** — All-gathers hidden states from each rank via symmetric memory, and simultaneously permutes tokens by expert assignment into an expert-centric layout. The entire process is completed within a single fused operator, avoiding intermediate tensor allocation and redundant memory copies.

2. **Unpermute + Reduce-Scatter Fusion** — After expert computation, unpermutes the expert-centric output back to token order, applies weighted sum, and reduce-scatters so each rank receives only its own token subset.


## Python API

```python
from deep_symm.moe_tp import SymmBuffer, SymmHandle
```

### `SymmBuffer`

```python
SymmBuffer(
    group: dist.ProcessGroup,
    num_max_tokens_per_rank: int,
    hidden: int,
    num_topk: int,
    combine_reduce_type: torch.dtype = torch.bfloat16,
    dispatch_scale_dtype: torch.dtype = torch.float32,
    dispatch_group_size: int = None,
)
```

The fused dispatch and combine paths can independently select staged, ring
push, or ring pull at process startup:

| Environment variable | `0` | `push` (also `1`) | `pull` | Default |
|---|---|---|---|---|
| `FUSION_RING_DISPATCH` | Staged allgather + permute | Ring push | Ring pull | `push` at 8 ranks, otherwise `pull` |
| `FUSION_RING_COMBINE` | Staged unpermute + copy-engine pulls + reduce | Ring push | Ring pull | `push` at 8 ranks, otherwise `pull` |

For example, to use both pull kernels with 4 ranks:

```bash
FUSION_RING_DISPATCH=pull FUSION_RING_COMBINE=pull \
  mpirun -n 4 python -u tests/test_symm_buffer_fusion_perf.py
```

The legacy boolean spellings (`true/false`, `yes/no`, `on/off`) remain
supported; enabled means ring push. An invalid value raises `ValueError`.
The native ops `ring_allgather`, `ring_reduce_scatter`,
`ring_allgather_permute`, and `ring_reduce_scatter_unpermute` each accept a
trailing `algorithm="push"` or `"pull"` argument (default `"push"`).
There are no separately registered pull ops; the fused allgather op is named
`ring_allgather_permute`, not `ring_allgather_permute_push`.
Only ring push kernels use 16-byte LSC remote stores. They always use the `WB`
store cache policy (L1 write-back/L3 cached).

| Parameter | Description |
|-----------|-------------|
| `group` | `torch.distributed` process group |
| `num_max_tokens_per_rank` | Maximum number of tokens per rank |
| `hidden` | Logical hidden width used by combine/input-output tensors |
| `num_topk` | Number of top-k experts per token |
| `combine_reduce_type` | Data type used by combine-stage reduction and combine-stage symmetric-memory sizing (default: `bfloat16`) |
| `dispatch_scale_dtype` | Data type for the per-group quantization scale. Must be `torch.float32` **or** `torch.float8_e8m0fnu` (default: `float32`). `float8_e8m0fnu` is the OCP MX exponent format used by MXFP8 / MXFP4 |
| `dispatch_group_size` | Quantization group size in logical elements — the number of hidden elements sharing one scale entry. `scale_cols = ceil(hidden / dispatch_group_size)`. When `None` (default) the FP8/MX scale path is disabled (`scale_cols = 0`) |

### `SymmHandle`

```python
@dataclass
class SymmHandle:
    scatter_idx: torch.Tensor         # [num_tokens, topk] int32 (expert-relative)
    global_topk_weights: torch.Tensor # [num_tokens, topk] float32
    num_tokens_per_rank: int
    global_topk_idx: torch.Tensor     # [num_tokens, topk] int32
    rows_per_expert: torch.Tensor     # [num_experts] int32
    abs_scatter_idx: torch.Tensor     # [num_tokens, topk] int32 (absolute)
    num_experts: int
    global_scale: torch.Tensor | None   # [num_tokens, scale_cols] float32
    permuted_scale: torch.Tensor | None # [num_tokens * topk, scale_cols] float32
```

Returned by `allgather_local_permute_fusion` and passed to `unpermute_reducescatter_fusion`; the caller does not need to manage intermediate state manually.

## Key Methods

### `SymmBuffer.allgather_local_permute_fusion`

```python
sbuf.allgather_local_permute_fusion(
    hidden_shard: torch.Tensor,        # [num_tokens_per_rank, hidden]
    topk_idx: torch.Tensor,            # [num_tokens_per_rank, topk] int32
    topk_weights: torch.Tensor,        # [num_tokens_per_rank, topk] float32
    num_experts: int,
    remap_hidden_states: torch.Tensor, # [num_tokens * topk, hidden] pre-allocated output
) -> tuple[torch.Tensor, SymmHandle]
```

Performs fused allgather + permute:
1. Writes `hidden_shard`, `topk_idx`, `topk_weights` to symmetric memory
2. Computes global scatter_idx, rows_per_expert, and absolute scatter_idx via the `notify_dispatch_v2_abs` kernel
3. Writes hidden states from each rank to `remap_hidden_states` by expert assignment via the `allgather_permute` kernel

Returns `(remap_hidden_states, handle)`.

### `SymmBuffer.allgather_local_permute_fusion_with_scale`

```python
sbuf.allgather_local_permute_fusion_with_scale(
    hidden_shard: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    remap_hidden_states: torch.Tensor,
    scale: torch.Tensor,               # [num_tokens_per_rank, scale_cols] float32
    permuted_scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, SymmHandle]
```

When provided, `permuted_scale_out` must be a contiguous
`[num_tokens * topk, scale_cols]` tensor with the configured scale dtype. The
buffer is cleared and reused instead of allocating a new output each call.

Returns:
- `remap_hidden_states`: `[num_tokens * topk, hidden]`
- `permuted_scale`: `[num_tokens * topk, scale_cols]`
- `handle`: includes both `global_scale` and `permuted_scale`

### `SymmBuffer.unpermute_reducescatter_fusion`

```python
sbuf.unpermute_reducescatter_fusion(
    expert_output: torch.Tensor,           # [num_tokens * topk, hidden]
    handle: SymmHandle,                    # from allgather_local_permute_fusion
    output: torch.Tensor,                  # [num_tokens_per_rank, hidden]
    split_first: int = 4,
    return_recv_hook: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, Callable[[], None]]
```

Performs fused unpermute + reduce-scatter. The staged path (`FUSION_RING_COMBINE=0`):
1. For step `s = 1 .. W-1`, unpermutes the rows of rank `(r + s) % W` into this rank's symmetric-memory slot for that rank, barriers, and pulls the slot rank `(r - s) % W` filled for this rank with a D2D copy on a side stream (copy engine), while the next step's unpermute runs. With at least 1024 tokens per rank the first step is cut into `split_first` (1..4) row pieces so that the first pull starts earlier
2. Unpermutes the local chunk straight into `output`
3. Sums the received partial results into `output`. With two ranks each pulled piece is added as soon as it lands

With `return_recv_hook=True` the call returns `(output, hook)` after step 2.
Work enqueued on the current stream before `hook()` is called (e.g. the MoE
shared experts) runs while the pulls are in flight; `hook()` does step 3, and
`output` is complete once it has run. This is DeepEP's `return_recv_hook`.

The ring paths return a hook that does nothing and ignore `split_first`.

Returns `output`, or `(output, hook)` with `return_recv_hook=True`.

Notes:
- Combine only supports `float16` and `bfloat16`.
- `split_first` must be the same on every rank.
- Call the hook on the stream that issued the combine, before the next combine.
- The staged path keeps a local receive buffer of `num_ranks * num_max_tokens_per_rank * hidden` elements.

## End-to-End Example

```python
import torch
import torch.distributed as dist
from deep_symm.moe_tp import SymmBuffer

# --- Initialization ---
dist.init_process_group(backend="xccl")
rank = dist.get_rank()
world_size = dist.get_world_size()
torch.xpu.set_device(rank)
device = f"xpu:{rank}"
group = dist.group.WORLD

# --- Parameters ---
num_tokens_per_rank = 2048
hidden = 2048
num_topk = 8
num_experts = 128
num_tokens = num_tokens_per_rank * world_size

# --- Create SymmBuffer ---
sbuf = SymmBuffer(
    group=group,
    num_max_tokens_per_rank=num_tokens_per_rank,
    hidden=hidden,
    num_topk=num_topk,
)

# --- Simulated inputs ---
hidden_shard = torch.randn(
    num_tokens_per_rank, hidden, device=device, dtype=torch.bfloat16
)
topk_idx = torch.randint(
    0, num_experts, (num_tokens_per_rank, num_topk), device=device, dtype=torch.int32
)
topk_weights = torch.rand(
    num_tokens_per_rank, num_topk, device=device, dtype=torch.float32
)
topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)

# --- Step 1: Allgather + Permute ---
remap = torch.empty(
    num_tokens * num_topk, hidden, device=device, dtype=torch.bfloat16
)
remap, handle = sbuf.allgather_local_permute_fusion(
    hidden_shard=hidden_shard,
    topk_idx=topk_idx,
    topk_weights=topk_weights,
    num_experts=num_experts,
    remap_hidden_states=remap,
)
# remap: [num_tokens * topk, hidden] expert-centric layout

# --- Step 2: Expert FFN (placeholder) ---
expert_output = remap  # replace with actual expert computation in practice

# --- Step 3: Unpermute + Reduce-Scatter ---
output = torch.zeros(
    num_tokens_per_rank, hidden, device=device, dtype=torch.bfloat16
)
output = sbuf.unpermute_reducescatter_fusion(
    expert_output=expert_output,
    output=output,
    handle=handle,
)
# output: [num_tokens_per_rank, hidden] each rank gets its own token output

dist.destroy_process_group()
```

## Supported Quantization Formats

`SymmBuffer.allgather_local_permute_fusion_with_scale` supports four dispatch quantization schemes. The permute is a byte-copy so any hidden dtype in the kernel dispatch list works; the scale must be `float32` or `float8_e8m0fnu` as validated in the C++ kernels.

The scaling-type names used below follow PyTorch's `torch.nn.functional.ScalingType`.
PyTorch exposes this enum from C++ as `torch._C._ScalingType` in
[`torch/csrc/Module.cpp`](https://github.com/pytorch/pytorch/blob/main/torch/csrc/Module.cpp#L3121).
DeepSymm does not accept the enum directly: select the equivalent scaling layout
through `dispatch_scale_dtype` and `dispatch_group_size`.

Comparison at logical `hidden = 4096`:

| Scheme | PyTorch `ScalingType` | `hidden` arg | `hidden_shard.dtype` | `dispatch_scale_dtype` | `dispatch_group_size` | `scale_cols` | Logical elements / scale |
|---|---|---|---|---|---|---|---|
| Plain FP8 (per-token) | `RowWise` | 4096 | `float8_e4m3fn` / `e5m2` | `float32` | 4096 | 1 | 4096 |
| Block FP8 (DeepSeek-style) | `BlockWise1x128` | 4096 | `float8_e4m3fn` / `e5m2` | `float32` | 128 | 32 | 128 |
| MXFP8 (OCP MX) | `BlockWise1x32` | 4096 | `float8_e4m3fn` / `e5m2` | `float8_e8m0fnu` | 32 | 128 | 32 |
| MXFP4 (OCP MX, packed 2-per-byte) | `BlockWise1x32` | 4096 | `float4_e2m1fn_x2` | `float8_e8m0fnu` | 32 | 128 | 32 |

Key rules:
- **Packed FP4 dispatch**: `torch.float4_e2m1fn_x2` reports `element_size() == 1` and stores 2 logical FP4 values per element. `hidden` remains the logical width; only FP4 dispatch tensors (`hidden_shard` and `remap_hidden_states`) use packed-byte width (`hidden / 2`).
- **Combine uses `hidden`**: `expert_output.shape[1]` and combine `output.shape[1]` use the full logical hidden width. `unpermute_reducescatter_fusion` only accepts `float16` / `bfloat16`; FP8 / FP4 dispatch results must be dequantized before combine.
- A single `SymmBuffer` instance binds one `(dispatch_scale_dtype, dispatch_group_size)` combination. To run multiple quantization formats concurrently, construct one `SymmBuffer` per format (they share the same underlying symmetric workspace when constructed on the same process group).

### Example: Block FP8 (`group_size = 128`)

```python
import torch
from deep_symm.moe_tp import SymmBuffer

hidden = 4096
dispatch_group_size = 128
scale_cols = hidden // dispatch_group_size  # 32

sbuf = SymmBuffer(
    group=dist.group.WORLD,
    num_max_tokens_per_rank=num_tokens_per_rank,
    hidden=hidden,
    num_topk=num_topk,
    combine_reduce_type=torch.bfloat16,
    dispatch_scale_dtype=torch.float32,
    dispatch_group_size=dispatch_group_size,
)

hidden_shard = torch.empty(num_tokens_per_rank, hidden, device=device, dtype=torch.float8_e4m3fn)
scale        = torch.empty(num_tokens_per_rank, scale_cols, device=device, dtype=torch.float32)
remap        = torch.empty(num_tokens * num_topk, hidden, device=device, dtype=torch.float8_e4m3fn)

remap, permuted_scale, handle = sbuf.allgather_local_permute_fusion_with_scale(
    hidden_shard=hidden_shard,
    topk_idx=topk_idx,
    topk_weights=topk_weights,
    num_experts=num_experts,
    remap_hidden_states=remap,
    scale=scale,
)
```

Plain FP8 (per-token) uses the same code with `dispatch_group_size = hidden` → `scale_cols = 1`.

### Example: MXFP8 (`group_size = 32`, e8m0 scale)

```python
hidden = 4096
dispatch_group_size = 32
scale_cols = hidden // dispatch_group_size  # 128

sbuf = SymmBuffer(
    group=dist.group.WORLD,
    num_max_tokens_per_rank=num_tokens_per_rank,
    hidden=hidden,
    num_topk=num_topk,
    combine_reduce_type=torch.bfloat16,
    dispatch_scale_dtype=torch.float8_e8m0fnu,   # 1-byte MX exponent
    dispatch_group_size=dispatch_group_size,
)

hidden_shard = torch.empty(num_tokens_per_rank, hidden, device=device, dtype=torch.float8_e4m3fn)
scale        = torch.empty(num_tokens_per_rank, scale_cols, device=device, dtype=torch.float8_e8m0fnu)
remap        = torch.empty(num_tokens * num_topk, hidden, device=device, dtype=torch.float8_e4m3fn)

remap, permuted_scale, handle = sbuf.allgather_local_permute_fusion_with_scale(
    hidden_shard=hidden_shard, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=num_experts, remap_hidden_states=remap, scale=scale,
)
```

### Example: MXFP4 (packed FP4 hidden, e8m0 scale)

MXFP4 packs two 4-bit values per byte via `torch.float4_e2m1fn_x2`. `SymmBuffer.hidden` and `dispatch_group_size` stay logical, while FP4 dispatch tensors use packed-byte width:

```python
logical_hidden      = 4096
packed_hidden       = logical_hidden // 2                     # 2048 packed bytes
dispatch_group_size = 32
scale_cols          = logical_hidden // dispatch_group_size   # 128

sbuf = SymmBuffer(
    group=dist.group.WORLD,
    num_max_tokens_per_rank=num_tokens_per_rank,
    hidden=logical_hidden,
    num_topk=num_topk,
    combine_reduce_type=torch.bfloat16,
    dispatch_scale_dtype=torch.float8_e8m0fnu,
    dispatch_group_size=dispatch_group_size,
)

hidden_shard = torch.empty(
    num_tokens_per_rank, packed_hidden, device=device, dtype=torch.float4_e2m1fn_x2,
)
scale = torch.empty(
    num_tokens_per_rank, scale_cols, device=device, dtype=torch.float8_e8m0fnu,
)
remap = torch.empty(
    num_tokens * num_topk, packed_hidden, device=device, dtype=torch.float4_e2m1fn_x2,
)

remap, permuted_scale, handle = sbuf.allgather_local_permute_fusion_with_scale(
    hidden_shard=hidden_shard, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=num_experts, remap_hidden_states=remap, scale=scale,
)

expert_output = torch.empty(
    num_tokens * num_topk, logical_hidden, device=device, dtype=torch.bfloat16,
)
output = torch.empty(
    num_tokens_per_rank, logical_hidden, device=device, dtype=torch.bfloat16,
)
sbuf.unpermute_reducescatter_fusion(expert_output, handle, output)
```

> **Note for collective reference paths**: `torch.distributed.all_gather_into_tensor` (XCCL backend) does not accept `float4_e2m1fn_x2` or `float8_e8m0fnu` directly. When building CPU/collective reference tensors for these formats, reinterpret them as `torch.uint8` (`t.view(torch.uint8)`) before the collective and view back afterwards — the payload is byte-identical.
