# deep_symm.mega

Xe3 (CRI) expert-parallel MoE. The full decode forward (`*_mega_moe`) runs
dispatch, L1 + SwiGLU, L2 and the weighted combine back to the source ranks.
Weights are MXFP4 (or BF16 for `bf16_bf16_mega_moe`);
activations are FP8 (e4m3, per-32 UE8M0 scales), MXFP4 or BF16 (quantized to
MXFP4 inside the kernel).

Build (adds the `deep_symm.mega._C` extension and `deep_symm.mega._C_l2x_w4a8`, the fused
L2 + unpermute + combine for W4A8 (`fp8_fp4_mega_moe`), linked with IGC `DisableRecompilation`):

```bash
DEEPSYMM_ENABLE_MEGA_MOE=1 python setup.py build_ext --inplace
```

`XE3_AOT_TARGETS` selects the device (default `cri,cri-a0`). CUTLASS-SYCL comes
from the `third-party/sycl-tla` submodule; `SYCL_TLA_DIR` overrides it.

## Usage

```python
from deep_symm.mega import SymmBuffer, fp8_fp4_mega_moe

buffer = SymmBuffer(group, num_experts, tokens_per_rank, topk, hidden, intermediate,
                    mma_type="fp8xfp4")
# This rank's experts: L1 (w [E_local, 2I, H/2], sf [E_local, 2I, H/32]),
# L2 (w [E_local, H, I/2], sf [E_local, H, I/32]); MXFP4 with UE8M0 scales.
l1, l2 = ..., ...
l1_weights = ...                                       # prepacked L1 (w, sf)
l2_weights = ...                                       # prepacked L2 (w, sf)

buffer.x[:tokens].copy_(x_fp8)               # float8_e4m3fn [tokens, H]
buffer.x_sf[:tokens].copy_(x_sf)             # int32 [tokens, H / 128], 4 UE8M0 per int32
buffer.topk_idx[:tokens].copy_(expert_ids)   # int32 [tokens, topk], -1 = unused slot
buffer.topk_weights[:tokens].copy_(weights)  # fp32 [tokens, topk]

y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=buffer.device)
status = fp8_fp4_mega_moe(y, l1_weights, l2_weights, buffer)  # GPU int32, 0 = OK

buffer.destroy()                             # collective
```

`fp4_fp4_mega_moe` (MXFP4 `x` `[tokens, H/2]` uint8 + `x_sf`) takes the same
arguments with a buffer of `mma_type="fp4xfp4"` (use `"fp4xfp4"` in the L2
transform). `bf16_bf16_mega_moe` uses real BF16 `x` and BF16 weights from
`transform_weights_for_mega_moe(l1, l2)` (see below). `group` is an initialized
process group; set this process's XPU first. Shared experts are not supported.

## API

### `SymmBuffer(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, num_shared_experts=0, mma_type="fp8xfp4", activation="swiglu")`

Owns the symmetric input buffer and the routing state. Constructed
collectively. `num_experts` must be divisible by the group size, and `hidden`
and `intermediate_hidden` by 8. `mma_type` is `"bf16xbf16"`, `"fp8xfp4"`
or `"fp4xfp4"`; the last two additionally require `hidden % 128 == 0` and
`intermediate_hidden % 16 == 0`. `num_shared_experts` is 0 or 1 and is used
only by `*_mega_moe`. `num_max_tokens_per_rank` is a maximum that
only sizes the buffer (rounded up to 256); routing and capacity-sized
intermediates are allocated once at construction.

Attributes:

| Name | Shape / dtype | Meaning |
|---|---|---|
| `x` | `[num_max_tokens_per_rank, hidden]` BF16; `float8_e4m3fn` for `fp8xfp4`; uint8 `[.., hidden / 2]` (two e2m1, low nibble = even K) for `fp4xfp4` | Local input tokens, readable by all ranks. |
| `x_sf` | `[num_max_tokens_per_rank, hidden / 128]` int32 (`None` for `bf16xbf16`) | Per-32 UE8M0 scales of `x`, four bytes packed per int32 (DeepGEMM layout). |
| `topk_idx` | `[num_max_tokens_per_rank, num_topk]` int32 | Expert ids per token; `-1` marks an unused slot. |
| `topk_weights` | `[num_max_tokens_per_rank, num_topk]` FP32 | Routing weights, used by `*_mega_moe`. |
| `l1_acts` | `[rows, intermediate_hidden]` BF16 | L1 + SwiGLU output (valid rows: `sum(counts)`). |

`rows` is the number of (token, expert) pairs routed to this rank's local
experts. Rows are compact and expert-major: local experts in order, with no
per-expert padding.

- Routing runs on the device inside each entry point (`_route()`): every rank
  publishes `topk_idx` in the symmetric buffer, signals peers with tagged
  flags, then two NotifyDispatch-style kernels build the tables: a count
  kernel (up to 32 work-groups, 256 source tokens per chunk) reads every
  token's `topk_idx` row from its rank and writes per-chunk expert
  histograms; a rows kernel (one work-group per chunk) scans them and writes
  counts, `indices`, `sf_index`, duplicate chains and the owner list
  (`owner_rows[0]` = count). Rows of an expert are ordered by (rank, token). All
  ranks must call the entry points the same number of times, and must sync
  ranks before rewriting `x`/`topk_idx` of a previous call.
- `destroy()`: collective. Waits for local GPU work and releases the buffer.

`get_symm_buffer_for_mega_moe(...)` is a thin constructor wrapper.

### Weight prepacking

L1 weights are packed e2m1 `[E_local, 2I, H/2]` (gate rows before up) with UE8M0
scales `[E_local, 2I, H/32]`, prepacked for the W4A8 kernel.
L2 weights are packed e2m1 `[E_local, H, I/2]` with scales `[E_local, H, I/32]`
and must be prepacked for the L2 grouped GEMM (`I % 64 == 0`, `H % 16 == 0`).

BF16 weights (`bf16xbf16`): `transform_weights_for_mega_moe(l1, l2)` takes L1
`[E_local, 2I, H]` and L2 `[E_local, H, I]`, transposes them to dense-N
`[E_local, H, 2I]` and `[E_local, I, H]` and returns `(l1, l2)`; `I` and `H`
must be divisible by 8.

### `fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, shared_l1_weights=None, shared_l2_weights=None, cumulative_local_expert_recv_stats=None, recipe=(1, 1, 32), activation="swiglu", activation_clamp=None, fast_math=True) -> Tensor`

Full routed MoE, DeepGEMM argument order, composed of three stages:

1. Fused dispatch + L1 + SiLU*up kernel (`fp8xfp4`: FP8 activations, MXFP4 weights).
2. `quantize_l2_acts` quantizes the SiLU output per 32-element block to MXFP8
   (E4M3) and, for `fp4_fp4_mega_moe`, to MXFP4 (E2M1), with UE8M0 scales
   written in the layout the L2 GEMM expects.
3. `l2_forward_quant`: W4A8 / MXFP4W2 grouped GEMM (greedy kernel) for L2, then the
   weighted combine returns the partial sums to the source ranks.

`y` is contiguous BF16 `[tokens, hidden]`, `1 <= tokens <= num_max_tokens_per_rank`.
Inputs are read from `sym_buffer.x`, `x_sf`, `topk_idx` and `topk_weights`.
Only `recipe=(1, 1, 32)`, `swiglu` and `fast_math=True` are supported. Shared
experts, `activation_clamp` and receive statistics are not supported and raise
`NotImplementedError`. The first call per token count allocates scratch; later
calls do no host synchronization. Test: `tests/mega/test_mega_moe.py [--mma-type {all,fp8xfp4,fp4xfp4}]`.

- `fp4_fp4_mega_moe(...)`: same, with MXFP4 activations (`mma_type="fp4xfp4"`).
- `bf16_bf16_mega_moe(y, l1_weights, l2_weights, sym_buffer, ...)`: BF16 `x`
  and BF16 weights (`l1` `[E_local, H, 2I]`, `l2` `[E_local, I, H]`,
  `mma_type="bf16xbf16"`). Runs dispatch + L1 + SiLU*up in one kernel, a BF16
  grouped GEMM for L2, then the weighted combine. No shared
  experts, receive stats or `activation_clamp`. Fill only `y.size(0)`
  rows of `x` / `topk_idx` / `topk_weights`.

Combine is deterministic given a fixed routing; there are no FP32 atomics on `y`.

The first `I` output rows/columns of L1 are gate, the last `I` are up; this is not
DeepGEMM's interleaved layout.

## Synchronization

Kernel calls are asynchronous and contain no cross-rank barrier. Synchronize
all ranks before overwriting `x`, `x_sf`, `topk_idx` or `topk_weights`, or before `destroy()`-ing or
reusing the symmetric storage.
