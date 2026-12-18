# Ring Attention

## Feature Description

DeepSymm Ring Attention computes attention over sequence blocks distributed
across Intel Xe3 XPU ranks without gathering the full K/V sequence on every
device. Each rank keeps its local Q/K/V block, circulates K/V blocks through
the IPC ring, and merges each attention round into the output and log-sum-exp
accumulator.

The public distributed entry point is
`deep_symm.ring_attn.ring_attn_ipc_forward`. It is intended for non-causal,
inference-only attention within one node.

## Design

The Ring Attention compute kernels and IPC transport are intentionally
decoupled:

- Attention kernels operate on local Q/K/V blocks and merge each round into the
    running output and log-sum-exp state.
- IPC transport independently manages peer mappings, copy-engine transfers,
    synchronization, buffering, and payload lifetime. It uses a POSIX
    shared-memory and futex-based control plane for handle exchange, ready/free
    ticket synchronization, and buffer lifecycle management. DeepSymm adapts
    the barrier-free IPC push design from SYCL-TLA for its C++/Python runtime.
- Neither layer embeds assumptions about the other's implementation, allowing
    compute kernels and transfer strategies to evolve independently.
- The Python interface composes both layers into `ring_attn_ipc_forward`,
    providing one distributed Ring Attention API.
- Lower-level round and IPC operations remain available for testing,
    benchmarking, and alternative orchestration.
- This separation keeps communication outside the attention kernel while
    preserving a simple end-to-end user interface.

### Compute Kernel Sources

Each ring round uses the compute implementation selected by its precision.

| Precision | Source implementation |
|-----------|-----------------------|
| `fp8_mixed` | SageAttention v3 hybrid |
| `fp8_mixed_hmt` | SageAttention v3 hybrid HMT producer with the same prepared-attention consumer as `fp8_mixed` |
| `mxfp4` | SageAttention v3 pure (including transposed-QK panel-format ring hop kernel) |
| `mxfp4_hmt` | Pure MXFP4 consumer with the shared normalized-HMT MXFP4 Q/K producer and unrotated MXFP4 V |
| `fp8`, `bf16` | [Intel SYCL-TLA Flash Attention v2 collectives](https://github.com/intel/sycl-tla/tree/main/applications/flash_attention_v2/collective) |
| `mxfp8` | SageAttention v2 |
| `phhybrid` | Per-head hybrid attention |

DeepSymm adapts these reference kernels for ring execution by accepting the
running output and log-sum-exp (LSE) state from earlier rounds. Each round
updates that state with a numerically stable online softmax, allowing attention
over the next K/V block to be merged without materializing or gathering the
full sequence.

These references cover the attention compute implementations. The Ring
Attention transport and distributed orchestration are maintained separately in
DeepSymm as described above.

DeepSymm's pure MXFP4 includes BF16-score panel scheduling, long-KV loop
optimizations, and a transposed-QK (`tqk`) panel-format hop kernel. In the
non-TQK BF16-score path, the next panel's QK is computed after this panel's PV,
with bit-identical results. With at least 512 valid keys, the K loop starts
with a pass whose running maximum is fixed at the first panel's row maximum
(no accumulator rescale, raw-score producer). A 16-row subgroup whose scores
leave the range in which that is exact restarts with the general steps. Calls
with LSE (ring blocks, merges) take the pass too; their LSE differs from the
general steps' by the rounding of the weights against the fixed basis.

On Xe3 devices with PCI device ID `0x674c`, the fixed-max pass runs two panels
per loop trip from 1024 valid keys, with bit-identical results. Set
`DEEPSYMM_SAGE_V3_PAIR=1` or `DEEPSYMM_SAGE_V3_PAIR=0` to force this two-panel
pass on or off on any device at that threshold. The variable is read on every
eligible call and does not affect the TQK kernel. Below 512 valid keys, the
fixed-max pass is not used.

With BF16 scores and at least 512 valid keys, the one-call
`attn_mxfp4(q, k, v)` path without `valid_kv_len` and the internal mapped path
used by `phhybrid` main heads and ring rounds store K and V as register images
of the long-KV loads (one 16-row x 64-byte block load per 1 KB). Their K/V
buffers never leave the call. `DEEPSYMM_SAGE_V3_KV_IMAGE=0` keeps either path on
the non-panel prepared layout (A/B switch). The two layouts produce
bit-identical output.

For prepared `mxfp4` calls (`quantize_mxfp4` / `quantize_mxfp4_into` and
`ring_attn_ipc_forward(..., precision="mxfp4")`), K/V blocks of at least 1024
rows (including rows masked by `valid_kv_lens`) with BF16 scores and the UOS
scale rule enabled use the transposed-QK panel format (64-key VNNI panels for
K and $V^T$ with identical buffer sizes) and the transposed-QK FMHA kernel by
default. In multi-rank TQK calls using DeepSymm's default MXFP4 quantizer,
local Q quantization is fused into the first non-empty round's kernel. Set
`DEEPSYMM_MXFP4_TQK=0` across all ranks to keep prepared MXFP4 calls on the
non-panel MMA-derived layout and kernel, or set `DEEPSYMM_MXFP4_FUSE_Q=0` to
quantize Q during preparation instead of fusing it.
`mxfp4_hmt`, `phhybrid`, one-call `attn_mxfp4` without `valid_kv_len`, and
externally quantized MXFP4 tensors always use the non-panel layout.

BF16 scores are the default for DeepSymm's pure MXFP4 engine. Set
`DEEPSYMM_SAGE_V3_BF16_SCORES=0` to select the FP32-score kernels. BF16 scores
have about three fewer mantissa bits before the row maximum. Both kernels are
compiled, and the native bridge reads the variable on every call. It must not
change between `quantize_mxfp4` /
`quantize_mxfp4_into` (or their HMT counterparts) and the prepared-attention
calls consuming those V buffers: the prepacked V key order and panel-format
selection depend on the mode. All ring ranks and external producers must agree
on it; regenerate old prepared V buffers.

Ordinary pure-MXFP4 Q/K/V use the UOS scale rule (mantissa threshold 104,
Qmax 7.25) by default. Set
`DEEPSYMM_MXFP4_QKV_UOS=0` to select the standard MXFP4 rule (threshold 64,
Qmax 6) for ordinary Q/K and V; BF16-score and image V keep their UOS recipe
because it is part of their prepared-layout contract. The native bridge reads
the variable on every call. All ring ranks must agree on it, and switching it
changes the prepared Q/K/V scale bytes, so regenerate prepared buffers.

### HMT producer

`fp8_mixed_hmt` and `mxfp4_hmt` are opt-in quantization backends. Before MXFP4
quantization, both apply the same normalized 128-point Hadamard transform to
each Q and K head-dimension row:

```text
Q' = Q H / sqrt(128)
K' = K H / sqrt(128)
```

Because the normalized Hadamard matrix is orthogonal, the unquantized dot
product is preserved: `Q' K'^T = Q K^T`. The rotation reduces Q/K outliers
before MXFP4 quantization. V is not rotated: it remains MXFP8 E4M3 in
`fp8_mixed_hmt` and prepacked MXFP4 E2M1 in `mxfp4_hmt`.

HMT and MXFP4 encoding are fused into one cooperative Q/K producer kernel.
Four consecutive work-items own one D=128 row: five FWHT stages run locally on
32 FP32 values per work-item and two stages exchange values across the four
work-items. The kernel uses a work-group size of 256, SIMD32, and 128 GRFs.

The common finite-value path directly applies the exact composed
FP32-to-BF16-to-E2M1 decision thresholds. It rounds only the group maximum to
BF16 instead of materializing 32 rounded values. Non-finite values and scale or
top-code boundary cases fall back, as a whole group, to the original BF16 RNE
encoder. The threshold path has been validated byte-for-byte against that
reference encoder for Q, K, V, and all three scale payloads.

Each HMT producer emits the same six prepared-buffer types and shapes as its
corresponding non-HMT backend (`fp8_mixed` or `mxfp4`). Each mode reuses that
backend's prepared attention consumer, IPC transport, workspace, and
online-softmax merge implementation. The precision names remain distinct so
an unrotated producer cannot silently replace an HMT request.

There is no separate local `attn_fp8_mixed_hmt` API. Select the HMT producer
for distributed attention with
`ring_attn_ipc_forward(..., precision="fp8_mixed_hmt")`; its packed payloads
are consumed by the existing FP8-mixed attention implementation.

Advanced users can import the HMT producer interfaces directly from
`deep_symm.ring_attn.quantization`:

- `quantize_fp8_mixed_hmt`: allocate and produce all six prepared payloads.
- `quantize_fp8_mixed_hmt_into`: allocate Q payloads while writing K/V
    payloads into caller-provided ring buffers.
- `FP8_MIXED_HMT_QUANTIZATION`: the `MxQuantizationBackend` selected by
    `precision="fp8_mixed_hmt"`.

These low-level interfaces are not re-exported by `deep_symm.ring_attn`. No
legacy `attn_fp8_mixed_hmt_prepare*` aliases are provided; new code should use
the `quantize_*` names.

## Scope and Limitations

- Targets Intel Xe3 XPU.
- Supports non-causal attention.
- Builds against the
    [public SYCL-TLA repository](https://github.com/intel/sycl-tla),
    vendored as the `third-party/sycl-tla` submodule.
- Supported precisions are `bf16`, `fp8`, `fp8_mixed` (Q/K in MXFP4 and P/V in
    MXFP8), `fp8_mixed_hmt` (normalized HMT Q/K followed by the same mixed
    formats), `mxfp4`, `mxfp4_hmt` (normalized HMT Q/K followed by pure MXFP4
    Q/K/P/V formats), SageAttention V2 `mxfp8`, and per-head hybrid `phhybrid`.

All modes take contiguous BF16 Q/K/V tensors in `[B, S_local, H, D]` (NHD)
layout. `S_local` is the sequence block stored by the current rank.

| `precision` | Computation and transport | Additional constraints |
|-------------|---------------------------|------------------------|
| `"bf16"` | BF16 K/V transport and BF16 attention | Head dimension 64 or 128; GQA is supported |
| `"fp8"` | Per-tensor E4M3 Q/K/V with scalar scales | Head dimension 128; GQA is supported |
| `"fp8_mixed"` | MXFP4 Q/K and MXFP8 P/V with block scales | Batch size 1, MHA, head dimension 128 |
| `"fp8_mixed_hmt"` | Normalized HMT Q/K in MXFP4 and unrotated MXFP8 P/V with block scales | Batch size 1, MHA, head dimension 128 |
| `"mxfp4"` | MXFP4 Q/K/P/V with block scales | Batch size 1, MHA, head dimension 128 |
| `"mxfp4_hmt"` | Normalized HMT Q/K and unrotated MXFP4 P/V with block scales | Batch size 1, MHA, head dimension 128 |
| `"mxfp8"` | E4M3 Q/K/P/V with UE8M0 block scales, optional V smoothing and rh128 Q/K rotation | Batch size 1, MHA, head dimension 128 |
| `"phhybrid"` | BF16 K/V transport with per-hop K-amax outlier heads and quantized main heads | Batch size 1, MHA, head dimension 128, self-attention |

Current limitations:

- inference only; Q/K/V must not require gradients
- default softmax scale, `D ** -0.5`, only
- no dropout, sliding window, softcap, ALiBi, or joint tensors
- XPU ranks with IPC ring peer access

## Build Command

```bash
DEEPSYMM_ENABLE_RING_ATTN=1 \
XPU_AOT_TARGETS=cri \
MAX_JOBS=32 \
python3 setup.py build_ext --inplace --force
```

`setup.py` runs `git submodule update --init third-party/sycl-tla`
and builds against the pinned commit. To use another SYCL-TLA revision:

- `DEEPSYMM_SYCL_TLA_REF=<branch|tag|sha>` checks that ref out in the
  submodule after the sync, for example `DEEPSYMM_SYCL_TLA_REF=main`
  for the branch tip.
- `SYCL_TLA_DIR=/path/to/sycl-tla` builds against an
  existing checkout and skips the submodule.

The build produces a dedicated `deep_symm_ring_attn_cpp` extension (targeting
`XE3_AOT_TARGETS`, default `cri`, and transparently re-exported via
`deep_symm._C`) that includes the BF16, FP8, FP8 mixed, FP8 mixed HMT, MXFP4,
MXFP4 HMT, MXFP8 kernels, and IPC ring transport. Because it is built as a
separate CRI-only extension, multi-target builds such as
`XPU_AOT_TARGETS=cri,bmg` work out of the box. `DEEPSYMM_ENABLE_RING_ATTN`
defaults to on when `XPU_AOT_TARGETS` includes `cri` and to off otherwise;
`DEEPSYMM_ENABLE_RING_ATTN=0` skips building it. `setup.py` prints which one it
picked. If the extension was built without the feature, Ring Attention APIs
raise an error asking for `DEEPSYMM_ENABLE_RING_ATTN=1`.

## Python API

Use the merged attention and IPC interface from `deep_symm.ring_attn`:

| Function | Purpose |
|---|---|
| `ring_attn_ipc_forward` | Distributed ring attention across all supported precisions |
| `ring_attn_ipc_clear_cache` | Coordinated release of cached IPC resources |
| `ring_attn_ipc_transport_mode` | Report the selected IPC read/write mode |

### Per-head hybrid entry point

`phhybrid` (aliased `sageattn_phhybrid`) runs local attention with a runtime
split of the head axis: the `outlier_heads` heads with the largest K amax stay
in BF16, and the remaining `H - K` main heads run through a quantized engine.

```python
from deep_symm.ring_attn import phhybrid

out = phhybrid(
    q, k, v,
    tensor_layout="NHD",
    outlier_heads=2,
    main_head_method="v3_hybrid",   # "fp8" | "v3_pure" | "v3_hybrid"
    fp8_scale_mode="per_head",      # main_head_method="fp8" only
)
```

| `main_head_method` | Main-head operands |
|---|---|
| `"fp8"` | E4M3 Q/K/V, per-head (default) or per-tensor scales |
| `"v3_pure"` | MXFP4 Q/K/P/V |
| `"v3_hybrid"` | MXFP4 Q/K and MXFP8 P/V |

Outlier heads are chosen by K amax only (`outlier_mode="k"`). The former
Q-amax / QK selectors were removed: K-amax is the deployed selector, and Q has
its own valid sequence length, so reusing the ring's K valid length for a Q scan
was incorrect. `outlier_heads` defaults to 1 when `H > 1` and 0 when `H == 1`,
and must satisfy `0 <= outlier_heads < H`; the all-outlier configuration is not
supported because the native pipeline requires a non-empty main-head engine.
Selection may also be relative rather than a fixed count, via `dynamic_ratio`
with `dynamic_kmin`/`dynamic_kmax`.

`fallback_backend` selects how outliers are computed: `"mxfp8"` (default) uses
SageAttention V2 MXFP8 with randomized Hadamard Q/K rotation
(`fallback_qk_rotation="rh128"`) and V-mean smoothing (`fallback_smooth_v=True`)
over just the selected heads (requires self-attention `Sq == Skv`); `"bf16"`
uses the plain BF16 engine. The selected heads are packed into a compact BF16
buffer so one launch covers the whole outlier set, the same single-launch shape
the MXFP8 fallback and the quantized main-head engines use.

Outlier heads may be any subset of `[0, H)`. Each main-head engine takes a
compact slot-to-original-head map, so the quantizers read the source through
that map, one attention launch covers all main heads regardless of how
scattered they are, and the epilogue writes each head to its original position.
No gather, staging tensor, or host-side recombine is needed.

Q, K and V must be packed BF16 with `B=1` and `D=128`; HND and NHD are both
supported, and self-attention (`Sq == Skv`) is required.

#### Benchmarking `phhybrid`

The DeepSymm `phhybrid` benchmark uses synthetic inputs.

```bash
ZE_AFFINITY_MASK=0 python3 benchmarks/ring_attn/benchmark_phhybrid.py \
    --heads 40 --seq-length 75600 --tensor-layout NHD \
    --main-head-method v3_hybrid --fallback-backend bf16 --breakdown
```

`--breakdown` reports per-phase XPU kernel time across four phases: outlier
selection, main-head quantization, main-head FMHA, and outlier FMHA, each with
its own bandwidth or TOPS figure. That attribution relies on kernel names, so
it deliberately rejects the MXFP8 fallback (which stages and scatters) rather
than mis-binning it.

Other flags: `--compare-fallbacks` (BF16 vs MXFP8 outlier backend),
`--compare-sdpa` (torch SDPA baseline), `--check-accuracy` (independent CPU
FP32 oracle over sampled query rows), `--outlier-indices` for a scattered
outlier set, and `--json-output`.

`--use-hmt` and `--no-hmt` override the per-method default for Q/K Hadamard
rotation, and the header line prints the effective `hmt=` value. End-to-end
measurements cover selection, quantization, and both
attention paths; the `--breakdown` main FMHA measurement covers only the main
heads.

#### Multi-card ring scaling

In sequence-parallel ring attention, the sequence axis is partitioned across
ranks (`local_seq_len = global_seq_len // world_size`) while every rank holds
all `H` heads. For `phhybrid`, each rank independently selects its outlier
heads from each incoming K/V block via `phhybrid_ring_round` (or
`ring_attn_ipc_forward(..., precision="phhybrid")`). Ranks and rounds may pick
different outlier heads: every engine (`mxfp8` with `rh128` HMT, `bf16`, `fp8`,
`v3_pure`, `v3_hybrid`) reads and writes the shared `[B, H, Sq]` base-2 LSE and
BF16 output in the same `log2` domain, so a head that switches between outlier
and quantized main head across hops merges seamlessly. The main-head `hmt` flag
threads through `phhybrid_ring_round` unchanged, so the rotation applies per
ring hop exactly as it does on one card.

```bash
ZE_AFFINITY_MASK=0,1,2,3 python3 benchmarks/ring_attn/benchmark_ring_attn_ipc_phhybrid.py \
    --world-size 4 --global-seq-len 75600 --heads 40 --head-dim 128 --main-head-method all
```

### Distributed entry point

```python
from deep_symm.ring_attn import (
    ring_attn_ipc_clear_cache,
    ring_attn_ipc_forward,
)
```

```python
ring_attn_ipc_forward(
    process_group,
    q,
    k,
    v,
    softmax_scale=None,
    dropout_p=0.0,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    joint_tensor_key=None,
    joint_tensor_value=None,
    joint_strategy="front",
    reuse_ipc_cache=True,
    non_blocking_copy=False,
    return_softmax_lse=True,
    valid_kv_lens=None,
    precision="fp8",
    quantization_backend=None,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    value_mean=None,
    smooth_v=True,
    qk_rotation="auto",
    rotation_seed=42,
    outlier_heads=None,
    main_head_method=None,
    fp8_scale_mode="per_head",
    outlier_mode="k",
    fallback_backend="mxfp8",
    fallback_qk_rotation="rh128",
    fallback_rotation_seed=42,
    fallback_smooth_v=True,
    hmt=None,
)
```

The output has shape `[B, S_local, H_q, D_v]`. When
`return_softmax_lse=True`, the function returns `(output, softmax_lse)`;
otherwise it returns only `output`.

The arguments from `outlier_heads` through `hmt` configure `phhybrid`. See
[Per-head hybrid entry point](#per-head-hybrid-entry-point) for the selection,
main-head, and fallback options.

Normally, omit `q_scale`, `k_scale`, and `v_scale`: input quantization is
handled internally according to `precision`. For externally quantized
`fp8_mixed`, `mxfp4`, or `mxfp8` inputs, supply all three scales and native
packed Q/K/V; partial scale arguments are rejected. External Q has metadata
shape `[1, P, H, 64]` for `fp8_mixed`/`mxfp4` or `[1, P, H, 128]` for
`mxfp8`, with storage sequence length `P` rounded up to 64. K/V and scales
must match the native packed layout, not arbitrary uint8 tensors.
Pass per-rank `valid_kv_lens` to exclude padded keys and trim padded query
rows from the output. External producers must exclude invalid K/V rows when
computing quantization scales; attention masking cannot repair those scales.
Leave `quantization_backend=None` unless using a compatible custom producer;
it cannot be combined with external scale arguments.

For `mxfp8`, `smooth_v=True` is the default SageAttention V2 behavior. The
producer subtracts each block's FP32 V mean before quantization, so the ring
payload always includes K, V, K scale, V scale, and V mean. External callers
must pass `value_mean` with shape `[1, H, 128]` when smoothing is enabled; when
it is disabled, DeepSymm synthesizes a zero mean to keep the native ABI
uniform. `qk_rotation="auto"` enables rh128 for `D=128`, matching V2 defaults;
use `None` to disable it. The V-mean correction is applied in each round's
epilogue before the running O/LSE merge:

`O_block = softmax(QK_block) @ (V_block - mean_block) + mean_block`

The direct `sage_v2` LSE is row-wise, FP32, base-2 `[1, H, S_local]`.
`ring_attn_ipc_forward` keeps the ring API's multi-rank `[1, S_local, H]`
layout; the world-size-one path returns the direct layout. DeepSymm preserves
per-row LSE for ring merging and uses float SDPA as the reference for
arbitrary-length tail handling.

For `S_local`, define `P = round_up(S_local, 64)`, `E = H * P * 128`, and
`G = P / 32`. The MXFP8 prepared payloads are:

| Payload | Native layout | Bytes |
|---|---|---|
| Q data | packed HND `[H, P, 128]` E4M3 | `E` |
| Q scale | packed `[H, 4, P]` UE8M0 | `E / 32` |
| K data | packed HND `[H, P, 128]` E4M3 | `E` |
| V data | packed HND `[H, P, 128]` E4M3 | `E` |
| K scale | packed `[H, 4, P]` UE8M0 | `E / 32` |
| V scale | packed `[H, G, 128]` UE8M0 | `E / 32` |
| V mean | FP32 `[1, H, 128]` | `H * 512` |

`reuse_ipc_cache=True` retains IPC arenas and peer mappings for repeated calls
with the same process group and tensor layout. Call
`ring_attn_ipc_clear_cache()` collectively before destroying the process group
when deterministic teardown is needed. An `atexit` handler also performs
best-effort cleanup.

## Distributed Example

Run this program with at least two XPU ranks on one node:

```python
import os

import torch
import torch.distributed as dist

from deep_symm.ring_attn import (
    ring_attn_ipc_clear_cache,
    ring_attn_ipc_forward,
)


local_rank = int(os.environ["LOCAL_RANK"])
torch.xpu.set_device(local_rank)
dist.init_process_group("xccl")

device = torch.device("xpu", local_rank)
shape = (1, 4096, 32, 128)
q = torch.randn(shape, dtype=torch.bfloat16, device=device)
k = torch.randn(shape, dtype=torch.bfloat16, device=device)
v = torch.randn(shape, dtype=torch.bfloat16, device=device)

try:
    output = ring_attn_ipc_forward(
        process_group=dist.group.WORLD,
        q=q,
        k=k,
        v=v,
        precision="fp8_mixed",
        return_softmax_lse=False,
    )
finally:
    ring_attn_ipc_clear_cache()
    dist.destroy_process_group()
```

```bash
ZE_AFFINITY_MASK=0,1 torchrun --standalone --nproc-per-node=2 example.py
```

Each rank computes output for its local Q block against K/V blocks from all
ranks.

To enable the HMT producer without changing the consumer or transport, use:

```python
output = ring_attn_ipc_forward(
    process_group=dist.group.WORLD,
    q=q,
    k=k,
    v=v,
    precision="fp8_mixed_hmt",
    return_softmax_lse=False,
)
```

## Uneven Sequence Lengths

K/V blocks may be right-padded to a common local length. Pass one valid length
per rank so padded values do not participate in attention:

```python
block_len = k.shape[1]
valid_kv_lens = [
    max(0, min(original_sequence_length - rank * block_len, block_len))
    for rank in range(dist.get_world_size())
]

output = ring_attn_ipc_forward(
    dist.group.WORLD,
    q,
    k,
    v,
    precision="fp8_mixed",
    valid_kv_lens=valid_kv_lens,
    return_softmax_lse=False,
)
```

`valid_kv_lens` must contain exactly one value per rank. Every value must be in
`[0, S_local]`, and at least one rank must have a non-empty block.

## Transport Controls

The IPC ring uses producer-initiated transfers by default: each rank writes its
payload to the next rank. Set `IPC_CE_WRITE=0` before importing
`deep_symm.ring_attn` to use receiver-initiated reads from the previous rank
instead.

| Environment variable | Description |
|----------------------|-------------|
| `IPC_CE_WRITE=1` (default) | Use producer writes to the next rank |
| `IPC_CE_WRITE=0` | Use receiver reads from the previous rank |
| `DEEPSYMM_RING_IPC_TIMEOUT_MS=<ms>` | Set the positive control-path timeout; default is 120000 ms |
| `DEEPSYMM_RING_RUN_ID=<id>` | Add a launch-specific ID to IPC control names when launcher metadata is insufficient |

## Validation

The multi-rank test covers:

- IPC relay correctness and slot reuse.
- BF16 output comparison against PyTorch SDPA.
- Partial and zero-length K/V blocks for FP8 mixed, FP8 mixed HMT, MXFP4,
    MXFP4 HMT, and MXFP8.
- MXFP4 and MXFP4 HMT checks run in FP32 and BF16 score modes. MXFP4 also
    includes the large positive and negative constant-score probability/LSE
    regression. Set `DEEPSYMM_SAGE_V3_TEST_SCORE_MODES` to `fp32` or `bf16`
    to restrict the sweep.
- MXFP8 quantizer payload sizes, V-mean transport, base-2 LSE, and world=1 IPC
  equivalence. Two- and four-rank MXFP8 validation passes in both CE write and
  CE read modes, with IPC cache reuse on and off and uneven zero-length blocks.
  Eight-rank validation is optional and requires eight idle XPUs.
- Invalid completion-token handling.
- Idempotent IPC cache cleanup.

## Example

Run the multi-rank validation on eight XPU ranks:

```bash
torchrun --standalone --nproc-per-node=8 tests/test_ring_attn_l0_pull.py
```

Benchmarks are available under:

- `benchmarks/ring_attn/benchmark_ring_attn_ipc_bf16.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_fp8.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_fp8_mixed.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_hmt.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_mxfp4.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_mxfp8.py`
- `benchmarks/ring_attn/benchmark_ring_attn_ipc_phhybrid.py`
- `benchmarks/ring_attn/benchmark_sage_v2_mxfp8_compare.py`

The MXFP4 benchmark uses `DEEPSYMM_SAGE_V3_BF16_SCORES` as its score-mode
control. BF16 QK scores are the default; set it to `0` for FP32 scores. The
benchmark prints the setting, which all spawned ranks inherit.

Run the FP8 benchmark, which includes the `fp8_mixed` Ring Attention path:

```bash
python3 benchmarks/ring_attn/benchmark_ring_attn_ipc_fp8.py \
    --global-seq-len 75600 \
    --heads 40 \
    --head-dim 128 \
    --world-size 2
```

Use `--transport-only` with the multi-rank test to validate only the IPC relay.
Set `ZE_AFFINITY_MASK` when the run should use a specific set of XPU devices.
