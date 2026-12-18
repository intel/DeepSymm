# Internode Low-Latency (LL) Kernel — XPU/SYCL Design

Source: `csrc/modules/moe_ep/internode_ll.cpp`
Reference: upstream DeepEP `csrc/cuda_kernels/internode_ll.cu`
Target: Intel BMG, iSHMEM/IBGDA over mlx5.

This document describes the SYCL port of the DeepEP internode low-latency
dispatch/combine path: why it is structured as **four sub-kernels** (two per
direction) instead of two fused kernels, and which parameters govern its
scaling behaviour as `num_tokens`, `num_topk`, and `num_experts` grow.

Host-side buffer sizing and the Python entry points live in `csrc/modules/moe_ep/deep_ep.cpp`
and `deep_symm/moe_ep/buffer.py`; tests import `deep_symm.moe_ep`, never a
system-installed NVIDIA `deep_ep`.

**Build.** This path requires iSHMEM, so build it with the dedicated script —
the generic `build.sh` leaves `DEEPSYMM_USE_INTERNODE` off and compiles the
whole internode path out of `deep_symm/moe_ep/_C*.so`:

```bash
ISHMEM_DIR=<ishmem-install> bash build_deepsymm_with_ishmem.sh
```

> **Terminology.** Following the rest of this repo, the intra-node leg is
> called **PCIE** rather than CUDA's *NVL/NVLink* (`NUM_MAX_NVL_PEERS` →
> `NUM_MAX_PCIE_PEERS`, `nvl_rank` → `pcie_rank`). References to CUDA source
> lines keep the original CUDA names.

---

## 1. What the LL path does

Low latency is the decode-time all-to-all used by MoE inference. Each rank
holds `num_tokens` tokens; every token selects `num_topk` experts out of
`num_experts` global experts (`num_local_experts = num_experts / num_ranks`
live on each rank).

- **Dispatch** sends every token to the ranks that host its top-k experts, and
  on the receiving side lays the arriving tokens out per local expert.
- **Combine** does the reverse: each expert's output token is sent back to the
  rank that originally owned it, then reduced (weighted by the top-k gate
  weights) into one output row per original token.

The transport is **GPU-initiated RDMA (IBGDA)** via iSHMEM: the GPU kernel
writes WQEs and rings the NIC doorbell directly — no host proxy on the
critical path.

### 1.1 Unified message layout and FP8-on-send

Dispatch casts **BF16 → FP8 on the send side** (when FP8 is requested), so
only `hidden` payload bytes + scales traverse the NIC instead of `2*hidden`.
Every dispatch message uses a single CUDA-parity layout, sized at the BF16
maximum so one symmetric allocation serves both dtypes
(`deep_ep.cpp::get_low_latency_buffer_layout`, `internode_ll.cpp::make_layout`):

```
[ int4 header (16B) ][ payload: FP8 hidden bytes OR BF16 hidden bytes ][ FP8 scales (fp32) ]
  header[0] = source token index (src_idx)
```

Combine sends raw BF16 hidden rows (no cast); reduction happens after receipt.

**Input dtypes.** `dispatch_impl<in_t>` is templated on the input element type:

- BF16 inputs can be cast to FP8 on send or forwarded raw.
- A pre-quantized FP8 tuple `(x_e4m3, x_scales)` (`use_fp8=True`, per-128
  float32 scales, no `round_scale`/`ue8m0`) is copied as-is.

`combine_impl<dtype_t>` is instantiated for BF16. The message payload slot is
sized for BF16, which also carries the FP8 payload plus its scales, so the
layout is the same for every dispatch dtype.

The vectorized reduce converts through `ep_accumulate_int4` / `ep_pack_int4`,
which operate on the `int4_t` words with bit ops. Accessing an `int4_t` through
a `uint16_t*` was miscompiled and corrupted results.

### 1.2 Work-group geometry (`num_experts` may exceed the SM count)

The CUDA host code splits an oversized expert count across **warp groups**
inside a fixed 1024-work-item WG (`num_warp_groups = ceil(num_experts /
num_device_sms)`, `num_warps_per_group = 32 / num_warp_groups`). That shape is
not reproducible on BMG, because a warp-group-scoped `bar.sync` has no
reliable SYCL equivalent (§4).

The XPU port therefore takes the opposite decomposition: **`num_warp_groups`
is forced to 1 and the grid is allowed to over-subscribe the SMs**, so one
work-group still owns exactly one channel/expert and the whole-WG
`sycl::group_barrier` remains the correct substitute for CUDA's `bar.sync`.
`E > SMs` is supported by shrinking the *work-group*, not by subdividing it (B60):

| Quantity | Formula | E=8 (fits) | E=384 (over-subscribed) |
|---|---|---|---|
| `num_warp_groups` | forced `1` | `1` | `1` |
| `num_warps_per_group` | `ll_num_warps(num_topk, num_experts, num_device_sms)` | `32` | `8` |
| `num_warps` (sub-groups/WG) | `num_warp_groups * num_warps_per_group` | `32` | `8` |
| `wg_size` | `num_warps * 32` | `1024` | `256` |
| `num_sms` (commit-gated grid) | `num_experts` | `8` | `384` |
| `send_wgs` | `min(num_sms, num_device_sms)` | `8` | `160` |

`ll_num_warps()` keeps CUDA-parity 32 warps while the grid fits in the compute
units and drops to **8** once `num_experts > num_device_sms` (a 1024-work-item
WG otherwise throttles occupancy once the grid over-subscribes the CUs), then
rounds down to a power of two and enforces `num_topk < num_warps <= 32`.
`DEEP_EP_LL_NUM_WARPS` overrides.

`send_wgs` is additionally clamped to `num_device_sms`: a send grid wider than
the compute units only adds launch overhead without raising per-QP put
throughput.

---

## 2. Sub-kernels

Both directions are split at the point where the CUDA kernel calls
`cg::this_grid().sync()`. The **kernel boundary replaces the in-kernel grid
barrier** (see §3 for why). The four sub-kernels:

```
dispatch:  LLDispatchSendKernel  ──▶  LLDispatchRecvKernel
combine:   LLCombineSendKernel   ──▶  LLCombineReduceKernel
```

### 2.1 `LLDispatchSendKernel` — cast + put (commit-gated)

- **Grid:** `send_wgs` work-groups (default `min(num_experts, num_device_sms)`,
  tunable via `DEEP_EP_LL_SEND_WGS`), `wg_size = num_warps*32` (1024 at
  `E ≤ SMs`, 256 once `E > SMs` — §1.2).
- Each WG strides over tokens (`t = sm_id; t < num_tokens; t += send_wgs`). For
  each token **all `num_warps` warps cast the hidden row cooperatively**
  (`cast_token_fp8_strided` for FP8, `coop_copy_bytes` for BF16) into the
  token's send-staging slot, write the `src_idx` header, then a device-scope
  release fence + whole-WG barrier makes the bytes NIC-visible. Same-node
  peers (`DEEP_EP_LL_INTRANODE_PCIE`, §5.2) bypass the NIC entirely via a
  direct PCIe P2P pointer (`ishmem_ptr`).
- The WG is split into `DEEP_EP_LL_SEND_TOK_SPLIT` casting teams so that every
  warp stays busy during the put phase instead of only the first `num_topk`
  warps (see §3.2 for why). Each team casts and puts its own token:
  `slot_counter[expert].fetch_add(1)` picks the destination slot, and
  `ishmemx_putmem_nbi_subgroup(..., force_db=false)` (self rank →
  `coop_copy_bytes_store_uc`) delivers it.
- **No counter warp, no finish-counter, no grid barrier.** Counting is
  deferred to the recv kernel; the kernel boundary provides the ordering the
  CUDA finish-counter used to provide. `force_db=false` leaves the last
  doorbell batch deferred — the recv kernel's flag AMO
  (`ishmemx_long_atomic_add_qp` / `ishmemx_long_atomic_add_nbi_qp`) flushes it:
  it rings the doorbell unconditionally, publishing every earlier
  `force_db=false` WQE on that QP, and RC in-order delivery lands the count
  flag after the payloads on the target QP.
- Block 0 additionally zeroes the opposite-parity `rdma_recv_count` slots
  (CUDA `next_clean`).

### 2.2 `LLDispatchRecvKernel` — count flag + poll + copy

- **Grid:** `recv_wgs = ceil(num_experts / pack_channels)`, `wg_size =
  num_warps*32`. WG `sm_id` owns channels `responsible_expert_idx = sm_id *
  pack_channels + ch` (`DEEP_EP_LL_PACK_CHANNELS`, §5.2).
- **Two-pass channel structure (required, not just an optimization):** the WG
  runs Phase A for *all* its channels, then Phase B for *all* of them — two
  separate loops rather than one post-then-wait loop per channel. With
  `pack_channels > 1` the single-loop form deadlocks: channel 0 would block in
  its flag-wait before channel 1 has posted its count flag, and the peer WG
  waiting on channel 1 would never be released.
- **Phase A (count post):** warp 0 histograms `topk_idx == responsible_expert`
  and posts the count flag `(-count-1)` on QP `le`. Because the send kernel
  has fully exited, all payload puts are already committed, so the RC-ordered
  flag AMO is guaranteed to land after every prior payload put on the same QP
  with no additional per-QP ordering fence needed. The self channel
  (`dst_rank == rank`) uses a system-release fence + `uc_store`.
- A whole-WG `group_barrier` publishes the **self-channel** count (written by
  this same WG in Phase A) to Phase B. Cross-rank channels are remote (landed
  via NIC AMO) and need no barrier.
- **Phase B (poll + copy):** for each source rank, sub-warp 1 polls
  `rdma_recv_count` until the flag is non-zero (bounded by
  `DEEP_EP_LL_POLL_CAP`, §5.2), computes the receive offset via
  `packed_recv_count.fetch_add(count)`, and the warp group's sub-warps copy
  the arrived messages (payload + FP8 scales) into the packed receive buffers
  in parallel.

### 2.3 `LLCombineSendKernel` — per-token send + flag (commit-gated)

- **Grid:** `send_wgs_c = ceil(num_experts / pack_channels)`, `wg_size =
  num_warps*32`. WG owns channels `responsible_expert_idx = sm_id *
  pack_channels + ch`, and uses the same **two-pass** (post-all, then
  wait-all) structure as §2.2 for the same deadlock-avoidance reason.
- Block 0 zeroes the opposite-parity `combine_flag` slots (CUDA `next_clean`)
  and releases `atomic_clean_flag` (`clean_flag`, borrowed from the unused
  `slot_counter` cell) so flag posts wait for the clean.
- For its expert's received tokens, sub-warps copy each hidden row into
  per-token symmetric staging and `ishmemx_putmem_nbi_subgroup` it to the
  destination's original token slot (`src_idx`); self rank writes directly
  into local `combine_data`.
- After a warp-group barrier, sub-warp 1 posts the arrival flag `+1` on QP
  `le` (self → `uc_store`; remote → the flag AMO, RC in-order delivery
  guaranteeing it lands after every prior payload put on the same QP without
  an additional ordering fence), and sub-warp 0 waits — **in the second
  channel pass** — on the incoming arrival flag for its channel. The kernel
  exit is the grid sync: once it returns, every flag has been observed and all
  `combine_data` is globally visible.

### 2.4 `LLCombineReduceKernel` — weighted top-k reduce (token-parallel)

- **Grid:** `reduce_wgs = ll_consume_wgs(...)` (large, oversubscribable —
  `min(4*compute_units, kLLConsumeMaxWGs)` capped by work-item count,
  `DEEP_EP_LL_REDUCE_WGS` override), `wg_size = kLLConsumeWGSize` (512).
- Grid-strides over `reduce_work = num_combined_tokens * hidden` elements.
  Each work-item accumulates `sum_k weight_k * combine_data[expert_k row][h]`
  over the token's top-k experts and writes BF16 output elements. Pure
  **cached local reads** — no IBGDA, no commit gate — so the grid scales
  freely with token count (mirrors CUDA sizing its combine grid to
  `num_combined_tokens / num_recv_per_sm`).
- **Vectorized (`DEEP_EP_LL_REDUCE_VEC`, default 8).** Each work-item owns 8
  contiguous BF16 elements (16 B) instead of 1: one `uint32x4` load per top-k
  source per 8 outputs, one `uint32x4` store, and the per-token `topk_idx`
  (int64) / `topk_weights` (fp32) lookups amortized over 8 elements instead of
  re-read per element. BF16→float is a raw bit shift, which is bit-exact, so
  the result is bitwise identical to the scalar path. Falls back to the
  scalar path automatically when `hidden % 8 != 0`.
- **Receiver acquire granularity (`DEEP_EP_LL_REDUCE_ACQ`, default 1).** Before
  reading NIC-written `combine_data`, the kernel issues a system-scope
  acquire/cache-invalidate at the granularity set by this knob: `1` per
  work-item (default), `2` per sub-group, `3` per work-group. All three are
  equally correct; higher values raise the reduce kernel's own throughput at
  the cost of fewer, coarser-grained acquires.

---

## 3. Why sub-kernels instead of one fused kernel

The original XPU port fused each direction into a single kernel of
`num_experts` big (1024-work-item) work-groups joined by an **in-kernel
`GridBarrier`** plus, for dispatch, a device-scope **finish-counter** to order
payload-before-flag. Two hard constraints made that fused design a scaling
bottleneck.

### 3.1 The GridBarrier caps co-resident work-groups

A device-wide barrier inside a kernel only works if **every participating
work-group is simultaneously resident** on the GPU — otherwise a resident WG
spins forever waiting for one that has not been scheduled, and on BMG that
trips the GuC hang-check watchdog → GT reset → `DEVICE_LOST`. With `wg_size =
1024`, only a small number of WGs can co-reside, so the **token-parallel
phases** (combine reduce over `num_combined_tokens * hidden` elements;
dispatch recv-copy) were pinned to `num_experts` work-groups and could not
grow with the token count.

A **kernel boundary is a full device barrier with global memory visibility**
that imposes **no co-residency requirement**: the send kernel drains
completely (all WGs retire), then the consume kernel launches with a fresh,
arbitrarily large grid — exactly what CUDA does implicitly by sizing its
combine grid to the token count. Splitting lets the consume kernels
oversubscribe (`ll_consume_wgs` → up to `kLLConsumeMaxWGs` WGs) while the
commit-gated send stays small.

### 3.2 Sends are co-residency-bound anyway — splitting the grid cannot help them

`ishmemx_putmem_nbi_subgroup` has a **per-QP ordered commit gate**: the
sub-group holding `commit == base` must be resident and publish before the
next producer can advance (a monotonic watermark, the analogue of CUDA's
`ready_head` CAS). So the **send grid must not exceed resident capacity**
regardless of splitting — a spinning producer would wedge the QP and trip the
watchdog. Hence the send kernels default to `num_sms` clamped to
`num_device_sms`, and scaling wins come from the **consume** side and from
widening the **send work-group** rather than the send grid.

**Send-side token split (`DEEP_EP_LL_SEND_TOK_SPLIT`).**
`LLDispatchSendKernel` originally walked one token per whole-work-group
iteration: all `num_warps` warps cast the token cooperatively, hit a
whole-WG barrier, and only warps `warp_id < num_topk` issued the IBGDA put —
leaving most warps idle during the put phase at the usual `num_topk = 2`. The
fix splits the WG into `tok_split` casting teams of `num_warps/tok_split`
warps each; each team casts **and** puts its own token, so live put warps
rise from `num_topk` to `tok_split * min(team_warps, num_topk)`. This is safe
because dispatch slots are handed out by an unordered
`slot_counter.fetch_add` and the receiver recovers each token's identity from
the message header, so slot order carries no correctness meaning. Unlike
widening the send grid, adding posting warps *inside* an already-resident WG
is exactly what the per-QP commit gate can drain, so this does help.

A per-team sub-group-subset barrier (SPIR-V `NamedBarrier`) was attempted as
a further refinement, to avoid coupling every casting team to the slowest
team's whole-WG barrier. It was reverted: merely instantiating the
named-barrier handles in this kernel faults at launch, and narrowing the
casting team width (to avoid needing the barrier at all) cost far more than
any barrier saving could recover. The whole-WG `group_barrier` therefore
remains the synchronization primitive here (see §4).

### 3.3 The kernel boundary also removes the finish-counter

The fused dispatch used a per-expert finish-counter (each send bumped it, the
count-send waited for it to reach a target) purely to guarantee *all payloads
for expert E are posted before E's count flag*. The kernel boundary provides
that for free: when `LLDispatchSendKernel` exits, **every** put is committed,
so `LLDispatchRecvKernel` can post the count flag directly, with no
finish-counter and no additional per-QP ordering fence — RC in-order delivery
on the target QP guarantees the count flag lands after every prior payload put
on that QP.

---

## 4. BMG barrier limitation (context for the split)

CUDA uses **warp-group-scoped named barriers** (`bar.sync warp_group_id+N,
num_warps_per_group*32`) so only the warps of one warp group rendezvous. On
BMG neither the SPIR-V `NamedBarrier` nor an SLM subset barrier is usable in
every kernel shape in this file (some outlined device-library calls — e.g.
FP8 conversion, the iSHMEM put path — collide with the `NamedBarrier` kernel
attribute and fault at launch). The port therefore uses the whole-WG
`sycl::group_barrier`, which is correct **only at `num_warp_groups == 1`** —
and `num_warp_groups` is therefore forced to `1` unconditionally.

`num_experts > num_device_sms` is consequently **not** supported by
reintroducing warp groups. Instead the grid over-subscribes the SMs (one WG
per expert, as always) and the work-group is *shrunk* by `ll_num_warps` to
protect occupancy (§1.2). This sidesteps the missing warp-group barrier
entirely.

Note: `sycl::group_barrier` only fences at **work-group scope**, so every
place the NIC or another WG must observe a write still needs an explicit
`sycl::atomic_fence` — device scope for intra-GPU cross-WG rendezvous,
**system** scope only for genuine cross-PE/NIC paths (flag flush,
`rdma_recv_count` / `combine_flag` AMOs).

---

## 5. Configurable parameters affecting scaling

### 5.1 Problem-size inputs (set by the caller / model)

| Parameter | Effect as it grows |
|---|---|
| `num_tokens` (`num_max_dispatch_tokens_per_rank`) | Dominant cost driver. Lengthens the send kernels' token loop (commit-gate bound — does **not** parallelize away) and the recv-copy / reduce work (token-parallel — scales with the consume grid). Also grows every symmetric buffer linearly. |
| `num_topk` | More puts per token in dispatch (warps `0..num_topk-1` send) and more source rows per output in the combine reduce (`num_topk` reads/element). Requires `num_topk + 1 <= num_warps`. |
| `num_experts` (`num_local_experts`) | Sets `num_sms` = the commit-gated send/flag grid width and the number of QPs (one per global expert). `num_experts > num_device_sms` is supported (§1.2): the grid over-subscribes the SMs and `ll_num_warps` shrinks the work-group to protect occupancy. |
| `hidden` | Bytes per message and per reduce element. Must be a multiple of 128 for FP8 scales. Larger `hidden` shifts the balance toward payload-copy/NIC bandwidth. |
| `use_fp8` / `round_scale` / `use_ue8m0` | FP8-on-send halves NIC payload vs BF16; adds cast cost on send and scale handling on recv. |

### 5.2 Environment variables (`DEEP_EP_LL_*`)

All of these are read once per call via `std::getenv` in
`csrc/modules/moe_ep/internode_ll.cpp`; an unset or empty value falls back to the
default.

| Env var | Default | Scope | Meaning |
|---|---|---|---|
| `DEEP_EP_LL_NUM_WARPS` | `32` if `num_experts <= num_device_sms`, else `8` (`ll_num_warps`) | dispatch/combine WG size | Overrides the auto occupancy heuristic. Any positive integer is rounded down to a power of two, then raised until it exceeds `num_topk`, and clamped to `[2, 32]`. |
| `DEEP_EP_LL_INTRANODE_PCIE` | enabled (`1`) | dispatch/combine send | When enabled, peers on the same node (IPC-mapped via iSHMEM's Level-Zero IPC layer) are reached with direct PCIe P2P stores (`ishmem_ptr`) instead of an RDMA put + AMO flag. Set to `0` to force everything through iSHMEM. |
| `DEEP_EP_LL_FLAG_NBI_AMO` | enabled (`1`) | combine flag post | Uses the non-blocking atomic add (`ishmemx_long_atomic_add_nbi_qp`) for NIC arrival flags, removing a per-flag completion wait. Set to `0` to use the blocking atomic. Dispatch NIC count flags always use the blocking atomic and are unaffected by this setting. |
| `DEEP_EP_LL_PACK_CHANNELS` | auto: `ceil(num_experts / num_device_sms)` (`ll_pack_channels`) | dispatch-recv / combine-send grid | Number of channels (experts) packed into one work-group, cutting the grid to `ceil(num_experts / pack_channels)` for the same total per-channel work. Any positive integer overrides; the result is clamped to `[1, num_experts]`. |
| `DEEP_EP_LL_SEND_WGS` | `min(num_experts, num_device_sms)` | dispatch send grid | Overrides the send grid width. Must not exceed the device's resident WG capacity — a spinning producer trips the GuC watchdog → `DEVICE_LOST`. |
| `DEEP_EP_LL_SEND_TOK_SPLIT` | auto (see `ll_num_warps`/send-kernel sizing in §3.2) | dispatch send: tokens in flight per WG | Number of casting teams the send work-group is split into; raises live put warps from `num_topk` toward `num_warps`. `1` restores the pre-split one-token-at-a-time behaviour. Clamped to `[1, num_warps]` and rounded so `num_warps` divides evenly. |
| `DEEP_EP_LL_REDUCE_WGS` | `min(4 * compute_units, kLLConsumeMaxWGs)`, capped by work-item count (`ll_consume_wgs`) | combine reduce grid | The main scaling lever for combine. Increase toward the cap as `num_tokens`/`hidden` grow so the reduce is fully token-parallel. |
| `DEEP_EP_LL_REDUCE_VEC` | `8` (falls back to `1` if `hidden % 8 != 0`) | combine reduce | BF16 elements each work-item handles per step. `1` forces the legacy scalar path. |
| `DEEP_EP_LL_REDUCE_ACQ` | `1` | combine reduce | Granularity of the system-scope acquire before reading NIC-written `combine_data`: `1` per work-item, `2` per sub-group, `3` per work-group. Any other value is ignored. |
| `DEEP_EP_LL_POLL_CAP` | `50,000,000` (`ll_poll_cap`) | flag-wait spin cap | Bounds spins while waiting on a cross-PE flag (BMG has no portable cycle counter). Dispatch treats a missing count as zero tokens. Combine stops waiting without masking the source and still reduces its rows, which may contain stale or incomplete payloads. Output correctness is not guaranteed after timeout. Any positive integer overrides. |
| `DEEP_EP_LL_FLAG_SENDER_FENCE` | `1` | sender flush fence | Mode of the release/flush fence issued between the sender's uncached flag store and the flag post, so the NIC does not DMA-read a stale value: `0` = none, `1` = `sycl::atomic_fence(release, system)` (default), `2` = explicit LSC `lsc_fence.ugm.evict.sysrel`. `0` reproduces the stale-flag race and should not be used outside debugging. |
| `DEEP_EP_LL_FLAG_RECV_ACQ` | `1` | receiver acquire mode | `1` = one system-scope acquire at kernel entry followed by cached payload reads (default); `0` = per-byte uncached load fallback. |
| `DEEP_EP_LL_FLAG_LSC` | `0` | flag-read fence mode | The active 64-bit flag reader always uses hint-based uncached `uc_load<long>`. Values `0` and `1` are equivalent; values `>= 2` additionally issue an LSC `sysacq` invalidate fence before the same load. |

### 5.3 Compile-time constants (in `internode_ll.cpp`)

| Constant | Value | Meaning |
|---|---|---|
| `kLLReduceVecElems` | `8` | Default vector width (BF16 elements) for `DEEP_EP_LL_REDUCE_VEC`. |
| `kLLConsumeWGSize` | `512` | Work-group size of the token-parallel consume (reduce) kernel. |
| `kLLConsumeMaxWGs` | `512` | Cap on the consume grid width. |
| `NUM_MAX_PCIE_PEERS` | `8` | Local ranks per node (`rdma_rank = rank/8`, `pcie_rank = rank%8`); defined in `csrc/modules/moe_ep/configs.h`. |

### 5.4 iSHMEM/IBGDA runtime environment (transport)

These govern the NIC path rather than the kernel shape, and are read by iSHMEM
itself, not by `internode_ll.cpp`: `ISHMEM_IB_ENABLE_IBGDA=1`,
`ISHMEM_IBGDA_DIRECT_DOORBELL=1`, `ISHMEM_IBGDA_BAR_BACKEND=igub`,
`ISHMEM_IBGDA_DB_BATCH_SIZE`, `ISHMEM_IBGDA_QPS_PER_PE` (NIC queue-pairs per
PE — both LL send kernels key the destination QP by the local expert index, so
set this to at least `num_local_experts` to give each expert an independent
QP; `deep_symm/moe_ep/buffer.py` auto-defaults it for LL buffers from
`num_qps_per_rank`), `ISHMEM_IBGDA_NIC` (pin each rank to the NIC under its
GPU's PCIe switch), `ISHMEM_SYMMETRIC_SIZE`, `ZE_AFFINITY_MASK`. The build-time
`ISHMEM_DIR` (the statically linked `libishmem.a`) determines the barrier/RDMA
implementation baked into `deep_symm/moe_ep/_C*.so`.

### 5.5 Operational pitfalls

- **Oversized `ISHMEM_SYMMETRIC_SIZE` is actively harmful.** The iSHMEM
  symmetric heap is reserved in full at init. Sizing it far beyond what the
  layout needs starves the device's working set and can cause silent,
  massive slowdowns (buffer eviction to system memory) rather than an error.
  Size the heap from the layout size reported at startup
  (`ll_report_vram_budget`), plus headroom, not a flat large constant.
- **RoCE MTU must match across every NIC port used by a run.** IBGDA programs
  QPs directly through DEVX using the local port's `active_mtu` and does not
  negotiate it, unlike `ib_write_bw` and other CM-based tools (which silently
  negotiate the path MTU down and can report a healthy link even when the
  ports disagree). A mismatch manifests as tokens being silently
  under-delivered rather than a hang or an obvious transport error. Verify
  all NIC ports used by a run report the same `active_mtu` before trusting a
  correctness or performance result.

---

## 6. Buffer layout (symmetric heap)

`make_layout` (`internode_ll.cpp`) / `get_low_latency_buffer_layout`
(`deep_ep.cpp`) allocate, in this exact order (both files must agree):

```
dispatch_data (rdma_recv_x)   num_dispatch_slots * msg_bytes
rdma_x (send staging)         num_max_dispatch_tokens_per_rank * msg_bytes
dispatch_count                num_local_experts * num_ranks * 2 * int64   (2 parity slots)
send_data (combine staging)   num_send_slots * hidden_bytes
send_count                    num_ranks * num_local_experts * int
combine_data                  num_combined_slots * hidden_bytes
combine_flag                  num_experts * 2 * int64                     (2 parity slots)
mask / sync                   num_ranks * int each
slot_counter                  num_experts * int   (also reused as combine clean_flag)
```

---

## 7. Fused single-kernel design (not used on XPU)

The CUDA reference in upstream DeepEP runs each direction as **one** kernel:
warp-specialized send/count/recv phases inside a single WG, joined across WGs
by `cg::this_grid().sync()`. A direct SYCL port of this shape was built and
measured on BMG using `NamedBarrier` (SPIR-V sub-group-subset barrier,
replacing CUDA `bar.sync <id>, <count>`) and
`sycl_ext_oneapi_root_group` + `nd_launch_root_sync` (device-wide barrier,
replacing `cg::this_grid().sync()`); both primitives remain in
`csrc/modules/moe_ep/api.hpp`.

The fused kernels were correct but regressed the split baseline at every
tested shape, for reasons that are architectural rather than fixable by
tuning:

1. `sycl::group_barrier(root_group)` under `use_root_sync` is not as cheap as
   CUDA's cooperative-launch grid sync: it imposes a co-residency constraint
   on the scheduler and costs measurably more than the split path's implicit
   kernel-boundary sync (which the SYCL runtime can already overlap with the
   next submission).
2. A fused dispatch kernel must reproduce CUDA's finish-counter handshake so
   the count-sender knows every caster warp is done — extra system-scope
   atomics per token on the hot path that the split design avoids entirely
   (the kernel boundary already publishes the count).
3. The combine reduce reads from every expert's `combine_data`, so a fused
   kernel genuinely needs a grid barrier before it can start; there is no
   shortcut that removes it.
4. `nd_launch` does not accept a `sycl::handler`, so SLM is unavailable;
   intra-WG communication has to go through global memory instead of a
   `sycl::local_accessor`, adding loads on the critical path.

**Decision:** keep the split dispatch/combine design on XPU as the production
LL path. `NamedBarrier` and `nd_launch_root_sync` are retained in
`csrc/modules/moe_ep/api.hpp` as infrastructure for a future kernel shape where a
grid barrier's cost is amortized over more per-launch work (for example a
fused dispatch→compute→combine kernel), but are not used by the current LL
dispatch/combine kernels.
