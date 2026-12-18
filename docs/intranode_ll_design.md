# DeepSymm Expert Parallel (EP v1) Intranode Low-Latency Design (XPU / SYCL)

`csrc/modules/moe_ep/intranode_ll.cpp` implements the Intel XPU/SYCL port of the upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) low-latency (LL) MoE
dispatch/combine path for ranks that all live **inside one node**. It shares
its work-group geometry, phase-split kernel structure, channel packing and
unified dispatch message layout with the internode LL kernel
(`csrc/modules/moe_ep/internode_ll.cpp`, see
[`internode_ll_design.md`](internode_ll_design.md)), but every iSHMEM/IBGDA
operation is replaced by **direct PCIe P2P loads and stores** through
Level-Zero-IPC-mapped peer buffers. This document covers only what is
*different* from the internode path, plus a complete reference of this file's
tunable environment variables.

---

## 1. Scope and entry points

| | internode LL | intranode LL |
|---|---|---|
| Namespace | `internode_ll` | `intranode_ll` |
| Transport | iSHMEM RDMA put + NBI AMO flag | PCIe P2P stores/loads via L0 IPC |
| Completion | per-channel arrival flag (one per QP) | **no flags** — LSC fence + one `ill_barrier` per collective |
| Symmetric memory | iSHMEM symmetric heap (`rdma_buffer`) | `Buffer`'s PCIe/IPC buffer (`ll_buffer` + `peer_bases`) |
| Build gate | `DEEPSYMM_USE_INTERNODE=1` (requires iSHMEM) | always built |
| RDMA ranks | `num_rdma_ranks > 1` | always 1 (`rdma_rank == 0`) |

Device entry points are declared in `csrc/modules/moe_ep/configs.h`
(`namespace intranode_ll`), not in a separate header:

```cpp
void dispatch(..., void* ll_buffer, void** peer_bases, int** barrier_signal_ptrs, ...);
void combine (..., void* ll_buffer, void** peer_bases, int** barrier_signal_ptrs, ...);
```

The extra arguments (relative to the internode signature's single
`void* rdma_buffer`) are:

* `ll_buffer`  — this rank's own LL region (offset 0 of the PCIe/IPC buffer).
* `peer_bases` — device array of the `num_ranks` IPC-imported peer base
  pointers (`Buffer::buffer_ptrs_gpu`, indexed by **pcie_rank**; because
  `rdma_rank == 0`, `pcie_rank == rank`).
* `barrier_signal_ptrs` — `Buffer::barrier_signal_ptrs_gpu`, the same epoch-slot
  array `intranode::barrier` uses. It backs `ill_barrier` (§3.1).

A peer address is derived by offset arithmetic:

```cpp
// ill_peer_ptr(peer_bases, local_base, local_addr, pe)
//   -> peer_bases[pe] + (local_addr - local_base)
```

This works because every rank allocates an identically-sized LL buffer with an
identical `make_layout()`, so a symmetric offset is valid on every peer. The
host asserts `num_ranks <= NUM_MAX_PCIE_PEERS` (8) and `peer_bases != nullptr`.

`num_ranks` for intranode low-latency mode must be exactly **1, 2, 4, or 8** —
not merely `<= NUM_MAX_PCIE_PEERS`. `ill_barrier()` (`intranode_ll.cpp`) and
`intranode::barrier()` (`intranode.cpp`, used during cleanup/non-LL
collectives) only instantiate `barrier_block_bypass<kNumRanks>` for
`kNumRanks` ∈ {2, 4, 8}, plus a dedicated self-only fast path for `num_ranks
== 1`; any other count (3/5/6/7) falls into their `default:` branch and
asserts. The `Buffer` constructor (`csrc/modules/moe_ep/deep_ep.cpp`) checks this explicitly
so an unsupported rank count fails fast at construction time instead of
constructing successfully and aborting later at the first barrier/cleanup
call.

## 2. Buffer layout

`make_layout()` is byte-identical to the internode version and must stay in
lockstep with `get_low_latency_buffer_layout()` in `csrc/modules/moe_ep/deep_ep.cpp` (that
function sizes the allocation; a mismatch silently corrupts memory). Regions,
in order, each `align_up(..., NUM_BUFFER_ALIGNMENT_BYTES /* 128 */)`:

```
dispatch_data | rdma_x | dispatch_count | send_data | send_count |
combine_data  | combine_flag | mask | sync | slot_counter
```

`send_data` is the internode combine staging region the NIC DMAs out of. The
PCIe path stores rows directly, so it is **reserved but unused**. `combine_flag`
is likewise unused now that combine posts no flags (§3.1), and `dispatch_count`
holds plain per-parity counts rather than flag words. All three regions are kept
at their original sizes so the layout stays identical between the two backends
and the host-side sizing helper can be shared.

Host sizing is exposed to Python as
`deep_symm.moe_ep._C.get_low_latency_pcie_size_hint(...)`, mirroring
`get_low_latency_rdma_size_hint(...)`.

## 3. The PCIe coherence rule (the central design constraint)

> On Battlemage, an inbound PCIe P2P write from a peer GPU does **not**
> invalidate the destination GPU's cached copy of that cache line. A consumer
> spinning on its **own local** address therefore never observes a remotely
> pushed value; it only becomes visible at the next kernel boundary. This holds
> even for an uncached load (bypassing L1 and L3), because the staleness is
> in the destination's memory-side cache, not in the requesting cache.

The working pattern — already used by `csrc/modules/moe_ep/utils.hpp`'s
`barrier_block_bypass()`, which `intranode.cpp` relies on — is the opposite:

**Producer writes its OWN local slot; consumer reads the producer's slot
remotely.** An uncached read across the PCIe aperture always reaches the
producer's device memory and can never be stale.

The whole intranode LL signalling design follows from that rule.

### 3.1 No flags: LSC fence + one cross-rank rendezvous

The internode kernel needs a per-channel arrival flag because a channel's
payload is striped across many IBGDA QPs and a QP gives no global completion
signal: the only way to learn that *this* channel's bytes landed is an ordered
AMO behind them.

Intranode there are no QPs. The payload is a stream of posted PCIe writes
issued by this rank's own EUs, so a single `lsc_fence.ugm.evict.sysrel` on the
producer **is** the confirmation that the data has left this rank. The only
remaining question is whether the *peers* have flushed too, and that is one
global question, not one per expert. So all flags are gone and are replaced by
exactly one rendezvous per collective:

```
dispatch:  [send + push counts]  ill_barrier  [read counts + copy]
combine:   [push payload]        ill_barrier  [weighted top-k reduce]
```

`ill_barrier(barrier_signal_ptrs, rank, num_ranks, queue)` is a 64-thread
single-work-group kernel that does

1. `ill_fence_release()` — `lsc_fence.ugm.evict.sysrel`, flush this rank's
   posted writes out of L3 into the system domain;
2. `barrier_block_bypass<kNumRanks, /*kSyncOnly=*/true>` — the proven IPC epoch
   barrier from `utils.hpp` that `intranode.cpp` already uses;
3. `ill_fence_acquire()` — `lsc_fence.ugm.invalidate.sysacq`, so the cached
   payload reads that follow cannot hit lines this rank cached for the same
   addresses on a previous call.

Relative to the flag protocol, this removes: dispatch's re-histogramming of
`topk_idx` to post a count flag and its `num_experts` remote spin-polls;
combine's entire second send kernel, its `num_experts` flag posts and remote
spin-polls, its per-channel remote read-back ordering probe, and the
`atomic_clean_flag` gate; and every poll cap / backoff / epoch-tagging knob
that protocol needed. The kernel can no longer hang or silently time out,
because nothing spins on a peer value any more.

Because of the barrier, §3's coherence rule stops forcing the pull direction
for signalling: the dispatch **counts are pushed** into the destination's
`dispatch_count[(local_expert * num_ranks + src_rank) * 2 + parity]` by the
*send* kernel (the warp that owns the expert histograms `topk_idx` once, as a
by-product of work it already does), and the recv kernel reads its own slot
with a single local uncached load. They are plain data, not flags: nobody
polls them, and `ill_barrier` is what makes them readable.

The combine **payload** direction is selected by `DEEP_EP_LL_COMBINE_PUSH`
(§6): by default the producer stores the row directly into the destination's
`combine_data` at `global_expert * num_max_dispatch_tokens_per_rank + src_idx`
(push); the fallback has the producer stage into its own `combine_data` keyed
by `responsible_expert_idx`, for the consumer to read remotely (pull).

### 3.2 Why the count array is still double-buffered

The count slots are indexed `slot * 2 + (cur_parity & 1)`. With flags gone this
is no longer about distinguishing a stale value from a fresh one — every
`(local_expert, src_rank)` slot is overwritten by its source rank on **every**
call, so no cleaning and no epoch tag are needed. The two slots exist only so
that call *N+1* cannot clobber a value a slow peer is still reading from call
*N*.

Back-to-back safety follows from the barriers themselves: rank *A* can only
start dispatch-send *N* after it passed combine *N−1*'s barrier, which every
peer must have reached, i.e. after their dispatch-recv *N−1*. One barrier per
collective is therefore sufficient for the normal dispatch → combine → dispatch
loop.

### 3.3 Fences and uncached access

```cpp
ill_store64(p, v)      // lsc_store.ugm.uc.uc   - bypass L1 + L3
ill_load64(p)          // lsc_load.ugm.uc.uc
ill_fence_release()    // atomic_fence(acq_rel, system) + lsc_fence.ugm.evict.sysrel
ill_fence_acquire()    // atomic_fence(acq_rel, system) + lsc_fence.ugm.invalidate.sysacq
```

Payload stores are ordinary (cached, write-back) stores: throughput matters and
the release fence in `ill_barrier` is what makes them visible. The uncached
64-bit pair is used only for the dispatch counts.

Each producer kernel also issues a group-wide `ill_fence_release()` before it
exits, adjacent to the stores that need it; `ill_barrier`'s own release fence
then covers the rank as a whole.

### 3.4 Anti-deadlock structure is now trivial

The two-pass "post every flag before waiting on any flag" structure that
`pack_channels > 1` needed is gone with the flags: no kernel waits on a peer
value, so any channel packing is deadlock-free by construction. SPIR-V
`NamedBarrier` is not usable in this configuration, so `num_warp_groups` is
forced to 1 and all barriers remain whole-work-group `sycl::group_barrier`.

## 4. Host runtime (`csrc/modules/moe_ep/deep_ep.cpp`)

* `bool low_latency_intranode` — set when LL mode is requested and
  `num_rdma_ranks == 1`. Every LL call site branches on it.
* `low_latency_buffer_ptr()` returns the LL origin: `rdma_buffer_ptr` for
  internode, `buffer_ptrs[rank]` (offset 0 of the PCIe buffer) for intranode.
* The `#ifdef DEEPSYMM_USE_INTERNODE` region is scoped so the LL host methods
  and their pybind bindings compile unconditionally; only the
  `internode_ll::*` calls stay inside the guard (`setup.py` makes
  `DEEPSYMM_USE_INTERNODE=1` *require* a working iSHMEM install).
* `Buffer::sync()` already imports every peer's L0 IPC FD into
  `buffer_ptrs[]`; the intranode LL path needs no extra handshake, and in
  particular **no iSHMEM unique-ID / QP exchange** — `deep_symm/moe_ep/buffer.py`
  skips both when `low_latency_intranode` is set.

## 5. Python layer (`deep_symm/moe_ep/buffer.py`)

* `Buffer.__init__` records `low_latency_intranode` and, when set, sizes the
  PCIe buffer with `get_low_latency_pcie_size_hint(...)` and passes
  `num_rdma_bytes=0`.
* The iSHMEM QP setup and the root unique-ID broadcast are skipped.
* `low_latency_dispatch` / `low_latency_combine` are unchanged at the Python
  level — the backend choice is made in C++.

## 6. Environment variables

All variables below are read directly from `csrc/modules/moe_ep/intranode_ll.cpp` via
`std::getenv`; any unset or empty value falls back to the stated default. Any
unparsed/out-of-range value also falls back to the default unless noted.

| Variable | Default | Meaning / computation |
|---|---|---|
| `DEEP_EP_LL_NUM_WARPS` | auto: `32` if `num_experts <= num_device_sms`, else `8` | Work-group size (in sub-groups of 32) for the dispatch/combine kernels. The requested value is rounded down to a power of two, then raised until it exceeds `num_topk`, then clamped to `[2, 32]`. |
| `DEEP_EP_LL_PACK_CHANNELS` | auto: `ceil(num_experts / num_device_sms)` | Number of responsible-expert channels packed into one work-group for the dispatch-recv and combine-send kernels (shrinks the grid from `num_experts` to `ceil(num_experts/C)`). Any value `<= 0` (including unset) selects the auto formula; the result is clamped to `[1, num_experts]`. See §8 for why `num_device_sms` here means the EU count, not the Xe-core count. |
| `DEEP_EP_LL_REDUCE_VEC` | `8` | BF16 elements processed per top-k source per grid-stride step in the combine reduce kernel. `1` forces the legacy scalar (per-element) path; any other value requests the 8-wide vectorized (`uint32x4`) path, which silently falls back to `1` if `hidden % 8 != 0`. |
| `DEEP_EP_LL_REDUCE_ACQ` | `3` | Granularity of the system-scope acquire/invalidate the combine reduce kernel issues before reading peer-written `combine_data`: `0` = none (debug only, not correct against peer-written data), `1` = once per work-item, `2` = once per sub-group (lane 0) + sub-group barrier, `3` = once per work-group (leader) + work-group barrier. Values outside `[0,3]` fall back to the default. |
| `DEEP_EP_LL_REDUCE_WGS` | auto: `min(max_compute_units * 4, 512)` | Work-group count for the token-parallel combine-reduce / dispatch-recv-copy kernels. A value `> 0` overrides the auto formula. The chosen value is then clamped to `[min_wgs, units]` by the caller (never below the kernel's required minimum, never above the number of work items). |
| `DEEP_EP_LL_FLAG_RECV_ACQ` | `2` | Receiver-side bulk-read acquire mode in the fused payload-read kernels: `0` = per-byte uncached load (fallback), `1` = one `atomic_fence(acquire, system)` at kernel entry followed by cached reads, `2` = one LSC `lsc_fence.ugm.invalidate.sysacq` at kernel entry followed by cached reads. Any value `>= 0` is accepted as-is (no upper clamp). |
| `DEEP_EP_LL_PUSH_MODE` | `16` | Selects the remote-push copy strategy for PCIe P2P stores, and for `1/2/4/8/16/32` doubles as the per-lane store-unroll factor (how many 16 B stores are issued per lane before consuming a load result, i.e. how many writes are kept outstanding). `0` selects the legacy unstrided per-lane-chunk partition (`coop_copy_bytes_ipc`); `-1` selects a write-through / non-write-allocating streaming variant. Only these 8 values (`-1,0,1,2,4,8,16,32`) are accepted; anything else falls back to the default. |
| `DEEP_EP_LL_SEND_WGS` | `min(num_experts, num_device_sms)` | Work-group count for the dispatch-send kernel. A value `> 0` overrides the auto cap. |
| `DEEP_EP_LL_SEND_TOK_SPLIT` | auto: `clamp(num_tokens / send_wgs, 1, min(num_warps, num_warps / 4))` | Number of token-casting "teams" each dispatch-send work-group splits into (team size = `num_warps / tok_split`); each team casts and PCIe-pushes its own token independently, raising put parallelism beyond `num_topk` warps. A value `> 0` overrides the auto formula; the final value is clamped to `[1, num_warps]` and reduced until it evenly divides `num_warps` (so every team has an equal warp count). |
| `DEEP_EP_LL_COMBINE_PUSH` | `1` (push) | Selects the combine payload transport direction: any value whose first character is not `'0'` (including unset, which defaults to push) pushes rows directly into the destination's `combine_data` with posted PCIe writes; `0` keeps the row local for the destination to pull. See §3.1. |

## 7. Design notes

A few non-obvious design choices are recorded here because they are easy to
get wrong by analogy with the internode/CUDA kernels this path was ported
from.

* **Coalesced remote stores matter far more than raw byte count.** A PCIe P2P
  store only coalesces into a full-width burst in the write-combining buffer
  when consecutive lanes of a sub-group write consecutive bytes. Partitioning
  a message into one *contiguous* slice per lane (as the original iSHMEM-IPC
  port did) defeats that coalescing and runs at a fraction of the achievable
  bandwidth. `coop_push_bytes_coalesced` assigns consecutive lanes to
  consecutive 16-byte elements for this reason; any new remote-write code path
  added here should follow the same pattern.
* **Push beats pull for the combine payload under all-to-all contention**,
  because a PCIe write is posted (no completion round trip) while a read is
  not; `DEEP_EP_LL_COMBINE_PUSH` therefore defaults to push. Pull is kept only
  as a fallback that needs no cross-PCIe visibility argument.
* **Self-sends never cross PCIe.** When the destination rank equals the
  source rank, both the dispatch-send and combine-send kernels use the plain
  local strided `coop_copy_bytes` instead of the posted-write push path, since
  there is nothing to pipeline for a local copy.
* **A larger, over-subscribed grid is wanted here, unlike the CUDA/NIC
  original.** Because every EU is itself the data mover (there is no
  device-initiated DMA/copy-engine offload for a SYCL kernel to post to), more
  resident sub-groups means more posted writes in flight, which hides PCIe
  store latency. Capping or shrinking the grid (e.g. via
  `DEEP_EP_LL_PACK_CHANNELS`) trades this away; see §8 for the specific
  `num_device_sms` naming caveat that affects this tuning.
* **Write-through stores (`DEEP_EP_LL_PUSH_MODE=-1`) are a documented negative
  result**: the write-allocate hint is only available on a narrower (8 B,
  versus 16 B) annotated store, so halving the store width costs more than
  the avoided local L2 write-allocate saves. It is kept only for reference;
  do not enable it.
* **The combine payload is twice the size of the dispatch payload** (BF16 rows
  vs. FP8), so combine is the more expensive phase; compressing the combine
  payload (as the internode path's `use_logfmt` does) would be the main
  remaining algorithmic lever if further throughput is needed.
* **`send_data` is reserved but unused** in the buffer layout and could be
  dropped at the cost of diverging from the internode layout (§2).

## 8. Device occupancy, and the `num_device_sms` naming trap

**Hardware.** `torch.xpu.get_device_properties` on Battlemage reports
`gpu_eu_count = 256`, `gpu_subslice_count = 32` — i.e. 32 Xe-cores x 8 EUs.

**The naming trap.** The host code calls `max_compute_units` `num_device_sms`
and the surrounding comments (inherited from the CUDA original, and shared
with `internode_ll.cpp`) treat it as the CUDA-SM analogue. On this part it is
the **EU count (256), not the Xe-core count (32)**. The unit a work-group is
actually scheduled onto is the Xe-core, so the value is **8x larger** than the
name implies. It feeds three heuristics:

1. `ll_num_warps()` — the `num_experts <= num_device_sms` threshold,
2. the `send_wgs = min(num_sms, num_device_sms)` grid cap,
3. `ll_pack_channels()` — `C = ceil(E / num_device_sms)`.

**Do not "correct" it.** Packing channels shrinks the grid, and this kernel
wants a large over-subscribed grid to hide PCIe store latency — the CUDA
instinct of "cap the grid at the SM count" does not transfer to this fabric
(see §7: the EU is the data mover, so more resident sub-groups means more
posted writes in flight). The constant is misleadingly named but empirically
the right one to tune against; comments at both use sites note this.

## 9. Testing

`tests/test_low_latency.py` supports `--mode {auto,intranode,internode}`
(`resolve_ll_mode`); `auto` picks intranode when all ranks are on one node.
Device affinity always honours `DEEP_EP_XPU_DEVICE_IDS` / `ZE_AFFINITY_MASK`.

```bash
source /opt/intel/oneapi/setvars.sh
export PYTHONPATH=$PWD:$PWD/tests
export ZE_AFFINITY_MASK=4,5,6,7 MASTER_ADDR=127.0.0.1 MASTER_PORT=30101
python -u tests/test_low_latency.py --mode intranode --num-processes 4 \
    --num-tokens 128 --hidden 7168 --num-topk 2 --num-experts 4
```

### Host-side correctness assertions

The test's exact-equality and `calc_diff` checks are evaluated on the **host**
(`ref_cpu()`), not on the XPU. On the XPU builds this suite targets, the *first*
reduction kernel launched against a buffer that the comm kernels just wrote can
observe stale device memory — a second identical reduction, and a host copy of
the same buffer, both return the correct answer. XPU-side `.sum()` / `calc_diff`
therefore reports failures the data does not contain. The checks are exact
comparisons on small tensors, so the host copy is cheap.
