# Internode NORMAL (high-throughput) dispatch/combine on XPU

**Scope.** The SYCL/iSHMEM implementation of the *normal* (high-throughput)
internode path:

| File | Contents |
|---|---|
| `csrc/modules/moe_ep/internode.cpp` | host entry points, launch-shape queries, co-residency clamp |
| `csrc/modules/moe_ep/internode_split.inc` | split-kernel dispatch/combine, forwarder and direct -- the default path (§8) |
| `csrc/modules/moe_ep/internode_direct_fused.inc` | forwarder-free ("direct") fused dispatch/combine (`DEEP_EP_SPLIT=0`) |
| `csrc/modules/moe_ep/internode_dispatch_fused.inc` | forwarder fused dispatch kernel |
| `csrc/modules/moe_ep/internode_combine_fused.inc` | forwarder fused combine kernel + `cached_notify` head transform |
| `csrc/modules/moe_ep/internode_notify_fused.inc` | `notify_dispatch` and control-plane cleaning |

This is **not** the low-latency path (`csrc/modules/moe_ep/internode_ll.cpp`, see
`docs/internode_ll_design.md`) and **not** intranode
(`csrc/modules/moe_ep/intranode.cpp`).

> **Terminology.** The intra-node leg is called **PCIE** throughout
> (`pcie_rank`, `kPCIESender`, `NUM_MAX_PCIE_PEERS`, `DEEP_EP_PCIE_*`): on Intel
> GPUs it is Level-Zero IPC over PCIe. `Config::num_sms` is `Config::num_eus`.

---

## 1. Topology

```
num_ranks  = num_rdma_ranks * num_pcie_ranks
rdma_rank  = rank / NUM_MAX_PCIE_PEERS      // which node
pcie_rank  = rank % NUM_MAX_PCIE_PEERS      // which GPU within the node
NUM_MAX_PCIE_PEERS = 8
```

| Leg | Transport |
|---|---|
| Between nodes | iSHMEM/IBGDA RDMA (`ishmemx_putmem_nbi_subgroup`) |
| Within a node | Level-Zero IPC peer-mapped pointers |

iSHMEM exposes a single flat PE space, so the forwarder kernels address a peer as
`dst_pe = dst_rdma_rank * num_pcie_ranks + pcie_rank`; the direct kernels use
`dst_pe == dst_rank`.

---

## 2. Path selection

| `DEEP_EP_SPLIT` | `DEEP_EP_DIRECT` | path |
|---|---|---|
| unset / `1` | unset / `1` | **split direct** (default, §8) |
| unset / `1` | `0` | split forwarder (§8) |
| `0` | unset / `1` | fused direct kernels (§3) |
| `0` | `0` | fused forwarder kernels (§4) |

Every rank must use the same setting; `Buffer.__init__` checks this (§8.2).

The direct kernels themselves are written for any `num_ranks >= 2`, but the
surrounding host path still restricts the supported shapes end to end:

* **`num_rdma_ranks` must be 2, 4 or 8.** Every non-cached dispatch first runs
  `notify_dispatch()`, whose launch switch (`csrc/modules/moe_ep/internode.cpp`) is
  instantiated only for those node counts, so e.g. a 3-node or 16-node run fails
  there before reaching the direct kernels.
* **`num_pcie_ranks` must be in `[2, NUM_MAX_PCIE_PEERS]`** and divide
  `num_ranks`. `dispatch_pcie_rdma()` / `combine_pcie_rdma()` reject a single
  PCIe peer per node (the RDMA-only path is not supported).
* **One channel must fit the device co-residency budget.** A channel costs
  `internode_direct_wgs_per_channel(num_ranks)` mutually-spinning work-groups;
  if that exceeds the budget, `fused_num_channels()` raises instead of launching
  an over-subscribed grid (§6.3).
* **At most 32 destination ranks per token.** The combine receiver reduces at
  most `DEEP_EP_DIRECT_LANE_BLOCK` (32) contributions per token; above 32 ranks
  `internode_combine()` checks the real fan-out of `is_token_in_rank` and raises
  if any token exceeds it.

`direct_mode_enabled()` / `internode_direct_enabled()` resolve the choice once;
`deep_ep.cpp` uses it for buffer sizing, launch shape and `send_rdma_head`
allocation.

---

## 3. Direct (forwarder-free) path

Selected with `DEEP_EP_SPLIT=0` (`DEEP_EP_DIRECT` unset or `1`); the split direct
variant is in §8. A token is RDMA-put straight into its final destination rank. There is no
node-local forwarding stage and the PCIE IPC plane is not used by these kernels.

```
dispatch : x -> send ring[dst_rank] -> [NIC] -> recv ring[src_rank] -> recv_x
combine  : x -> send ring[dst_rank] -> [NIC] -> recv ring[src_rank] -> combined_x
```

### 3.1 Protocol

Rings live on the symmetric heap, are dimensioned by `num_ranks`, and
`FusedSymBuffer` places each `(channel, rank)` region at the same symmetric
offset on every PE:

```
sender stages into  data.send_buffer(dst)   on PE me
puts into           data.recv_buffer(me)    on PE dst
tail AMO to         tail.buffer(me)         on PE dst      (same QP as the payload)
consumer credits    head.buffer(consumer)   on PE producer (QP channel + num_channels)
dst == rank         -> write data.recv_buffer(rank) directly + local system AMO
```

Per `(dst_rank, channel)` metadata is two ints `{start, end}` taken from
`gbl_channel_prefix_matrix`, published as `-v-1` so the receiver can distinguish
"written" from "cleared". The receiver's destination row is
`recv_gbl_rank_prefix_sum[src-1] + start`; tokens arrive in queue order and land
on consecutive `recv_x` rows.

Slot mapping is positional: the k-th token a channel sends to `dst` lands in ring
slot `k % cap`, and `send_rdma_head[token][dst] = k` recorded by dispatch is the
slot combine uses on the way back, so combine exchanges no metadata of its own.
`send_rdma_head` is allocated `{num_tokens, num_ranks}` in direct mode, and
`launch_direct_cached_notify_heads()` (the reverse scan that rewrites negative
entries to `-(next_valid_head)-1`) is the only preprocessing combine needs.

### 3.2 Rank blocking

The rank axis is split across work-groups:

```
nb  = ceil(num_ranks / DEEP_EP_DIRECT_RANK_BLOCK)   # rank blocks, RANK_BLOCK = 16
blk = min(RANK_BLOCK, num_ranks - rank_base)        # width of this block
```

| kernel | grid | decode |
|---|---|---|
| dispatch | `num_channels * 2 * nb` WGs | `channel = sm_id / (2*nb)`, `w = sm_id % (2*nb)`, `block = w / 2`, sender iff `w % 2 == 0` |
| combine | `num_channels * (nb + 1)` WGs | first `nb` WGs are senders (one per rank block), the last is the single receiver |

Every rank index inside a block is rebased by `rank_base` and every rank rotation
is a `% blk` rotation inside the block. At `nb == 1` both decodes collapse to
`sm_id / 2` / `sm_id % 2`.

The combine **receiver** is not rank-split -- it reduces contributions from every
rank into one output row -- so it keeps one work-group per channel and folds the
rank axis onto lane strips of `DEEP_EP_DIRECT_LANE_BLOCK` (32). With more than
one strip:

* all strips' expected heads are published **before** blocking on any of them,
  so the coordinator's `min` over live warps never sees a torn snapshot;
* `cached_tail` is reset per strip, because the lane's rank changes between
  strips. With a single strip it stays persistent.

All work-groups of a channel spin on each other and must be co-resident, so
`fused_num_channels()` divides the device co-residency budget by
`internode_direct_wgs_per_channel(num_ranks)` (§6).

### 3.3 Roles (block = 16 sub-groups)

| WG | role | warps | named barriers |
|---|---|---|---|
| even | dispatch sender | 7 senders + 1 coordinator | 1 |
| odd | dispatch receiver | `blk * rcv_split`, warp owns `(src_rank, sub)` | 0 |
| sender WGs | combine sender | `blk * snd_split`, warp owns `(dst_rank, sub)` | 0 |
| last WG | combine receiver | 15 receivers + 1 coordinator | 1 |

`rcv_split` / `snd_split` (`DEEP_EP_DIRECT_RCV_SPLIT` /
`DEEP_EP_DIRECT_SND_SPLIT`) select how many sub-warps cooperate on one
`(rank, channel)` queue, capped at `16 / blk`. The default is **1**: every
sub-warp of a queue must post on the same QP so RC ordering keeps the tail AMO
behind the payload WQEs, and a single warp publishes the tail.

With a split, sub-warp 0 is the only publisher (tail in combine, head credit in
dispatch) and publishes the `min` over an SLM progress board. Each board entry
holds the sub-warp's **next owned** position (dispatch: `sub`, then
`pos + rcv_split`; combine: `sub * chunk`, then the start of its next owned
chunk), clamped to the queue length, so the `min` is exactly the contiguous
completed prefix and a sub-warp still waiting for its first credit does not pin
it at 0. The publisher also keeps publishing while it spins (on credit in
combine, on the tail in dispatch), because the progress it waits for can only
come from a peer that first sees the other sub-warps' progress.

### 3.4 Ring capacity

The rings cost `num_channels * num_ranks * cap * bytes_per_token * 2` bytes,
which grows linearly in the world size while the symmetric heap does not.
`direct_adaptive_cap()` therefore shrinks `cap` to fit `num_rdma_bytes` instead
of failing; a smaller cap costs round trips, never correctness. The fitted cap
is rounded down to a multiple of `chunk` -- both senders put whole chunks at
chunk-aligned ring positions and do not handle ring wrap inside a put. The floor
is `cap >= 2 * chunk` (`Config` requires `rdma_send <= rdma_recv / 2`, and the
combine sender's credit wait assumes a full chunk fits). If even the floor does
not fit, the floor is returned and `deep_ep.cpp` raises: dispatch against
`internode_direct_rdma_bytes_required()`, combine against
`internode_direct_combine_rdma_bytes_required()` at its own adapted cap (an FP8
dispatch can fit while the following BF16 combine does not). The non-cached
`notify_dispatch()` clean is passed the same adapted dispatch cap.

All inputs are symmetric, so every PE derives an identical cap with no extra
communication. Dispatch and combine are separate epochs over separate planes and
size from their own `bytes_per_token`; the monotonic head counter recorded by
dispatch is reduced modulo the *combine* cap on both combine sides, so the two
caps need not agree.

The control-plane extents used by the inter-epoch clean are
`direct_dispatch_clean_meta()` / `direct_combine_clean_meta()`. The clean runs
inside `dispatch_pcie_rdma` / `combine_pcie_rdma`, fenced by
`ishmem_barrier_all()` on both sides.

---

## 4. Forwarder path

Selected with `DEEP_EP_SPLIT=0 DEEP_EP_DIRECT=0`; the split forwarder variant is in §8. A token bound for another node is RDMA'd
**once** to `(dst_rdma, src_pcie)` and then forwarded over the intra-node IPC leg
to `(dst_rdma, dst_pcie)`; same-node tokens go over PCIE IPC directly. That
intermediate hop is the reason for the distinct *forwarder* warp role.

### 4.1 Grid / block shape

| | dispatch | combine |
|---|---|---|
| Grid | `num_channels * 2` WGs | `num_channels * 2` WGs |
| WG parity | even `sm_id` = forwarder, odd = sender/receiver | odd `sm_id` = forwarder, even = PCIE-sender / RDMA-receiver |
| Block | `(7 + 1 + 8) * 32 = 512` WI = 16 sub-groups | `(kForwarders + 1) * 32` |
| Roles | `kRDMASender`, `kRDMASenderCoordinator`, `kRDMAAndPCIEForwarder`, `kForwarderCoordinator`, `kPCIEReceivers` | `kPCIESender`, `kPCIEAndRDMAForwarder`, `kRDMAReceiver`, `kCoordinator` |

Combine's shape is templated on the RDMA-rank count `R` (`FusedCombineShape<R>`):

```
kWarpsPerForwarder = max(1, DEEP_EP_COMBINE_FWD_WARPS(=24) / R)
kForwarders        = R * kWarpsPerForwarder
kRDMAReceivers     = kForwarders - NUM_MAX_PCIE_PEERS
```

A dispatch work-group keeps all 16 sub-groups even when `num_pcie_ranks < 8` so
the named-barrier arrive-counts stay compile-time constants. Idle *forwarder*
warps still enter the 9-way forwarder barrier exactly once; idle sender/receiver warps
enter no barrier and return. `(warp_id + channel_id) % 8` is a bijection, so
exactly `num_pcie_ranks` warps stay live.

### 4.2 Named barriers

Warp-subset synchronization uses SPIR-V `cl_khr_subgroup_named_barrier`.
**The count is expressed in SUB-GROUPS, not work-items.**

| Site | `named_barrier_init` count | Participants |
|---|---|---|
| dispatch `nb_rdma_sender` | `DEEP_EP_FUSED_SENDER_WARPS + 1` = 8 | warps 0-6 senders + warp 7 coordinator |
| dispatch `nb_forwarder` | `NUM_MAX_PCIE_PEERS + 1` = 9 | warps 0-7 forwarders + warp 8 coordinator |
| combine `nb_fwd` | `kForwarders + 1` | forwarder-WG warps + coordinator |
| combine `nb_rcv` | `kRDMAReceivers + 1` | receiver-WG warps + coordinator |
| combine `nb_d0..nb_d7` | `kWarpsPerForwarder`, one handle per destination RDMA rank | forwarder sub-warps |

Hard IGC constraints:

1. A handle returned by `named_barrier_init()` must be a **plain SSA local of the
   function that calls `work_group_named_barrier()`** -- no struct members,
   function arguments, PHI nodes, GEPs or SLM round-trips. Handles are
   materialized unconditionally at the top of the kernel lambda and used only
   through *literal* `if`/`else`, which is why the per-destination barrier is an
   if/else chain on `dst_rdma_rank` rather than an array index.
2. Any external/outlined device function inside a named-barrier kernel triggers
   `More than 1 kernel attribute defined NBarrierCnt`, so every kernel that links
   IBGDA code must be built with `-DISHMEMI_IBGDA_BNXT_NOINLINE=` (empty), and
   iSHMEM itself with `-DISHMEMI_IBGDA_BNXT_NOINLINE=OFF`.
3. Barrier count is a complexity limit, not a fixed number: inside the fused
   combine kernel 8 named barriers compile and 9 raise an IGC internal compiler
   error. Combine declares `2 + num_rdma_ranks`, so combine supports
   `num_rdma_ranks <= 4`; `R = 8` exists for dispatch only. The budget must be
   re-measured by bisection after any significant kernel growth.
4. SLM subset barriers deadlock -- only hardware named barriers give guaranteed
   cross-sub-group forward progress.

### 4.3 Buffers

RDMA-side (symmetric heap, `FusedSymBuffer`, per `(dst_rdma_rank, channel)`):

| Buffer | Elements | Purpose |
|---|---|---|
| `rdma_channel_data` | `num_max_rdma_chunked_recv_tokens` slots | token payload ring |
| `rdma_channel_meta` | `num_pcie_ranks*2 + 2` ints | per-channel prefix start/end metadata |
| `rdma_channel_head` | 1 x `uint64` | consumer credit |
| `rdma_channel_tail` | 1 x `uint64` | producer cursor |

PCIE-side (IPC peer-mapped, `FusedAsymBuffer`, per `(peer, channel)`): all
cross-rank PCIE traffic is a **push**, so `pcie_channel_x`, `pcie_channel_tail`
and `pcie_channel_prefix_*` live in the write-remote pointer and
`pcie_channel_head` in the read-self pointer. There is no IPC pull-read anywhere.

Both rings are head/tail credit rings: the producer spins until
`tail - head <= capacity - chunk`, writes the payload, fences, then bumps the
tail.

### 4.4 Dispatch flow

1. **Layout** (`layout.cpp`): `get_dispatch_layout()` produces
   `num_tokens_per_rank`, `num_tokens_per_rdma_rank`, `num_tokens_per_expert`,
   `is_token_in_rank`.
2. **`notify_dispatch`** (`internode_notify_fused.inc`): exchanges per-channel
   counts and produces `gbl_channel_prefix_matrix` /
   `rdma_channel_prefix_matrix`, i.e. each `(rank, channel)` pair's contiguous
   token block. It is a separate set of submissions because every cross-PE
   barrier is a host-side `ishmem_barrier_all()`, and it also cleans both
   control planes between two of those barriers.
3. **Fused kernel:**
   - `kRDMASender` (warps 0-6) reads its token block and stages tokens into the
     symmetric send window under the per-`dst_rdma_rank` lock.
   - `kRDMASenderCoordinator` (warp 7) issues `ishmemx_putmem_nbi_subgroup` per
     ready chunk, then `ishmemx_fence_qp` + `ishmemx_long_atomic_add_qp` on the
     same QP to publish the tail.
   - `kRDMAAndPCIEForwarder` (warps 0-7 of the forwarder WG) polls the RDMA tail,
     `lsc_fence_sysacq()`, reads the payload with `ld_nc_global_v` and pushes it
     over IPC into the destination PCIE peer's `pcie_channel_x`.
   - `kForwarderCoordinator` (warp 8) publishes PCIE tails and recycles RDMA head
     credit.
   - `kPCIEReceivers` (warps 8-15) drain `pcie_channel_x` into `recv_x` and write
     back head credit.

The per-`dst_rdma_rank` SLM locks (`smem_lock`) are acquired serially: a
sub-group is one lock-stepped EU thread, so a sub-group must hold at most one
lock at a time or its lanes deadlock against each other.

### 4.5 Combine flow

Combine is dispatch reversed, plus the head-transform half of `cached_notify`:

- `kPCIESender` pushes reduced tokens into the forwarder peer's PCIE ring.
- `kPCIEAndRDMAForwarder` drains the PCIE ring, reduces and RDMAs back.
- `kRDMAReceiver` drains the RDMA ring into the final output.
- `kCoordinator` handles credits and participates in both named barriers.

The PCIE sender splits its work two ways. `snd_split` gives each destination
extra sender warps owning disjoint subsets of the RDMA lanes; `tok_split` splits
one queue's token stream, so sub-warp `t` handles the chunks `c` with
`c % tok_split == t` at their fixed slots (`position % cap`), publishes its
next-chunk position in SLM, and only sub-warp 0 writes `ch_tail` with the `min`
over sub-warps -- the tail therefore only ever exposes the contiguous completed
prefix.

**Token-count rule.** `x.size(0)` is an *allocation* size: `dispatch()` is always
called with `num_worst_tokens`, so `recv_x` is padded. The PCIE sender must end
the last block at `gbl_rank_prefix_sum[num_ranks-1]`, not at `x.size(0)`; both
ends are `min()`-clamped. Never use a tensor's row count as a logical token count
-- the logical count lives in the prefix sums.

---

## 5. Transport and memory invariants

These apply to both paths:

* Queue counters use `uc_load` / `uc_store`; payload reads use
  `lsc_fence_sysacq()` + `ld_nc_global_v` and payload writes `st_na_global_v` +
  `lsc_fence_sysrel()`. NIC- and P2P-delivered bytes are not coherent with the Xe
  cache hierarchy.
* Payload goes out with `ishmemx_putmem_nbi_subgroup(..., qp_id, ...)` and is
  released by `ishmemx_fence_qp` + `ishmemx_long_atomic_add_qp` on the **same**
  QP, so RC in-order delivery orders flag `c` behind chunk `c`. A local system
  atomic is used when the destination is this rank. The fence and the blocking
  (non-NBI) AMO are unconditional.
* QP index is `channel_id % qps_per_pe` for payload and tail,
  `(channel_id + num_channels) % qps_per_pe` for head credit.
* `ishmem_quiet()` is never used.
* Spin loops are bounded by `kFusedSpinCap`, so a lost completion surfaces as a
  diagnostic instead of an unkillable hang.
* A sub-warp that owns no work, or has drained its share, must publish "past the
  end" on the SLM progress board; otherwise the contiguous-prefix `min` pins the
  tail/head at 0. The single tail publisher must keep publishing from inside its
  flow-control spin, because the credit it waits for can only be produced by a
  consumer that first sees the tail move.
* `hidden` is a runtime value (`hidden_int4`); no new instantiation is needed for
  a new hidden size.

---

## 6. Configuration surface

### 6.1 Python (`deep_symm/moe_ep/buffer.py`)

- **`Buffer.num_eus`** -- default `20`. Must be even; `Buffer.set_num_eus()`
  asserts evenness.
- **`Config(num_eus, pcie_send, pcie_recv, rdma_send, rdma_recv)`** -- chunk
  sizes from `get_dispatch_config()` / `get_combine_config()`. Invariants
  enforced in `csrc/modules/moe_ep/configs.h`: `send < recv`,
  `rdma_send <= rdma_recv / 2`, and `rdma_recv` aligned up to a multiple of
  `rdma_send`.
- **`ISHMEM_IBGDA_QPS_PER_PE`** -- set via `setdefault` from `num_qps_per_rank`,
  clamped to `[1,16]` and rounded up to a power of two (16 in practice). For the
  normal path this is a **correctness requirement**: with one QP per PE every
  channel's RDMA sender drives the same send queue, and once several channels
  share it the run intermittently hangs or drops tokens. The LL branch of
  `buffer.py` is independent.

### 6.2 Native env knobs

| Var | Default | Meaning |
|---|---|---|
| `DEEP_EP_DIRECT` | `1` | `0` selects the forwarder variant (split §8, or fused §4 with `DEEP_EP_SPLIT=0`). |
| `DEEP_EP_PCIE_RANKS` | `min(num_ranks, 8)` | Ranks per node for `Buffer` and the buffer size hints; must divide `num_ranks`. |
| `DEEP_EP_DIRECT_RANK_BLOCK` | `16` | Global ranks per work-group (§3.2); lowering it forces the multi-block path. |
| `DEEP_EP_DIRECT_LANE_BLOCK` | `32` | Lane-strip width of the combine receiver (§3.2). |
| `DEEP_EP_DIRECT_RCV_SPLIT` | `1` | Dispatch-receiver sub-warps per `(rank, channel)` queue, capped at `16 / blk`. |
| `DEEP_EP_DIRECT_SND_SPLIT` | `1` | Combine-sender sub-warps per `(rank, channel)` queue, capped at `16 / blk`. |
| `DEEP_EP_FUSED_MAX_SMS` | device-derived | Overrides the co-residency/QP clamp (§6.3). Rounded down to even; logs to stderr. |
| `DEEP_EP_COMBINE_SND_SPLIT` | `min(kNumRDMARanks, 8 / num_pcie_ranks)` | Forwarder combine PCIE-sender sub-warps per destination (§4.5). |
| `DEEP_EP_COMBINE_TOK_SPLIT` | `8 / (num_pcie_ranks * snd_split)` | Forwarder combine token-stream split (§4.5); `=1` disables. |
| `DEEP_EP_PCIE_BYTES` / `DEEP_EP_RDMA_BYTES` | launcher-set | Buffer sizing for the test run. |
| `DEEP_EP_SPLIT` | `1` | Split-kernel path (§8, default) for both forwarder and direct; `0` selects the fused kernels. Must match on every rank. |
| `DEEP_EP_SPLIT_XE_CORES` | device-derived | Xe-core count used to size split grids (B70: 32). |
| `DEEP_EP_SPLIT_SEND_WGS` / `DEEP_EP_SPLIT_COPY_WGS` | `xe` / `4*xe` | Split send-grid / copy-grid WGs (capped at 2048). |
| `DEEP_EP_SPLIT_PUT_TOKENS` | `4` | Max tokens coalesced into one RDMA put by split senders. |
| `DEEP_EP_SPLIT_HOST_BARRIER` | `0` | `1` replaces the split device op-barrier with host `wait` + `ishmem_barrier_all`. |

Plus the iSHMEM/BMG matrix: `ISHMEM_IB_ENABLE_IBGDA=1`,
`ISHMEM_IBGDA_DIRECT_DOORBELL=1`, `ISHMEM_IBGDA_BAR_BACKEND=igub`,
`ISHMEM_ENABLE_GPU_IPC=0`, `ISHMEM_SYMMETRIC_SIZE`, per-rank `ISHMEM_IBGDA_NIC`,
`ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, per-rank `ZE_AFFINITY_MASK`.

### 6.3 Grid clamp and channel count

`fused_max_coresident_sms()` (`csrc/modules/moe_ep/internode.cpp`):

```
sms         = min(dispatch_cap, combine_cap)       // driver max-coresident-WG query
qp_safe_sms = 2 * kSafeChannelsPerQp(=2) * qps_per_pe
safe_sms    = max(kEmpiricalSafeSms(=8), qp_safe_sms)
sms         = min(sms, safe_sms); sms -= sms % 2; sms = max(sms, 2)
```

The direct and forwarder kernels have separate co-residency budgets and separate
cache entries; the direct query is not templated on the rank count, so one query
answers for every world size.

`Buffer::fused_num_channels()` then resolves
`min(config.num_eus, limit) / wgs_per_channel`, where `wgs_per_channel` is 2 for
the forwarder path and `internode_direct_wgs_per_channel(num_ranks)` for the
direct path. Work-groups of a channel spin on each other, so the grid must stay
within the co-residency bound: oversubscribing it is a slowdown, because a
resident work-group occupies its Xe core while waiting for a partner that cannot
be scheduled. Requesting more `num_eus` than the bound is free -- it is clamped.
A `num_eus` request smaller than one channel's cost still yields one channel; but
if one channel needs more work-groups than the co-residency `limit` itself, the
direct path raises (use `DEEP_EP_DIRECT=0`) rather than launching a grid whose
producers can fill their rings while their consumers are unscheduled.

---

## 7. Testing and validation

### 7.1 Running the tests

Example run on a 2-node setup (set up per your own cluster/container environment;
`run.sh` stands for your launcher script):

```bash
docker rm -f <node0> <node1>
rm -f /dev/shm/sem.psm3* /dev/shm/psm3_* /dev/shm/sem.ishmem* /dev/shm/*ishmem* \
      /tmp/deep_ep_xpu_ipc_*.sock
env ISHMEM_DIR=<ishmem-install> SKIP_BUILD=1 TIMEOUT_SEC=900 \
    NUM_PROCESSES=2 NUM_TOKENS=$T HIDDEN=7168 NUM_TOPK=2 NUM_EXPERTS=8 \
    DEEP_EP_PERF_TOKENS=$T \
    DEEP_EP_PCIE_BYTES=536870912 DEEP_EP_RDMA_BYTES=536870912 \
    ISHMEM_SYMMETRIC_SIZE=1073741824 \
    bash run.sh
```

Drop `DEEP_EP_PERF_TOKENS` to run the full correctness matrix (64 `passed`
lines).

Rules:

- `DEEP_EP_PERF_TOKENS` implies `DEEP_EP_MIN=1` and `DEEP_EP_PERF=1`, which
  reduces the run to 2 configurations. Perf mode does not validate correctness.
- Gates must run at 2048+ tokens and hidden 7168; small shapes are blind to the
  protocol bugs this path has had.
- Judge hang-vs-slow by log mtime advancing, not by return code: the first launch
  spends a long time in SPIR-V JIT.
- `run.sh` forwards environment variables only through its explicit
  `_add_opt_genv` whitelist -- a new variable does nothing until it is added
  there.
- Containers share GPUs and NICs, so run only one 2-node simulation at a time.
- Report intermittent results as `k/N`.

`tests/test_internode.py` checks `x` against `5e-4` for the FP8 random case and
`5e-6` otherwise, and checks `topk_weights` strictly (`tw_diff < 1e-9`).

### 7.1.1 Input dtypes

Dispatch is byte-based, so it accepts BF16 and FP8 (the FP8 path is a
`(x_e4m3, per-128 float32 scales)` tuple). Combine reduces in float and is
templated on the element type (`EpDtypeTraits<dtype_t>` in `api.hpp`) for all
three paths (split, direct, fused); only BF16 is instantiated. FP32 is not
supported because no MoE model in use has FP32 activations.

### 7.2 Build

Use the internode build script -- the generic `build.sh` builds without iSHMEM
and compiles this path out:

```bash
ISHMEM_DIR=<ishmem-install> ./build_deepsymm_with_ishmem.sh
```

The script is the source of truth for the build environment. It:

- sources `/opt/intel/oneapi/setvars.sh --force` (provides `icpx`);
- sets `DEEPSYMM_USE_INTERNODE=1`, which appends `csrc/modules/moe_ep/internode.cpp` and
  `csrc/modules/moe_ep/internode_ll.cpp` to the `deep_symm.moe_ep._C` sources and defines
  `-DDEEPSYMM_USE_INTERNODE`. Without it there is no internode kernel in the
  `.so` at all (`setup.py` defaults the flag to off);
- resolves iSHMEM through `$ISHMEM_DIR/lib/pkgconfig` and hard-errors if
  `DEEPSYMM_USE_INTERNODE=1` but iSHMEM cannot be resolved;
- unsets `TORCH_XPU_ARCH_LIST` / `XPU_AOT_TARGETS`. At
  `DEEPSYMM_USE_INTERNODE=1`, `deep_symm.moe_ep._C` links through the SYCL RDC
  device-link path (`-fsycl-rdc`, `-fsycl-targets=spir64`) against the extracted
  iSHMEM archive objects, with no per-extension `-Xs "-device ..."` AOT step; the
  resulting `sycl_dlink.o` carries the broad device list. A narrow (bmg-only)
  device list is unstable and surfaces as `DEVICE_LOST`;
- removes `build/ishmem-sycl-dlink` and `build` first, forcing re-extraction of
  the iSHMEM archive objects and working around setuptools not tracking `.inc`
  dependencies -- an incremental build silently ignores an edit to any
  `internode_*_fused.inc`.

For a hand-rolled incremental rebuild, at minimum
`rm -rf build/ishmem-sycl-dlink` and `touch csrc/modules/moe_ep/*.cpp` before
`python setup.py build_ext --inplace`.

Verify after every build:

- `strings deep_symm/moe_ep/_C*.so | grep -m1 -- '-device '` lists the broad device set,
  not `-device bmg`;
- `strings deep_symm/moe_ep/_C*.so | grep -c ishmem` is non-zero and
  `python -c "import deep_symm.moe_ep._C"` imports cleanly;
- `strings deep_symm/moe_ep/_C*.so | grep <a-string-you-just-added>` confirms an `.inc`
  edit made it in.

Build inside the container when the host oneAPI version differs from the
container's.

### 7.3 Untested envelope

No evidence either way -- treat as unknown:

- `num_rdma_ranks == 4` on the forwarder path (needs 4 nodes).
- `num_pcie_ranks > 2`, i.e. the full `NUM_MAX_PCIE_PEERS = 8` shape.
- Token counts above 4096; experts/topk beyond 8/2 at large token counts.
- `ISHMEM_IBGDA_QPS_PER_PE=1` is known to hang this path.

## 8. Split-kernel path (default, `DEEP_EP_SPLIT=0` disables)

`csrc/modules/moe_ep/internode_split.inc` is the default internode NORMAL
path; the fused forwarder (§4) and direct (§3) kernels remain behind
`DEEP_EP_SPLIT=0`. `deep_ep.cpp` branches to `split_dispatch` /
`split_combine`, and `DEEP_EP_DIRECT` (default `1`) still picks forwarder vs
direct, so the default is **split direct**.

### 8.1 Idea

`notify_dispatch` already gives every rank the exact per-(src, dst) token
counts and prefix sums before any payload moves. The split path uses that to
**pre-plan every slot**, so no ring buffer, no head/tail credits and no
producer/consumer co-residency are needed. Each phase becomes its own kernel
that runs to completion, and each kernel can take the whole GPU, like the
low-latency path.

### 8.2 Buffers

- 1 MiB of control words is reserved at the end of both the RDMA and the PCIe buffers.
  - RDMA side: per-op arrival counters for dispatch, combine and the barrier (`long`, AMO).
  - PCIe side: per-(writer pcie rank, WG) epoch flags plus 8 barrier epoch slots.
- Data regions:
  - RDMA = `staging[peers][cap]` + `recv[peers][cap]`, with `peers` = R (forwarder) or N (direct).
  - PCIe = `N x cap` rows.
- `cap = min(rdma_data / (2 * peers * bpt), pcie_data / (N * bpt))`. A rank whose dispatch or combine
  token count exceeds `cap` raises (`TORCH_CHECK`); there is no automatic fallback to the fused path.
- Size the buffers with `Config.get_rdma_buffer_size_hint(hidden_bytes, num_ranks, num_max_tokens_per_rank=4096, num_pcie_ranks=0)`
  and `get_pcie_buffer_size_hint(...)` (same extra args; `num_pcie_ranks=0` resolves like `Buffer`:
  `DEEP_EP_PCIE_RANKS`, else `min(num_ranks, 8)`; `num_ranks > num_pcie_ranks` selects the internode layout).
  In split mode they return `ctrl + 2*peers*T*bpt` (RDMA) and `ctrl + N*T*bpt` (PCIe), with `bpt` padded to
  `kNumMaxScales`/`kNumMaxTopK`, and never less than `notify_dispatch`'s footprint + ctrl. Single-node shapes keep
  the intranode sizing. At H=7168, T=4096, 2x2 ranks: forwarder 250 MiB RDMA / 250 MiB PCIe, direct 499 MiB / 250 MiB.
- With `DEEP_EP_SPLIT=0` the hints use the runtime's fused layout helpers (`notify_dispatch` footprint, plus the
  direct rings on the direct path) at the `Config` ring caps and `num_eus` channels. At H=7168, 2x2 ranks,
  `Config(32,8,512,16,128)`: fused direct 497 MiB RDMA / 497 MiB PCIe, fused forwarder 248 MiB / 497 MiB.
- In split mode `notify_dispatch` runs with 1-token fused planes, so its writes/cleans stay at the buffer start;
  a `TORCH_CHECK` rejects buffers where they would reach the control block.
- `Buffer.__init__` all-gathers a path signature (`split`, `direct`, split grid sizes, host-barrier flag, buffer
  sizes) and raises if ranks disagree: mismatched paths or grids would otherwise deadlock.
- At hidden 7168 / topk 6 with 512 MiB RDMA and 1 GiB PCIe, 2x2 ranks gives about 9.2k tokens (forwarder) and about 4.6k tokens (direct).
- A dispatch packet holds `x | scales | topk_idx | topk_w | meta`, 16 B aligned. A combine packet holds `x | w`.

### 8.3 Kernels

| Op | Forwarder | Direct |
|---|---|---|
| dispatch | `layout` -> `fwd_send` (RDMA put to node peer) -> `fwd_forward` (P2P to owner) -> `recv` | `layout` -> `direct_send` (P2P same node, RDMA put remote) -> `recv` |
| combine | `fwd_comb_push` (P2P to forwarder) -> `fwd_comb_forward` (reduce + RDMA put) -> `reduce` | `direct_comb_push` -> `reduce` |

- Grids are sized from the Xe-core count. Send grids use `xe` WGs; copy grids use `4*xe` WGs of 512 work-items.
- `Config.num_eus` only sets `notify_dispatch`'s channel count (as in the hints); the fused co-residency clamp (§6.3) is skipped.
- Senders coalesce contiguous slot runs into one put (up to `PUT_TOKENS`).

### 8.4 Synchronization

- Completion across kernels uses epoch-based counters and flags, with no reset traffic.
- RDMA completion:
  - Every sender WG does `fence` + `atomic_add` on the receiver's counter. WG0 adds `2^20 - (G-1)`.
  - The receiver waits for `cnt >= epoch * 2^20`, independent of sender grid size.
- P2P completion: each writer WG stores the epoch into its own flag, and the reader polls `P x WGs` flags.
- Op-start ordering:
  - Non-cached dispatch is ordered by `notify_dispatch`'s host barrier.
  - Cached dispatch and combine launch a 1-subgroup device barrier: RDMA AMO to remote PEs plus a P2P epoch store into a **per-source** slot on same-node PEs.
  - Sharing one P2P atomic counter across GPUs lost updates and hung the barrier (reproduced on the
    2x2 harness, forwarder, 4096 tokens); per-source slots have a single writer each and do not.
  - `DEEP_EP_SPLIT_HOST_BARRIER=1` falls back to a host barrier.
- Every wait is bounded. On timeout it sets a sticky per-buffer flag in host memory, and the next split op on that buffer raises instead of reusing its regions.

### 8.5 Why split beats fused

- **Host synchronization.** Every fused op blocks the host three times
  (`queue.wait; ishmem_barrier_all; clean kernel; queue.wait; ishmem_barrier_all; kernel; queue.wait`),
  so Python/torch overhead of the next op cannot overlap GPU work. The split path enqueues all of its
  work and returns; its op-start ordering is a device barrier. This dominates at small batches.
- **Per-stage parallelism.** The fused kernel is limited to what can be co-resident (1 WG of 512
  work-items per Xe core), split into {sender, forwarder} WGs per channel with every pipeline stage
  sharing them. With 2 PCIe ranks only 2 of 8 forwarder and PCIe-receiver warps per channel are live
  (§4.1), and the rest spin on ring head/tail credits. Each split stage instead gets the whole GPU
  and needs no credits, because `notify_dispatch` already fixed every slot.
- The cost is that split stages run one after another instead of overlapping.

### 8.6 Limits

- `num_tokens <= cap` (§8.2).
- A combine row reduces at most 16 contributions (`kSplitMaxFanout`).
- Grids are capped at 2048 WGs (flag table size).
- Tested only on the 2x2 harness shape, up to 4096 tokens per rank.
- Supports 2, 4 or 8 nodes of <= 8 ranks; other shapes raise. The split kernels themselves take any node
  count, but every non-cached split dispatch first runs `notify_dispatch()` to size its regions, and that
  is instantiated only for 2/4/8 RDMA ranks (§2). The split checks enforce the same limit up front, so
  an unsupported shape fails with a clear message rather than inside `notify_dispatch()`.
- Total ranks therefore max out at 8 x 8 = 64 (the `num_ranks <= kSplitMaxCnt` = 4096 counter check never
  binds). In practice memory limits N first, because the per-source regions grow linearly with N. At H=7168
  (`bpt` = 15920 B) and T=4096 per rank:
  - PCIe ~ `N x 62 MiB`, and direct RDMA ~ `N x 124 MiB` (16 ranks: 1 / 2 GiB; 64 ranks: 3.9 / 7.8 GiB).
  - Forwarder RDMA scales with nodes, not ranks (`R x 124 MiB`; 8 nodes ~ 1 GiB).
  - With smaller buffers the per-source `cap` shrinks, and ops above it raise (§8.2).
- Split direct above 16 ranks: combine checks the routing fan-out on the host and raises if a token reaches more than 16 ranks.
