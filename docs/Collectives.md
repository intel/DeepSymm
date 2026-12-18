# Collectives

DeepSymm provides ring allgather and sum reduce-scatter implementations for Intel XPU. The native IPC implementation targets directly connected GPUs in one symmetric-memory domain. The iSHMEM implementation supports rings whose edges can independently use direct PCIe access or RDMA.

## Available collectives

| Operation | Backend | Python entry point | Supported dtype |
|-----------|---------|--------------------|-----------------|
| Allgather | IPC symmetric memory | `deep_symm.collectives.all_gather_into_tensor` | BF16, FP16, FP32, FP8 E4M3, FP8 E5M2, INT32, INT16, INT8 |
| Reduce-scatter (sum) | IPC symmetric memory | `deep_symm.collectives.reduce_scatter_tensor` | BF16, FP16, FP32 |
| One-shot allgatherv | IPC symmetric memory | `deep_symm.collectives.all_gatherv` | BF16, FP16, FP32, FP8 E4M3, FP8 E5M2, INT32, INT16, INT8 |
| One-shot reduce-scatterv (sum) | IPC symmetric memory | `deep_symm.collectives.reduce_scatterv` | BF16, FP16, FP32 |
| Ring allgather | IPC symmetric memory | `torch.ops.deep_symm.ring_allgather` | BF16, FP16, FP32, FP8 E4M3, FP8 E5M2 |
| Ring reduce-scatter (sum) | IPC symmetric memory | `torch.ops.deep_symm.ring_reduce_scatter` | BF16, FP16, FP32 |
| Ring allgather | iSHMEM | `deep_symm.collectives.ring_allgather_ishmem` (`torch.ops.deep_symm.ring_allgather_ishmem`) | Any contiguous XPU dtype |
| Ring reduce-scatter (sum) | iSHMEM | `deep_symm.collectives.ring_reduce_scatter_ishmem` (`torch.ops.deep_symm.ring_reduce_scatter_ishmem`) | BF16, FP32 |
| One-shot all-reduce (sum) | iSHMEM | `deep_symm.collectives.one_shot_all_reduce_ishmem` (`torch.ops.deep_symm.one_shot_all_reduce_ishmem`) | BF16, FP16, FP32 |
| Two-shot all-reduce (sum) | iSHMEM | `deep_symm.collectives.two_shot_all_reduce_ishmem` (`torch.ops.deep_symm.two_shot_all_reduce_ishmem`) | BF16, FP16, FP32 |
| Mailbox all-reduce (sum, in place, 2 ranks; experimental) | IPC symmetric memory | `deep_symm.collectives.experimental.mailbox_all_reduce_` (`torch.ops.deep_symm.experimental.mailbox_all_reduce_`) | BF16 |

`deep_symm.collectives.all_reduce_out_of_place(input, output, group=None)` is the unified entry point: it picks one-shot or two-shot by input size using `_ALL_REDUCE_LIMITS` in `deep_symm/collectives/__init__.py` (one-shot up to 2 ranks 256 KiB, 4 ranks 52 KiB, 8 ranks 72 KiB); it and `query_deepsymm_allreduce_size(world_size)` (which returns the largest size, in bytes, for which DeepSymm is preferred over oneCCL) support only 2, 4 and 8 ranks and raise `ValueError` otherwise. With 2 ranks, messages in (40 KiB, 1 MiB] go to a single-signal one-shot variant that uses one ready flag per call instead of per-work-group handshakes.

For small messages (up to 40 KiB) per-work-group signalling is sufficient, so they keep one-shot; above 1 MiB two-shot is used.

The iSHMEM functions own and reuse their symmetric allocations and are the recommended public API for mixed PCIe/RDMA rings.

## IPC collective dtypes

| API | BF16 | FP16 | FP32 | FP8 E4M3FN | FP8 E5M2 | INT32 | INT16 | INT8 |
|-----|------|------|------|------------|----------|-------|-------|------|
| `all_reduce_out_of_place` | Yes | Yes | Yes | No | No | No | No | No |
| `all_gather_into_tensor` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `all_gatherv` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| `reduce_scatter_tensor` | Yes | Yes | Yes | No | No | No | No | No |
| `reduce_scatterv` | Yes | Yes | Yes | No | No | No | No | No |

The corresponding PyTorch dtypes are `torch.bfloat16`, `torch.float16`,
`torch.float32`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch.int32`,
`torch.int16`, and `torch.int8`. Gather operations preserve the data without
quantization or scale conversion. Reductions support SUM only.
Input and output must be contiguous XPU tensors with the same dtype; all ranks
must agree on the dtype. FP64, other FP8 formats, INT64, UINT8, bool, and complex
dtypes are not supported by these IPC APIs.

## IPC gather/scatter API

```python
all_gather_into_tensor(input, group=None, out=None) -> Tensor
all_gatherv(input, split_sizes, group=None, out=None) -> Tensor
reduce_scatter_tensor(input, group=None, out=None) -> Tensor
reduce_scatterv(input, split_sizes, group=None, out=None) -> Tensor
```

These APIs take the input first and return the output tensor, allocating it when
`out=None`. The names do not imply PyTorch signature compatibility: there is no
`async_op` or `op` argument, and reductions always sum. The previous
`one_shot_all_gather`, `one_shot_all_gatherv`, `one_shot_reduce_scatter`, and
`one_shot_reduce_scatterv` Python names have been removed.

The equal-sized APIs concatenate or split dimension zero in process-group rank
order. `all_gather_into_tensor` multiplies its length by the group size;
`reduce_scatter_tensor` requires divisibility by the group size and divides it.
Both gather APIs support `torch.int32`, `torch.int16`, and `torch.int8` with
exact value preservation, without conversion to floating point. Reduction APIs
do not support these integer dtypes.

### XPU graph capture and replay

All four IPC gather/scatter APIs support XPU graph capture after an eager warm-up
that reserves sufficient workspace capacity on every rank. Prefer preallocated
`out=` tensors for capture. Different shapes, dtypes, split sizes, and work-group
counts reuse that capacity; growing the workspace during capture raises
`RuntimeError`.

Each work-group reads its iteration tag from a device tensor, selects the A/B
workspace slot, and advances the tag inside the collective kernel. No host
iteration increment is used for gather/scatter, including equal-split fast paths,
single-signal launches, and single-owner ring allgatherv.
Eager calls and graph replays use the same device-side state.
Inactive work-group iteration entries advance as well, so switching work-group
counts cannot leave stale tags or mismatched A/B slots.

The workspace cache key is only `(process_group, operation, device)`, not shape,
size, dtype, or split sizes. It reuses a byte-capacity high-water mark, growing
by at least 2x when necessary. Old allocation generations remain alive for
captured graphs and in-flight calls; their total data capacity is less than the
current generation's capacity. Graphs captured before growth continue to use
their original buffers and iteration state.
For groups larger than 16 ranks, immutable device offset tables have a separate,
small metadata cache indexed by split sizes and trailing element count. Warm up
those metadata configurations before capture; this does not allocate another
symmetric workspace per shape.
The cache is not stream-specific: calls and replays sharing a workspace must
remain ordered on one XPU stream, with matching collective order on all ranks.

### Variable-sized collectives

```python
from deep_symm.collectives import all_gatherv, reduce_scatterv

split_sizes = [0, 3, 5, 1]  # Dimension-zero lengths, in process-group rank order.
gathered = all_gatherv(local_shard, split_sizes, group=group)
reduced = reduce_scatterv(reduce_input, split_sizes, group=group)
```

All ranks must pass the same `split_sizes`, dtype, and trailing dimensions.
Inputs and optional `out=` tensors must be contiguous XPU tensors. Allgatherv
requires `local_shard.shape[0] == split_sizes[group_rank]` and returns
`(sum(split_sizes), *local_shard.shape[1:])`. Reduce-scatterv sums equally shaped
rank inputs with `reduce_input.shape[0] == sum(split_sizes)` and returns
`(split_sizes[group_rank], *reduce_input.shape[1:])`. Sizes must be non-negative
integers; individual empty shards and an entirely empty collective are supported.
Both APIs accept `group=None` (the default process group) and `out=None`
(allocate the result). They use one IPC kernel launch, without padding the
input/output tensors to equal sizes. Equal splits reuse the equal-sized kernels.
Large allgatherv calls with exactly one non-empty shard use a pipelined ring
at 512 KiB and above (more than two ranks); intermediate ranks relay slices
instead of the owner sending every copy. Other uneven splits use direct push.
Cross-rank metadata agreement is the caller's responsibility, as with the
equal-sized APIs.

Gather/scatter kernels default to at most 32 work-groups. Above four groups,
they use a local arrival counter and one ready flag per peer, rather than one
flag per peer per work-group; every writer still flushes its remote stores
before arrival. Small launches retain per-work-group signalling. Local
reduce-scatter contributions are read directly from the input, without an
inbox copy. Symmetric slot and signal strides stay fixed within an allocation
when sizes or dtypes change.

`DEEPSYMM_VARIABLE_NUM_WG` optionally fixes the work-group count for uneven
splits to an integer in `[1, 256]`. By default it is based on the largest shard,
capped at 32. Overrides above 32 retain per-work-group signalling and direct
push. Set the same value on all ranks before the first call.

To measure latency up to 1 MiB on GPUs 4, 5, 6, 7:

```bash
ZE_AFFINITY_MASK=4,5,6,7 mpirun -n 4 python tests/test_variable_collectives_perf.py \
    --sizes-kb=1,4,16,64,128,256,512,1024 --queued --baseline
```

Sizes refer to the **total allgather output / reduce-scatter input**, not the
per-rank shard. `--queued` submits work ahead of execution so XPU event timing
excludes Python submission gaps; without it, the eager event timing includes
those gaps. Event timing includes device event overhead and is not a profiler's
kernel-only duration. Replace `--baseline` with `--weights=1,2,3,4` for uneven
shards. Reported bus bandwidth is per rank, using
`total_bytes * (world_size - 1) / world_size / max_rank_mean_time`, in decimal GB/s.

## IPC all-reduce launch configuration

The IPC one-shot and two-shot all-reduce APIs support these environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `DEEPSYMM_ALLREDUCE_NUM_WG` | Automatic, based on message size | Fixed number of work-groups, from 1 to 256 |
| `DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG` | 8 | Subgroups per work-group, from 1 to 32, subject to the device's work-group limit |
| `DEEPSYMM_CROSS_SWITCH_WITH_UPI` | `0` (disabled) | Set to `1` on UPI-only cross-socket topologies (e.g. 8-GPU dual-NUMA systems without XeLink/NIC cross-socket links) to enlarge `query_deepsymm_allreduce_size(8)` from 400 KiB to 4 MiB (`4194304` bytes) |
| `DEEPSYMM_ALLREDUCE_MAX_BYTES` | Per `_ALL_REDUCE_LIMITS` (`2:1048576`, `4:393216`, `8:409600`) | Comma-separated `<world_size>:<bytes>` overrides for `query_deepsymm_allreduce_size(world_size)` (`bytes >= 0`; `0` disables DeepSymm all-reduce for that world size). Takes precedence over `DEEPSYMM_CROSS_SWITCH_WITH_UPI`. Example: `DEEPSYMM_ALLREDUCE_MAX_BYTES=8:4194304` |

Each subgroup has 32 work-items. A work-group must have at least as many
work-items as ranks. The settings apply to eager and out-of-place all-reduce,
not all-gather, reduce-scatter, or iSHMEM. Set the same values on every rank
before the first call and do not change them while workspaces or graphs are in use.

With the single-signal variant the `DEEPSYMM_ALLREDUCE_NUM_WG` default is one work-group per 256
vectors, at most 32, and larger values are capped at 32. All its work-groups must be resident at once, since each waits for the
peer's flag, which is sent only after every local work-group has arrived.

For eight work-groups with one subgroup each:

```bash
ZE_AFFINITY_MASK=2,3 DEEPSYMM_ALLREDUCE_NUM_WG=8 DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG=1 \
    mpirun --allow-run-as-root -np 2 python tests/test_allreduce_out_of_place.py --pti-profile
```

## Mailbox all-reduce (experimental)

The mailbox all-reduce is experimental: its Python API (`deep_symm.collectives.experimental`), its native ops and its behaviour may change, or it may be removed, without a deprecation period. The native ops are overloads of one op, `deep_symm::experimental` (an op namespace cannot contain a dot), so they are called as `torch.ops.deep_symm.experimental.<name>`; for example `torch.ops.deep_symm.experimental.mailbox_all_reduce_` is `deep_symm::experimental.mailbox_all_reduce_`. The kernel is in `csrc/modules/collectives/experimental/MailboxAllReduce.cpp`.

```python
from deep_symm.collectives.experimental import MailboxWorkspace, mailbox_all_reduce_
```

`mailbox_all_reduce_(x, workspace, deadline_s=2.0)` sums a `[rows, hidden]` BF16 tensor over the two ranks of a group in place, for latency-bound all-reduces of a few rows such as tensor-parallel decode on two GPUs. Each rank pushes its raw BF16 values into the peer's mailbox with uncached stores and polls its own mailbox with L1-uncached loads, so a call is one kernel with no signal round trip and no fence. The sum of the two BF16 values is formed in FP32 and rounded to BF16, the same on both ranks.

- Word format: an empty mailbox slot holds `0xffff`. A value that is itself `0xffff` (a NaN pattern) is announced in a parallel escape area instead (one bit per BF16), so a slot is full when it is not `0xffff` or its escape bit is set. The receiver empties every slot it read, so between calls the mailbox is all empty and nothing carries a call index (no tag can wrap). Over PCIe only the payload travels (plus an escape unit for a `0xffff` value). Correctness rests on an aligned 2-byte store landing whole, on the receiver's reset stores (L1-uncached, L3 write-back) being coherent with the peer's later writes, and on work-groups being dispatched in index order (a kernel may launch more work-groups than the GPU holds at once; each waits for the peer's work-group of the same index); see `csrc/modules/collectives/experimental/MailboxAllReduce.cpp`.
- `MailboxWorkspace(max_rows, hidden, group=None, cycle_hz=None)` holds one call site's mailbox (symmetric memory of the 2-rank group, `8 * max_rows * hidden` bytes) and its state. Construction is collective and cannot happen during an XPU graph capture; create it before the first capture that uses it. `cycle_hz` is the rate of the device cycle counter, which counts at the GPU clock, the wait deadline is converted with; `None` takes the device's entry of `MAILBOX_CYCLE_HZ` (by PCI device ID: `0x674F` / `0x6751` / `0x674C`, CRI, 2.5e9) and an unknown device raises.
- The call counters (one per sub-group) are a device tensor, so calls can be captured in an XPU graph and replayed. Calls of one workspace must run on one stream, in the same order and with the same rows on both ranks; `rows` may vary per call up to `max_rows` (at most 64), and `max_rows` itself costs nothing.
- Geometry: up to 80 KiB (and hidden > 2) a loop-free kernel with one 32-bit unit per work-item in work-groups of 128: the x load is issued before the call-counter load, the row comes from a multiply by a reciprocal instead of a division, x moves as one 32-bit word when 4-byte aligned, and the counters advance right after the send; above, with 16-byte aligned rows and `hidden % 8 == 0`, one 16-byte vector per work-item in work-groups of 256 up to 512 KiB, beyond that (or unaligned) a loop over at most 8192 work-items.
- A wait for the peer gives up after `deadline_s` (at most 4 s; the kernel spins on the device until then): the call's values become NaN, `workspace.failed()` is set on the device and `workspace.failed_host` (pinned host memory) for a host-side watchdog. Later calls of that workspace give up at once until both ranks call `workspace.reset()` (collective, outside of a capture), which returns the workspace to its initial state; graphs captured before stay valid.

Tests and benchmark (two ranks):

```bash
torchrun --standalone --nproc-per-node=2 tests/test_mailbox_all_reduce.py -v
torchrun --standalone --nproc-per-node=2 benchmarks/collectives/benchmark_mailbox_all_reduce.py --hidden 2560
```

## Build with iSHMEM

Set the internode flag and point `ISHMEM_DIR` (or `ISHMEM_ROOT`) to an installation containing `lib/pkgconfig/ishmem.pc` and `lib/libishmem.a`:

```bash
export DEEPSYMM_USE_INTERNODE=1
export ISHMEM_DIR=/opt/intel/ishmem
python setup.py build_ext --inplace
```

The iSHMEM ring/all-reduce operators are compiled into their own
`deep_symm_ishmem` extension whenever `ISHMEM_DIR`/`ISHMEM_ROOT` is set. It is
kept separate from `deep_symm_cpp` because `deep_symm_cpp` is AOT-compiled
(`spir64_gen`) by default, while the iSHMEM collectives need `-fsycl-rdc` plus
a dedicated `-fsycl-link` step that merges in iSHMEM's archive objects;
mixing an AOT-compiled device image into that merge produces a device image
whose kernel registration table doesn't match what the host side looks up.
Importing `deep_symm.collectives` does not initialize iSHMEM; initialization
happens on the first iSHMEM collective call, which also lazily `dlopen`s
`deep_symm_ishmem` via `torch.ops.load_library`.

## iSHMEM API

`RingTopology` describes the transport for each directed edge `rank -> (rank + 1) % world_size`. `False` selects direct access and `True` selects RDMA. For example, an eight-rank ring with RDMA on the `3 -> 4` and `7 -> 0` edges is:

```python
from deep_symm.collectives import (
    RingTopology,
    finalize_ring_ishmem,
    ring_allgather_ishmem,
    ring_reduce_scatter_ishmem,
)

topology = RingTopology.from_rdma_pairs(8, [(3, 4), (7, 0)])

gathered = ring_allgather_ishmem(
    local_shard,
    rank=rank,
    topology=topology,
)

# The leading dimension contains one reduce-scatter block per destination.
reduced = ring_reduce_scatter_ishmem(
    reduce_input,
    rank=rank,
    topology=topology,
)

finalize_ring_ishmem()
```

Both functions require contiguous XPU tensors. Allgather returns shape `(world_size, *local_shard.shape)`. Reduce-scatter requires `reduce_input.shape[0] == world_size` and returns `reduce_input.shape[1:]`. Call `finalize_ring_ishmem()` collectively after all ranks finish using the operators.

Every work-group uses iSHMEM on edges marked for RDMA; unmarked edges use a direct pointer.

The work-group configuration can be tuned with:

- `RING_ISHMEM_THREADS`: work-group size, a multiple of 32 in `[32, 1024]` (default `256`).
- `RING_ISHMEM_ALLGATHER_MAX_WG`: maximum allgather work-groups in `[1, 1024]`.
- `RING_ISHMEM_REDUCE_SCATTER_MAX_WG`: maximum reduce-scatter work-groups in `[1, 1024]`.

One-shot and two-shot all-reduce take a `PeerTopology` instead of a
`RingTopology`: `rdma_peers[i]` means "the link between this rank and peer `i`
uses RDMA" (the entry for this rank itself is ignored). They are hierarchical
(mirroring `Hier8*` in `Collectives.cpp`) and require an even `world_size >= 8`.
Ranks form two sockets/switches of `world_size / 2`; each rank reduces within
its socket over direct pointers, then exchanges the socket partial with a single
cross-socket partner `(rank + world_size / 2) % world_size`, which is the only
edge allowed to use RDMA. One-shot pushes the whole input to the socket peers,
which suits small/medium payloads; two-shot reduce-scatters/all-gathers chunks
inside the socket, which suits large payloads.

```python
from deep_symm.collectives import (
    PeerTopology,
    finalize_ring_ishmem,
    one_shot_all_reduce_ishmem,
    two_shot_all_reduce_ishmem,
)

# 8 ranks: only the cross-socket partner (rank + 4) % 8 is reached over RDMA.
partner = (rank + 4) % 8
topology = PeerTopology(tuple(peer == partner for peer in range(8)))

summed = one_shot_all_reduce_ishmem(local_input, rank=rank, topology=topology)
summed = two_shot_all_reduce_ishmem(local_input, rank=rank, topology=topology)

finalize_ring_ishmem()
```

`two_shot_all_reduce_ishmem` requires `input.numel() % topology.world_size == 0`.

## Tests

The iSHMEM ring correctness and latency test supports the repository's four- and
eight-rank topologies, comparing `ring_allgather_ishmem` and
`ring_reduce_scatter_ishmem` against `torch.distributed` before benchmarking
both implementations:

```bash
mpirun -n 4 python -u tests/test_ring_ishmem.py
```

Extra arguments can be passed to sweep shard sizes or adjust iterations, for
example:

```bash
mpirun -n 4 python -u tests/test_ring_ishmem.py \
    --sizes-mb 1,2,4,8,16,32,64 --warmup 10 --repeat 30
```
