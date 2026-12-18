"""XE3 BF16 and FP8 ring-attention interface for DeepSymm.

This module provides:
1) thin wrappers over C++ ring-attn entry points,
2) Level-Zero IPC-handle helpers for peer memory access, and
3) a unified distributed ring forward (`ring_attn_ipc_forward`).

IPC mappings use Level Zero handles, while peer payload copies use an
independent SYCL queue so the runtime can select a copy or compute engine. By
default each producer writes into its next peer's arena; setting
``IPC_CE_WRITE=0`` makes each receiver read peer memory instead. SYCL events
provide completion independently of the compute stream.
"""

from __future__ import annotations

import atexit
import hashlib
import logging
import math
import os
import struct
import threading
import time
import warnings
from contextlib import suppress
from dataclasses import replace
from typing import Sequence

_IPC_CE_WRITE_ENABLED = os.environ.get("IPC_CE_WRITE", "1") != "0"

if _IPC_CE_WRITE_ENABLED:
    os.environ.setdefault("NEOReadDebugKeys", "1")
    os.environ.setdefault("LimitBlitterMaxHeight", "64")
    os.environ.setdefault("PostBlitCommand", "1")
    os.environ.setdefault("CCL_SYCL_COPY_ENGINE", "1")
    os.environ.setdefault("CCL_SYCL_ALLTOALL_COPY_ENGINE", "1")

# These imports must follow the environment setup above, which configures the driver before torch loads it.
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from deep_symm import _C  # noqa: E402

_logger = logging.getLogger(__name__)
_logged_ipc_ce_modes = set()


def _maybe_contiguous(x: torch.Tensor | None) -> torch.Tensor | None:
    return x.contiguous() if x is not None and not x.is_contiguous() else x


def _require_symbol(name: str) -> None:
    if not hasattr(_C, name):
        raise RuntimeError(
            "Ring-attention kernels are not built in this extension. Rebuild with DEEPSYMM_ENABLE_RING_ATTN=1."
        )


def _rank(pg: dist.ProcessGroup | None) -> int:
    return dist.get_rank(pg)


def _world_size(pg: dist.ProcessGroup | None) -> int:
    return dist.get_world_size(pg)


def _device_index(device: torch.device) -> int:
    return torch.xpu.current_device() if device.index is None else device.index


_DEFAULT_CONTROL_TIMEOUT_MS = 120_000
_MAX_CONTROL_TICKET = (1 << 32) - 1
_NUM_RING_BUFFERS = 3


def _align_up(value: int, alignment: int = 256) -> int:
    return (value + alignment - 1) // alignment * alignment


def _slot_of_ticket(ticket: int, num_buffers: int) -> int:
    if ticket <= 0:
        raise ValueError(f"ticket must be positive, got {ticket}")
    return (ticket - 1) % num_buffers


def _control_timeout_ms() -> int:
    value = os.environ.get("DEEPSYMM_RING_IPC_TIMEOUT_MS")
    if value is None:
        return _DEFAULT_CONTROL_TIMEOUT_MS
    try:
        timeout_ms = int(value)
    except ValueError as exc:
        raise ValueError("DEEPSYMM_RING_IPC_TIMEOUT_MS must be a positive integer") from exc
    if timeout_ms <= 0:
        raise ValueError("DEEPSYMM_RING_IPC_TIMEOUT_MS must be a positive integer")
    return timeout_ms


def _ipc_ce_write_enabled() -> bool:
    return _IPC_CE_WRITE_ENABLED


def ring_attn_ipc_transport_mode() -> str:
    return "write" if _ipc_ce_write_enabled() else "read"


def _control_name(
    process_group: dist.ProcessGroup | None,
    kind: str,
    layout: tuple,
) -> str:
    """Build a launch-, group- and layout-specific POSIX shm name.

    Only information that is identical on every rank may enter the digest.
    A process-local counter must not: if one rank fails to build a relay the
    counters drift and the ranks never meet on a segment again. Launch
    uniqueness comes from the environment instead.
    """
    group = dist.group.WORLD if process_group is None else process_group
    token = "|".join(
        (
            "deepsymm-posix-control-v4",
            kind,
            os.environ.get("DEEPSYMM_RING_RUN_ID", ""),
            os.environ.get("TORCHELASTIC_RUN_ID", ""),
            os.environ.get("MASTER_ADDR", "localhost"),
            os.environ.get("MASTER_PORT", "29500"),
            str(getattr(group, "group_name", "world")),
            repr(layout),
        )
    )
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]
    return f"/deepsymm_ring_{digest}"


def _control_exchange(
    process_group: dist.ProcessGroup | None,
    kind: str,
    layout: tuple,
    packet: bytes,
    rank: int,
    world_size: int,
    control_slots: int | None = None,
):
    """Publish fixed-size bootstrap data through the POSIX shm control block."""
    _require_symbol("RingControl")
    control = _C.RingControl(
        _control_name(process_group, kind, layout),
        rank,
        world_size,
        min(2, world_size - 1) if control_slots is None else control_slots,
        len(packet),
        _control_timeout_ms(),
    )
    control.publish_handle(packet)
    gathered = [bytes(control.wait_handle(peer)) for peer in range(world_size)]
    control.barrier(1)
    return control, gathered


class _IpcPayloadCache:
    """L0 CE relay with ready/free tickets and optional producer writes.

    A persistent torch arena is exported once and pinned by native ownership.
    Its producer stream is synchronized before ready publication; local
    compute completion and remote read acknowledgement guard slot reuse.
    """

    def __init__(self, process_group, specs, device, metadata, reuse_cache):
        self.process_group = process_group
        self.rank = _rank(process_group)
        self.world_size = _world_size(process_group)
        self.next_rank = (self.rank + 1) % self.world_size
        self.prev_rank = (self.rank - 1) % self.world_size
        self.ce_write = _ipc_ce_write_enabled()
        self.reuse_cache = bool(reuse_cache)
        if self.rank == 0 and self.ce_write not in _logged_ipc_ce_modes:
            direction = "write" if self.ce_write else "read"
            env_value = "1" if self.ce_write else os.environ.get("IPC_CE_WRITE", "unset")
            _logger.info(
                "Ring IPC transport using Level Zero CE %s mode (IPC_CE_WRITE=%s)",
                direction,
                env_value,
            )
            _logged_ipc_ce_modes.add(self.ce_write)
        self.peer_rank = self.next_rank if self.ce_write else self.prev_rank
        self.mapping_user_rank = self.prev_rank if self.ce_write else self.next_rank
        self.device = device
        self.device_index = _device_index(device)
        self.control_timeout_ms = _control_timeout_ms()
        self.specs = tuple(specs)
        if any(math.prod(shape) == 0 for shape, _ in self.specs):
            raise ValueError("IPC payloads must be non-empty")

        self.num_buffers = min(_NUM_RING_BUFFERS, self.world_size - 1)
        self.staging_slot = self.num_buffers
        self.num_arena_slots = self.num_buffers + 1
        self.payload_nbytes = [
            math.prod(shape) * torch.empty((), dtype=dtype).element_size() for shape, dtype in self.specs
        ]
        offsets = []
        cursor = 0
        for nbytes in self.payload_nbytes:
            cursor = _align_up(cursor)
            offsets.append(cursor)
            cursor += nbytes
        self.slot_stride = _align_up(cursor)
        self.payload_offsets = [
            [slot * self.slot_stride + offset for slot in range(self.num_arena_slots)] for offset in offsets
        ]
        # The communication arena must be one explicitly owned L0 allocation.
        # Do not inherit the embedding framework's caching/virtual allocator.
        # Tensor views share ownership; the native export registry additionally
        # pins the storage until the remote mapping-close acknowledgement.
        _require_symbol("ring_attn_ipc_make_arena")
        self.arena = _C.ring_attn_ipc_make_arena(
            self.device_index,
            self.slot_stride * self.num_arena_slots,
        )
        self.payload_bufs = [
            [self.arena.narrow(0, offset, nbytes).view(dtype).view(shape) for offset in payload_slot_offsets]
            for (shape, dtype), nbytes, payload_slot_offsets in zip(
                self.specs, self.payload_nbytes, self.payload_offsets
            )
        ]
        self.slot_compute_done = [None] * self.num_arena_slots
        self.slot_export_ticket = [None] * self.num_arena_slots
        self.next_epoch = 1
        self.poisoned = False
        self._peer_closed = False
        self._control_closed = False
        self._pass_lock = threading.Lock()

        handle, offset = ring_attn_ipc_get_handle(self.arena)
        self.local_handle = handle
        packet_format = f"<{handle.numel()}sq"
        packet = struct.pack(packet_format, bytes(handle.tolist()), int(offset))
        self.control, gathered = _control_exchange(
            process_group,
            "mx-payload",
            (
                self.specs,
                tuple(metadata),
                self.slot_stride,
                self.num_arena_slots,
                "ce-write" if self.ce_write else "ce-read",
                "reuse" if self.reuse_cache else "fresh",
            ),
            packet,
            self.rank,
            self.world_size,
            self.num_buffers,
        )
        peer_handle_bytes, peer_offset = struct.unpack(packet_format, gathered[self.peer_rank])
        self.peer_handle = torch.tensor(list(peer_handle_bytes), dtype=torch.uint8)
        peer_base = ring_attn_ipc_open_peer(self.device_index, self.peer_handle)
        self.peer_arena_base = peer_base + peer_offset
        self.control.barrier(2)

    def validate_payloads(self, payloads):
        if tuple((tuple(t.shape), t.dtype) for t in payloads) != self.specs:
            raise ValueError("IPC payloads do not match the cached relay layout")
        if any(not t.is_contiguous() or t.device != self.device for t in payloads):
            raise ValueError("IPC payloads must be contiguous tensors on one device")

    def slot_payloads(self, slot):
        if not 0 <= slot < self.num_arena_slots:
            raise IndexError(f"slot {slot} is outside [0, {self.num_arena_slots})")
        return tuple(buffers[slot] for buffers in self.payload_bufs)

    def slot_buffer(self, slot):
        if not 0 <= slot < self.num_arena_slots:
            raise IndexError(f"slot {slot} is outside [0, {self.num_arena_slots})")
        return self.arena.narrow(0, slot * self.slot_stride, self.slot_stride)

    def reserve_epoch(self):
        if self.poisoned or self._peer_closed or self._control_closed:
            raise RuntimeError("this IPC relay is failed or closed")
        epoch = self.next_epoch
        if epoch * (self.world_size - 1) > _MAX_CONTROL_TICKET:
            raise OverflowError("ring transfer ticket exceeds uint32 range")
        self.next_epoch += 1
        return epoch

    def acquire_local_slot(self, slot):
        done = self.slot_compute_done[slot]
        if done is not None:
            deadline = time.monotonic() + self.control_timeout_ms / 1000.0
            while not done.query():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"rank {self.rank}: timed out waiting for slot {slot} compute")
                time.sleep(0)
            self.slot_compute_done[slot] = None

        ticket = self.slot_export_ticket[slot]
        if ticket is not None:
            self.control.wait_free(self.rank, _slot_of_ticket(ticket, self.num_buffers), ticket)
            self.slot_export_ticket[slot] = None

    def begin_pass(self, payloads):
        pass_base = self.acquire_pass()
        try:
            for destination, source in zip(self.slot_payloads(self.staging_slot), payloads):
                destination.copy_(source)
            self.producer_ready()
            return pass_base
        except BaseException:
            self.poisoned = True
            self._pass_lock.release()
            raise

    def acquire_pass(self):
        if not self._pass_lock.acquire(blocking=False):
            raise RuntimeError("concurrent forwards on one IPC relay are unsupported")
        try:
            epoch = self.reserve_epoch()
            self.acquire_local_slot(self.staging_slot)
            return (epoch - 1) * (self.world_size - 1)
        except BaseException:
            self.poisoned = True
            self._pass_lock.release()
            raise

    def exchange_fp8_scales(self, scale_k, scale_v, pass_base):
        packet_format = "<ff"
        packet = struct.pack(packet_format, scale_k, scale_v)
        epoch = pass_base // (self.world_size - 1) + 2
        if epoch >= _MAX_CONTROL_TICKET:
            raise OverflowError("FP8 scale exchange epoch exceeds uint32 range")
        self.control.publish_packet(packet, epoch)
        gathered = [self.control.wait_packet(rank, len(packet), epoch) for rank in range(self.world_size)]
        self.control.barrier(epoch + 1)
        return [struct.unpack(packet_format, item) for item in gathered]

    def producer_ready(self):
        # This is producer -> independent CE ordering, not a CE drain.
        # Do not remove it without a real cross-queue dependency.
        torch.xpu.current_stream(self.device).synchronize()

    def source_slot(self, pass_base, step):
        return self.staging_slot if step == 0 else _slot_of_ticket(pass_base + step, self.num_buffers)

    def publish_source(self, source_slot, ticket):
        control_slot = _slot_of_ticket(ticket, self.num_buffers)
        previous_ticket = ticket - self.num_buffers
        if previous_ticket > 0:
            self.control.wait_free(self.rank, control_slot, previous_ticket)
        if self.slot_export_ticket[source_slot] is not None:
            raise RuntimeError(f"slot {source_slot} still tracks an earlier export")
        self.slot_export_ticket[source_slot] = ticket
        self.control.publish_ready(self.rank, control_slot, ticket)

    def pull_payloads(self, peer_source_slot, local_dest_slot):
        # The SYCL copy queue belongs to THIS rank's device:
        # local destination <- prev_rank's exported source.
        # No command is submitted to the source rank's queue.
        token = ring_attn_ipc_p2p_copy_from_peer_ptr(
            self.slot_buffer(local_dest_slot),
            self.peer_arena_base + peer_source_slot * self.slot_stride,
            self.slot_stride,
            non_blocking=True,
        )
        return [token]

    def push_payloads(self, source_slot, source_payloads, peer_dest_slot):
        if source_slot is not None:
            token = ring_attn_ipc_p2p_copy_to_peer_ptr(
                self.slot_buffer(source_slot),
                self.peer_arena_base + peer_dest_slot * self.slot_stride,
                self.slot_stride,
                non_blocking=True,
            )
            return [token]

        # BF16/FP8 round 0 writes caller-owned K/V directly into the peer's
        # receive slot instead of first staging them through a local D2D copy.
        return [
            ring_attn_ipc_p2p_copy_to_peer_ptr(
                source,
                self.peer_arena_base + offsets[peer_dest_slot],
                nbytes,
                non_blocking=True,
            )
            for source, nbytes, offsets in zip(source_payloads, self.payload_nbytes, self.payload_offsets)
        ]

    @staticmethod
    def wait(pending):
        first_error = None
        for token in pending:
            try:
                ring_attn_ipc_p2p_copy_wait(token)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def record_local_consumer(self, slot):
        if self.slot_compute_done[slot] is not None:
            raise RuntimeError(f"slot {slot} still tracks earlier compute")
        done = torch.xpu.Event()
        done.record(torch.xpu.current_stream(self.device))
        self.slot_compute_done[slot] = done

    def end_pass(self, failed=False):
        self.poisoned |= failed
        self._pass_lock.release()

    def close_peer(self):
        if self._peer_closed:
            return
        ring_attn_ipc_close_peer(self.device_index, self.peer_handle)
        self._peer_closed = True

    def drop_arena_views(self):
        self.payload_bufs = []
        self.slot_compute_done = []
        self.slot_export_ticket = []
        # Called only after next_rank acknowledged closing its mapping to us.
        if self.local_handle is not None:
            ring_attn_ipc_put_handle(self.device_index, self.local_handle)
            self.local_handle = None
        self.arena = None

    def close_control(self):
        if self._control_closed:
            return
        self.control.close(self.rank == 0)
        self._control_closed = True


_IPC_PAYLOAD_CACHE: dict[tuple, _IpcPayloadCache] = {}
_IPC_UNCACHED_PAYLOADS: list[_IpcPayloadCache] = []
_IPC_TEARDOWN_ACTIVE = False


def _get_payload_cache_for_specs(process_group, specs, device, metadata, reuse_cache):
    if _IPC_TEARDOWN_ACTIVE:
        raise RuntimeError("cannot create or use an IPC ring during teardown")
    specs = tuple(specs)
    key = (
        id(process_group),
        _device_index(device),
        metadata,
        specs,
        _world_size(process_group),
        _ipc_ce_write_enabled(),
    )
    if not reuse_cache:
        cached = _IpcPayloadCache(process_group, specs, device, metadata, reuse_cache=False)
        # Retain failed non-cached forwards until coordinated teardown.
        # The peer may still be reading this arena.
        _IPC_UNCACHED_PAYLOADS.append(cached)
        return cached
    cached = _IPC_PAYLOAD_CACHE.get(key)
    if cached is None:
        cached = _IpcPayloadCache(process_group, specs, device, metadata, reuse_cache=True)
        _IPC_PAYLOAD_CACHE[key] = cached
    return cached


def _get_payload_cache(process_group, payloads, metadata, reuse_cache):
    if any(not tensor.is_contiguous() for tensor in payloads):
        raise ValueError("IPC payloads must be contiguous tensors")
    device = payloads[0].device
    if any(tensor.device != device for tensor in payloads):
        raise ValueError("IPC payloads must be on one device")
    specs = tuple((tuple(tensor.shape), tensor.dtype) for tensor in payloads)
    return _get_payload_cache_for_specs(process_group, specs, device, metadata, reuse_cache)


def _close_payload_caches(caches) -> None:
    caches = list(caches)
    locked = []
    try:
        for cache in caches:
            if not cache._pass_lock.acquire(blocking=False):
                raise RuntimeError("cannot clear an IPC ring while a forward is active")
            locked.append(cache)

        for device_index in sorted({cache.device_index for cache in caches}):
            torch.xpu.synchronize(device_index)
            # The IPC SYCL queue is not tracked by torch.xpu.synchronize().
            # This also retires abandoned completion tokens.
            _C.ring_attn_ipc_synchronize(device_index)

        for cache in caches:
            cache.control.publish_work_done(cache.rank)
        for cache in caches:
            cache.control.wait_work_done(cache.mapping_user_rank)
        for cache in caches:
            cache.close_peer()
            cache.control.publish_mapping_closed(cache.rank)
        for cache in caches:
            cache.control.wait_mapping_closed(cache.mapping_user_rank)
        for cache in caches:
            cache.drop_arena_views()
        for cache in caches:
            cache.close_control()
        for cache in caches:
            if cache in _IPC_UNCACHED_PAYLOADS:
                _IPC_UNCACHED_PAYLOADS.remove(cache)
    except BaseException:
        for cache in caches:
            cache.poisoned = True
        raise
    finally:
        for cache in reversed(locked):
            cache._pass_lock.release()


def ring_attn_ipc_clear_cache() -> None:
    global _IPC_TEARDOWN_ACTIVE
    if _IPC_TEARDOWN_ACTIVE:
        return

    _IPC_TEARDOWN_ACTIVE = True
    try:
        _close_payload_caches(list(_IPC_PAYLOAD_CACHE.values()) + list(_IPC_UNCACHED_PAYLOADS))
        _IPC_PAYLOAD_CACHE.clear()
    finally:
        _IPC_TEARDOWN_ACTIVE = False

    if hasattr(_C, "ring_attn_ipc_collect"):
        _C.ring_attn_ipc_collect()


def _atexit_clear_cache() -> None:
    try:
        ring_attn_ipc_clear_cache()
    except Exception as exc:
        with suppress(Exception):
            warnings.warn(f"IPC relay teardown was incomplete: {exc}", RuntimeWarning, stacklevel=2)


atexit.register(_atexit_clear_cache)


def ring_attn_fmha(
    q: torch.Tensor,
    local_k: torch.Tensor,
    local_v: torch.Tensor,
    peer_k: torch.Tensor | None = None,
    peer_v: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_softmax_lse: bool = False,
    valid_kv_len: int | None = None,
    peer_valid_kv_len: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Single-step ring-attention forward composed from round + IPC helpers."""
    _require_symbol("ring_attn_fmha_round")

    q = _maybe_contiguous(q)
    local_k = _maybe_contiguous(local_k)
    local_v = _maybe_contiguous(local_v)
    peer_k = _maybe_contiguous(peer_k)
    peer_v = _maybe_contiguous(peer_v)

    out, lse = ring_attn_fmha_round(
        q=q,
        k=local_k,
        v=local_v,
        out=None,
        lse=None,
        softmax_scale=softmax_scale,
        causal=causal,
        valid_kv_len=valid_kv_len,
    )

    if (peer_k is None) != (peer_v is None):
        raise ValueError("peer_k and peer_v must both be provided")

    if peer_k is not None and peer_v is not None:
        out, lse = ring_attn_fmha_round(
            q=q,
            k=peer_k,
            v=peer_v,
            out=out,
            lse=lse,
            softmax_scale=softmax_scale,
            causal=causal,
            valid_kv_len=peer_valid_kv_len,
        )

    if return_softmax_lse:
        return out, lse
    return out


def ring_attn_fmha_round(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    valid_kv_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one FMHA round, merging into out/lse (lse == -inf is the identity)."""
    _require_symbol("ring_attn_fmha_round")

    q = _maybe_contiguous(q)
    k = _maybe_contiguous(k)
    v = _maybe_contiguous(v)
    out = _maybe_contiguous(out)
    lse = _maybe_contiguous(lse)
    return _C.ring_attn_fmha_round(
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        causal,
        -1 if valid_kv_len is None else int(valid_kv_len),
    )


def ring_attn_fp8_round(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale_q: float,
    scale_k: float,
    scale_v: float,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    valid_kv_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one per-tensor E4M3 FMHA round, merging into BF16 out/lse."""
    _require_symbol("ring_attn_fp8_round")
    return _C.ring_attn_fp8_round(
        _maybe_contiguous(q),
        _maybe_contiguous(k),
        _maybe_contiguous(v),
        _maybe_contiguous(out),
        _maybe_contiguous(lse),
        softmax_scale,
        float(scale_q),
        float(scale_k),
        float(scale_v),
        -1 if valid_kv_len is None else int(valid_kv_len),
    )


def ring_attn_ipc_get_handle(src: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Export an IPC handle/offset and retain `src` in the native registry.

    Pair every successful export with ring_attn_ipc_put_handle only AFTER all
    remote users have closed their mappings. Export is not producer sync.
    """
    _require_symbol("ring_attn_ipc_get_handle")
    return _C.ring_attn_ipc_get_handle(src)


def ring_attn_ipc_open_peer(device_index: int, handle_blob: torch.Tensor) -> int:
    """Open Level-Zero peer IPC mapping and return peer base pointer."""
    _require_symbol("ring_attn_ipc_open_peer")
    return _C.ring_attn_ipc_open_peer(device_index, handle_blob)


def ring_attn_ipc_put_handle(device_index: int, handle_blob: torch.Tensor) -> None:
    """Release one export after all remote mappings have been closed."""
    _require_symbol("ring_attn_ipc_put_handle")
    _C.ring_attn_ipc_put_handle(device_index, handle_blob)


def ring_attn_ipc_close_peer(device_index: int, handle_blob: torch.Tensor) -> None:
    """Close a previously opened Level-Zero peer IPC mapping."""
    _require_symbol("ring_attn_ipc_close_peer")
    _C.ring_attn_ipc_close_peer(device_index, handle_blob)


def ring_attn_ipc_p2p_copy_from_peer_ptr(
    dst: torch.Tensor,
    peer_src: int,
    nbytes: int,
    non_blocking: bool = True,
) -> int:
    """Submit a receiver-initiated read on a dedicated Level-Zero CE.
    When `non_blocking=True`, return a completion token. The token must be
    passed to `ring_attn_ipc_p2p_copy_wait` before consuming `dst`.
    When `non_blocking=False`, wait before returning and return zero.

    The caller must order prior producers/users before submission and keep
    the peer mapping/source valid until completion. The native registry
    retains dst while pending, but does not prevent concurrent writes to it.
    Waiting does not insert dependencies into arbitrary SYCL streams.
    Native synchronize/close operations drain and retire outstanding tokens.
    """
    _require_symbol("ring_attn_ipc_p2p_copy_from_peer_ptr")
    return _C.ring_attn_ipc_p2p_copy_from_peer_ptr(dst, peer_src, nbytes, non_blocking)


def ring_attn_ipc_p2p_copy_to_peer_ptr(
    src: torch.Tensor,
    peer_dst: int,
    nbytes: int,
    non_blocking: bool = True,
) -> int:
    """Submit a producer-initiated write on a dedicated Level-Zero CE."""
    _require_symbol("ring_attn_ipc_p2p_copy_to_peer_ptr")
    return _C.ring_attn_ipc_p2p_copy_to_peer_ptr(src, peer_dst, nbytes, non_blocking)


def ring_attn_ipc_p2p_copy_wait(pending_copy: int) -> None:
    """Wait for and release a completion token returned by an IPC copy."""
    _require_symbol("ring_attn_ipc_p2p_copy_wait")
    _C.ring_attn_ipc_p2p_copy_wait(pending_copy)


def _merge_v3_round(
    out: torch.Tensor,
    lse: torch.Tensor,
    round_out: torch.Tensor,
    round_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one FP8 mixed round using its base-2 LSE representation."""
    round_lse = round_lse.transpose(1, 2)
    merged_lse = torch.logaddexp2(lse, round_lse)
    old_weight = torch.exp2(lse - merged_lse).unsqueeze(-1)
    round_weight = torch.exp2(round_lse - merged_lse).unsqueeze(-1)
    merged_out = out.float() * old_weight + round_out.float() * round_weight
    return merged_out.to(out.dtype), merged_lse


@torch.compiler.disable
def ring_attn_ipc_forward(
    process_group: dist.ProcessGroup | None,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float | None = None,
    dropout_p: float = 0.0,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    joint_tensor_key: torch.Tensor | None = None,
    joint_tensor_value: torch.Tensor | None = None,
    joint_strategy: str = "front",
    reuse_ipc_cache: bool = True,
    non_blocking_copy: bool = False,
    return_softmax_lse: bool = True,
    valid_kv_lens: Sequence[int] | None = None,
    precision: str = "fp8",
    quantization_backend=None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    value_mean: torch.Tensor | None = None,
    smooth_v: bool = True,
    qk_rotation: str | bool | None = "auto",
    rotation_seed: int = 42,
    outlier_heads: int | None = None,
    main_head_method: str | None = None,
    fp8_scale_mode: str = "per_head",
    outlier_mode: str = "k",
    fallback_backend: str = "mxfp8",
    fallback_qk_rotation: str = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Unified IPC P2P + ring-round FMHA forward interface.

    This entry point is designed so upstream frameworks can call DeepSymm
    directly without carrying a separate ring IPC implementation.

    Communication path:
        - export local IPC handle,
        - open peer mapping,
        - enqueue the next round's K/V copy,
        - run the current FMHA round,
        - wait for the copy completion token before the next round consumes it.

    By default, THIS rank's dedicated L0 CE writes the source into next_rank's
    arena. Set ``IPC_CE_WRITE=0`` to have each receiver read prev_rank's source
    into local memory instead.
    The host waits for every payload event before consuming the destination
    or acknowledging the peer source as free. `non_blocking_copy` is retained
    for API compatibility; this path always uses asynchronous CE submission.

    `valid_kv_lens` is the per-rank K/V valid length, indexed by rank, with
    exactly `world` entries. The ring needs *every* rank's length (it consumes
    each rank's block in turn), and under right-aligned SP padding the whole
    list is derivable locally as

        [max(0, min(orig_seq_len - r * L, L)) for r in range(world)]

    so passing it avoids a per-call collective entirely. If omitted, all ranks
    are treated as full-length blocks.

    ``precision="bf16"`` transports BF16 K/V and runs the BF16 round kernel.
        ``precision="fp8"`` uses per-tensor E4M3 Q/K/V and scalar scales.
        ``precision="fp8_mixed"`` uses MXFP4 Q/K plus MXFP8 P/V with block scales.
        ``precision="fp8_mixed_hmt"`` applies normalized HMT to Q/K before
        producing the same MXFP4 Q/K plus MXFP8 P/V payload format.
        ``precision="mxfp4"`` uses pure MXFP4 Q/K/P/V with block scales.
        ``precision="mxfp4_hmt"`` applies normalized HMT to Q/K before
        producing the same pure MXFP4 Q/K/P/V payload format.
        ``precision="mxfp8"`` uses SageAttention V2 MXFP8 Q/K/P/V with UE8M0
        block scales, optional V smoothing, and optional rh128 Q/K rotation.
        ``precision="phhybrid"`` runs per-head hybrid attention (``outlier_heads``
        BF16 outlier heads + ``main_head_method`` quantized main heads) per ring
        hop, selecting outliers independently for each K/V block and merging into
        the shared ``[B, H, Sq]`` base-2 LSE and BF16 output.

    ``quantization_backend`` may replace MX payload production for
    ``fp8_mixed``, ``fp8_mixed_hmt``, ``mxfp4``, ``mxfp4_hmt``, or ``mxfp8``
    when it implements the same prepared-buffer contract. Its format must
    match ``precision``.

    Passing ``q_scale``, ``k_scale``, and ``v_scale`` marks Q/K/V as externally
    quantized MX payloads and bypasses DeepSymm quantization. Quantized Q must
    have packed NHD shape ``[1, sequence, heads, 64]`` for ``fp8_mixed`` and
    ``mxfp4``, or ``[1, sequence, heads, 128]`` for ``mxfp8``. K/V and all
    scales may have any contiguous shape matching the native packed element
    counts. MXFP8 with ``smooth_v=True`` also requires ``value_mean`` with
    shape ``[1, heads, 128]``.
    """
    _require_symbol("ring_attn_ipc_get_handle")
    _require_symbol("ring_attn_ipc_p2p_copy_wait")

    precision = precision.lower()
    pure_fp8 = precision == "fp8"
    mixed_fp8 = precision in ("fp8_mixed", "fp8_mixed_hmt")
    pure_mxfp4 = precision in ("mxfp4", "mxfp4_hmt")
    pure_mxfp8 = precision == "mxfp8"
    is_phhybrid = precision == "phhybrid"
    prepared_mx = mixed_fp8 or pure_mxfp4 or pure_mxfp8
    scale_inputs = (q_scale, k_scale, v_scale)
    externally_quantized = any(scale is not None for scale in scale_inputs)
    if precision not in ("bf16", "fp8", "fp8_mixed", "fp8_mixed_hmt", "mxfp4", "mxfp4_hmt", "mxfp8", "phhybrid"):
        raise ValueError(
            "XE3 ring attention supports precision='bf16', 'fp8', 'fp8_mixed', "
            "'fp8_mixed_hmt', 'mxfp4', 'mxfp4_hmt', 'mxfp8', or 'phhybrid'"
        )
    if is_phhybrid:
        _require_symbol("attn_phhybrid_ring_round")
        from .phhybrid import phhybrid_ring_round

        if main_head_method is None:
            main_head_method = (
                os.environ.get("DEEPSYMM_PHHYBRID_METHOD", "").strip().lower()
                or os.environ.get("VLLM_OMNI_DEEPSYMM_PHHYBRID_METHOD", "").strip().lower()
                or "fp8"
            )
        if outlier_heads is None:
            raw_outliers = (
                os.environ.get("DEEPSYMM_PHHYBRID_OUTLIER_HEADS", "").strip()
                or os.environ.get("VLLM_OMNI_DEEPSYMM_PHHYBRID_OUTLIER_HEADS", "").strip()
            )
            # Leave the default unset so phhybrid_ring_round can choose
            # 1 for H > 1 and 0 for H == 1.
            outlier_heads = None if raw_outliers == "" else int(raw_outliers)
    if value_mean is not None and not pure_mxfp8:
        raise ValueError("value_mean requires precision='mxfp8'")
    if externally_quantized:
        if not all(scale is not None for scale in scale_inputs):
            raise ValueError("q_scale, k_scale, and v_scale must be provided together")
        if not prepared_mx:
            raise ValueError(
                "Q/K/V scales require precision='fp8_mixed', 'fp8_mixed_hmt', 'mxfp4', 'mxfp4_hmt', or 'mxfp8'"
            )
        if quantization_backend is not None:
            raise ValueError("quantization_backend cannot be combined with externally quantized Q/K/V")
        from .quantization import prepared_mx_from_tensors

        if pure_mxfp8:
            prepared_q, local_kv, payloads = prepared_mx_from_tensors(
                precision, q, k, v, q_scale, k_scale, v_scale, value_mean, smooth_v=smooth_v
            )
        else:
            prepared_q, local_kv, payloads = prepared_mx_from_tensors(precision, q, k, v, q_scale, k_scale, v_scale)
    else:
        if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
            raise ValueError("Q, K, and V must be on the same XPU device")
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise ValueError("Q, K, and V must have the same dtype")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("ring_attn_ipc_forward supports float16 and bfloat16")
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("Q, K, and V must be rank-4 [B, S, H, D]")
        if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
            raise ValueError("Q, K, and V must be contiguous")
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
            raise ValueError("Q, K, and V batch dimensions must match")
        if k.shape[2] != v.shape[2] or k.shape[3] != q.shape[3]:
            raise ValueError("K/V heads must match, and K head_dim must match Q head_dim")
        if q.shape[2] % k.shape[2] != 0:
            raise ValueError("Q heads must be divisible by KV heads")
        if q.requires_grad or k.requires_grad or v.requires_grad:
            raise ValueError("ring_attn_ipc_forward is inference-only")
    if dropout_p != 0.0:
        raise ValueError("dropout is not supported")
    if window_size != (-1, -1) or softcap != 0.0 or alibi_slopes is not None:
        raise NotImplementedError("windowed attention, softcap, and ALiBi are not supported")
    if joint_tensor_key is not None or joint_tensor_value is not None:
        raise NotImplementedError("joint tensors are not supported")
    if joint_strategy != "front":
        raise ValueError("joint_strategy must be 'front' when joint tensors are unused")

    if prepared_mx and not externally_quantized:
        from .quantization import default_mx_quantization_backend

        if quantization_backend is None:
            quantization_backend = default_mx_quantization_backend(precision)
        if quantization_backend.precision != precision:
            raise ValueError(
                f"quantization backend {quantization_backend.name!r} produces "
                f"{quantization_backend.precision!r}, not {precision!r}"
            )
    elif quantization_backend is not None:
        raise ValueError(
            "quantization_backend is supported only for fp8_mixed, fp8_mixed_hmt, mxfp4, mxfp4_hmt, or mxfp8"
        )
    if not externally_quantized and q.dtype != torch.bfloat16:
        raise ValueError("XE3 ring attention requires bfloat16 Q/K/V inputs")
    if causal:
        raise NotImplementedError("XE3 ring attention is non-causal")
    if prepared_mx and not externally_quantized and (q.shape[0] != 1 or q.shape[2] != k.shape[2] or q.shape[3] != 128):
        raise ValueError("Prepared MX ring attention requires B=1, MHA, and head_dim=128")
    if is_phhybrid and (q.shape[0] != 1 or q.shape[2] != k.shape[2] or q.shape[3] != 128):
        raise ValueError("phhybrid ring attention requires B=1, MHA, and head_dim=128")
    if not externally_quantized and pure_fp8 and q.shape[3] != 128:
        raise ValueError("FP8 ring attention requires head_dim 128")
    if not externally_quantized and precision == "bf16" and q.shape[3] not in (64, 128):
        raise ValueError("BF16 ring attention requires head_dim 64 or 128")

    kv_block_len = local_kv.seq_len if externally_quantized else k.shape[1]
    if valid_kv_lens is not None:
        valid_kv_lens = [int(x) for x in valid_kv_lens]
        if any(not 0 <= x <= kv_block_len for x in valid_kv_lens):
            raise ValueError(f"each valid_kv_lens entry must be in [0, {kv_block_len}], got {valid_kv_lens}")

    default_scale = 128**-0.5 if externally_quantized else q.shape[-1] ** -0.5
    scale = default_scale if softmax_scale is None else softmax_scale
    if softmax_scale is not None and not math.isclose(softmax_scale, default_scale, rel_tol=1e-6):
        # Match current backend behavior for stable compatibility with the
        # SYCL-TLA reference backend.
        raise NotImplementedError("only default softmax scale is supported")

    if dist.is_available() and dist.is_initialized():
        world = _world_size(process_group)
    else:
        world = 1

    if valid_kv_lens is None:
        valid_kv_lens = [kv_block_len] * world
    elif len(valid_kv_lens) != world:
        raise ValueError(f"valid_kv_lens must have exactly {world} entries (one per rank), got {len(valid_kv_lens)}")
    if not any(valid_kv_lens):
        raise ValueError("valid_kv_lens must contain at least one non-empty block")

    # Resolve the MX consumer and producer options once, outside the ring loop.
    # Both producer paths yield the same query/KV objects for attention:
    #   external: validate/view caller buffers (already done above)
    #   internal: quantize locally, or directly into an IPC staging slot
    rotation_on = False
    if pure_mxfp8:
        from .quantization import resolve_qk_rotation

        rotation_on = resolve_qk_rotation(qk_rotation, 128)
    round_kwargs = {"smooth_v": smooth_v} if pure_mxfp8 else {}
    if prepared_mx:
        if pure_mxfp8:
            from .mxfp8 import _sage_v2_round as ring_attn
        elif pure_mxfp4:
            from .mxfp4 import _attn_mxfp4_round as ring_attn
        else:
            from .fp8_mixed import _attn_fp8_mixed_round as ring_attn
        if not externally_quantized:
            local_rank = _rank(process_group) if world > 1 else 0
            quantize_kwargs = {
                "tensor_layout": "NHD",
                "valid_kv_len": valid_kv_lens[local_rank],
            }
            if pure_mxfp8:
                quantize_kwargs.update(
                    smooth_v=smooth_v,
                    qk_rotation=qk_rotation,
                    rotation_seed=rotation_seed,
                )

    q_fp8 = k_fp8 = v_fp8 = None
    scale_q = scale_k = scale_v = None
    kv_scales = None
    if pure_fp8:
        _require_symbol("ring_attn_fp8_round")

    if world == 1:
        if pure_fp8:
            _require_symbol("attn_fp8_prepare")
            q_fp8, k_fp8, v_fp8, scale_q, scale_k, scale_v = _C.attn_fp8_prepare(q, k, v)
            out, lse = ring_attn_fp8_round(
                q_fp8,
                k_fp8,
                v_fp8,
                scale_q,
                scale_k,
                scale_v,
                softmax_scale=scale,
                valid_kv_len=valid_kv_lens[0],
            )
            return (out, lse) if return_softmax_lse else out
        if precision == "bf16":
            return ring_attn_fmha(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                return_softmax_lse=return_softmax_lse,
                valid_kv_len=valid_kv_lens[0],
            )
        if is_phhybrid:
            out, v3_lse = phhybrid_ring_round(
                q,
                k,
                v,
                softmax_scale=scale,
                tensor_layout="NHD",
                outlier_heads=outlier_heads,
                main_head_method=main_head_method,
                fp8_scale_mode=fp8_scale_mode,
                outlier_mode=outlier_mode,
                fallback_backend=fallback_backend,
                fallback_qk_rotation=fallback_qk_rotation,
                fallback_rotation_seed=fallback_rotation_seed,
                fallback_smooth_v=fallback_smooth_v,
                hmt=hmt,
                valid_kv_len=valid_kv_lens[0],
            )
            return (out, v3_lse.transpose(1, 2).contiguous()) if return_softmax_lse else out
        if not externally_quantized:
            prepared_q, local_kv = quantization_backend.quantize(q, k, v, **quantize_kwargs)
        return ring_attn(
            prepared_q,
            local_kv,
            return_lse=return_softmax_lse,
            valid_kv_len=valid_kv_lens[0],
            **round_kwargs,
        )

    direct_prepared = False
    pass_base = None
    producer_done = None
    if prepared_mx:
        prefix = "sage_v2" if pure_mxfp8 else ("attn_mxfp4" if pure_mxfp4 else "attn_fp8_mixed")
        _require_symbol(prefix)
        _require_symbol(f"{prefix}_from_prepared")

        if externally_quantized:
            metadata = (
                precision,
                "external",
                prepared_q.heads,
                prepared_q.seq_len,
                "NHD",
                smooth_v if pure_mxfp8 else None,
                rotation_on if pure_mxfp8 else None,
                rotation_seed if rotation_on else None,
            )
            # The common caller-owned payload path acquires the relay below.
            # Acquiring here too creates two arenas when reuse is disabled.
        else:
            heads = q.shape[2]
            sequence = q.shape[1]
            metadata = (
                precision,
                quantization_backend.name,
                heads,
                sequence,
                "NHD",
                smooth_v if pure_mxfp8 else None,
                rotation_on if pure_mxfp8 else None,
                rotation_seed if rotation_on else None,
            )
            payload_cache = _get_payload_cache_for_specs(
                process_group,
                quantization_backend.kv_specs(q, "NHD"),
                q.device,
                metadata,
                reuse_cache=reuse_ipc_cache,
            )
            pass_base = payload_cache.acquire_pass()
            try:
                from .quantization import quantize_mxfp4_into as _default_mxfp4_into

                # Fused Q quantize: with DeepSymm's own MXFP4 quantizer, Q is quantized inside the first round's
                # kernel (fuse_q_source below); off with DEEPSYMM_MXFP4_FUSE_Q=0 (need not match across ranks:
                # Q stays local).
                if (
                    pure_mxfp4
                    and quantization_backend.quantize_into is _default_mxfp4_into
                    and os.environ.get("DEEPSYMM_MXFP4_FUSE_Q", "1") != "0"
                ):
                    quantize_kwargs = dict(quantize_kwargs, defer_q=True)
                prepared_q, local_kv = quantization_backend.quantize_into(
                    q,
                    k,
                    v,
                    payload_cache.slot_payloads(payload_cache.staging_slot),
                    **quantize_kwargs,
                )
                # Do not block the host on the quantize here. Round 0 reads the staging
                # slot on the same (in-order) compute stream, so it is enqueued right behind the quantize below;
                # only the cross-queue consumers of the staging slot (the step-0 push / publish_source) wait, on
                # this event, before they start. Same producer -> independent CE ordering as producer_ready().
                producer_done = torch.xpu.Event()
                producer_done.record(torch.xpu.current_stream(payload_cache.device))
            except BaseException:
                payload_cache.end_pass(failed=True)
                raise
            direct_prepared = True
    elif pure_fp8:
        _require_symbol("attn_fp8_prepare_into")
        metadata = (precision, tuple(k.shape), tuple(v.shape), "native-asm")
        fp8_specs = (
            (tuple(k.shape), torch.float8_e4m3fn),
            (tuple(v.shape), torch.float8_e4m3fn),
        )
        payload_cache = _get_payload_cache_for_specs(
            process_group,
            fp8_specs,
            q.device,
            metadata,
            reuse_cache=reuse_ipc_cache,
        )
        pass_base = payload_cache.acquire_pass()
        try:
            q_fp8, k_fp8, v_fp8, scale_q, scale_k, scale_v = _C.attn_fp8_prepare_into(
                q,
                k,
                v,
                list(payload_cache.slot_payloads(payload_cache.staging_slot)),
            )
            payload_cache.producer_ready()
        except BaseException:
            payload_cache.end_pass(failed=True)
            raise
        direct_prepared = True
    elif is_phhybrid:
        payloads = (k, v)
        metadata = (precision, tuple(k.shape), tuple(v.shape))
    else:
        _require_symbol("ring_attn_fmha_round")
        payloads = (k, v)
        metadata = (precision, tuple(k.shape), tuple(v.shape))
    if not direct_prepared:
        payload_cache = _get_payload_cache(process_group, payloads, metadata, reuse_cache=reuse_ipc_cache)
    ring_rank = payload_cache.rank

    if prepared_mx or pure_fp8 or is_phhybrid:
        # The first non-empty round uses the overwrite epilogue, so neither
        # output nor LSE needs initialization. Later rounds fuse the running
        # output/LSE merge into their epilogues.
        out = None
        lse = None
        v3_lse = None
    else:
        out = torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2], v.shape[3]),
            dtype=torch.bfloat16 if pure_fp8 else q.dtype,
            device=q.device,
        )
        lse = torch.full(
            (q.shape[0], q.shape[1], q.shape[2]),
            float("-inf"),
            dtype=torch.float32,
            device=q.device,
        )
        v3_lse = None

    pass_failed = True
    if not direct_prepared:
        if payload_cache.ce_write:
            pass_base = payload_cache.acquire_pass()
            try:
                # Order caller-owned K/V production before the independent CE.
                # No local D2D staging copy is required in producer-write mode.
                payload_cache.producer_ready()
            except BaseException:
                payload_cache.end_pass(failed=True)
                raise
        else:
            pass_base = payload_cache.begin_pass(payloads)
    try:
        if pure_fp8:
            kv_scales = payload_cache.exchange_fp8_scales(scale_k, scale_v, pass_base)
        for step in range(world):
            if step == 0 and not direct_prepared and payload_cache.ce_write:
                source_slot = None
                source_payloads = payloads
            else:
                source_slot = payload_cache.source_slot(pass_base, step)
                source_payloads = payload_cache.slot_payloads(source_slot)
            pending: list[int] = []
            ticket = None
            control_slot = None
            if not prepared_mx:
                k_step, v_step = source_payloads

            round_valid_kv_len = valid_kv_lens[(ring_rank - step) % world]
            if round_valid_kv_len == kv_block_len:
                round_valid_kv_len = None

            def start_transfer(step=step, source_slot=source_slot, source_payloads=source_payloads):
                if step >= world - 1:
                    return None, None, []
                ticket = pass_base + step + 1
                control_slot = _slot_of_ticket(ticket, payload_cache.num_buffers)
                if payload_cache.ce_write:
                    payload_cache.acquire_local_slot(control_slot)
                    payload_cache.control.publish_free(payload_cache.rank, control_slot, ticket)
                    payload_cache.control.wait_free(payload_cache.next_rank, control_slot, ticket)
                    pending = payload_cache.push_payloads(source_slot, source_payloads, control_slot)
                else:
                    payload_cache.publish_source(source_slot, ticket)
                    payload_cache.acquire_local_slot(control_slot)
                    payload_cache.control.wait_ready(payload_cache.prev_rank, control_slot, ticket)
                    pending = payload_cache.pull_payloads(source_slot, control_slot)
                return ticket, control_slot, pending

            # With a pending producer event (step 0 of the direct-prepared path) the round
            # is enqueued first, right behind the quantize on the same stream; the host then waits for the
            # quantize alone and starts the transfer of the staging slot. Otherwise the transfer starts first.
            early_round = step == 0 and producer_done is not None
            if not early_round:
                ticket, control_slot, pending = start_transfer()

            try:
                try:
                    if prepared_mx and round_valid_kv_len != 0:
                        if pure_mxfp8:
                            key, value, key_scale, value_scale, *mean_payload = source_payloads
                            if smooth_v:
                                if not mean_payload or mean_payload[0] is None:
                                    raise ValueError("MXFP8 ring transport is missing the V mean payload")
                                value_mean_round = mean_payload[0]
                            else:
                                value_mean_round = mean_payload[0] if mean_payload else None
                            prepared_kv = replace(
                                local_kv,
                                key=key,
                                value=value,
                                key_scale=key_scale,
                                value_scale=value_scale,
                                value_mean=value_mean_round,
                            )
                        else:
                            key, value, key_scale, value_scale = source_payloads
                            prepared_kv = replace(
                                local_kv,
                                key=key,
                                value=value,
                                key_scale=key_scale,
                                value_scale=value_scale,
                            )
                        fuse_kwargs = {}
                        if getattr(prepared_q, "q_deferred", False):
                            # First executed round of a deferred query quantizes Q in its kernel.
                            fuse_kwargs = {"fuse_q_source": q}
                            prepared_q = replace(prepared_q, q_deferred=False)
                        if out is None:
                            out, v3_lse = ring_attn(
                                prepared_q,
                                prepared_kv,
                                return_lse=True,
                                valid_kv_len=round_valid_kv_len,
                                **round_kwargs,
                                **fuse_kwargs,
                            )
                        else:
                            ring_attn(
                                prepared_q,
                                prepared_kv,
                                merge_out=out,
                                merge_lse=v3_lse,
                                valid_kv_len=round_valid_kv_len,
                                **round_kwargs,
                                **fuse_kwargs,
                            )
                    elif pure_fp8 and round_valid_kv_len != 0:
                        source_rank = (ring_rank - step) % world
                        round_scale_k, round_scale_v = kv_scales[source_rank]
                        out, lse = ring_attn_fp8_round(
                            q=q_fp8,
                            k=k_step,
                            v=v_step,
                            scale_q=scale_q,
                            scale_k=round_scale_k,
                            scale_v=round_scale_v,
                            out=out,
                            lse=lse,
                            softmax_scale=scale,
                            valid_kv_len=round_valid_kv_len,
                        )
                    elif is_phhybrid and round_valid_kv_len != 0:
                        out, v3_lse = phhybrid_ring_round(
                            q=q,
                            k=k_step,
                            v=v_step,
                            out=out,
                            lse=v3_lse,
                            softmax_scale=scale,
                            tensor_layout="NHD",
                            outlier_heads=outlier_heads,
                            main_head_method=main_head_method,
                            fp8_scale_mode=fp8_scale_mode,
                            outlier_mode=outlier_mode,
                            fallback_backend=fallback_backend,
                            fallback_qk_rotation=fallback_qk_rotation,
                            fallback_rotation_seed=fallback_rotation_seed,
                            fallback_smooth_v=fallback_smooth_v,
                            hmt=hmt,
                            valid_kv_len=round_valid_kv_len,
                        )
                    elif round_valid_kv_len != 0:
                        out, lse = ring_attn_fmha_round(
                            q=q,
                            k=k_step,
                            v=v_step,
                            out=out,
                            lse=lse,
                            softmax_scale=scale,
                            causal=causal,
                            valid_kv_len=round_valid_kv_len,
                        )
                finally:
                    if source_slot is not None:
                        payload_cache.record_local_consumer(source_slot)
                if early_round:
                    producer_done.synchronize()
                    producer_done = None
                    ticket, control_slot, pending = start_transfer()
            finally:
                payload_cache.wait(pending)
                if ticket is not None:
                    if payload_cache.ce_write:
                        payload_cache.control.publish_ready(payload_cache.next_rank, control_slot, ticket)
                        payload_cache.control.wait_ready(payload_cache.rank, control_slot, ticket)
                    else:
                        payload_cache.control.publish_free(payload_cache.prev_rank, control_slot, ticket)
        pass_failed = False
    finally:
        payload_cache.end_pass(pass_failed)

    if not reuse_ipc_cache:
        # These receive arenas are not retained by a cache. Finish local
        # consumers before their allocations can return to the allocator.
        torch.xpu.current_stream(q.device).synchronize()
        _close_payload_caches((payload_cache,))

    if return_softmax_lse:
        if v3_lse is not None:
            lse = v3_lse.transpose(1, 2).contiguous()
        return out, lse
    return out
