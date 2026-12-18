import os
import socket
import struct
import tempfile
import time
from contextlib import suppress
from typing import Any, List, Optional, Tuple

import torch.distributed as dist


def get_physical_domain_size(group_or_buffer: Any) -> Tuple[int, int]:
    """Return physical RDMA and PCIe domain sizes for a process group or buffer."""
    context = getattr(group_or_buffer, "context", None)
    if context is not None:
        return context.get_physical_domain_size()
    # Intranode only: every rank is a PCIe peer
    return 1, group_or_buffer.size()


def get_logical_domain_size(group_or_buffer: Any, allow_hybrid_mode: Optional[bool] = None) -> Tuple[int, int]:
    """Return logical scaleout and scaleup domain sizes for a process group or buffer."""
    context = getattr(group_or_buffer, "context", None)
    if context is not None:
        return context.get_logical_domain_size()
    # With a single RDMA rank, hybrid and direct modes share the same logical domain
    return 1, group_or_buffer.size()


def exchange_ipc_handles(
    group: dist.ProcessGroup, local_handle: bytes, local_fd: int, timeout_secs: float = 30.0
) -> Tuple[List[bytes], List[int]]:
    """
    All-gather the Level Zero IPC handles of a process group, and pass the exported dma-buf
    file descriptors between processes via `SCM_RIGHTS` over Unix domain sockets.

    Returns:
        handles: the serialized IPC handles of all ranks.
        fds: the received file descriptors of all ranks (`-1` for the local rank), owned by the caller.
    """
    rank, num_ranks = group.rank(), group.size()

    def all_gather_object(obj):
        object_list = [None] * num_ranks
        dist.all_gather_object(object_list, obj, group)
        return object_list

    handles = all_gather_object(local_handle)
    fds = [-1] * num_ranks
    if num_ranks == 1:
        return handles, fds

    fd_size = struct.calcsize("i")
    socket_path = os.path.join(tempfile.gettempdir(), f"deep_symm_ep_v2_ipc_{os.getpid()}_{rank}_{time.time_ns()}.sock")
    with suppress(FileNotFoundError):
        os.unlink(socket_path)

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        # Owner-only socket file: other users of the node must not be able to connect and inject an fd
        old_umask = os.umask(0o177)
        try:
            listener.bind(socket_path)
        finally:
            os.umask(old_umask)
        listener.listen(num_ranks)
        listener.settimeout(timeout_secs)
        socket_paths = all_gather_object(socket_path)

        # Send the local fd to every peer
        for dst_rank in range(num_ranks):
            if dst_rank == rank:
                continue
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sender:
                sender.settimeout(timeout_secs)
                deadline = time.monotonic() + timeout_secs
                while True:
                    try:
                        sender.connect(socket_paths[dst_rank])
                        break
                    except (FileNotFoundError, ConnectionRefusedError) as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out connecting to the IPC socket of rank {dst_rank}") from exc
                        time.sleep(0.01)
                sender.sendmsg(
                    [struct.pack("i", rank)], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", local_fd))]
                )

        # Receive one fd from every peer
        for _ in range(num_ranks - 1):
            try:
                conn, _ = listener.accept()
            except socket.timeout as exc:
                raise TimeoutError("Timed out waiting for an IPC socket connection") from exc
            with conn:
                conn.settimeout(timeout_secs)
                msg, ancdata, _, _ = conn.recvmsg(fd_size, socket.CMSG_SPACE(fd_size))
            assert len(msg) == fd_size, "Failed to receive the IPC source rank"
            src_rank = struct.unpack("i", msg)[0]
            assert 0 <= src_rank < num_ranks and src_rank != rank and fds[src_rank] == -1, (
                f"Invalid IPC source rank: {src_rank}"
            )
            for level, kind, data in ancdata:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    fds[src_rank] = struct.unpack("i", data[:fd_size])[0]
                    break
            assert fds[src_rank] >= 0, f"Failed to receive the IPC fd from rank {src_rank}"
    finally:
        listener.close()
        with suppress(FileNotFoundError):
            os.unlink(socket_path)

    return handles, fds


def exchange_host_sync_page(group: dist.ProcessGroup, runtime: Any, placeholder_fd: int) -> None:
    """
    Broadcast rank 0's host shared-memory page (`memfd`) to all intranode peers and map it into each peer's runtime.

    Unlike `exchange_ipc_handles` for Level Zero device memory, this exchanges a tiny CPU shared-memory page used
    by `agree_max_tokens()` before kernel launch so all ranks agree on the global max token count (avoiding
    protocol or SM-grid mismatches on ragged batches without a slow `dist.all_reduce`).

    Arguments:
        group: the intranode process group.
        runtime: the C++ `EPBuffer` runtime exposing `get_host_sync_fd()` and `sync_host_page(fd)`.
        placeholder_fd: a valid local fd (e.g. `local_ipc_fd`) sent by non-zero ranks to satisfy `SCM_RIGHTS`.
    """
    if group.size() <= 1:
        return
    rank = group.rank()
    # Rank 0 shares its memfd; other ranks pass a valid placeholder fd since `exchange_ipc_handles` is all-to-all
    host_fd = runtime.get_host_sync_fd() if rank == 0 else placeholder_fd
    _, host_fds = exchange_ipc_handles(group, b"s", host_fd)
    try:
        if rank != 0:
            runtime.sync_host_page(host_fds[0])
    finally:
        for fd in host_fds:
            if fd >= 0:
                os.close(fd)
