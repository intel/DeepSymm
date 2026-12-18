"""Experimental collectives: their API may change or be removed without a deprecation period.

- Two-rank in-place mailbox all-reduce for small (decode) bf16 tensors: ``MailboxWorkspace``,
  ``mailbox_all_reduce_``, ``MAILBOX_CYCLE_HZ``.

The native ops are overloads of the op ``deep_symm::experimental``, reached as
``torch.ops.deep_symm.experimental.<name>`` (``csrc/modules/collectives/experimental/``); see ``docs/Collectives.md``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import _SymmetricMemory

from . import _group_or_default, _load_deep_symm_ops

__all__ = ["MAILBOX_CYCLE_HZ", "MailboxWorkspace", "mailbox_all_reduce_"]


# Rate (Hz) of the device cycle counter by PCI device ID: the counter counts at the GPU clock. A
# MailboxWorkspace not given cycle_hz converts its wait deadline into cycles with its device's entry.
MAILBOX_CYCLE_HZ = {
    0x674F: 2.5e9,  # CRI (Xe3P), max GT clock 2500 MHz
    0x6751: 2.5e9,  # CRI (Xe3P, SKU4 20-MSU), max GT clock 2500 MHz
    0x674C: 2.5e9,  # CRI (Xe3P): the counter read 2.50e9 Hz over a 59 s spin
}


def _mailbox_cycle_hz(device: torch.device) -> float:
    device_id = torch.xpu.get_device_properties(device).device_id
    if device_id not in MAILBOX_CYCLE_HZ:
        raise ValueError(
            f"MailboxWorkspace: no cycle counter rate is known for device 0x{device_id:04x}; pass cycle_hz "
            "(its GPU clock in Hz) or add it to MAILBOX_CYCLE_HZ"
        )
    return MAILBOX_CYCLE_HZ[device_id]


class MailboxWorkspace:
    """The workspace of one mailbox all-reduce site: this rank's mailbox and state, and a view of the
    peer's mailbox, for in-place all-reduces of up to ``max_rows`` rows of ``hidden`` bf16 values.

    The mailbox lives in symmetric memory of the 2-rank group ``group``. Construction is collective:
    both ranks must create the site's workspace at the same point (and, when the calls are captured in
    XPU graphs, before the first capture). Calls of one site must run on one stream, in the same order
    with the same rows on both ranks. Rows a call does not use are reset only if the previous call of
    their bank used them, so ``max_rows`` costs nothing while the row count stays the same.

    ``cycle_hz`` is the rate of the device cycle counter (the GPU clock) the wait deadline is converted
    with; ``None`` takes the device's entry of ``MAILBOX_CYCLE_HZ``. The deadline is a hang guard: an
    error of the rate scales the time a wait gives up after.
    """

    def __init__(
        self,
        max_rows: int,
        hidden: int,
        group: dist.ProcessGroup | None = None,
        cycle_hz: float | None = None,
    ):
        _load_deep_symm_ops()
        if torch.xpu.is_current_stream_capturing():
            raise RuntimeError("MailboxWorkspace: create the workspace before the XPU graph capture")
        group = _group_or_default(group)
        if dist.get_world_size(group) != 2:
            raise ValueError("MailboxWorkspace: the group must have two ranks")
        self.max_rows, self.hidden = max_rows, hidden
        device = torch.device("xpu", torch.xpu.current_device())
        self._device = device
        words = torch.ops.deep_symm.experimental.mailbox_words(max_rows, hidden)  # checks max_rows and hidden
        if cycle_hz is None:
            cycle_hz = _mailbox_cycle_hz(device)
        elif not 1e6 < cycle_hz < 1e11:
            raise ValueError(f"MailboxWorkspace: cycle_hz must be in (1e6, 1e11) Hz, got {cycle_hz}")
        self.cycle_hz = float(cycle_hz)
        self._failed_index = torch.ops.deep_symm.experimental.mailbox_state_failed()
        self._storage = _SymmetricMemory.empty_strided_p2p((words * 8,), (1,), torch.uint8, device, group.group_name)
        self._handle = _SymmetricMemory.rendezvous(self._storage)
        rank = self._handle.rank
        self.mailbox = self._handle.get_buffer(rank, (words,), torch.int64, 0)
        self.peer_mailbox = self._handle.get_buffer(1 - rank, (words,), torch.int64, 0)
        self.state = torch.zeros(
            torch.ops.deep_symm.experimental.mailbox_state_words(), dtype=torch.int32, device=device
        )
        # Set by the device when a wait gave up (readable without a device sync).
        self.failed_host = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._fill_mailbox()
        # The peer may write into this mailbox only after it was filled.
        torch.xpu.synchronize(device)
        self._handle.barrier()

    def _fill_mailbox(self) -> None:
        # Data area (first half): every bf16 slot empty (0xffff); escape area (second half): zero.
        half = self.mailbox.numel() // 2
        self.mailbox[:half].fill_(torch.ops.deep_symm.experimental.mailbox_never())
        self.mailbox[half:].zero_()

    def failed(self) -> torch.Tensor:
        """Device flag: nonzero after a wait gave up (its call returned NaN)."""
        return self.state[self._failed_index]

    def reset(self) -> None:
        """Return the workspace to its initial state, e.g. after a wait gave up.

        Collective: both ranks must call it at the same point of their call sequences, outside of an
        XPU graph capture. Graphs captured before stay valid.
        """
        if torch.xpu.is_current_stream_capturing():
            raise RuntimeError("MailboxWorkspace.reset: cannot be captured in an XPU graph")
        # Neither rank may still be pushing words when the mailboxes are refilled.
        torch.xpu.synchronize(self._device)
        self._handle.barrier()
        self.state.zero_()
        self.failed_host.zero_()
        self._fill_mailbox()
        torch.xpu.synchronize(self._device)
        self._handle.barrier()


def mailbox_all_reduce_(x: torch.Tensor, workspace: MailboxWorkspace, deadline_s: float = 2.0) -> torch.Tensor:
    """Sum ``x`` ([rows, hidden] bf16, rows <= workspace.max_rows) over the two ranks in place and return it.

    One kernel a call: each rank pushes its raw bf16 values into the peer's mailbox (an empty slot holds
    0xffff; a 0xffff value is announced in an escape area) and polls its own, so small (decode)
    all-reduces avoid a signal round trip. The sum of the two bf16
    values is formed in fp32 and rounded to bf16, the same on both ranks. The call counter is a device
    tensor, so calls can be captured in an XPU graph. A wait for the peer gives up after
    ``deadline_s`` seconds (converted with ``workspace.cycle_hz``): the values become NaN and
    ``workspace.failed()`` / ``workspace.failed_host``
    are set, and later calls give up at once until both ranks call ``workspace.reset()``.

    Faster than ``all_reduce_out_of_place`` plus the copy back up to at least 320 KiB at hidden 2560 (CRI).
    """
    return torch.ops.deep_symm.experimental.mailbox_all_reduce_(
        x.view(-1, x.shape[-1]),
        workspace.mailbox,
        workspace.peer_mailbox,
        workspace.state,
        workspace.max_rows,
        deadline_s,
        workspace.cycle_hz,
        workspace.failed_host,
    ).view_as(x)
