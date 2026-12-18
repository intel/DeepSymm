"""Mailbox all-reduce on two ranks, checked bitwise against torch.distributed.all_reduce (oneCCL).

Run on one node (two XPUs, e.g. on one PCIe switch):
    torchrun --standalone --nproc-per-node=2 tests/test_mailbox_all_reduce.py -v
"""

import time
import unittest
from unittest import mock

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

import deep_symm._C  # noqa: F401  registers torch.ops.deep_symm.experimental, which tests call directly
from deep_symm.collectives.experimental import (
    mailbox_all_reduce_,
    MAILBOX_CYCLE_HZ,
    MailboxWorkspace,
)

CALLS = 400
MAX_ROWS = 16
CYCLE_HZ = 2.5e9  # for direct op calls


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@unittest.skipUnless(torch.xpu.is_available(), "requires XPU")
class TestMailboxAllReduce(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rank, cls.world_size, local_rank = init_distributed("29831")
        if cls.world_size != 2:
            dist.destroy_process_group()
            raise unittest.SkipTest("requires exactly two ranks; launch with torchrun --nproc-per-node=2")
        cls.device = torch.device("xpu", local_rank)

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def _generator(self, seed: int) -> torch.Generator:
        return torch.Generator().manual_seed(seed)

    def test_matches_ccl(self) -> None:
        for hidden in (2560, 1024, 12288):
            ws = MailboxWorkspace(MAX_ROWS, hidden)
            gen = self._generator(1000 + hidden)
            bad = 0
            for _ in range(CALLS):
                rows = int(torch.randint(0, MAX_ROWS + 1, (1,), generator=gen))
                x = (torch.randn(rows, hidden, generator=gen).to(torch.bfloat16) * (self.rank + 1)).to(self.device)
                ref = x.clone()
                dist.all_reduce(ref)
                mailbox_all_reduce_(x, ws)
                bad += int(not _same(x, ref))
            torch.xpu.synchronize()
            self.assertEqual(bad, 0, f"hidden {hidden}: {bad} of {CALLS} calls differ")
            self.assertEqual(int(ws.failed()), 0)

    def test_tag_wrap(self) -> None:
        ws = MailboxWorkspace(MAX_ROWS, 2560)
        # Any start of the call counters works (nothing in the mailbox carries the call index): start
        # just below the int32 wrap of the per-sub-group counters.
        ws.state[torch.ops.deep_symm.experimental.mailbox_state_failed() + 16 :] = (1 << 31) - CALLS // 2
        gen = self._generator(7)
        bad = 0
        for i in range(CALLS):
            rows = (8, 1, 3, 16)[i % 4]
            x = torch.randn(rows, 2560, generator=gen).to(torch.bfloat16).to(self.device)
            ref = x.clone()
            dist.all_reduce(ref)
            mailbox_all_reduce_(x, ws)
            bad += int(not _same(x, ref))
        torch.xpu.synchronize()
        self.assertEqual(bad, 0)
        self.assertEqual(int(ws.failed()), 0)

    def test_graph_replay(self) -> None:
        ws = MailboxWorkspace(MAX_ROWS, 2560)
        sizes = (1, 2, 4, 8)
        xs = {r: torch.zeros(r, 2560, dtype=torch.bfloat16, device=self.device) for r in sizes}
        graphs = {}
        for r in sizes:  # warm-up, then capture, both ranks in the same order
            mailbox_all_reduce_(xs[r], ws)
            graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(graph):
                for _ in range(3):
                    mailbox_all_reduce_(xs[r], ws)
            graphs[r] = graph
        torch.xpu.synchronize()
        dist.barrier()
        gen = self._generator(11)
        bad = 0
        for i in range(CALLS // 4):
            r = sizes[i % 4]
            x0 = torch.randn(r, 2560, generator=gen).to(torch.bfloat16).to(self.device)
            xs[r].copy_(x0)
            graphs[r].replay()
            ref = x0.clone()
            for _ in range(3):
                dist.all_reduce(ref)
            bad += int(not _same(xs[r], ref))
        torch.xpu.synchronize()
        self.assertEqual(bad, 0)
        self.assertEqual(int(ws.failed()), 0)

    def test_mailbox_empty_between_calls(self) -> None:
        # After every call the receiver empties what it read: between calls every data slot of both banks
        # holds the sentinel (mailbox_never()) and every escape unit is zero, whatever the row counts and
        # values (0xffff values, announced in the escape area, included).
        ws = MailboxWorkspace(MAX_ROWS, 2560)
        never = torch.ops.deep_symm.experimental.mailbox_never()
        half = ws.mailbox.numel() // 2
        bad = 0
        for i in range(50):
            value = float(i % 7 + 1)
            for rows in (MAX_ROWS, MAX_ROWS, 1, 1, 5, 5, 2, 2):
                x = torch.full((rows, 2560), value, dtype=torch.bfloat16, device=self.device)
                if i % 5 == 0:
                    x.view(torch.int16)[:, ::3] = -1  # 0xffff in some low and high halves
                expect_nan = x.view(torch.int16) == -1
                mailbox_all_reduce_(x, ws)
                bad += int(not bool((x[~expect_nan] == 2 * value).all() and torch.isnan(x[expect_nan]).all()))
            torch.xpu.synchronize()
            dist.barrier()
            mailbox = ws.mailbox.cpu()
            bad += int(not bool((mailbox[:half] == never).all() and (mailbox[half:] == 0).all()))
            # The peer's next call writes into this mailbox: it may start only after the read above.
            dist.barrier()
        self.assertEqual(bad, 0)
        self.assertEqual(int(ws.failed()), 0)

    def test_deadline_and_reset(self) -> None:
        # Only rank 0 calls: its waits give up after the deadline and the values become NaN.
        ws = MailboxWorkspace(MAX_ROWS, 2560)
        if self.rank == 0:
            x = torch.ones(2, 2560, dtype=torch.bfloat16, device=self.device)
            torch.xpu.synchronize()
            start = time.perf_counter()
            mailbox_all_reduce_(x, ws, deadline_s=0.3)
            torch.xpu.synchronize()
            elapsed = time.perf_counter() - start
            # the deadline is in seconds, converted with the device's counter rate
            self.assertGreater(elapsed, 0.27)
            self.assertLess(elapsed, 0.6)
            self.assertTrue(bool(torch.isnan(x.float()).all()))
            self.assertNotEqual(int(ws.failed()), 0)
            self.assertEqual(int(ws.failed_host[0]), 1)
        dist.barrier()
        # reset() is collective and makes the workspace usable again.
        ws.reset()
        self.assertEqual(int(ws.failed()), 0)
        self.assertEqual(int(ws.failed_host[0]), 0)
        gen = self._generator(13)
        bad = 0
        for i in range(50):
            x = torch.randn((3, 1, 16)[i % 3], 2560, generator=gen).to(torch.bfloat16).to(self.device)
            ref = x.clone()
            dist.all_reduce(ref)
            mailbox_all_reduce_(x, ws)
            bad += int(not _same(x, ref))
        torch.xpu.synchronize()
        self.assertEqual(bad, 0)
        self.assertEqual(int(ws.failed()), 0)

    def test_cycle_hz(self) -> None:
        # By default the device's entry of MAILBOX_CYCLE_HZ; a given rate is used as is.
        device_id = torch.xpu.get_device_properties(self.device).device_id
        if device_id in MAILBOX_CYCLE_HZ:
            self.assertEqual(MailboxWorkspace(MAX_ROWS, 2560).cycle_hz, MAILBOX_CYCLE_HZ[device_id])
        self.assertEqual(MailboxWorkspace(MAX_ROWS, 2560, cycle_hz=3e9).cycle_hz, 3e9)
        with mock.patch.dict(MAILBOX_CYCLE_HZ, clear=True), self.assertRaisesRegex(ValueError, f"0x{device_id:04x}"):
            MailboxWorkspace(MAX_ROWS, 2560)
        for bad in (0, -1, 1e12):
            with self.assertRaisesRegex(ValueError, "cycle_hz"):
                MailboxWorkspace(MAX_ROWS, 2560, cycle_hz=bad)

    def test_rejects(self) -> None:
        words = torch.ops.deep_symm.experimental.mailbox_words(16, 2560)
        x = torch.zeros(17, 2560, dtype=torch.bfloat16, device=self.device)
        mb = torch.zeros(words, dtype=torch.int64, device=self.device)
        st = torch.zeros(torch.ops.deep_symm.experimental.mailbox_state_words(), dtype=torch.int32, device=self.device)
        op = torch.ops.deep_symm.experimental.mailbox_all_reduce_
        with self.assertRaisesRegex(RuntimeError, "max_rows"):
            op(x, mb, mb, st, 16, 2.0, CYCLE_HZ)
        with self.assertRaisesRegex(RuntimeError, "bf16"):
            op(x[:4].float(), mb, mb, st, 16, 2.0, CYCLE_HZ)
        with self.assertRaisesRegex(RuntimeError, "mailbox size"):
            op(x[:4], mb[:-1], mb, st, 16, 2.0, CYCLE_HZ)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            op(x[:4], mb, mb, st, 16, 10.0, CYCLE_HZ)
        with self.assertRaisesRegex(RuntimeError, "cycle_hz"):
            op(x[:4], mb, mb, st, 16, 2.0, 0.0)
        with self.assertRaisesRegex(RuntimeError, "max_rows"):
            MailboxWorkspace(65, 2560)


if __name__ == "__main__":
    unittest.main()
