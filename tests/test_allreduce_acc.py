"""Accuracy stress test for one-shot / two-shot / auto all-reduce (bf16 and fp16).

Cross-rank visibility races (missing drain/acquire fences) show up as sparse,
intermittent mismatches, so each size is run many times. Inputs are small
integers, so the sum is exactly representable and compared bit-exactly against
a float32 reference. Output buffers are pre-filled with garbage, and a
back-to-back (no sync between launches) mode catches barrier-reuse races.

Sizes cover tiny messages, non-multiples of 16 KiB, and both sides of the
one-shot / two-shot and DeepSymm-vs-oneCCL thresholds (see ``_ALL_REDUCE_LIMITS``).

Run: torchrun --standalone --nproc-per-node=N tests/test_allreduce_acc.py [-v]   (N in 2, 4, 8)
Env: SYMM_ACC_ITERS (default 100), SYMM_ACC_SIZES_KB (comma list, overrides the default sizes)
"""

import os
import unittest

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.collectives import (
    all_reduce_out_of_place,
    one_shot_all_reduce,
    one_shot_all_reduce_out_of_place_graph,
    one_shot_all_reduce_out_of_place_graph_ab,
    query_deepsymm_allreduce_size,
    two_shot_all_reduce,
    two_shot_all_reduce_out_of_place_graph_ab,
)

ITERS = int(os.environ.get("SYMM_ACC_ITERS", "100"))
DTYPES = (torch.bfloat16, torch.float16)
BACK_TO_BACK = 8

# Boundaries are taken from the code: one-shot / two-shot switch, two-rank single-signal switch and
# the DeepSymm limit.
_ONE_SHOT_KB = {2: 256, 4: 52, 8: 72}
_SINGLE_SIGNAL_KB = (40, 1024)

_RANK = _WORLD = _DEVICE = None
_SIZES_KB = None


def _default_sizes_kb():
    kb = {0.5, 1, 2, 4, 8, 16, 17, 33, 100, 130, 1024}
    edges = [_ONE_SHOT_KB[_WORLD], query_deepsymm_allreduce_size(_WORLD) // 1024]
    if _WORLD == 2:
        edges.extend(_SINGLE_SIGNAL_KB)
    for edge in edges:
        kb.update({edge - 2, edge, edge + 2, edge + 16})
    return sorted(kb)


def setUpModule():
    global _RANK, _WORLD, _DEVICE, _SIZES_KB
    _RANK, _WORLD, local_rank = init_distributed("29931")
    _DEVICE = torch.device("xpu", local_rank)
    env = os.environ.get("SYMM_ACC_SIZES_KB")
    _SIZES_KB = [float(v) for v in env.split(",")] if env else _default_sizes_kb()


def tearDownModule():
    dist.barrier()
    dist.destroy_process_group()


def _numel(kb, dtype):
    # Multiple of world_size * 16 B vectors so every variant (including two-shot) accepts it.
    unit = _WORLD * (16 // torch.tensor([], dtype=dtype).element_size())
    return max(unit, int(kb * 1024) // torch.tensor([], dtype=dtype).element_size() // unit * unit)


def _make(it, n, dtype):
    gen = torch.Generator(device="cpu").manual_seed(1000 * it + _RANK)
    # |value| <= 8 and <= 8 ranks: every partial sum is exactly representable in bf16 and fp16.
    x = torch.randint(-8, 9, (n,), generator=gen, dtype=torch.int32).to(dtype)
    return x.to(_DEVICE)


def _reference(x):
    ref = x.float()
    dist.all_reduce(ref)
    return ref.to(x.dtype)


def _fail(test, bad, label):
    flags = torch.tensor([bad], device=_DEVICE)
    dist.all_reduce(flags)
    test.assertEqual(int(flags.item()), 0, f"{label}: {bad}/{ITERS} mismatching runs on rank {_RANK}")


def _run_many(test, fn, kb, dtype):
    n = _numel(kb, dtype)
    bad = 0
    for it in range(ITERS):
        x = _make(it, n, dtype)
        expected = _reference(x)
        out = torch.full_like(x, 77.0)  # garbage: stale or unwritten output shows up as a mismatch
        fn(x, out)
        torch.xpu.synchronize()
        bad += int(not torch.equal(out, expected))
    _fail(test, bad, f"{kb} KiB {dtype}")


def _run_back_to_back(test, fn, kb, dtype):
    # Launch several all-reduces without syncing so consecutive calls reuse barriers/inboxes while
    # peers may still be in the previous call.
    n = _numel(kb, dtype)
    bad = 0
    for it in range(ITERS // BACK_TO_BACK + 1):
        xs = [_make(it * BACK_TO_BACK + j, n, dtype) for j in range(BACK_TO_BACK)]
        expected = [_reference(x) for x in xs]
        outs = [torch.full_like(x, 77.0) for x in xs]
        torch.xpu.synchronize()
        for x, o in zip(xs, outs):
            fn(x, o)
        torch.xpu.synchronize()
        bad += sum(int(not torch.equal(o, e)) for o, e in zip(outs, expected))
    _fail(test, bad, f"back-to-back {kb} KiB {dtype}")


def _run_random(test, fn, kb, dtype):
    # Non-integer data: only checks the result is within low-precision rounding of the fp32 sum.
    n = _numel(kb, dtype)
    tol = {torch.bfloat16: (5e-2, 1e-1), torch.float16: (5e-3, 1e-2)}[dtype]
    bad = 0
    for it in range(ITERS // 4 + 1):
        torch.manual_seed(100 * it + _RANK)
        x = torch.randn(n, dtype=torch.float32, device=_DEVICE).to(dtype)
        expected = x.float()
        dist.all_reduce(expected)
        out = torch.empty_like(x)
        fn(x, out)
        torch.xpu.synchronize()
        bad += int(not torch.allclose(out.float(), expected, rtol=tol[0], atol=tol[1] * _WORLD / 2))
    _fail(test, bad, f"randn {kb} KiB {dtype}")


class AllReduceAccuracyTest(unittest.TestCase):
    def _sweep(self, fn, runners=(_run_many, _run_back_to_back, _run_random)):
        for dtype in DTYPES:
            for kb in _SIZES_KB:
                for run in runners:
                    with self.subTest(run=run.__name__, kib=kb, dtype=dtype):
                        run(self, fn, kb, dtype)

    def test_one_shot_eager(self):
        self._sweep(lambda x, o: one_shot_all_reduce(x, out=o))

    def test_two_shot_eager(self):
        self._sweep(lambda x, o: two_shot_all_reduce(x, out=o))

    def test_two_shot_device_tag_out_of_place(self):
        self._sweep(two_shot_all_reduce_out_of_place_graph_ab)

    # *_out_of_place wrappers delegate to *_graph_ab; at 8 ranks that dispatches to the *_hier8 kernels.
    def test_one_shot_device_tag_out_of_place(self):
        self._sweep(one_shot_all_reduce_out_of_place_graph_ab)

    # No hier8 variant: always the flat kernel, even at 8 ranks.
    def test_one_shot_graph_out_of_place(self):
        self._sweep(one_shot_all_reduce_out_of_place_graph)

    def test_all_reduce_out_of_place_auto(self):
        # Default sizes straddle the one-shot -> two-shot threshold.
        self._sweep(all_reduce_out_of_place)

    def test_one_shot_single_signal_out_of_place(self):
        if _WORLD != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        self._sweep(lambda x, o: one_shot_all_reduce_out_of_place_graph_ab(x, o, single_signal=True))

    def test_all_reduce_out_of_place_auto_unaligned(self):
        # numel not divisible by world_size * 16 B: auto must fall back to one-shot.
        for dtype in DTYPES:
            for extra in (1, 3, 5):
                with self.subTest(dtype=dtype, extra=extra):
                    n = _numel(130, dtype) + extra
                    bad = 0
                    for it in range(ITERS):
                        x = _make(it, n, dtype)
                        expected = _reference(x)
                        out = torch.full_like(x, 77.0)
                        all_reduce_out_of_place(x, out)
                        torch.xpu.synchronize()
                        bad += int(not torch.equal(out, expected))
                    _fail(self, bad, f"unaligned +{extra} {dtype}")

    def test_all_reduce_out_of_place_unsupported_world_size(self):
        self.assertEqual(sorted(_ONE_SHOT_KB), [2, 4, 8])
        with self.assertRaises(ValueError):
            query_deepsymm_allreduce_size(3)


if __name__ == "__main__":
    unittest.main()
