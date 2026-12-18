"""Out-of-place all-reduce correctness under XPU graph replay.

Run on one node:
    torchrun --standalone --nproc-per-node=2 tests/test_allreduce_out_of_place.py -v

PTI comparison of one-shot / two-shot / dist.all_reduce in eager and graph mode
(eager = in-place API with out=, eager_oop = out-of-place API called eagerly,
graph = out-of-place API replayed from an XPU graph):
    torchrun --standalone --nproc-per-node=2 tests/test_allreduce_out_of_place.py \\
        --pti-profile --sizes-kb 4,64,1024 --profile-dir ./pti-traces/allreduce-graph
"""

import argparse
import json
import os
import re
import sys
import time
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.collectives import (
    _out_of_place_workspace,
    one_shot_all_reduce,
    one_shot_all_reduce_out_of_place,
    one_shot_all_reduce_out_of_place_graph,
    one_shot_all_reduce_out_of_place_graph_ab,
    two_shot_all_reduce,
    two_shot_all_reduce_out_of_place,
    two_shot_all_reduce_out_of_place_graph_ab,
)

DEFAULT_SIZES_KB = "1,2,4,8,16,32,64,128,256,512,1024,2048"


def single_signal_all_reduce(input, output, group=None):
    return one_shot_all_reduce_out_of_place_graph_ab(input, output, group, single_signal=True)


def sweep_sizes_kb() -> list[int]:
    return [int(size) for size in os.getenv("SYMM_SIZES_KB", DEFAULT_SIZES_KB).split(",")]


@unittest.skipUnless(torch.xpu.is_available(), "requires XPU")
class TestAllReduceOutOfPlaceXPUGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rank, cls.world_size, local_rank = init_distributed("29825")
        if cls.world_size < 2:
            dist.destroy_process_group()
            raise unittest.SkipTest("requires at least two ranks; launch with torchrun or mpirun")
        cls.device = torch.device("xpu", local_rank)

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def _check_graph(
        self,
        op,
        dtype: torch.dtype,
        numel: int,
        calls_per_graph: int,
        start_iteration: int | None = None,
        two_shot: bool = False,
        single_signal: bool = False,
    ) -> None:
        replays = 8
        input_tensor = torch.zeros(numel, dtype=dtype, device=self.device)
        outputs = [torch.empty_like(input_tensor) for _ in range(calls_per_graph)]

        # Initialize the symmetric workspace before capture.
        for output in outputs:
            self.assertIs(op(input_tensor, output), output)
        torch.xpu.synchronize()
        dist.barrier()

        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            for output in outputs:
                self.assertIs(op(input_tensor, output), output)
        torch.xpu.synchronize()
        dist.barrier()

        if start_iteration is not None:
            state = _out_of_place_workspace(
                input_tensor, dist.group.WORLD, 2, two_shot=two_shot, single_signal=single_signal
            ).iteration_state
            if state is None:
                self.fail("A/B workspace has no iteration state")
            state.fill_(start_iteration)

        generator = torch.Generator(device=self.device).manual_seed(4200 + self.rank)
        samples = [torch.randn(numel, dtype=dtype, device=self.device, generator=generator) for _ in range(replays)]
        results = torch.empty((replays, calls_per_graph, numel), dtype=dtype, device=self.device)
        inputs_after_replay = torch.empty((replays, numel), dtype=dtype, device=self.device)

        # Queue replays without a host synchronization or distributed barrier between them.
        for step, sample in enumerate(samples):
            input_tensor.copy_(sample)
            for output in outputs:
                output.fill_(float("nan"))
            graph.replay()
            for call, output in enumerate(outputs):
                results[step, call].copy_(output)
            inputs_after_replay[step].copy_(input_tensor)
        torch.xpu.synchronize()

        rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 5e-2)
        for step, sample in enumerate(samples):
            expected = sample.to(torch.float32, copy=True)
            dist.all_reduce(expected)
            expected = expected.to(dtype)
            torch.testing.assert_close(
                inputs_after_replay[step],
                sample,
                rtol=0,
                atol=0,
                msg=lambda detail, step=step: f"rank={self.rank} replay={step}: input was modified\n{detail}",
            )
            for call in range(calls_per_graph):
                torch.testing.assert_close(
                    results[step, call],
                    expected,
                    rtol=rtol,
                    atol=atol,
                    msg=lambda detail, step=step, call=call: (
                        f"rank={self.rank} replay={step} call={call}: graph output mismatch\n{detail}"
                    ),
                )

    def _check_op(self, op, calls_per_graph_options=(1, 2)) -> None:
        two_shot = op in (two_shot_all_reduce_out_of_place_graph_ab, two_shot_all_reduce_out_of_place)
        single_signal = op is single_signal_all_reduce
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            elements_per_vector = 16 // torch.empty((), dtype=dtype).element_size()
            for vectors_per_rank in (13, 4099):
                numel = self.world_size * vectors_per_rank * elements_per_vector
                for calls_per_graph in calls_per_graph_options:
                    with self.subTest(dtype=dtype, numel=numel, calls_per_graph=calls_per_graph):
                        self._check_graph(
                            op, dtype, numel, calls_per_graph, two_shot=two_shot, single_signal=single_signal
                        )

    def test_graph_ready_empty(self) -> None:
        self._check_op(one_shot_all_reduce_out_of_place_graph)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype, tail=True):
                self._check_graph(one_shot_all_reduce_out_of_place_graph, dtype, 8195, 1)

    def test_graph_ab_iteration(self) -> None:
        self._check_op(one_shot_all_reduce_out_of_place_graph_ab)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype, tail=True):
                self._check_graph(one_shot_all_reduce_out_of_place_graph_ab, dtype, 8195, 1)

    def test_graph_ab_iteration_wraparound(self) -> None:
        self._check_graph(one_shot_all_reduce_out_of_place_graph_ab, torch.float32, 8195, 2, start_iteration=2**32 - 3)

    def test_invalid_launch_config(self) -> None:
        input_tensor = torch.zeros(64, dtype=torch.float32, device=self.device)
        output = torch.empty_like(input_tensor)
        ops = (
            partial(one_shot_all_reduce, input_tensor, out=output),
            partial(two_shot_all_reduce, input_tensor, out=output),
            partial(one_shot_all_reduce_out_of_place_graph, input_tensor, output),
            partial(one_shot_all_reduce_out_of_place, input_tensor, output),
            partial(two_shot_all_reduce_out_of_place, input_tensor, output),
        )
        if self.world_size == 2:
            ops += (partial(single_signal_all_reduce, input_tensor, output),)
        for name, values in (
            ("DEEPSYMM_ALLREDUCE_NUM_WG", ("0", "257", "abc")),
            ("DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG", ("0", "33", "2x")),
        ):
            for value in values:
                with self.subTest(name=name, value=value), patch.dict(os.environ, {name: value}):
                    for op in ops:
                        with self.assertRaisesRegex(RuntimeError, name):
                            op()

    def test_size_sweep(self) -> None:
        # Message sizes follow test_deepsymm_collectives.py; override with SYMM_SIZES_KB.
        ops = (
            (one_shot_all_reduce_out_of_place_graph, False),
            (one_shot_all_reduce_out_of_place_graph_ab, False),
            (two_shot_all_reduce_out_of_place_graph_ab, True),
        )
        for size_kb in sweep_sizes_kb():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                element_size = torch.empty((), dtype=dtype).element_size()
                alignment = self.world_size * (16 // element_size)
                numel = max(size_kb * 1024 // element_size // alignment * alignment, alignment)
                for op, two_shot in ops:
                    with self.subTest(op=op.__name__, dtype=dtype, size_kb=size_kb):
                        self._check_graph(op, dtype, numel, 1, two_shot=two_shot)

    def test_two_shot_graph_ab_iteration(self) -> None:
        self._check_op(two_shot_all_reduce_out_of_place_graph_ab)

    def test_single_signal_graph_ab_iteration(self) -> None:
        if self.world_size != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        self._check_op(single_signal_all_reduce, calls_per_graph_options=(1, 2, 3))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype, tail=True):
                self._check_graph(single_signal_all_reduce, dtype, 8195, 1, single_signal=True)

    def test_single_signal_graph_ab_iteration_wraparound(self) -> None:
        if self.world_size != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        self._check_graph(
            single_signal_all_reduce, torch.float32, 8195, 2, start_iteration=2**32 - 3, single_signal=True
        )

    def test_single_signal_size_sweep(self) -> None:
        if self.world_size != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        for size_kb in sweep_sizes_kb():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                numel = max(size_kb * 1024 // torch.empty((), dtype=dtype).element_size(), 1)
                with self.subTest(dtype=dtype, size_kb=size_kb):
                    self._check_graph(single_signal_all_reduce, dtype, numel, 1, single_signal=True)

    def test_single_signal_grid_stride(self) -> None:
        # Few work-groups leave many vectors per work-item.
        if self.world_size != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        with patch.dict(os.environ, {"DEEPSYMM_ALLREDUCE_NUM_WG": "2"}):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    self._check_graph(single_signal_all_reduce, dtype, 64 * 1024 + 3, 2, single_signal=True)

    def test_single_signal_caps_work_groups(self) -> None:
        # Single-signal work-groups must all be co-resident, so a larger override is capped.
        if self.world_size != 2:
            self.skipTest("single-signal all-reduce needs exactly two ranks")
        with patch.dict(os.environ, {"DEEPSYMM_ALLREDUCE_NUM_WG": "256"}):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    self._check_graph(single_signal_all_reduce, dtype, 512 * 1024 + 3, 2, single_signal=True)

    def test_out_of_place_default_is_graph_safe(self) -> None:
        # The public out-of-place APIs dispatch to the iteration A/B kernels.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(op="one_shot", dtype=dtype):
                self._check_graph(one_shot_all_reduce_out_of_place, dtype, 8195, 2)
            with self.subTest(op="two_shot", dtype=dtype):
                numel = self.world_size * 4099 * (16 // torch.empty((), dtype=dtype).element_size())
                self._check_graph(two_shot_all_reduce_out_of_place, dtype, numel, 2, two_shot=True)

    def test_two_shot_graph_ab_iteration_wraparound(self) -> None:
        numel = self.world_size * 4099 * 4
        self._check_graph(
            two_shot_all_reduce_out_of_place_graph_ab,
            torch.float32,
            numel,
            2,
            start_iteration=2**32 - 3,
            two_shot=True,
        )


PROFILE_LABEL_PATTERN = re.compile(r"^(one_shot|two_shot|dist)\.(eager|eager_oop|graph)\.(\d+)KiB$")
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_profile_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="PTI profile of all-reduce eager vs graph mode")
    parser.add_argument("--pti-profile", action="store_true", help="run the PTI comparison instead of unit tests")
    parser.add_argument(
        "--sizes-kb", default=os.getenv("SYMM_SIZES_KB", DEFAULT_SIZES_KB), help="comma-separated message sizes in KiB"
    )
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bfloat16")
    parser.add_argument(
        "--profile-dir", type=Path, default=Path(os.getenv("SYMM_PROFILE_DIR", "pti-traces/allreduce-graph"))
    )
    parser.add_argument("--profile-iterations", type=int, default=10)
    parser.add_argument("--profile-warmup", type=int, default=5)
    parser.add_argument("--graph-calls", type=int, default=8, help="all-reduce calls per timed batch / captured graph")
    args, rest = parser.parse_known_args(argv)
    try:
        args.sizes_kb = [int(x) for x in args.sizes_kb.split(",")]
    except ValueError:
        parser.error("--sizes-kb must be comma-separated integers")
    if (
        not args.sizes_kb
        or min(args.sizes_kb) <= 0
        or min(args.profile_iterations, args.profile_warmup, args.graph_calls) <= 0
    ):
        parser.error("sizes, iterations, warmup and graph-calls must be positive")
    return args, rest


def build_profile_cases(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> list[dict]:
    dtype = DTYPES[args.dtype]
    element_size = torch.empty((), dtype=dtype).element_size()
    alignment = world_size * (16 // element_size)
    cases = []
    for size_kb in args.sizes_kb:
        numel = max(size_kb * 1024 // element_size // alignment * alignment, alignment)
        torch.manual_seed(5100 + rank + size_kb)
        input_tensor = torch.randn(numel, dtype=dtype, device=device)
        expected = input_tensor.to(torch.float32, copy=True)
        dist.all_reduce(expected)
        expected = expected.to(dtype)

        def make(family, mode, op, output, check_output=True, *, size_kb=size_kb, expected=expected):
            def batch():
                for _ in range(args.graph_calls):
                    op()

            op()  # initialize the symmetric workspace before capture
            torch.xpu.synchronize()
            dist.barrier()
            run = batch
            graph = None
            if mode == "graph":
                graph = torch.xpu.XPUGraph()
                with torch.xpu.graph(graph):
                    batch()
                torch.xpu.synchronize()
                dist.barrier()
                run = graph.replay
            cases.append(
                {
                    "label": f"{family}.{mode}.{size_kb}KiB",
                    "family": family,
                    "mode": mode,
                    "size_kb": size_kb,
                    "run": run,
                    "graph": graph,
                    "output": output,
                    "expected": expected,
                    "check": check_output,
                }
            )

        # eager: in-place API with out=; eager_oop / graph: out-of-place API (device-iteration A/B kernels), eager vs graph replay.
        for family, eager_op, graph_op in (
            ("one_shot", one_shot_all_reduce, one_shot_all_reduce_out_of_place),
            ("two_shot", two_shot_all_reduce, two_shot_all_reduce_out_of_place),
        ):
            output = torch.empty_like(input_tensor)
            make(family, "eager", partial(eager_op, input_tensor, out=output), output)
            output = torch.empty_like(input_tensor)
            make(family, "eager_oop", partial(graph_op, input_tensor, output), output)
            output = torch.empty_like(input_tensor)
            make(family, "graph", partial(graph_op, input_tensor, output), output)

        # dist.all_reduce is in-place and accumulates across calls; only timing matters here.
        for mode in ("eager", "graph"):
            dist_tensor = input_tensor.clone()
            try:
                make("dist", mode, partial(dist.all_reduce, dist_tensor), dist_tensor, check_output=False)
            except Exception as error:  # noqa: BLE001
                if rank == 0:
                    print(f"[skip] dist.all_reduce {mode} {size_kb}KiB: {type(error).__name__}: {error}", flush=True)
    return cases


def parse_profile_trace(path: Path) -> dict[str, dict]:
    events = json.loads(path.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel" and "dur" in e]
    stats: dict[str, dict] = {}
    for annotation in events:
        if not (
            annotation.get("ph") == "X"
            and annotation.get("cat") == "user_annotation"
            and PROFILE_LABEL_PATTERN.fullmatch(annotation.get("name", ""))
        ):
            continue
        start, end = annotation["ts"], annotation["ts"] + annotation["dur"]
        inside = [k for k in kernels if k["ts"] >= start and k["ts"] + k["dur"] <= end + 1e-3]
        entry = stats.setdefault(
            annotation["name"], {"kernel_us": 0.0, "wall_us": 0.0, "count": 0, "names": set(), "durations": []}
        )
        entry["kernel_us"] += sum(k["dur"] for k in inside)
        entry["durations"].extend(k["dur"] for k in sorted(inside, key=lambda k: k["ts"]))
        entry["wall_us"] += annotation["dur"]
        entry["count"] += 1
        entry["names"].update(k["name"].split("<", 1)[0].split("::")[-1] for k in inside)
    if not stats:
        raise RuntimeError(f"{path}: no profile annotations found")
    return stats


def load_rank_stats(profile_dir: Path, world_size: int, timeout_s: float = 120.0) -> list[dict[str, dict]]:
    # Read traces from disk: collectives after profiler stop can hang while PTI is attached.
    deadline = time.monotonic() + timeout_s
    result = []
    for peer in range(world_size):
        path = profile_dir / f"pti_allreduce_graph_rank{peer}.json"
        while True:
            try:
                result.append(parse_profile_trace(path))
                break
            except (OSError, ValueError, RuntimeError, KeyError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
    return result


def print_profile_summary(args: argparse.Namespace, cases: list[dict], rank_stats: list[dict[str, dict]]) -> None:
    per_call = args.profile_iterations * args.graph_calls
    columns = []
    for case in cases:
        key = f"{case['family']}.{case['mode']}"
        if key not in columns:
            columns.append(key)
    metrics: dict[tuple[int, str], dict] = {}
    rows = []
    legend: dict[str, str] = {}
    for case in cases:
        per_rank = [s[case["label"]] for s in rank_stats if case["label"] in s]
        key = f"{case['family']}.{case['mode']}"
        names = ",".join(sorted(set().union(*(s["names"] for s in per_rank))))
        durations = [s["durations"] for s in per_rank]
        if len({len(d) for d in durations}) == 1:
            # A kernel that starts early spins on peers that launch later, so the
            # fastest rank at each launch best reflects the kernel itself.
            kernel_us = sum(min(values) for values in zip(*durations)) / per_call
        else:
            kernel_us = min(s["kernel_us"] for s in per_rank) / per_call
        entry = {
            "kernel_us": kernel_us,
            "kernel_max_rank_us": max(s["kernel_us"] for s in per_rank) / per_call,
            "wall_us": max(s["wall_us"] for s in per_rank) / per_call,
        }
        metrics[(case["size_kb"], key)] = entry
        legend[key] = names
        rows.append({"label": case["label"], "kernels": names, **entry})

    width = max(len(c) for c in columns) + 2

    def table(title: str, value) -> None:
        print(f"\n{title}", flush=True)
        print(f"{'KiB':>6}" + "".join(f"{c:>{width}}" for c in columns), flush=True)
        print("-" * (6 + width * len(columns)), flush=True)
        for size_kb in args.sizes_kb:
            cells = []
            for column in columns:
                entry = metrics.get((size_kb, column))
                text = value(size_kb, entry) if entry else "-"
                cells.append(f"{text:>{width}}")
            print(f"{size_kb:>6}" + "".join(cells), flush=True)

    print(
        f"\nPer all-reduce call; dtype={args.dtype} calls/batch={args.graph_calls} "
        f"iterations={args.profile_iterations} world_size={len(rank_stats)}",
        flush=True,
    )
    table("Kernel time (us), per-launch minimum over ranks", lambda size, e: f"{e['kernel_us']:.2f}")
    print("\nKernels:", flush=True)
    for column in columns:
        print(f"  {column:<{width}}{legend[column]}", flush=True)
    (args.profile_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nWall time and slowest-rank kernel time are in {args.profile_dir / 'summary.json'}", flush=True)


def run_profile(args: argparse.Namespace) -> None:
    rank, world_size, local_rank = init_distributed("29825")
    if world_size < 2:
        raise RuntimeError("launch with at least two ranks")
    device = torch.device("xpu", local_rank)
    args.profile_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.profile_dir / f"pti_allreduce_graph_rank{rank}.json"
    cases = build_profile_cases(args, rank, world_size, device)

    rtol, atol = (1e-5, 1e-5) if args.dtype == "float32" else (2e-2, 5e-2)
    for case in cases:
        if not case["check"]:
            continue
        case["output"].fill_(float("nan"))
        case["run"]()
        torch.xpu.synchronize()
        torch.testing.assert_close(
            case["output"], case["expected"], rtol=rtol, atol=atol, msg=lambda d, c=case: f"{c['label']}\n{d}"
        )
    dist.barrier()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU], record_shapes=True
    ) as profiler:
        for case in cases:
            for _ in range(args.profile_warmup):
                case["run"]()
            torch.xpu.synchronize()
        for iteration in range(args.profile_iterations):
            for case in cases if iteration % 2 == 0 else reversed(cases):
                dist.barrier()
                with torch.profiler.record_function(case["label"]):
                    case["run"]()
                    torch.xpu.synchronize()
        dist.barrier()
        torch.xpu.synchronize()
    profiler.export_chrome_trace(str(trace_path))
    print(f"[PTI rank {rank}] correctness PASS; exported {trace_path}", flush=True)
    if rank == 0:
        print_profile_summary(args, cases, load_rank_stats(args.profile_dir, world_size))
    dist.destroy_process_group()


if __name__ == "__main__":
    profile_args, unittest_args = parse_profile_args(sys.argv[1:])
    if profile_args.pti_profile:
        run_profile(profile_args)
    else:
        unittest.main(argv=[sys.argv[0], *unittest_args], failfast=True)
