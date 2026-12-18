"""Correctness and performance comparison for symmetric-memory collectives.

Usage:
    torchrun --standalone --nproc-per-node=4 tests/test_deepsymm_collectives.py

    mpirun -n 4 python -u tests/test_deepsymm_collectives.py \
        --sizes-kb 1,2,4,8,16,32,64,128,256,512,1024,2048 \
        --warmup 10 --iterations 30

    mpirun -n 4 python -u tests/test_deepsymm_collectives.py \
        --sizes-kb 1,2,4 --pti-profile --profile-dir ./pti-traces

Environment:
    SYMM_SIZES_KB=1,2,4,8,16,32,64,128,256,512,1024,2048
    SYMM_WARMUP=10
    SYMM_LOOP=30
    SYMM_DTYPE=bfloat16
    SYMM_PTI_PROFILE=0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import unittest
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed as _init_torch_distributed

from deep_symm import collectives
from deep_symm.collectives import (
    all_gather_into_tensor,
    all_gatherv,
    one_shot_all_reduce,
    one_shot_all_reduce_out_of_place,
    reduce_scatter_tensor,
    reduce_scatterv,
    two_shot_all_reduce,
    two_shot_all_reduce_out_of_place,
)

DEFAULT_SIZES_KB = "1,2,4,8,16,32,64,128,256,512,1024,2048"
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
INTEGER_GATHER_DTYPES = (torch.int32, torch.int16, torch.int8)
PROFILE_LABEL_PATTERN = re.compile(r"^(one_shot|two_shot|dist)\.(all_reduce|all_gather|reduce_scatter)\.(\d+)KiB$")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return parsed


def parse_sizes_kb(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("--sizes-kb must be a comma-separated list of integers") from error
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("--sizes-kb values must all be positive")
    return sizes


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and benchmark DeepSymm one-shot collectives")
    parser.add_argument(
        "--sizes-kb",
        type=parse_sizes_kb,
        default=parse_sizes_kb(os.getenv("SYMM_SIZES_KB", DEFAULT_SIZES_KB)),
        help="comma-separated total message sizes in KiB (default: %(default)s)",
    )
    parser.add_argument(
        "--warmup",
        type=positive_int,
        default=int(os.getenv("SYMM_WARMUP", "10")),
        help="warmup iterations per implementation (default: %(default)s)",
    )
    parser.add_argument(
        "--iterations",
        "--loop",
        dest="iterations",
        type=positive_int,
        default=int(os.getenv("SYMM_LOOP", "30")),
        help="timed iterations per implementation (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPES),
        default=os.getenv("SYMM_DTYPE", "bfloat16"),
        help="benchmark dtype (default: %(default)s)",
    )
    parser.add_argument(
        "--master-port",
        type=positive_int,
        default=int(os.getenv("MASTER_PORT", "29541")),
        help="TCP rendezvous port fallback when MASTER_PORT is not set",
    )
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="skip correctness tests and run only the benchmark",
    )
    parser.add_argument(
        "--pti-profile",
        action="store_true",
        default=env_flag("SYMM_PTI_PROFILE"),
        help="capture separate PTI/Kineto XPU traces after each timed benchmark",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=Path(os.getenv("SYMM_PROFILE_DIR", "pti-traces")),
        help="directory for PTI Chrome traces (default: %(default)s)",
    )
    parser.add_argument(
        "--profile-iterations",
        type=positive_int,
        default=int(os.getenv("SYMM_PROFILE_ITERATIONS", "10")),
        help="iterations captured in each PTI trace (default: %(default)s)",
    )
    parser.add_argument(
        "--profile-warmup",
        type=positive_int,
        default=int(os.getenv("SYMM_PROFILE_WARMUP", "5")),
        help="warmup iterations before each PTI annotation (default: %(default)s)",
    )
    parser.add_argument(
        "--profile-impl",
        choices=("one-shot", "two-shot", "dist", "both", "all"),
        default=os.getenv("SYMM_PROFILE_IMPL", "all"),
        help="implementations included in PTI traces (default: %(default)s)",
    )
    return parser.parse_args()


def init_distributed(master_port: int) -> tuple[int, int, torch.device]:
    if dist.is_initialized():
        rank, world_size, local_rank = dist.get_rank(), dist.get_world_size(), torch.xpu.current_device()
    else:
        rank, world_size, local_rank = _init_torch_distributed(str(master_port))
    if world_size < 2:
        raise RuntimeError("one-shot collective tests require at least two ranks")
    return rank, world_size, torch.device("xpu", local_rank)


def assert_all_ranks(condition: bool, message: str, device: torch.device) -> None:
    result = torch.tensor(int(condition), dtype=torch.int32, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MIN)
    assert result.item(), message


def tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5
    return 2e-2, 5e-2


def test_correctness(rank: int, world_size: int, device: torch.device) -> None:
    reduction_dtypes = (torch.float32, torch.float16, torch.bfloat16)
    for dtype in reduction_dtypes:
        torch.manual_seed(1000 + rank)
        all_reduce_input = torch.randn((17, 19), dtype=dtype, device=device)
        actual_all_reduce = one_shot_all_reduce(all_reduce_input)
        expected_all_reduce = all_reduce_input.clone()
        dist.all_reduce(expected_all_reduce)
        rtol, atol = tolerance(dtype)
        assert_all_ranks(
            torch.allclose(actual_all_reduce.float(), expected_all_reduce.float(), rtol=rtol, atol=atol),
            f"one_shot_all_reduce mismatch for {dtype}",
            device,
        )

        fresh = torch.empty_like(all_reduce_input)
        returned = one_shot_all_reduce_out_of_place(all_reduce_input, fresh)
        assert_all_ranks(
            returned is fresh and torch.allclose(fresh.float(), expected_all_reduce.float(), rtol=rtol, atol=atol),
            f"one_shot_all_reduce_out_of_place mismatch for {dtype}",
            device,
        )

        vector_elements = 16 // all_reduce_input.element_size()
        two_shot_input = torch.randn(
            world_size * vector_elements * 13,
            dtype=dtype,
            device=device,
        )
        actual_two_shot = two_shot_all_reduce(two_shot_input)
        expected_two_shot = two_shot_input.clone()
        dist.all_reduce(expected_two_shot)
        assert_all_ranks(
            torch.allclose(
                actual_two_shot.float(),
                expected_two_shot.float(),
                rtol=rtol,
                atol=atol,
            ),
            f"two_shot_all_reduce mismatch for {dtype}",
            device,
        )

        fresh_two_shot = torch.empty_like(two_shot_input)
        returned = two_shot_all_reduce_out_of_place(two_shot_input, fresh_two_shot)
        assert_all_ranks(
            returned is fresh_two_shot
            and torch.allclose(fresh_two_shot.float(), expected_two_shot.float(), rtol=rtol, atol=atol),
            f"two_shot_all_reduce_out_of_place mismatch for {dtype}",
            device,
        )

        gather_input = torch.randn((7, 13), dtype=dtype, device=device)
        actual_gather = all_gather_into_tensor(gather_input)
        expected_gather = torch.empty((7 * world_size, 13), dtype=dtype, device=device)
        dist.all_gather_into_tensor(expected_gather, gather_input)
        assert_all_ranks(
            torch.equal(actual_gather, expected_gather),
            f"all_gather_into_tensor mismatch for {dtype}",
            device,
        )

        reduce_scatter_input = torch.randn((5 * world_size, 11), dtype=dtype, device=device)
        actual_reduce_scatter = reduce_scatter_tensor(reduce_scatter_input)
        expected_reduce_scatter = torch.empty((5, 11), dtype=dtype, device=device)
        dist.reduce_scatter_tensor(expected_reduce_scatter, reduce_scatter_input)
        assert_all_ranks(
            torch.allclose(
                actual_reduce_scatter.float(),
                expected_reduce_scatter.float(),
                rtol=rtol,
                atol=atol,
            ),
            f"reduce_scatter_tensor mismatch for {dtype}",
            device,
        )

    invalid_two_shot_input = torch.empty(
        world_size * (16 // torch.empty((), dtype=torch.float32).element_size()) + 1,
        dtype=torch.float32,
        device=device,
    )
    try:
        two_shot_all_reduce(invalid_two_shot_input)
    except ValueError:
        rejected_invalid_shape = True
    else:
        rejected_invalid_shape = False
    assert_all_ranks(
        rejected_invalid_shape,
        "two_shot_all_reduce accepted a non-vector-aligned rank chunk",
        device,
    )

    fp8_dtypes = [
        dtype
        for dtype in (
            getattr(torch, "float8_e4m3fn", None),
            getattr(torch, "float8_e5m2", None),
        )
        if dtype is not None
    ]
    for dtype in fp8_dtypes:
        torch.manual_seed(2000 + rank)
        gather_input = torch.randn((9, 7), dtype=torch.float32, device=device).to(dtype)
        actual_gather = all_gather_into_tensor(gather_input)
        expected_gather = torch.empty((9 * world_size, 7), dtype=dtype, device=device)
        dist.all_gather_into_tensor(expected_gather, gather_input)
        assert_all_ranks(
            torch.equal(actual_gather.view(torch.uint8), expected_gather.view(torch.uint8)),
            f"all_gather_into_tensor mismatch for {dtype}",
            device,
        )

    for dtype in INTEGER_GATHER_DTYPES:
        limits = torch.iinfo(dtype)
        expected = torch.tensor(
            [[limits.min, limits.max, -1, 0, peer] * 13 for peer in range(world_size)],
            dtype=dtype,
            device=device,
        ).reshape(world_size * 5, 13)
        for offset in (0, 1):
            local = torch.empty(65 + offset, dtype=dtype, device=device)[offset:].view(5, 13)
            local.copy_(expected.narrow(0, rank * 5, 5))
            output = torch.empty(expected.numel() + offset, dtype=dtype, device=device)[offset:].view_as(expected)
            returned = all_gather_into_tensor(local, out=output)
            assert_all_ranks(
                returned is output and torch.equal(output, expected),
                f"integer all_gather_into_tensor mismatch: {dtype}, offset={offset}",
                device,
            )

    if rank == 0:
        print("correctness: PASS", flush=True)


def test_variable_correctness(rank: int, world_size: int, device: torch.device) -> None:
    dtypes = (*DTYPES.values(), torch.float8_e4m3fn, torch.float8_e5m2, *INTEGER_GATHER_DTYPES)
    cases = (
        ([3] * world_size, (11,)),
        ([peer * 2 + 1 for peer in range(world_size)], (11,)),
        ([0 if peer % 2 == 0 else 3 for peer in range(world_size)], (7,)),
        ([0] * world_size, (11,)),
        ([1 if peer == world_size - 1 else 0 for peer in range(world_size)], ()),
        ([peer * 17 + 1027 for peer in range(world_size)], (13,)),
        ([peer * 17 + 16387 for peer in range(world_size)], (13,)),
        ([16387 * world_size if peer == world_size - 1 else 0 for peer in range(world_size)], (13,)),
        ([peer + 1 for peer in range(world_size)], (0, 3)),
    )
    for dtype in dtypes:
        for sizes, trailing in cases:
            total = sum(sizes)
            begin = sum(sizes[:rank])
            # Use offset views to exercise contiguous but unaligned input/output pointers.
            if dtype in INTEGER_GATHER_DTYPES:
                limits = torch.iinfo(dtype)
                values = torch.tensor([limits.min, limits.max, -1, 0, 1], dtype=dtype, device=device)
                rows = values[torch.arange(total, device=device) % values.numel()]
            else:
                rows = torch.arange(total, dtype=torch.float32, device=device) % 17
            expected = torch.empty((total, *trailing), dtype=dtype, device=device)
            expected.copy_(rows.reshape(total, *((1,) * len(trailing))).expand(total, *trailing))
            shard = expected.narrow(0, begin, sizes[rank])
            local = torch.empty(shard.numel() + 1, dtype=dtype, device=device)[1:].view(shard.shape)
            local.copy_(shard)
            gathered = torch.empty(expected.numel() + 1, dtype=dtype, device=device)[1:].view(expected.shape)
            returned = all_gatherv(local, sizes, out=gathered)
            assert_all_ranks(
                returned is gathered and torch.equal(gathered.view(torch.uint8), expected.view(torch.uint8)),
                f"all_gatherv mismatch: {dtype}, {sizes}, {trailing}",
                device,
            )
            if dtype not in DTYPES.values():
                continue
            reduce_input = (expected.float() + rank).to(dtype)
            expected_sum = reduce_input.clone()
            dist.all_reduce(expected_sum)
            reduced = torch.empty(shard.numel() + 1, dtype=dtype, device=device)[1:].view(shard.shape)
            returned = reduce_scatterv(reduce_input, tuple(sizes), out=reduced)
            rtol, atol = tolerance(dtype)
            assert_all_ranks(
                returned is reduced
                and torch.allclose(
                    reduced.float(), expected_sum.narrow(0, begin, sizes[rank]).float(), rtol=rtol, atol=atol
                ),
                f"reduce_scatterv mismatch: {dtype}, {sizes}, {trailing}",
                device,
            )

    # Queue calls without host/device synchronization, retaining outputs while
    # revisiting cached layouts across dtype, size, and algorithm changes.
    pending = []
    for iteration in range(16):
        scale = (4099, 1, 0, 2051)[iteration % 4]
        sizes = [((peer + iteration) % 5) * scale for peer in range(world_size)]
        if iteration % 4 == 0:
            sizes = [32771 if peer == (iteration // 4) % world_size else 0 for peer in range(world_size)]
        dtype = tuple(DTYPES.values())[iteration % len(DTYPES)]
        local = torch.full((sizes[rank], 11), rank + iteration, dtype=dtype, device=device)
        reduce_input = torch.full((sum(sizes), 11), rank + iteration, dtype=dtype, device=device)
        pending.append(
            (
                iteration,
                sizes,
                local,
                reduce_input,
                all_gatherv(local, sizes),
                reduce_scatterv(reduce_input, sizes),
            )
        )
    for iteration, sizes, _local, _input, gathered, reduced in pending:
        expected = torch.cat(
            [
                torch.full((size, 11), peer + iteration, dtype=gathered.dtype, device=device)
                for peer, size in enumerate(sizes)
            ]
        )
        assert_all_ranks(torch.equal(gathered, expected), "allgatherv slot reuse mismatch", device)
        value = world_size * iteration + world_size * (world_size - 1) // 2
        assert_all_ranks(
            torch.equal(reduced, torch.full_like(reduced, value)), "reduce_scatterv slot reuse mismatch", device
        )

    for op in (all_gatherv, reduce_scatterv):
        valid = torch.empty((1 if op is all_gatherv else world_size, 3), device=device)
        for sizes, error in (
            ([1] * (world_size - 1), ValueError),
            ([-1] * world_size, ValueError),
            ([1.0] * world_size, TypeError),
            ([True] * world_size, TypeError),
            ([2] * world_size, ValueError),
            ([2**63] * world_size, ValueError),
        ):
            try:
                op(valid, sizes)
            except error:
                pass
            else:
                raise AssertionError(f"{op.__name__} accepted invalid split_sizes {sizes}")
        try:
            op(valid, [1] * world_size, out=torch.empty((0, 3), device=device))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{op.__name__} accepted an invalid output shape")

    # Non-default groups use group-local split indices, including the two-rank
    # handshake and single-rank/empty-shard cases.
    for members in (list(range(0, world_size, 2)), list(range(1, world_size, 2))):
        if not members:
            continue
        group = dist.new_group(members)
        valid = True
        if rank in members:
            group_rank = dist.get_rank(group)
            sizes = [peer * 3 for peer in range(len(members))]
            local = torch.full((sizes[group_rank],), float(group_rank), device=device)
            gathered = all_gatherv(local, sizes, group=group)
            expected = torch.cat([torch.full((size,), float(peer), device=device) for peer, size in enumerate(sizes)])
            reduce_input = torch.full((sum(sizes),), float(rank + 1), device=device)
            reduced = reduce_scatterv(reduce_input, sizes, group=group)
            valid = torch.equal(gathered, expected) and torch.equal(
                reduced, torch.full_like(reduced, sum(peer + 1 for peer in members))
            )
        assert_all_ranks(valid, f"variable collectives subgroup mismatch: {members}", device)

    if rank == 0:
        print("variable collectives correctness: PASS", flush=True)


def test_gather_scatter_sync_transitions(rank: int, world_size: int, device: torch.device) -> None:
    pending = []
    for dtype in (torch.float32, torch.bfloat16):
        for iteration, count in enumerate((16385, 17, 8193, 0, 16385)):
            local = torch.full((count + 1,), float(rank + iteration), dtype=dtype, device=device)[1:]
            source = torch.full((world_size * count + 1,), float(rank + iteration), dtype=dtype, device=device)[1:]
            gathered = torch.empty((world_size * count + 1,), dtype=dtype, device=device)[1:]
            reduced = torch.empty((count + 1,), dtype=dtype, device=device)[1:]
            all_gather_into_tensor(local, out=gathered)
            reduce_scatter_tensor(source, out=reduced)
            pending.append((iteration, local, source, gathered, reduced))
    for iteration, _local, _source, gathered, reduced in pending:
        expected = torch.cat([torch.full_like(reduced, float(peer + iteration)) for peer in range(world_size)])
        value = world_size * iteration + world_size * (world_size - 1) // 2
        assert_all_ranks(torch.equal(gathered, expected), "all-gather synchronization transition mismatch", device)
        assert_all_ranks(
            torch.equal(reduced, torch.full_like(reduced, value)),
            "reduce-scatter synchronization transition mismatch",
            device,
        )
    if rank == 0:
        print("gather/scatter synchronization transitions: PASS", flush=True)


def test_ping_pong_reuse(rank: int, world_size: int, device: torch.device) -> None:
    iterations = 16
    element_size = torch.empty((), dtype=torch.bfloat16).element_size()
    total_numel = 32 * 1024 // element_size
    alignment = world_size * (16 // element_size)
    total_numel = total_numel // alignment * alignment
    chunk = total_numel // world_size
    rank_sum = world_size * (world_size - 1) // 2

    # Different collective layouts must not overlap in the shared workspace.
    ranks = list(range(world_size))
    all_reduce_group = dist.new_group(ranks)
    two_shot_group = dist.new_group(ranks)
    gather_scatter_group = dist.new_group(ranks)

    all_reduce_outputs = []
    two_shot_outputs = []
    all_gather_outputs = []
    reduce_scatter_outputs = []
    inputs = []
    for iteration in range(iterations):
        all_reduce_input = torch.full(
            (total_numel,),
            iteration + rank,
            dtype=torch.bfloat16,
            device=device,
        )
        gather_input = torch.full(
            (chunk,),
            iteration + rank,
            dtype=torch.bfloat16,
            device=device,
        )
        reduce_scatter_input = torch.cat(
            [
                torch.full(
                    (chunk,),
                    iteration + rank + target,
                    dtype=torch.bfloat16,
                    device=device,
                )
                for target in range(world_size)
            ]
        )
        inputs.extend((all_reduce_input, gather_input, reduce_scatter_input))
        all_reduce_outputs.append(one_shot_all_reduce(all_reduce_input, group=all_reduce_group))
        two_shot_outputs.append(two_shot_all_reduce(all_reduce_input, group=two_shot_group))
        all_gather_outputs.append(all_gather_into_tensor(gather_input, group=gather_scatter_group))
        reduce_scatter_outputs.append(reduce_scatter_tensor(reduce_scatter_input, group=gather_scatter_group))

    torch.xpu.synchronize()
    matches = True
    for iteration in range(iterations):
        matches &= bool(torch.all(all_reduce_outputs[iteration] == world_size * iteration + rank_sum).item())
        matches &= bool(torch.all(two_shot_outputs[iteration] == world_size * iteration + rank_sum).item())
        gathered = all_gather_outputs[iteration].view(world_size, chunk)
        for source in range(world_size):
            matches &= bool(torch.all(gathered[source] == iteration + source).item())
        matches &= bool(
            torch.all(reduce_scatter_outputs[iteration] == world_size * (iteration + rank) + rank_sum).item()
        )

    assert_all_ranks(matches, "ping-pong inbox reuse mismatch", device)
    if rank == 0:
        print("ping-pong reuse: PASS", flush=True)


def test_gather_scatter_graph(rank: int, world_size: int, device: torch.device) -> None:
    for dtype in (*DTYPES.values(), *INTEGER_GATHER_DTYPES, torch.float8_e4m3fn, torch.float8_e5m2):
        sizes_cases = (
            [3] * world_size,
            [8195] * world_size,
            [0 if peer % 2 == 0 else peer + 3 for peer in range(world_size)],
            [peer * 17 + 8195 for peer in range(world_size)],
            [0] * world_size,
            [65537 if peer == world_size - 1 else 0 for peer in range(world_size)],
        )
        inputs = []
        operations = []
        for case, sizes in enumerate(sizes_cases):
            local = torch.zeros((sizes[rank], 13), dtype=dtype, device=device)
            source = torch.zeros((sum(sizes), 13), dtype=dtype, device=device)
            inputs.extend((local, source))
            for variable in (False, True) if case in (0, 1, 4) else (True,):
                for gather in (True, False) if dtype in DTYPES.values() else (True,):
                    op = (
                        (all_gatherv if variable else all_gather_into_tensor)
                        if gather
                        else (reduce_scatterv if variable else reduce_scatter_tensor)
                    )
                    for _ in range(2):
                        output = torch.empty_like(source if gather else local)
                        args = (local if gather else source, *((sizes,) if variable else ()))
                        operations.append((partial(op, *args, out=output), output, sizes, gather))
        for run, *_ in operations:
            run()
        torch.xpu.synchronize()
        dist.barrier()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            for run, *_ in operations:
                run()
        torch.xpu.synchronize()
        dist.barrier()

        captured_resources = [
            manager.resources
            for manager in collectives._MANAGERS.values()
            if manager.group_name == dist.group.WORLD.group_name
            and manager.collective != "allreduce"
            and manager.resources is not None
        ]
        if dtype == torch.bfloat16:
            growth_tensors = []
            for name, op, gather, variable in (
                ("allgather", all_gather_into_tensor, True, False),
                ("reduce_scatter", reduce_scatter_tensor, False, False),
                ("allgatherv", all_gatherv, True, True),
                ("reduce_scatterv", reduce_scatterv, False, True),
            ):
                manager = collectives._manager(dist.group.WORLD, name)
                old = manager.resources
                if old is None:
                    continue
                count = old.capacity_bytes // (2 * world_size * torch.empty((), dtype=dtype).element_size()) + 16
                sizes = [count + (peer if variable else 0) for peer in range(world_size)]
                source = torch.zeros(sizes[rank] if gather else sum(sizes), dtype=dtype, device=device)
                growth_tensors.append((source, op(source, sizes) if variable else op(source)))
                assert_all_ranks(
                    manager.resources is not old and any(resource is old for resource in manager.retired_resources),
                    f"{name} did not retain the captured workspace after growth",
                    device,
                )
            torch.xpu.synchronize()
            dist.barrier()

        snapshots = []
        for iteration in range(6):
            for input_tensor in inputs:
                input_tensor.fill_(rank % 7 + iteration)
            if rank == iteration % world_size:
                torch.xpu._sleep(1_000_000)
            # Interleaved eager calls must advance the same device-side state.
            if iteration % 2:
                for run, *_ in operations:
                    run()
            graph.replay()
            snapshots.append([output.clone() for _, output, _, _ in operations])
        torch.xpu.synchronize()
        matches = True
        for iteration, outputs in enumerate(snapshots):
            for output, (_, _, sizes, gather) in zip(outputs, operations):
                if gather:
                    expected = torch.cat(
                        [
                            torch.full((size, 13), peer % 7 + iteration, dtype=dtype, device=device)
                            for peer, size in enumerate(sizes)
                        ]
                    )
                else:
                    value = sum(peer % 7 for peer in range(world_size)) + world_size * iteration
                    expected = torch.full_like(output, value)
                matches &= torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
        for resources in captured_resources:
            tags = resources.iteration_state[:: collectives._GRAPH_ITERATION_STRIDE]
            matches &= torch.equal(tags, tags[0].expand_as(tags))
        assert_all_ranks(matches, f"gather/scatter graph replay mismatch for {dtype}", device)
    if rank == 0:
        print("gather/scatter graph replay: PASS", flush=True)


class TestGatherScatterWorkspace(unittest.TestCase):
    def test_device_iteration_is_not_advanced_on_host(self) -> None:
        manager = object.__new__(collectives._WorkspaceManager)
        manager.lock = threading.Lock()
        manager.rank = 0
        manager.iteration = 0
        state = torch.ones(2048, dtype=torch.int64)
        manager.resources = SimpleNamespace(
            capacity_bytes=64, iteration_state=state, workspace=SimpleNamespace(get_buffer=lambda *args, **kwargs: None)
        )
        for _ in range(3):
            _, _, iteration = manager.acquire(32, torch.float32)
            self.assertIs(iteration, state)
        self.assertEqual(manager.iteration, 0)
        self.assertTrue(torch.equal(state, torch.ones_like(state)))

    def test_launch_reuses_manager_across_shapes_dtypes_and_splits(self) -> None:
        group = SimpleNamespace(group_name="graph-test")
        state = torch.ones(2048, dtype=torch.int64)
        resources = SimpleNamespace(rank_buffers="buffers", signal_pads="signals")
        manager = SimpleNamespace(rank=0, world_size=2, acquire=lambda *args: (resources, "local", state))
        with ExitStack() as stack:
            stack.enter_context(patch.dict(collectives._MANAGERS, clear=True))
            stack.enter_context(patch.object(torch.xpu, "current_device", return_value=0))
            create = stack.enter_context(patch.object(collectives, "_WorkspaceManager", return_value=manager))
            stack.enter_context(patch.object(collectives, "_load_deep_symm_ops"))
            stack.enter_context(patch.object(torch.ops.deep_symm, "one_shot_all_gatherv", create=True))
            for input_tensor, splits in (
                (torch.empty((3, 13)), (3, 4)),
                (torch.empty((3, 13), dtype=torch.int32), (3, 5)),
                (torch.empty((7, 17), dtype=torch.int8), (7, 4)),
            ):
                collectives._launch("one_shot_all_gatherv", input_tensor, None, group, splits)
            create.assert_called_once_with(group, "allgatherv")
            self.assertEqual(list(collectives._MANAGERS), [("graph-test", "allgatherv", 0)])

    def test_capacity_reuse_growth_and_capture_lifetime(self) -> None:
        manager = object.__new__(collectives._WorkspaceManager)
        manager.lock = threading.Lock()
        manager.rank = 0
        manager.retired_resources = []
        workspace = SimpleNamespace(get_buffer=lambda *args, **kwargs: None)
        old = SimpleNamespace(
            capacity_bytes=64, iteration_state=torch.ones(2048, dtype=torch.int64), workspace=workspace
        )
        new = SimpleNamespace(
            capacity_bytes=128, iteration_state=torch.ones(2048, dtype=torch.int64), workspace=workspace
        )
        manager.resources = old
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.xpu, "is_current_stream_capturing", return_value=False))
            build = stack.enter_context(patch.object(manager, "_build_resources", return_value=new))
            for capacity, dtype in ((32, torch.float32), (64, torch.int8), (16, torch.float16)):
                self.assertIs(manager.acquire(capacity, dtype)[0], old)
            build.assert_not_called()
            self.assertIs(manager.acquire(65, torch.float32)[0], new)
            build.assert_called_once_with(128)
            self.assertIs(manager.retired_resources[0], old)
            with patch.object(torch.xpu, "is_current_stream_capturing", return_value=True):
                self.assertIs(manager.acquire(100, torch.int16)[0], new)
                with self.assertRaisesRegex(RuntimeError, "capacity"):
                    manager.acquire(129, torch.float32)
            build.assert_called_once()

    def test_large_group_offsets_are_cached_before_capture(self) -> None:
        manager = object.__new__(collectives._WorkspaceManager)
        manager.lock = threading.Lock()
        manager.device = torch.device("cpu")
        manager.device_offsets = {}
        sizes = tuple(range(1, 18))
        with patch.object(torch.xpu, "is_current_stream_capturing", return_value=False):
            offsets = manager.get_device_offsets(sizes, 13)
            self.assertEqual(offsets.tolist(), [sum(sizes[:peer]) * 13 for peer in range(18)])
            self.assertIsNot(offsets, manager.get_device_offsets(sizes, 17))
            with ExitStack() as stack:
                stack.enter_context(patch.object(torch.xpu, "is_current_stream_capturing", return_value=True))
                stack.enter_context(
                    patch.object(torch, "tensor", side_effect=AssertionError("metadata allocated during capture"))
                )
                self.assertIs(offsets, manager.get_device_offsets(sizes, 13))
                with self.assertRaisesRegex(RuntimeError, "metadata"):
                    manager.get_device_offsets(sizes, 19)

    def test_launch_forwards_device_iteration_to_native_ops(self) -> None:
        input_tensor = torch.empty((3, 13))
        state = torch.ones(2048, dtype=torch.int64)
        resources = SimpleNamespace(rank_buffers="buffers", signal_pads="signals")
        manager = SimpleNamespace(
            rank=0,
            world_size=2,
            acquire=lambda *args: (resources, "local", state),
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(collectives, "_load_deep_symm_ops"))
            stack.enter_context(patch.object(collectives, "_manager", return_value=manager))
            for name in (
                "one_shot_all_gather",
                "one_shot_reduce_scatter",
                "one_shot_all_gatherv",
                "one_shot_reduce_scatterv",
            ):
                sizes = (3, 4) if name.endswith("v") else None
                with patch.object(torch.ops.deep_symm, name, create=True, return_value="result") as native:
                    self.assertEqual(collectives._launch(name, input_tensor, "output", None, sizes), "result")
                self.assertIs(native.call_args.args[7], state)
                self.assertEqual(native.call_args.args[8:], (sizes, None) if sizes is not None else ())


def timed_loop(fn, warmup: int, iterations: int, queued: bool = False) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    dist.barrier()

    starts = [torch.xpu.Event(enable_timing=True) for _ in range(iterations)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(iterations)]
    if queued:
        # Submit the measurements ahead of GPU execution so Python launch gaps
        # do not inflate small-kernel latency. Discard the initial rank skew.
        torch.xpu._sleep(100_000_000)
        for _ in range(warmup):
            fn()
    for index in range(iterations):
        starts[index].record()
        fn()
        ends[index].record()
    torch.xpu.synchronize()
    dist.barrier()
    return [start.elapsed_time(end) for start, end in zip(starts, ends)]


def max_rank_average(latencies: list[float], device: torch.device) -> float:
    average = torch.tensor(sum(latencies) / len(latencies), dtype=torch.float64, device=device)
    dist.all_reduce(average, op=dist.ReduceOp.MAX)
    return average.item()


def print_result(
    name: str,
    one_shot_latencies: list[float],
    dist_latencies: list[float],
    rank: int,
    device: torch.device,
    two_shot_latencies: list[float] | None = None,
) -> None:
    one_shot_average = max_rank_average(one_shot_latencies, device)
    dist_average = max_rank_average(dist_latencies, device)
    two_shot_average = max_rank_average(two_shot_latencies, device) if two_shot_latencies is not None else None
    if rank == 0:
        two_shot_text = (
            f"  two_shot={two_shot_average:8.3f} ms  dist/two_shot={dist_average / two_shot_average:6.3f}x"
            if two_shot_average is not None
            else ""
        )
        print(
            f"{name:<15} one_shot={one_shot_average:8.3f} ms  "
            f"dist={dist_average:8.3f} ms{two_shot_text}  "
            f"dist/one_shot={dist_average / one_shot_average:6.3f}x",
            flush=True,
        )


def parse_xpu_kernel_stats(trace_path: Path) -> dict[str, dict]:
    trace = json.loads(trace_path.read_text())
    events = trace.get("traceEvents")
    if not isinstance(events, list):
        raise RuntimeError(f"{trace_path}: missing traceEvents list")

    annotations = [
        event
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") == "user_annotation"
        and PROFILE_LABEL_PATTERN.fullmatch(event.get("name", ""))
    ]
    kernels = [
        event
        for event in events
        if event.get("ph") == "X" and event.get("cat") == "kernel" and isinstance(event.get("dur"), (int, float))
    ]

    stats = {}
    for annotation in annotations:
        start = annotation["ts"]
        end = start + annotation["dur"]
        matching = [
            kernel for kernel in kernels if kernel["ts"] >= start and kernel["ts"] + kernel["dur"] <= end + 1e-3
        ]
        stats[annotation["name"]] = {
            "count": len(matching),
            "total_us": sum(kernel["dur"] for kernel in matching),
            "kernel_us": [kernel["dur"] for kernel in matching],
            "kernel_names": sorted({kernel["name"] for kernel in matching}),
        }
    return stats


def short_kernel_names(kernel_names: list[str]) -> str:
    names = []
    for name in kernel_names:
        if "OneShotPushKernel" in name:
            short_name = "OneShotPushKernel"
        elif "TwoShotAllReduceKernel" in name:
            short_name = "TwoShotAllReduceKernel"
        else:
            short_name = name.split("<", 1)[0].split("::")[-1]
        if short_name not in names:
            names.append(short_name)
    return ",".join(names) if names else "-"


def load_all_rank_stats(profile_dir: Path, world_size: int, timeout_s: float = 120.0) -> list[dict[str, dict]]:
    # Read every rank's trace from disk: collectives issued after the profiler
    # stops hang while PTI is still attached.
    deadline = time.monotonic() + timeout_s
    all_stats = []
    for peer in range(world_size):
        trace_path = profile_dir / f"pti_collectives_rank{peer}.json"
        while True:
            try:
                all_stats.append(parse_xpu_kernel_stats(trace_path))
                break
            except (OSError, ValueError, RuntimeError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
    return all_stats


def print_xpu_kernel_comparison(
    all_stats: list[dict[str, dict]],
    args: argparse.Namespace,
    rank: int,
) -> None:
    if rank != 0:
        return
    stats = all_stats[0]
    rows = []
    for size_kb in args.sizes_kb:
        for collective in ("all_reduce", "all_gather", "reduce_scatter"):
            row = {"size": f"{size_kb} KiB", "collective": collective}
            implementations = ("one_shot", "two_shot", "dist") if collective == "all_reduce" else ("one_shot", "dist")
            for implementation in implementations:
                label = f"{implementation}.{collective}.{size_kb}KiB"
                if implementation == "one_shot" and args.profile_impl == "dist":
                    continue
                if implementation == "one_shot" and args.profile_impl == "two-shot":
                    continue
                if implementation == "two_shot" and args.profile_impl not in ("two-shot", "all"):
                    continue
                if implementation == "dist" and args.profile_impl == "one-shot":
                    continue
                if implementation == "dist" and args.profile_impl == "two-shot":
                    continue
                if label not in stats or stats[label]["count"] == 0:
                    raise RuntimeError(f"PTI trace contains no XPU kernels for {label}")
                if stats[label]["count"] % args.profile_iterations != 0:
                    raise RuntimeError(
                        f"{label}: {stats[label]['count']} kernels cannot be evenly "
                        f"split across {args.profile_iterations} profile iterations"
                    )
                kernels_per_iteration = stats[label]["count"] // args.profile_iterations
                iteration_min_us = [
                    min(
                        sum(
                            rank_stats[label]["kernel_us"][
                                iteration * kernels_per_iteration : (iteration + 1) * kernels_per_iteration
                            ]
                        )
                        for rank_stats in all_stats
                    )
                    for iteration in range(args.profile_iterations)
                ]
                row[f"{implementation}_us"] = sum(iteration_min_us) / len(iteration_min_us)
                row[f"{implementation}_count"] = kernels_per_iteration
                row[f"{implementation}_kernels"] = short_kernel_names(stats[label]["kernel_names"])
            rows.append(row)

    def fmt_us(value: float | None) -> str:
        return f"{value:.3f}" if value is not None else "-"

    def fmt_ratio(numerator: float | None, denominator: float | None) -> str:
        return f"{numerator / denominator:.3f}x" if numerator is not None and denominator is not None else "-"

    print("\nPTI XPU kernel comparison (mean of per-iteration minimum rank)", flush=True)
    for collective in ("all_reduce", "all_gather", "reduce_scatter"):
        collective_rows = [row for row in rows if row["collective"] == collective]
        with_two_shot = collective == "all_reduce" and args.profile_impl in ("two-shot", "all")
        if with_two_shot:
            headers = [
                "Size",
                "One-shot kernel",
                "One-shot us",
                "Two-shot kernel",
                "Two-shot us",
                "Dist kernel",
                "Dist us",
                "Dist/one-shot",
                "Dist/two-shot",
                "Kernels/iter",
            ]
        else:
            headers = [
                "Size",
                "One-shot kernel",
                "One-shot us",
                "Dist kernel",
                "Dist us",
                "Dist/one-shot",
                "Kernels/iter",
            ]
        table = []
        for row in collective_rows:
            one_shot_us = row.get("one_shot_us")
            two_shot_us = row.get("two_shot_us")
            dist_us = row.get("dist_us")
            if with_two_shot:
                counts = (
                    f"{row.get('one_shot_count', 0):.0f}/{row.get('two_shot_count', 0):.0f}/"
                    f"{row.get('dist_count', 0):.0f}"
                )
                table.append(
                    [
                        row["size"],
                        row.get("one_shot_kernels", "-"),
                        fmt_us(one_shot_us),
                        row.get("two_shot_kernels", "-"),
                        fmt_us(two_shot_us),
                        row.get("dist_kernels", "-"),
                        fmt_us(dist_us),
                        fmt_ratio(dist_us, one_shot_us),
                        fmt_ratio(dist_us, two_shot_us),
                        counts,
                    ]
                )
            else:
                counts = f"{row.get('one_shot_count', 0):.0f}/{row.get('dist_count', 0):.0f}"
                table.append(
                    [
                        row["size"],
                        row.get("one_shot_kernels", "-"),
                        fmt_us(one_shot_us),
                        row.get("dist_kernels", "-"),
                        fmt_us(dist_us),
                        fmt_ratio(dist_us, one_shot_us),
                        counts,
                    ]
                )
        print_table(collective, headers, table)


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows)]
    separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def format_row(cells: list[str]) -> str:
        return "| " + " | ".join(str(cell).ljust(width) for cell, width in zip(cells, widths)) + " |"

    print(f"\n{title}", flush=True)
    print(separator, flush=True)
    print(format_row(headers), flush=True)
    print(separator, flush=True)
    for row in rows:
        print(format_row(row), flush=True)
    print(separator, flush=True)


def benchmark(rank: int, world_size: int, device: torch.device, args: argparse.Namespace) -> None:
    dtype = DTYPES[args.dtype]
    element_size = torch.empty((), dtype=dtype).element_size()
    for size_kb in args.sizes_kb:
        numel = size_kb * 1024 // element_size
        alignment = world_size * (16 // element_size)
        numel = max(numel // alignment * alignment, alignment)
        chunk = numel // world_size
        torch.manual_seed(3000 + rank + size_kb)

        all_reduce_input = torch.randn(numel, dtype=dtype, device=device)
        all_reduce_output = torch.empty_like(all_reduce_input)
        two_shot_all_reduce_output = torch.empty_like(all_reduce_input)
        dist_all_reduce_output = all_reduce_input.clone()
        one_shot_all_reduce(all_reduce_input, out=all_reduce_output)
        two_shot_all_reduce(all_reduce_input, out=two_shot_all_reduce_output)

        gather_input = torch.randn(chunk, dtype=dtype, device=device)
        gather_output = torch.empty(numel, dtype=dtype, device=device)
        dist_gather_output = torch.empty_like(gather_output)
        all_gather_into_tensor(gather_input, out=gather_output)

        reduce_scatter_input = torch.randn(numel, dtype=dtype, device=device)
        reduce_scatter_output = torch.empty(chunk, dtype=dtype, device=device)
        dist_reduce_scatter_output = torch.empty_like(reduce_scatter_output)
        reduce_scatter_tensor(reduce_scatter_input, out=reduce_scatter_output)
        torch.xpu.synchronize()
        dist.barrier()

        if rank == 0:
            print(f"\nsize={size_kb} KiB dtype={dtype} world_size={world_size}", flush=True)

        one_shot_all_reduce_fn = partial(one_shot_all_reduce, all_reduce_input, out=all_reduce_output)
        two_shot_all_reduce_fn = partial(
            two_shot_all_reduce,
            all_reduce_input,
            out=two_shot_all_reduce_output,
        )
        dist_all_reduce_fn = partial(dist.all_reduce, dist_all_reduce_output)
        print_result(
            "all_reduce",
            timed_loop(one_shot_all_reduce_fn, args.warmup, args.iterations),
            timed_loop(dist_all_reduce_fn, args.warmup, args.iterations),
            rank,
            device,
            timed_loop(two_shot_all_reduce_fn, args.warmup, args.iterations),
        )

        all_gather_into_tensor_fn = partial(all_gather_into_tensor, gather_input, out=gather_output)
        dist_all_gather_fn = partial(dist.all_gather_into_tensor, dist_gather_output, gather_input)
        print_result(
            "all_gather",
            timed_loop(all_gather_into_tensor_fn, args.warmup, args.iterations),
            timed_loop(dist_all_gather_fn, args.warmup, args.iterations),
            rank,
            device,
        )

        reduce_scatter_tensor_fn = partial(
            reduce_scatter_tensor,
            reduce_scatter_input,
            out=reduce_scatter_output,
        )
        dist_reduce_scatter_fn = partial(
            dist.reduce_scatter_tensor,
            dist_reduce_scatter_output,
            reduce_scatter_input,
        )
        print_result(
            "reduce_scatter",
            timed_loop(reduce_scatter_tensor_fn, args.warmup, args.iterations),
            timed_loop(dist_reduce_scatter_fn, args.warmup, args.iterations),
            rank,
            device,
        )


def profile_benchmark(
    rank: int,
    world_size: int,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    dtype = DTYPES[args.dtype]
    element_size = torch.empty((), dtype=dtype).element_size()
    args.profile_dir.mkdir(parents=True, exist_ok=True)
    trace_path = args.profile_dir / f"pti_collectives_rank{rank}.json"

    dist.barrier()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.XPU,
        ],
        record_shapes=True,
    ) as profiler:
        for size_kb in args.sizes_kb:
            numel = size_kb * 1024 // element_size
            alignment = world_size * (16 // element_size)
            numel = max(numel // alignment * alignment, alignment)
            chunk = numel // world_size
            torch.manual_seed(4000 + rank + size_kb)

            all_reduce_input = torch.randn(numel, dtype=dtype, device=device)
            all_reduce_output = torch.empty_like(all_reduce_input)
            two_shot_all_reduce_output = torch.empty_like(all_reduce_input)
            dist_all_reduce_output = all_reduce_input.clone()
            gather_input = torch.randn(chunk, dtype=dtype, device=device)
            gather_output = torch.empty(numel, dtype=dtype, device=device)
            dist_gather_output = torch.empty_like(gather_output)
            reduce_scatter_input = torch.randn(numel, dtype=dtype, device=device)
            reduce_scatter_output = torch.empty(chunk, dtype=dtype, device=device)
            dist_reduce_scatter_output = torch.empty_like(reduce_scatter_output)

            profile_functions = {
                "all_reduce": (
                    partial(one_shot_all_reduce, all_reduce_input, out=all_reduce_output),
                    partial(dist.all_reduce, dist_all_reduce_output),
                ),
                "all_gather": (
                    partial(all_gather_into_tensor, gather_input, out=gather_output),
                    partial(dist.all_gather_into_tensor, dist_gather_output, gather_input),
                ),
                "reduce_scatter": (
                    partial(reduce_scatter_tensor, reduce_scatter_input, out=reduce_scatter_output),
                    partial(
                        dist.reduce_scatter_tensor,
                        dist_reduce_scatter_output,
                        reduce_scatter_input,
                    ),
                ),
            }
            for collective, (one_shot_fn, dist_fn) in profile_functions.items():
                if args.profile_impl in ("one-shot", "both"):
                    for _ in range(args.profile_warmup):
                        one_shot_fn()
                    torch.xpu.synchronize()
                    with torch.profiler.record_function(f"one_shot.{collective}.{size_kb}KiB"):
                        for _ in range(args.profile_iterations):
                            one_shot_fn()
                        torch.xpu.synchronize()
                if args.profile_impl == "all":
                    for _ in range(args.profile_warmup):
                        one_shot_fn()
                    torch.xpu.synchronize()
                    with torch.profiler.record_function(f"one_shot.{collective}.{size_kb}KiB"):
                        for _ in range(args.profile_iterations):
                            one_shot_fn()
                        torch.xpu.synchronize()
                if collective == "all_reduce" and args.profile_impl in (
                    "two-shot",
                    "all",
                ):
                    two_shot_fn = partial(
                        two_shot_all_reduce,
                        all_reduce_input,
                        out=two_shot_all_reduce_output,
                    )
                    for _ in range(args.profile_warmup):
                        two_shot_fn()
                    torch.xpu.synchronize()
                    with torch.profiler.record_function(f"two_shot.{collective}.{size_kb}KiB"):
                        for _ in range(args.profile_iterations):
                            two_shot_fn()
                        torch.xpu.synchronize()
                if args.profile_impl in ("dist", "both", "all"):
                    for _ in range(args.profile_warmup):
                        dist_fn()
                    torch.xpu.synchronize()
                    with torch.profiler.record_function(f"dist.{collective}.{size_kb}KiB"):
                        for _ in range(args.profile_iterations):
                            dist_fn()
                        torch.xpu.synchronize()

    dist.barrier()
    profiler.export_chrome_trace(str(trace_path))
    print(f"[PTI rank {rank}] exported {trace_path}", flush=True)
    if rank == 0:
        print_xpu_kernel_comparison(load_all_rank_stats(args.profile_dir, world_size), args, rank)


def main() -> None:
    args = parse_args()
    rank, world_size, device = init_distributed(args.master_port)
    if not args.skip_correctness:
        test_correctness(rank, world_size, device)
        test_variable_correctness(rank, world_size, device)
        test_gather_scatter_sync_transitions(rank, world_size, device)
        test_ping_pong_reuse(rank, world_size, device)
        test_gather_scatter_graph(rank, world_size, device)
    benchmark(rank, world_size, device, args)
    if args.pti_profile:
        profile_benchmark(rank, world_size, device, args)
    torch.xpu.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
