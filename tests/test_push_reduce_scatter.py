import argparse

import _bootstrap  # noqa: F401
import torch
import torch.distributed as dist
from distributed_utils import init_distributed

from deep_symm.collectives import push_reduce_scatter  # usort: skip

parser = argparse.ArgumentParser(description="test_push_reduce_scatter")
parser.add_argument("M", type=int, nargs="?", default=3400, help="rows (total, before scatter)")
parser.add_argument("N", type=int, nargs="?", default=5120, help="cols")
args = parser.parse_args()

rank, world_size, _ = init_distributed("29824")

torch.manual_seed(42 + rank)


def check_correctness(x: torch.Tensor) -> None:
    shape = (x.shape[0] // world_size, *x.shape[1:])
    inputs = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(inputs, x)
    contributions = [peer_input.view(world_size, *shape)[rank] for peer_input in inputs]
    ref = torch.stack(contributions).float().sum(dim=0).to(x.dtype)
    out = torch.empty_like(ref)
    # Each of the world_size - 1 adds rounds the partial sum to x.dtype, so allow that many eps.
    atol, rtol = (1e-6, 1e-5) if x.dtype == torch.float32 else (torch.finfo(x.dtype).eps * world_size,) * 2
    for iteration in range(3):
        result = push_reduce_scatter(x, out=out if iteration % 2 else None)
        torch.testing.assert_close(result, ref, atol=atol, rtol=rtol)


benchmark_input = torch.randn(args.M, args.N, device="xpu", dtype=torch.bfloat16)
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    x = benchmark_input if dtype == torch.bfloat16 else torch.randn(args.M, args.N, device="xpu", dtype=dtype)
    check_correctness(x)
    check_correctness(torch.randn(world_size * 3, 17, device="xpu", dtype=dtype))
    if rank == 0:
        print(f"Correctness {dtype}: default shape, odd shape, repeated calls PASS", flush=True)

Loop = 20
x = benchmark_input
for _ in range(5):
    push_reduce_scatter(x)
torch.xpu.synchronize()
b, e = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
b.record()
for _ in range(Loop):
    push_reduce_scatter(x)
e.record()
torch.xpu.synchronize()
if rank == 0:
    print(f"M={args.M} N={args.N}: push_reduce_scatter {b.elapsed_time(e) / Loop:.3f} ms, PASS", flush=True)
dist.destroy_process_group()
