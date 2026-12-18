"""Repro: DeepSymm cross-UPI fused GEMM+ReduceScatter gives wrong results in ring
push mode on 8 ranks (BF16 / MXFP8 / MXFP4). Pull mode is correct.

  torchrun --standalone --nproc_per_node=8 repro_push_rs.py
"""

import os

import torch
import torch.distributed as dist

from deep_symm import async_tp
from deep_symm.async_tp import ScalingType

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.xpu.set_device(int(os.environ["LOCAL_RANK"]))
dev = torch.device("xpu", torch.xpu.current_device())
dist.init_process_group("xccl", device_id=dev)
gn = dist.group.WORLD.group_name
torch.manual_seed(rank)

M, K, N = 4096, 1024, 4096  # Qwen3-235B o_proj on TP8, one 4096-token step
MX = ScalingType.BlockWise1x32


def e8m0(*s):
    return torch.randint(122, 131, s, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)


def make(dtype):
    if dtype == "bf16":
        A, B = torch.randn(M, K, device=dev).bfloat16(), (torch.randn(N, K, device=dev) * 0.03).bfloat16().t()
        local = A @ B
        return local, lambda: async_tp.fused_matmul_reduce_scatter(A, B, "sum", 0, gn)
    if dtype == "mxfp8":
        A = torch.randn(M, K, device=dev).to(torch.float8_e4m3fn)
        B = torch.randn(N, K, device=dev).to(torch.float8_e4m3fn).t()
    else:  # mxfp4
        A = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
        B = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2).t()
    sa, sb = e8m0(M, K // 32), e8m0(N, K // 32)
    local = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    torch.ops.aten._scaled_mm_v2.out(A, B, [sa], [3], [], [sb], [3], [], None, torch.bfloat16, [], False, out=local)
    return local, lambda: async_tp.fused_scaled_matmul_v2_reduce_scatter(
        A, B, sa, sb, MX, MX, "sum", 0, 0, gn, [M, N], None, None, torch.bfloat16, False
    )


for mode in ("push", "pull"):
    os.environ["ASYNC_TP_RING_MODE"] = mode
    for dtype in ("bf16", "mxfp8", "mxfp4"):
        errs = []
        for _ in range(3):
            local, fused = make(dtype)
            ref = torch.empty(M // world, N, dtype=torch.float32, device=dev)
            dist.reduce_scatter_tensor(ref, local.float())  # reference: XCCL reduce_scatter
            out = fused()
            torch.xpu.synchronize()
            e = torch.tensor([((out.float() - ref).norm() / ref.norm()).item()], device=dev)
            dist.all_reduce(e, op=dist.ReduceOp.MAX)
            errs.append(e.item())
        if rank == 0:
            print(
                f"{mode:4s} {dtype:5s} max rel err over ranks: {[f'{x:.1e}' for x in errs]}"
                f"  {'FAIL' if max(errs) > 2e-2 else 'ok'}",
                flush=True,
            )
dist.destroy_process_group()
