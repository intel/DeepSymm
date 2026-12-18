# SPDX-License-Identifier: Apache-2.0
"""DeepSymm async-TP A/B at GLM-5.3-Flash's KDA projection shapes (TP4, bf16), one process per rank.

vLLM (fused_comm/deep_symm.py) calls fused_all_gather_matmul(x_shard, weight.t(), gather_dim=0) for the KDA
in_proj and fused_matmul_reduce_scatter(x, weight.t(), "sum", 0) for its o_proj. The env knobs it reads are read
per call, so every variant runs in the same process, alternating, after a common warm-up:
  python   ASYNC_TP_IMPL=python (DeepSymm default)        native   ASYNC_TP_IMPL=native (deep_symm._C op)
  mgm<N>   ASYNC_TP_MIN_GEMM_M=N (default 512)            upi_push/upi_pull  ASYNC_TP_RING_AG/RS=1 + ring mode
  plain    _plain_* (all_gather + mm / mm + reduce_scatter through oneCCL: the no-async-TP reference)
Timing: per call, a group barrier then device events; per variant the median over iterations of the slowest rank.
Run: gpu_run.sh <4 BDFs> mpirun -n 4 python scripts/asynctp_probe.py [--S 16384] [--iters 20] [--rounds 3]
"""

import argparse
import os
import statistics

import torch
import torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--S", type=int, nargs="+", default=[16384, 8192])
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--variants", default="plain,python,native,mgm1024,mgm2048,mgm4096,upi_push,upi_pull")
a = ap.parse_args()

for k, names in (
    ("RANK", ("OMPI_COMM_WORLD_RANK", "PMI_RANK")),
    ("WORLD_SIZE", ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE")),
    ("LOCAL_RANK", ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID")),
):
    os.environ.setdefault(k, next((os.environ[n] for n in names if n in os.environ), "0"))
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29657")
lr = int(os.environ["LOCAL_RANK"])
torch.xpu.set_device(lr)
dist.init_process_group(backend="xccl", device_id=torch.device(f"xpu:{lr}"))
rank, world = dist.get_rank(), dist.get_world_size()
group = dist.group.WORLD
gname = group.group_name

from deep_symm import async_tp  # noqa: E402

KNOBS = (
    "ASYNC_TP_IMPL",
    "ASYNC_TP_MIN_GEMM_M",
    "ASYNC_TP_RING_AG",
    "ASYNC_TP_RING_RS",
    "ASYNC_TP_RING_MODE",
)
BASE = {k: os.environ.get(k) for k in KNOBS}
VAR = {
    "plain": {},
    "python": {"ASYNC_TP_IMPL": "python"},
    "native": {"ASYNC_TP_IMPL": "native"},
    "upi_push": {"ASYNC_TP_RING_AG": "1", "ASYNC_TP_RING_RS": "1", "ASYNC_TP_RING_MODE": "push"},
    "upi_pull": {"ASYNC_TP_RING_AG": "1", "ASYNC_TP_RING_RS": "1", "ASYNC_TP_RING_MODE": "pull"},
}
for n in (1024, 2048, 4096):
    VAR[f"mgm{n}"] = {"ASYNC_TP_MIN_GEMM_M": str(n)}


def set_env(v):
    for k in KNOBS:
        os.environ.pop(k, None)
        if BASE[k] is not None:
            os.environ[k] = BASE[k]
    os.environ.update(VAR[v])


def make_calls(S):
    g = torch.Generator(device="xpu").manual_seed(1234 + rank)
    x_shard = torch.randn(S // world, 4096, device="xpu", dtype=torch.bfloat16, generator=g) * 0.1
    w_in = torch.randn(6416, 4096, device="xpu", dtype=torch.bfloat16, generator=g) * 0.02
    x_rs = torch.randn(S, 2048, device="xpu", dtype=torch.bfloat16, generator=g) * 0.1
    w_o = torch.randn(4096, 2048, device="xpu", dtype=torch.bfloat16, generator=g) * 0.02
    calls = {
        "ag_gemm": (
            lambda v: async_tp._plain_all_gather_matmul(x_shard, w_in.t(), 0, gname)
            if v == "plain"
            else async_tp.fused_all_gather_matmul(x_shard, w_in.t(), gather_dim=0, group_name=gname)
        ),
        "gemm_rs": (
            lambda v: async_tp._plain_matmul_reduce_scatter(x_rs, w_o.t(), "sum", 0, gname)
            if v == "plain"
            else async_tp.fused_matmul_reduce_scatter(x_rs, w_o.t(), "sum", 0, gname)
        ),
    }
    return calls


def time_call(fn, v, iters):
    ev = [(torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)) for _ in range(iters)]
    for b, e in ev:
        dist.barrier(group=group)
        torch.xpu.synchronize()
        b.record()
        fn(v)
        e.record()
    torch.xpu.synchronize()
    t = torch.tensor([b.elapsed_time(e) * 1000 for b, e in ev], device="xpu")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.cpu().tolist()


variants = a.variants.split(",")
for S in a.S:
    calls = make_calls(S)
    ok, ref = {}, {}
    for name, fn in calls.items():
        set_env("plain")
        ref[name] = fn("plain").float()
        for v in variants:
            set_env(v)
            try:
                out = fn(v)
                torch.xpu.synchronize()
                err = ((out.float() - ref[name]).abs().max() / ref[name].abs().max()).item()
                ok[(name, v)] = err
                for _ in range(3):
                    fn(v)
            except Exception as ex:  # noqa: BLE001
                ok[(name, v)] = None
                if rank == 0:
                    print(f"[asynctp] S={S} {name} {v}: unavailable ({type(ex).__name__}: {str(ex)[:120]})", flush=True)
    res = {k: [] for k in ok if ok[k] is not None}
    for _ in range(a.rounds):
        for name, v in res:
            set_env(v)
            res[(name, v)] += time_call(calls[name], v, a.iters)
    if rank == 0:
        for name in calls:
            base = statistics.median(res[(name, "plain")]) if (name, "plain") in res else None
            for v in variants:
                if (name, v) not in res:
                    continue
                med = statistics.median(res[(name, v)])
                print(
                    f"[asynctp] S={S} {name:8s} {v:9s} median {med:8.1f} us  p10 {sorted(res[(name, v)])[len(res[(name, v)]) // 10]:8.1f}"
                    f"  vs plain {base / med if base else 0:5.2f}x  max_rel_err {ok[(name, v)]:.2e}",
                    flush=True,
                )
dist.destroy_process_group()
