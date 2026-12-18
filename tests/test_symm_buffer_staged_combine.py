"""Accuracy of the staged SymmBuffer.unpermute_reducescatter_fusion (FUSION_RING_COMBINE=0).

The staged combine pulls the peers' partials with copy-engine D2D copies; with
``return_recv_hook`` the caller's work runs under the pulls. Compares against the manual weighted unpermute +
reduce_scatter reference of test_symm_buffer_acc.py, at a token count below and above the split-first
threshold (1024 rows per rank), checks that ``return_recv_hook`` combines with work queued before their hook
match a plain combine bit for bit, and runs combines back to back (workspace reuse across calls).

    torchrun --standalone --nproc-per-node=4 tests/test_symm_buffer_staged_combine.py
    mpirun -n 4 python tests/test_symm_buffer_staged_combine.py
"""

import math
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
for p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["FUSION_RING_COMBINE"] = "0"

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from deep_symm.moe_tp import SymmBuffer  # noqa: E402  # usort: skip
from test_symm_buffer_acc import (  # noqa: E402  # usort: skip
    COMBINE_ATOL_BASE,
    COMBINE_ATOL_BASE_WS,
    COMBINE_RTOL,
    init_dist,
    reference_combine,
)

HIDDEN = 4096
NUM_TOPK = 8
NUM_EXPERTS = 64
NUM_ITERATIONS = 10
TOKENS_PER_RANK = (256, 2048)


def main() -> None:
    rank, world_size, group, device = init_dist(port=29627)
    atol = COMBINE_ATOL_BASE * math.sqrt(world_size / COMBINE_ATOL_BASE_WS)
    sbuf = SymmBuffer(
        group=group,
        num_max_tokens_per_rank=max(TOKENS_PER_RANK),
        hidden=HIDDEN,
        num_topk=NUM_TOPK,
    )
    assert not sbuf._fusion_ring_combine
    fails = 0
    for tpr in TOKENS_PER_RANK:
        t_total = tpr * world_size
        for it in range(NUM_ITERATIONS):
            torch.manual_seed(it * 31 + tpr)
            topk_idx = torch.randint(0, NUM_EXPERTS, (t_total, NUM_TOPK), device=device, dtype=torch.int32)
            topk_w = torch.rand(t_total, NUM_TOPK, device=device, dtype=torch.float32)
            topk_w /= topk_w.sum(dim=1, keepdim=True)
            s, e = rank * tpr, (rank + 1) * tpr
            torch.manual_seed(it * 1000 + rank)
            hidden = torch.randn(tpr, HIDDEN, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            remap = torch.zeros(t_total * NUM_TOPK, HIDDEN, device=device, dtype=torch.float8_e4m3fn)
            _, handle = sbuf.allgather_local_permute_fusion(
                hidden_shard=hidden,
                topk_idx=topk_idx[s:e].contiguous(),
                topk_weights=topk_w[s:e].contiguous(),
                num_experts=NUM_EXPERTS,
                remap_hidden_states=remap,
            )
            torch.manual_seed(it * 2000 + rank)
            expert_output = torch.randn(t_total * NUM_TOPK, HIDDEN, device=device, dtype=torch.bfloat16)
            a = torch.randn(512, 512, device=device, dtype=torch.bfloat16)
            mids = []

            # Three combines back to back reuse the workspace slots.
            outs = []
            returned_out = True
            for split_first in (1, 4):
                out = torch.empty(tpr, HIDDEN, device=device, dtype=torch.bfloat16)
                ret, hook = sbuf.unpermute_reducescatter_fusion(
                    expert_output, handle, out, split_first=split_first, return_recv_hook=True
                )
                mids.append(a @ a)
                hook()
                returned_out &= ret is out
                outs.append(out)
            out = torch.empty(tpr, HIDDEN, device=device, dtype=torch.bfloat16)
            returned_out &= sbuf.unpermute_reducescatter_fusion(expert_output, handle, out) is out
            outs.append(out)
            torch.xpu.synchronize()
            ref = reference_combine(
                expert_output, handle.abs_scatter_idx, handle.global_topk_weights, world_size, group, device
            )
            torch.xpu.synchronize()
            ok = (
                all(torch.equal(m, a @ a) for m in mids)
                and returned_out
                and torch.equal(outs[0], outs[1])
                and torch.equal(outs[0], outs[2])
                and torch.allclose(outs[0].float(), ref.float(), rtol=COMBINE_RTOL, atol=atol)
            )
            if not ok:
                fails += 1
                diff = (outs[0].float() - ref.float()).abs()
                print(
                    f"[rank={rank}] FAIL tpr={tpr} it={it} "
                    f"split_same={torch.equal(outs[0], outs[1])} max_abs_diff={diff.max().item():.5f}",
                    flush=True,
                )
    total = torch.tensor([fails], device=device)
    dist.all_reduce(total, group=group)
    if rank == 0:
        print(f"RESULT: {'PASS' if total.item() == 0 else 'FAIL'} ({int(total.item())} failing iterations)", flush=True)
    dist.destroy_process_group()
    sys.exit(0 if total.item() == 0 else 1)


if __name__ == "__main__":
    main()
