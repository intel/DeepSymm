"""Run with torchrun --standalone --nproc-per-node=N, for N >= 2."""

import argparse
import importlib
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_symm import _C
from deep_symm.ring_attn import attn_mxfp4
from deep_symm.ring_attn.mxfp4 import _attn_mxfp4_round
from deep_symm.ring_attn.mxfp8 import _sage_v2_round
from deep_symm.ring_attn.quantization import quantize_mxfp4, quantize_mxfp8

ring = importlib.import_module("deep_symm.ring_attn.ring_attn")

_SCORE_MODES = tuple(
    m.strip() for m in os.getenv("DEEPSYMM_SAGE_V3_TEST_SCORE_MODES", "fp32,bf16").split(",") if m.strip()
)


def expect_bad_token(token):
    try:
        ring.ring_attn_ipc_p2p_copy_wait(token)
    except RuntimeError:
        return
    raise AssertionError(f"invalid/retired token unexpectedly accepted: {token}")


def pattern(rank, iteration, payload_index):
    # Exactly representable in BF16, uint8 and float32.
    return (rank * 17 + iteration * 7 + payload_index * 3) % 127


def test_payload_relay(device, rank, world, iterations):
    payloads = (
        torch.empty((1, 32, 2, 64), dtype=torch.bfloat16, device=device),
        torch.empty((1, 32, 2, 96), dtype=torch.bfloat16, device=device),
        torch.empty((4096,), dtype=torch.uint8, device=device),
        torch.empty((129,), dtype=torch.float32, device=device),
    )
    cache = ring._get_payload_cache(dist.group.WORLD, payloads, ("l0-pull-transport-test",), True)

    for iteration in range(iterations):
        for index, payload in enumerate(payloads):
            payload.fill_(pattern(rank, iteration, index))
        snapshots = []
        base = cache.begin_pass(payloads)
        failed = True
        try:
            for step in range(world):
                source_slot = cache.source_slot(base, step)
                source = cache.slot_payloads(source_slot)
                pending = []
                ticket = None
                control_slot = None

                if (iteration + rank + step) % 13 == 0:
                    time.sleep(0.001)

                if step < world - 1:
                    ticket = base + step + 1
                    control_slot = ring._slot_of_ticket(ticket, cache.num_buffers)
                    if cache.ce_write:
                        cache.acquire_local_slot(control_slot)
                        cache.control.publish_free(cache.rank, control_slot, ticket)
                        cache.control.wait_free(cache.next_rank, control_slot, ticket)
                        pending = cache.push_payloads(source_slot, source, control_slot)
                    else:
                        cache.publish_source(source_slot, ticket)
                        cache.acquire_local_slot(control_slot)
                        cache.control.wait_ready(cache.prev_rank, control_slot, ticket)
                        pending = cache.pull_payloads(source_slot, control_slot)

                    assert len(pending) == 1, "each ring hop must use one coalesced CE transfer"

                try:
                    # Asynchronous local consumers; slot reuse must wait for
                    # these clones AND the next rank's CE read.
                    snapshots.append(tuple(t.clone() for t in source))
                finally:
                    cache.record_local_consumer(source_slot)
                    cache.wait(pending)
                    if ticket is not None:
                        if cache.ce_write:
                            cache.control.publish_ready(cache.next_rank, control_slot, ticket)
                            cache.control.wait_ready(cache.rank, control_slot, ticket)
                        else:
                            cache.control.publish_free(cache.prev_rank, control_slot, ticket)
                if pending and iteration == 0:
                    expect_bad_token(pending[0])
            failed = False
        finally:
            cache.end_pass(failed)

        torch.xpu.synchronize(device)
        for step, received in enumerate(snapshots):
            source_rank = (rank - step) % world
            for index, tensor in enumerate(received):
                expected = torch.full_like(tensor, pattern(source_rank, iteration, index))
                assert torch.equal(tensor, expected), (rank, iteration, step, index, source_rank)


def test_bf16_attention(device, rank, world):
    # Small global sequence keeps the SDPA reference inexpensive.
    local_length, heads, dimension = 64, 2, 128
    shape = (1, local_length * world, heads, dimension)
    for iteration in range(3):
        torch.manual_seed(9100 + iteration)
        q_full = torch.randn(shape, dtype=torch.bfloat16)
        k_full = torch.randn(shape, dtype=torch.bfloat16)
        v_full = torch.randn(shape, dtype=torch.bfloat16)
        start = rank * local_length
        end = start + local_length
        q = q_full[:, start:end].to(device).contiguous()
        k = k_full[:, start:end].to(device).contiguous()
        v = v_full[:, start:end].to(device).contiguous()

        out, _ = ring.ring_attn_ipc_forward(
            dist.group.WORLD,
            q,
            k,
            v,
            precision="bf16",
            return_softmax_lse=True,
        )
        reference = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k_full.to(device).transpose(1, 2),
            v_full.to(device).transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)
        torch.testing.assert_close(out.float(), reference.float(), atol=5e-3, rtol=5e-3)


def test_fp8_fused_merge(device):
    shape = (1, 64, 2, 128)
    torch.manual_seed(9150)
    q = torch.randn(shape, dtype=torch.bfloat16, device=device)
    k0 = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v0 = torch.randn(shape, dtype=torch.bfloat16, device=device)
    k1 = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v1 = torch.randn(shape, dtype=torch.bfloat16, device=device)

    q0, k0, v0, sq0, sk0, sv0 = _C.attn_fp8_prepare(q, k0, v0)
    q1, k1, v1, sq1, sk1, sv1 = _C.attn_fp8_prepare(q, k1, v1)
    out0, lse0 = ring.ring_attn_fp8_round(q0, k0, v0, sq0, sk0, sv0)
    out1, lse1 = ring.ring_attn_fp8_round(q1, k1, v1, sq1, sk1, sv1)

    merged_out = out0.clone()
    merged_lse = lse0.clone()
    ring.ring_attn_fp8_round(q1, k1, v1, sq1, sk1, sv1, out=merged_out, lse=merged_lse)

    maximum = torch.maximum(lse0, lse1)
    weight0 = torch.exp2(lse0 - maximum)
    weight1 = torch.exp2(lse1 - maximum)
    denominator = weight0 + weight1
    reference_out = (
        weight0.unsqueeze(-1) * out0.float() + weight1.unsqueeze(-1) * out1.float()
    ) / denominator.unsqueeze(-1)
    reference_lse = maximum + torch.log2(denominator)

    torch.testing.assert_close(merged_out.float(), reference_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(merged_lse, reference_lse, atol=2e-4, rtol=2e-4)


def test_pure_constant_large_scores_keep_probability_mass(device, sign):
    seq = 64
    q = torch.full((1, 1, seq, 128), 8.0, dtype=torch.bfloat16, device=device)
    k = torch.full((1, 1, seq, 128), 8.0 * sign, dtype=torch.bfloat16, device=device)
    v = torch.full((1, 1, seq, 128), 1.0, dtype=torch.bfloat16, device=device)
    out, lse = attn_mxfp4(q, k, v, return_lse=True)
    torch.xpu.synchronize(device)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert torch.allclose(out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2)
    lse_ref = math.log2(seq) + sign * 128 * 64.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.1)


def test_prepared_mx_valid_kv_lens(
    device, rank, world, precisions=("fp8_mixed", "fp8_mixed_hmt", "mxfp4", "mxfp4_hmt", "mxfp8")
):
    local_length, heads, dimension = 64, 2, 128
    shape = (1, local_length, heads, dimension)

    for precision in precisions:
        for valid_kv_lens in (
            [local_length] * (world - 1) + [37],
            [local_length] + [0] * (world - 1),
        ):
            torch.manual_seed(9200 + rank)
            q = torch.randn(shape, dtype=torch.bfloat16, device=device)
            k = torch.randn(shape, dtype=torch.bfloat16, device=device)
            v = torch.randn(shape, dtype=torch.bfloat16, device=device)

            baseline = ring.ring_attn_ipc_forward(
                dist.group.WORLD,
                q,
                k,
                v,
                precision=precision,
                valid_kv_lens=valid_kv_lens,
                return_softmax_lse=False,
            )

            valid_length = valid_kv_lens[rank]
            if valid_length < local_length:
                k[:, valid_length:].fill_(1000)
                v[:, valid_length:].fill_(-1000)

            perturbed = ring.ring_attn_ipc_forward(
                dist.group.WORLD,
                q,
                k,
                v,
                precision=precision,
                valid_kv_lens=valid_kv_lens,
                return_softmax_lse=False,
            )
            torch.testing.assert_close(
                perturbed,
                baseline,
                atol=torch.finfo(torch.bfloat16).eps * 2,
                rtol=0,
                msg=lambda msg, precision=precision, valid_kv_lens=valid_kv_lens: (
                    f"{precision=} {valid_kv_lens=} padded K/V changed output:\n{msg}"
                ),
            )
            assert torch.isfinite(perturbed).all().item()


def test_mxfp8_ring_matches_blockwise(device, rank, world):
    local_length, heads, dimension = 64, 2, 128
    shape = (1, local_length, heads, dimension)

    def make_value(seed):
        torch.manual_seed(seed)
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    q = make_value(9300 + rank)
    k_blocks = [make_value(9400 + source) for source in range(world)]
    v_blocks = [make_value(9500 + source) for source in range(world)]

    for reuse_ipc_cache in (True, False):
        for valid_kv_lens in (
            [local_length] * world,
            [local_length] * (world - 1) + [37],
            [local_length, 61] + [0] * (world - 2),
        ):
            ring_out, ring_lse = ring.ring_attn_ipc_forward(
                dist.group.WORLD,
                q,
                k_blocks[rank],
                v_blocks[rank],
                precision="mxfp8",
                valid_kv_lens=valid_kv_lens,
                smooth_v=True,
                qk_rotation="auto",
                return_softmax_lse=True,
                reuse_ipc_cache=reuse_ipc_cache,
            )

            expected_out = None
            expected_lse = None
            for step in range(world):
                source = (rank - step) % world
                if valid_kv_lens[source] == 0:
                    continue
                prepared_q, prepared_kv = quantize_mxfp8(
                    q,
                    k_blocks[source],
                    v_blocks[source],
                    tensor_layout="NHD",
                    valid_kv_len=valid_kv_lens[source],
                    smooth_v=True,
                    qk_rotation="auto",
                )
                if expected_out is None:
                    expected_out, expected_lse = _sage_v2_round(
                        prepared_q,
                        prepared_kv,
                        return_lse=True,
                        valid_kv_len=valid_kv_lens[source],
                        smooth_v=True,
                    )
                else:
                    _sage_v2_round(
                        prepared_q,
                        prepared_kv,
                        merge_out=expected_out,
                        merge_lse=expected_lse,
                        valid_kv_len=valid_kv_lens[source],
                        smooth_v=True,
                    )

            assert torch.equal(ring_out, expected_out)
            # The multi-rank ring wrapper returns LSE in [B, S, H] layout; the
            # prepared round API exposes the native [B, H, S] layout.
            torch.testing.assert_close(ring_lse.transpose(1, 2), expected_lse, atol=1e-6, rtol=0)


def test_mxfp4_long_ring_matches_blockwise(device, rank, world):
    # Ring blocks of 1024 keys run the long-KV kernels (BF16 scores: fixed-max pass, and on SKU1 two panels per
    # trip), blocks of 600 / 511 valid keys sit on either side of the 512-key switch. The ring must equal the
    # same rounds merged by hand from DeepSymm-prepared operands.
    local_length, heads, dimension = 1024, 2, 128
    shape = (1, local_length, heads, dimension)

    def make_value(seed):
        torch.manual_seed(seed)
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    q = make_value(9600 + rank)
    k_blocks = [make_value(9700 + source) for source in range(world)]
    v_blocks = [make_value(9800 + source) for source in range(world)]
    for valid_kv_lens in (
        [local_length] * world,
        [local_length] * (world - 1) + [600],
        [local_length, 511] + [0] * (world - 2),
    ):
        ring_out, ring_lse = ring.ring_attn_ipc_forward(
            dist.group.WORLD,
            q,
            k_blocks[rank],
            v_blocks[rank],
            precision="mxfp4",
            valid_kv_lens=valid_kv_lens,
            return_softmax_lse=True,
        )
        expected_out = None
        expected_lse = None
        for step in range(world):
            source = (rank - step) % world
            if valid_kv_lens[source] == 0:
                continue
            prepared_q, prepared_kv = quantize_mxfp4(
                q, k_blocks[source], v_blocks[source], tensor_layout="NHD", valid_kv_len=valid_kv_lens[source]
            )
            if expected_out is None:
                expected_out, expected_lse = _attn_mxfp4_round(
                    prepared_q, prepared_kv, return_lse=True, valid_kv_len=valid_kv_lens[source]
                )
            else:
                _attn_mxfp4_round(
                    prepared_q,
                    prepared_kv,
                    merge_out=expected_out,
                    merge_lse=expected_lse,
                    valid_kv_len=valid_kv_lens[source],
                )
        assert torch.equal(ring_out, expected_out), f"{valid_kv_lens=}"
        torch.testing.assert_close(ring_lse.transpose(1, 2), expected_lse, atol=1e-6, rtol=0)
        assert torch.isfinite(ring_out).all().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--transport-only", action="store_true")
    args = parser.parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world < 2 or int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
        raise RuntimeError("this test requires >=2 ranks on one node")
    torch.xpu.set_device(local_rank)
    device = torch.device("xpu", local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        expect_bad_token(0)
        expect_bad_token((1 << 63) - 1)
        test_payload_relay(device, rank, world, args.iterations)
        if not args.transport_only:
            test_bf16_attention(device, rank, world)
            test_fp8_fused_merge(device)
            test_prepared_mx_valid_kv_lens(device, rank, world, precisions=("fp8_mixed", "fp8_mixed_hmt", "mxfp8"))
            previous_mode = os.environ.get("DEEPSYMM_SAGE_V3_BF16_SCORES")
            try:
                for score_mode in _SCORE_MODES:
                    os.environ["DEEPSYMM_SAGE_V3_BF16_SCORES"] = "1" if score_mode == "bf16" else "0"
                    test_prepared_mx_valid_kv_lens(device, rank, world, precisions=("mxfp4", "mxfp4_hmt"))
                    for sign in (-1, 1):
                        test_pure_constant_large_scores_keep_probability_mass(device, sign)
                    test_mxfp4_long_ring_matches_blockwise(device, rank, world)
            finally:
                if previous_mode is None:
                    os.environ.pop("DEEPSYMM_SAGE_V3_BF16_SCORES", None)
                else:
                    os.environ["DEEPSYMM_SAGE_V3_BF16_SCORES"] = previous_mode
            test_mxfp8_ring_matches_blockwise(device, rank, world)
        ring.ring_attn_ipc_clear_cache()
        # clear_cache must be idempotent.
        ring.ring_attn_ipc_clear_cache()
        dist.barrier()
        if rank == 0:
            direction = "write" if ring._ipc_ce_write_enabled() else "read"
            print(f"PASS: L0 CE {direction}, world={world}, loops={args.iterations}")
    finally:
        # A transport failure intentionally remains an error. Do not mask it
        # by freeing arenas that another process could still be accessing.
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
