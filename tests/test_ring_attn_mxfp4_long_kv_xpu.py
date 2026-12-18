"""Single-XPU checks of the long-KV (>= 512 keys) pure MXFP4 kernels: fixed-max first K pass, its restart, and the
two-panel trips.

With BF16 scores (DEEPSYMM_SAGE_V3_BF16_SCORES=1) the K loop of a call with at least 512 valid keys first runs with
the running maximum fixed at the first panel's, and restarts a sub-group (16 query rows) whose scores or
accumulators leave the range in which that is exact, in calls with and without LSE. FP32-score calls run the
general steps and must meet the same references. The inputs of the selective tests are exactly representable in
MXFP4, so an FP64 reference applies row by row.
"""

import math

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn.mxfp4 import attn_mxfp4, attn_mxfp4_from_prepared
from deep_symm.ring_attn.quantization import quantize_mxfp4, quantize_mxfp4_hmt


@pytest.fixture(scope="module", autouse=True)
def native_mxfp4():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    if not hasattr(_C, "attn_mxfp4") or not hasattr(_C, "attn_mxfp4_from_prepared"):
        pytest.skip("DeepSymm was built without ring attention")


@pytest.fixture(params=["bf16", "fp32"])
def score_mode(request, monkeypatch):
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1" if request.param == "bf16" else "0")
    return request.param


def _hnd_to_nhd(t):
    return t.transpose(1, 2).contiguous()


def _selective_inputs(seq):
    """Q/K/V [1, 2, seq, 128] (HND, FP32 on the host).

    head_dim is split into four 32-element groups; query row r looks at group r % 4 with amplitude a, and one
    "hot" key per group carries 4.0 there, so that row scores a * 65.3 / 4 log2 units on its hot key and 0
    elsewhere. The hot keys sit in the first panel (second panel for the second head), a middle panel, the
    second-to-last panel and on the last key (the partial panel of an unaligned length). Amplitudes per 16-row
    sub-group: 0 (uniform), 4 (above the 64 log2 guard: the first head's sub-group skips the fixed-max pass, the
    second head's restarts after it), 1 and 2 (in range); the second head rotates them by one sub-group. V is
    constant per key and changes from panel to panel.
    """
    heads, dim = 2, 128
    panels = (seq + 63) // 64
    q = torch.zeros(1, heads, seq, dim)
    k = torch.zeros(1, heads, seq, dim)
    for head in range(heads):
        hot = (5 + 64 * head, 64 * (panels // 2) + 3, 64 * (panels - 2) + 10, seq - 1)
        for row in range(seq):
            amplitude = (0.0, 4.0, 1.0, 2.0)[(row // 16 + head) % 4]
            group = row % 4
            q[0, head, row, 32 * group : 32 * group + 32] = amplitude
        for group, key in enumerate(hot):
            k[0, head, key, 32 * group : 32 * group + 32] = 4.0
    per_key = (1.0 + (torch.arange(seq) // 64) % 4).view(1, 1, seq, 1)
    v = per_key.expand(1, heads, seq, dim).contiguous()
    return q, k, v


def _fp64_reference(q, k, v):
    scores = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(128)
    return torch.matmul(torch.softmax(scores, dim=-1), v.double()), torch.logsumexp(scores, dim=-1) / math.log(2)


def _random_inputs(seq, heads=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, heads, seq, 128, generator=g).to(torch.bfloat16).to("xpu") for _ in range(3)]


def _cosine(x, y):
    return torch.nn.functional.cosine_similarity(x.double().flatten(), y.double().flatten(), dim=0).item()


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq", [512, 600, 1024])
def test_long_kv_selective_restart_matches_reference(seq, layout, score_mode):
    # Only some sub-groups restart; a rewind onto the wrong K / V panel or a stale accumulator would move those
    # rows to another panel's V value (V differs by at least 1 between neighbouring panels).
    q, k, v = _selective_inputs(seq)
    ref, lse_ref = _fp64_reference(q, k, v)
    xq, xk, xv = (t.to(torch.bfloat16).to("xpu") for t in (q, k, v))
    if layout == "NHD":
        xq, xk, xv = (_hnd_to_nhd(t) for t in (xq, xk, xv))
    out_pass = attn_mxfp4(xq, xk, xv, tensor_layout=layout)
    out_lse, lse = attn_mxfp4(xq, xk, xv, tensor_layout=layout, return_lse=True)
    torch.xpu.synchronize()
    assert torch.isfinite(lse).all()
    for out in (out_pass, out_lse):
        out = out.float().cpu()
        if layout == "NHD":
            out = out.transpose(1, 2)
        assert torch.isfinite(out).all()
        # O is BF16 and at most 4: one ulp of [2, 4). P rounding only drops the keys that share a panel with a
        # key that dominates them by 2^16 or more.
        assert (out.double() - ref).abs().max().item() <= 2.0**-6
    # LSE: the dominant weight of a row is exactly 1 when the running max follows the scores (FP32 scores, uniform
    # and restarted rows). A peaked row kept by the fixed-max pass (BF16 scores, amplitude 1 or 2) carries that
    # weight's rounding: exponent to 1/8 (1/16), linear mantissa of the exp chain (0.086) and E2M1 to nearest in
    # [3, 6) (log2(6/5)).
    rows, heads = torch.arange(seq), torch.arange(2)
    amplitude = torch.tensor([0.0, 4.0, 1.0, 2.0])[(rows[None, :] // 16 + heads[:, None]) % 4]
    kept_by_pass = (amplitude == 1) | (amplitude == 2)
    if score_mode != "bf16":
        kept_by_pass = torch.zeros_like(kept_by_pass)
    lse_tol = torch.where(kept_by_pass, 1 / 16 + 0.086 + math.log2(6 / 5), 0.01)
    assert ((lse.cpu().double()[0] - lse_ref[0]).abs() <= lse_tol).all()


def test_long_kv_large_v_stays_finite(score_mode):
    # The scores rise by 65 log2 units after the first K panel (inside every score guard) while V is 2^80:
    # relative to the first panel's maximum the weights reach 2^65, so P x V only fits FP32 if the running maximum
    # follows the scores. O must still be the constant V.
    seq = 512
    q = torch.full((1, 1, seq, 128), 1.0, dtype=torch.bfloat16, device="xpu")
    k = torch.full((1, 1, seq, 128), 2.0, dtype=torch.bfloat16, device="xpu")
    k[:, :, :64] = -2.0
    v = torch.full((1, 1, seq, 128), 2.0**80, dtype=torch.bfloat16, device="xpu")
    out_pass = attn_mxfp4(q, k, v)
    out_lse, lse = attn_mxfp4(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert torch.isfinite(lse).all()
    for out in (out_pass, out_lse):
        assert torch.equal(out.float(), torch.full_like(out, 2.0**80, dtype=torch.float32))
    lse_ref = math.log2(seq - 64) + 256.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.01)


def test_long_kv_rise_beyond_p_scale_range(score_mode):
    # The scores rise by 196 log2 units after the first K panel: relative to the first panel's maximum the P scale
    # exponent would leave the UE8M0 byte, so the fixed-max pass must be rejected. O is the V of the later keys and
    # LSE their common score plus log2 of their count.
    seq = 512
    q = torch.full((1, 1, seq, 128), 1.0, dtype=torch.bfloat16, device="xpu")
    k = torch.full((1, 1, seq, 128), 12.0, dtype=torch.bfloat16, device="xpu")
    k[:, :, :64] = 0.0
    v = torch.full((1, 1, seq, 128), 3.0, dtype=torch.bfloat16, device="xpu")
    v[:, :, :64] = 1.0
    out_pass = attn_mxfp4(q, k, v)
    out_lse, lse = attn_mxfp4(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    for out in (out_pass, out_lse):
        assert torch.equal(out.float(), torch.full_like(out, 3.0, dtype=torch.float32))
    lse_ref = math.log2(seq - 64) + 12.0 * 128.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.01)


# The fixed-max pass runs two panels per trip from 1024 keys where DEEPSYMM_SAGE_V3_PAIR selects it (read on every
# call; without it the device decides: on for CRI device id 0x674c). A trip is the arithmetic of two one-panel
# steps, so the outputs must be bit-equal. KV panels: 16 and 32 (even), 17 (odd), 18 and 19 with a partial last
# panel.
_PAIR_PASS_KV = [1024, 1088, 1100, 1160, 2048]


def _pair_pass_outputs(monkeypatch, call):
    outputs = []
    for pair in ("0", "1"):
        monkeypatch.setenv("DEEPSYMM_SAGE_V3_PAIR", pair)
        outputs.append(call())
        torch.xpu.synchronize()
    return outputs


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq", _PAIR_PASS_KV)
def test_long_kv_pair_pass_matches_steps(seq, layout, monkeypatch):
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    q, k, v = _random_inputs(seq, seed=seq)
    ref, _ = _fp64_reference(q.float().cpu(), k.float().cpu(), v.float().cpu())
    if layout == "NHD":
        q, k, v = (_hnd_to_nhd(t) for t in (q, k, v))
    steps, pairs = _pair_pass_outputs(monkeypatch, lambda: attn_mxfp4(q, k, v, tensor_layout=layout))
    assert torch.equal(pairs, steps)
    out = pairs.transpose(1, 2) if layout == "NHD" else pairs
    assert _cosine(out.cpu(), ref) >= 0.95


@pytest.mark.parametrize("seq", _PAIR_PASS_KV)
def test_long_kv_pair_pass_restart_matches_steps(seq, monkeypatch):
    # Sub-groups that skip the pass, that restart after it and that stay in it: a restart rewinds the K / V
    # streams from where the trips left them, and a wrong panel shows as another panel's V value.
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    q, k, v = _selective_inputs(seq)
    ref, _ = _fp64_reference(q, k, v)
    xq, xk, xv = (t.to(torch.bfloat16).to("xpu") for t in (q, k, v))
    steps, pairs = _pair_pass_outputs(monkeypatch, lambda: attn_mxfp4(xq, xk, xv))
    assert torch.equal(pairs, steps)
    assert (pairs.float().cpu().double() - ref).abs().max().item() <= 2.0**-6


@pytest.mark.parametrize("seq", _PAIR_PASS_KV)
def test_long_kv_pair_pass_lse_matches_steps(seq, monkeypatch):
    # return_lse calls (the ring's blocks) have their own kernels for the trips: O and LSE must be the steps' bits,
    # on random scores and on the selective inputs.
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    selective = tuple(t.to(torch.bfloat16).to("xpu") for t in _selective_inputs(seq))
    for q, k, v in (_random_inputs(seq, seed=seq), selective):
        steps, pairs = _pair_pass_outputs(monkeypatch, lambda q=q, k=k, v=v: attn_mxfp4(q, k, v, return_lse=True))
        assert torch.equal(pairs[0], steps[0])
        assert torch.equal(pairs[1], steps[1])
        assert torch.isfinite(pairs[1]).all()


# Prepared (ring) blocks on both sides of the 512-key switch: the switch follows the valid KV length of each block,
# so a block prepared with 511 valid keys runs the previous kernels and one with 512 the fixed-max kernels. The
# prepared calls must equal the direct ones, and merging the second block into the first must equal the LSE
# merge of the two direct results.
@pytest.mark.parametrize("hmt", [False, True])
@pytest.mark.parametrize("valid", [(512, 511), (1024, 600), (65, 1024)])
def test_long_kv_prepared_blocks_merge(valid, hmt, score_mode):
    seq = max(valid)
    seq = (seq + 63) // 64 * 64
    quantize = quantize_mxfp4_hmt if hmt else quantize_mxfp4
    q, k1, v1 = (_hnd_to_nhd(t) for t in _random_inputs(seq, seed=11))
    _, k2, v2 = (_hnd_to_nhd(t) for t in _random_inputs(seq, seed=12))
    blocks = []
    for k, v, n in ((k1, v1, valid[0]), (k2, v2, valid[1])):
        pq, pkv = quantize(q, k, v, tensor_layout="NHD", valid_kv_len=n)
        blocks.append((pq, pkv, n))
    singles = [attn_mxfp4_from_prepared(pq, pkv, return_lse=True, valid_kv_len=n) for pq, pkv, n in blocks]
    if not hmt:
        # The internal-quantization entry with valid_kv_len runs the same kernels on the same bytes.
        for (k, v, n), (out, lse) in zip(((k1, v1, valid[0]), (k2, v2, valid[1])), singles):
            direct, direct_lse = attn_mxfp4(q, k, v, tensor_layout="NHD", return_lse=True, valid_kv_len=n)
            assert torch.equal(direct, out) and torch.equal(direct_lse, lse)
    merged_out, merged_lse = singles[0][0].clone(), singles[0][1].clone()
    pq, pkv, n = blocks[1]
    attn_mxfp4_from_prepared(pq, pkv, merge_out=merged_out, merge_lse=merged_lse, valid_kv_len=n)
    torch.xpu.synchronize()
    (o1, l1), (o2, l2) = singles
    weights = torch.softmax(torch.stack((l1, l2), dim=0) * math.log(2), dim=0)  # [2, 1, H, S]
    w = weights.transpose(2, 3).unsqueeze(-1)  # [2, 1, S, H, 1] for NHD outputs
    expected = w[0] * o1.float() + w[1] * o2.float()
    torch.testing.assert_close(merged_out.float(), expected, rtol=0, atol=0.02)
    expected_lse = torch.logsumexp(torch.stack((l1, l2), dim=0) * math.log(2), dim=0) / math.log(2)
    torch.testing.assert_close(merged_lse, expected_lse, rtol=0, atol=0.01)
    assert torch.isfinite(merged_out).all()


# The one-call attn_mxfp4 (internal quantization, no valid_kv_len) stores K / V as the load register images of the
# long-KV kernels from 512 keys with BF16 scores; prepared operands keep the MMA-derived layout. Same codes, same
# arithmetic: the two must be bit-equal, with and without LSE and the two-panel trips, aligned and unaligned.
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq,heads", [(448, 2), (512, 2), (577, 2), (1100, 2), (4096, 2), (9450, 3)])
def test_one_call_register_image_matches_prepared(seq, heads, layout, monkeypatch):
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    q, k, v = _random_inputs(seq, heads=heads, seed=seq + heads)
    if layout == "NHD":
        q, k, v = (_hnd_to_nhd(t) for t in (q, k, v))
    for pair in ("0", "1"):
        monkeypatch.setenv("DEEPSYMM_SAGE_V3_PAIR", pair)
        direct, direct_lse = attn_mxfp4(q, k, v, tensor_layout=layout, return_lse=True)
        direct_no_lse = attn_mxfp4(q, k, v, tensor_layout=layout)
        pq, pkv = quantize_mxfp4(q, k, v, tensor_layout=layout)
        prepared, prepared_lse = attn_mxfp4_from_prepared(pq, pkv, return_lse=True)
        torch.xpu.synchronize()
        assert torch.equal(direct, prepared) and torch.equal(direct_no_lse, prepared)
        assert torch.equal(direct_lse, prepared_lse)
