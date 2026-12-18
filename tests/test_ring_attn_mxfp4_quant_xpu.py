"""Single-XPU checks of DeepSymm's MXFP4 Q / K quantizer against a host RNE reference.

The quantizer converts four BF16 pairs at a time with the cooperative dnscl sequence when every value of the
group is in the instruction's exact range, and with the scalar RNE otherwise (zeros, denormals, values far below
the group maximum). Q and K run in one launch, so a sub-group can mix both kinds of lanes; the codes must still be
those of the scalar reference in every lane.
"""

import math

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn.mxfp4 import attn_mxfp4
from deep_symm.ring_attn.quantization import quantize_mxfp4

_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


@pytest.fixture(scope="module", autouse=True)
def native_mxfp4():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    if not hasattr(_C, "quantize_mxfp4"):
        pytest.skip("DeepSymm was built without ring attention")


def _reference_codes(groups, mantissa_threshold=64):
    """E2M1 codes (sign << 3 | magnitude) of BF16 values grouped by 32 along the last axis."""
    bits = groups.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    amax = (bits & 0x7FFF).amax(dim=-1, keepdim=True)
    exponent = (amax >> 7) - 127
    # UOS (104) / ordinary MXFP4 (64): floor(log2 amax) - 2, one more when the
    # mantissa exceeds the threshold.
    scale = torch.where(
        amax != 0,
        exponent - 2 + ((amax & 0x7F) > mantissa_threshold).int(),
        torch.zeros_like(exponent),
    )
    magnitude = (groups.double() / torch.pow(2.0, scale.clamp(-127, 127).double())).abs().clamp(max=6.0)
    upper = torch.bucketize(magnitude, _GRID).clamp(1, 7)
    to_lower, to_upper = magnitude - _GRID[upper - 1], _GRID[upper] - magnitude
    code = torch.where((to_upper < to_lower) | ((to_upper == to_lower) & (upper % 2 == 0)), upper, upper - 1)
    sign = (groups < 0) | ((groups == 0) & torch.signbit(groups))
    return code | (sign.long() << 3)


def _device_codes(payload, heads, sequence):
    padded = (sequence + 63) // 64 * 64
    packed = payload.cpu().view(heads, padded, 64)[:, :sequence].long()
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(heads, sequence, 128)


def _cases(sequence, heads):
    g = torch.Generator().manual_seed(sequence)
    base = torch.randn(1, sequence, heads, 128, generator=g)
    zero_rows = base.clone()
    zero_rows[:, ::3] = 0.0
    zero_rows[..., 5::7] = 0.0
    tiny = base.clone()
    tiny[..., ::5] *= 1e-30
    return {"random": base, "zeros": zero_rows, "tiny": tiny, "all_zero": torch.zeros_like(base)}


@pytest.mark.parametrize("case", ["random", "zeros", "tiny", "all_zero"])
@pytest.mark.parametrize("partner", ["random", "zeros", "all_zero"])
def test_qk_codes_match_scalar_reference(case, partner, monkeypatch):
    # Q from one case and K from another: the merged Q/K launch puts both operands in one sub-group.
    monkeypatch.setenv("DEEPSYMM_MXFP4_QKV_UOS", "0")
    sequence, heads = 1024, 2
    cases = _cases(sequence, heads)
    q = cases[case].to(torch.bfloat16)
    k = cases[partner].to(torch.bfloat16)
    v = torch.randn_like(q.float()).to(torch.bfloat16)
    prepared_q, prepared_kv = quantize_mxfp4(q.xpu(), k.xpu(), v.xpu(), tensor_layout="NHD")
    for name, payload, values in (("Q", prepared_q.data, q), ("K", prepared_kv.key, k)):
        reference = _reference_codes(values[0].permute(1, 0, 2).float().reshape(heads, sequence, 4, 32))
        mismatches = (_device_codes(payload, heads, sequence) != reference.reshape(heads, sequence, 128)).sum()
        assert int(mismatches) == 0, f"{name}: {int(mismatches)} codes differ from the scalar RNE"


def test_qkv_uos_switch(monkeypatch):
    sequence, heads = 1024, 2
    cases = _cases(sequence, heads)
    q = cases["random"].to(torch.bfloat16)
    k = cases["zeros"].to(torch.bfloat16)
    v = cases["random"].to(torch.bfloat16)
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "0")

    monkeypatch.delenv("DEEPSYMM_MXFP4_QKV_UOS", raising=False)
    q_default, kv_default = quantize_mxfp4(q.xpu(), k.xpu(), v.xpu(), tensor_layout="NHD")
    monkeypatch.setenv("DEEPSYMM_MXFP4_QKV_UOS", "1")
    q_on, kv_on = quantize_mxfp4(q.xpu(), k.xpu(), v.xpu(), tensor_layout="NHD")
    monkeypatch.setenv("DEEPSYMM_MXFP4_QKV_UOS", "0")
    q_off, kv_off = quantize_mxfp4(q.xpu(), k.xpu(), v.xpu(), tensor_layout="NHD")

    assert torch.equal(q_default.data, q_on.data)
    assert torch.equal(kv_default.key, kv_on.key)
    assert torch.equal(kv_default.value, kv_on.value)
    assert not torch.equal(q_off.data, q_on.data)
    assert not torch.equal(kv_off.key, kv_on.key)
    assert not torch.equal(kv_off.value, kv_on.value)

    for threshold, prepared_q, prepared_k in (
        (104, q_on, kv_on.key),
        (64, q_off, kv_off.key),
    ):
        for name, payload, values in (("Q", prepared_q.data, q), ("K", prepared_k, k)):
            reference = _reference_codes(
                values[0].permute(1, 0, 2).float().reshape(heads, sequence, 4, 32),
                threshold,
            )
            mismatches = (_device_codes(payload, heads, sequence) != reference.reshape(heads, sequence, 128)).sum()
            assert int(mismatches) == 0, f"{name} threshold={threshold}: {int(mismatches)} code mismatches"


def test_zero_query_attends_uniformly():
    # Q = 0: every score is 0, so O is the mean of V and LSE is log2(S), for any K.
    sequence, heads = 512, 2
    g = torch.Generator().manual_seed(7)
    q = torch.zeros(1, sequence, heads, 128, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(1, sequence, heads, 128, generator=g).to(torch.bfloat16).to("xpu")
    v = torch.ones(1, sequence, heads, 128, dtype=torch.bfloat16, device="xpu")
    v[:, sequence // 2 :] = 3.0
    out, lse = attn_mxfp4(q, k, v, tensor_layout="NHD", return_lse=True)
    torch.xpu.synchronize()
    assert torch.equal(out.float(), torch.full_like(out, 2.0, dtype=torch.float32))
    assert torch.allclose(lse, torch.full_like(lse, math.log2(sequence)), atol=1e-3)
