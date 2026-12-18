"""Single-XPU correctness checks for the native HMT MXFP4 producers."""

import math

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn.quantization import (
    fp8_mixed_kv_specs,
    mxfp4_kv_specs,
    quantize_fp8_mixed_hmt,
    quantize_fp8_mixed_hmt_into,
    quantize_mxfp4_hmt,
    quantize_mxfp4_hmt_into,
)

_GROUP_SIZE = 32
_HEAD_DIM = 128
_HADAMARD_NORM_128 = float.fromhex("0x1.6a09e6p-4")
_THRESHOLDS = (
    0.2509765625,
    0.748046875,
    1.25390625,
    1.74609375,
    2.5078125,
    3.4921875,
    5.015625,
)


@pytest.fixture(scope="module", autouse=True)
def native_hmt():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    required = (
        "quantize_fp8_mixed_hmt",
        "quantize_fp8_mixed_hmt_into",
        "quantize_mxfp4_hmt",
        "quantize_mxfp4_hmt_into",
    )
    missing = [name for name in required if not hasattr(_C, name)]
    if missing:
        pytest.skip(f"native HMT symbols are missing: {missing}")


def _normalized_h128(values):
    """Independent, stage-ordered FP32 reference for the device butterflies."""
    result = values.to(torch.float32).clone()
    for stage in range(7):
        half = 1 << stage
        blocks = result.reshape(-1, half * 2)
        low = blocks[:, :half].clone()
        high = blocks[:, half:].clone()
        blocks[:, :half] = low + high
        blocks[:, half:] = low - high
    return result * _HADAMARD_NORM_128


def _bf16_rne_bits(values):
    return values.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF


def _scale_exponent(amax_bits):
    if amax_bits == 0:
        return 0
    source_exponent = amax_bits >> 7
    mantissa = amax_bits & 0x7F
    if source_exponent == 0:
        leading_bit = mantissa.bit_length() - 1
        source_exponent = leading_bit - 133
        mantissa = (mantissa << (7 - leading_bit)) & 0x7F
    else:
        source_exponent -= 127
    return max(-127, min(127, source_exponent - 2 + int(mantissa > 104)))


def _round_shift_right_rne(value, shift):
    if shift <= 0:
        return value << -shift
    if shift >= 32:
        return 0
    truncated = value >> shift
    remainder = value & ((1 << shift) - 1)
    halfway = 1 << (shift - 1)
    return truncated + int(remainder > halfway or (remainder == halfway and (truncated & 1)))


def _quantize_bf16_magnitude(bits, scale_exponent):
    source_exponent = (bits >> 7) & 0xFF
    mantissa = bits & 0x7F
    if source_exponent == 0:
        if mantissa == 0:
            return 0
        leading_bit = mantissa.bit_length() - 1
        exponent = leading_bit - 133 - scale_exponent
        mantissa = (mantissa << (7 - leading_bit)) & 0x7F
    else:
        exponent = source_exponent - 127 - scale_exponent
    if exponent >= 0:
        magnitude = ((exponent + 1) << 1) | (mantissa >> 6)
        remainder = mantissa & 0x3F
        magnitude += int(remainder > 32 or (remainder == 32 and (magnitude & 1)))
    else:
        magnitude = _round_shift_right_rne(128 + mantissa, 6 - exponent)
    return min(7, magnitude)


def _threshold_code(value, scale_exponent):
    sign = 8 if torch.signbit(value).item() else 0
    magnitude = abs(float(value))
    scale = math.ldexp(1.0, scale_exponent)
    if magnitude <= _THRESHOLDS[0] * scale:
        code = 0
    elif magnitude < _THRESHOLDS[1] * scale:
        code = 1
    elif magnitude <= _THRESHOLDS[2] * scale:
        code = 2
    elif magnitude < _THRESHOLDS[3] * scale:
        code = 3
    elif magnitude <= _THRESHOLDS[4] * scale:
        code = 4
    elif magnitude < _THRESHOLDS[5] * scale:
        code = 5
    elif magnitude <= _THRESHOLDS[6] * scale:
        code = 6
    else:
        code = 7
    return sign | code


def _reference_group(values):
    rounded_bits = _bf16_rne_bits(values)
    amax_bits = int((rounded_bits & 0x7FFF).max())
    scale_exponent = _scale_exponent(amax_bits)
    finite = bool(torch.isfinite(values).all())
    rounded_amax = torch.tensor(amax_bits << 16, dtype=torch.int32).view(torch.float32).item()
    threshold_domain = (
        finite
        and amax_bits < 0x7F80
        and -124 <= scale_exponent <= 125
        and rounded_amax <= math.ldexp(7.25, scale_exponent)
    )
    codes = []
    if threshold_domain:
        codes = [_threshold_code(value, scale_exponent) for value in values]
    else:
        for bits in rounded_bits.tolist():
            sign = (bits >> 12) & 8
            codes.append(sign | _quantize_bf16_magnitude(bits & 0x7FFF, scale_exponent))
    return codes, scale_exponent + 127, threshold_domain


def _reference_hmt_payload(source, padded_sequence):
    _, sequence, heads, _ = source.shape
    data = torch.zeros(heads * padded_sequence * (_HEAD_DIM // 2), dtype=torch.uint8)
    scales = torch.full((heads * padded_sequence * (_HEAD_DIM // _GROUP_SIZE),), 127, dtype=torch.uint8)
    domains = []
    for head in range(heads):
        for row in range(sequence):
            transformed = _normalized_h128(source[0, row, head].cpu())
            row_offset = (head * padded_sequence + row) * (_HEAD_DIM // 2)
            for group in range(_HEAD_DIM // _GROUP_SIZE):
                begin = group * _GROUP_SIZE
                codes, scale, threshold_domain = _reference_group(transformed[begin : begin + _GROUP_SIZE])
                domains.append(threshold_domain)
                for index in range(0, _GROUP_SIZE, 2):
                    data[row_offset + begin // 2 + index // 2] = codes[index] | (codes[index + 1] << 4)
                scale_offset = (head * (_HEAD_DIM // _GROUP_SIZE) + group) * padded_sequence + row
                scales[scale_offset] = scale
    return data, scales, domains


def _threshold_input_row():
    # The inverse normalized H128 creates transformed values on both sides of
    # every composed FP32->BF16->E2M1 tie after BF16 source rounding.
    transformed = torch.zeros(_HEAD_DIM, dtype=torch.float32)
    for index, threshold in enumerate(_THRESHOLDS):
        tie = torch.tensor(threshold, dtype=torch.float32)
        transformed[index * 3 : index * 3 + 3] = torch.stack((tie - 1 / 64, tie, tie + 1 / 64))
    transformed[31] = 7.0
    return _normalized_h128(transformed).to(torch.bfloat16)


def _hmt_inputs():
    q = torch.empty((1, 2, 1, _HEAD_DIM), dtype=torch.bfloat16)
    q[0, 0, 0] = _threshold_input_row()
    q[0, 1, 0] = torch.full((_HEAD_DIM,), 0x009F, dtype=torch.int16).view(torch.bfloat16)
    k = -q
    v = torch.zeros_like(q)
    return q.to("xpu"), k.to("xpu"), v.to("xpu")


@pytest.mark.parametrize(
    ("quantize", "quantize_into", "kv_specs"),
    (
        (quantize_fp8_mixed_hmt, quantize_fp8_mixed_hmt_into, fp8_mixed_kv_specs),
        (quantize_mxfp4_hmt, quantize_mxfp4_hmt_into, mxfp4_kv_specs),
    ),
    ids=("fp8-mixed-hmt", "mxfp4-hmt"),
)
def test_hmt_native_payload_matches_reference_and_into_buffers(quantize, quantize_into, kv_specs):
    q, k, v = _hmt_inputs()
    query, kv = quantize(q, k, v, tensor_layout="NHD")
    torch.xpu.synchronize()

    threshold_values = _normalized_h128(q.cpu()[0, 0, 0])
    for index, threshold in enumerate(_THRESHOLDS):
        neighborhood = threshold_values[index * 3 : index * 3 + 3]
        assert float(neighborhood.min()) < threshold < float(neighborhood.max())

    padded_sequence = 64
    q_data, q_scale, q_domains = _reference_hmt_payload(q.cpu(), padded_sequence)
    k_data, k_scale, k_domains = _reference_hmt_payload(k.cpu(), padded_sequence)
    assert any(q_domains) and not all(q_domains), "test data must cover threshold and fallback encoders"
    assert any(k_domains) and not all(k_domains), "test data must cover threshold and fallback encoders"
    assert torch.equal(query.data.cpu(), q_data)
    assert torch.equal(query.scale.cpu(), q_scale)
    assert torch.equal(kv.key.cpu(), k_data)
    assert torch.equal(kv.key_scale.cpu(), k_scale)

    outputs = tuple(torch.empty(shape, dtype=dtype, device="xpu") for shape, dtype in kv_specs(q, "NHD"))
    into_query, into_kv = quantize_into(q, k, v, outputs, tensor_layout="NHD")
    torch.xpu.synchronize()
    for actual, destination, expected in zip(
        (into_kv.key, into_kv.value, into_kv.key_scale, into_kv.value_scale),
        outputs,
        (kv.key, kv.value, kv.key_scale, kv.value_scale),
    ):
        assert actual.data_ptr() == destination.data_ptr()
        assert torch.equal(actual, expected)
    assert torch.equal(into_query.data, query.data)
    assert torch.equal(into_query.scale, query.scale)


def test_reference_threshold_ties_follow_rne_parity():
    expected_at_tie = (0, 2, 2, 4, 4, 6, 6)
    for threshold, expected in zip(_THRESHOLDS, expected_at_tie):
        tie = torch.tensor(threshold, dtype=torch.float32)
        below = torch.nextafter(tie, torch.tensor(-math.inf))
        above = torch.nextafter(tie, torch.tensor(math.inf))
        assert _threshold_code(tie, 0) == expected
        assert _threshold_code(below, 0) <= expected
        assert _threshold_code(above, 0) >= expected
