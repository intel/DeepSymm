"""Single-XPU correctness checks for the native SageAttention V2 MXFP8 path."""

import math

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn import ring_attn_ipc_forward, sage_v2
from deep_symm.ring_attn.mxfp8 import _sage_v2_round
from deep_symm.ring_attn.quantization import (
    _mxfp8_rotation_tensors,
    quantize_mxfp8,
    quantize_mxfp8_into,
)


@pytest.fixture(scope="module", autouse=True)
def native_mxfp8():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    required = (
        "sage_v2",
        "sage_v2_from_prepared",
        "quantize_mxfp8",
        "quantize_mxfp8_into",
    )
    missing = [name for name in required if not hasattr(_C, name)]
    if missing:
        pytest.skip(f"native MXFP8 symbols are missing: {missing}")


def test_quantizer_rejects_mismatched_qkv_shapes():
    q = torch.randn((1, 65, 2, 128), dtype=torch.bfloat16, device="xpu")
    v = torch.randn_like(q)
    for k in (
        torch.randn((1, 65, 2, 64), dtype=torch.bfloat16, device="xpu"),
        torch.randn((1, 65, 1, 128), dtype=torch.bfloat16, device="xpu"),
    ):
        with pytest.raises(RuntimeError, match="identical Q/K/V shapes"):
            quantize_mxfp8(q, k, v, tensor_layout="NHD")


def test_quantize_mxfp8_kv_out_reuses_buffers_and_matches_allocation():
    torch.manual_seed(9)
    q = torch.randn((1, 65, 2, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    options = {
        "tensor_layout": "NHD",
        "valid_kv_len": 61,
        "smooth_v": True,
        "qk_rotation": "auto",
    }

    allocated_query, allocated_kv = quantize_mxfp8(q, k, v, **options)
    kv_out = (
        torch.empty_like(allocated_kv.key),
        torch.empty_like(allocated_kv.value),
        torch.empty_like(allocated_kv.key_scale),
        torch.empty_like(allocated_kv.value_scale),
        torch.empty_like(allocated_kv.value_mean),
    )
    query, kv = quantize_mxfp8(q, k, v, kv_out=kv_out, **options)

    for actual, expected, destination in zip(
        (kv.key, kv.value, kv.key_scale, kv.value_scale, kv.value_mean),
        (
            allocated_kv.key,
            allocated_kv.value,
            allocated_kv.key_scale,
            allocated_kv.value_scale,
            allocated_kv.value_mean,
        ),
        kv_out,
    ):
        assert actual.data_ptr() == destination.data_ptr()
        assert torch.equal(actual, expected)
    padded = (q.shape[1] + 63) // 64 * 64
    valid_rows = slice(None, q.shape[1])
    query_data = query.data.view(q.shape[2], padded, 128)[:, valid_rows]
    allocated_query_data = allocated_query.data.view(q.shape[2], padded, 128)[:, valid_rows]
    query_scale = query.scale.view(q.shape[2], 4, padded)[:, :, valid_rows]
    allocated_query_scale = allocated_query.scale.view(q.shape[2], 4, padded)[:, :, valid_rows]
    assert torch.equal(query_data, allocated_query_data)
    assert torch.equal(query_scale, allocated_query_scale)

    legacy_query, legacy_kv = quantize_mxfp8_into(q, k, v, kv_out, **options)
    legacy_query_data = legacy_query.data.view(q.shape[2], padded, 128)[:, valid_rows]
    legacy_query_scale = legacy_query.scale.view(q.shape[2], 4, padded)[:, :, valid_rows]
    assert torch.equal(legacy_query_data, query_data)
    assert torch.equal(legacy_query_scale, query_scale)
    for actual, expected in zip(
        (legacy_kv.key, legacy_kv.value, legacy_kv.key_scale, legacy_kv.value_scale, legacy_kv.value_mean),
        (kv.key, kv.value, kv.key_scale, kv.value_scale, kv.value_mean),
    ):
        assert torch.equal(actual, expected)

    with pytest.raises(ValueError, match="five K/V outputs"):
        quantize_mxfp8(q, k, v, kv_out=kv_out[:4], **options)


def test_quantizer_payload_and_tail_contract():
    torch.manual_seed(0)
    q = torch.randn((1, 65, 2, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    query, kv = quantize_mxfp8(
        q,
        k,
        v,
        tensor_layout="NHD",
        valid_kv_len=61,
        smooth_v=True,
        qk_rotation="auto",
    )

    elements = 2 * 128 * 128
    assert query.data.numel() == elements
    assert query.scale.numel() == elements // 32
    assert kv.key.numel() == elements
    assert kv.value.numel() == elements
    assert kv.key_scale.numel() == elements // 32
    assert kv.value_scale.numel() == elements // 32
    assert kv.value_mean is not None
    assert kv.value_mean.shape == (1, 2, 128)
    assert kv.value_mean.dtype == torch.float32
    assert torch.isfinite(kv.value_mean).all()

    key_rows = kv.key.view(2, 128, 128)
    value_rows = kv.value.view(2, 128, 128)
    assert not key_rows[:, 61:].any()
    assert not value_rows[:, 61:].any()


@pytest.mark.parametrize("sequence", [192, 193])
def test_uniform_logits_have_rowwise_base2_lse(sequence):
    q = torch.zeros((1, 2, sequence, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.zeros_like(q)
    v = torch.randn_like(q)
    _, lse = sage_v2(q, k, v, return_lse=True, smooth_v=True, qk_rotation="auto")
    expected = math.log2(sequence)
    assert lse.shape == (1, 2, sequence)
    torch.testing.assert_close(
        lse,
        torch.full_like(lse, expected),
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("sequence", [193, 255, 257])
def test_ragged_sequence_matches_exact_attention(sequence):
    torch.manual_seed(5)
    q = torch.randn((1, sequence, 2, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out, lse = sage_v2(
        q,
        k,
        v,
        tensor_layout="NHD",
        return_lse=True,
        smooth_v=True,
        qk_rotation="auto",
    )

    q_hnd = q.transpose(1, 2).float()
    k_hnd = k.transpose(1, 2).float()
    v_hnd = v.transpose(1, 2).float()
    reference = torch.nn.functional.scaled_dot_product_attention(q_hnd, k_hnd, v_hnd).transpose(1, 2)

    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert (out.float() - reference).abs().max() < 0.08


@pytest.mark.parametrize("valid_kv_len", [1, 37, 61])
def test_valid_kv_len_masks_garbage_tail(valid_kv_len):
    torch.manual_seed(61)
    q = torch.randn((1, 64, 2, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    k[:, valid_kv_len:].fill_(1000)
    v[:, valid_kv_len:].fill_(-1000)

    out, lse = sage_v2(
        q,
        k,
        v,
        tensor_layout="NHD",
        return_lse=True,
        valid_kv_len=valid_kv_len,
        smooth_v=True,
        qk_rotation="auto",
    )
    q_hnd = q.transpose(1, 2).float()
    k_hnd = k[:, :valid_kv_len].transpose(1, 2).float()
    v_hnd = v[:, :valid_kv_len].transpose(1, 2).float()
    reference = torch.nn.functional.scaled_dot_product_attention(q_hnd, k_hnd, v_hnd).transpose(1, 2)

    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    assert (out.float() - reference).abs().max() < 0.16


@pytest.mark.parametrize("smooth_v", [False, True])
@pytest.mark.parametrize("qk_rotation", [None, "auto"])
def test_world_one_ipc_matches_direct(smooth_v, qk_rotation):
    torch.manual_seed(11)
    q = torch.randn((1, 193, 2, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    direct, direct_lse = sage_v2(
        q,
        k,
        v,
        tensor_layout="NHD",
        return_lse=True,
        smooth_v=smooth_v,
        qk_rotation=qk_rotation,
    )
    ring, ring_lse = ring_attn_ipc_forward(
        None,
        q,
        k,
        v,
        precision="mxfp8",
        return_softmax_lse=True,
        smooth_v=smooth_v,
        qk_rotation=qk_rotation,
        reuse_ipc_cache=False,
    )

    assert torch.equal(ring, direct)
    assert torch.equal(ring_lse, direct_lse)
    assert torch.isfinite(ring).all()
    assert torch.isfinite(ring_lse).all()


@pytest.mark.parametrize("smooth_v", [False, True])
def test_world_one_external_payload_matches_prepared_round(smooth_v):
    torch.manual_seed(31)
    q = torch.randn((1, 64, 1, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    query, kv = quantize_mxfp8(
        q,
        k,
        v,
        tensor_layout="NHD",
        smooth_v=smooth_v,
        qk_rotation="auto",
    )

    ring_out = ring_attn_ipc_forward(
        None,
        query.data.view(1, 64, 1, 128),
        kv.key,
        kv.value,
        precision="mxfp8",
        q_scale=query.scale,
        k_scale=kv.key_scale,
        v_scale=kv.value_scale,
        value_mean=kv.value_mean if smooth_v else None,
        smooth_v=smooth_v,
        qk_rotation="auto",
        return_softmax_lse=False,
        reuse_ipc_cache=False,
    )
    expected = _sage_v2_round(
        query,
        kv,
        smooth_v=smooth_v,
    )

    assert torch.equal(ring_out, expected)


def test_blockwise_merge_matches_full_attention():
    torch.manual_seed(23)
    block_size = 64
    q = torch.randn((1, block_size, 1, 128), dtype=torch.bfloat16, device="xpu")
    k_blocks = [torch.randn_like(q) for _ in range(3)]
    v_blocks = [torch.randn_like(q) for _ in range(3)]

    merged_out = None
    merged_lse = None
    block_lses = []
    for k_block, v_block in zip(k_blocks, v_blocks):
        prepared_q, prepared_kv = quantize_mxfp8(
            q,
            k_block,
            v_block,
            tensor_layout="NHD",
            smooth_v=True,
            qk_rotation="auto",
        )
        if merged_out is None:
            merged_out, merged_lse = _sage_v2_round(
                prepared_q,
                prepared_kv,
                return_lse=True,
                smooth_v=True,
            )
            block_lses.append(merged_lse.clone())
        else:
            _, block_lse = _sage_v2_round(
                prepared_q,
                prepared_kv,
                return_lse=True,
                smooth_v=True,
            )
            block_lses.append(block_lse)
            _sage_v2_round(
                prepared_q,
                prepared_kv,
                merge_out=merged_out,
                merge_lse=merged_lse,
                smooth_v=True,
            )

    k_full = torch.cat(k_blocks, dim=1)
    v_full = torch.cat(v_blocks, dim=1)
    q_hnd = q.transpose(1, 2).float()
    k_hnd = k_full.transpose(1, 2).float()
    v_hnd = v_full.transpose(1, 2).float()
    reference = torch.nn.functional.scaled_dot_product_attention(q_hnd, k_hnd, v_hnd).transpose(1, 2)

    assert torch.isfinite(merged_out).all()
    assert torch.isfinite(merged_lse).all()
    assert (merged_out.float() - reference).abs().max() < 0.15
    softmax_mass = sum(torch.exp2(block_lse - merged_lse) for block_lse in block_lses)
    torch.testing.assert_close(
        softmax_mass,
        torch.ones_like(softmax_mass),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    ("heads", "sequence", "valid_kv_len"),
    [(4, 129, 129), (40, 193, 193), (40, 512, 301)],
)
def test_nhd16_qk_fast_path_matches_generic(heads, sequence, valid_kv_len):
    """The NHD16 Q/K kernel must be bit-identical to the portable quantizer."""
    if not hasattr(_C, "set_mxfp8_qk_fast_path"):
        pytest.skip("extension predates the NHD16 Q/K fast path")
    torch.manual_seed(17)
    q = torch.randn((1, sequence, heads, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    rotation_signs, rotation_mask = _mxfp8_rotation_tensors(q.device, 128, "auto", 42)

    fast = _C.quantize_mxfp8(q, k, v, True, valid_kv_len, True, rotation_signs, rotation_mask)
    _C.set_mxfp8_qk_fast_path(False)
    try:
        generic = _C.quantize_mxfp8(q, k, v, True, valid_kv_len, True, rotation_signs, rotation_mask)
    finally:
        _C.set_mxfp8_qk_fast_path(True)

    padded = (sequence + 63) // 64 * 64
    regions = {
        "query": (fast[0].view(heads, padded, 128)[:, :sequence], generic[0].view(heads, padded, 128)[:, :sequence]),
        "key": (
            fast[1].view(heads, padded, 128)[:, :valid_kv_len],
            generic[1].view(heads, padded, 128)[:, :valid_kv_len],
        ),
        "value": (
            fast[2].view(heads, padded, 128)[:, :valid_kv_len],
            generic[2].view(heads, padded, 128)[:, :valid_kv_len],
        ),
        "query_scale": (
            fast[3].view(heads, 4, padded)[:, :, :sequence],
            generic[3].view(heads, 4, padded)[:, :, :sequence],
        ),
        "key_scale": (
            fast[4].view(heads, 4, padded)[:, :, :valid_kv_len],
            generic[4].view(heads, 4, padded)[:, :, :valid_kv_len],
        ),
        "value_scale": (
            fast[5].view(heads, padded // 32, 128)[:, :, :valid_kv_len],
            generic[5].view(heads, padded // 32, 128)[:, :, :valid_kv_len],
        ),
        "value_mean": (fast[6], generic[6]),
    }
    for label, (actual, expected) in regions.items():
        assert actual.shape == expected.shape
        torch.testing.assert_close(
            actual.contiguous(),
            expected.contiguous(),
            rtol=0,
            atol=0,
            msg=f"{label} diverged from the generic path",
        )


@pytest.mark.parametrize(
    ("heads", "sequence", "valid_kv_len"),
    [(2, 129, 129), (4, 193, 161), (40, 512, 301)],
)
def test_tiled_v_quantizer_matches_legacy(heads, sequence, valid_kv_len):
    """The tiled V kernel must be bit-identical to the channel-per-lane one."""
    if not hasattr(_C, "set_mxfp8_v_fast_path"):
        pytest.skip("extension predates the tiled V quantizer")
    torch.manual_seed(23)
    q = torch.randn((1, sequence, heads, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    rotation_signs, rotation_mask = _mxfp8_rotation_tensors(q.device, 128, "auto", 42)

    tiled = _C.quantize_mxfp8(q, k, v, True, valid_kv_len, True, rotation_signs, rotation_mask)
    _C.set_mxfp8_v_fast_path(False)
    try:
        legacy = _C.quantize_mxfp8(q, k, v, True, valid_kv_len, True, rotation_signs, rotation_mask)
    finally:
        _C.set_mxfp8_v_fast_path(True)

    padded = (sequence + 63) // 64 * 64
    regions = {
        "value": (
            tiled[2].view(heads, padded, 128)[:, :valid_kv_len],
            legacy[2].view(heads, padded, 128)[:, :valid_kv_len],
        ),
        "value_scale": (
            tiled[5].view(heads, padded // 32, 128)[:, :, :valid_kv_len],
            legacy[5].view(heads, padded // 32, 128)[:, :, :valid_kv_len],
        ),
        "value_mean": (tiled[6], legacy[6]),
    }
    for label, (actual, expected) in regions.items():
        assert actual.shape == expected.shape
        torch.testing.assert_close(
            actual.contiguous(),
            expected.contiguous(),
            rtol=0,
            atol=0,
            msg=f"{label} diverged from the legacy V quantizer",
        )


@pytest.mark.parametrize(
    ("heads", "sequence", "valid_kv_len"),
    [(1, 129, 129), (2, 193, 193), (40, 512, 301)],
)
def test_hnd16_qk_fast_path_matches_generic(heads, sequence, valid_kv_len):
    """The head-major HND16 Q/K kernel must be bit-identical to the generic one."""
    if not hasattr(_C, "set_mxfp8_qk_fast_path"):
        pytest.skip("extension predates the HND16 Q/K fast path")
    torch.manual_seed(29)
    q = torch.randn((1, heads, sequence, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    rotation_signs, rotation_mask = _mxfp8_rotation_tensors(q.device, 128, "auto", 42)

    fast = _C.quantize_mxfp8(q, k, v, False, valid_kv_len, True, rotation_signs, rotation_mask)
    _C.set_mxfp8_qk_fast_path(False)
    try:
        generic = _C.quantize_mxfp8(q, k, v, False, valid_kv_len, True, rotation_signs, rotation_mask)
    finally:
        _C.set_mxfp8_qk_fast_path(True)

    padded = (sequence + 63) // 64 * 64
    regions = {
        "query": (fast[0].view(heads, padded, 128)[:, :sequence], generic[0].view(heads, padded, 128)[:, :sequence]),
        "key": (
            fast[1].view(heads, padded, 128)[:, :valid_kv_len],
            generic[1].view(heads, padded, 128)[:, :valid_kv_len],
        ),
        "query_scale": (
            fast[3].view(heads, 4, padded)[:, :, :sequence],
            generic[3].view(heads, 4, padded)[:, :, :sequence],
        ),
        "key_scale": (
            fast[4].view(heads, 4, padded)[:, :, :valid_kv_len],
            generic[4].view(heads, 4, padded)[:, :, :valid_kv_len],
        ),
    }
    for label, (actual, expected) in regions.items():
        assert actual.shape == expected.shape
        torch.testing.assert_close(
            actual.contiguous(),
            expected.contiguous(),
            rtol=0,
            atol=0,
            msg=f"{label} diverged from the generic path",
        )
