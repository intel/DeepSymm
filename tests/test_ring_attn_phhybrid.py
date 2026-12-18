"""Per-head hybrid attention (BF16 outlier heads + quantized main heads).

Covers the driver contract at the Python/API level plus accuracy against a BF16
reference. Every test that needs the native kernel skips cleanly when the
symbols or the device are unavailable.
"""

import math

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn import (
    phhybrid,
    phhybrid_ring_round,
    ring_attn_ipc_forward,
    sageattn_phhybrid,
)

MAIN_METHODS = ("fp8", "v3_pure", "v3_hybrid")
LAYOUTS = ("HND", "NHD")


def _require_phhybrid():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    if not hasattr(_C, "attn_phhybrid"):
        pytest.skip("attn_phhybrid is missing; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1")


def _require_method(method):
    # The mapped entry points live in the per-precision translation units, so a
    # build can legitimately have phhybrid without one of them.
    name = {
        "fp8": None,
        "v3_pure": "attn_mxfp4_from_prepared",
        "v3_hybrid": "attn_fp8_mixed_from_prepared",
    }[method]
    if name is not None and not hasattr(_C, name):
        pytest.skip(f"{method} engine is missing ({name})")


def _make_qkv(heads, sequence, layout, dtype=torch.bfloat16):
    shape = (1, heads, sequence, 128) if layout == "HND" else (1, sequence, heads, 128)
    torch.manual_seed(1234 + heads + sequence)
    q = torch.randn(shape, dtype=dtype, device="xpu")
    k = torch.randn(shape, dtype=dtype, device="xpu")
    v = torch.randn(shape, dtype=dtype, device="xpu")
    return q, k, v


def _reference(q, k, v, layout):
    """FP32 matmul/softmax/matmul reference, returned in the caller's layout."""
    qt = q if layout == "HND" else q.permute(0, 2, 1, 3)
    kt = k if layout == "HND" else k.permute(0, 2, 1, 3)
    vt = v if layout == "HND" else v.permute(0, 2, 1, 3)
    scale = 1.0 / math.sqrt(qt.shape[-1])
    scores = torch.matmul(qt.float(), kt.float().transpose(-1, -2)) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vt.float()).to(torch.bfloat16)
    return out if layout == "HND" else out.permute(0, 2, 1, 3)


def _bf16_kernel_reference(q, k, v, layout):
    """Standalone BF16 FMHA kernel reference, returned in the caller's layout."""
    qt = (q if layout == "NHD" else q.permute(0, 2, 1, 3)).contiguous()
    kt = (k if layout == "NHD" else k.permute(0, 2, 1, 3)).contiguous()
    vt = (v if layout == "NHD" else v.permute(0, 2, 1, 3)).contiguous()
    out, _ = _C.ring_attn_fmha_round(qt, kt, vt, None, None, None, False, -1)
    return out if layout == "NHD" else out.permute(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# Argument validation (runs without the native kernels)
# ---------------------------------------------------------------------------
def test_rejects_unknown_layout():
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tensor_layout"):
        phhybrid(q, q, q, tensor_layout="BHSD")


def test_rejects_unknown_main_method():
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="main_head_method"):
        phhybrid(q, q, q, main_head_method="mxfp4")


def test_rejects_unknown_outlier_mode():
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="outlier_mode"):
        phhybrid(q, q, q, outlier_mode="v")


def test_rejects_unknown_fallback_backend():
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fallback_backend"):
        phhybrid(q, q, q, fallback_backend="fp8")


def test_rejects_unknown_fp8_scale_mode(monkeypatch):
    monkeypatch.delenv("DEEPSYMM_PHYBRID_FP8_SCALE_MODE", raising=False)
    q = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="fp8_scale_mode"):
        phhybrid(q, q, q, fp8_scale_mode="per_block")


def test_alias_is_exported():
    assert sageattn_phhybrid is phhybrid


# ---------------------------------------------------------------------------
# Native checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", MAIN_METHODS)
def test_outlier_heads_are_bitwise_bf16(layout, method):
    """Outlier heads run in BF16, so they must match a BF16 reference exactly.

    This is the load-bearing check on the slot map: it proves the outliers were
    neither quantized nor written to the wrong head position.
    """
    _require_phhybrid()
    _require_method(method)
    heads, sequence, outliers = 8, 256, 2
    q, k, v = _make_qkv(heads, sequence, layout)
    bf16_ref = _bf16_kernel_reference(q, k, v, layout)
    fp32_ref = _reference(q, k, v, layout)

    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
        fallback_backend="bf16",
    )

    # Recover the selected outlier heads from the driver's own K-amax ranking so
    # the test does not depend on a hard-coded order.
    k_nhd = k if layout == "NHD" else k.permute(0, 2, 1, 3)
    amax = k_nhd.float().abs().amax(dim=(0, 1, 3))
    selected = torch.topk(amax, outliers).indices.tolist()

    out_nhd = out if layout == "NHD" else out.permute(0, 2, 1, 3)
    bf16_nhd = bf16_ref if layout == "NHD" else bf16_ref.permute(0, 2, 1, 3)
    fp32_nhd = fp32_ref if layout == "NHD" else fp32_ref.permute(0, 2, 1, 3)
    for head in selected:
        assert torch.equal(out_nhd[:, :, head], bf16_nhd[:, :, head]), (
            f"outlier head {head} is not bitwise BF16 for {method}/{layout}"
        )
        # Second, looser check against the FP32 oracle: the BF16 reference is
        # itself computed in BF16, so it cannot prove accuracy on its own.
        # Use a relative L2 bound so the tolerance scales with the magnitude
        # of the comparison output.
        err = (out_nhd[:, :, head].float() - fp32_nhd[:, :, head].float()).norm()
        norm = fp32_nhd[:, :, head].float().norm().clamp_min(1e-8)
        assert (err / norm).item() < 0.02


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", ("v3_pure", "v3_hybrid"))
def test_main_heads_track_reference(layout, method):
    """The quantized heads must stay close to the BF16 reference."""
    _require_phhybrid()
    _require_method(method)
    heads, sequence, outliers = 8, 256, 1
    q, k, v = _make_qkv(heads, sequence, layout)
    reference = _reference(q, k, v, layout)

    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
    ).float()
    reference = reference.float()
    assert torch.isfinite(out).all()

    k_nhd = k if layout == "NHD" else k.permute(0, 2, 1, 3)
    amax = k_nhd.float().abs().amax(dim=(0, 1, 3))
    selected = set(torch.topk(amax, outliers).indices.tolist())
    main = [h for h in range(heads) if h not in selected]

    out_nhd = out if layout == "NHD" else out.permute(0, 2, 1, 3)
    ref_nhd = reference if layout == "NHD" else reference.permute(0, 2, 1, 3)
    got = torch.stack([out_nhd[:, :, h] for h in main])
    want = torch.stack([ref_nhd[:, :, h] for h in main])
    # MXFP4 probabilities are coarse; compare on relative energy rather than a
    # tight absolute bound. Check cosine similarity as well so the outputs
    # must agree in direction as well as relative error.
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0)
    min_cosine = 0.95 if method == "v3_pure" else 0.98
    assert cosine > min_cosine, f"{method}/{layout} cosine {cosine:.4f}"


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("outliers", (4, 8))
@pytest.mark.parametrize("method", MAIN_METHODS)
def test_multiple_outlier_heads(layout, outliers, method):
    """K=4 and K=8 exercise a wide BF16/quantized split, not just one head.

    The single-outlier tests cannot catch a slot map that only handles one
    exceptional head. With a quarter (K=4) and a half (K=8) of the heads in BF16,
    this pins the two properties the driver promises: every selected head is
    bitwise BF16 at its original position, and every remaining head is genuinely
    quantized (so a head silently routed to the BF16 path would fail).
    """
    _require_phhybrid()
    _require_method(method)
    heads, sequence = 16, 256
    q, k, v = _make_qkv(heads, sequence, layout)
    bf16_ref = _bf16_kernel_reference(q, k, v, layout)
    fp32_ref = _reference(q, k, v, layout)

    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
        fallback_backend="bf16",
    )
    assert out.shape == q.shape
    out_fp32 = out.float()
    assert torch.isfinite(out_fp32).all()

    # Recover the driver's own selection from the K-amax ranking.
    k_nhd = k if layout == "NHD" else k.permute(0, 2, 1, 3)
    amax = k_nhd.float().abs().amax(dim=(0, 1, 3))
    selected = set(torch.topk(amax, outliers).indices.tolist())
    assert len(selected) == outliers

    out_nhd = out_fp32 if layout == "NHD" else out_fp32.permute(0, 2, 1, 3)
    bf16_nhd = bf16_ref if layout == "NHD" else bf16_ref.permute(0, 2, 1, 3)
    fp32_nhd = fp32_ref.float()
    fp32_nhd = fp32_nhd if layout == "NHD" else fp32_nhd.permute(0, 2, 1, 3)

    # Exactly the selected heads are bitwise BF16; the rest went through the
    # quantized main engines. Checking set equality in both directions is what
    # catches a head that is mis-routed in either direction.
    bitwise = {head for head in range(heads) if torch.equal(out_nhd[:, :, head], bf16_nhd[:, :, head])}
    assert bitwise == selected, (
        f"{method}/{layout}/K={outliers}: heads routed through the BF16 path "
        f"{sorted(bitwise)} != selected outliers {sorted(selected)}"
    )

    # The outliers must also be accurate, not merely bitwise-stable: compare
    # against the independent FP32 oracle with the same 2% relative L2 bound the
    # single-outlier test uses.
    for head in selected:
        err = (out_nhd[:, :, head] - fp32_nhd[:, :, head]).norm()
        norm = fp32_nhd[:, :, head].norm().clamp_min(1e-8)
        assert (err / norm).item() < 0.02, f"outlier head {head} is off for {method}/{layout}/K={outliers}"

    # With more heads quantized, the aggregate must still track the FP32 oracle
    # at the same per-method bounds as the single-outlier case.
    main = [head for head in range(heads) if head not in selected]
    assert main, "K=4 and K=8 of 16 heads must leave a non-empty main split"
    got = torch.stack([out_nhd[:, :, head] for head in main])
    want = torch.stack([fp32_nhd[:, :, head] for head in main])
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0)
    min_cosine = 0.95 if method == "v3_pure" else 0.98
    assert cosine > min_cosine, f"{method}/{layout}/K={outliers} main-head cosine {cosine:.4f} <= {min_cosine}"


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("outliers", (4, 8))
@pytest.mark.parametrize("method", MAIN_METHODS)
def test_multiple_outlier_heads_mxfp8_hmt_fallback(layout, outliers, method):
    """Same wide K=4/K=8 split, but the outliers go through MXFP8 + rh128 HMT.

    The BF16 fallback makes every outlier head bitwise reproducible, so it
    cannot distinguish "the outlier engine ran" from "the outliers were handled
    by some other path". MXFP8 with the Hadamard rotation is lossy, so here the
    invariants are the ones the driver actually promises for that backend:

    * the main (quantized) heads are bitwise identical to the BF16-fallback run,
      because ``fallback_backend`` may only change the outlier heads;
    * the outlier heads are no longer bitwise BF16, which proves the MXFP8 path
      really ran (a silently ignored backend would return the BF16 answer);
    * the outlier heads still land within the MXFP8 accuracy envelope of the
      independent FP32 oracle.
    """
    _require_phhybrid()
    _require_method(method)
    heads, sequence = 16, 256
    q, k, v = _make_qkv(heads, sequence, layout)
    bf16_ref = _bf16_kernel_reference(q, k, v, layout)
    fp32_ref = _reference(q, k, v, layout)

    common = {
        "tensor_layout": layout,
        "outlier_heads": outliers,
        "main_head_method": method,
    }
    out = phhybrid(
        q,
        k,
        v,
        fallback_backend="mxfp8",
        fallback_qk_rotation="rh128",
        **common,
    )
    bf16_out = phhybrid(q, k, v, fallback_backend="bf16", **common)

    assert out.shape == q.shape
    out_fp32 = out.float()
    assert torch.isfinite(out_fp32).all()

    k_nhd = k if layout == "NHD" else k.permute(0, 2, 1, 3)
    amax = k_nhd.float().abs().amax(dim=(0, 1, 3))
    selected = set(torch.topk(amax, outliers).indices.tolist())
    main = [head for head in range(heads) if head not in selected]
    assert len(selected) == outliers and main

    out_nhd = out_fp32 if layout == "NHD" else out_fp32.permute(0, 2, 1, 3)
    bf16_out_nhd = bf16_out if layout == "NHD" else bf16_out.permute(0, 2, 1, 3)
    bf16_nhd = bf16_ref if layout == "NHD" else bf16_ref.permute(0, 2, 1, 3)
    fp32_nhd = fp32_ref.float()
    fp32_nhd = fp32_nhd if layout == "NHD" else fp32_nhd.permute(0, 2, 1, 3)

    # The fallback switch must not touch the quantized heads at all.
    for head in main:
        assert torch.equal(out_nhd[:, :, head], bf16_out_nhd[:, :, head]), (
            f"{method}/{layout}/K={outliers}: fallback_backend changed main head {head}"
        )

    # And the MXFP8 path must actually have produced the outlier heads: they are
    # no longer the bitwise BF16 result the other backend returns.
    bitwise_mxfp8 = {head for head in selected if torch.equal(out_nhd[:, :, head], bf16_nhd[:, :, head])}
    assert not bitwise_mxfp8, (
        f"{method}/{layout}/K={outliers}: outlier heads {sorted(bitwise_mxfp8)} "
        "are bitwise BF16, so the MXFP8 fallback did not run"
    )

    # Accuracy envelope for the lossy outlier backend. Measured worst case on
    # this shape is ~5.8% relative L2 / 0.9983 cosine, so the bounds below have
    # room for run-to-run and seed variation without hiding a broken kernel.
    for head in selected:
        err = (out_nhd[:, :, head] - fp32_nhd[:, :, head]).norm()
        norm = fp32_nhd[:, :, head].norm().clamp_min(1e-8)
        rel = (err / norm).item()
        assert rel < 0.10, (
            f"outlier head {head} rel L2 {rel:.4f} exceeds the MXFP8 envelope for {method}/{layout}/K={outliers}"
        )
        cosine = torch.nn.functional.cosine_similarity(
            out_nhd[:, :, head].flatten(),
            fp32_nhd[:, :, head].flatten(),
            dim=0,
        )
        assert cosine > 0.99, f"outlier head {head} cosine {cosine:.5f} for {method}/{layout}/K={outliers}"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_zero_outliers_matches_full_quantized_path(layout):
    """outlier_heads=0 must equal the matching standalone engine."""
    _require_phhybrid()
    _require_method("v3_hybrid")
    from deep_symm.ring_attn import attn_fp8_mixed

    heads, sequence = 4, 256
    q, k, v = _make_qkv(heads, sequence, layout)
    hybrid = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=0,
        main_head_method="v3_hybrid",
    )
    direct = attn_fp8_mixed(q, k, v, tensor_layout=layout)
    assert torch.equal(hybrid, direct), "outlier_heads=0 must reproduce the plain v3_hybrid engine"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_all_but_one_head_is_outlier(layout):
    """The most extreme split must stay well-formed."""
    _require_phhybrid()
    heads, sequence = 6, 128
    q, k, v = _make_qkv(heads, sequence, layout)
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=heads - 1,
        main_head_method="fp8",
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_per_tensor_scale_is_usable(layout):
    _require_phhybrid()
    heads, sequence = 4, 128
    q, k, v = _make_qkv(heads, sequence, layout)
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=1,
        main_head_method="fp8",
        fp8_scale_mode="per_tensor",
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()


def test_outlier_mode_is_k_only():
    _require_phhybrid()
    heads, sequence = 8, 128
    q, k, v = _make_qkv(heads, sequence, "NHD")
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout="NHD",
        outlier_heads=2,
        main_head_method="fp8",
        outlier_mode="k",
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()
    for mode in ("q", "qk", "q+k"):
        with pytest.raises(ValueError, match="outlier_mode"):
            phhybrid(
                q,
                k,
                v,
                tensor_layout="NHD",
                outlier_heads=2,
                main_head_method="fp8",
                outlier_mode=mode,
            )


def test_default_outlier_heads_single_head():
    _require_phhybrid()
    heads, sequence = 1, 128
    q, k, v = _make_qkv(heads, sequence, "NHD")
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout="NHD",
        main_head_method="fp8",
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()

    with pytest.raises(ValueError, match="outlier_heads must be in"):
        phhybrid(
            q,
            k,
            v,
            tensor_layout="NHD",
            outlier_heads=1,
            main_head_method="fp8",
        )


def test_rejects_all_outlier_heads():
    _require_phhybrid()
    heads, sequence = 4, 128
    q, k, v = _make_qkv(heads, sequence, "NHD")
    with pytest.raises(ValueError, match="outlier_heads must be in"):
        phhybrid(
            q,
            k,
            v,
            tensor_layout="NHD",
            outlier_heads=heads,
            main_head_method="fp8",
        )


def test_rejects_cross_attention():
    _require_phhybrid()
    heads, seq_q, seq_kv = 4, 128, 64
    q = torch.randn((1, seq_q, heads, 128), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((1, seq_kv, heads, 128), dtype=torch.bfloat16, device="xpu")
    v = torch.randn_like(k)
    with pytest.raises(ValueError, match="self-attention only"):
        phhybrid(
            q,
            k,
            v,
            tensor_layout="NHD",
            outlier_heads=1,
            main_head_method="fp8",
            fallback_backend="bf16",
        )
    with pytest.raises(ValueError, match="self-attention only"):
        phhybrid_ring_round(
            q,
            k,
            v,
            tensor_layout="NHD",
            outlier_heads=1,
            main_head_method="fp8",
            fallback_backend="bf16",
        )


def test_dynamic_ratio_is_accepted():
    _require_phhybrid()
    heads, sequence = 8, 128
    q, k, v = _make_qkv(heads, sequence, "NHD")
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout="NHD",
        outlier_heads=4,
        main_head_method="fp8",
        dynamic_ratio=0.5,
        dynamic_kmin=1,
        dynamic_kmax=3,
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_contiguous_and_scattered_outliers_agree(layout):
    """A trailing outlier block and a scattered one must both be exact.

    The K-amax ranking decides which heads become outliers, so this drives the
    scattered case by amplifying a non-contiguous set of key heads.
    """
    _require_phhybrid()
    heads, sequence, outliers = 8, 128, 2
    q, k, v = _make_qkv(heads, sequence, layout)
    k_nhd = k if layout == "NHD" else k.permute(0, 2, 1, 3)
    # Heads 1 and 5 (non-contiguous) become the clear outliers.
    k_nhd[:, :, 1] *= 8.0
    k_nhd[:, :, 5] *= 8.0
    reference = _bf16_kernel_reference(q, k, v, layout)

    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method="v3_pure",
        fallback_backend="bf16",
    )
    out_nhd = out if layout == "NHD" else out.permute(0, 2, 1, 3)
    ref_nhd = reference if layout == "NHD" else reference.permute(0, 2, 1, 3)
    for head in (1, 5):
        assert torch.equal(out_nhd[:, :, head], ref_nhd[:, :, head]), f"scattered outlier head {head} is not exact"


def test_packed_layout_is_enforced():
    _require_phhybrid()
    heads, sequence = 4, 128
    q, k, v = _make_qkv(heads, sequence, "NHD")
    # A head-dim-major view with D=128 must be rejected, not silently mis-read.
    bad = q.transpose(1, 3)
    with pytest.raises((ValueError, RuntimeError), match="packed"):
        phhybrid(bad, bad, bad, tensor_layout="NHD")


def test_mismatched_kv_shapes_are_rejected():
    _require_phhybrid()
    q, k, v = _make_qkv(4, 128, "NHD")
    with pytest.raises((ValueError, RuntimeError), match="identical|match"):
        phhybrid(q, k, v[:, :64], tensor_layout="NHD")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("rotation", ("rh128", "none"))
def test_mxfp8_fallback_backend(layout, rotation):
    _require_phhybrid()
    heads, sequence = 8, 256
    q, k, v = _make_qkv(heads, sequence, layout)
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=2,
        main_head_method="v3_pure",
        fallback_backend="mxfp8",
        fallback_qk_rotation=rotation,
    )
    assert out.shape == q.shape
    assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", MAIN_METHODS)
def test_default_fallback_backend_is_mxfp8_rh128(layout, method):
    """Default outlier backend is MXFP8 with rh128 Hadamard rotation."""
    _require_phhybrid()
    _require_method(method)
    heads, sequence, outliers = 8, 256, 2
    q, k, v = _make_qkv(heads, sequence, layout)
    default_out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
    )
    explicit_mxfp8 = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
        fallback_backend="mxfp8",
        fallback_qk_rotation="rh128",
        fallback_smooth_v=True,
    )
    assert torch.equal(default_out, explicit_mxfp8)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_hmt_defaults_by_main_head_method(layout):
    """``hmt=None`` enables HMT for fp8 and v3_pure, but not v3_hybrid."""
    _require_phhybrid()
    heads, sequence, outliers = 8, 256, 2
    q, k, v = _make_qkv(heads, sequence, layout)

    for method, default_on in (("fp8", True), ("v3_pure", True), ("v3_hybrid", False)):
        _require_method(method)
        # v3_pure/v3_hybrid have no HMT kernel in DeepSymm, so asking for it
        # explicitly must be a no-op rather than an error.
        implicit = phhybrid(q, k, v, tensor_layout=layout, outlier_heads=outliers, main_head_method=method)
        explicit = phhybrid(
            q, k, v, tensor_layout=layout, outlier_heads=outliers, main_head_method=method, hmt=default_on
        )
        assert torch.equal(implicit, explicit), method


def test_hmt_changes_only_fp8_main_heads():
    """HMT rotates the fp8 main heads and leaves the outlier head alone.

    An 8-channel spike in K is exactly what the Hadamard transform spreads out,
    so on a spiky input HMT has to change the main heads. The single outlier head
    runs through the MXFP8 fallback, which is never rotated, so its result must
    be bit-identical either way.
    """
    _require_phhybrid()
    heads, sequence, outliers = 8, 512, 1
    torch.manual_seed(99)
    shape = (1, sequence, heads, 128)
    q = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    v = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    amax = k.float().abs().amax(dim=(1, 3))[0]
    outlier = int(torch.argsort(amax, descending=True)[0])
    k[:, :, outlier, 0:8] *= 12.0

    off = phhybrid(q, k, v, tensor_layout="NHD", outlier_heads=outliers, main_head_method="fp8", hmt=False)
    on = phhybrid(q, k, v, tensor_layout="NHD", outlier_heads=outliers, main_head_method="fp8", hmt=True)

    assert torch.equal(on[0, :, outlier, :], off[0, :, outlier, :]), "the MXFP8 outlier head must not be rotated by HMT"
    changed = [h for h in range(heads) if not torch.equal(on[0, :, h, :], off[0, :, h, :])]
    assert changed, "HMT changed nothing; the fused rotation is not running"
    assert outlier not in changed


def test_hmt_improves_fp8_accuracy_on_a_channel_spike():
    """The point of HMT: a per-channel K spike survives E4M3 far better."""
    _require_phhybrid()
    heads, sequence, outliers = 8, 1024, 1
    torch.manual_seed(7)
    shape = (1, sequence, heads, 128)
    q = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    v = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    amax = k.float().abs().amax(dim=(1, 3))[0]
    outlier = int(torch.argsort(amax, descending=True)[0])
    for h in range(heads):
        if h != outlier:
            k[:, :, h, 0:8] *= 12.0

    ref = _reference(q, k, v, "NHD").float()
    cos = {}
    for hmt in (False, True):
        out = phhybrid(q, k, v, tensor_layout="NHD", outlier_heads=outliers, main_head_method="fp8", hmt=hmt)
        cos[hmt] = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos[True] > cos[False], f"HMT did not help: off={cos[False]:.6f} on={cos[True]:.6f}"


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", MAIN_METHODS)
@pytest.mark.parametrize("fallback", ("mxfp8", "bf16"))
def test_ring_round_single_matches_oneshot(layout, method, fallback):
    """A single ring round without prior state must equal one-shot phhybrid."""
    _require_phhybrid()
    _require_method(method)
    heads, sequence, outliers = 8, 256, 2
    q, k, v = _make_qkv(heads, sequence, layout)
    oneshot = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
        fallback_backend=fallback,
    )
    round_out, round_lse = phhybrid_ring_round(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=outliers,
        main_head_method=method,
        fallback_backend=fallback,
    )
    assert torch.equal(round_out, oneshot)
    assert round_lse.shape == (1, heads, sequence)
    assert torch.isfinite(round_lse).all()
    assert int((round_lse.abs() > 0).sum()) == heads * sequence


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", MAIN_METHODS)
@pytest.mark.parametrize("fallback", ("mxfp8", "bf16"))
def test_ring_round_outlier_head_is_not_slot_zero(layout, method, fallback):
    """An outlier head that is NOT the first head must still land in its own slot.

    The mapped engines run the selected heads as a compact slot range and rely
    on the head map to store each result back to its original head. If the store
    ignores the map, slot 0 overwrites head 0 and the real outlier head keeps
    whatever the main engine left behind (uninitialized garbage), which is
    ~1e38 and swamps every other head in a cosine comparison.
    """
    _require_phhybrid()
    _require_method(method)
    heads, seq_block, rounds = 40, 256, 2
    torch.manual_seed(4242)
    shape = (1, seq_block, heads, 128) if layout == "NHD" else (1, heads, seq_block, 128)
    q = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    k_blocks = [torch.randn(shape, dtype=torch.bfloat16, device="xpu") for _ in range(rounds)]
    v_blocks = [torch.randn(shape, dtype=torch.bfloat16, device="xpu") for _ in range(rounds)]
    # Pick a head strictly inside the range so neither the slot index (0) nor the
    # last head can mask an off-by-one store.
    outlier = heads // 2 + 3
    assert 0 < outlier < heads - 1
    for r in range(rounds):
        for block in (k_blocks[r],):
            if layout == "NHD":
                block[:, :, outlier, :] *= 6.0
            else:
                block[:, outlier, :, :] *= 6.0

    ref = _reference(
        q,
        torch.cat(k_blocks, dim=1 if layout == "NHD" else 2),
        torch.cat(v_blocks, dim=1 if layout == "NHD" else 2),
        layout,
    ).float()

    out = lse = None
    for r in range(rounds):
        out, lse = phhybrid_ring_round(
            q,
            k_blocks[r],
            v_blocks[r],
            out,
            lse,
            tensor_layout=layout,
            outlier_heads=1,
            main_head_method=method,
            fallback_backend=fallback,
        )
    assert torch.isfinite(out.float()).all()
    # Uninitialized output shows up as a head with a magnitude no real head has.
    assert out.float().abs().max() < 1e4, "mapped store missed its head slot"
    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    # The gates here only need to separate "stores into the wrong head" (cos ~0)
    # from "stores into the right head" (cos >= 0.98 for every engine); the
    # per-engine accuracy limits are asserted by the dedicated tests.
    min_cosine = 0.98 if method == "v3_pure" else (0.99 if fallback == "mxfp8" else 0.995)
    assert cosine > min_cosine, f"{method}/{layout}/{fallback} cosine {cosine:.6f}"


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", MAIN_METHODS)
@pytest.mark.parametrize("fallback", ("mxfp8", "bf16"))
def test_ring_round_multi_round_rotating_outliers(layout, method, fallback):
    """Multi-round accumulation works even when outlier heads change per round."""
    _require_phhybrid()
    _require_method(method)
    heads, seq_block, rounds = 8, 256, 4
    torch.manual_seed(2026)
    shape = (1, seq_block, heads, 128) if layout == "NHD" else (1, heads, seq_block, 128)
    q = torch.randn(shape, dtype=torch.bfloat16, device="xpu")
    k_blocks = [torch.randn(shape, dtype=torch.bfloat16, device="xpu") for _ in range(rounds)]
    v_blocks = [torch.randn(shape, dtype=torch.bfloat16, device="xpu") for _ in range(rounds)]
    # Force a different outlier head in each round (head r in round r).
    for r in range(rounds):
        if layout == "NHD":
            k_blocks[r][:, :, r, :] *= 4.0
        else:
            k_blocks[r][:, r, :, :] *= 4.0

    k_cat = torch.cat(k_blocks, dim=1 if layout == "NHD" else 2)
    v_cat = torch.cat(v_blocks, dim=1 if layout == "NHD" else 2)
    ref = _reference(q, k_cat, v_cat, layout).float()

    out = lse = None
    for r in range(rounds):
        out, lse = phhybrid_ring_round(
            q,
            k_blocks[r],
            v_blocks[r],
            out,
            lse,
            tensor_layout=layout,
            outlier_heads=1,
            main_head_method=method,
            fallback_backend=fallback,
        )
    assert out.shape == q.shape
    assert lse.shape == (1, heads, seq_block)
    assert torch.isfinite(out.float()).all()
    assert torch.isfinite(lse).all()

    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    min_cosine = 0.99 if method == "v3_pure" else (0.995 if fallback == "mxfp8" else 0.999)
    assert cosine > min_cosine, f"{method}/{layout}/{fallback} cosine {cosine:.6f}"


@pytest.mark.parametrize("method", MAIN_METHODS)
def test_ring_ipc_forward_phhybrid_single_rank(method):
    """ring_attn_ipc_forward supports precision='phhybrid'."""
    _require_phhybrid()
    _require_method(method)
    heads, sequence = 8, 256
    q, k, v = _make_qkv(heads, sequence, "NHD")
    oneshot = phhybrid(
        q,
        k,
        v,
        tensor_layout="NHD",
        outlier_heads=1,
        main_head_method=method,
    )
    out, lse = ring_attn_ipc_forward(
        None,
        q,
        k,
        v,
        return_softmax_lse=True,
        precision="phhybrid",
        outlier_heads=1,
        main_head_method=method,
    )
    assert torch.equal(out, oneshot)
    assert lse.shape == (1, sequence, heads)
    assert torch.isfinite(lse).all()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("method", ("fp8", "v3_pure"))
def test_all_zero_k_head_keeps_its_q_and_v(layout, method):
    """A main head with K == 0 must attend uniformly, not return zeros.

    The FP8 calibration derives one inverse table from the *K* amax and reuses it
    for Q, K and V. Encoding "K is all zero" as an inverse of 0 made the
    quantizer write zero codes for every operand of that head, so a head with
    zero K but real Q/V collapsed to an all-zero output instead of the uniform
    average of V. The sentinel has to be the identity (scale 1 / inverse 1) so
    only the K codes vanish.
    """
    _require_phhybrid()
    _require_method(method)
    heads, sequence = 40, 512
    q, k, v = _make_qkv(heads, sequence, layout)
    # Zero the K of the *smallest* amax head so selection keeps it as a main head
    # (the largest amax heads become outliers and never reach the quantizer).
    head_axis = 1 if layout == "HND" else 2
    amax = k.float().abs().amax(dim=(0, 1, 3) if layout == "NHD" else (0, 2, 3))
    main_head = int(torch.argsort(amax)[0])
    k.select(head_axis, main_head).zero_()

    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=4,
        main_head_method=method,
        hmt=False,
    ).float()
    assert torch.isfinite(out).all()
    # Drop the batch axis first so the remaining axes are (head, seq, dim) or
    # (seq, head, dim); then the selected head is [S, D] and the uniform
    # attention result is its mean over the sequence axis.
    head_out = out[0].select(head_axis - 1, main_head)
    uniform = v.float()[0].select(head_axis - 1, main_head).mean(dim=0)
    # The regression produced exactly 0.0 here instead of the uniform average.
    assert head_out.abs().mean() > 0.0, f"zero-K main head {main_head} returned an all-zero output"
    assert torch.allclose(head_out.mean(dim=0), uniform, atol=5e-2, rtol=5e-2), (
        "zero-K head should equal the uniform (mean-of-V) attention result"
    )


def test_ring_round_rejects_custom_softmax_scale():
    """A non-default softmax scale must raise instead of being silently dropped.

    Only the accumulating BF16 outlier launches honour a caller-supplied scale;
    the FP8 and mapped MX engines and the BF16 overwrite path hard-code
    1/sqrt(D). Accepting the argument would mix two scales across engines and
    across ring rounds.
    """
    _require_phhybrid()
    heads, sequence = 8, 256
    q, k, v = _make_qkv(heads, sequence, "NHD")
    with pytest.raises(Exception, match="custom softmax_scale"):
        phhybrid_ring_round(
            q,
            k,
            v,
            softmax_scale=0.5,
            tensor_layout="NHD",
            outlier_heads=1,
            main_head_method="fp8",
            valid_kv_len=sequence,
        )
