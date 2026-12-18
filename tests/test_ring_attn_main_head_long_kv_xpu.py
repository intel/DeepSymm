"""Main-head long-KV checks for phhybrid's v3_pure path.

phhybrid's main heads go through ``attn_mxfp4_fwd_mapped``, whose K / V buffers
never leave the call. From 512 keys with BF16 scores that path now stores K / V
as the register images of the long-KV loads, like the one-call ``attn_mxfp4``
entry. These tests pin the two properties that make it safe:

* with HMT off, the main heads are bit-equal to running the one-call entry on
  the gathered main heads (both use the same image layout and kernels);
* the image layout is bit-equal to the prepared layout it replaces, with and
  without HMT, merge/LSE and the two-panel trips (``DEEPSYMM_SAGE_V3_KV_IMAGE``
  selects the layout on the internal path).

The default score mode is also pinned to BF16 here, with the FP32 score mode
still reachable through ``DEEPSYMM_SAGE_V3_BF16_SCORES=0``.
"""

import pytest
import torch

from deep_symm import _C
from deep_symm.ring_attn.mxfp4 import attn_mxfp4
from deep_symm.ring_attn.phhybrid import phhybrid, phhybrid_ring_round

_LAYOUTS = ("HND", "NHD")


@pytest.fixture(scope="module", autouse=True)
def native_mxfp4():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    if not hasattr(_C, "attn_mxfp4") or not hasattr(_C, "attn_phhybrid"):
        pytest.skip("DeepSymm was built without ring attention/phhybrid")


def _make_qkv(heads, sequence, layout, seed):
    g = torch.Generator().manual_seed(seed)
    shape = (1, heads, sequence, 128) if layout == "HND" else (1, sequence, heads, 128)
    return tuple(torch.randn(shape, generator=g).to(torch.bfloat16).to("xpu") for _ in range(3))


def _main_heads(k, layout, outliers):
    k_nhd = k if layout == "NHD" else k.transpose(1, 2)
    amax = k_nhd.float().abs().amax(dim=(0, 1, 3))
    selected = set(torch.topk(amax, outliers).indices.tolist())
    heads = k_nhd.shape[2]
    return [h for h in range(heads) if h not in selected]


def _gather(t, heads, layout):
    return t.index_select(1 if layout == "HND" else 2, torch.tensor(heads, device=t.device)).contiguous()


def _run_phhybrid(q, k, v, layout, sequence, *, hmt, pair, image, monkeypatch):
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_PAIR", "1" if pair else "0")
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_KV_IMAGE", "1" if image else "0")
    # Keep the fixed-count outlier selection regardless of a developer's shell.
    monkeypatch.delenv("DEEPSYMM_PHYBRID_DYNAMIC_RATIO", raising=False)
    monkeypatch.delenv("DEEPSYMM_PHYBRID_DYNAMIC_KMIN", raising=False)
    monkeypatch.delenv("DEEPSYMM_PHYBRID_DYNAMIC_KMAX", raising=False)
    out = phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        outlier_heads=1,
        main_head_method="v3_pure",
        hmt=hmt,
        fallback_backend="bf16",
    )
    torch.xpu.synchronize()
    return out


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("sequence", [512, 1024, 4096])
def test_main_heads_match_one_call_image(sequence, layout, pair, monkeypatch):
    # HMT off: the gathered main heads through the one-call image path are the
    # same quantizer bytes, the same fixed-max/pair kernels and the same O
    # placement, so the whole tensor must be bit-equal, not just close.
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_KV_IMAGE", "1")
    q, k, v = _make_qkv(8, sequence, layout, seed=1200 + sequence)
    out = _run_phhybrid(q, k, v, layout, sequence, hmt=False, pair=pair, image=True, monkeypatch=monkeypatch)
    main = _main_heads(k, layout, 1)
    direct = attn_mxfp4(
        _gather(q, main, layout),
        _gather(k, main, layout),
        _gather(v, main, layout),
        tensor_layout=layout,
    )
    torch.xpu.synchronize()
    assert torch.equal(out[(slice(None), main) if layout == "HND" else (slice(None), slice(None), main)], direct)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("hmt", [False, True])
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("sequence", [512, 1024])
def test_main_heads_image_matches_prepared(sequence, layout, hmt, pair, monkeypatch):
    # The image layout only moves the same codes to the load-image offsets, and
    # HMT's K launch has its own image variant; both layouts must produce the
    # same O (and the same LSE in the ring round, exercised by phhybrid).
    q, k, v = _make_qkv(8, sequence, layout, seed=1300 + sequence)
    image = _run_phhybrid(q, k, v, layout, sequence, hmt=hmt, pair=pair, image=True, monkeypatch=monkeypatch)
    prepared = _run_phhybrid(q, k, v, layout, sequence, hmt=hmt, pair=pair, image=False, monkeypatch=monkeypatch)
    torch.xpu.synchronize()
    assert torch.equal(image, prepared)


def test_default_score_mode_is_bf16(monkeypatch):
    sequence, heads = 4096, 2
    q, k, v = _make_qkv(heads, sequence, "HND", seed=1400)
    monkeypatch.delenv("DEEPSYMM_SAGE_V3_BF16_SCORES", raising=False)
    default = attn_mxfp4(q, k, v)
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    bf16 = attn_mxfp4(q, k, v)
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "0")
    fp32 = attn_mxfp4(q, k, v)
    torch.xpu.synchronize()
    assert torch.equal(default, bf16)
    # The two score modes have different kernels; sharing them would hide the
    # default regression in the equality above.
    assert not torch.equal(default, fp32)


def _reference(q, k, v, layout):
    qt = q if layout == "HND" else q.transpose(1, 2)
    kt = k if layout == "HND" else k.transpose(1, 2)
    vt = v if layout == "HND" else v.transpose(1, 2)
    scores = torch.matmul(qt.float(), kt.float().transpose(-1, -2)) / (128**0.5)
    out = torch.matmul(torch.softmax(scores, dim=-1), vt.float()).to(torch.bfloat16)
    return out if layout == "HND" else out.transpose(1, 2)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("hmt", [False, True])
@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("block", [512, 1024])
def test_main_heads_ring_merge_image(block, layout, hmt, pair, monkeypatch):
    # A second ring round merges into a running O/LSE: the image-layout mapped
    # path must survive the merge epilogue, the compact `head_map` store and
    # the fixed-max/pair kernels at long KV. K/V blocks differ between rounds,
    # so the outlier set may rotate exactly as in a real ring.
    heads, rounds = 8, 2
    q, _, _ = _make_qkv(heads, block, layout, seed=1500 + block)
    blocks = [_make_qkv(heads, block, layout, seed=1510 + block + r) for r in range(rounds)]
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_BF16_SCORES", "1")
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_PAIR", "1" if pair else "0")
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_KV_IMAGE", "1")
    out = lse = None
    for r in range(rounds):
        _, k, v = blocks[r]
        out, lse = phhybrid_ring_round(
            q,
            k,
            v,
            out,
            lse,
            tensor_layout=layout,
            outlier_heads=1,
            main_head_method="v3_pure",
            hmt=hmt,
            fallback_backend="bf16",
        )
        torch.xpu.synchronize()
    seq_dim = 2 if layout == "HND" else 1
    k_all = torch.cat([block[1] for block in blocks], dim=seq_dim)
    v_all = torch.cat([block[2] for block in blocks], dim=seq_dim)
    ref = _reference(q, k_all, v_all, layout).float()
    got = out.float()
    assert torch.isfinite(got).all()
    assert torch.isfinite(lse).all()
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    # MXFP4 probabilities are coarse; the phhybrid reference tests use 0.95
    # for this engine. The image and prepared layouts produce the same bits
    # here, so this bound is about the merge arithmetic, not the layout.
    assert cosine > 0.95, f"main-head ring merge image cosine {cosine:.4f}"

    # The merge arithmetic must not depend on which K/V byte layout the
    # internal path used: rerun both rounds on the prepared layout and compare
    # O and the running LSE bit for bit.
    monkeypatch.setenv("DEEPSYMM_SAGE_V3_KV_IMAGE", "0")
    prepared_out = prepared_lse = None
    for r in range(rounds):
        _, k, v = blocks[r]
        prepared_out, prepared_lse = phhybrid_ring_round(
            q,
            k,
            v,
            prepared_out,
            prepared_lse,
            tensor_layout=layout,
            outlier_heads=1,
            main_head_method="v3_pure",
            hmt=hmt,
            fallback_backend="bf16",
        )
        torch.xpu.synchronize()
    assert torch.equal(out, prepared_out)
    assert torch.equal(lse, prepared_lse)
