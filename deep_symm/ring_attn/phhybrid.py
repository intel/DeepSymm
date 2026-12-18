"""Per-head hybrid attention: BF16 outlier heads + quantized main heads.

The head axis is split at runtime. The ``outlier_heads`` heads with the largest
K amax stay in BF16, because a hot key head spikes the softmax in a way that
E4M3 (and far more so E2M1) Q/K cannot represent. The remaining ``H - K`` main
heads run through a quantized attention engine chosen by
``main_head_method``.

Both halves write into one output tensor, so no gather, staging tensor, or
host-side recombine is needed. Outlier heads may be any subset of ``[0, H)``;
they are not restricted to a trailing range.
"""

from __future__ import annotations

import os
from typing import Literal

import torch

from deep_symm import _C
from .quantization import _rotation_mask, _rotation_signs

_HAS_PHYBRID = hasattr(_C, "attn_phhybrid")
_HAS_MXFP8 = hasattr(_C, "sage_v2")

_MAIN_METHODS = ("fp8", "v3_pure", "v3_hybrid")
# HMT is enabled by default for fp8 and v3_pure only.
_HMT_DEFAULT_ON = ("fp8", "v3_pure")
_OUTLIER_MODES = ("k",)
_FALLBACK_BACKENDS = ("bf16", "mxfp8")
_FP8_SCALE_MODES = ("per_head", "per_tensor")
_LAYOUTS = ("HND", "NHD")


def _resolve_hmt(hmt: bool | None, main_head_method: str) -> bool:
    """Resolve the per-call HMT flag against the per-method defaults.

    ``None`` means "the method's default": enabled for ``fp8`` and ``v3_pure``,
    disabled for ``v3_hybrid``. ``DEEPSYMM_PHYBRID_HMT`` overrides the per-call
    value.
    """
    if hmt is not None and not isinstance(hmt, bool):
        raise ValueError(f"hmt must be a bool or None, got {hmt!r}")
    env = os.environ.get("DEEPSYMM_PHYBRID_HMT", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    if hmt is None:
        return main_head_method in _HMT_DEFAULT_ON
    return hmt


# Optional relative-threshold outlier selection. Instead of always keeping a
# fixed count, keep only the heads whose score exceeds
# DEEPSYMM_PHYBRID_DYNAMIC_RATIO * max(score), clamped to
# [DEEPSYMM_PHYBRID_DYNAMIC_KMIN, DEEPSYMM_PHYBRID_DYNAMIC_KMAX] so a call
# neither drops every outlier head nor exceeds the budget. Scale-free: no need
# to know the amax range in advance. Set the ratio to 0 (or unset) for the
# fixed-count path.
def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    if raw in ("", "0"):
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return default if raw == "" else int(raw)


_DYNAMIC_RATIO = _env_float("DEEPSYMM_PHYBRID_DYNAMIC_RATIO", None)
_DYNAMIC_KMIN = _env_int("DEEPSYMM_PHYBRID_DYNAMIC_KMIN", 2)
_DYNAMIC_KMAX = _env_int("DEEPSYMM_PHYBRID_DYNAMIC_KMAX", 8)


def _require_native(name: str) -> None:
    if not hasattr(_C, name):
        raise RuntimeError(f"DeepSymm was built without {name}; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1")


def _validate_layout(tensor: torch.Tensor, tensor_layout: str) -> None:
    """Reject anything the kernel would read with the wrong pitch."""
    heads, sequence = (
        (tensor.shape[2], tensor.shape[1]) if tensor_layout == "NHD" else (tensor.shape[1], tensor.shape[2])
    )
    head_dim = tensor.shape[3]
    if tensor_layout == "NHD":
        expected = (sequence * heads * head_dim, heads * head_dim, head_dim, 1)
    else:
        expected = (heads * sequence * head_dim, sequence * head_dim, head_dim, 1)
    if tuple(tensor.stride()[1:]) != expected[1:]:
        raise ValueError(
            f"Q/K/V must use packed {tensor_layout} layout; got strides {tuple(tensor.stride())}, expected {expected}"
        )


def phhybrid(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: Literal["HND", "NHD"] = "HND",
    outlier_heads: int | None = None,
    main_head_method: Literal["fp8", "v3_pure", "v3_hybrid"] = "fp8",
    fp8_scale_mode: Literal["per_head", "per_tensor"] = "per_head",
    outlier_mode: Literal["k"] = "k",
    *,
    dynamic_ratio: float | None = None,
    dynamic_kmin: int | None = None,
    dynamic_kmax: int | None = None,
    fallback_backend: Literal["bf16", "mxfp8"] = "mxfp8",
    fallback_qk_rotation: Literal["rh128", "none"] = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool | None = None,
) -> torch.Tensor:
    """Run per-head hybrid attention.

    Q, K and V must be packed BF16 tensors in the same layout, batch, head
    count and sequence length, with ``D=128`` and ``B=1``. HND is
    ``[1, H, S, 128]``; NHD is ``[1, S, H, 128]``. This entry point supports
    self-attention only; cross-attention (``Sq != Skv``) is not supported.

    ``outlier_heads`` selects how many outlier heads are routed to
    ``fallback_backend``. It defaults to 1 when ``H > 1`` and 0 when ``H == 1``,
    and must satisfy ``0 <= outlier_heads < H``; the all-outlier configuration
    is not supported. Selection is K-amax only (``outlier_mode="k"``); the
    former Q-amax / QK selectors were removed because K-amax is the deployed
    selector. The rest use ``main_head_method``:

    * ``"fp8"`` -- E4M3 attention. ``fp8_scale_mode="per_head"`` (default)
      gives each main head its own K-calibrated scale; ``"per_tensor"`` shares
      one scale across the main heads. K's amax seeds Q, K and V, so Q and V get
      no independent calibration pass.
    * ``"v3_pure"`` -- pure MXFP4 Q/K/V attention. Its long-KV kernels use
    BF16 scores by default. From 512 valid keys onward, K/V are
      read as load register images and the K loop starts with a fixed-max pass;
      ``DEEPSYMM_SAGE_V3_BF16_SCORES=0`` selects the FP32-score kernels.
    * ``"v3_hybrid"`` -- MXFP4 Q/K with MXFP8 P/V.

    ``fallback_backend`` chooses how the outlier heads are computed:

    * ``"mxfp8"`` (default) -- SageAttention V2 MXFP8 with randomized Hadamard
      Q/K rotation (``fallback_qk_rotation="rh128"``, ``fallback_rotation_seed``)
      and V-mean smoothing (``fallback_smooth_v=True``) over just the selected
      heads. Requires self-attention (``Sq == Skv``).
    * ``"bf16"`` -- the plain BF16 engine. The selected heads are packed into a
      compact BF16 buffer and one launch covers the whole outlier set, matching
      the MXFP8 fallback and the quantized main-head engines.

    Passing ``dynamic_ratio`` switches from the fixed count to relative
    thresholding: heads scoring above ``dynamic_ratio * max`` are kept, clamped
    to ``[dynamic_kmin, dynamic_kmax]``. The defaults come from
    ``DEEPSYMM_PHYBRID_DYNAMIC_RATIO`` / ``_KMIN`` / ``_KMAX``.

    Returns a BF16 tensor in the input layout.
    """
    if tensor_layout not in _LAYOUTS:
        raise ValueError(f"tensor_layout must be 'HND' or 'NHD', got {tensor_layout!r}")
    if main_head_method not in _MAIN_METHODS:
        raise ValueError(f"main_head_method must be one of {_MAIN_METHODS}, got {main_head_method!r}")
    if not isinstance(outlier_mode, str) or outlier_mode.lower() not in _OUTLIER_MODES:
        raise ValueError("outlier_mode must be 'k' (K-amax is the only supported selector)")
    outlier_mode = outlier_mode.lower()
    if fallback_backend not in _FALLBACK_BACKENDS:
        raise ValueError(f"fallback_backend must be one of {_FALLBACK_BACKENDS}")
    if fallback_qk_rotation not in ("rh128", "none"):
        raise ValueError("fallback_qk_rotation must be 'rh128' or 'none'")
    if not isinstance(fallback_rotation_seed, int):
        raise ValueError("fallback_rotation_seed must be an integer")
    if not isinstance(fallback_smooth_v, bool):
        raise ValueError("fallback_smooth_v must be a bool")

    if "DEEPSYMM_PHYBRID_FP8_SCALE_MODE" in os.environ:
        fp8_scale_mode = os.environ["DEEPSYMM_PHYBRID_FP8_SCALE_MODE"].strip().lower()
    fp8_scale_mode = fp8_scale_mode.lower()
    if fp8_scale_mode not in _FP8_SCALE_MODES:
        raise ValueError(f"fp8_scale_mode must be one of {_FP8_SCALE_MODES}, got {fp8_scale_mode!r}")

    if dynamic_ratio is None:
        dynamic_ratio = _DYNAMIC_RATIO
    if dynamic_kmin is None:
        dynamic_kmin = _DYNAMIC_KMIN
    if dynamic_kmax is None:
        dynamic_kmax = _DYNAMIC_KMAX
    dynamic_ratio = -1.0 if dynamic_ratio is None else float(dynamic_ratio)

    _require_native("attn_phhybrid")
    if fallback_backend == "mxfp8" and not _HAS_MXFP8:
        raise RuntimeError(
            "fallback_backend='mxfp8' requires the SageAttention V2 MXFP8 "
            "engine; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1"
        )

    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("Q, K and V must be on the same XPU device")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q, K and V must be BF16 tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K and V must be rank-4 tensors")
    if k.shape != v.shape:
        raise ValueError("K and V must have identical shapes")

    if tensor_layout == "HND":
        batch, heads, sequence_q, head_dim = q.shape
        kv_batch, kv_heads, sequence_kv, kv_head_dim = k.shape
    else:
        batch, sequence_q, heads, head_dim = q.shape
        kv_batch, sequence_kv, kv_heads, kv_head_dim = k.shape
    if batch != kv_batch or heads != kv_heads or head_dim != kv_head_dim:
        raise ValueError("Q, K and V must share batch, head count and head_dim")
    if batch != 1:
        raise ValueError(
            f"phhybrid supports B=1 only (got {batch}); fold the batch axis into the head axis before calling"
        )
    if head_dim != 128:
        raise ValueError(f"phhybrid supports D=128 only (got {head_dim})")
    if heads <= 0 or sequence_q <= 0 or sequence_kv <= 0:
        raise ValueError("phhybrid requires H > 0, Sq > 0 and Skv > 0")
    # At least one main head must remain: the native pipeline assumes a
    # non-empty main-head engine. H=1 therefore defaults to zero outliers.
    if outlier_heads is None:
        outlier_heads = 1 if heads > 1 else 0
    if not isinstance(outlier_heads, int) or isinstance(outlier_heads, bool) or not 0 <= outlier_heads < heads:
        raise ValueError(f"outlier_heads must be in [0, {heads}), got {outlier_heads}")
    for tensor, _name in ((q, "Q"), (k, "K"), (v, "V")):
        _validate_layout(tensor, tensor_layout)

    if sequence_q != sequence_kv:
        raise ValueError("phhybrid supports self-attention only (Sq must equal Skv); cross-attention is not supported")

    rot_signs: torch.Tensor | None = None
    rot_mask: torch.Tensor | None = None
    if fallback_backend == "mxfp8" and fallback_qk_rotation == "rh128":
        rot_signs = _rotation_signs(q.device, fallback_rotation_seed)
        rot_mask = _rotation_mask(q.device, fallback_rotation_seed)

    return _C.attn_phhybrid(
        q,
        k,
        v,
        tensor_layout == "NHD",
        outlier_heads,
        main_head_method,
        dynamic_ratio,
        int(dynamic_kmin),
        int(dynamic_kmax),
        fp8_scale_mode,
        outlier_mode,
        fallback_backend,
        fallback_smooth_v,
        rot_signs,
        rot_mask,
        _resolve_hmt(hmt, main_head_method),
    )


# Compatibility alias.
sageattn_phhybrid = phhybrid
attn_phhybrid = phhybrid


def phhybrid_ring_round(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    *,
    tensor_layout: Literal["HND", "NHD"] = "HND",
    outlier_heads: int | None = None,
    main_head_method: Literal["fp8", "v3_pure", "v3_hybrid"] = "fp8",
    fp8_scale_mode: Literal["per_head", "per_tensor"] = "per_head",
    outlier_mode: Literal["k"] = "k",
    dynamic_ratio: float | None = None,
    dynamic_kmin: int | None = None,
    dynamic_kmax: int | None = None,
    fallback_backend: Literal["bf16", "mxfp8"] = "mxfp8",
    fallback_qk_rotation: Literal["rh128", "none"] = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    hmt: bool | None = None,
    valid_kv_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One round of the sequence-parallel ring over ``phhybrid``.

    The ring splits the SEQUENCE axis, so every rank holds all heads and picks
    its own outlier set from each incoming K/V block. Ranks and rounds may
    therefore choose different outlier heads; that is safe because each head
    owns a fixed ``[b, h, s]`` slot in the shared ``[B, H, Sq]`` base-2 LSE and
    ``[B, Sq, H, D]`` (or ``HND``) BF16 output, and both the quantized main-head
    engines and the outlier engine (``"mxfp8"`` with ``"rh128"`` Hadamard
    rotation by default, or ``"bf16"``) merge in the same ``log2`` domain.

    Pass ``out``/``lse`` from the previous round to accumulate, or omit both on
    the first round. ``out`` has Q's shape in BF16 and ``lse`` is ``[B, H, Sq]``
    float32.
    """
    _require_native("attn_phhybrid_ring_round")
    if (out is None) != (lse is None):
        raise ValueError("out and lse must be provided together")
    if tensor_layout not in _LAYOUTS:
        raise ValueError(f"tensor_layout must be 'HND' or 'NHD', got {tensor_layout!r}")
    if main_head_method not in _MAIN_METHODS:
        raise ValueError(f"main_head_method must be one of {_MAIN_METHODS}")
    if fallback_backend not in _FALLBACK_BACKENDS:
        raise ValueError(f"fallback_backend must be one of {_FALLBACK_BACKENDS}")
    if fallback_qk_rotation not in ("rh128", "none"):
        raise ValueError("fallback_qk_rotation must be 'rh128' or 'none'")
    if not isinstance(fallback_rotation_seed, int):
        raise ValueError("fallback_rotation_seed must be an integer")
    if not isinstance(fallback_smooth_v, bool):
        raise ValueError("fallback_smooth_v must be a bool")
    if fallback_backend == "mxfp8" and not _HAS_MXFP8:
        raise RuntimeError(
            "fallback_backend='mxfp8' requires the SageAttention V2 MXFP8 "
            "engine; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1"
        )
    if "DEEPSYMM_PHYBRID_FP8_SCALE_MODE" in os.environ:
        fp8_scale_mode = os.environ["DEEPSYMM_PHYBRID_FP8_SCALE_MODE"].strip().lower()
    fp8_scale_mode = fp8_scale_mode.lower()
    if fp8_scale_mode not in _FP8_SCALE_MODES:
        raise ValueError(f"fp8_scale_mode must be one of {_FP8_SCALE_MODES}")
    if not isinstance(outlier_mode, str) or outlier_mode.lower() not in _OUTLIER_MODES:
        raise ValueError("outlier_mode must be 'k' (K-amax is the only supported selector)")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("Q and K must be rank-4 tensors")
    heads = q.shape[2] if tensor_layout == "NHD" else q.shape[1]
    sequence_q = q.shape[1] if tensor_layout == "NHD" else q.shape[2]
    sequence_kv = k.shape[1] if tensor_layout == "NHD" else k.shape[2]
    if heads <= 0:
        raise ValueError("phhybrid requires H > 0")
    if sequence_q != sequence_kv:
        raise ValueError(
            "phhybrid_ring_round supports self-attention only (Sq must equal Skv); cross-attention is not supported"
        )
    if outlier_heads is None:
        outlier_heads = 1 if heads > 1 else 0
    if not isinstance(outlier_heads, int) or isinstance(outlier_heads, bool) or not 0 <= outlier_heads < heads:
        raise ValueError(f"outlier_heads must be in [0, {heads}), got {outlier_heads}")

    if dynamic_ratio is None:
        dynamic_ratio = _DYNAMIC_RATIO
    if dynamic_kmin is None:
        dynamic_kmin = _DYNAMIC_KMIN
    if dynamic_kmax is None:
        dynamic_kmax = _DYNAMIC_KMAX
    dynamic_ratio = -1.0 if dynamic_ratio is None else float(dynamic_ratio)

    rot_signs: torch.Tensor | None = None
    rot_mask: torch.Tensor | None = None
    if fallback_backend == "mxfp8" and fallback_qk_rotation == "rh128":
        rot_signs = _rotation_signs(q.device, fallback_rotation_seed)
        rot_mask = _rotation_mask(q.device, fallback_rotation_seed)

    kv_len = -1 if valid_kv_len is None else int(valid_kv_len)
    return _C.attn_phhybrid_ring_round(
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        tensor_layout == "NHD",
        int(outlier_heads),
        main_head_method,
        dynamic_ratio,
        int(dynamic_kmin),
        int(dynamic_kmax),
        fp8_scale_mode,
        outlier_mode.lower(),
        fallback_backend,
        fallback_smooth_v,
        rot_signs,
        rot_mask,
        kv_len,
        _resolve_hmt(hmt, main_head_method),
    )
