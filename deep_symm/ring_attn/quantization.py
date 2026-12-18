from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from deep_symm import _C


@dataclass(frozen=True)
class Fp8MixedQuery:
    data: torch.Tensor
    scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str


@dataclass(frozen=True)
class Fp8MixedKV:
    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str


@dataclass(frozen=True)
class Mxfp4Query:
    data: torch.Tensor
    scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str
    # Fused Q quantize: data / scale not written yet (quantize_mxfp4_into(defer_q=True)); the first round
    # must get the BF16 Q as fuse_q_source.
    q_deferred: bool = False


@dataclass(frozen=True)
class Mxfp4KV:
    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str
    # K / V (and their scales) use the transposed-QK panel format (64-key VNNI panels,
    # same buffer sizes) and are consumed by the transposed-QK kernel. Set by quantize_mxfp4(_into) only; external
    # producers (prepared_mx_from_tensors) write DeepSymm's original layout.
    panel_format: bool = False


@dataclass(frozen=True)
class Mxfp8Query:
    data: torch.Tensor
    scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str


@dataclass(frozen=True)
class Mxfp8KV:
    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    value_scale: torch.Tensor
    heads: int
    seq_len: int
    tensor_layout: str
    value_mean: torch.Tensor | None = None


PreparedQuery = Fp8MixedQuery | Mxfp4Query | Mxfp8Query
PreparedKV = Fp8MixedKV | Mxfp4KV | Mxfp8KV


def normalize_layout(tensor_layout: str) -> str:
    layout = tensor_layout.upper()
    if layout not in ("HND", "NHD"):
        raise ValueError(f"tensor_layout must be 'HND' or 'NHD', got {tensor_layout!r}")
    return layout


def attention_shape(tensor: torch.Tensor, layout: str) -> tuple[int, int, int, int]:
    if layout == "HND":
        return tuple(tensor.shape)
    batch, sequence, heads, head_dim = tensor.shape
    return batch, heads, sequence, head_dim


def validate_prepared_mx(
    precision: str,
    query: PreparedQuery,
    kv: PreparedKV,
) -> tuple[torch.Tensor, ...]:
    """Validate externally produced payloads against the native MX layout."""
    expected_types = {
        "fp8_mixed": (Fp8MixedQuery, Fp8MixedKV),
        "fp8_mixed_hmt": (Fp8MixedQuery, Fp8MixedKV),
        "mxfp4": (Mxfp4Query, Mxfp4KV),
        "mxfp4_hmt": (Mxfp4Query, Mxfp4KV),
        "mxfp8": (Mxfp8Query, Mxfp8KV),
    }
    if precision not in expected_types:
        raise ValueError(f"prepared MX inputs do not support {precision!r}")
    query_type, kv_type = expected_types[precision]
    if not isinstance(query, query_type) or not isinstance(kv, kv_type):
        raise TypeError(f"{precision} requires {query_type.__name__} and {kv_type.__name__}")

    query_metadata = (query.heads, query.seq_len, normalize_layout(query.tensor_layout))
    kv_metadata = (kv.heads, kv.seq_len, normalize_layout(kv.tensor_layout))
    if query_metadata != kv_metadata:
        raise ValueError("Prepared Q and K/V metadata must match")
    heads, sequence, layout = query_metadata
    if heads <= 0 or sequence <= 0:
        raise ValueError("Prepared MX inputs require positive heads and sequence")
    if layout != "NHD":
        raise ValueError("ring_attn_ipc_forward requires NHD prepared MX inputs")

    padded_sequence = (sequence + 63) // 64 * 64
    elements = heads * padded_sequence * 128
    if precision == "mxfp8":
        query_elements = key_elements = value_elements = elements
    else:
        query_elements = elements // 2
        key_elements = elements // 2
        value_elements = elements if precision in ("fp8_mixed", "fp8_mixed_hmt") else elements // 2
    tensors = (
        ("query.data", query.data, query_elements),
        ("query.scale", query.scale, elements // 32),
        ("kv.key", kv.key, key_elements),
        ("kv.value", kv.value, value_elements),
        ("kv.key_scale", kv.key_scale, elements // 32),
        ("kv.value_scale", kv.value_scale, elements // 32),
    )
    device = query.data.device
    for name, tensor, expected_elements in tensors:
        if tensor.device != device:
            raise ValueError("Prepared MX payloads must be on one device")
        if tensor.device.type != "xpu":
            raise ValueError("Prepared MX payloads must be on an XPU device")
        if tensor.dtype != torch.uint8 or tensor.dim() != 1:
            raise ValueError(f"{name} must be a flat uint8 tensor")
        if tensor.numel() != expected_elements:
            raise ValueError(f"{name} must contain {expected_elements} elements, got {tensor.numel()}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    payloads: tuple[torch.Tensor, ...] = (kv.key, kv.value, kv.key_scale, kv.value_scale)
    if precision == "mxfp8":
        if kv.value_mean is None:
            raise ValueError("MXFP8 prepared payload must include value_mean")
        value_mean = kv.value_mean
        if value_mean.device != device or value_mean.device.type != "xpu":
            raise ValueError("kv.value_mean must be on the prepared XPU device")
        if value_mean.dtype != torch.float32 or tuple(value_mean.shape) != (1, heads, 128):
            raise ValueError(f"kv.value_mean must be float32 [1, {heads}, 128]")
        if not value_mean.is_contiguous():
            raise ValueError("kv.value_mean must be contiguous")
        payloads += (value_mean,)
    return payloads


def prepared_mx_from_tensors(
    precision: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    value_mean: torch.Tensor | None = None,
    *,
    smooth_v: bool = True,
) -> tuple[
    PreparedQuery,
    PreparedKV,
    tuple[torch.Tensor, ...],
]:
    """Adapt externally quantized NHD tensors to the native prepared layout."""
    expected_head_dim = 128 if precision == "mxfp8" else 64
    if q.dim() != 4 or q.shape[0] != 1 or q.shape[3] != expected_head_dim:
        raise ValueError(f"quantized Q must have packed NHD shape [1, sequence, heads, {expected_head_dim}]")
    _, sequence, heads, _ = q.shape
    query_type, kv_type = {
        "fp8_mixed": (Fp8MixedQuery, Fp8MixedKV),
        "fp8_mixed_hmt": (Fp8MixedQuery, Fp8MixedKV),
        "mxfp4": (Mxfp4Query, Mxfp4KV),
        "mxfp4_hmt": (Mxfp4Query, Mxfp4KV),
        "mxfp8": (Mxfp8Query, Mxfp8KV),
    }.get(precision, (None, None))
    if query_type is None:
        raise ValueError(
            "external quantized tensors require precision='fp8_mixed', "
            "'fp8_mixed_hmt', 'mxfp4', 'mxfp4_hmt', or 'mxfp8'"
        )

    tensors = (q, k, v, q_scale, k_scale, v_scale)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("external quantized tensors and scales must be contiguous")
    query = query_type(q.view(-1), q_scale.view(-1), heads, sequence, "NHD")
    if precision == "mxfp8":
        if value_mean is None:
            if smooth_v:
                raise ValueError("smooth_v=True requires value_mean for externally quantized MXFP8")
            value_mean = torch.zeros((1, heads, 128), dtype=torch.float32, device=q.device)
        else:
            if not value_mean.is_contiguous():
                raise ValueError("external V mean must be contiguous")
            if tuple(value_mean.shape) == (heads, 128) or value_mean.numel() == heads * 128:
                value_mean = value_mean.view(1, heads, 128)
        kv = kv_type(
            k.view(-1),
            v.view(-1),
            k_scale.view(-1),
            v_scale.view(-1),
            heads,
            sequence,
            "NHD",
            value_mean,
        )
    else:
        kv = kv_type(
            k.view(-1),
            v.view(-1),
            k_scale.view(-1),
            v_scale.view(-1),
            heads,
            sequence,
            "NHD",
        )
    payloads = validate_prepared_mx(precision, query, kv)
    return query, kv, payloads


def _require_native(name: str) -> None:
    if not hasattr(_C, name):
        raise RuntimeError(f"DeepSymm was built without {name}; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1")


def fp8_mixed_kv_specs(q: torch.Tensor, tensor_layout: str) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    padded_sequence = (sequence + 63) // 64 * 64
    elements = heads * padded_sequence * 128
    return (
        ((elements // 2,), torch.uint8),
        ((elements,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((elements // 32,), torch.uint8),
    )


def quantize_fp8_mixed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Fp8MixedQuery, Fp8MixedKV]:
    """Quantize full Q and only valid K/V rows, zeroing the packed K/V tail."""
    _require_native("quantize_fp8_mixed")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_fp8_mixed(q, k, v, layout == "NHD", valid_kv_len)
    return (
        Fp8MixedQuery(data, scale, heads, sequence, layout),
        Fp8MixedKV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


def quantize_fp8_mixed_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_outputs: tuple[torch.Tensor, ...],
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Fp8MixedQuery, Fp8MixedKV]:
    """Quantize into staging buffers, masking invalid K/V before scaling."""
    _require_native("quantize_fp8_mixed_into")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_fp8_mixed_into(
        q, k, v, list(kv_outputs), layout == "NHD", valid_kv_len
    )
    return (
        Fp8MixedQuery(data, scale, heads, sequence, layout),
        Fp8MixedKV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


def quantize_fp8_mixed_hmt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Fp8MixedQuery, Fp8MixedKV]:
    _require_native("quantize_fp8_mixed_hmt")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_fp8_mixed_hmt(q, k, v, layout == "NHD", valid_kv_len)
    return (
        Fp8MixedQuery(data, scale, heads, sequence, layout),
        Fp8MixedKV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


def quantize_fp8_mixed_hmt_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_outputs: tuple[torch.Tensor, ...],
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Fp8MixedQuery, Fp8MixedKV]:
    _require_native("quantize_fp8_mixed_hmt_into")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_fp8_mixed_hmt_into(
        q, k, v, list(kv_outputs), layout == "NHD", valid_kv_len
    )
    return (
        Fp8MixedQuery(data, scale, heads, sequence, layout),
        Fp8MixedKV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


# ---------------------------------------------------------------------------
# Transposed-QK dense BF16-score kernel and panel-format quantizers.
#
# ONE-LINE OFF SWITCH: set MXFP4_TQK_PORT = False to put every MXFP4 call back on the pre-port kernel and K/V layout
# (or set DEEPSYMM_MXFP4_TQK=0 in the environment of every rank; the native rule reads it on each quantize call).
#
# Rule (mxfp4_tqk_format): the port is on, BF16 scores (DEEPSYMM_SAGE_V3_BF16_SCORES unset or != 0), the UOS scale
# rule (DEEPSYMM_MXFP4_QKV_UOS unset or != 0) and a K/V block of >= 1024 rows. It depends on
# the block length only, never on valid_kv_len, so every ring rank writes and reads the same format. Consumers follow
# Mxfp4KV.panel_format, set by the quantizer. hmt, phhybrid, the one-call attn_mxfp4 without valid_kv_len and external
# payloads keep the original kernel and layout.
# ---------------------------------------------------------------------------
MXFP4_TQK_PORT = True


def mxfp4_tqk_format(sequence: int) -> bool:
    """Whether quantize_mxfp4(_into) stores a K/V block of ``sequence`` rows in the panel format."""
    return MXFP4_TQK_PORT and hasattr(_C, "mxfp4_tqk_format") and bool(_C.mxfp4_tqk_format(int(sequence)))


def mxfp4_kv_specs(q: torch.Tensor, tensor_layout: str) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    padded_sequence = (sequence + 63) // 64 * 64
    elements = heads * padded_sequence * 128
    return (
        ((elements // 2,), torch.uint8),
        ((elements // 2,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((elements // 32,), torch.uint8),
    )


def mxfp8_kv_specs(q: torch.Tensor, tensor_layout: str) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    padded_sequence = (sequence + 63) // 64 * 64
    elements = heads * padded_sequence * 128
    return (
        ((elements,), torch.uint8),
        ((elements,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((elements // 32,), torch.uint8),
        ((1, heads, 128), torch.float32),
    )


def quantize_mxfp4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Mxfp4Query, Mxfp4KV]:
    """Quantize Q/K/V into native MXFP4 payloads.

    ``DEEPSYMM_SAGE_V3_BF16_SCORES`` fixes the prepacked V key order. BF16
    scores are the default; set it to ``0`` for the FP32-score layout. It must
    not change between this call and prepared-attention calls consuming V,
    including calls on other ring ranks.

    K/V blocks that satisfy ``mxfp4_tqk_format`` are stored in the transposed-QK panel format
    (``Mxfp4KV.panel_format``); the same rule must hold on every rank (it depends on the block length and the
    environment only).
    """
    _require_native("quantize_mxfp4")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    panel = mxfp4_tqk_format(sequence)
    quantize = _C.quantize_mxfp4_tqk if panel else _C.quantize_mxfp4
    data, key, value, scale, key_scale, value_scale = quantize(q, k, v, layout == "NHD", valid_kv_len)
    return (
        Mxfp4Query(data, scale, heads, sequence, layout),
        Mxfp4KV(key, value, key_scale, value_scale, heads, sequence, layout, panel),
    )


def quantize_mxfp4_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_outputs: tuple[torch.Tensor, ...],
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
    defer_q: bool = False,
) -> tuple[Mxfp4Query, Mxfp4KV]:
    """Quantize into staging buffers with the score-mode contract of
    ``quantize_mxfp4``: keep ``DEEPSYMM_SAGE_V3_BF16_SCORES`` unchanged until
    all prepared-attention calls consuming these V buffers have completed.
    BF16 scores are the default; ``0`` selects the FP32-score layout.
    """
    _require_native("quantize_mxfp4_into")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    panel = mxfp4_tqk_format(sequence)
    quantize_into = _C.quantize_mxfp4_tqk_into if panel else _C.quantize_mxfp4_into
    # Fused Q quantize: defer_q (panel format only) quantizes K / V here and leaves Q's buffers unwritten; the
    # caller MUST pass the BF16 q as fuse_q_source to the first _attn_mxfp4_round on the returned query, which
    # quantizes Q inside its kernel (bit-identical). Callers check query_deferred(query) to know.
    deferred = bool(defer_q and panel and hasattr(_C, "quantize_mxfp4_tqk_kv_into"))
    if deferred:
        quantize_into = _C.quantize_mxfp4_tqk_kv_into
    data, key, value, scale, key_scale, value_scale = quantize_into(
        q, k, v, list(kv_outputs), layout == "NHD", valid_kv_len
    )
    return (
        Mxfp4Query(data, scale, heads, sequence, layout, q_deferred=deferred),
        Mxfp4KV(key, value, key_scale, value_scale, heads, sequence, layout, panel),
    )


def quantize_mxfp4_hmt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Mxfp4Query, Mxfp4KV]:
    """Apply normalized HMT to Q/K, then produce pure-MXFP4 Q/K/V payloads."""
    _require_native("quantize_mxfp4_hmt")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_mxfp4_hmt(q, k, v, layout == "NHD", valid_kv_len)
    return (
        Mxfp4Query(data, scale, heads, sequence, layout),
        Mxfp4KV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


def quantize_mxfp4_hmt_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_outputs: tuple[torch.Tensor, ...],
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[Mxfp4Query, Mxfp4KV]:
    """Produce pure-MXFP4 HMT Q/K and ordinary MXFP4 V into Ring staging buffers."""
    _require_native("quantize_mxfp4_hmt_into")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, _ = attention_shape(q, layout)
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    data, key, value, scale, key_scale, value_scale = _C.quantize_mxfp4_hmt_into(
        q, k, v, list(kv_outputs), layout == "NHD", valid_kv_len
    )
    return (
        Mxfp4Query(data, scale, heads, sequence, layout),
        Mxfp4KV(key, value, key_scale, value_scale, heads, sequence, layout),
    )


_ROTATION_SIGNS: dict[tuple[str, int], torch.Tensor] = {}
_ROTATION_MASKS: dict[tuple[str, int], torch.Tensor] = {}


def _rotation_signs(device: torch.device, seed: int) -> torch.Tensor:
    key = (str(device), seed)
    if key not in _ROTATION_SIGNS:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (128,), generator=generator, device="cpu") * 2 - 1
        _ROTATION_SIGNS[key] = signs.float().to(device)
    return _ROTATION_SIGNS[key]


def _rotation_mask(device: torch.device, seed: int) -> torch.Tensor:
    key = (str(device), seed)
    if key not in _ROTATION_MASKS:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (128,), generator=generator, device="cpu")
        words = torch.zeros(4, dtype=torch.int32, device="cpu")
        for index in range(128):
            if int(signs[index]) == 0:
                words[index // 32] |= 1 << (index % 32)
        _ROTATION_MASKS[key] = words.to(device)
    return _ROTATION_MASKS[key]


def resolve_qk_rotation(qk_rotation: str | bool | None, head_dim: int) -> bool:
    if qk_rotation in (None, False, "none"):
        return False
    if qk_rotation == "auto":
        return head_dim == 128
    if qk_rotation == "rh128":
        if head_dim != 128:
            raise ValueError(f"qk_rotation='rh128' requires head_dim=128, got {head_dim}")
        return True
    raise ValueError(f"unsupported qk_rotation={qk_rotation!r}; use 'auto', 'rh128', or None")


def _mxfp8_rotation_tensors(
    device: torch.device,
    head_dim: int,
    qk_rotation: str | bool | None,
    rotation_seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not resolve_qk_rotation(qk_rotation, head_dim):
        return (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )
    return _rotation_signs(device, rotation_seed), _rotation_mask(device, rotation_seed)


def quantize_mxfp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
    *,
    kv_out: Sequence[torch.Tensor] | None = None,
    smooth_v: bool = True,
    qk_rotation: str | bool | None = "auto",
    rotation_seed: int = 42,
) -> tuple[Mxfp8Query, Mxfp8KV]:
    """Quantize Q/K/V into the packed MXFP8 attention format.

    Q data and Q scale are always allocated. If ``kv_out`` is None, the
    five K/V payloads are allocated as well. If ``kv_out`` contains five
    tensors (K, V, K scale, V scale, V mean), those caller-owned buffers
    are overwritten in place; this is the zero-copy IPC staging path.
    """
    _require_native("quantize_mxfp8")
    layout = normalize_layout(tensor_layout)
    _, heads, sequence, head_dim = attention_shape(q, layout)
    if head_dim != 128:
        raise ValueError(f"MXFP8 quantization requires head_dim=128, got {head_dim}")
    if valid_kv_len is None:
        valid_kv_len = sequence
    if not 0 <= valid_kv_len <= sequence:
        raise ValueError(f"valid_kv_len must be in [0, {sequence}], got {valid_kv_len}")
    kv_outputs = [] if kv_out is None else list(kv_out)
    if kv_out is not None and len(kv_outputs) != 5:
        raise ValueError("MXFP8 quantization expects five K/V outputs")
    rotation_signs, rotation_mask = _mxfp8_rotation_tensors(q.device, head_dim, qk_rotation, rotation_seed)
    data, key, value, scale, key_scale, value_scale, value_mean = _C.quantize_mxfp8(
        q,
        k,
        v,
        layout == "NHD",
        valid_kv_len,
        smooth_v,
        rotation_signs,
        rotation_mask,
        kv_outputs,
    )
    return (
        Mxfp8Query(data, scale, heads, sequence, layout),
        Mxfp8KV(key, value, key_scale, value_scale, heads, sequence, layout, value_mean),
    )


def quantize_mxfp8_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_outputs: Sequence[torch.Tensor],
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
    *,
    smooth_v: bool = True,
    qk_rotation: str | bool | None = "auto",
    rotation_seed: int = 42,
) -> tuple[Mxfp8Query, Mxfp8KV]:
    """Deprecated compatibility wrapper for quantize_mxfp8(..., kv_out=...)."""
    return quantize_mxfp8(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        valid_kv_len=valid_kv_len,
        kv_out=kv_outputs,
        smooth_v=smooth_v,
        qk_rotation=qk_rotation,
        rotation_seed=rotation_seed,
    )


@dataclass(frozen=True)
class MxQuantizationBackend:
    """Interchangeable producer for one prepared MX attention format."""

    name: str
    precision: str
    quantize: Callable
    quantize_into: Callable
    kv_specs: Callable


FP8_MIXED_QUANTIZATION = MxQuantizationBackend(
    name="xe-fp8-mixed",
    precision="fp8_mixed",
    quantize=quantize_fp8_mixed,
    quantize_into=quantize_fp8_mixed_into,
    kv_specs=fp8_mixed_kv_specs,
)

FP8_MIXED_HMT_QUANTIZATION = MxQuantizationBackend(
    name="xe-fp8-mixed-hmt",
    precision="fp8_mixed_hmt",
    quantize=quantize_fp8_mixed_hmt,
    quantize_into=quantize_fp8_mixed_hmt_into,
    kv_specs=fp8_mixed_kv_specs,
)

MXFP4_QUANTIZATION = MxQuantizationBackend(
    name="xe-mxfp4",
    precision="mxfp4",
    quantize=quantize_mxfp4,
    quantize_into=quantize_mxfp4_into,
    kv_specs=mxfp4_kv_specs,
)

MXFP4_HMT_QUANTIZATION = MxQuantizationBackend(
    name="xe-mxfp4-hmt",
    precision="mxfp4_hmt",
    quantize=quantize_mxfp4_hmt,
    quantize_into=quantize_mxfp4_hmt_into,
    kv_specs=mxfp4_kv_specs,
)

MXFP8_QUANTIZATION = MxQuantizationBackend(
    name="xe-mxfp8",
    precision="mxfp8",
    quantize=quantize_mxfp8,
    quantize_into=quantize_mxfp8_into,
    kv_specs=mxfp8_kv_specs,
)


def default_mx_quantization_backend(precision: str) -> MxQuantizationBackend:
    if precision == "fp8_mixed":
        return FP8_MIXED_QUANTIZATION
    if precision == "fp8_mixed_hmt":
        return FP8_MIXED_HMT_QUANTIZATION
    if precision == "mxfp4":
        return MXFP4_QUANTIZATION
    if precision == "mxfp4_hmt":
        return MXFP4_HMT_QUANTIZATION
    if precision == "mxfp8":
        return MXFP8_QUANTIZATION
    raise ValueError(f"no MX quantization backend for precision {precision!r}")
