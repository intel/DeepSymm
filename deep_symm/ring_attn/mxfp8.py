from __future__ import annotations

import torch

from deep_symm import _C
from .quantization import (
    _mxfp8_rotation_tensors,
    attention_shape as _attention_shape,
    Mxfp8KV,
    Mxfp8Query,
    normalize_layout as _normalize_layout,
    prepared_mx_from_tensors,
    quantize_mxfp8,
    quantize_mxfp8_into,
)

# Legacy names: these only quantize/pack inputs; they do not run attention.
attn_mxfp8_prepare = quantize_mxfp8
attn_mxfp8_prepare_into = quantize_mxfp8_into


def _validate_strides(tensor: torch.Tensor, name: str) -> None:
    if tensor.stride()[-1] != 1:
        raise ValueError(f"{name} must have a contiguous head dimension")
    if tensor.data_ptr() % 8 != 0:
        raise ValueError(f"{name} storage must be 8-byte aligned")
    for dim in range(tensor.ndim - 1):
        if tensor.shape[dim] > 1 and (tensor.stride(dim) * 2) % 8 != 0:
            raise ValueError(f"{name} pitch along dimension {dim} must be a multiple of four BF16 elements")
    span = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) + 1
    if span > 2**31 - 1:
        raise ValueError(f"{name} storage span must fit in a 32-bit element offset")


def _require_native(name: str) -> None:
    if not hasattr(_C, name):
        raise RuntimeError(f"DeepSymm was built without {name}; rebuild with DEEPSYMM_ENABLE_RING_ATTN=1")


def _sage_v2_round(
    query: Mxfp8Query,
    kv: Mxfp8KV,
    return_lse: bool = False,
    merge_out: torch.Tensor | None = None,
    merge_lse: torch.Tensor | None = None,
    valid_kv_len: int | None = None,
    smooth_v: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run attention on packed MXFP8 Q/K/V, scales, and optional V mean."""
    _require_native("sage_v2_from_prepared")
    if (query.heads, query.seq_len, query.tensor_layout) != (
        kv.heads,
        kv.seq_len,
        kv.tensor_layout,
    ):
        raise ValueError("Prepared Q and K/V metadata must match")
    if (merge_out is None) != (merge_lse is None):
        raise ValueError("merge_out and merge_lse must be provided together")
    if smooth_v and kv.value_mean is None:
        raise ValueError("smooth_v=True requires the prepared V mean payload")
    if valid_kv_len is None:
        valid_kv_len = kv.seq_len
    if not 1 <= valid_kv_len <= kv.seq_len:
        raise ValueError(f"valid_kv_len must be in [1, {kv.seq_len}], got {valid_kv_len}")

    layout = _normalize_layout(query.tensor_layout)
    shape = (1, query.seq_len, query.heads, 128) if layout == "NHD" else (1, query.heads, query.seq_len, 128)
    merging = merge_out is not None
    if merging:
        if tuple(merge_out.shape) != shape:
            raise ValueError(f"merge_out must have shape {shape}")
        out, lse = merge_out, merge_lse
    else:
        out = torch.empty(shape, dtype=torch.bfloat16, device=query.data.device)
        lse = torch.empty(
            (1, query.heads, query.seq_len) if return_lse else (0,),
            dtype=torch.float32,
            device=query.data.device,
        )

    value_mean = kv.value_mean
    if value_mean is None:
        # The prepared ABI always carries a V-mean payload.  A zero mean is
        # the identity for smooth_v=False and keeps externally constructed
        # Mxfp8KV objects safe without a special-case native entry point.
        value_mean = torch.zeros((1, query.heads, 128), dtype=torch.float32, device=query.data.device)
    _C.sage_v2_from_prepared(
        [query.data, kv.key, kv.value, query.scale, kv.key_scale, kv.value_scale, value_mean],
        out,
        layout == "NHD",
        query.heads,
        query.seq_len,
        lse,
        merging,
        valid_kv_len,
        smooth_v,
    )
    return (out, lse) if return_lse else out


# Submodule compatibility aliases; ordinary callers use sage_v2.
sage_v2_from_prepared = _sage_v2_round
sage_v2_from_quantized = _sage_v2_round
# Deprecated aliases retained for compatibility.
attn_mxfp8_from_prepared = _sage_v2_round
attn_mxfp8_from_quantized = _sage_v2_round


def sage_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    return_lse: bool = False,
    *,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    value_mean: torch.Tensor | None = None,
    valid_kv_len: int | None = None,
    smooth_v: bool = True,
    qk_rotation: str | bool | None = "auto",
    rotation_seed: int = 42,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run SageAttention V2 MXFP8 attention with optional V smoothing/rotation.

    Without scales, Q/K/V must be BF16 and are quantized internally. With all
    three scales, inputs must use DeepSymm's packed uint8 NHD layout and
    ``value_mean`` is required when ``smooth_v=True``.
    """
    layout = _normalize_layout(tensor_layout)
    supplied = (q_scale is not None, k_scale is not None, v_scale is not None)
    if any(supplied):
        if not all(supplied):
            raise ValueError("q_scale, k_scale and v_scale must be provided together")
        if layout != "NHD":
            raise ValueError("external quantized inputs require tensor_layout='NHD'")
        query, kv, _ = prepared_mx_from_tensors(
            "mxfp8", q, k, v, q_scale, k_scale, v_scale, value_mean, smooth_v=smooth_v
        )
        return _sage_v2_round(
            query,
            kv,
            return_lse=return_lse,
            valid_kv_len=valid_kv_len,
            smooth_v=smooth_v,
        )
    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("Q, K, and V must be on the same XPU device")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("MXFP8 attention requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K, and V must be rank-4 tensors")

    batch, heads, sequence, head_dim = _attention_shape(q, layout)
    k_shape = _attention_shape(k, layout)
    v_shape = _attention_shape(v, layout)
    if batch != 1 or heads <= 0 or head_dim != 128:
        raise ValueError("MXFP8 attention requires B=1, H>0, and D=128")
    if (batch, heads, sequence, head_dim) != k_shape or k_shape != v_shape:
        raise ValueError("MXFP8 attention requires identical Q/K/V shapes")
    if sequence <= 0:
        raise ValueError("MXFP8 attention requires a positive sequence length")
    for tensor, name in ((q, "Q"), (k, "K"), (v, "V")):
        _validate_strides(tensor, name)

    if valid_kv_len is not None:
        if not 1 <= valid_kv_len <= sequence:
            raise ValueError(f"valid_kv_len must be in [1, {sequence}]")
        query, kv = quantize_mxfp8(
            q,
            k,
            v,
            tensor_layout=layout,
            valid_kv_len=valid_kv_len,
            smooth_v=smooth_v,
            qk_rotation=qk_rotation,
            rotation_seed=rotation_seed,
        )
        return _sage_v2_round(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len, smooth_v=smooth_v)

    _require_native("sage_v2")
    rotation_signs, rotation_mask = _mxfp8_rotation_tensors(q.device, head_dim, qk_rotation, rotation_seed)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty(
        (batch, heads, sequence) if return_lse else (0,),
        dtype=torch.float32,
        device=q.device,
    )
    _C.sage_v2(
        q,
        k,
        v,
        out,
        layout == "NHD",
        lse,
        smooth_v,
        rotation_signs,
        rotation_mask,
    )
    return (out, lse) if return_lse else out


# Deprecated alias retained for compatibility.
attn_mxfp8 = sage_v2
