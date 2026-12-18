from __future__ import annotations

import torch

from deep_symm import _C
from .quantization import (
    attention_shape as _attention_shape,
    Fp8MixedKV,
    Fp8MixedQuery,
    normalize_layout as _normalize_layout,
    prepared_mx_from_tensors,
    quantize_fp8_mixed,
    quantize_fp8_mixed_into,
)

# Legacy names: these only quantize/pack inputs; they do not run attention.
attn_fp8_mixed_prepare = quantize_fp8_mixed
attn_fp8_mixed_prepare_into = quantize_fp8_mixed_into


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


def _attn_fp8_mixed_round(
    query: Fp8MixedQuery,
    kv: Fp8MixedKV,
    return_lse: bool = False,
    merge_out: torch.Tensor | None = None,
    merge_lse: torch.Tensor | None = None,
    valid_kv_len: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run attention on packed MXFP4 Q/K, MXFP8 V and scales, without quantization.

    Accepts the query/KV objects returned by ``quantize_fp8_mixed`` or a
    layout-compatible external producer. Optionally merges into an earlier round.
    """
    # Keep the native compatibility entry point usable with existing builds.
    _require_native("attn_fp8_mixed_from_prepared")
    if (query.heads, query.seq_len, query.tensor_layout) != (
        kv.heads,
        kv.seq_len,
        kv.tensor_layout,
    ):
        raise ValueError("Prepared Q and K/V metadata must match")
    if (merge_out is None) != (merge_lse is None):
        raise ValueError("merge_out and merge_lse must be provided together")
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

    _C.attn_fp8_mixed_from_prepared(
        [query.data, kv.key, kv.value, query.scale, kv.key_scale, kv.value_scale],
        out,
        layout == "NHD",
        query.heads,
        query.seq_len,
        lse,
        merging,
        valid_kv_len,
    )
    return (out, lse) if return_lse else out


# Submodule compatibility aliases; ordinary callers use attn_fp8_mixed.
attn_fp8_mixed_from_prepared = _attn_fp8_mixed_round
attn_fp8_mixed_from_quantized = _attn_fp8_mixed_round


def attn_fp8_mixed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    return_lse: bool = False,
    *,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    valid_kv_len: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run FP8-mixed attention with internal or external input quantization.

    Without scales, Q/K/V must be BF16 and are quantized internally. With
    all three scales, inputs must use DeepSymm's packed uint8 NHD layout;
    they are validated and viewed without copying or requantization.
    ``valid_kv_len`` excludes padded keys; output retains the query length.
    """
    layout = _normalize_layout(tensor_layout)
    supplied = (q_scale is not None, k_scale is not None, v_scale is not None)
    if any(supplied):
        if not all(supplied):
            raise ValueError("q_scale, k_scale and v_scale must be provided together")
        if layout != "NHD":
            raise ValueError("external quantized inputs require tensor_layout='NHD'")
        query, kv, _ = prepared_mx_from_tensors("fp8_mixed", q, k, v, q_scale, k_scale, v_scale)
        return _attn_fp8_mixed_round(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len)
    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("Q, K, and V must be on the same XPU device")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("FP8 mixed attention requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K, and V must be rank-4 tensors")

    batch, heads, sequence, head_dim = _attention_shape(q, layout)
    k_shape = _attention_shape(k, layout)
    v_shape = _attention_shape(v, layout)
    if batch != 1 or heads <= 0 or head_dim != 128:
        raise ValueError("FP8 mixed attention requires B=1, H>0, and D=128")
    if (batch, heads, sequence, head_dim) != k_shape or k_shape != v_shape:
        raise ValueError("FP8 mixed attention requires identical Q/K/V shapes")
    if sequence <= 0:
        raise ValueError("FP8 mixed attention requires a positive sequence length")
    for tensor, name in ((q, "Q"), (k, "K"), (v, "V")):
        _validate_strides(tensor, name)

    if valid_kv_len is not None:
        if not 1 <= valid_kv_len <= sequence:
            raise ValueError(f"valid_kv_len must be in [1, {sequence}]")
        query, kv = quantize_fp8_mixed(q, k, v, tensor_layout=layout, valid_kv_len=valid_kv_len)
        return _attn_fp8_mixed_round(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len)

    _require_native("attn_fp8_mixed")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty(
        (batch, heads, sequence) if return_lse else (0,),
        dtype=torch.float32,
        device=q.device,
    )
    _C.attn_fp8_mixed(q, k, v, out, layout == "NHD", lse)
    return (out, lse) if return_lse else out
