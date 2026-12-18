from __future__ import annotations

import torch

from deep_symm import _C
from .quantization import (
    attention_shape as _attention_shape,
    Mxfp4KV,
    Mxfp4Query,
    normalize_layout as _normalize_layout,
    prepared_mx_from_tensors,
    quantize_mxfp4,
    quantize_mxfp4_into,
)

# Legacy names: these only quantize/pack inputs; they do not run attention.
attn_mxfp4_prepare = quantize_mxfp4
attn_mxfp4_prepare_into = quantize_mxfp4_into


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


def _attn_mxfp4_round(
    query: Mxfp4Query,
    kv: Mxfp4KV,
    return_lse: bool = False,
    merge_out: torch.Tensor | None = None,
    merge_lse: torch.Tensor | None = None,
    valid_kv_len: int | None = None,
    fuse_q_source: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run attention on packed MXFP4 Q/K/V and scales, without quantization.

    Accepts the query/KV objects returned by ``quantize_mxfp4`` or a
    layout-compatible external producer. Optionally merges into an earlier round.
    ``DEEPSYMM_SAGE_V3_BF16_SCORES`` must not have changed since V was
    quantized: FP32- and BF16-score kernels use different prepacked V key orders.
    """
    # Keep the native compatibility entry point usable with existing builds.
    _require_native("attn_mxfp4_from_prepared")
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

    # Panel-format K/V (from quantize_mxfp4 when mxfp4_tqk_format is enabled) use the transposed-QK kernel,
    # for every valid_kv_len; DeepSymm's original layout runs the original kernel. Off switch: MXFP4_TQK_PORT in
    # quantization.py.
    attend = _C.attn_mxfp4_tqk_from_prepared if getattr(kv, "panel_format", False) else _C.attn_mxfp4_from_prepared
    args = (
        [query.data, kv.key, kv.value, query.scale, kv.key_scale, kv.value_scale],
        out,
        layout == "NHD",
        query.heads,
        query.seq_len,
        lse,
        merging,
        valid_kv_len,
    )
    # Fused Q quantize: a deferred query (quantize_mxfp4_into(defer_q=True)) is quantized inside this round's
    # kernel from fuse_q_source (the BF16 Q it came from); later rounds read the written buffers.
    if fuse_q_source is not None:
        if not getattr(kv, "panel_format", False):
            raise ValueError("fuse_q_source requires panel-format K/V")
        _C.attn_mxfp4_tqk_from_prepared_fuse_q(*args, fuse_q_source)
    else:
        if getattr(query, "q_deferred", False):
            raise ValueError("this query was prepared with defer_q: pass fuse_q_source to its first round")
        attend(*args)
    return (out, lse) if return_lse else out


# Submodule compatibility aliases; ordinary callers use attn_mxfp4.
attn_mxfp4_from_prepared = _attn_mxfp4_round
attn_mxfp4_from_quantized = _attn_mxfp4_round


def attn_mxfp4(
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
    """Run MXFP4 attention with internal or external input quantization.

    Without scales, Q/K/V must be BF16 and are quantized internally. With
    all three scales, inputs must use DeepSymm's packed uint8 NHD layout;
    they are validated and viewed without copying or requantization.
    ``valid_kv_len`` excludes padded keys; output retains the query length.

    BF16 QK accumulation and the SIMD32 BF16 probability producer are the
    default, with about three fewer score mantissa bits before the row maximum.
    ``DEEPSYMM_SAGE_V3_BF16_SCORES=0`` keeps the FP32-score kernels. Both are
    compiled, and the native bridge reads the variable on every attention and
    quantization call. Keep it unchanged between preparing V and consuming it,
    including on other ring ranks.
    """
    layout = _normalize_layout(tensor_layout)
    supplied = (q_scale is not None, k_scale is not None, v_scale is not None)
    if any(supplied):
        if not all(supplied):
            raise ValueError("q_scale, k_scale and v_scale must be provided together")
        if layout != "NHD":
            raise ValueError("external quantized inputs require tensor_layout='NHD'")
        query, kv, _ = prepared_mx_from_tensors("mxfp4", q, k, v, q_scale, k_scale, v_scale)
        return _attn_mxfp4_round(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len)
    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("Q, K, and V must be on the same XPU device")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("MXFP4 attention requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K, and V must be rank-4 tensors")

    batch, heads, sequence, head_dim = _attention_shape(q, layout)
    k_shape = _attention_shape(k, layout)
    v_shape = _attention_shape(v, layout)
    if batch != 1 or heads <= 0 or head_dim != 128:
        raise ValueError("MXFP4 attention requires B=1, H>0, and D=128")
    if (batch, heads, sequence, head_dim) != k_shape or k_shape != v_shape:
        raise ValueError("MXFP4 attention requires identical Q/K/V shapes")
    if sequence <= 0:
        raise ValueError("MXFP4 attention requires a positive sequence length")
    for tensor, name in ((q, "Q"), (k, "K"), (v, "V")):
        _validate_strides(tensor, name)

    if valid_kv_len is not None:
        if not 1 <= valid_kv_len <= sequence:
            raise ValueError(f"valid_kv_len must be in [1, {sequence}]")
        query, kv = quantize_mxfp4(q, k, v, tensor_layout=layout, valid_kv_len=valid_kv_len)
        return _attn_mxfp4_round(query, kv, return_lse=return_lse, valid_kv_len=valid_kv_len)

    _require_native("attn_mxfp4")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty(
        (batch, heads, sequence) if return_lse else (0,),
        dtype=torch.float32,
        device=q.device,
    )
    _C.attn_mxfp4(q, k, v, out, layout == "NHD", lse)
    return (out, lse) if return_lse else out
