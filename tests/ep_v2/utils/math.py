# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License (ported from upstream DeepEP deep_ep/utils/math.py).
# Modifications Copyright (c) 2026 Intel Corporation.

from typing import Tuple

import torch


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double() + 1, y.double() + 1
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


def safe_div(a, b) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0:
            return 0
        else:
            raise


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def per_token_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    aligned_n = align(n, 128)
    x_padded = torch.nn.functional.pad(x, (0, aligned_n - n), mode="constant", value=0)
    x_padded_view = x_padded.view(m, -1, 128)
    x_amax = x_padded_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_padded_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, aligned_n)[
        :, :n
    ].contiguous(), (x_amax / 448.0).view(m, -1)


def per_token_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor) -> torch.Tensor:
    if x_fp8.numel() == 0:
        return x_fp8.to(torch.bfloat16)

    assert x_fp8.dim() == 2
    m, n = x_fp8.shape
    aligned_n = align(n, 128)
    chunk = 65536
    if m <= chunk:
        x_fp8_padded = torch.nn.functional.pad(x_fp8, (0, aligned_n - n), mode="constant", value=0)
        if x_scales.dtype == torch.int:
            x_scales = x_scales.view(dtype=torch.uint8).to(torch.int) << 23
            x_scales = x_scales.view(dtype=torch.float)
        x_fp32_padded = x_fp8_padded.to(torch.float32).view(m, -1, 128)
        x_scales = x_scales.view(m, -1, 1)
        return (x_fp32_padded * x_scales).view(x_fp8_padded.shape).to(torch.bfloat16)[:, :n].contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_fp8.device)
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        out[s:e] = per_token_cast_back(x_fp8[s:e], x_scales[s:e])
    return out


MXFP4_BLOCK = 32
# E2M1 magnitudes by code; the sign is the top bit of the nibble
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def per_token_cast_to_mxfp4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize to MXFP4: packed E2M1 bytes `[m, n / 2]` (uint8, even element in the low nibble) and one UE8M0 scale
    per 32 channels, packed four per `torch.int` as `[m, n / 128]`."""
    assert x.dim() == 2
    m, n = x.shape
    assert n % 128 == 0, "MXFP4 dispatch needs a hidden size that is a multiple of 128"
    xf = x.float().view(m, -1, MXFP4_BLOCK)
    amax = xf.abs().amax(dim=2, keepdim=True).clamp(min=1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 127)
    scaled = xf / torch.exp2(exp)
    bounds = torch.tensor(_E2M1_BOUNDS, device=x.device)
    code = torch.bucketize(scaled.abs().contiguous(), bounds).to(torch.uint8)
    nibble = code | ((scaled < 0).to(torch.uint8) << 3)
    nibble = nibble.view(m, n // 2, 2)
    packed = (nibble[..., 0] | (nibble[..., 1] << 4)).contiguous()
    sf = (exp + 127).to(torch.uint8).view(m, -1).contiguous().view(torch.int)
    return packed, sf


def per_token_cast_back_mxfp4(x_packed: torch.Tensor, x_scales: torch.Tensor) -> torch.Tensor:
    m = x_packed.shape[0]
    if x_packed.numel() == 0:
        return torch.empty((m, x_packed.shape[1] * 2), dtype=torch.bfloat16, device=x_packed.device)
    table = torch.tensor(_E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), device=x_packed.device)
    raw = x_packed.view(torch.uint8).long()
    values = table[torch.stack((raw & 0xF, raw >> 4), dim=-1)].view(m, -1, MXFP4_BLOCK)
    exps = x_scales.contiguous().view(torch.uint8).view(m, -1).int() << 23
    scales = exps.view(torch.float).view(m, -1, 1)
    return (values * scales).view(m, -1).to(torch.bfloat16)


def inplace_unique(x: torch.Tensor, num_slots: int) -> None:
    assert x.dim() == 2
    mask = x < 0
    x_padded = x.masked_fill(mask, num_slots)
    bin_count = torch.zeros((x.size(0), num_slots + 1), dtype=x.dtype, device=x.device)
    bin_count.scatter_add_(1, x_padded, torch.ones_like(x_padded))
    bin_count = bin_count[:, :num_slots]
    sorted_bin_count, sorted_bin_idx = torch.sort(bin_count, dim=-1, descending=True)
    sorted_bin_idx.masked_fill_(sorted_bin_count == 0, -1)
    sorted_bin_idx = torch.sort(sorted_bin_idx, descending=True, dim=-1).values
    x[:, :].fill_(-1)
    valid_len = min(num_slots, x.size(1))
    x[:, :valid_len] = sorted_bin_idx[:, :valid_len]


def create_grouped_scores(scores: torch.Tensor, group_idx: torch.Tensor, num_groups: int) -> torch.Tensor:
    num_tokens, num_experts = scores.shape
    scores = scores.view(num_tokens, num_groups, -1)
    mask = torch.zeros((num_tokens, num_groups), dtype=torch.bool, device=scores.device)
    mask = mask.scatter_(1, group_idx, True).unsqueeze(-1).expand_as(scores)
    return (scores * mask).view(num_tokens, num_experts)


def hash_tensor(t: torch.Tensor) -> int:
    return t.view(torch.int).sum().item()


def hash_tensors(*tensors) -> int:
    value = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            value ^= hash_tensors(*t)
        elif t is not None and isinstance(t, torch.Tensor):
            value ^= hash_tensor(t)
    return value


def count_bytes(*tensors) -> int:
    total = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            total += count_bytes(*t)
        elif t is not None:
            total += t.numel() * t.element_size()
    return total
