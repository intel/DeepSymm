#pragma once

#include <torch/extension.h>

namespace deep_ep::mega_checks {

// MXFP4 weights are packed e2m1 bytes; vLLM hands them over as float4_e2m1fn_x2.
inline bool is_mxfp4_weight_dtype(at::ScalarType t) {
    return t == at::kByte || t == at::kFloat4_e2m1fn_x2;
}

// UE8M0 scales are exponent bytes; vLLM hands them over as float8_e8m0fnu.
inline bool is_ue8m0_scale_dtype(at::ScalarType t) {
    return t == at::kByte || t == at::kFloat8_e8m0fnu;
}

// Logical [E, N, K / 32] whose memory is N-major, i.e. contiguous [E, K / 32, N] once transposed.
inline bool is_n_major_scale(const torch::Tensor& sf, int64_t experts, int64_t n, int64_t k_sf) {
    return sf.dim() == 3 && sf.size(0) == experts && sf.size(1) == n && sf.size(2) == k_sf && sf.transpose(-2, -1).is_contiguous();
}

}  // namespace deep_ep::mega_checks
