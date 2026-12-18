#pragma once

#include <torch/types.h>

namespace deep_ep::mega_moe {

// desc is int32 [2, experts + 1] (see mega_routing::route's scale_desc).
// BF16 [rows, K] -> e4m3 [rows, K] (fp4=false) or packed e2m1 [rows, K / 2] (fp4=true), with one UE8M0 scale per 32
// elements, in the per-expert padded MN-major layout (each expert's rows padded to a multiple of 4; padding zeroed).
// Only the first desc[0][E] rows are quantized. Port of vllm-xpu-kernels' MoE-layout quantizers (see vllm_quant/).
void quantize_l2_acts(
    const torch::Tensor& input, const torch::Tensor& desc, const torch::Tensor& output, const torch::Tensor& scales, bool fp4);

}  // namespace deep_ep::mega_moe
