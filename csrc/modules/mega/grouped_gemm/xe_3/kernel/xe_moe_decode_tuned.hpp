// SPDX-License-Identifier: Apache-2.0
// Per-SKU decode launches tuned for Qwen3-30B-A3B shapes.
#pragma once

#include "../runner/greedy_dispatch.hpp"
#include "xe_moe_tile_policy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

bool launch_decode_tuned_bf16(sycl::queue& stream, GreedyArguments const& args);

// Whether a (dtype, store) launch has tuned decode shapes.
template <GreedyDtype Dtype, GreedyStore Store>
constexpr bool decode_tuned_built() {
    return (Dtype == GreedyDtype::BF16 && Store == GreedyStore::Aligned);
}

// True if launched (runner/greedy_tuned_*.cpp).
template <GreedyDtype Dtype, GreedyStore Store>
bool launch_decode_tuned(sycl::queue& stream, GreedyArguments const& args) {
    if constexpr (Dtype == GreedyDtype::BF16 && Store == GreedyStore::Aligned)
        return launch_decode_tuned_bf16(stream, args);
    else
        return false;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
