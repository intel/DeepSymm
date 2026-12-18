// SPDX-License-Identifier: Apache-2.0
// The plan-free decode launch of a tuned shape (xe_moe_decode_tuned.hpp).
#pragma once

#include "xe_moe_decode_tuned.hpp"
#include "xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

// Grid 1 direct, 2 packed; prefetch exactly Prefetch K tiles, 0 for none.
template <GreedyDtype Dtype, GreedyStore Store, int Grid, int TileN, int TileKMult, bool RotateK, int Prefetch>
bool decode_tuned(sycl::queue& stream, GreedyArguments const& args) {
    using Traits = GreedyTraits<Dtype>;
    constexpr int TileK = Traits::DecodeK * TileKMult;
    constexpr int Dist = Prefetch == 0 ? kNoPrefetch : -Prefetch;
    const int k_tiles = (args.k + TileK - 1) / TileK;
    const int k_stride = RotateK ? Traits::DecodeRotateStride : 0;
    if constexpr (Grid == 1)
        launch_decode_noplan<Dtype, TileN, TileK, Traits::DecodeSGM, Store, RotateK, Dist>(stream, args, k_tiles, k_stride);
    else
        launch_decode_noplan_packed<Dtype, TileN, TileK, Traits::DecodeSGM, Store, RotateK, Dist>(stream, args, 0, k_tiles, k_stride);
    return true;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
