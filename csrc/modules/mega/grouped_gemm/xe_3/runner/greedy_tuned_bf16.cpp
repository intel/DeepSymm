// SPDX-License-Identifier: Apache-2.0
// Tuned decode launches of BF16 (xe_moe_decode_tuned.hpp).
#include "greedy_traits_w16.hpp"
#include "../kernel/xe_moe_decode_tuned_impl.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

bool launch_decode_tuned_bf16(sycl::queue& stream, GreedyArguments const& args) {
    if (args.groups != 128 || args.total_rows > 256)
        return false;
    constexpr GreedyDtype D = GreedyDtype::BF16;
    constexpr GreedyStore S = GreedyStore::Aligned;
    const int64_t rows = args.total_rows;
    const int sku = greedy_sku(stream.get_device());
    if (sku == 1 && args.n == 1536 && args.k == 2048) {  // sku1 TP1 w13
        if (rows <= 8)
            return decode_tuned<D, S, 1, 128, 2, true, 2>(stream, args);
        if (rows <= 32)
            return false;
        if (rows <= 64)
            return decode_tuned<D, S, 2, 512, 1, true, 4>(stream, args);
        if (rows <= 128)
            return false;
        if (rows <= 256)
            return decode_tuned<D, S, 2, 512, 2, true, 0>(stream, args);
        return false;
    }
    if (sku == 1 && args.n == 2048 && args.k == 768) {  // sku1 TP1 w2
        if (rows <= 128)
            return false;
        if (rows <= 256)
            return decode_tuned<D, S, 1, 512, 1, true, 1>(stream, args);
        return false;
    }
    if (sku == 4 && args.n == 1536 && args.k == 2048) {  // sku4 TP1 w13
        if (rows <= 8)
            return decode_tuned<D, S, 1, 128, 2, true, 1>(stream, args);
        return false;
    }
    return false;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
