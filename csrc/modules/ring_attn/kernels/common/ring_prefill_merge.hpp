#pragma once

#include <limits>

#include "cutlass/cutlass.h"

#include "../../namespace_config.h"

// Architecture-neutral online-merge math shared by the per-architecture ring
// prefill epilogues. LSE is kept in log2 space because the prefill mainloops
// already produce log2-scaled softmax state, so exp2/log2 avoid domain
// conversions on every ring round.
namespace FLASH_NAMESPACE::ring_attn {

// Result of merging one row of a ring round into the running accumulator.
// `alpha` is the weight of the previously accumulated O; `lse` is log2-space.
template <class Element>
struct RingRowMerge {
    Element lse;
    Element alpha;
};

// Folds the mainloop's (row max, row sum) softmax state into a log2-space LSE.
template <class Element>
CUTLASS_DEVICE Element ring_partial_lse(Element row_max, Element row_sum) {
    return row_max + sycl::native::log2(row_sum);
}

// Round 0 passes old_lse == -inf, which makes this the exact identity merge
// (alpha == 0 and lse == partial_lse), so no separate init path is needed.
template <class Element>
CUTLASS_DEVICE RingRowMerge<Element> ring_merge_row(Element old_lse, Element partial_lse) {
    Element merged_max = sycl::max(old_lse, partial_lse);
    if (merged_max == -std::numeric_limits<Element>::infinity()) {
        // Fully-masked row on both sides: stay at -inf, take no old-O contribution.
        return {merged_max, Element(0)};
    }
    Element old_weight = sycl::native::exp2(old_lse - merged_max);
    Element partial_weight = sycl::native::exp2(partial_lse - merged_max);
    Element inv_sum = Element(1) / (old_weight + partial_weight);
    return {merged_max - sycl::native::log2(inv_sum), old_weight * inv_sum};
}

}  // namespace FLASH_NAMESPACE::ring_attn
