#pragma once

#include <optional>
#include <torch/types.h>

namespace deep_ep::mega_moe {

// One-shot push + reduce, with FP32 accumulation and FP16/BF16 input/output.
// peers describes symmetric byte regions: uint32 flags[phases * ranks * groups], followed
// at data_offset by inbox[2][ranks][tokens][hidden] in input's dtype, then
// uint32 marks[2][ranks][tokens], zero before the first call. tag selects
// slot (tag & 1); all ranks call collectively with matching geometry/tags.
// Rows without a contribution (empty CSR ranges) are not pushed; a pushed row's
// mark holds the call's tag, so receivers skip stale or missing rows.
//
// local_unpermute=false: input is already locally reduced and weighted,
// [ranks, tokens, hidden], with zero rows for missing contributions.
// Optional bool valid[ranks * tokens] (index dest * tokens + token) skips pushing rows known to be
// empty; unset rows are all pushed. Only for local_unpermute=false.
// local_unpermute=true: input is [expert_rows, hidden]. CSR row_offsets
// int32[ranks * tokens + 1] and row_indices int32[expert_rows] describe the rows
// belonging to each (destination rank, token), in reduction order. Empty ranges
// contribute zero. Optional FP32 weights[expert_rows] are applied before summing.
// Instead of CSR, the fixed-width mapping from mega routing can be given: int32 slot_hits[ranks * tokens] and
// int32 slot_row_indices[ranks * tokens, hits_max]; slot s sums rows slot_row_indices[s, :slot_hits[s]] in that order
// (entries past slot_hits are never read). Exactly one of the two forms must be passed.
// Indices must be valid; each input row belongs to one source token.
// Local sums are rounded to input's dtype in the inbox; cross-rank sums use
// increasing rank order and round once more into output[tokens, hidden].
// Eight ranks use 2x4 hierarchy (partner=rank^4) and two signal phases:
// reduce socket-local inputs, then exchange/add socket partials.
// Socket partials round to input's dtype, as in hier8 all-reduce.
// Other world sizes use one signal phase and a flat rank-ordered sum.
torch::Tensor ep_combine_ll(const torch::Tensor& peers,
                            const torch::Tensor& input,
                            const torch::Tensor& output,
                            int64_t rank,
                            int64_t groups,
                            int64_t data_offset,
                            int64_t tag,
                            bool local_unpermute = false,
                            const c10::optional<torch::Tensor>& row_offsets = std::nullopt,
                            const c10::optional<torch::Tensor>& row_indices = std::nullopt,
                            const c10::optional<torch::Tensor>& weights = std::nullopt,
                            const c10::optional<torch::Tensor>& valid = std::nullopt,
                            const c10::optional<torch::Tensor>& slot_hits = std::nullopt,
                            const c10::optional<torch::Tensor>& slot_row_indices = std::nullopt);

}  // namespace deep_ep::mega_moe
