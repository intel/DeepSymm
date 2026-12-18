#pragma once

#include <optional>
#include <torch/types.h>

namespace deep_ep::mega_moe {

// One-shot push + reduce, with FP32 accumulation and FP16/BF16 input/output.
// peers describes symmetric byte regions: uint32 flags[phases * ranks * groups], followed
// at data_offset by inbox[2][ranks][tokens][hidden] in input's dtype, then
// uint32 marks[2][ranks][tokens], zero before the first call. tag selects
// slot (tag & 1); all ranks call collectively with matching geometry/tags.
// Only routed rows are pushed: recv_idx ([ranks, tokens, topk] int64 local expert
// ids or -1, as returned by dispatch) selects the source tokens that reached this
// rank, routes ([tokens, topk] int32 own global expert ids) the own tokens.
// A pushed row's mark holds the call's tag, so receivers skip stale and absent rows. input is [ranks, tokens, hidden], already locally
// reduced and weighted; unrouted rows are ignored. With tokens < groups each row's columns are split across groups / tokens WGs. Local sums
// are rounded to input's dtype in the inbox; cross-rank sums use increasing rank order and round once more into output[tokens, hidden].
// Eight ranks use 2x4 hierarchy (partner=rank^4) and two signal phases:
// reduce socket-local inputs, then exchange/add socket partials.
// Socket partials round to input's dtype, as in hier8 all-reduce.
// Other world sizes, and 8 ranks with direct=true, use one signal phase and a flat
// rank-ordered sum (every rank pushes straight to the owner, no socket partials).
// With compact_rows [ranks, tokens], input is [received tokens, hidden] and rows
// map each source token to its compact partial (-1 if absent). Optional biases
// match output and are added in FP32 before the final rank/socket reduction.
torch::Tensor ep_combine_ll(const torch::Tensor& peers,
                            const torch::Tensor& input,
                            const torch::Tensor& output,
                            int64_t rank,
                            int64_t groups,
                            int64_t data_offset,
                            int64_t tag,
                            const torch::Tensor& recv_idx,
                            const torch::Tensor& routes,
                            int64_t local_experts,
                            bool direct = false,
                            const std::optional<torch::Tensor>& compact_rows = std::nullopt,
                            const std::optional<torch::Tensor>& bias0 = std::nullopt,
                            const std::optional<torch::Tensor>& bias1 = std::nullopt,
                            const std::optional<torch::Tensor>& active_rows = std::nullopt);

// The same adaptive gather as moe_tp.local_unpermute_copy_, without a weights
// tensor or multiplications. Scatter has absolute expanded row indices, -1 if absent.
void ep_local_unpermute(const torch::Tensor& input, const torch::Tensor& scatter, const torch::Tensor& output);

}  // namespace deep_ep::mega_moe
