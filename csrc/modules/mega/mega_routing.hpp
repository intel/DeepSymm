#pragma once

#include <cstdint>
#include <torch/types.h>

namespace deep_ep::mega_routing {

// int32 scratch elements needed by route() for the given extents.
int64_t scratch_numel(int64_t ranks, int64_t tokens, int64_t topk, int64_t experts);

// Device-side routing for the dispatch + L1 pipeline, two kernels in the NotifyDispatch style.
// Count: every rank publishes a tagged flag after its inputs are written and waits for all peers;
// up to 32 work-groups then read every source token's topk_idx row from its rank's symmetric
// buffer (256 tokens per chunk) and build per-chunk expert histograms. Rows: one work-group per
// chunk scans the histograms and writes the expert-major row tables, rows of an expert in
// (rank, token) order. Outputs are sized for the row capacity; owner_rows[0] is the number of
// owner rows, owner_rows[1:] lists them in row order. With row_weights, each row also gets the FP32
// topk weight its source token assigned to that expert, read from the source rank's symmetric
// buffer at weights_offset ([tokens, topk] float32). With scale_desc (int32 [2, experts + 1]), work-group 0 also
// publishes the exclusive prefix sums of the per-expert rows and of the rows padded to a multiple of 4, each with the
// total appended; quantize_l2_acts uses it to place the L2 activation scales.
// Combine mapping (row_slot int32 [capacity], slot_hits int32 [>= ranks * active_tokens], slot_row_indices int32
// [>= ranks * active_tokens, hits_max >= min(topk, experts)], all three or none), written by the same two kernels:
// slot = source rank * active_tokens + token (active_tokens 0: tokens); source tokens >= active_tokens get no slot.
// row_slot[row] is the row's slot (-1 for rows without one and beyond the last row), slot_hits[slot] the number of
// local rows of the slot, slot_row_indices[slot, :hits] those rows ascending, padded with -1 up to hits_max.
void route(const torch::Tensor& peers,
           const torch::Tensor& scratch,
           const torch::Tensor& counts,
           const torch::Tensor& indices,
           const torch::Tensor& owner_rows,
           const torch::Tensor& dup_list,
           const torch::Tensor& dup_next,
           const torch::Tensor& block_need,
           int64_t rank,
           int64_t tokens,
           int64_t topk,
           int64_t topk_offset,
           int64_t flags_offset,
           int64_t block_m,
           int64_t scale_k,
           int64_t tag,
           const c10::optional<torch::Tensor>& sf_index,
           int64_t weights_offset = 0,
           const c10::optional<torch::Tensor>& row_weights = c10::nullopt,
           const c10::optional<torch::Tensor>& scale_desc = c10::nullopt,
           int64_t active_tokens = 0,
           const c10::optional<torch::Tensor>& row_slot = c10::nullopt,
           const c10::optional<torch::Tensor>& slot_hits = c10::nullopt,
           const c10::optional<torch::Tensor>& slot_row_indices = c10::nullopt);

}  // namespace deep_ep::mega_routing
