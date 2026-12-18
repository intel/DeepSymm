#pragma once

#include <torch/types.h>

namespace deep_ep {
namespace mega_moe {

torch::Tensor ep_dispatch(const torch::Tensor& rank_buffers_ptr,
                          const torch::Tensor& topk_idx,
                          const torch::Tensor& topk_weight_rank_buffers_ptr,
                          const torch::Tensor& scatter_idx,
                          torch::Tensor remap_hidden_states,
                          torch::Tensor recv_topk_idx,
                          torch::Tensor recv_topk_weights,
                          int64_t topk_weight_stride,
                          int64_t num_experts,
                          int64_t rank,
                          int64_t world_size);

// FP8 variant: copies e4m3 tokens into remap_hidden_states [rows, H] and packed
// UE8M0 scales (int32 [T, H / 128] per rank) into the W4A8 A-scale surface
// remap_sf, row r at sf_index[r] = (offset, pitch). Rows may be compact.
torch::Tensor ep_dispatch_fp8(const torch::Tensor& rank_buffers_ptr,
                              const torch::Tensor& rank_sf_buffers_ptr,
                              const torch::Tensor& topk_idx,
                              const torch::Tensor& topk_weight_rank_buffers_ptr,
                              const torch::Tensor& scatter_idx,
                              torch::Tensor remap_hidden_states,
                              torch::Tensor remap_sf,
                              const torch::Tensor& sf_index,
                              torch::Tensor recv_topk_idx,
                              torch::Tensor recv_topk_weights,
                              int64_t topk_weight_stride,
                              int64_t num_experts,
                              int64_t rank,
                              int64_t world_size);

torch::Tensor ep_dispatch_256wg_subgroup(const torch::Tensor& rank_buffers_ptr,
                                         const torch::Tensor& topk_idx,
                                         const torch::Tensor& topk_weight_rank_buffers_ptr,
                                         const torch::Tensor& scatter_idx,
                                         torch::Tensor remap_hidden_states,
                                         torch::Tensor recv_topk_idx,
                                         torch::Tensor recv_topk_weights,
                                         int64_t topk_weight_stride,
                                         int64_t num_experts,
                                         int64_t rank,
                                         int64_t world_size);

torch::Tensor ep_dispatch_only(const torch::Tensor& rank_buffers_ptr, torch::Tensor remap_hidden_states, int64_t rank, int64_t world_size);

}  // namespace mega_moe
}  // namespace deep_ep
