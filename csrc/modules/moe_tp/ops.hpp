#pragma once

#include <ATen/ATen.h>

#include <optional>

// ============================================================================
// MoE TP kernel declarations (implemented in individual .cpp files)
// ============================================================================

// --- LocalPermuteCopy.cpp ---
at::Tensor local_permute_copy_(const at::Tensor& src_hidden,
                               const at::Tensor& scatter_idx,
                               int64_t remote_token_offset,
                               at::Tensor remap_hidden_states);

at::Tensor allgather_permute(const at::Tensor& rank_buffers_ptr,
                             const at::Tensor& scatter_idx,
                             at::Tensor remap_hidden_states,
                             int64_t rank,
                             int64_t world_size,
                             const at::Tensor& weights_rank_ptrs,
                             at::Tensor global_topk_weights,
                             int64_t topk_storage_stride,
                             const std::optional<at::Tensor>& scale_rank_ptrs = std::nullopt,
                             const std::optional<at::Tensor>& global_scale = std::nullopt,
                             const std::optional<at::Tensor>& permuted_scale = std::nullopt,
                             int64_t scale_cols = 0);

at::Tensor allgather(const at::Tensor& rank_buffers_ptr, at::Tensor output, int64_t rank, int64_t world_size);

// --- UnpermuteReduceScatter.cpp ---
at::Tensor local_unpermute_copy_(const at::Tensor& expert_output,
                                 const at::Tensor& scatter_idx,
                                 const at::Tensor& topk_weights,
                                 int64_t token_offset,
                                 int64_t token_count,
                                 at::Tensor output);

at::Tensor local_unpermute_copy_v2(const at::Tensor& expert_output,
                                   const at::Tensor& scatter_idx,
                                   const at::Tensor& global_topk_idx,
                                   const at::Tensor& rows_per_expert,
                                   const at::Tensor& topk_weights,
                                   int64_t token_offset,
                                   int64_t token_count,
                                   at::Tensor output);

// --- MoeGather.cpp (ported from applications.ai.gpu.vllm-xpu-kernels) ---
at::Tensor moe_gather(at::Tensor& output,
                      const at::Tensor& moe_output,
                      const at::Tensor& topk_weights,
                      const at::Tensor& unpermuted_row_to_permuted_row,
                      int64_t num_experts);

at::Tensor unpermute_reduce_scatter(const at::Tensor& rank_buffers_ptr,
                                    const at::Tensor& scatter_idx,
                                    const at::Tensor& topk_weights,
                                    at::Tensor output,
                                    int64_t rank,
                                    int64_t world_size);

at::Tensor sum_reduction(const at::Tensor& recv_buf, at::Tensor output, int64_t rank, int64_t world_size);

at::Tensor reduce_scatter_sum(const at::Tensor& rank_buffers_ptr, at::Tensor output, int64_t rank, int64_t world_size);
