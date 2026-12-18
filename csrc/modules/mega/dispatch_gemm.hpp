#pragma once

#include <cstdint>
#include <optional>
#include <torch/types.h>

namespace deep_ep::dispatch_gemm {

struct WorkspaceLayout {
    int64_t dispatch_counter = 0;
    int64_t dispatch_done = 64;
    int64_t tile_counter = 256;
    int64_t epoch = 512;
    int64_t exits = 768;
    int64_t arrivals = 1024;
    int64_t ready;
    int64_t size;

    static WorkspaceLayout compute(int64_t rows, int block_m) {
        const int64_t blocks = (rows + block_m - 1) / block_m;
        const int64_t bytes = (blocks * sizeof(int32_t) + 255) & ~int64_t(255);
        WorkspaceLayout layout;
        layout.ready = layout.arrivals + bytes;
        layout.size = layout.ready + bytes;
        return layout;
    }
};

struct DispatchGemmParams {
    const int64_t* peer_ptrs;
    const int32_t* indices;
    const int32_t* dup_list;
    const int32_t* dup_next;
    const int32_t* block_need;
    const int32_t* owner_rows;
    const int32_t* counts;
    const void* weights;
    void* post_tokens;
    void* output;
    // FP8 x FP4 / FP4 x FP4 only: UE8M0 weight scales, dispatched token scales, per-peer
    // source scale bases and per-row (offset, pitch) into post_sf.
    const void* weights_sf;
    uint8_t* post_sf;
    const int64_t* peer_sf_ptrs;
    const int32_t* sf_index;
    uint8_t* workspace;
    WorkspaceLayout layout;
    int rows;
    int hidden;
    int intermediate;
    int experts;
    int block_m;
    int dispatch_wgs;
    int workers;
    bool dispatch_only;
    bool fp8;
    float activation_clamp;
    // FP4 x FP4 (MXFP4): implies fp8 (scaled path); tokens are packed e2m1, hidden counts elements.
    bool fp4;
    // Optional fused MXFP4/MXFP8 output quantization: UE8M0 output scales (MN-major, 4-row padded per expert).
    void* output_sf;
    // Actual routed rows (tokens * ranks * topk) for heuristic dispatch (half-width prefill / quant_large);
    // distinct from `rows` which is the buffer capacity.
    int routed_rows;
    bool quant_large;
};

int64_t dispatch_gemm_workspace_size(int64_t rows, int block_m);

void l1_forward(
    const torch::Tensor& input, const torch::Tensor& weights, const torch::Tensor& counts, const torch::Tensor& output, int num_tokens);
void silu_mul_forward(const torch::Tensor& input, const torch::Tensor& output);
void l2_forward_quant(const torch::Tensor& a,
                      const torch::Tensor& a_scale,
                      const torch::Tensor& b,
                      const torch::Tensor& b_scale,
                      const torch::Tensor& counts,
                      const torch::Tensor& output,
                      bool fp4,
                      int num_tokens);

// Routing tensors come from the Python-side routing preparation.
void dispatch(const torch::Tensor& post_tokens,
              const torch::Tensor& workspace,
              const torch::Tensor& counts,
              const torch::Tensor& indices,
              const torch::Tensor& peer_ptrs,
              const torch::Tensor& dup_list,
              const torch::Tensor& dup_next,
              const torch::Tensor& block_need,
              const torch::Tensor& owner_rows,
              int block_m);

void mega_dispatch_l1_silu(const torch::Tensor& weights,
                           const torch::Tensor& post_tokens,
                           const torch::Tensor& output,
                           const torch::Tensor& workspace,
                           const torch::Tensor& counts,
                           const torch::Tensor& indices,
                           const torch::Tensor& peer_ptrs,
                           const torch::Tensor& dup_list,
                           const torch::Tensor& dup_next,
                           const torch::Tensor& block_need,
                           const torch::Tensor& owner_rows,
                           int block_m,
                           float activation_clamp = 0.0f);

void l1_silu(const torch::Tensor& weights,
             const torch::Tensor& post_tokens,
             const torch::Tensor& output,
             const torch::Tensor& workspace,
             const torch::Tensor& counts,
             int block_m);

// FP8 (e4m3) tokens x W4A8-prepacked FP4 (e2m1) weights, UE8M0 per-32 scales.
void dispatch_fp8(const torch::Tensor& post_tokens,
                  const torch::Tensor& post_sf,
                  const torch::Tensor& workspace,
                  const torch::Tensor& counts,
                  const torch::Tensor& indices,
                  const torch::Tensor& peer_ptrs,
                  const torch::Tensor& peer_sf_ptrs,
                  const torch::Tensor& sf_index,
                  const torch::Tensor& dup_list,
                  const torch::Tensor& dup_next,
                  const torch::Tensor& block_need,
                  const torch::Tensor& owner_rows,
                  int block_m);

void mega_dispatch_l1_silu_fp8_fp4(const torch::Tensor& weights,
                                   const torch::Tensor& weights_sf,
                                   const torch::Tensor& post_tokens,
                                   const torch::Tensor& post_sf,
                                   const torch::Tensor& output,
                                   const torch::Tensor& workspace,
                                   const torch::Tensor& counts,
                                   const torch::Tensor& indices,
                                   const torch::Tensor& peer_ptrs,
                                   const torch::Tensor& peer_sf_ptrs,
                                   const torch::Tensor& sf_index,
                                   const torch::Tensor& dup_list,
                                   const torch::Tensor& dup_next,
                                   const torch::Tensor& block_need,
                                   const torch::Tensor& owner_rows,
                                   int block_m,
                                   float activation_clamp = 0.0f,
                                   const std::optional<torch::Tensor>& output_sf = std::nullopt,
                                   int routed_rows = 0);

void l1_silu_fp8_fp4(const torch::Tensor& weights,
                     const torch::Tensor& weights_sf,
                     const torch::Tensor& post_tokens,
                     const torch::Tensor& post_sf,
                     const torch::Tensor& output,
                     const torch::Tensor& workspace,
                     const torch::Tensor& counts,
                     int block_m,
                     const std::optional<torch::Tensor>& output_sf = std::nullopt,
                     int routed_rows = 0);

// FP4 (e2m1, two per byte, low nibble = even K) tokens x MXFP4-prepacked FP4
// weights, UE8M0 per-32 scales.
void dispatch_fp4(const torch::Tensor& post_tokens,
                  const torch::Tensor& post_sf,
                  const torch::Tensor& workspace,
                  const torch::Tensor& counts,
                  const torch::Tensor& indices,
                  const torch::Tensor& peer_ptrs,
                  const torch::Tensor& peer_sf_ptrs,
                  const torch::Tensor& sf_index,
                  const torch::Tensor& dup_list,
                  const torch::Tensor& dup_next,
                  const torch::Tensor& block_need,
                  const torch::Tensor& owner_rows,
                  int block_m);

void mega_dispatch_l1_silu_fp4_fp4(const torch::Tensor& weights,
                                   const torch::Tensor& weights_sf,
                                   const torch::Tensor& post_tokens,
                                   const torch::Tensor& post_sf,
                                   const torch::Tensor& output,
                                   const torch::Tensor& workspace,
                                   const torch::Tensor& counts,
                                   const torch::Tensor& indices,
                                   const torch::Tensor& peer_ptrs,
                                   const torch::Tensor& peer_sf_ptrs,
                                   const torch::Tensor& sf_index,
                                   const torch::Tensor& dup_list,
                                   const torch::Tensor& dup_next,
                                   const torch::Tensor& block_need,
                                   const torch::Tensor& owner_rows,
                                   int block_m,
                                   float activation_clamp = 0.0f,
                                   const std::optional<torch::Tensor>& output_sf = std::nullopt,
                                   int routed_rows = 0);

void l1_silu_fp4_fp4(const torch::Tensor& weights,
                     const torch::Tensor& weights_sf,
                     const torch::Tensor& post_tokens,
                     const torch::Tensor& post_sf,
                     const torch::Tensor& output,
                     const torch::Tensor& workspace,
                     const torch::Tensor& counts,
                     int block_m,
                     const std::optional<torch::Tensor>& output_sf = std::nullopt,
                     int routed_rows = 0);

}  // namespace deep_ep::dispatch_gemm
