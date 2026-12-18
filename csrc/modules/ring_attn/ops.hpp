#pragma once

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

std::tuple<at::Tensor, at::Tensor> attn_bf16_ring_round(const at::Tensor& q,
                                                        const at::Tensor& k,
                                                        const at::Tensor& v,
                                                        const c10::optional<at::Tensor>& out,
                                                        const c10::optional<at::Tensor>& lse,
                                                        const c10::optional<double>& softmax_scale,
                                                        bool causal,
                                                        int64_t valid_kv_len);

std::tuple<at::Tensor, at::Tensor> attn_fp8_ring_round(const at::Tensor& q,
                                                       const at::Tensor& k,
                                                       const at::Tensor& v,
                                                       const c10::optional<at::Tensor>& out,
                                                       const c10::optional<at::Tensor>& lse,
                                                       const c10::optional<double>& softmax_scale,
                                                       double scale_q,
                                                       double scale_k,
                                                       double scale_v,
                                                       int64_t valid_kv_len);

std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double> quantize_fp8(const at::Tensor& q,
                                                                                        const at::Tensor& k,
                                                                                        const at::Tensor& v);

std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double> quantize_fp8_into(const at::Tensor& q,
                                                                                             const at::Tensor& k,
                                                                                             const at::Tensor& v,
                                                                                             const std::vector<at::Tensor>& kv_outputs);

void attn_fp8_mixed_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& output, bool nhd, const at::Tensor& lse);

std::vector<at::Tensor> quantize_fp8_mixed(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len = -1);

std::vector<at::Tensor> quantize_fp8_mixed_into(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::vector<at::Tensor>& kv_outputs, bool nhd, int64_t valid_kv_len = -1);

std::vector<at::Tensor> quantize_fp8_mixed_hmt(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len = -1);

std::vector<at::Tensor> quantize_fp8_mixed_hmt_into(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::vector<at::Tensor>& kv_outputs,
    bool nhd,
    int64_t valid_kv_len = -1);

void attn_fp8_mixed_from_prepared(const std::vector<at::Tensor>& tensors,
                                  at::Tensor& output,
                                  bool nhd,
                                  int64_t heads,
                                  int64_t sequence,
                                  const at::Tensor& lse,
                                  bool merge,
                                  int64_t valid_kv_len);

void attn_mxfp4_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& output, bool nhd, const at::Tensor& lse);

std::vector<at::Tensor> quantize_mxfp4(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len);

std::vector<at::Tensor> quantize_mxfp4_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len);

std::vector<at::Tensor> quantize_mxfp4_hmt(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len);

std::vector<at::Tensor> quantize_mxfp4_hmt_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len);

void attn_mxfp4_from_prepared(const std::vector<at::Tensor>& tensors,
                              at::Tensor& output,
                              bool nhd,
                              int64_t heads,
                              int64_t sequence,
                              const at::Tensor& lse,
                              bool merge,
                              int64_t valid_kv_len);

// The transposed-QK kernel uses K / V^T VNNI panels with the same buffer sizes and
// prepared contract as quantize_mxfp4 / quantize_mxfp4_into / attn_mxfp4_from_prepared.
bool mxfp4_tqk_format(int64_t sequence);

std::vector<at::Tensor> quantize_mxfp4_tqk(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len);

std::vector<at::Tensor> quantize_mxfp4_tqk_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len);

void attn_mxfp4_tqk_from_prepared(const std::vector<at::Tensor>& tensors,
                                  at::Tensor& output,
                                  bool nhd,
                                  int64_t heads,
                                  int64_t sequence,
                                  const at::Tensor& lse,
                                  bool merge,
                                  int64_t valid_kv_len);

// Fused Q quantize: K / V only here, Q is quantized inside the first round's kernel (attn_mxfp4_tqk_from_prepared_fuse_q).
std::vector<at::Tensor> quantize_mxfp4_tqk_kv_into(const at::Tensor& q,
                                                   const at::Tensor& k,
                                                   const at::Tensor& v,
                                                   const std::vector<at::Tensor>& kv_outputs,
                                                   bool nhd,
                                                   int64_t valid_kv_len);

void attn_mxfp4_tqk_from_prepared_fuse_q(const std::vector<at::Tensor>& tensors,
                                         at::Tensor& output,
                                         bool nhd,
                                         int64_t heads,
                                         int64_t sequence,
                                         const at::Tensor& lse,
                                         bool merge,
                                         int64_t valid_kv_len,
                                         const at::Tensor& q);

void attn_mxfp8_fwd(const at::Tensor& q,
                    const at::Tensor& k,
                    const at::Tensor& v,
                    at::Tensor& output,
                    bool nhd,
                    const at::Tensor& lse,
                    bool smooth_v,
                    const at::Tensor& rotation_signs,
                    const at::Tensor& rotation_mask);

std::vector<at::Tensor> quantize_mxfp8(const at::Tensor& q,
                                       const at::Tensor& k,
                                       const at::Tensor& v,
                                       bool nhd,
                                       int64_t valid_kv_len,
                                       bool smooth_v,
                                       const at::Tensor& rotation_signs,
                                       const at::Tensor& rotation_mask,
                                       const std::vector<at::Tensor>& kv_outputs = {});

// Test/benchmark hook: disable to force the generic MXFP8 Q/K quantizer.
void set_mxfp8_qk_fast_path(bool enabled);

// Test/benchmark hook: disable to force the channel-per-lane V quantizer.
void set_mxfp8_v_fast_path(bool enabled);

std::vector<at::Tensor> quantize_mxfp8_into(const at::Tensor& q,
                                            const at::Tensor& k,
                                            const at::Tensor& v,
                                            const std::vector<at::Tensor>& kv_outputs,
                                            bool nhd,
                                            int64_t valid_kv_len,
                                            bool smooth_v,
                                            const at::Tensor& rotation_signs,
                                            const at::Tensor& rotation_mask);

void attn_mxfp8_from_prepared(const std::vector<at::Tensor>& tensors,
                              at::Tensor& output,
                              bool nhd,
                              int64_t heads,
                              int64_t sequence,
                              const at::Tensor& lse,
                              bool merge,
                              int64_t valid_kv_len,
                              bool smooth_v);

// ---------------------------------------------------------------------------
// Per-head hybrid attention (BF16 outlier heads + quantized main heads)
// ---------------------------------------------------------------------------

// Main heads through E4M3 FP8 with per-tensor or per-head scales.
at::Tensor attn_phhybrid_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool nhd,
    int64_t outlier_heads,
    const std::string& main_head_method,
    double dynamic_ratio,
    int64_t dynamic_kmin,
    int64_t dynamic_kmax,
    const std::string& fp8_scale_mode,
    const std::string& outlier_mode,
    const std::string& fallback_backend,
    bool fallback_smooth_v,
    const std::optional<at::Tensor>& fallback_rot_signs,
    const std::optional<at::Tensor>& fallback_rot_mask,
    bool hmt);

// Main heads through Pure-MXFP4 (E2M1 QK and PV).
//
// `valid_kv_len` bounds the K/V extent: -1 means "the whole physical seq_kv".
// A ring round that carries a trimmed K/V block passes its real length so the
// quantizer's group scales and the attention bound both stop at the valid rows
// instead of reading the padding tail.
void attn_mxfp4_fwd_mapped(const at::Tensor& q,
                           const at::Tensor& k,
                           const at::Tensor& v,
                           at::Tensor& o,
                           bool nhd,
                           const at::Tensor& lse,
                           const at::Tensor& head_map,
                           bool merge = false,
                           bool hmt = false,
                           int64_t valid_kv_len = -1);

// Main heads through MXFP4 Q/K + MXFP8 P/V.
void attn_fp8_mixed_fwd_mapped(const at::Tensor& q,
                               const at::Tensor& k,
                               const at::Tensor& v,
                               at::Tensor& o,
                               bool nhd,
                               const at::Tensor& lse,
                               const at::Tensor& head_map,
                               bool merge = false,
                               int64_t valid_kv_len = -1);

// Outlier heads through SageAttention V2 MXFP8 instead of BF16.
void attn_mxfp8_fwd_mapped(const at::Tensor& q,
                           const at::Tensor& k,
                           const at::Tensor& v,
                           at::Tensor& output,
                           bool nhd,
                           const at::Tensor& lse,
                           bool smooth_v,
                           const at::Tensor& rot_signs,
                           const at::Tensor& rot_mask,
                           const at::Tensor& head_map,
                           bool merge = false,
                           int64_t valid_kv_len = -1);

// One round of the sequence-parallel ring: merges this round's K/V block into
// the caller's running O/LSE. The ring splits the sequence axis, so each rank
// sees the full head set and selects its own outlier heads per K/V block.
std::tuple<at::Tensor, at::Tensor> phhybrid_ring_round(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::optional<at::Tensor>& out,
    const std::optional<at::Tensor>& lse,
    const std::optional<double>& softmax_scale,
    bool nhd,
    int64_t outlier_heads,
    const std::string& main_head_method,
    double dynamic_ratio,
    int64_t dynamic_kmin,
    int64_t dynamic_kmax,
    const std::string& fp8_scale_mode,
    const std::string& outlier_mode,
    const std::string& fallback_backend,
    bool fallback_smooth_v,
    const std::optional<at::Tensor>& fallback_rot_signs,
    const std::optional<at::Tensor>& fallback_rot_mask,
    int64_t valid_kv_len,
    bool hmt);

namespace ring_attn {

std::tuple<at::Tensor, int64_t> ipc_get_handle_impl(const at::Tensor& src);
uint64_t ipc_open_peer_impl(int64_t device_index, const at::Tensor& handle_blob);
void ipc_close_peer_impl(int64_t device_index, const at::Tensor& handle_blob);
uint64_t ipc_p2p_copy_from_peer_ptr_impl(at::Tensor& dst, uint64_t peer_src, int64_t nbytes, bool non_blocking);
uint64_t ipc_p2p_copy_to_peer_ptr_impl(const at::Tensor& src, uint64_t peer_dst, int64_t nbytes, bool non_blocking);
void ipc_p2p_copy_wait_impl(uint64_t pending_copy);
void bind_ipc_control(pybind11::module_& module);

}  // namespace ring_attn
}  // namespace FLASH_NAMESPACE
