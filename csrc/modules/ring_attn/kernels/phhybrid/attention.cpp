/*******************************************************************************
********************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Per-head hybrid attention: BF16 outlier heads + quantized main heads.
 *
 * Decouples the head axis into two subsets that run through two different
 * attention engines but write into ONE shared output tensor:
 *
 *   outlier : the K heads with the largest K amax, left untouched in BF16.
 *             A hot key head spikes the softmax, which is what E4M3 (and far
 *             more so E2M1) Q/K cannot carry.
 *   main    : the remaining H-K heads, quantized by the caller's chosen engine
 *             -- per-tensor or per-head FP8 (E4M3), Pure-MXFP4 (E2M1 QK and
 *             PV), or Hybrid-MXFP4/MXFP8 (E2M1 QK + E4M3 PV).
 *
 * The outlier heads may be ANY subset of [0, H): they are not restricted to a
 * trailing range. Each engine receives a compact slot -> original head map, so:
 *   * the quantizers pack only the main heads, reading the source through the
 *     map (no BF16 gather buffer),
 *   * one attention launch covers all main heads regardless of how scattered
 *     they are, and
 *   * the epilogue writes each main head directly to its original position.
 * Nothing is ever staged for the full H heads and no host-side recombine runs.
 *
 * Main heads use the existing BF16, FP8, FP8 mixed, MXFP4, or MXFP8 kernels
 * with a slot map that preserves their positions in the output.
 *******************************************************************************
*******************/

#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "../../namespace_config.h"
#include "../../ops.hpp"
#include "hybrid_quant.hpp"

#include "../bf16/attention_device.hpp"
#include "../fp8/attention_device.hpp"

namespace FLASH_NAMESPACE {

namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
namespace phq = deep_symm::ring_attn::phhybrid;

int64_t const kHeadDim = 128;
double const kSoftmaxScale = 1.0 / std::sqrt(double(kHeadDim));

// ---------------------------------------------------------------------------
// Input validation requires packed BF16, B=1, Hq=Hkv,
// D=128. phhybrid supports self-attention only; Sq must equal Skv.
// ---------------------------------------------------------------------------
void check_phhybrid_inputs(at::Tensor const& q, at::Tensor const& k,
                           at::Tensor const& v, bool nhd,
                           int64_t outlier_heads, char const* name) {
  TORCH_CHECK(q.defined() && k.defined() && v.defined(), name,
              ": Q/K/V must be defined");
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu(), name,
              ": Q/K/V must be XPU tensors");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), name,
              ": Q/K/V must be on the same XPU");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 &&
                  k.scalar_type() == at::kBFloat16 &&
                  v.scalar_type() == at::kBFloat16,
              name, ": Q/K/V must be BF16");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, name,
              ": Q/K/V must be rank-4 tensors");
  TORCH_CHECK(k.sizes() == v.sizes(), name,
              ": K/V must have identical shapes");

  int64_t const batch = q.size(0);
  int64_t const heads = nhd ? q.size(2) : q.size(1);
  int64_t const kv_batch = k.size(0);
  int64_t const kv_heads = nhd ? k.size(2) : k.size(1);
  int64_t const sequence_q = nhd ? q.size(1) : q.size(2);
  int64_t const sequence_kv = nhd ? k.size(1) : k.size(2);
  int64_t const head_dim = q.size(3);
  TORCH_CHECK(k.size(3) == head_dim, name,
              ": Q/K/V must have the same head dimension");
  TORCH_CHECK(batch == kv_batch && batch == 1, name,
              ": batch=1 only (got batch=", batch,
              "; fold batch>1 into the head axis before calling)");
  TORCH_CHECK(heads == kv_heads && heads == v.size(nhd ? 2 : 1), name,
              ": Q/K/V must have the same head count");
  TORCH_CHECK(heads <= phq::kMaxHeads, name, ": head count must be <= ",
              phq::kMaxHeads, " (got ", heads, ")");
  TORCH_CHECK(head_dim == 128, name, ": only D=128 is supported (got ",
              head_dim, ")");
  TORCH_CHECK(sequence_q > 0 && sequence_kv > 0 && outlier_heads >= 0 &&
                  outlier_heads < heads,
              name,
              ": Sq/Skv must be positive and outlier_heads must be in "
              "[0, heads), got ",
              outlier_heads, " for H=", heads);

  // Packed layouts only: the engines derive their batch/head pitches from the
  // head count, so a non-canonical stride would silently mis-address.
  int64_t const q_seq_stride = nhd ? heads * head_dim : head_dim;
  int64_t const q_head_stride = nhd ? head_dim : sequence_q * head_dim;
  int64_t const q_batch_stride = heads * sequence_q * head_dim;
  int64_t const kv_seq_stride = nhd ? heads * head_dim : head_dim;
  int64_t const kv_head_stride = nhd ? head_dim : sequence_kv * head_dim;
  int64_t const kv_batch_stride = heads * sequence_kv * head_dim;
  int64_t const expected_q[4] = {q_batch_stride,
                                nhd ? q_seq_stride : q_head_stride,
                                nhd ? q_head_stride : q_seq_stride, 1};
  int64_t const expected_kv[4] = {kv_batch_stride,
                                 nhd ? kv_seq_stride : kv_head_stride,
                                 nhd ? kv_head_stride : kv_seq_stride, 1};
  for (int dim = 1; dim < 4; ++dim) {
    TORCH_CHECK(q.stride(dim) == expected_q[dim], name, ": Q must use packed ",
                nhd ? "NHD" : "HND", " layout");
    TORCH_CHECK(k.stride(dim) == expected_kv[dim] &&
                    v.stride(dim) == expected_kv[dim],
                name, ": K/V must use packed ", nhd ? "NHD" : "HND",
                " layout");
  }
}

// Builds the outlier partition from K, together with the per-head K amax
// table that seeds the FP8 calibration. K-amax is the deployed selector; the
// former Q / QK scans are intentionally gone, so every call has exactly one
// selector and one scan length.
struct Selected {
  phq::Partition partition;
  std::vector<float> k_head_amax;
};

Selected run_head_partition(sycl::queue& queue, at::Tensor const& k,
                            phq::Layout const& kv_layout, int outlier_heads,
                            float ratio, int kmin, int kmax,
                            int scan_len = -1) {
  Selected out;
  auto const* k_ptr = reinterpret_cast<Bf16 const*>(k.data_ptr());
  // Compute the K per-head amax table once and reuse it for both outlier
  // selection and FP8 scale calibration (avoids a duplicate full-K scan).
  // scan_len stops the table at the valid K/V prefix: rows past it are
  // padding, and their garbage would both mis-select the outlier heads and
  // inflate the FP8 scales until valid rows quantize to zero.
  phq::head_amax_table<Bf16>(queue, k_ptr, kv_layout, out.k_head_amax,
                             scan_len);
  out.partition =
      ratio > 0.0f
          ? phq::select_outliers_dynamic(out.k_head_amax.data(), kv_layout.B,
                                         kv_layout.H, ratio, kmin, kmax)
          : phq::select_outliers(out.k_head_amax.data(), kv_layout.B,
                                 kv_layout.H, outlier_heads);
  return out;
}

// Copies the compact device slot map into an at::Tensor that stays alive for
// the duration of the launches.
at::Tensor upload_head_map(sycl::queue& queue, phq::Partition const& partition,
                           int heads_main, at::Device const& device) {
  auto map = at::empty({int64_t(heads_main)},
                       at::TensorOptions().dtype(at::kInt).device(device));
  queue
      .memcpy(map.data_ptr<int>(), partition.slot_to_head.data(),
              size_t(heads_main) * sizeof(int))
      .wait_and_throw();
  return map;
}

// Placeholder for "this caller does not want LSE".
//
// Every engine takes LSE by non-const reference, but each one treats an EMPTY
// tensor as "no LSE": the drivers derive `lse_ptr` as
// `lse.defined() && lse.numel() > 0 ? lse.data_ptr<float>() : nullptr`, and the
// kernels only store LSE when that pointer is non-null. Handing over a 0-element
// tensor therefore selects the no-LSE code path without changing any signature.
at::Tensor no_lse(at::TensorOptions const& options) {
  return at::empty({0}, options.dtype(at::kFloat));
}

// ---------------------------------------------------------------------------
// Zero-copy NHD view
// ---------------------------------------------------------------------------
// DeepSymm's attention engines are NHD-only ([B, S, H, D]) but read their
// pitches straight off the tensor. An HND input ([B, H, S, D]) therefore needs
// no copy and no transpose kernel: a permuted view reports {H*S*D, D, S*D, 1}
// over the same storage.
at::Tensor as_nhd(at::Tensor const& t, bool nhd) {
  return nhd ? t : t.permute({0, 2, 1, 3});
}

// ---------------------------------------------------------------------------
// BF16 outlier heads
// ---------------------------------------------------------------------------
// The outliers stay BF16, but they are packed into a compact [1, S, K, D]
// buffer so ONE launch covers the whole outlier set regardless of how
// scattered it is.
//
// This mirrors the MXFP8 fallback (one `attn_mxfp8_fwd_mapped` call) and the
// quantized main-head engines: the engine tiles `K` compact slots and the
// supplied slot -> original-head map redirects the O/LSE stores back to each
// head's real position.
//
// The difference from MXFP8 is that BF16 has no quantizer to fold the pack
// into, so the pack is an explicit `index_select` of the K selected heads.
// That copies (K/H) of Q/K/V, and it is a net win even though the copy is not
// free: the previous run-sliced form fed the engine a strided head view whose
// true head pitch defeated its vectorized loads. Measured at H=40, S=75600,
// outlier-phase TOPS rose from 283.7 to 311.1 at K=1, 305.8 to 342.5 at K=4
// (one run) and 299.0 to 366.8 at K=8 (eight runs), i.e. the gain comes from
// contiguous operands, not only from issuing fewer launches.
void run_bf16_outliers(at::Tensor const& q, at::Tensor const& k,
                       at::Tensor const& v, at::Tensor& output,
                       phq::Partition const& partition, int heads, int seq_q,
                       int seq_kv, bool nhd, sycl::queue& queue,
                       at::Tensor const* lse = nullptr, float softmax_scale = 0.0f,
                       bool accumulate = false) {
  at::Tensor q_nhd = as_nhd(q, nhd);
  at::Tensor k_nhd = as_nhd(k, nhd);
  at::Tensor v_nhd = as_nhd(v, nhd);
  at::Tensor o_nhd = as_nhd(output, nhd);
  auto const float_options = q.options().dtype(at::kFloat);

  // The BF16 epilogue indexes LSE as q*stride(1) + o_head*stride(2), so hand it
  // the [B, Sq, H] permuted view over the shared [B, H, Sq] storage
  // (stride(1)=1, stride(2)=Sq). With the map, o_head is the ORIGINAL head and
  // the store lands in that head's slot with no per-run bookkeeping.
  at::Tensor lse_full =
      lse != nullptr ? lse->permute({0, 2, 1}) : no_lse(float_options);

  // Collect the outlier set in head order. One element per selected head keeps
  // the map small and makes the compact slot order deterministic.
  std::vector<int> selected;
  selected.reserve(size_t(heads));
  for (int h = 0; h < heads; ++h) {
    if (partition.mask[h] != 0) {
      selected.push_back(h);
    }
  }
  if (selected.empty()) {
    return;
  }

  // Gather the outliers' Q/K/V into a compact [1, S, K, D] buffer. index_select
  // on the head axis of the NHD view copies only the K selected heads, so the
  // traffic is (K/H) of one operand instead of the whole tensor.
  at::Tensor idx = at::empty({int64_t(selected.size())},
                             at::TensorOptions().dtype(at::kLong).device(q.device()));
  std::vector<int64_t> selected64(selected.begin(), selected.end());
  queue
      .memcpy(idx.data_ptr<int64_t>(), selected64.data(),
              selected64.size() * sizeof(int64_t))
      .wait_and_throw();
  at::Tensor q_compact = q_nhd.index_select(2, idx).contiguous();
  at::Tensor k_compact = k_nhd.index_select(2, idx).contiguous();
  at::Tensor v_compact = v_nhd.index_select(2, idx).contiguous();

  // slot -> original head, in the order the compact buffer was packed.
  at::Tensor head_map = at::empty({int64_t(selected.size())},
                                  at::TensorOptions().dtype(at::kInt).device(q.device()));
  queue
      .memcpy(head_map.data_ptr<int>(), selected.data(),
              selected.size() * sizeof(int))
      .wait_and_throw();

  // O and LSE are the FULL tensors: the engine's store address comes from the
  // caller-supplied strides, and the map redirects each compact slot to its
  // original head, so a scattered set lands in place in the caller's output.
  //
  // A ring round passes the caller's softmax_scale and accumulate=true so the
  // epilogue merges this round's block into the running LSE; the single-card
  // caller keeps the fixed 1/sqrt(D) scale and overwrites.
  deep_symm::ring_attn::bf16::run_mapped<128, true, true>(
      q_compact, k_compact, v_compact, o_nhd, lse_full,
      accumulate ? softmax_scale : float(kSoftmaxScale), seq_kv, accumulate,
      queue, head_map.data_ptr<int>());
}


// ---------------------------------------------------------------------------
// FP8 main heads
// ---------------------------------------------------------------------------
// Quantizes the main heads into compact HND E4M3 operands using per-tensor or
// per-head scales from the K-only calibration, then runs the E4M3 engine over
// them. The engine's slot map redirects the O/LSE stores to the original heads,
// so a scattered main set lands in place in the caller's output.
void run_fp8_main(sycl::queue& queue, at::Tensor const& q, at::Tensor const& k,
                  at::Tensor const& v, at::Tensor& output,
                  phq::Partition const& partition,
                  std::vector<float> const& k_head_amax, int heads, int seq_q,
                  int seq_kv, bool nhd, bool per_head_scale,
                  at::Device const& device, at::Tensor const* merge_lse = nullptr,
                  bool accumulate = false, int valid_kv_len = -1,
                  bool hmt = false) {
  int const h_main = partition.heads_main;
  TORCH_CHECK(h_main > 0,
              "attn_phhybrid: every head was selected as an outlier; lower "
              "outlier_heads (or raise dynamic_kmax)");
  // The fused FWHT is only instantiated for these head dimensions.
  hmt = hmt && phq::hmt_supported_dim(int(kHeadDim));
  auto const byte_options = q.options().dtype(at::kByte);
  auto const float_options = q.options().dtype(at::kFloat);

  at::Tensor head_map = upload_head_map(queue, partition, h_main, device);
  phq::Fp8Scales const calib =
      phq::fp8_calibration(k_head_amax, partition, per_head_scale);
  // Q and K are rotated under HMT, so their codes were scaled down by the
  // margin; V is not rotated and keeps the raw calibration.
  phq::HmtScales const hmtq = hmt ? phq::hmt_qk_scales(calib, int(kHeadDim))
                                  : phq::HmtScales{};

  int64_t const q_elems = int64_t(h_main) * seq_q * kHeadDim;
  int64_t const kv_elems = int64_t(h_main) * seq_kv * kHeadDim;
  at::Tensor q_fp8 = at::empty({q_elems}, byte_options);
  at::Tensor k_fp8 = at::empty({kv_elems}, byte_options);
  at::Tensor v_fp8 = at::empty_like(k_fp8);
  at::Tensor inv_slot = at::empty({int64_t(h_main)}, float_options);
  queue
      .memcpy(inv_slot.data_ptr<float>(), calib.inv_slot.data(),
              size_t(h_main) * sizeof(float))
      .wait_and_throw();

  phq::Layout q_layout(1, heads, seq_q, int(kHeadDim), nhd);
  phq::Layout kv_layout(1, heads, seq_kv, int(kHeadDim), nhd);
  auto const* slot_to_head = head_map.data_ptr<int>();
  float const* inv = inv_slot.data_ptr<float>();

  phq::launch_quant_main_fp8<Bf16>(
      queue, reinterpret_cast<Bf16 const*>(k.data_ptr()),
      k_fp8.data_ptr<uint8_t>(), slot_to_head, inv, kv_layout, h_main, hmt);
  phq::launch_quant_main_fp8<Bf16>(
      queue, reinterpret_cast<Bf16 const*>(q.data_ptr()),
      q_fp8.data_ptr<uint8_t>(), slot_to_head, inv, q_layout, h_main, hmt);
  // V is never rotated: HMT conditions the Q.K^T product, and rotating V would
  // change the attention result instead of just its numerical range. The dequant
  // scale below is shared with Q/K, so V's codes are unaffected by the margin
  // only because V keeps using the unadjusted inverse.
  phq::launch_quant_main_fp8<Bf16>(
      queue, reinterpret_cast<Bf16 const*>(v.data_ptr()),
      v_fp8.data_ptr<uint8_t>(), slot_to_head, inv, kv_layout, h_main,
      /*hmt=*/false);

  // The compact HND staging is presented to the NHD-only engine as a permuted
  // 4-D view over the same bytes: [1, h, S, D] -> [1, S, h, D]. The batch axis
  // must stay explicit because the engine reads size(0) as the batch.
  auto const to_nhd = [](at::Tensor const& t, int h, int s) {
    return t.view({1, int64_t(h), int64_t(s), kHeadDim}).permute({0, 2, 1, 3});
  };
  at::Tensor q_stage = to_nhd(q_fp8, h_main, seq_q);
  at::Tensor k_stage = to_nhd(k_fp8, h_main, seq_kv);
  at::Tensor v_stage = to_nhd(v_fp8, h_main, seq_kv);
  at::Tensor o_nhd = as_nhd(output, nhd);
  // Single-card calls consume no LSE; a ring round passes the running [B,H,Sq]
  // accumulator so the epilogue can merge this round's block into it. The FP8
  // engine shares the BF16 epilogue, which indexes LSE as
  // q*stride(1) + o_head*stride(2), so hand it the [B, Sq, H] permuted view
  // (stride(1)=1, stride(2)=Sq) over the same [B, H, Sq] storage.
  at::Tensor lse_for_engine =
      merge_lse != nullptr ? merge_lse->permute({0, 2, 1}) : no_lse(q.options());
  int const kv_len = valid_kv_len < 0 ? seq_kv : valid_kv_len;

  if (per_head_scale) {
    // Per-slot dequant scales. MHA means the KV head of slot i is slot i, so the
    // slot-ordered table indexes all three operands. Q/K and V keep separate
    // tables because HMT rescales only the rotated pair.
    at::Tensor scale_slot = at::empty({int64_t(h_main)}, float_options);
    queue
        .memcpy(scale_slot.data_ptr<float>(), calib.scale_slot.data(),
                size_t(h_main) * sizeof(float))
        .wait_and_throw();
    at::Tensor scale_slot_qk = scale_slot;
    if (hmt) {
      scale_slot_qk = at::empty({int64_t(h_main)}, float_options);
      queue
          .memcpy(scale_slot_qk.data_ptr<float>(), hmtq.scale_slot_qk.data(),
                  size_t(h_main) * sizeof(float))
          .wait_and_throw();
    }
    if (accumulate) {
      deep_symm::ring_attn::fp8::run_mapped<true, true, true>(
          q_stage, k_stage, v_stage, o_nhd, lse_for_engine, float(kSoftmaxScale),
          /*scale_q=*/1.0f, /*scale_k=*/1.0f, /*scale_v=*/1.0f, kv_len, queue,
          slot_to_head, scale_slot_qk.data_ptr<float>(),
          scale_slot_qk.data_ptr<float>(), scale_slot.data_ptr<float>());
    } else {
      deep_symm::ring_attn::fp8::run_mapped<true, true, false>(
          q_stage, k_stage, v_stage, o_nhd, lse_for_engine, float(kSoftmaxScale),
          /*scale_q=*/1.0f, /*scale_k=*/1.0f, /*scale_v=*/1.0f, kv_len, queue,
          slot_to_head, scale_slot_qk.data_ptr<float>(),
          scale_slot_qk.data_ptr<float>(), scale_slot.data_ptr<float>());
    }
  } else {
    float const s = calib.scale_per_tensor;
    float const sqk = hmt ? hmtq.scale_qk_per_tensor : s;
    if (accumulate) {
      deep_symm::ring_attn::fp8::run_mapped<true, true, true>(
          q_stage, k_stage, v_stage, o_nhd, lse_for_engine, float(kSoftmaxScale),
          sqk, sqk, s,
          kv_len, queue, slot_to_head, nullptr, nullptr, nullptr);
    } else {
      deep_symm::ring_attn::fp8::run_mapped<true, true, false>(
          q_stage, k_stage, v_stage, o_nhd, lse_for_engine, float(kSoftmaxScale),
          sqk, sqk, s,
          kv_len, queue, slot_to_head, nullptr, nullptr, nullptr);
    }
  }
}

}  // namespace

// ===========================================================================
// Public entry point
// ===========================================================================
// Splits the head axis at runtime into BF16 outliers and quantized main heads,
// then runs both into the caller's single output tensor.
//
// All three main_head_method values share the same structure: one attention
// launch covers every main head (whatever its original index), the quantizers
// read the source through the slot map, and the epilogue writes each main head
// to its original position. Outliers take the same shape -- packed into a
// compact buffer, one launch, written back through the map -- whether they run
// on the BF16 engine or the MXFP8 fallback.
at::Tensor attn_phhybrid_fwd(at::Tensor const& q, at::Tensor const& k,
                            at::Tensor const& v, bool nhd,
                            int64_t outlier_heads,
                            std::string const& main_head_method,
                            double dynamic_ratio, int64_t dynamic_kmin,
                            int64_t dynamic_kmax,
                            std::string const& fp8_scale_mode,
                            std::string const& outlier_mode,
                            std::string const& fallback_backend,
                            bool fallback_smooth_v,
                            std::optional<at::Tensor> const& fallback_rot_signs,
                            std::optional<at::Tensor> const& fallback_rot_mask,
                            bool hmt) {
  check_phhybrid_inputs(q, k, v, nhd, outlier_heads, "attn_phhybrid");
  TORCH_CHECK(main_head_method == "fp8" || main_head_method == "v3_pure" ||
                  main_head_method == "v3_hybrid",
              "attn_phhybrid: main_head_method must be 'fp8', 'v3_pure', or "
              "'v3_hybrid'");
  TORCH_CHECK(fp8_scale_mode == "per_head" || fp8_scale_mode == "per_tensor",
              "attn_phhybrid: fp8_scale_mode must be 'per_head' or "
              "'per_tensor'");
  TORCH_CHECK(outlier_mode == "k",
              "attn_phhybrid: outlier_mode must be 'k' (K-amax is the only "
              "supported selector)");
  TORCH_CHECK(fallback_backend == "bf16" || fallback_backend == "mxfp8",
              "attn_phhybrid: fallback_backend must be 'bf16' or 'mxfp8'");

  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();

  int const heads = int(nhd ? q.size(2) : q.size(1));
  int const seq_q = int(nhd ? q.size(1) : q.size(2));
  int const seq_kv = int(nhd ? k.size(1) : k.size(2));
  TORCH_CHECK(seq_q == seq_kv,
              "attn_phhybrid: self-attention only (Sq must equal Skv); "
              "cross-attention is not supported");

  // Dynamic thresholding reuses the same amax table, so it costs nothing extra.
  bool const use_dynamic = dynamic_ratio > 0.0;
  int kmin = int(dynamic_kmin);
  int kmax = int(dynamic_kmax);
  if (kmax <= 0) {
    kmax = int(outlier_heads);
  }
  kmax = std::min(kmax, std::min(int(outlier_heads), heads - 1));
  kmin = std::min(kmin, std::max(0, kmax));
  float const ratio = use_dynamic ? float(dynamic_ratio) : -1.0f;

  phq::Layout q_layout(1, heads, seq_q, int(kHeadDim), nhd);
  phq::Layout kv_layout(1, heads, seq_kv, int(kHeadDim), nhd);
  // The single-card call has no trimmed K/V tail, so the scan covers all rows.
  Selected const sel = run_head_partition(queue, k, kv_layout,
                                          int(outlier_heads), ratio, kmin,
                                          kmax, /*scan_len=*/-1);
  int const h_main = sel.partition.heads_main;
  TORCH_CHECK(h_main > 0,
              "attn_phhybrid: every head was selected as an outlier; lower "
              "outlier_heads (or raise dynamic_kmax)");
  int const outlier_count = heads - h_main;

  auto output = at::empty(q.sizes(), q.options());

  // ---- main heads ----
  if (main_head_method == "fp8") {
    run_fp8_main(queue, q, k, v, output, sel.partition, sel.k_head_amax, heads,
                 seq_q, seq_kv, nhd, fp8_scale_mode == "per_head", q.device(),
                 /*merge_lse=*/nullptr, /*accumulate=*/false, /*valid_kv_len=*/-1,
                 /*hmt=*/hmt);
  } else {
    at::Tensor head_map = upload_head_map(queue, sel.partition, h_main,
                                          q.device());
    at::Tensor lse = no_lse(q.options());
    if (main_head_method == "v3_pure") {
      attn_mxfp4_fwd_mapped(q, k, v, output, nhd, lse, head_map, false, hmt);
    } else {
      attn_fp8_mixed_fwd_mapped(q, k, v, output, nhd, lse, head_map);
    }
  }

  // ---- outlier heads ----
  if (outlier_count > 0) {
    if (fallback_backend == "mxfp8") {
      std::vector<int> selected;
      selected.reserve(size_t(outlier_count));
      for (int h = 0; h < heads; ++h) {
        if (sel.partition.mask[h] != 0) {
          selected.push_back(h);
        }
      }
      at::Tensor outlier_map = at::empty(
          {int64_t(selected.size())},
          at::TensorOptions().dtype(at::kInt).device(q.device()));
      queue
          .memcpy(outlier_map.data_ptr<int>(), selected.data(),
                  selected.size() * sizeof(int))
          .wait_and_throw();
      at::Tensor rot_signs = fallback_rot_signs.value_or(at::Tensor());
      at::Tensor rot_mask = fallback_rot_mask.value_or(at::Tensor());
      at::Tensor lse = no_lse(q.options());
      attn_mxfp8_fwd_mapped(q, k, v, output, nhd, lse, fallback_smooth_v,
                            rot_signs, rot_mask, outlier_map);
    } else {
      run_bf16_outliers(q, k, v, output, sel.partition, heads, seq_q, seq_kv,
                        nhd, queue);
    }
  }
  return output;
}

// ---------------------------------------------------------------------------
// Ring round
// ---------------------------------------------------------------------------
// One round of the sequence-parallel ring. The ring slices the SEQUENCE axis,
// so every rank holds all heads and computes its own head split from each
// incoming K/V block; ranks and rounds may therefore pick different outlier
// heads. That is harmless: each head owns a fixed [b, h, s] slot in the shared
// [B, H, Sq] base-2 LSE and [B, Sq, H, D] (or HND) BF16 output, and both the
// quantized main-head engines and the outlier engine (MXFP8 or BF16) merge in
// the same log2 domain.
std::tuple<at::Tensor, at::Tensor> phhybrid_ring_round(
    at::Tensor const& q, at::Tensor const& k, at::Tensor const& v,
    std::optional<at::Tensor> const& out_arg,
    std::optional<at::Tensor> const& lse_arg,
    std::optional<double> const& softmax_scale, bool nhd,
    int64_t outlier_heads, std::string const& main_head_method,
    double dynamic_ratio, int64_t dynamic_kmin, int64_t dynamic_kmax,
    std::string const& fp8_scale_mode, std::string const& outlier_mode,
    std::string const& fallback_backend, bool fallback_smooth_v,
    std::optional<at::Tensor> const& fallback_rot_signs,
    std::optional<at::Tensor> const& fallback_rot_mask,
    int64_t valid_kv_len, bool hmt) {
  check_phhybrid_inputs(q, k, v, nhd, outlier_heads, "attn_phhybrid_ring_round");
  TORCH_CHECK(main_head_method == "fp8" || main_head_method == "v3_pure" ||
                  main_head_method == "v3_hybrid",
              "attn_phhybrid_ring_round: main_head_method must be 'fp8', "
              "'v3_pure', or 'v3_hybrid'");
  TORCH_CHECK(fp8_scale_mode == "per_head" || fp8_scale_mode == "per_tensor",
              "attn_phhybrid_ring_round: fp8_scale_mode must be 'per_head' or "
              "'per_tensor'");
  TORCH_CHECK(outlier_mode == "k",
              "attn_phhybrid_ring_round: outlier_mode must be 'k' (K-amax is "
              "the only supported selector)");
  TORCH_CHECK(fallback_backend == "bf16" || fallback_backend == "mxfp8",
              "attn_phhybrid_ring_round: fallback_backend must be 'bf16' or "
              "'mxfp8'");
  TORCH_CHECK(out_arg.has_value() == lse_arg.has_value(),
              "attn_phhybrid_ring_round: out and lse must be provided together");

  c10::DeviceGuard device_guard(q.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();

  int const heads = int(nhd ? q.size(2) : q.size(1));
  int const seq_q = int(nhd ? q.size(1) : q.size(2));
  int const seq_kv = int(nhd ? k.size(1) : k.size(2));
  TORCH_CHECK(seq_q == seq_kv,
              "attn_phhybrid_ring_round: self-attention only (Sq must equal "
              "Skv); cross-attention is not supported");
  int const kv_len = valid_kv_len < 0 ? seq_kv : int(valid_kv_len);
  TORCH_CHECK(kv_len > 0 && kv_len <= seq_kv,
              "attn_phhybrid_ring_round: valid_kv_len must be in [1, Skv] or -1");
  double const scale = softmax_scale.value_or(1.0 / std::sqrt(double(kHeadDim)));
  // Only the accumulating BF16 outlier launches consume a caller-supplied scale:
  // the FP8 path and both mapped MX engines hard-code 1/sqrt(D), and the BF16
  // overwrite path uses the default too. Accepting a different value here would
  // silently mix two scales across engines and across ring rounds, so reject it
  // rather than return quietly wrong attention. This mirrors
  // ring_attn_ipc_forward, which rejects the same thing for the same reason.
  TORCH_CHECK(std::abs(scale - 1.0 / std::sqrt(double(kHeadDim))) <=
                  1e-6 * (1.0 / std::sqrt(double(kHeadDim))),
              "attn_phhybrid_ring_round: a custom softmax_scale is not supported; "
              "the FP8 and MX main engines and the BF16 overwrite path use the "
              "built-in 1/sqrt(D)");

  bool const merging = out_arg.has_value();
  at::Tensor out = merging ? *out_arg : at::empty(q.sizes(), q.options());
  // Two epilogue families, two LSE indexing conventions:
  //   * MXFP4 / FP8-mixed / MXFP8 hard-code b*H*Sq + o_head*Sq + q  -> [B, H, Sq]
  //   * BF16 / FP8 index q*stride(1) + o_head*stride(2)             -> [B, Sq, H] view
  // Keeping the ring state in contiguous [B, H, Sq] lets MXFP4/FP8-mixed/MXFP8
  // use it directly while BF16/FP8 address the exact same elements in place
  // through a zero-copy .permute({0, 2, 1}) view.
  at::Tensor lse =
      merging ? *lse_arg
              : at::empty({q.size(0), int64_t(heads), int64_t(seq_q)},
                          q.options().dtype(at::kFloat));
  if (merging) {
    TORCH_CHECK(out.device() == q.device() &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == q.sizes(),
                "attn_phhybrid_ring_round: out must be contiguous BF16 "
                "matching Q's shape on Q's device");
    TORCH_CHECK(
        lse.device() == q.device() && lse.scalar_type() == at::kFloat &&
            lse.is_contiguous() &&
            lse.sizes() ==
                at::IntArrayRef({q.size(0), int64_t(heads), int64_t(seq_q)}),
        "attn_phhybrid_ring_round: lse must be contiguous float32 [B, H, Sq] "
        "on Q's device");
  }

  bool const use_dynamic = dynamic_ratio > 0.0;
  int kmin = int(dynamic_kmin);
  int kmax = int(dynamic_kmax);
  if (kmax <= 0) {
    kmax = int(outlier_heads);
  }
  kmax = std::min(kmax, std::min(int(outlier_heads), heads - 1));
  kmin = std::min(kmin, std::max(0, kmax));
  float const ratio = use_dynamic ? float(dynamic_ratio) : -1.0f;

  phq::Layout q_layout(1, heads, seq_q, int(kHeadDim), nhd);
  phq::Layout kv_layout(1, heads, seq_kv, int(kHeadDim), nhd);
  Selected const sel = run_head_partition(queue, k, kv_layout,
                                          int(outlier_heads), ratio, kmin,
                                          kmax, valid_kv_len);
  int const h_main = sel.partition.heads_main;
  TORCH_CHECK(h_main > 0, "attn_phhybrid_ring_round: no main heads left");
  int const outlier_count = heads - h_main;

  // ---- main heads ----
  if (main_head_method == "fp8") {
    run_fp8_main(queue, q, k, v, out, sel.partition, sel.k_head_amax, heads,
                 seq_q, seq_kv, nhd, fp8_scale_mode == "per_head", q.device(),
                 &lse, merging, kv_len, /*hmt=*/hmt);
  } else {
    at::Tensor head_map =
        upload_head_map(queue, sel.partition, h_main, q.device());
    if (main_head_method == "v3_pure") {
      attn_mxfp4_fwd_mapped(q, k, v, out, nhd, lse, head_map, merging, hmt,
                            kv_len);
    } else {
      attn_fp8_mixed_fwd_mapped(q, k, v, out, nhd, lse, head_map, merging,
                                kv_len);
    }
  }

  // ---- outlier heads ----
  if (outlier_count > 0) {
    if (fallback_backend == "mxfp8") {
      std::vector<int> selected;
      selected.reserve(size_t(outlier_count));
      for (int h = 0; h < heads; ++h) {
        if (sel.partition.mask[h] != 0) {
          selected.push_back(h);
        }
      }
      at::Tensor outlier_map = at::empty(
          {int64_t(selected.size())},
          at::TensorOptions().dtype(at::kInt).device(q.device()));
      queue
          .memcpy(outlier_map.data_ptr<int>(), selected.data(),
                  selected.size() * sizeof(int))
          .wait_and_throw();
      at::Tensor rot_signs = fallback_rot_signs.value_or(at::Tensor());
      at::Tensor rot_mask = fallback_rot_mask.value_or(at::Tensor());
      attn_mxfp8_fwd_mapped(q, k, v, out, nhd, lse, fallback_smooth_v,
                            rot_signs, rot_mask, outlier_map, merging, kv_len);
    } else {
      run_bf16_outliers(q, k, v, out, sel.partition, heads, seq_q, kv_len, nhd,
                        queue, &lse, float(scale), merging);
    }
  }
  return {out, lse};
}

}  // namespace FLASH_NAMESPACE
