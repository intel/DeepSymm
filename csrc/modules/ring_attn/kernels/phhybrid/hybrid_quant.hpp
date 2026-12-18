/*******************************************************************************
********************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Per-head outlier selection for DeepSymm's hybrid attention driver.
 *
 * Scan K for per-head amax, then partition outliers deterministically using
 * top-k or a relative threshold. The partition feeds the per-precision
 * quantizers directly through their `head_map` argument.
 *
 * Why K only: a hot key head spikes the softmax, which is what E4M3 (and far
 * more so E2M1) Q/K cannot carry. Outliers are k outlier heads that stay in
 * BF16; the remaining H-k "main" heads are quantized. Selection is shared
 * across the batch (per-head amax is maxed over B) because attention indexes
 * heads by original position.
 *
 * Grid is (b, h) x sequence chunks, one work group per (b, h, chunk), and each
 * work group writes ONE partial to a slot of its own. This is deliberately not
 * an atomic fold into a per-head accumulator: that needs a zeroing memset whose
 * interaction with the atomic proved nondeterministic upstream, whereas unique
 * slots are deterministic by construction and the host reduces the (few KB)
 * table for free.
 *******************************************************************************
*******************/

#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// CUTE_UNROLL / CUTLASS_PRAGMA_UNROLL and the float_8bit conversion types.
#include "cutlass/cutlass.h"

#include "../../quantization/fp8_quantization.hpp"

namespace deep_symm::ring_attn::phhybrid {

using SyclBf16 = sycl::ext::oneapi::bfloat16;
using deep_symm::quantization::fp8::to_e4m3_hw;

// Attention is dispatched with a 128-entry head map indexed by compact slot.
constexpr int kMaxHeads = 128;
constexpr float kFp8Max = 448.0f;  // E4M3 max magnitude
constexpr int kWgSize = 256;
constexpr int kSubGroups = kWgSize / 32;
constexpr int kVec = 8;        // elements per lane: 16 B BF16 in
constexpr int kSeqChunk = 128;  // tokens per (head, work group)

// Naturally aligned so the compiler emits one wide access per load.
template <typename U, int N>
struct alignas(sizeof(U) * N) Vec {
  U v[N];
};

inline unsigned int fpos_bits(float x) { return sycl::bit_cast<unsigned int>(x); }

// ---------------------------------------------------------------------------
// Element addressing. `head_dim` is the unit pitch; only the token pitch and
// the head pitch depend on HND vs NHD, exactly as the quantizers already
// express it.
// ---------------------------------------------------------------------------
struct Layout {
  int B = 1, H = 1, S = 1, D = 128;
  bool nhd = false;
  size_t stride_b = 0, stride_h = 0, stride_s = 0;

  Layout() = default;
  Layout(int B_, int H_, int S_, int D_, bool nhd_)
      : B(B_), H(H_), S(S_), D(D_), nhd(nhd_) {
    if (nhd) {
      stride_h = D;
      stride_s = size_t(H) * D;
    } else {
      stride_h = size_t(S) * D;
      stride_s = D;
    }
    stride_b = size_t(H) * S * D;
  }
};

inline int num_chunks(int S) { return (S + kSeqChunk - 1) / kSeqChunk; }

// One partial per (b, h, seq chunk).
inline size_t num_partials(Layout const& lay) {
  return size_t(lay.B) * lay.H * num_chunks(lay.S);
}

// ---------------------------------------------------------------------------
// Per-head amax of K in one launch.
//
// NHD schedules all heads of the same sequence chunk in adjacent work groups so
// concurrent groups share the L2/L3 cache lines of those token rows instead of
// thrashing across H*D token strides.
// ---------------------------------------------------------------------------
struct HeadAmaxKTag {};

template <typename T>
struct HeadAmax {
  T const* k;
  float* partial;  // [B*H][chunks], one slot per work group
  int B, H, S, chunks, head_dim;
  size_t stride_b, stride_h, stride_s;
  bool nhd = false;
  // Rows that actually carry K/V. A ring round may hand over a full physical
  // block with a trimmed valid prefix, and scanning past it would let padding
  // garbage drive outlier selection and inflate the FP8 main-head scales until
  // valid rows quantize to zero. Defaults to S, which is every existing caller.
  int scan_len = -1;

  HeadAmax() = default;
  HeadAmax(T const* k_, float* a, Layout const& l)
      : k(k_),
        partial(a),
        B(l.B),
        H(l.H),
        S(l.S),
        chunks(num_chunks(l.S)),
        head_dim(l.D),
        stride_b(l.stride_b),
        stride_h(l.stride_h),
        stride_s(l.stride_s),
        nhd(l.nhd) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    // GRF 128 for the amax scan: it reduces, so many resident work groups keep
    // memory requests in flight.
    return syclex::properties{syclex::sub_group_size<32>,
                              intelex::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) {
      run<128>(item);
    } else if (head_dim == 256) {
      run<256>(item);
    } else {
      run<64>(item);
    }
  }

  // Subgroup shuffle then one fold over kSubGroups: no per-thread SLM staging
  // and a single barrier.
  static float block_max(sycl::nd_item<1> item, float local_max) {
    auto slm = sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kSubGroups]>(item.get_group());
    float* s = *slm;
    auto sg = item.get_sub_group();
    float sg_max = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>{});
    if (sg.get_local_id()[0] == 0) {
      s[sg.get_group_id()[0]] = sg_max;
    }
    sycl::group_barrier(item.get_group());
    float m = s[0];
    CUTE_UNROLL
    for (int i = 1; i < kSubGroups; ++i) {
      m = sycl::fmax(m, s[i]);
    }
    return m;
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kTPT = HeadDim / kVec;   // threads per token row
    constexpr int kRows = kWgSize / kTPT;  // rows one pass covers

    int const wg = int(item.get_group(0));
    int const total_bh = B * H;
    // Same transposed ordering as QuantMainFp8::run: head-fastest for NHD
    // sources, chunk-fastest for HND, so the innermost axis is the one with the
    // smaller stride.
    int const bh = nhd ? (wg % total_bh) : (wg / chunks);
    int const chunk = nhd ? (wg / total_bh) : (wg - bh * chunks);
    int const b = bh / H;
    int const h = bh - b * H;

    int const tid = int(item.get_local_id(0));
    int const token_off = tid / kTPT;
    int const channel0 = (tid % kTPT) * kVec;

    int local_seq = S - chunk * kSeqChunk;
    if (local_seq > kSeqChunk) {
      local_seq = kSeqChunk;
    }
    // Stop at the valid prefix: rows past scan_len are padding, and their
    // garbage would otherwise reach the amax table that both selects the
    // outlier heads and sets the FP8 main-head scales.
    if (scan_len >= 0) {
      int const remaining = scan_len - chunk * kSeqChunk;
      if (local_seq > remaining) {
        local_seq = remaining > 0 ? remaining : 0;
      }
    }

    T const* base = k + size_t(b) * stride_b + size_t(h) * stride_h +
                    size_t(chunk) * kSeqChunk * stride_s;

    float local_max = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int t = token_off; t < local_seq; t += kRows) {
      auto pack = *reinterpret_cast<Vec<T, kVec> const*>(
          base + size_t(t) * stride_s + channel0);
      CUTE_UNROLL
      for (int j = 0; j < kVec; ++j) {
        local_max = sycl::fmax(local_max,
                               sycl::fabs(static_cast<float>(pack.v[j])));
      }
    }

    // All threads must reach block_max (it contains a group barrier); only the
    // writer is picked out afterwards.
    float const m = block_max(item, local_max);
    if (tid != 0) {
      return;
    }
    partial[bh * chunks + chunk] = m;
  }
};

// ---------------------------------------------------------------------------
// Host-side selection
// ---------------------------------------------------------------------------
struct Partition {
  // 1 = outlier (stays BF16), 0 = main (quantized).
  std::array<int, kMaxHeads> mask{};
  // Original head owning compact slot i.
  std::array<int, kMaxHeads> slot_to_head{};
  // Compact slot of a main head, -1 otherwise.
  std::array<int, kMaxHeads> head_to_slot{};
  int heads_main = 0;
};

// Reduces the per-chunk partials to one amax per (b, head).
inline void reduce_partials(float const* partial, int B, int H, int chunks,
                            std::vector<float>& head_amax) {
  head_amax.assign(size_t(B) * H, 0.f);
  for (int bh = 0; bh < B * H; ++bh) {
    float const* src = partial + size_t(bh) * chunks;
    float m = 0.f;
    for (int c = 0; c < chunks; ++c) {
      m = std::max(m, src[c]);
    }
    head_amax[bh] = m;
  }
}

// Ranks heads by amax and marks the top K as outliers. Ties break toward the
// lower head index so the partition is deterministic.
inline Partition select_outliers(float const* head_amax, int B, int H, int K) {
  Partition p;
  p.mask.fill(0);
  p.head_to_slot.fill(-1);
  auto hmax = [&](int h) {
    float v = 0.f;
    for (int b = 0; b < B; ++b) {
      v = std::max(v, head_amax[size_t(b) * H + h]);
    }
    return v;
  };

  K = std::max(0, std::min(K, H - 1));
  for (int r = 0; r < K; ++r) {
    int pick = -1;
    float pv = -1.f;
    for (int h = 0; h < H; ++h) {
      if (p.mask[h]) {
        continue;
      }
      float const v = hmax(h);
      // Strictly greater keeps the lowest index on ties.
      if (v > pv) {
        pv = v;
        pick = h;
      }
    }
    if (pick < 0) {
      break;  // fewer than K selectable heads exist
    }
    p.mask[pick] = 1;
  }

  int cur_slot = 0;
  for (int h = 0; h < H; ++h) {
    if (p.mask[h]) {
      continue;
    }
    p.head_to_slot[h] = cur_slot;
    p.slot_to_head[cur_slot] = h;
    ++cur_slot;
  }
  p.heads_main = cur_slot;
  return p;
}

// Relative-threshold selection: keep the heads whose amax exceeds
// ratio * max_amax, clamped to [kmin, kmax]. Operates on the same per-head
// amax table, so it adds no device work beyond the selection itself.
inline Partition select_outliers_dynamic(float const* head_amax, int B, int H,
                                         float ratio, int kmin, int kmax) {
  auto hmax = [&](int h) {
    float v = 0.f;
    for (int b = 0; b < B; ++b) {
      v = std::max(v, head_amax[size_t(b) * H + h]);
    }
    return v;
  };
  int K = kmin;
  float max_amax = 0.f;
  for (int h = 0; h < H; ++h) {
    max_amax = std::max(max_amax, hmax(h));
  }
  if (max_amax > 0.f && ratio > 0.f) {
    float const thr = ratio * max_amax;
    int above = 0;
    for (int h = 0; h < H; ++h) {
      if (hmax(h) > thr) {
        ++above;
      }
    }
    K = std::max(kmin, std::min(kmax, above));
  }
  return select_outliers(head_amax, B, H, K);
}

// ---------------------------------------------------------------------------
// Device launcher + host driver
// ---------------------------------------------------------------------------
template <typename T>
inline void launch_head_amax(sycl::queue& q, T const* k_in, float* d_partial,
                             Layout const& lay, int scan_len = -1) {
  size_t const n = num_partials(lay);
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties props{syclex::sub_group_size<32>, intelex::grf_size<128>};
  q.submit([&](sycl::handler& cgh) {
    HeadAmax<T> func{k_in, d_partial, lay};
    func.scan_len = scan_len;
    cgh.parallel_for<HeadAmaxKTag>(
        sycl::nd_range<1>(sycl::range<1>(n * kWgSize),
                          sycl::range<1>(kWgSize)),
        props, func);
  });
}

// One device->host sync (the amax table). The partition must reach the host
// regardless: it decides the launches and the outlier runs.
template <typename T>
inline Partition run_partition(sycl::queue& q, T const* k_in, Layout const& lay,
                               int K, float* d_part_ext = nullptr) {
  size_t const n_part = num_partials(lay);
  float* d_part = d_part_ext;
  if (d_part == nullptr) {
    d_part = sycl::malloc_device<float>(n_part, q);
  }
  launch_head_amax<T>(q, k_in, d_part, lay);

  std::vector<float> h_part(n_part);
  q.memcpy(h_part.data(), d_part, n_part * sizeof(float)).wait_and_throw();
  if (d_part_ext == nullptr) {
    sycl::free(d_part, q);
  }

  std::vector<float> h_amax;
  reduce_partials(h_part.data(), lay.B, lay.H, num_chunks(lay.S), h_amax);
  return select_outliers(h_amax.data(), lay.B, lay.H, K);
}

template <typename T>
inline Partition run_partition_dynamic(sycl::queue& q, T const* k_in,
                                       Layout const& lay, float ratio, int kmin,
                                       int kmax, float* d_part_ext = nullptr) {
  size_t const n_part = num_partials(lay);
  float* d_part = d_part_ext;
  if (d_part == nullptr) {
    d_part = sycl::malloc_device<float>(n_part, q);
  }
  launch_head_amax<T>(q, k_in, d_part, lay);

  std::vector<float> h_part(n_part);
  q.memcpy(h_part.data(), d_part, n_part * sizeof(float)).wait_and_throw();
  if (d_part_ext == nullptr) {
    sycl::free(d_part, q);
  }

  std::vector<float> h_amax;
  reduce_partials(h_part.data(), lay.B, lay.H, num_chunks(lay.S), h_amax);
  return select_outliers_dynamic(h_amax.data(), lay.B, lay.H, ratio, kmin, kmax);
}

// Scans ALL H heads of K and returns the per-head amax table (no selection).
// Used by the q/qk outlier modes, which score Q and K separately and then keep
// K-only calibration for the quantizer scales.
template <typename T>
inline void head_amax_table(sycl::queue& q, T const* in, Layout const& lay,
                            std::vector<float>& out, int scan_len = -1) {
  size_t const n_part = num_partials(lay);
  float* d_part = sycl::malloc_device<float>(n_part, q);
  launch_head_amax<T>(q, in, d_part, lay, scan_len);
  std::vector<float> h_part(n_part);
  q.memcpy(h_part.data(), d_part, n_part * sizeof(float)).wait_and_throw();
  sycl::free(d_part, q);
  reduce_partials(h_part.data(), lay.B, lay.H, num_chunks(lay.S), out);
}

// Per-slot FP8 calibration for the main heads, derived from the K-only table.
//
// Per-head mode gives each slot its own scale (448 / amax_k[h]); per-tensor mode
// shares one scale across the main heads, taken over the MAIN heads only so an
// outlier cannot inflate the range the main heads must share.
//
// K's table seeds Q, K and V: the calibation is raw-K-only, exactly as upstream.
// Q and V receive no independent amax scan.
struct Fp8Scales {
  std::vector<float> scale_slot;  // [h_main] value = fp8 * scale
  // [h_main] 1 / scale_slot. An all-zero K head has scale 1, so its inverse is
  // the IDENTITY 1, not 0: the same table quantizes Q, K and V, and a 0 here
  // would zero every operand of that head. With 1.0 the zero K codes to 0 (which
  // is what it should dequantize to) while Q and V keep their real values and
  // the head returns the uniform-attention result instead of all zeros.
  std::vector<float> inv_slot;
  float scale_per_tensor = 1.0f;
};

inline Fp8Scales fp8_calibration(std::vector<float> const& k_head_amax,
                                 Partition const& p, bool per_head) {
  Fp8Scales s;
  s.scale_slot.resize(size_t(p.heads_main), 1.0f);
  s.inv_slot.resize(size_t(p.heads_main), 1.0f);
  float amax_main = 0.0f;
  for (int slot = 0; slot < p.heads_main; ++slot) {
    float const amax = k_head_amax[size_t(p.slot_to_head[slot])];
    s.scale_slot[size_t(slot)] = amax > 0.0f ? amax / kFp8Max : 1.0f;
    s.inv_slot[size_t(slot)] = amax > 0.0f ? kFp8Max / amax : 1.0f;
    amax_main = std::max(amax_main, amax);
  }
  s.scale_per_tensor = amax_main > 0.0f ? amax_main / kFp8Max : 1.0f;
  if (!per_head) {
    // Shared scale: every slot uses the same inverse so the single scalar
    // dequant scale below is exact.
    float const inv = amax_main > 0.0f ? kFp8Max / amax_main : 1.0f;
    for (int slot = 0; slot < p.heads_main; ++slot) {
      s.scale_slot[size_t(slot)] = s.scale_per_tensor;
      s.inv_slot[size_t(slot)] = inv;
    }
  }
  return s;
}

// ---------------------------------------------------------------------------
// Compact per-slot FP8 quantization of the main heads.
//
// The scale is already known from the selection pass, so this is a pure
// streaming read-convert-write: no reduction, no barrier, no local memory. The
// inverse scale is applied in BF16 (7-bit mantissa, far above E4M3's 3-bit) and
// the E4M3 conversion saturates at 448.
//
// Grid is over COMPACT slots, so no work group is launched for an outlier head.
// The source head is read through `slot_to_head`, which is why no BF16 gather
// buffer exists. The destination is the packed HND [1, h_main, S, D] layout the
// per-tensor FP8 attention engine consumes -- HND because in NHD each K/V row
// steps by h_main*D elements, turning a K panel into scattered cache lines,
// which measurably costs the bandwidth-bound FP8 path.
// ---------------------------------------------------------------------------
struct QuantMainFp8Tag {};
struct QuantMainFp8HmtTag {};

// ||H_D x / sqrt(D)||_inf <= sqrt(D) ||x||_inf, so a normalized FWHT can grow the
// peak by at most sqrt(D). Round that bound up to a power of two to keep the
// dequant scale exact in BF16 and avoid a second amax pass over the rotated
// data.
constexpr float hmt_scale_bound(int head_dim) {
  return head_dim == 64 ? 8.0f : 16.0f;
}

// Whether the fused FWHT is defined for this head dimension. The kernel needs
// HeadDim % 32 == 0 so that kVec == 32 divides it, and HeadDim/32 <= 32 so one
// subgroup spans the whole head.
inline bool hmt_supported_dim(int head_dim) {
  return head_dim == 64 || head_dim == 128 || head_dim == 256;
}

template <typename T>
struct QuantMainFp8 {
  T const* in;               // caller's full-H tensor, selected layout
  uint8_t* out;              // compact HND [h_main, S, D] E4M3
  int const* slot_to_head;   // [h_main] device map
  float const* inv_per_slot; // [h_main] 448 / amax, 0 when the head is all zero
  int B, h_main, S, chunks, head_dim;
  size_t stride_b, stride_h, stride_s;  // source (H heads)
  size_t out_b, out_h, out_s;           // destination (h_main heads), HND
  bool nhd = false;

  QuantMainFp8() = default;
  QuantMainFp8(T const* in_, uint8_t* o, int const* s2h, float const* inv,
               Layout const& l, int h_main_)
      : in(in_),
        out(o),
        slot_to_head(s2h),
        inv_per_slot(inv),
        B(l.B),
        h_main(h_main_),
        S(l.S),
        chunks(num_chunks(l.S)),
        head_dim(l.D),
        stride_b(l.stride_b),
        stride_h(l.stride_h),
        stride_s(l.stride_s),
        nhd(l.nhd) {
    // Compact destination is always packed HND: head_dim is the unit pitch, a
    // token spans one head's channels, and a head spans S*D elements.
    out_s = size_t(head_dim);
    out_h = size_t(l.S) * size_t(head_dim);
    out_b = size_t(h_main_) * out_h;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    // GRF 512 for quantization: a pure read-convert-write with no barrier, so
    // the wide register file buys wider bursts.
    return syclex::properties{syclex::sub_group_size<32>,
                              intelex::grf_size<512>};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) {
      run<128>(item);
    } else if (head_dim == 256) {
      run<256>(item);
    } else {
      run<64>(item);
    }
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kTPT = HeadDim / kVec;   // threads per token row
    constexpr int kRows = kWgSize / kTPT;  // rows one pass covers
    static_assert(HeadDim % kVec == 0 && kWgSize % kTPT == 0);

    int const wg = int(item.get_group(0));
    int const total_bs = B * h_main;
    // Workgroup -> (b, slot, chunk). The two orderings are transposed because
    // they put the axis with the smaller stride innermost:
    //   * HND sources are sequence-major, so consecutive workgroups walk the
    //     sequence chunks of one (b, slot) and each reads a long contiguous run.
    //   * NHD sources are head-major, so consecutive workgroups walk heads and
    //     the tokens a workgroup touches stay adjacent.
    int const bs = nhd ? (wg % total_bs) : (wg / chunks);
    int const chunk = nhd ? (wg / total_bs) : (wg - bs * chunks);
    int const b = bs / h_main;
    int const slot = bs - b * h_main;
    int const h = slot_to_head[slot];

    int const tid = int(item.get_local_id(0));
    int const token_off = tid / kTPT;
    int const channel0 = (tid % kTPT) * kVec;

    int local_seq = S - chunk * kSeqChunk;
    if (local_seq > kSeqChunk) {
      local_seq = kSeqChunk;
    }

    T const* src = in + size_t(b) * stride_b + size_t(h) * stride_h +
                   size_t(chunk) * kSeqChunk * stride_s;
    uint8_t* dst = out + size_t(b) * out_b + size_t(slot) * out_h +
                   size_t(chunk) * kSeqChunk * out_s;

    // No zero short-circuit: inv_per_slot is 1/scale_slot, so an all-zero K
    // head arrives here with the identity inverse and codes to +0 naturally,
    // while Q and V of the same head keep their values.
    SyclBf16 const inv_t(inv_per_slot[slot]);
    for (int t = token_off; t < local_seq; t += kRows) {
      auto pack = *reinterpret_cast<Vec<T, kVec> const*>(
          src + size_t(t) * stride_s + channel0);
      Vec<uint8_t, kVec> vout;
      CUTE_UNROLL
      for (int j = 0; j < kVec; ++j) {
        vout.v[j] = to_e4m3_hw(SyclBf16(static_cast<float>(pack.v[j]) * inv_t));
      }
      *reinterpret_cast<Vec<uint8_t, kVec>*>(dst + size_t(t) * out_s + channel0) =
          vout;
    }
  }
};

// ---------------------------------------------------------------------------
// Q/K quantization with a fused normalized Walsh-Hadamard transform (HMT).
//
// Same layout math as QuantMainFp8, but the row is rotated before the E4M3
// conversion, so one launch still does load -> FWHT -> convert -> store. Q and K
// both go through this kernel; V never does (rotating V would change the result,
// not just the conditioning).
//
// The transform spreads a per-channel spike across the whole head, which is what
// makes E4M3 survivable for the heads that phhybrid keeps in FP8. It is applied
// as a normalized FWHT: H_D / sqrt(D). The normalization is folded into the
// post-transform scale (`norm` below) so the butterfly itself is pure add/sub.
//
// Parallelization changes with the transform: one lane must own a contiguous
// 32-element run because the first five butterfly stages are intra-lane, and the
// remaining stages cross the four lanes of a token via select_from_group. So
// kVec becomes 32 and kTPT becomes HeadDim/32 (4 at D=128).
// ---------------------------------------------------------------------------
template <typename T>
struct QuantMainFp8Hmt {
  T const* in;
  uint8_t* out;
  int const* slot_to_head;
  float const* inv_per_slot;
  int B, h_main, S, chunks, head_dim;
  size_t stride_b, stride_h, stride_s;
  size_t out_b, out_h, out_s;
  bool nhd = false;

  QuantMainFp8Hmt() = default;
  QuantMainFp8Hmt(T const* in_, uint8_t* o, int const* s2h, float const* inv,
                  Layout const& l, int h_main_)
      : in(in_),
        out(o),
        slot_to_head(s2h),
        inv_per_slot(inv),
        B(l.B),
        h_main(h_main_),
        S(l.S),
        chunks(num_chunks(l.S)),
        head_dim(l.D),
        stride_b(l.stride_b),
        stride_h(l.stride_h),
        stride_s(l.stride_s),
        nhd(l.nhd) {
    out_s = size_t(head_dim);
    out_h = size_t(l.S) * size_t(head_dim);
    out_b = size_t(h_main_) * out_h;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    return syclex::properties{syclex::sub_group_size<32>,
                              intelex::grf_size<512>};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) {
      run<128>(item);
    } else if (head_dim == 256) {
      run<256>(item);
    } else {
      run<64>(item);
    }
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kVecH = 32;                    // elements per lane under HMT
    constexpr int kTPTH = HeadDim / kVecH;       // lanes per token row (4 at 128)
    constexpr int kRowsH = kWgSize / kTPTH;      // rows one pass covers
    static_assert(HeadDim % kVecH == 0 && 32 % kTPTH == 0);
    static_assert(kWgSize % kTPTH == 0);
    // 1/sqrt(HeadDim) exactly, as a hex float so the compiler cannot round it
    // differently from the reference implementation.
    constexpr float norm = HeadDim == 128  ? 0x1.6a09e6p-4f
                           : HeadDim == 256 ? 0.0625f
                                            : 0.125f;

    int const wg = int(item.get_group(0));
    int const total_bs = B * h_main;
    int const bs = nhd ? (wg % total_bs) : (wg / chunks);
    int const chunk = nhd ? (wg / total_bs) : (wg - bs * chunks);
    int const b = bs / h_main;
    int const slot = bs - b * h_main;
    int const h = slot_to_head[slot];

    int const tid = int(item.get_local_id(0));
    int const token_off = tid / kTPTH;
    int const channel0 = (tid % kTPTH) * kVecH;

    int local_seq = S - chunk * kSeqChunk;
    if (local_seq > kSeqChunk) {
      local_seq = kSeqChunk;
    }

    T const* src = in + size_t(b) * stride_b + size_t(h) * stride_h +
                   size_t(chunk) * kSeqChunk * stride_s;
    uint8_t* dst = out + size_t(b) * out_b + size_t(slot) * out_h +
                   size_t(chunk) * kSeqChunk * out_s;

    // The FWHT can grow the peak by up to sqrt(D); inv_per_slot was calibrated on
    // raw K, so divide the inverse by the margin (see hmt_scale_bound).
    // No zero short-circuit here either: inv_per_slot is 1/scale_slot, so an
    // all-zero K head uses the identity inverse and its codes come out +0.
    SyclBf16 const inv_t(inv_per_slot[slot] / hmt_scale_bound(HeadDim));

    auto sg = item.get_sub_group();
    int const lane = int(sg.get_local_id()[0]);

    // The iteration bound must be uniform across the subgroup: the cross-lane
    // stages use select_from_group, so every participating lane has to execute
    // the same number of times even when only some rows of the final chunk exist.
    for (int row = 0; row < local_seq; row += kRowsH) {
      int const t = row + token_off;
      bool const valid = t < local_seq;
      float values[kVecH] = {};
      if (valid) {
        auto pack = *reinterpret_cast<Vec<T, kVecH> const*>(
            src + size_t(t) * stride_s + channel0);
        CUTE_UNROLL
        for (int j = 0; j < kVecH; ++j) {
          values[j] = static_cast<float>(pack.v[j]);
        }
      }
      // Intra-lane butterflies: five stages over 32 elements.
      CUTE_UNROLL
      for (int step = 1; step < kVecH; step *= 2) {
        CUTE_UNROLL
        for (int j = 0; j < kVecH; ++j) {
          if ((j & step) == 0) {
            float const a = values[j];
            float const bb = values[j + step];
            values[j] = a + bb;
            values[j + step] = a - bb;
          }
        }
      }
      // Cross-lane butterflies: the remaining log2(kTPT) stages move along the
      // channels that sibling lanes hold.
      CUTE_UNROLL
      for (int step = 1; step < kTPTH; step *= 2) {
        CUTE_UNROLL
        for (int j = 0; j < kVecH; ++j) {
          float const other = sycl::select_from_group(sg, values[j], lane ^ step);
          values[j] = (lane & step) ? other - values[j] : values[j] + other;
        }
      }
      if (valid) {
        Vec<uint8_t, kVecH> vout;
        CUTE_UNROLL
        for (int j = 0; j < kVecH; ++j) {
          vout.v[j] =
              to_e4m3_hw(SyclBf16(T(values[j] * norm) * inv_t));
        }
        *reinterpret_cast<Vec<uint8_t, kVecH>*>(dst + size_t(t) * out_s +
                                                channel0) = vout;
      }
    }
  }
};

// Scale the Q/K dequant scales up by the HMT margin.
//
// The quantizer divided its inverse by the margin so the rotated values fit in
// E4M3; attention therefore has to multiply the result back. Only Q and K are
// rotated, so only their scales get the margin -- V keeps the raw calibration
// (scaling V by 16x would silently corrupt the output).
struct HmtScales {
  std::vector<float> scale_slot_qk;  // [h_main] margin-adjusted Q/K dequant
  float scale_qk_per_tensor = 1.0f;
};

inline HmtScales hmt_qk_scales(Fp8Scales const& s, int head_dim) {
  float const margin = hmt_scale_bound(head_dim);
  HmtScales out;
  out.scale_slot_qk = s.scale_slot;
  for (float& v : out.scale_slot_qk) {
    v *= margin;
  }
  out.scale_qk_per_tensor = s.scale_per_tensor * margin;
  return out;
}

// `hmt` selects the fused-rotation kernel. It is only defined for the supported
// head dimensions; callers validate before getting here (see hmt_supported_dim).
template <typename T>
inline void launch_quant_main_fp8(sycl::queue& q, T const* in, uint8_t* out,
                                  int const* d_s2h, float const* d_inv_per_slot,
                                  Layout const& lay, int h_main,
                                  bool hmt = false) {
  size_t const n = size_t(lay.B) * h_main * num_chunks(lay.S);
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties props{syclex::sub_group_size<32>, intelex::grf_size<512>};
  if (hmt) {
    q.submit([&](sycl::handler& cgh) {
      QuantMainFp8Hmt<T> func{in, out, d_s2h, d_inv_per_slot, lay, h_main};
      cgh.parallel_for<QuantMainFp8HmtTag>(
          sycl::nd_range<1>(sycl::range<1>(n * kWgSize),
                            sycl::range<1>(kWgSize)),
          props, func);
    });
    return;
  }
  q.submit([&](sycl::handler& cgh) {
    QuantMainFp8<T> func{in, out, d_s2h, d_inv_per_slot, lay, h_main};
    cgh.parallel_for<QuantMainFp8Tag>(
        sycl::nd_range<1>(sycl::range<1>(n * kWgSize), sycl::range<1>(kWgSize)),
        props, func);
  });
}

}  // namespace deep_symm::ring_attn::phhybrid
