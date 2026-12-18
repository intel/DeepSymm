/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Reusable pure-MXFP4 device quantization for DeepSymm.
 *
 * Q/K use the same BF16 -> MXFP4 E2M1 group quantizer as v3_hybrid (4-bit
 * branch of sageattn_v3_hybrid_device.hpp; scale_exponent =
 * floor_log2(amax) - 2 + (mantissa > 64), RNE payload). V additionally
 * requires the Try77 PREPACKED layout: payload bytes are written in the PV
 * BDPAS copy-fragment order, so the block-2D loads hand the MMA B operand
 * directly in fragment order with no register layout shuffles. The load-slot
 * -> (n, k) mapping is derived on device from the same TiledCopyV /
 * TiledMMAPV types the mainloop instantiates (identical construction to the
 * cutlass-mxfp4 example's sage_v3_device_quant::quantize_prepacked_v), while
 * SOURCE reads use the caller's logical pitches and pad-tail masking like the
 * hybrid quantizer: sequence rows >= src_seq_len read as +0.0 bits.
 **************************************************************************************************/
#pragma once

#include <cstdint>
#include "namespace_config.h"
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_4bit/types.hpp"

namespace deep_symm::quantization::mxfp4 {

using namespace cute;

constexpr int kHeadDim = 128;
constexpr int kGroupSize = 32;
constexpr int kSequenceAlignment = 64;

template <class...>
class QuantizeMxKernel;

template <class TiledMMAPV, bool UseUosScale>
class QuantizePrepackedVKernel;

// Kernel-name tag for variants that store K or V as a load register image.
class RegisterImage;

CUTLASS_DEVICE
uint8_t round_shift_right_rne(uint32_t value, int shift) {
  if (shift <= 0) {
    return uint8_t(value << -shift);
  }
  if (shift >= 32) {
    return 0;
  }
  uint32_t const truncated = value >> shift;
  uint32_t const remainder = value & ((uint32_t(1) << shift) - 1);
  uint32_t const halfway = uint32_t(1) << (shift - 1);
  return uint8_t(truncated +
                 (remainder > halfway ||
                  (remainder == halfway && (truncated & 1))));
}

CUTLASS_DEVICE
uint8_t quantize_bf16_e2m1_rne(uint16_t bits, int scale_exponent) {
  uint8_t const sign = uint8_t((bits >> 12) & 0x8);
  int source_exponent = int((bits >> 7) & 0xff);
  uint32_t mantissa = bits & 0x7f;

  int exponent;
  if (source_exponent == 0) {
    if (mantissa == 0) {
      return sign;
    }
    int const leading_bit = 31 - sycl::clz(mantissa);
    exponent = leading_bit - 133 - scale_exponent;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    exponent = source_exponent - 127 - scale_exponent;
  }

  uint8_t magnitude;
  if (exponent >= 0) {
    magnitude = uint8_t((exponent + 1) << 1) | uint8_t(mantissa >> 6);
    uint32_t const remainder = mantissa & 0x3f;
    magnitude = uint8_t(magnitude +
                        (remainder > 32 ||
                         (remainder == 32 && (magnitude & 1))));
  } else {
    magnitude = round_shift_right_rne(128 + mantissa, 6 - exponent);
  }
  // E2M1 keeps 3 magnitude bits (codes 0..7, i.e. |x| <= 6). The scale
  // exponent assumes a 7.25 Qmax, so rounding can produce an 8 that would
  // carry into the sign bit; saturate instead, matching the hardware clamp.
  magnitude = sycl::min(uint8_t(7), magnitude);
  return uint8_t(sign | magnitude);
}

// Two elements per call; the hardware clamp-convert covers finite in-range
// values (RNE, saturating to +-6), and the scalar RNE above handles signs of
// zero, denormals, and out-of-range exponents -- matching the cutlass-mxfp4
// example's quantize_bf16_pair_e2m1_rne bit for bit.
CUTLASS_DEVICE
uint8_t quantize_bf16_pair_e2m1_rne(uint16_t bits0, uint16_t bits1,
                                    int scale_exponent) {
#if defined(__SYCL_DEVICE_ONLY__) && \
    defined(DEEP_SYMM_USE_BF16_TO_E2M1_BUILTIN)
  int const source_exponent0 = int((bits0 >> 7) & 0xff);
  int const source_exponent1 = int((bits1 >> 7) & 0xff);
  int const exponent0 = source_exponent0 - scale_exponent;
  int const exponent1 = source_exponent1 - scale_exponent;
  if (source_exponent0 > 0 && source_exponent0 < 255 &&
      source_exponent1 > 0 && source_exponent1 < 255 &&
      exponent0 > 0 && exponent0 < 255 &&
      exponent1 > 0 && exponent1 < 255) {
    uint16_t const scaled0 =
        uint16_t((bits0 & 0x807f) | (exponent0 << 7));
    uint16_t const scaled1 =
        uint16_t((bits1 & 0x807f) | (exponent1 << 7));
    sycl::detail::fp4_bfloat16_vec2 values{
        sycl::bit_cast<__bf16>(scaled0), sycl::bit_cast<__bf16>(scaled1)};
  #if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260200
    return __builtin_spirv_ConvertBF16ToE2M1INTEL(values);
  #else
    return __builtin_spirv_ClampConvertBF16ToE2M1INTEL(values);
  #endif
  }
#endif
  return uint8_t(quantize_bf16_e2m1_rne(bits0, scale_exponent) |
                 (quantize_bf16_e2m1_rne(bits1, scale_exponent) << 4));
}

// Inputs are four consecutive BF16 pairs; output is eight E2M1 nibbles
// in the same order. The Xe3 instruction consumes BF16 values after their
// exponent has been adjusted by the group's power-of-two MX scale.
CUTLASS_DEVICE
uint32_t quantize_bf16x8_e2m1_rne(uint32_t a, uint32_t b,
                                  uint32_t c, uint32_t d,
                                  int scale_exponent) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(XPU_ENABLED_XE3P)
  uint32_t input[4] = {a, b, c, d};
  uint32_t scaled[4];
  bool use_instruction = true;
  CUTE_UNROLL
  for (int pair = 0; pair < 4; ++pair) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int half = 0; half < 2; ++half) {
      uint16_t const bits = uint16_t(input[pair] >> (16 * half));
      int const source_exponent = int((bits >> 7) & 0xff);
      int const exponent = source_exponent - scale_exponent;
      bool const in_range =
          exponent < 129 ||
          (exponent == 129 && (bits & 0x7f) <= 64);
      use_instruction &= source_exponent > 0 &&
                         source_exponent < 255 &&
                         exponent > 0 && exponent < 255 && in_range;
      word |= uint32_t(uint16_t((bits & 0x807f) |
                                (uint16_t(exponent) << 7)))
              << (16 * half);
    }
    scaled[pair] = word;
  }
  if (use_instruction) {
    uint32_t dst;
    uint32_t const sa = scaled[0], sb = scaled[1];
    uint32_t const sc = scaled[2], sd = scaled[3];
    // Same cooperative subgroup instruction sequence as
    // vllm-xpu-kernels' dnscl_bf16x8_to_e2m1.
    // Lane-masked (M1 / M5, not NoMask): this runs inside `if (use_instruction)`, which diverges when a
    // sub-group mixes in-range groups with zeros / denormals / out-of-range exponents, and IGC gives the
    // instruction and the scalar results one register. A NoMask write overwrote the scalar lanes' codes.
    asm("{\n"
        ".decl OUT_UD v_type=G type=UD num_elts=32 alias=<%0,0>\n"
        ".decl A_UD   v_type=G type=UD num_elts=32 alias=<%1,0>\n"
        ".decl B_UD   v_type=G type=UD num_elts=32 alias=<%2,0>\n"
        ".decl C_UD   v_type=G type=UD num_elts=32 alias=<%3,0>\n"
        ".decl D_UD   v_type=G type=UD num_elts=32 alias=<%4,0>\n"
        ".decl T0_UD  v_type=G type=UD num_elts=32 align=wordx32\n"
        ".decl T1_UD  v_type=G type=UD num_elts=32 align=wordx32\n"
        "dnscl.bftoe2m1.mode0.rne (M1, 16) T0_UD.0 A_UD.0 C_UD.0 %%null.0\n"
        "dnscl.bftoe2m1.mode0.rne (M5, 16) T0_UD.64 A_UD.64 C_UD.64 %%null.0\n"
        "dnscl.bftoe2m1.mode2.rne (M1, 16) T1_UD.0 B_UD.0 D_UD.0 %%null.0\n"
        "dnscl.bftoe2m1.mode2.rne (M5, 16) T1_UD.64 B_UD.64 D_UD.64 %%null.0\n"
        "or (M1, 32) OUT_UD(0,0)<1> T0_UD(0,0)<1;1,0> T1_UD(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(sa), "rw"(sb), "rw"(sc), "rw"(sd));
    return dst;
  }
#endif
  return uint32_t(quantize_bf16_pair_e2m1_rne(
                      uint16_t(a), uint16_t(a >> 16), scale_exponent)) |
         (uint32_t(quantize_bf16_pair_e2m1_rne(
                      uint16_t(b), uint16_t(b >> 16), scale_exponent)) << 8) |
         (uint32_t(quantize_bf16_pair_e2m1_rne(
                      uint16_t(c), uint16_t(c >> 16), scale_exponent)) << 16) |
         (uint32_t(quantize_bf16_pair_e2m1_rne(
                      uint16_t(d), uint16_t(d >> 16), scale_exponent)) << 24);
}

CUTLASS_DEVICE
int scale_exponent_from_amax(uint16_t amax_bits,
                             int mantissa_threshold = 64) {
  int scale_exponent = 0;
  if (amax_bits != 0) {
    int source_exponent = int(amax_bits >> 7);
    int mantissa = int(amax_bits & 0x7f);
    if (source_exponent == 0) {
      int const leading_bit = 31 - sycl::clz(uint32_t(mantissa));
      source_exponent = leading_bit - 133;
      mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
    } else {
      source_exponent -= 127;
    }
    scale_exponent =
      source_exponent - 2 + int(mantissa > mantissa_threshold);
    scale_exponent = sycl::clamp(scale_exponent, -127, 127);
  }
  return scale_exponent;
}

// Source pitches for the three operand modes of a BF16 quantization input
// (same convention as sycl_hybrid: Q/K walk mode0 = sequence, mode1 =
// head_dim; V walks mode0 = head_dim, mode1 = sequence; mode2 is always the
// head). Only SOURCE reads are layout-aware; destination grids are the
// padded HND operand layouts the FMHA consumes.
struct PureSourceStrides {
  int s0, s1, s2;
};

// ---------------------------------------------------------------------------
// Q / K: BF16 -> packed E2M1 + UE8M0 group scales along head_dim.
// Identical algorithm to the v3_hybrid 4-bit branch (which itself matches the
// cutlass-mxfp4 example's sage_v3_device_quant::quantize_qk group formula).
// Rows at or past src_seq_len produce the 0x00 code + 127 scale pad pair.
// ---------------------------------------------------------------------------
// KImage: the K operand ([1]) is stored as the register image of the QK B operand (per 16-key group: row = head_dim
// dword, column = key), which the long-KV mainloop (ImageLoads) reads with plain 16-row block loads.
// Q is unchanged. Only DeepSymm's own one-call attention uses it: the buffers never leave the call.
template <class DstElement, class Layout, class ElementScale, class ScaleLayout, bool KImage = false>
struct PureQuantizeMxE2M1Functor {
  // One launch quantizes BOTH operands of the QK^T product ([0] = Q,
  // [1] = K); the third grid axis carries the operand slot (and, for
  // completeness, the batch axis it is folded with -- unused below exactly
  // as the per-operand grid used to duplicate over dim3). Q and K always
  // share the operand/scale layout and differ only in their source pitches,
  // which the bridge passes as src[2].
  DstElement* dst_buffer[2];
  bfloat16_t const* src_buffer[2];
  ElementScale* scale_buffer[2];
  int dim0, dim1, dim2;
  int blocks;
  int op_s0, op_s1, op_s2;
  int sc_s0, sc_s1, sc_s2;
  PureSourceStrides src[2];
  int src_seq_len[2];
  // Optional compact slot -> original head map for hybrid attention. The
  // destination grids stay COMPACT (the operand/scale tensors hold only the
  // main heads, indexed by slot), while the source read is redirected to the
  // original head. Null keeps the identity mapping.
  const int* head_map = nullptr;
  // UOS (104, Qmax 7.25) vs ordinary MXFP4 (64, Qmax 6) scale threshold.
  // Runtime-selected by DEEPSYMM_MXFP4_QKV_UOS.
  int mantissa_threshold = 64;

  int src_offset(int which, int mn, int k, int h) const {
    return mn * src[which].s0 + k * src[which].s1 + h * src[which].s2;
  }

  void operator()(sycl::id<3> id) const {
    // One work item per (operand, row, d-group, head). x is blocks-fastest
    // over ALL rows (the v3_hybrid 4-bit branch; do not copy the *4 strided
    // form from the 8-bit branch -- the payload walk below packs eight
    // consecutive head_dim elements per 32-bit store); the head and operand
    // slots ride the y/z axes, so no extra div/mod is needed for them.
    size_t linear = id[0];
    int const block = int(linear % blocks);
    int const mn = int(linear / blocks);
    int const h = int(id[1]);
    int const which = int(id[2]) & 1;
    // Destination slot vs. source head. Both are the same index unless a
    // hybrid slot map was supplied.
    int const src_h = head_map != nullptr ? head_map[h] : h;
    bfloat16_t const* const source_base = src_buffer[which];
    int const begin = block * kGroupSize;
    int const end = sycl::min(begin + kGroupSize, dim1);

    // 16 B source vector (4 bf16 pairs) and 16 B payload store (the four
    // packed u32 words of one 32-element group, contiguous and aligned in
    // the HND-ordered destination grid for both caller layouts).
    struct alignas(16) SourceWords {
      uint64_t w[2];
    };
    struct alignas(16) PackedWords {
      uint32_t v[kGroupSize / 8];
    };
    uint16_t amax_bits = 0;
    uint64_t sources[kGroupSize / 4];
    // The group is 32 head_dim elements (64 B) at the unit-pitch d mode;
    // every group start is 16 B aligned in both caller layouts, so the
    // register cache is filled with four 128-bit loads. Tail boundary is per
    // ROW (mode0 = sequence): pad rows read as +0.0 bits (code 0, scale 127).
    if (mn < src_seq_len[which]) {
      auto const* const group = reinterpret_cast<SourceWords const*>(
          source_base + src_offset(which, mn, begin, src_h));
      CUTE_UNROLL
      for (int vec = 0; vec < kGroupSize / 8; ++vec) {
        SourceWords const loaded = group[vec];
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
          uint64_t const source = loaded.w[half];
          sources[vec * 2 + half] = source;
          CUTE_UNROLL
          for (int i = 0; i < 4; ++i) {
            uint16_t const magnitude = uint16_t(source >> (i * 16)) & 0x7fff;
            amax_bits = sycl::max(amax_bits, magnitude);
          }
        }
      }
    } else {
      CUTE_UNROLL
      for (int word = 0; word < kGroupSize / 4; ++word) {
        sources[word] = uint64_t(0);  // pad rows: +0.0 bits read as 0
      }
    }

    int const scale_exponent =
        scale_exponent_from_amax(amax_bits, mantissa_threshold);
    ElementScale const mx_scale =
        ElementScale::bitcast(uint8_t(scale_exponent + 127));
    scale_buffer[which][mn * sc_s0 + block * sc_s1 + h * sc_s2] = mx_scale;

    PackedWords out{};
    CUTE_UNROLL
    for (int word = 0; word < kGroupSize / 8; ++word) {
      // Reuse the register cache: the row is never re-read from global.
      uint64_t const source_lo = sources[word * 2];
      uint64_t const source_hi = sources[word * 2 + 1];
      CUTE_UNROLL
      for (int i = 0; i < 2; ++i) {
        out.v[word] |= uint32_t(quantize_bf16_pair_e2m1_rne(
                           uint16_t(source_lo >> (i * 32)),
                           uint16_t(source_lo >> (i * 32 + 16)),
                           scale_exponent))
                       << (i * 8);
        out.v[word] |= uint32_t(quantize_bf16_pair_e2m1_rne(
                           uint16_t(source_hi >> (i * 32)),
                           uint16_t(source_hi >> (i * 32 + 16)),
                           scale_exponent))
                       << ((i + 2) * 8);
      }
    }
    if constexpr (KImage) {
      if (which == 1) {
        uint8_t* const group = reinterpret_cast<uint8_t*>(dst_buffer[1]) +
                               ((mn & ~15) * op_s0 + h * op_s2) / 2 +
                               (mn & 15) * 4;
        CUTE_UNROLL
        for (int w = 0; w < kGroupSize / 8; ++w) {
          *reinterpret_cast<uint32_t*>(
              group + (block * (kGroupSize / 8) + w) * (op_s0 / 2)) = out.v[w];
        }
        return;
      }
    }
    if constexpr (KImage) {
      if (which == 1) {
        uint8_t* const group = reinterpret_cast<uint8_t*>(dst_buffer[1]) +
                               ((mn & ~15) * op_s0 + h * op_s2) / 2 +
                               (mn & 15) * 4;
        CUTE_UNROLL
        for (int w = 0; w < kGroupSize / 8; ++w) {
          *reinterpret_cast<uint32_t*>(
              group + (block * (kGroupSize / 8) + w) * (op_s0 / 2)) = out.v[w];
        }
        return;
      }
    }
    // Destination index is the packed MX grid, always HND-ordered.
    int const offset = mn * op_s0 + begin * op_s1 + h * op_s2;
    *reinterpret_cast<PackedWords*>(reinterpret_cast<uint8_t*>(
        dst_buffer[which]) + offset / 2) = out;
  }

  void operator()(sycl::nd_item<3> item) const {
    if (item.get_global_id(0) < size_t(dim0) * blocks) {
      (*this)(sycl::id<3>(item.get_global_id()));
    }
  }
};

template <bool KImage = false, class DstElement, class Layout, class ElementScale, class ScaleLayout>
void quantize_e2m1_from_bf16_device(
    sycl::queue& queue,
    DstElement* dst_q, bfloat16_t const* src_q, ElementScale* scale_q,
    DstElement* dst_k, bfloat16_t const* src_k, ElementScale* scale_k,
    Layout operand_layout,
    ScaleLayout scale_layout,
    PureSourceStrides src_q_strides,
    PureSourceStrides src_k_strides,
    int src_q_seq_len,
    int src_k_seq_len,
    const int* head_map = nullptr,
    int mantissa_threshold = 64) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const dim3 = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  int const op_s0 = int(get<0>(operand_layout.stride()));
  int const op_s1 = int(get<1>(operand_layout.stride()));
  int const op_s2 = int(get<2>(operand_layout.stride()));
  int const sc_s0 = int(get<0>(scale_layout.stride()));
  int const sc_s1 = int(get<1>(scale_layout.stride()));
  int const sc_s2 = int(get<2>(scale_layout.stride()));
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  // quantize_bf16x8_e2m1_rne's dnscl sequence is written for 32 lanes (M1 + M5 halves, 32-element operands): a
  // 16-lane compile reads and writes past its operands. Require the width it was written for.
  syclex::properties props{intelex::grf_size<128>, syclex::sub_group_size<32>};
  using KernelName = std::conditional_t<
      KImage,
      QuantizeMxKernel<DstElement, Layout, ElementScale, ScaleLayout, RegisterImage>,
      QuantizeMxKernel<DstElement, Layout, ElementScale, ScaleLayout>>;
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<KernelName>(
        sycl::range<3>(size_t(dim0) * blocks, size_t(dim2),
                       size_t(dim3) * 2), props,
        PureQuantizeMxE2M1Functor<DstElement, Layout, ElementScale,
                                  ScaleLayout, KImage>{
            {dst_q, dst_k}, {src_q, src_k}, {scale_q, scale_k},
            dim0, dim1, dim2, blocks,
            op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
            {src_q_strides, src_k_strides},
            {src_q_seq_len, src_k_seq_len},
            head_map,
            mantissa_threshold});
  });
}

// ---------------------------------------------------------------------------
// V: BF16 -> prepacked E2M1 for the PV BDPAS B operand + UE8M0 group scales
// along the SEQUENCE axis. One workgroup per (head, 64-column K tile); the
// 128x64 bf16 tile goes through SLM in the probability producer's key order.
// Scales are computed per (d, slot/32), and the payload loop writes, for every destination
// byte slot in copy-fragment order, the two E2M1 codes of the source pair the
// MMA B fragment expects at that slot. Pad-tail sequence columns are never
// read (the guarded tile fill already wrote +0.0 bits), so both the payload
// and any entirely padded scale group are exact zeros / 127 respectively.
// ---------------------------------------------------------------------------
// Image: the tile is stored as the register image of the PV B fragment, which the long-KV mainloop (ImageLoads)
// reads with four 16-row x 64-byte block loads. Same codes and scales, different byte positions.
template <bool UseUosScale, class DstElement, class Layout,
          class ElementScale, class ScaleLayout,
          class TiledCopyV, class TiledMMAPV, bool Image = false>
struct PureQuantizePrepackedVFunctor {
  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  Layout operand_layout;      // (head_dim, padded_seq, heads, 1), D-major
  ScaleLayout scale_layout;   // (head_dim, padded_seq/32, heads, 1)
  PureSourceStrides src;      // caller pitches in (d, seq, head) mode order
  int src_seq_len;
  int k_tiles, dim_h;
  // Optional compact slot -> original head map for hybrid attention. The
  // destination planes stay COMPACT (indexed by slot); only the source read is
  // redirected. Null keeps the identity mapping.
  const int* head_map = nullptr;
  // Store the panel's keys in the interleaved slot order consumed by the
  // fused BF16-exp P producer (see sage_v3_online_p_p_reorder.hpp): P byte q
  // of a row carries keys (q, q + 32), so V's key rows must match.
  bool interleave_keys = false;
  // Key order for the BF16-score producer, which consumes a different
  // interleaving than the fused BF16-exp P producer.
  bool bf16_scores = false;

  static constexpr int kTileN = 128;
  static constexpr int kTileK = 64;
  static constexpr int kSubgroupSize = 16;
  static constexpr int kWorkgroupSize = 256;
  // SLM strides padded away from kTileN: the payload loop's fragment mapping
  // walks the tile along the SEQUENCE axis across a subgroup (two rows apart
  // per instruction), which at the natural 128-element stride is a 512 B lane
  // pitch -- every lane on the same 4 B SLM bank, serializing each load
  // 16-fold. A row stride of 130 elements (260 B: 65 mod 32 = 1 bank/lane)
  // makes those accesses bank-disjoint, and the scale array pads to 132 bytes
  // so the 132 B scale stride is bank-distinct as well. All indexing goes
  // through the padded strides, so the tile CONTENTS -- and every output
  // byte -- are identical to the unpadded layout.
  static constexpr int kTileStride = kTileN + 2;
  static constexpr int kScaleStride = kTileN + 4;
  static constexpr int kTileElements = kTileN * kTileK;
  static constexpr int kTileStorage = kTileStride * kTileK;
  static constexpr int kScalesPerTile = kTileN * (kTileK / kGroupSize);
  static constexpr int kScaleStorage = kScaleStride * (kTileK / kGroupSize);
  static constexpr int kBytesPerWorkItem = kTileElements / 2 / kWorkgroupSize;
  static_assert(kBytesPerWorkItem == 16);

  int src_offset(int d, int k, int h) const {
    return d * src.s0 + k * src.s1 + h * src.s2;
  }

  void operator()(sycl::nd_item<1> item,
                  uint16_t* tile_storage,
                  uint8_t* scale_storage) const {
    int const local_id = int(item.get_local_linear_id());
    size_t linear_group = item.get_group_linear_id();
    int const k_tile = int(linear_group % k_tiles);
    linear_group /= k_tiles;
    int const h = int(linear_group % dim_h);
    // Destination slot vs. source head (identity without a map).
    int const src_h = head_map != nullptr ? head_map[h] : h;

    // Tile fill: 8 consecutive head_dim elements per lane (one 16 B load,
    // one 16 B SLM store). head_dim is the unit-pitch source mode in both
    // caller layouts, the tile is D-major with kTileN a multiple of 8, and
    // every head_dim row start is 16 B aligned, so the vector never crosses
    // a sequence row. The pad guard is whole-vector (a tail row's source is
    // never read at all, matching the +0.0-bits fill of the scalar walk).
    struct alignas(16) TileVec {
      uint16_t v[8];
    };
    CUTE_UNROLL
    for (int i = 0; i < kTileElements / (kWorkgroupSize * 8); ++i) {
      int const vec = local_id + i * kWorkgroupSize;  // 8-element group id
      int const n0 = (vec * 8) % kTileN;
      int const k = (vec * 8) / kTileN;
      int const seq = k + k_tile * kTileK;
      TileVec vals{};
      if (seq < src_seq_len) {
        vals = *reinterpret_cast<TileVec const*>(
            src_buffer + src_offset(n0, seq, src_h));
      }
      // Key-interleaved layout: the fused BF16-exp P producer wants key k of
      // the panel at slot 2k (k < 32) or 2 * (k - 32) + 1, matching P bytes
      // that carry keys (q, q + 32); the BF16-score producer wants the
      // different order below. Neither can address a panel at once (the two
      // interleavings conflict), so they are separate flags.
      int const slot = !interleave_keys ? k
          : bf16_scores ? 8 * ((k & 15) >> 1) + 2 * (k >> 4) + (k & 1)
          : k < 32 ? 2 * k : 2 * (k - 32) + 1;
      *reinterpret_cast<TileVec*>(tile_storage + n0 + slot * kTileStride) = vals;
    }
    item.barrier(sycl::access::fence_space::local_space);

    if (local_id < kScalesPerTile) {
      int const n = local_id % kTileN;
      int const block_in_tile = local_id / kTileN;
      uint16_t amax_bits = 0;
      CUTE_UNROLL
      for (int k = 0; k < kGroupSize; ++k) {
        uint16_t const bits =
            tile_storage[n + (block_in_tile * kGroupSize + k) * kTileStride];
        amax_bits = sycl::max(amax_bits, uint16_t(bits & 0x7fff));
      }
      // Keep ordinary MXFP4 on its existing scale rule. The HMT-enabled pure
      // path uses the UOS mantissa threshold when requested.
      constexpr int kMantissaThreshold = UseUosScale ? 104 : 64;
      int const scale_exponent =
          scale_exponent_from_amax(amax_bits, kMantissaThreshold);
      uint8_t const scale_bits = uint8_t(scale_exponent + 127);
      scale_storage[n + block_in_tile * kScaleStride] = scale_bits;
      scale_buffer[scale_layout(
          n, k_tile * (kTileK / kGroupSize) + block_in_tile, h, 0)] =
          ElementScale::bitcast(scale_bits);
    }
    item.barrier(sycl::access::fence_space::local_space);

    if constexpr (Image) {
      // In the register image tile row R, byte column x sits in load a = 2 * (x / 32) + R / 32, 8-byte-wide
      // block b = (x % 32) / 8, block row r = R % 32, at image byte a * 1024 + b * 256 + r * 8 + x % 8. Each
      // thread owns 16 contiguous image bytes (block rows r, r + 1 of one block), one 128-bit store: byte
      // 4 * nn + p holds the key pair (k0 + 2p, k0 + 2p + 1) of tile element row n0 + nn (the bytes of the
      // prepacked pass below).
      int const xq = local_id & 3;         // 16-byte column of the tile row
      int const j = (local_id >> 2) & 31;  // tile row pair: R = 2j, 2j + 1
      int const hb = local_id >> 7;        // 8-byte half of the column
      int const n0 = 16 * (xq & 1) + 64 * (xq >> 1) + 32 * (j >> 4) + 4 * (j & 3);
      int const k0 = 8 * ((j >> 2) & 3) + 32 * hb;
      uint32_t rows[8][2];
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        uint16_t const* const row = tile_storage + n0 + (k0 + i) * kTileStride;
        rows[i][0] = *reinterpret_cast<uint32_t const*>(row);
        rows[i][1] = *reinterpret_cast<uint32_t const*>(row + 2);
      }
      uint8_t const* const scales = scale_storage + n0 + hb * kScaleStride;
      int const se[4] = {int(scales[0]) - 127, int(scales[1]) - 127, int(scales[2]) - 127,
                         int(scales[3]) - 127};
      struct alignas(16) ImageChunk {
        uint8_t v[16];
      };
      ImageChunk out{};
      if constexpr (UseUosScale) {
        CUTE_UNROLL
        for (int m = 0; m < 16; ++m) {
          int const nn = m >> 2;
          int const shift = 16 * (nn & 1);
          int const i = 2 * (m & 3);
          out.v[m] = quantize_bf16_pair_e2m1_rne(uint16_t(rows[i][nn >> 1] >> shift),
                                                 uint16_t(rows[i + 1][nn >> 1] >> shift), se[nn]);
        }
      } else {
        // The four bytes of tile row n0 + nn share one scale: one eight-value conversion, as in the pass below,
        // so the codes are those of the prepacked layout bit for bit.
        CUTE_UNROLL
        for (int nn = 0; nn < 4; ++nn) {
          int const shift = 16 * (nn & 1);
          uint32_t pairs[4];
          CUTE_UNROLL
          for (int j = 0; j < 4; ++j) {
            pairs[j] = uint32_t(uint16_t(rows[2 * j][nn >> 1] >> shift)) |
                       (uint32_t(uint16_t(rows[2 * j + 1][nn >> 1] >> shift)) << 16);
          }
          uint32_t const packed = quantize_bf16x8_e2m1_rne(pairs[0], pairs[1], pairs[2], pairs[3], se[nn]);
          CUTE_UNROLL
          for (int j = 0; j < 4; ++j) out.v[4 * nn + j] = uint8_t(packed >> (8 * j));
        }
      }
      int const x = 16 * xq + 8 * hb;
      int const reg = (2 * (x >> 5) + (j >> 4)) * 1024 + ((x & 31) >> 3) * 256 + (j & 15) * 16;
      *reinterpret_cast<ImageChunk*>(reinterpret_cast<uint8_t*>(dst_buffer) +
                                     operand_layout(0, k_tile * kTileK, h, 0) / 2 + reg) = out;
      return;
    }

    // Prepacked payload pass. The BDPAS copy-fragment destination map (the
    // TiledCopyV/TiledMMAPV partition the FMHA mainloop builds its loads
    // from) enumerates bit-exactly to the closed form below -- derived by
    // host-side dump of the live typedef chain over every (work_item, lane,
    // byte) slot of the 128x64 tile and exhaustively re-checked against the
    // dump (0/4096 mismatches; tools live beside this repo checkout). Each
    // thread therefore owns one 16 B chunk of the 4 KiB tile: 16 contiguous
    // destination bytes [16*chunk, 16*chunk+16), written as a single 128-bit
    // store. Byte m reads tile elements (nbase + dn, k) and
    // (nbase + dn, k + 1), k = 8*(b >> 2) + (i & 7) + 32*(i >> 3),
    // i = 2*(m & 3) + 8*(m >> 3), dn = (m >> 2) & 1 -- so a u32 SLM load at
    // the even-aligned column pair (nbase, nbase+1) covers both dn halves,
    // and the group scale is one of four preloaded bytes selected by
    // (dn, m >> 3). Every quantized byte is the identical pair-call over the
    // identical source elements as the fragment-algebra loop it replaces.
    int const chunk = local_id;  // [0, kWorkgroupSize)
    int const q = chunk & 7;
    int const bb = (chunk >> 3) & 15;
    int const nbase = 2 * ((q >> 2) & 1) + 16 * (q & 1) + 64 * ((q >> 1) & 1) +
                      32 * (chunk >> 7) + 4 * (bb & 3);
    int const kbase = 8 * (bb >> 2);
    uint32_t rows[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
      int const k = kbase + (i & 7) + 32 * (i >> 3);
      rows[i] = *reinterpret_cast<uint32_t const*>(
          tile_storage + nbase + k * kTileStride);
    }
    int const se[4] = {
        int(scale_storage[nbase]) - 127,
        int(scale_storage[nbase + 1]) - 127,
        int(scale_storage[nbase + kScaleStride]) - 127,
        int(scale_storage[nbase + kScaleStride + 1]) - 127,
    };
    struct alignas(16) PayloadChunk {
      uint8_t v[16];
    };
    PayloadChunk out{};
    if constexpr (UseUosScale) {
      CUTE_UNROLL
      for (int m = 0; m < 16; ++m) {
        int const dn = (m >> 2) & 1;
        int const shift = 16 * dn;
        int const i = 2 * (m & 3) + 8 * (m >> 3);
        out.v[m] = quantize_bf16_pair_e2m1_rne(
            uint16_t(rows[i] >> shift), uint16_t(rows[i + 1] >> shift),
            se[2 * (m >> 3) + dn]);
      }
    } else {
      CUTE_UNROLL
      for (int group = 0; group < 2; ++group) {
        CUTE_UNROLL
        for (int dn = 0; dn < 2; ++dn) {
          uint32_t pairs[4];
          CUTE_UNROLL
          for (int j = 0; j < 4; ++j) {
            int const i = 8 * group + 2 * j;
            int const shift = 16 * dn;
            pairs[j] = uint32_t(uint16_t(rows[i] >> shift)) |
                       (uint32_t(uint16_t(rows[i + 1] >> shift)) << 16);
          }
          uint32_t const packed = quantize_bf16x8_e2m1_rne(
              pairs[0], pairs[1], pairs[2], pairs[3],
              se[2 * group + dn]);
          CUTE_UNROLL
          for (int j = 0; j < 4; ++j) {
            out.v[8 * group + 4 * dn + j] = uint8_t(packed >> (8 * j));
          }
        }
      }
    }
    *reinterpret_cast<PayloadChunk*>(
        reinterpret_cast<uint8_t*>(dst_buffer) +
        operand_layout(0, k_tile * kTileK, h, 0) / 2 + 16 * chunk) = out;
  }
};

template <bool UseUosScale = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout,
          class TiledCopyV, class TiledMMAPV, bool Image = false>
void quantize_prepacked_v_e2m1_device(
    sycl::queue& queue,
    DstElement* dst_buffer,
    bfloat16_t const* src_buffer,
    Layout operand_layout,
    ElementScale* scale_buffer,
    ScaleLayout scale_layout,
    PureSourceStrides src,
    int src_seq_len,
    const int* head_map = nullptr,
    bool interleave_keys = false,
    bool bf16_scores = false) {
  static_assert(sizeof_bits_v<DstElement> == 4);
  int const dim_h = int(size<2>(operand_layout));
  int const k_tiles = int(size<1>(operand_layout)) /
                      PureQuantizePrepackedVFunctor<
                          UseUosScale, DstElement, Layout, ElementScale,
                          ScaleLayout, TiledCopyV, TiledMMAPV, Image>::kTileK;
  size_t const workgroups = size_t(dim_h) * k_tiles;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  // quantize_bf16x8_e2m1_rne's dnscl sequence is written for 32 lanes (M1 + M5 halves, 32-element operands): a
  // 16-lane compile reads and writes past its operands. Require the width it was written for.
  syclex::properties props{intelex::grf_size<128>, syclex::sub_group_size<32>};
  using Functor = PureQuantizePrepackedVFunctor<UseUosScale, DstElement,
                                                Layout, ElementScale,
                                                ScaleLayout, TiledCopyV,
                                                TiledMMAPV, Image>;
  using KernelName = std::conditional_t<Image, QuantizeMxKernel<TiledMMAPV, std::bool_constant<UseUosScale>, RegisterImage>,
                                        QuantizePrepackedVKernel<TiledMMAPV, UseUosScale>>;
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint16_t, 1> tile_storage(
        sycl::range<1>(Functor::kTileStorage), cgh);
    sycl::local_accessor<uint8_t, 1> scale_storage(
        sycl::range<1>(Functor::kScaleStorage), cgh);
    cgh.parallel_for<KernelName>(
        sycl::nd_range<1>(sycl::range<1>(workgroups * Functor::kWorkgroupSize),
                          sycl::range<1>(Functor::kWorkgroupSize)),
        props,
        [=](sycl::nd_item<1> item) {
          Functor f{dst_buffer, src_buffer, scale_buffer, operand_layout,
                    scale_layout, src, src_seq_len, k_tiles, dim_h, head_map,
                    interleave_keys, bf16_scores};
          f(item, tile_storage.get_pointer().get(),
            scale_storage.get_pointer().get());
        });
  });
}

// ---------------------------------------------------------------------------
// Optional normalized Q/K Walsh-Hadamard transform (HMT) for the E2M1
// quantizer. It spreads a per-channel spike over the whole head so that a single
// hot channel cannot consume the group's E2M1 range.
//
// The transform runs before the scale search, so the group amax is taken over
// rotated values. Unlike FP8, E2M1 has no dequant scale to adjust afterwards:
// the FWHT is normalized (H_D/sqrt(D)), so the attention product is unchanged
// and no extra margin is needed.
// ---------------------------------------------------------------------------
constexpr float kHadamardNorm128 = 0x1.6a09e6p-4f;

CUTLASS_DEVICE
uint16_t bf16_rne_bits(float x) {
  uint32_t const u = sycl::bit_cast<uint32_t>(x);
  uint32_t const bias = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + bias) >> 16);
}

CUTLASS_DEVICE
int e8m0_scale_exponent_from_bf16_magnitude(uint16_t amax_bits) {
  if (amax_bits == 0) {
    return 0;
  }
  int source_exponent = int(amax_bits >> 7);
  int mantissa = int(amax_bits & 0x7f);
  if (source_exponent == 0) {
    int const leading_bit = 31 - sycl::clz(uint32_t(mantissa));
    source_exponent = leading_bit - 133;
    mantissa = (mantissa << (7 - leading_bit)) & 0x7f;
  } else {
    source_exponent -= 127;
  }
  // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125)
  int const scale_exponent = source_exponent - 2 + int(mantissa > 104);
  return sycl::clamp(scale_exponent, -127, 127);
}

CUTLASS_DEVICE
float pow2_exponent(int scale_exponent) {
  return sycl::bit_cast<float>(uint32_t(scale_exponent + 127) << 23);
}

CUTLASS_DEVICE
uint8_t quantize_e2m1_threshold_fp32(float value, int scale_exponent) {
  uint8_t const sign = sycl::signbit(value) ? 0x8u : 0x0u;
  float const a = sycl::fabs(value);
  float const s = pow2_exponent(scale_exponent);
  if (a <= 0.2509765625f * s) return uint8_t(sign | 0u);
  if (a < 0.748046875f * s) return uint8_t(sign | 1u);
  if (a <= 1.25390625f * s) return uint8_t(sign | 2u);
  if (a < 1.74609375f * s) return uint8_t(sign | 3u);
  if (a <= 2.5078125f * s) return uint8_t(sign | 4u);
  if (a < 3.4921875f * s) return uint8_t(sign | 5u);
  if (a <= 5.015625f * s) return uint8_t(sign | 6u);
  return uint8_t(sign | 7u);
}

CUTLASS_DEVICE
bool rotated_bf16_threshold_domain(float const (&y)[kGroupSize],
                                   int& scale_exponent) {
  float amax = 0.0f;
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    if (!sycl::isfinite(y[i])) {
      return false;
    }
    amax = sycl::fmax(amax, sycl::fabs(y[i]));
  }
  uint16_t const amax_bits = uint16_t(bf16_rne_bits(amax) & 0x7fff);
  if (amax_bits >= 0x7f80) {
    return false;
  }
  scale_exponent = e8m0_scale_exponent_from_bf16_magnitude(amax_bits);
  if (scale_exponent < -124 || scale_exponent > 125) {
    return false;
  }
  float const rounded_amax = sycl::bit_cast<float>(uint32_t(amax_bits) << 16);
  // UOS (Qmax = 7.25): valid for rounded_amax <= 7.25 * 2^s
  return rounded_amax <= 7.25f * pow2_exponent(scale_exponent);
}

// Fallback: round to BF16 first, then reuse the integer E2M1 path.
CUTLASS_DEVICE
void quant_group32_rotated_bf16_tail(float const (&y)[kGroupSize],
                                     sycl::vec<uint32_t, 4>& packed,
                                     uint8_t& scale_byte) {
  uint16_t amax_bits = 0;
  uint16_t rounded[kGroupSize];
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    rounded[i] = bf16_rne_bits(y[i]);
    amax_bits = sycl::max(amax_bits, uint16_t(rounded[i] & 0x7fff));
  }
  int const scale_exponent =
      e8m0_scale_exponent_from_bf16_magnitude(amax_bits);
  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int w = 0; w < 4; ++w) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      word |= uint32_t(quantize_bf16_e2m1_rne(rounded[w * 8 + i],
                                              scale_exponent))
              << (i * 4);
    }
    packed[w] = word;
  }
}

// Preferred: quantize the rotated FP32 values directly against the threshold
// ladder, which avoids one rounding step per element.
CUTLASS_DEVICE
void quant_group32_rotated_bf16_threshold_tail(float const (&y)[kGroupSize],
                                               sycl::vec<uint32_t, 4>& packed,
                                               uint8_t& scale_byte) {
  int scale_exponent = 0;
  if (!rotated_bf16_threshold_domain(y, scale_exponent)) {
    quant_group32_rotated_bf16_tail(y, packed, scale_byte);
    return;
  }
  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int w = 0; w < 4; ++w) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      word |= uint32_t(quantize_e2m1_threshold_fp32(y[w * 8 + i],
                                                    scale_exponent))
              << (i * 4);
    }
    packed[w] = word;
  }
}

// One work item per (head, row, head-dim group), where the four head-dim groups
// of a row are handled by four sibling lanes of the same subgroup. That is what
// makes a 128-point FWHT possible with a 32-element register footprint: the
// first five butterfly stages stay inside a lane, the last two cross the
// subgroup. Every lane must run the same iteration count, so the pad-row guard
// only suppresses the final store.
template <class DstElement, class ElementScale, bool KImage = false>
struct PureQuantizeMxQkHmtFunctor {
  static_assert(sizeof_bits_v<DstElement> == 4);
  static constexpr int kChunks = kGroupSize / 4;   // 8 x 64-bit loads
  static constexpr int kLanes = 4;
  static constexpr int kFwhtLocalStages = 5;
  static constexpr int kFwhtCrossStages = 2;

  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  int dim0, dim1, dim2, blocks;
  int64_t op_s0, op_s1, op_s2;
  int64_t sc_s0, sc_s1, sc_s2;
  PureSourceStrides src;
  int src_seq_len;
  size_t groups;
  int const* head_map;

  int64_t src_offset(int mn, int k, int h) const {
    return mn * src.s0 + k * src.s1 + h * src.s2;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    return syclex::properties{syclex::sub_group_size<32>,
                              intelex::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> item) const {
    (*this)(item, item.get_global_id(0));
  }

  void operator()(sycl::nd_item<1> item, size_t gid) const {
    bool const active = gid < groups;
    size_t const safe = active ? gid : 0;

    int const lane = int(safe % size_t(kLanes));
    int const mn = int((safe / size_t(kLanes)) % size_t(dim0));
    int const h = int((safe / size_t(kLanes)) / size_t(dim0));
    int const begin = lane * kGroupSize;
    int const end = sycl::min(begin + kGroupSize, dim1);

    uint64_t raw[kChunks];
    CUTE_UNROLL
    for (int c = 0; c < kChunks; ++c) {
      uint64_t source = 0;
      int const k = begin + c * 4;
      if (k < end && mn < src_seq_len) {
        source = *reinterpret_cast<uint64_t const*>(
            src_buffer + src_offset(mn, k, head_map ? head_map[h] : h));
      }
      raw[c] = source;
    }

    sycl::vec<uint32_t, 4> packed(0u);
    uint8_t scale_byte = 0;
    {
      float v[kGroupSize];
      CUTE_UNROLL
      for (int c = 0; c < kChunks; ++c) {
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          v[c * 4 + i] =
              float(bfloat16_t::bitcast(uint16_t(raw[c] >> (i * 16))));
        }
      }
      CUTE_UNROLL
      for (int stage = 0; stage < kFwhtLocalStages; ++stage) {
        int const hbit = 1 << stage;
        CUTE_UNROLL
        for (int i = 0; i < kGroupSize; ++i) {
          if ((i & hbit) == 0) {
            float const a = v[i];
            float const b = v[i ^ hbit];
            v[i] = a + b;
            v[i ^ hbit] = a - b;
          }
        }
      }
      {
        auto sg = item.get_sub_group();
        int const sg_lane = int(sg.get_local_id()[0]);
        CUTE_UNROLL
        for (int stage = 0; stage < kFwhtCrossStages; ++stage) {
          int const lane_h = 1 << stage;
          int const partner = sg_lane ^ lane_h;
          bool const is_low = (lane & lane_h) == 0;
          CUTE_UNROLL
          for (int i = 0; i < kGroupSize; ++i) {
            float const other = sycl::select_from_group(sg, v[i], partner);
            v[i] = is_low ? (v[i] + other) : (other - v[i]);
          }
        }
      }
      CUTE_UNROLL
      for (int i = 0; i < kGroupSize; ++i) {
        v[i] *= kHadamardNorm128;
      }
      quant_group32_rotated_bf16_threshold_tail(v, packed, scale_byte);
    }

    if (active) {
      scale_buffer[mn * sc_s0 + (begin / kGroupSize) * sc_s1 + h * sc_s2] =
          ElementScale::bitcast(scale_byte);
      if constexpr (KImage) {
        // Same image map as the non-HMT K quantizer: per 16-key
        // group, row = head_dim dword, column = key. `lane` is the group index
        // along head_dim.
        uint8_t* const group = reinterpret_cast<uint8_t*>(dst_buffer) +
                               ((mn & ~15) * op_s0 + h * op_s2) / 2 +
                               (mn & 15) * 4;
        CUTE_UNROLL
        for (int w = 0; w < 4; ++w) {
          *reinterpret_cast<uint32_t*>(
              group + (lane * 4 + w) * (op_s0 / 2)) = packed[w];
        }
      } else {
        int64_t const byte_offset = (mn * op_s0 + begin * op_s1 + h * op_s2) / 2;
        *reinterpret_cast<sycl::vec<uint32_t, 4>*>(
            reinterpret_cast<uint8_t*>(dst_buffer) + byte_offset) = packed;
      }
    }
  }
};

// Named at namespace scope: SYCL requires the kernel name to be forward
// declarable, so it cannot live inside the launcher function.
struct QuantizeMxQkHmtKernelTag {};
struct QuantizeMxQkHmtImageKernelTag {};

template <class DstElement, class ElementScale, bool KImage = false>
void launch_quant_e2m1_hmt(sycl::queue& queue,
                           DstElement* dst_buffer,
                           bfloat16_t const* src_buffer,
                           ElementScale* scale_buffer,
                           int dim0, int dim1, int dim2, int blocks,
                           int64_t op_s0, int64_t op_s1, int64_t op_s2,
                           int64_t sc_s0, int64_t sc_s1, int64_t sc_s2,
                           PureSourceStrides src, int src_seq_len,
                           size_t groups, int const* head_map = nullptr) {
  // A distinct tag keeps this kernel separate from the plain quantizer; reusing
  // QuantizeMxKernel would register two different functors under one name.
  constexpr int kWorkGroupSize = 256;
  size_t const rounded =
      ((groups + kWorkGroupSize - 1) / kWorkGroupSize) * kWorkGroupSize;
  using Functor = PureQuantizeMxQkHmtFunctor<DstElement, ElementScale, KImage>;
  using KernelName = std::conditional_t<KImage, QuantizeMxQkHmtImageKernelTag,
                                        QuantizeMxQkHmtKernelTag>;
  Functor func{
      dst_buffer, src_buffer, scale_buffer, dim0, dim1, dim2, blocks,
      op_s0, op_s1, op_s2, sc_s0, sc_s1, sc_s2,
      src, src_seq_len, groups, head_map};
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<KernelName>(
        sycl::nd_range<1>(sycl::range<1>(rounded),
                          sycl::range<1>(kWorkGroupSize)),
        func);
  });
}

// HMT counterpart of quantize_e2m1_from_bf16_device for a single operand.
// `groups` counts (head, row, lane) triples, so one subgroup covers one row.
template <bool KImage = false, class DstElement, class Layout,
          class ElementScale, class ScaleLayout>
void quantize_e2m1_hmt_from_bf16_device(
    sycl::queue& queue,
    DstElement* dst_buffer, bfloat16_t const* src_buffer,
    ElementScale* scale_buffer,
    Layout operand_layout, ScaleLayout scale_layout,
    PureSourceStrides src_strides, int src_seq_len,
    const int* head_map = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const dim3 = int(size<3>(operand_layout));
  static_assert(kGroupSize == 32);
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  // The functor decodes the flat id as (head, row, lane), so one subgroup
  // covers one row and the id space is rows times lanes -- not rows times
  // head-dim groups, which happens to equal blocks/4 only when head_dim is
  // exactly 128 and leaves three quarters of the rows untouched otherwise.
  CUTLASS_ASSERT(dim1 % (kGroupSize * 4) == 0 &&
                 "MXFP4 HMT needs head_dim to be a multiple of 128");
  size_t const groups = size_t(dim0) * size_t(dim2) * size_t(dim3) *
                        size_t(PureQuantizeMxQkHmtFunctor<DstElement,
                                                          ElementScale,
                                                          KImage>::kLanes);
  launch_quant_e2m1_hmt<DstElement, ElementScale, KImage>(
                        queue, dst_buffer, src_buffer, scale_buffer,
                        dim0, dim1, dim2, blocks,
                        int64_t(get<0>(operand_layout.stride())),
                        int64_t(get<1>(operand_layout.stride())),
                        int64_t(get<2>(operand_layout.stride())),
                        int64_t(get<0>(scale_layout.stride())),
                        int64_t(get<1>(scale_layout.stride())),
                        int64_t(get<2>(scale_layout.stride())),
                        src_strides, src_seq_len, groups, head_map);
}

}  // namespace deep_symm::quantization::mxfp4
