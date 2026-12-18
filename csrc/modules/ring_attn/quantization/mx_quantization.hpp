/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Reusable MXFP4/MXFP8 device quantization for DeepSymm.
 **************************************************************************************************/
#pragma once

#include <cstdint>
#include "namespace_config.h"
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"

namespace deep_symm::quantization::mx {

using namespace cute;

constexpr int kHeadDim = 128;
constexpr int kGroupSize = 32;
constexpr int kSequenceAlignment = 64;

template <class...>
class QuantizeMxKernel;
template <class...>
class QuantizeMxPairKernel;
template <class...>
class QuantizeMxQkHmtPairKernel;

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

// Four BF16 pairs -> eight packed E2M1 codes. As in the pure-MXFP4
// quantizer, adjust the BF16 exponents by the MX
// power-of-two scale before issuing Xe3P's cooperative conversion.
// Preserve the scalar implementation for zeros, denormals, non-finite values
// and exponents outside the instruction's bit-exact conversion range.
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
      use_instruction &= source_exponent > 0 &&
                         source_exponent < 255 &&
                         exponent > 0 && exponent < 255;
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
  uint32_t const words[4] = {a, b, c, d};
  uint32_t packed = 0;
  CUTE_UNROLL
  for (int pair = 0; pair < 4; ++pair) {
    uint32_t const lo =
        quantize_bf16_e2m1_rne(uint16_t(words[pair]), scale_exponent);
    uint32_t const hi =
        quantize_bf16_e2m1_rne(uint16_t(words[pair] >> 16), scale_exponent);
    packed |= (lo | (hi << 4)) << (pair * 8);
  }
  return packed;
}

// Keep the scaled product in BF16 as before. A BF16 value in [-448, 448]
// is exactly representable as half, so this path adds no intermediate
// rounding before the Xe3P half -> E4M3 fcvt instruction. Leave exceptional
// values to the existing native FP8 conversion.
using SyclBf16 = sycl::ext::oneapi::bfloat16;
using SyclFp8E4M3 = sycl::ext::oneapi::experimental::fp8_e4m3;

CUTLASS_DEVICE
uint8_t to_e4m3_hw(SyclBf16 x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(XPU_ENABLED_XE3P)
  uint16_t const magnitude = sycl::bit_cast<uint16_t>(x) & 0x7fff;
  if (magnitude <= 0x43e0) {  // BF16 bit pattern of 448.0
    sycl::half const h = static_cast<sycl::half>(x);
    uint8_t dst;
    asm("{\n"
        ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
        ".decl OUT_B v_type=G type=B num_elts=32 alias=<%0,0>\n"
        "fcvt (M1_NM, 32) OUT_B(0,0)<1> IN_HF(0,0)<1;1,0>\n"
        "}\n"
        : "=rw"(dst)
        : "rw"(h));
    return dst;
  }
#endif
  return static_cast<uint8_t>(SyclFp8E4M3(x).vals[0]);
}

// Source pitches for the three operand modes of a BF16 quantization input.
// Only the SOURCE (user) tensor is affected: the packed MX code grid and the
// UE8M0 scale grid the FMHA consumes stay HND-ordered, so a strided source is
// the entire layout-dependent part of a quantization launch. Q/K walk mode0 =
// sequence, mode1 = head_dim; V walks the transposed mode0 = head_dim,
// mode1 = sequence. The 64-bit loads below always cover 4 contiguous
// head_dim elements, so the head_dim pitch must be 1 (validated in the
// bridge) and an NHD [B,S,H,D] input therefore only changes the sequence and
// head pitches.
struct HybridSourceStrides {
  int s0, s1, s2;
};

template <class DstElement, class Layout, class ElementScale, class ScaleLayout>
struct HybridQuantizeMxFunctor {
  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  int dim0, dim1, dim2;
  int blocks, work_dim0;
  int op_s0, op_s1, op_s2;
  int sc_s0, sc_s1, sc_s2;
  float lowp_max;
  // Source addressing: element (mode0, mode1, mode2) of the source BF16 tensor
  // lives at mode0*src.s0 + mode1*src.s1 + mode2*src.s2, where `src` carries the
  // caller's logical pitches (that is how an NHD source is expressed). Rows at
  // or past `src_seq_len` are treated as the literal 0.0f a padding pass would
  // have written: both quantizers return 0x00 for 0x0000 bits with an all-zero
  // group and a scale of 127, so the pad tail is emitted rather than staged.
  HybridSourceStrides src;
  int src_seq_len = 0;
  // Optional compact slot -> original head map for hybrid attention. The
  // destination grids stay COMPACT (the operand, scale and O tensors hold only
  // the main heads, indexed by slot), while the source read is redirected to
  // the original head. Null keeps the identity mapping that every existing
  // caller relies on.
  const int* head_map = nullptr;

  int src_offset(int mn, int k, int h) const {
    return mn * src.s0 + k * src.s1 + h * src.s2;
  }

  void operator()(sycl::id<3> id) const {
    constexpr int values_per_work_item =
        sizeof_bits_v<DstElement> == 8 ? 4 : 1;
    int const h = int(id[0]);
    // Destination slot vs. source head. Both are the same index unless a
    // hybrid slot map was supplied.
    int const src_h = head_map != nullptr ? head_map[h] : h;
    int const mn = int(id[1]) * values_per_work_item;
    int const block = int(id[2]);
    int const begin = block * kGroupSize;
    int const end = sycl::min(begin + kGroupSize, dim1);

    if constexpr (sizeof_bits_v<DstElement> == 4) {
      uint16_t amax_bits = 0;
      for (int k = begin; k < end; k += 4) {
        uint64_t source = 0;
        // Tail boundary is per ROW (mode0 = sequence) for Q/K.
        if (mn < src_seq_len) {
          source = *reinterpret_cast<uint64_t const*>(
              src_buffer + src_offset(mn, k, src_h));
        }
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
          uint16_t const magnitude = uint16_t(source >> (i * 16)) & 0x7fff;
          amax_bits = sycl::max(amax_bits, magnitude);
        }
      }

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
        scale_exponent = source_exponent - 2 + int(mantissa > 104);
        scale_exponent = sycl::clamp(scale_exponent, -127, 127);
      }
      ElementScale const mx_scale =
          ElementScale::bitcast(uint8_t(scale_exponent + 127));
      scale_buffer[mn * sc_s0 + block * sc_s1 + h * sc_s2] = mx_scale;

      auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_buffer);
      for (int k = begin; k < end; k += 8) {
        // Destination index is the packed MX grid, always HND-ordered.
        int const offset = mn * op_s0 + k * op_s1 + h * op_s2;
        uint64_t source_lo = 0, source_hi = 0;
        if (mn < src_seq_len) {
          // src.s1 is the head_dim pitch, validated == 1, so k+4 is +4.
          int const sf = src_offset(mn, k, src_h);
          source_lo = *reinterpret_cast<uint64_t const*>(src_buffer + sf);
          source_hi = *reinterpret_cast<uint64_t const*>(src_buffer + sf + 4);
        }
        uint32_t const packed = quantize_bf16x8_e2m1_rne(
            uint32_t(source_lo), uint32_t(source_lo >> 32),
            uint32_t(source_hi), uint32_t(source_hi >> 32),
            scale_exponent);
	int const byte_offset = offset / 2;
        *reinterpret_cast<uint32_t*>(dst_bytes + byte_offset) = packed;
      }
    } else {
      float amax[values_per_work_item] = {};
      for (int k = begin; k < end; ++k) {
        uint64_t source = 0;
        // Tail boundary is per SEQUENCE (mode1) for the V transposed layout.
        if (k < src_seq_len) {
          source = *reinterpret_cast<uint64_t const*>(
              src_buffer + src_offset(mn, k, src_h));
        }
        CUTE_UNROLL
        for (int i = 0; i < values_per_work_item; ++i) {
          bfloat16_t const value =
              bfloat16_t::bitcast(uint16_t(source >> (i * 16)));
          amax[i] = sycl::fmax(amax[i], sycl::fabs(float(value)));
        }
      }

      int scale_exponent[values_per_work_item];
      // 2^(-scale_exponent) in bf16 bits, exact for a power of two (the
      // denormal edge uses the mantissa form).
      SyclBf16 inv[values_per_work_item];
      CUTE_UNROLL
      for (int i = 0; i < values_per_work_item; ++i) {
        float const scale_value =
            amax[i] > 0.0f ? amax[i] / lowp_max : 1.0f;
        ElementScale const mx_scale(scale_value);
        scale_buffer[(mn + i) * sc_s0 + block * sc_s1 + h * sc_s2] = mx_scale;
        scale_exponent[i] = int(mx_scale.storage) - 127;
        int const e = -scale_exponent[i];
        uint16_t const inv_bits =
            e >= -126 ? uint16_t(uint16_t(127 + e) << 7)
                      : uint16_t(1u << (-133 - e));
        inv[i] = sycl::bit_cast<SyclBf16>(inv_bits);
      }

      auto* dst_bytes = reinterpret_cast<uint8_t*>(dst_buffer);
      for (int k = begin; k < end; ++k) {
        int const offset = mn * op_s0 + k * op_s1 + h * op_s2;
        uint64_t source = 0;
        if (k < src_seq_len) {
          source = *reinterpret_cast<uint64_t const*>(
              src_buffer + src_offset(mn, k, src_h));
        }
        uint32_t packed = 0;
        CUTE_UNROLL
        for (int i = 0; i < values_per_work_item; ++i) {
          SyclBf16 const value =
              sycl::bit_cast<SyclBf16>(uint16_t(source >> (i * 16)));
          packed |= uint32_t(to_e4m3_hw(value * inv[i])) << (i * 8);
        }
        *reinterpret_cast<uint32_t*>(dst_bytes + offset) = packed;
      }
    }
  }
};

template <class Functor>
struct HybridQuantizeMxPairFunctor {
  Functor q, k;
  int heads;

  void operator()(sycl::id<3> id) const {
    if (id[0] < size_t(heads)) {
      q(id);
    } else {
      k(sycl::id<3>(id[0] - heads, id[1], id[2]));
    }
  }
};

// One quantizer launch. The grid and the destination/scale STRIDES always
// describe the PADDED operand layouts, so the FMHA and the CRI block-2D
// messages never see the caller's layout; only the SOURCE reads are layout
// aware, through `src` = the caller's LOGICAL pitches (HND, or {H*D, 1, D} for
// Q/K and {1, H*D, D} for V on NHD) plus `src_seq_len` = the logical sequence.
// Passing `src` explicitly (rather than reusing the operand strides) is what
// makes NHD zero-copy: an NHD source has the same head_dim pitch of 1 but
// different sequence/head pitches.
template <class DstElement, class Layout, class ElementScale, class ScaleLayout>
void quantize_mx_from_bf16_device(
    sycl::queue& queue,
    DstElement* dst_buffer,
    bfloat16_t const* src_buffer,
    Layout operand_layout,
    ElementScale* scale_buffer,
    ScaleLayout scale_layout,
    HybridSourceStrides src,
    int src_seq_len = 0,
    const int* head_map = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const dim2 = int(size<2>(operand_layout));
  int const dim3 = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  constexpr int values_per_work_item = sizeof_bits_v<DstElement> == 8 ? 4 : 1;
  int const work_dim0 = cute::ceil_div(dim0, values_per_work_item);
  float const lowp_max =
      float(cutlass::platform::numeric_limits<DstElement>::max());
  int const op_s1 = int(get<1>(operand_layout.stride()));
  int const sc_s1 = int(get<1>(scale_layout.stride()));
  // The operand strides index the DESTINATION/scale grids only; source reads
  // use `src`, whose head stride is the caller's (or the staging buffer's).

  int const op_s0 = int(get<0>(operand_layout.stride()));
  int const op_s2 = int(get<2>(operand_layout.stride()));
  int const sc_s0 = int(get<0>(scale_layout.stride()));
  int const sc_s2 = int(get<2>(scale_layout.stride()));
  (void)dim3;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties props{intelex::grf_size<128>};
  queue.submit([&](sycl::handler& cgh) {
    HybridQuantizeMxFunctor<DstElement, Layout, ElementScale, ScaleLayout>
        func{dst_buffer,
             src_buffer,
             scale_buffer,
             dim0,
             dim1,
             dim2,
             blocks,
             work_dim0,
             op_s0,
             op_s1,
             op_s2,
             sc_s0,
             sc_s1,
             sc_s2,
             lowp_max,
             src,
             src_seq_len,
             head_map};
    cgh.parallel_for<QuantizeMxKernel<DstElement, Layout, ElementScale,
                                       ScaleLayout>>(
        sycl::range<3>(dim2 * dim3, work_dim0, blocks), props, func);
  });
}

// Q and K have the same padded destination geometry in DeepSymm's current
// equal-physical-length contract; their source pitches may differ.
template <class DstElement, class Layout, class ElementScale, class ScaleLayout>
void quantize_mx_pair_from_bf16_device(
    sycl::queue& queue,
    DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src,
    Layout operand_layout,
    ElementScale* q_scale, ElementScale* k_scale,
    ScaleLayout scale_layout,
    HybridSourceStrides q_strides, HybridSourceStrides k_strides,
    int q_seq_len, int k_seq_len,
    const int* head_map = nullptr) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const heads = int(size<2>(operand_layout));
  int const batches = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  using Functor =
      HybridQuantizeMxFunctor<DstElement, Layout, ElementScale, ScaleLayout>;
  auto make_functor = [&](DstElement* dst, bfloat16_t const* src,
                          ElementScale* scale, HybridSourceStrides strides,
                          int src_len) {
    return Functor{
        dst, src, scale, dim0, dim1, heads, blocks, dim0,
        int(get<0>(operand_layout.stride())),
        int(get<1>(operand_layout.stride())),
        int(get<2>(operand_layout.stride())),
        int(get<0>(scale_layout.stride())),
        int(get<1>(scale_layout.stride())),
        int(get<2>(scale_layout.stride())),
        float(cutlass::platform::numeric_limits<DstElement>::max()),
        strides, src_len, head_map};
  };
  HybridQuantizeMxPairFunctor<Functor> func{
      make_functor(q_dst, q_src, q_scale, q_strides, q_seq_len),
      make_functor(k_dst, k_src, k_scale, k_strides, k_seq_len),
      heads * batches};
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties props{intelex::grf_size<128>};
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<QuantizeMxPairKernel<DstElement, Layout, ElementScale,
                                           ScaleLayout>>(
        sycl::range<3>(heads * batches * 2, dim0, blocks), props, func);
  });
}

// Cooperative Q/K quantizer with a normalized 128-point Hadamard transform.
// Four consecutive work-items own one head_dim row. Each work-item performs
// the H_32 butterflies in registers, then exchanges matching elements with the
// other three lanes for the remaining H_4 stages. Applying the same orthogonal
// transform to Q and K preserves QK^T before quantization while reducing
// MXFP4 outliers.
CUTLASS_DEVICE
uint16_t hmt_bf16_rne_bits(float value) {
  uint32_t const bits = sycl::bit_cast<uint32_t>(value);
  uint32_t const bias = 0x7fffu + ((bits >> 16) & 1u);
  return uint16_t((bits + bias) >> 16);
}

CUTLASS_DEVICE
int hmt_e8m0_scale_exponent(uint16_t amax_bits) {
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
  // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125).
  // This reduces small-value underflow.
  return sycl::clamp(source_exponent - 2 + int(mantissa > 104), -127, 127);
}

CUTLASS_DEVICE
void hmt_quantize_group_bf16_fallback(
  float const (&values)[kGroupSize],
  sycl::vec<uint32_t, 4>& packed,
  uint8_t& scale_byte) {
  uint16_t rounded[kGroupSize];
  uint16_t amax_bits = 0;
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    rounded[i] = hmt_bf16_rne_bits(values[i]);
    amax_bits = sycl::max(amax_bits, uint16_t(rounded[i] & 0x7fff));
  }
  int const scale_exponent = hmt_e8m0_scale_exponent(amax_bits);
  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int word_index = 0; word_index < 4; ++word_index) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      uint16_t const bits = rounded[word_index * 8 + i];
      uint8_t const sign = uint8_t((bits >> 12) & 0x8);
      uint8_t const encoded = quantize_bf16_e2m1_rne(
          uint16_t(bits & 0x7fff), scale_exponent);
      uint8_t const magnitude = sycl::min(uint8_t(7), encoded);
      word |= uint32_t(sign | magnitude) << (i * 4);
    }
    packed[word_index] = word;
  }
}

// Exact 2**scale_exponent for the threshold encoder. The fast-path domain
// keeps the biased exponent strictly normal, so this cannot create a denormal.
CUTLASS_DEVICE
float hmt_pow2_exponent(int scale_exponent) {
  return sycl::bit_cast<float>(uint32_t(scale_exponent + 127) << 23);
}

// Directly encode a rotated FP32 value to the E2M1 code produced by the
// original FP32 -> BF16 RNE -> E2M1 RNE path. These constants are the exact
// FP32 decision boundaries after composing both rounding operations. The
// alternating inclusive/exclusive comparisons preserve ties-to-even.
CUTLASS_DEVICE
uint8_t hmt_quantize_e2m1_threshold_fp32(float value,
                                         int scale_exponent) {
  uint8_t const sign = sycl::signbit(value) ? 0x8u : 0x0u;
  float const magnitude = sycl::fabs(value);
  float const scale = hmt_pow2_exponent(scale_exponent);
  if (magnitude <= 0.2509765625f * scale) return uint8_t(sign | 0u);
  if (magnitude < 0.748046875f * scale) return uint8_t(sign | 1u);
  if (magnitude <= 1.25390625f * scale) return uint8_t(sign | 2u);
  if (magnitude < 1.74609375f * scale) return uint8_t(sign | 3u);
  if (magnitude <= 2.5078125f * scale) return uint8_t(sign | 4u);
  if (magnitude < 3.4921875f * scale) return uint8_t(sign | 5u);
  if (magnitude <= 5.015625f * scale) return uint8_t(sign | 6u);
  return uint8_t(sign | 7u);
}

// Establish that every value in a rotated group can use the composite
// threshold encoder bit-for-bit. Common finite model activations take this
// path, requiring one BF16 rounding for the group amax instead of materializing
// 32 rounded BF16 values. Exceptional or scale-edge groups use the original
// whole-group fallback below.
CUTLASS_DEVICE
bool hmt_threshold_domain(float const (&values)[kGroupSize],
                          int& scale_exponent) {
  float amax = 0.0f;
  CUTE_UNROLL
  for (int i = 0; i < kGroupSize; ++i) {
    if (!sycl::isfinite(values[i])) {
      return false;
    }
    amax = sycl::fmax(amax, sycl::fabs(values[i]));
  }

  uint16_t const amax_bits =
      uint16_t(hmt_bf16_rne_bits(amax) & 0x7fff);
  if (amax_bits >= 0x7f80) {
    return false;
  }
  scale_exponent = hmt_e8m0_scale_exponent(amax_bits);
  if (scale_exponent < -124 || scale_exponent > 125) {
    return false;
  }

  // The threshold encoder's top code is exact only inside this rounded BF16
  // boundary. Clamping the E8M0 exponent can otherwise move a group outside
  // the composed encoder's domain. UOS uses Qmax=7.25.
  float const rounded_amax =
      sycl::bit_cast<float>(uint32_t(amax_bits) << 16);
  return rounded_amax <= 7.25f * hmt_pow2_exponent(scale_exponent);
}

CUTLASS_DEVICE
void hmt_quantize_group(float const (&values)[kGroupSize],
                        sycl::vec<uint32_t, 4>& packed,
                        uint8_t& scale_byte) {
  int scale_exponent = 0;
  if (!hmt_threshold_domain(values, scale_exponent)) {
    hmt_quantize_group_bf16_fallback(values, packed, scale_byte);
    return;
  }

  scale_byte = uint8_t(scale_exponent + 127);
  CUTE_UNROLL
  for (int word_index = 0; word_index < 4; ++word_index) {
    uint32_t word = 0;
    CUTE_UNROLL
    for (int i = 0; i < 8; ++i) {
      word |= uint32_t(hmt_quantize_e2m1_threshold_fp32(
                  values[word_index * 8 + i], scale_exponent))
              << (i * 4);
    }
    packed[word_index] = word;
  }
}

template <class DstElement, class ElementScale>
struct HybridQuantizeMxQkHmtFunctor {
  static_assert(sizeof_bits_v<DstElement> == 4,
                "HMT Q/K quantization requires MXFP4");
  static constexpr int kChunks = kGroupSize / 4;
  static constexpr int kLanes = kHeadDim / kGroupSize;
  static constexpr float kHadamardNorm128 = 0x1.6a09e6p-4f;

  DstElement* dst_buffer;
  bfloat16_t const* src_buffer;
  ElementScale* scale_buffer;
  int dim0;
  int op_s0, op_s1, op_s2;
  int sc_s0, sc_s1, sc_s2;
  HybridSourceStrides src;
  int src_seq_len;
  size_t total_groups;

  int src_offset(int sequence, int head_dim, int head) const {
    return sequence * src.s0 + head_dim * src.s1 + head * src.s2;
  }

  void operator()(sycl::nd_item<1> item, size_t gid) const {
    bool const active = gid < total_groups;
    size_t const safe_gid = active ? gid : 0;
    int const lane = int(safe_gid % size_t(kLanes));
    int const sequence =
        int((safe_gid / size_t(kLanes)) % size_t(dim0));
    int const head = int((safe_gid / size_t(kLanes)) / size_t(dim0));
    int const begin = lane * kGroupSize;

    uint64_t raw[kChunks];
    CUTE_UNROLL
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      uint64_t source = 0;
      int const column = begin + chunk * 4;
      if (sequence < src_seq_len) {
        source = *reinterpret_cast<uint64_t const*>(
            src_buffer + src_offset(sequence, column, head));
      }
      raw[chunk] = source;
    }

    float values[kGroupSize];
    CUTE_UNROLL
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      CUTE_UNROLL
      for (int i = 0; i < 4; ++i) {
        values[chunk * 4 + i] = float(
            bfloat16_t::bitcast(uint16_t(raw[chunk] >> (i * 16))));
      }
    }
    CUTE_UNROLL
    for (int stage = 0; stage < 5; ++stage) {
      int const bit = 1 << stage;
      CUTE_UNROLL
      for (int i = 0; i < kGroupSize; ++i) {
        if ((i & bit) == 0) {
          float const a = values[i];
          float const b = values[i ^ bit];
          values[i] = a + b;
          values[i ^ bit] = a - b;
        }
      }
    }
    auto subgroup = item.get_sub_group();
    int const subgroup_lane = int(subgroup.get_local_id()[0]);
    CUTE_UNROLL
    for (int stage = 0; stage < 2; ++stage) {
      int const lane_bit = 1 << stage;
      int const partner = subgroup_lane ^ lane_bit;
      bool const is_low = (lane & lane_bit) == 0;
      CUTE_UNROLL
      for (int i = 0; i < kGroupSize; ++i) {
        float const other =
            sycl::select_from_group(subgroup, values[i], partner);
        values[i] = is_low ? values[i] + other : other - values[i];
      }
    }
    CUTE_UNROLL
    for (int i = 0; i < kGroupSize; ++i) {
      values[i] *= kHadamardNorm128;
    }

    sycl::vec<uint32_t, 4> packed(0u);
    uint8_t scale_byte = 0;
    hmt_quantize_group(values, packed, scale_byte);
    if (active) {
      scale_buffer[sequence * sc_s0 + lane * sc_s1 + head * sc_s2] =
          ElementScale::bitcast(scale_byte);
      int const byte_offset =
          (sequence * op_s0 + begin * op_s1 + head * op_s2) / 2;
      *reinterpret_cast<sycl::vec<uint32_t, 4>*>(
          reinterpret_cast<uint8_t*>(dst_buffer) + byte_offset) = packed;
    }
  }
};

template <class Functor>
struct HybridQuantizeMxQkHmtPairFunctor {
  Functor q;
  Functor k;
  size_t groups;

  void operator()(sycl::nd_item<1> item) const {
    size_t const gid = item.get_global_id(0);
    bool const is_k = gid >= groups;
    Functor const operand = is_k ? k : q;
    operand(item, is_k ? gid - groups : gid);
  }
};

template <class DstElement, class Layout, class ElementScale,
          class ScaleLayout>
void quantize_mx_qk_hmt_pair_from_bf16_device(
    sycl::queue& queue,
    DstElement* q_dst, DstElement* k_dst,
    bfloat16_t const* q_src, bfloat16_t const* k_src,
    Layout operand_layout,
    ElementScale* q_scale, ElementScale* k_scale,
    ScaleLayout scale_layout,
    HybridSourceStrides q_strides, HybridSourceStrides k_strides,
    int q_seq_len, int k_seq_len) {
  int const dim0 = int(size<0>(operand_layout));
  int const dim1 = int(size<1>(operand_layout));
  int const heads = int(size<2>(operand_layout));
  int const batches = int(size<3>(operand_layout));
  int const blocks = cute::ceil_div(dim1, kGroupSize);
  size_t const groups = size_t(dim0) * blocks * heads * batches;
  using Functor = HybridQuantizeMxQkHmtFunctor<DstElement, ElementScale>;
  auto make_functor = [&](DstElement* dst, bfloat16_t const* src,
                          ElementScale* scale, HybridSourceStrides strides,
                          int src_len) {
    return Functor{dst,
                   src,
                   scale,
                   dim0,
                   int(get<0>(operand_layout.stride())),
                   int(get<1>(operand_layout.stride())),
                   int(get<2>(operand_layout.stride())),
                   int(get<0>(scale_layout.stride())),
                   int(get<1>(scale_layout.stride())),
                   int(get<2>(scale_layout.stride())),
                   strides,
                   src_len,
                   groups};
  };
  HybridQuantizeMxQkHmtPairFunctor<Functor> functor{
      make_functor(q_dst, q_src, q_scale, q_strides, q_seq_len),
      make_functor(k_dst, k_src, k_scale, k_strides, k_seq_len),
      groups};
  constexpr size_t kWorkGroupSize = 256;
  size_t const rounded =
      ((2 * groups + kWorkGroupSize - 1) / kWorkGroupSize) *
      kWorkGroupSize;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties properties{intelex::grf_size<128>};
  queue.submit([&](sycl::handler& handler) {
    // SIMD16 removes this register-heavy kernel's spill warning, but SIMD32 is
    // faster in both isolated producer and representative multi-card tests.
    handler.parallel_for<QuantizeMxQkHmtPairKernel<
        DstElement, Layout, ElementScale, ScaleLayout>>(
        sycl::nd_range<1>(rounded, kWorkGroupSize), properties,
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
          functor(item);
        });
  });
}

}  // namespace deep_symm::quantization::mx
