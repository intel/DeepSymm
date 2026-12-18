/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Schraudolph exponent-field approximation of 2^x, shared by the ring
 * attention probability producers (bf16 / fp8_mixed / mxfp4 / mxfp8). Mirrors
 * DeepKlox csrc/common/schraudolph_exp2.hpp, plus the FP16-domain variant used
 * by the MXFP8 P -> E4M3 reorder.
 *
 * Sources:
 *   N. N. Schraudolph, "A Fast, Compact Approximation of the Exponential
 *   Function", Neural Computation 11(4), 1999.
 *   https://nic.schraudolph.org/pubs/Schraudolph99.pdf
 *
 * FP32 domain: 2^x ~= bit_cast<float>(uint32(x * 2^23 + (127 - b) * 2^23)).
 * Max relative error is ~3.9% (-3.9% / +2.0%). Callers center the scores first
 * (x = s - max) and fold 2^23 and the bias into their existing per-element
 * mad, so only the saturating float -> uint convert below remains.
 *
 * FP16 domain: the same argument scaled to the FP16 bit layout,
 * x * 2^10 + B16, with B16 = (1064866805 - 112 * 2^23) / 2^13 + 0.5. A
 * saturating float -> uint16 truncation of it equals RNE(f32 bits -> f16) of
 * the FP32-domain result up to exact ties, so the f32 -> f16 move disappears.
 **************************************************************************************************/

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include "cute/config.hpp"
#include "cute/util/sycl_vec.hpp"

namespace deep_symm::exp2_detail {

inline constexpr float kSchraudolphScale = 8388608.0f;             // 2^23
inline constexpr float kSchraudolphBias = 1064866805.0f;           // (127 - 0.043677) * 2^23
inline constexpr float kSchraudolphExactZeroBias = 1065353216.0f;  // 1.0f bit pattern

// FP16-domain constants. kSchraudolph16Bias is the float the MXFP8 kernel was
// validated with (15301.123f); the exact formula value rounds one float ulp
// higher, so keep the literal.
inline constexpr float kSchraudolph16Scale = 1024.0f;  // 2^10
inline constexpr float kSchraudolph16Bias = 15301.123f;

// Saturating float -> uint convert of an argument that already includes the
// exponent bias. Negative values (and -inf of masked rows) become zero, the
// correct exp2 underflow, in the same instruction as the convert.
CUTE_DEVICE float schraudolph_saturating_bits(float x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  uint32_t bits;
  asm("{\n"
      ".decl DS_SCH_SRC_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl DS_SCH_DST_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      "mov.sat (M1, 16) DS_SCH_DST_UD(0,0)<1> DS_SCH_SRC_F(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(bits)
      : "rw"(x));
  return sycl::bit_cast<float>(bits);
#else
  return sycl::bit_cast<float>(uint32_t(sycl::max(x, 0.0f)));
#endif
}

// Two values in one SIMD32 instruction (one 2-GRF operand).
CUTE_DEVICE cute::intel::vector_t<float, 2> schraudolph_saturating_bits_x2(float x0, float x1) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  cute::intel::vector_t<float, 2> const inputs{x0, x1};
  cute::intel::vector_t<uint32_t, 2> bits;
  asm("{\n"
      ".decl DS_SCH2_SRC_F v_type=G type=F num_elts=32 alias=<%1,0>\n"
      ".decl DS_SCH2_DST_UD v_type=G type=UD num_elts=32 alias=<%0,0>\n"
      "mov.sat (M1_NM, 32) DS_SCH2_DST_UD(0,0)<1> DS_SCH2_SRC_F(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(bits)
      : "rw"(inputs));
  return sycl::bit_cast<cute::intel::vector_t<float, 2>>(bits);
#else
  return cute::intel::vector_t<float, 2>{schraudolph_saturating_bits(x0),
                                   schraudolph_saturating_bits(x1)};
#endif
}

// 2^x for an unbiased (centered) exponent argument.
CUTE_DEVICE float schraudolph_exp2(float x) {
  return schraudolph_saturating_bits(sycl::fma(x, kSchraudolphScale, kSchraudolphBias));
}

// Variant whose bias is exact at x = 0 (history rescale keeps 1.0).
CUTE_DEVICE float schraudolph_exp2_exact_zero(float x) {
  return schraudolph_saturating_bits(sycl::fma(x, kSchraudolphScale, kSchraudolphExactZeroBias));
}

// FP16-domain saturating convert of four per-lane FP16-domain arguments
// (x * kSchraudolph16Scale + kSchraudolph16Bias, in FP32) straight into a
// packed HF register image: words 0-15 of GRF 0 <- [a0 | a1] interleaved,
// words 0-15 of GRF 1 <- [b0 | b1] interleaved. Packed FP32 -> U16 converts
// need dst stride 2, so each (x0, x1) pair is one 2-GRF operand converted by
// two strided movs. Inputs are taken by const reference: by-value floats
// made IGC add ~128 movs to the MXFP8 kernel.
CUTE_DEVICE void schraudolph16_saturating_hf4(float const& a0, float const& a1, float const& b0,
                                              float const& b1, cute::intel::half4& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  cute::intel::float2 pa, pb;
  pa[0] = a0; pa[1] = a1; pb[0] = b0; pb[1] = b1;
  asm("{\n"
      ".decl S16_TMP_UW v_type=G type=UW num_elts=64 alias=<%0,0>\n"
      ".decl S16_IN_A v_type=G type=F num_elts=32 alias=<%1,0>\n"
      ".decl S16_IN_B v_type=G type=F num_elts=32 alias=<%2,0>\n"
      "mov.sat (M1, 16) S16_TMP_UW(0,0)<2> S16_IN_A(0,0)<2;1,0>\n"
      "mov.sat (M1, 16) S16_TMP_UW(0,1)<2> S16_IN_A(0,1)<2;1,0>\n"
      "mov.sat (M1, 16) S16_TMP_UW(1,0)<2> S16_IN_B(0,0)<2;1,0>\n"
      "mov.sat (M1, 16) S16_TMP_UW(1,1)<2> S16_IN_B(0,1)<2;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(pa), "rw"(pb));
#else
  CUTE_INVALID_CONTROL_PATH("Schraudolph16 convert requires Intel Xe");
#endif
}

}  // namespace deep_symm::exp2_detail
