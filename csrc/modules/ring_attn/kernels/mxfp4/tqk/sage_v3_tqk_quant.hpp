// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Transposed-QK quantizers use the same E2M1 codes and UE8M0 group scales as
// the shared MX quantizers (sageattn_mx_quant.hpp). Only the K and V storage
// order differs:
//   K    64-key panels of 4 KB, the register image of the QK A operand
//   (prepacked_k_word) in VNNI order, so the
//        mainloop loads a panel with one block load; scales in the A-scale
//        layout (prepacked_k_scale).
//   V^T  64-key panels of 4 KB, dim-major with the keys in the P^T slot order
//   (tqk_v_slot), VNNI order; scales in
//        the same A-scale layout.
//   Q    plain row-major E2M1 and group scales, as the shared quantizer writes
//   it.
// Heads, sequences and strides follow the plain padded HND operand layout the
// FMHA kernel is given.
#pragma once
#include <sycl/sycl.hpp>

#include "../../../register_policy.h"
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "sycl/ext/oneapi/bfloat16.hpp"
#include "sycl/ext/oneapi/experimental/float_4bit/types.hpp"
#include <cstdint>
#include <limits>

namespace deep_symm::ring_attn::tqk {

// The quantization and launch helpers below were copied verbatim from DeepKLoX.
// DeepSymm's quantization/ headers carry the same RNE and UOS scale rules but are not
// among the port's files.
namespace mxquant {
constexpr int kGroupSize = 32;
struct SourceStrides {
  int64_t s0, s1, s2;
};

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

// Reference RNE encode of one BF16 magnitude against a power-of-two scale.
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
  magnitude = sycl::min(uint8_t(7), magnitude);
  return uint8_t(sign | magnitude);
}

// Two elements per call (DPC++ 2026.2+: the hardware BF16->E2M1 conversion for finite normal values).
CUTLASS_DEVICE
uint8_t quantize_bf16_pair_e2m1_rne(uint16_t bits0, uint16_t bits1,
                                    int scale_exponent) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__INTEL_LLVM_COMPILER) && \
    __INTEL_LLVM_COMPILER >= 20260200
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
    return __builtin_spirv_ConvertBF16ToE2M1INTEL(values);
  }
#endif
  return uint8_t(quantize_bf16_e2m1_rne(bits0, scale_exponent) |
                 (quantize_bf16_e2m1_rne(bits1, scale_exponent) << 4));
}

CUTLASS_DEVICE
int e8m0_scale_exponent_from_amax(uint16_t amax_bits) {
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
    // UOS (Qmax = 7.25 = 4 * 1.8125): mantissa > 104 (= 128 * 0.8125)
    // Minimizes global MXFP4 quantization error, avoiding small-value underflow.
    scale_exponent = source_exponent - 2 + int(mantissa > 104);
    scale_exponent = sycl::clamp(scale_exponent, -127, 127);
  }
  return scale_exponent;
}
}  // namespace mxquant

template <class KernelName, class Kernel>
void nd_launch(sycl::queue &q, const sycl::nd_range<1> &range, const Kernel &kernel) {
  q.submit([&](sycl::handler &h) { h.parallel_for<KernelName>(range, kernel); });
}
template <class KernelName, class Kernel>
void nd_launch(sycl::queue &q, const sycl::range<3> &global, const sycl::range<3> &local, const Kernel &kernel) {
  q.submit([&](sycl::handler &h) { h.parallel_for<KernelName>(sycl::nd_range<3>(global, local), kernel); });
}
template <class T>
inline T *scratch_ptr() {
  return static_cast<T *>(sycl::ext::oneapi::experimental::get_work_group_scratch_memory());
}

using mxquant::kGroupSize;
using mxquant::SourceStrides;
using bfloat16_t = cutlass::bfloat16_t;
constexpr int kHeadDim = 128;
using namespace cute;

template <class> class QuantizeQkRowsKernel;
template <class, class> class QuantizeVtKernel;
template <class, class> class RepackKKernel;

// Prepacked K (BF16-score dense FMHA, transposed QK: K is the A operand).
// Register image of a 64-key panel (1024 words): [head-dim half 0: 32 rows of
// 64 B][half 1], row r = [key 2r words of the half | key 2r+1], i.e. 8 A atoms
// of 8 keys per half; stored in VNNI order (vnni_panel_byte). Requires dense
// 128-element rows.
CUTLASS_HOST_DEVICE
int64_t prepacked_k_word(int key, int word) {
  return int64_t(key >> 6) * 1024 + (word >> 3) * 512 + ((key & 63) >> 1) * 16 +
         (key & 1) * 8 + (word & 7);
}

// Stored order of a prepacked K / V^T panel: byte b of the 4 KB panel image
// above (the FMHA register image) is stored where a d8 64 B x 64-row VNNI block
// load returns it (row 4 (b / 256) + b % 4, column (b / 4) % 64).
CUTLASS_HOST_DEVICE constexpr int vnni_panel_byte(int b) {
  return (4 * (b >> 8) + (b & 3)) * 64 + ((b >> 2) & 63);
}

// Stores the 8 image words lo[0..3], hi[0..3] of one head-dim half of a key (w
// = prepacked word index, w % 8 == 0): byte j of the 8 words is one 8 B store;
// the 8 keys k % 8 = 0..7 of a sub-group fill one 64 B row.
template <class V4>
CUTLASS_DEVICE void store_prepacked_k8(uint32_t *head_words, int64_t w,
                                       V4 const &lo, V4 const &hi) {
  uint8_t *const panel =
      reinterpret_cast<uint8_t *>(head_words + (w & ~int64_t(1023)));
  int const b0 = int(w & 1023) * 4;
  // t[j] = bytes j of words a, b, c, d (low byte first).
  auto transpose4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                       uint32_t(&t)[4]) {
    uint32_t const p = (a & 0x00ff00ffu) | ((b & 0x00ff00ffu) << 8);
    uint32_t const q = ((a >> 8) & 0x00ff00ffu) | (b & 0xff00ff00u);
    uint32_t const r = (c & 0x00ff00ffu) | ((d & 0x00ff00ffu) << 8);
    uint32_t const u = ((c >> 8) & 0x00ff00ffu) | (d & 0xff00ff00u);
    t[0] = (p & 0xffffu) | (r << 16);
    t[1] = (q & 0xffffu) | (u << 16);
    t[2] = (p >> 16) | (r & 0xffff0000u);
    t[3] = (q >> 16) | (u & 0xffff0000u);
  };
  uint32_t tl[4], th[4];
  transpose4(lo[0], lo[1], lo[2], lo[3], tl);
  transpose4(hi[0], hi[1], hi[2], hi[3], th);
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    *reinterpret_cast<cute::intel::vector_t<uint32_t, 2> *>(
        panel + vnni_panel_byte(b0 + j)) =
        cute::intel::vector_t<uint32_t, 2>{tl[j], th[j]};
  }
}

// Byte of the K scale (key, head-dim group) in its head's region: per panel 256
// B = 4 rows of 64 B, row (group / 2, key % 64 / 32) = [scales of group 2h for
// 32 keys | group 2h + 1]: the A-scale layout.
CUTLASS_HOST_DEVICE
int64_t prepacked_k_scale(int key, int group) {
  return int64_t(key >> 6) * 256 + ((group >> 1) * 2 + ((key & 63) >> 5)) * 64 +
         (group & 1) * 32 + (key & 31);
}

// P^T / V^T K-index (slot) of a key within its 64-key panel: the transposed
// producer takes S^T atoms (8 keys each) in the order 0,2,4,6,1,3,5,7, so slots
// 0-31 hold the keys with key % 16 < 8.
CUTLASS_HOST_DEVICE constexpr int tqk_v_slot(int key) {
  int const a = key >> 3, r = key & 7, idx = (a & 1) * 4 + (a >> 1);
  return 8 * (2 * (idx >> 1) + (r & 1)) + 4 * (idx & 1) + (r >> 1);
}

// Branch-free form of quantize_bf16_pair_e2m1_rne for one u32 holding two
// BF16 values (low half first). Exact when the group amax is finite and
// scale_exponent >= -100 (see e2m1_fast_domain): the scale is applied by
// subtracting it from the exponent field, and results whose exponent field
// drops to <= 0 are below 2^-126 after scaling and quantize to signed zero.
CUTLASS_DEVICE
uint8_t quantize_bf16_pair_e2m1_fast(uint32_t pair, int scale_exponent) {
#if defined(__SYCL_DEVICE_ONLY__)
  int const sub = scale_exponent * 128;
  int const lo = sycl::max(int(pair & 0x7fffu) - sub, 0);
  int const hi = sycl::max(int((pair >> 16) & 0x7fffu) - sub, 0);
  sycl::detail::fp4_bfloat16_vec2 values{
      sycl::bit_cast<__bf16>(uint16_t((pair & 0x8000u) | uint32_t(lo))),
      sycl::bit_cast<__bf16>(
          uint16_t(((pair >> 16) & 0x8000u) | uint32_t(hi)))};
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260200
  return __builtin_spirv_ConvertBF16ToE2M1INTEL(values);
#else
  return __builtin_spirv_ClampConvertBF16ToE2M1INTEL(values);
#endif
#else
  return mxquant::quantize_bf16_pair_e2m1_rne(
      uint16_t(pair), uint16_t(pair >> 16), scale_exponent);
#endif
}

CUTLASS_DEVICE
bool e2m1_fast_domain(uint16_t amax_bits, int scale_exponent) {
  return amax_bits < 0x7f80 && scale_exponent >= -100;
}

CUTLASS_DEVICE
int scale_exponent_from_amax(uint16_t amax_bits) {
  return mxquant::e8m0_scale_exponent_from_amax(amax_bits);
}

using QuantU32x4 = cute::intel::vector_t<uint32_t, 4>;

// Row quantizer helpers (SIMD16, lane = row). A 32-element group is 16 dwords
// of BF16 pairs held as four U32x4 (element k of the group: dword k / 2 =
// component (k / 2) % 4 of vector k / 8). Exact amax of the |BF16| bits.
CUTLASS_DEVICE uint32_t group_amax_bits(QuantU32x4 const &x0,
                                        QuantU32x4 const &x1,
                                        QuantU32x4 const &x2,
                                        QuantU32x4 const &x3) {
  uint32_t m;
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl W0 v_type=G type=UW num_elts=128 alias=<%1,0>\n"
      ".decl W1 v_type=G type=UW num_elts=128 alias=<%2,0>\n"
      ".decl W2 v_type=G type=UW num_elts=128 alias=<%3,0>\n"
      ".decl W3 v_type=G type=UW num_elts=128 alias=<%4,0>\n"
      ".decl T v_type=G type=UW num_elts=256\n"
      ".decl U v_type=G type=UW num_elts=256\n"
      ".decl MW v_type=G type=UW num_elts=32 alias=<%0,0>\n"
      "and (M1_NM,32) T(0,0)<1> W0(0,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(1,0)<1> W0(1,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(2,0)<1> W0(2,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(3,0)<1> W0(3,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(4,0)<1> W1(0,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(5,0)<1> W1(1,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(6,0)<1> W1(2,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) T(7,0)<1> W1(3,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(0,0)<1> W2(0,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(1,0)<1> W2(1,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(2,0)<1> W2(2,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(3,0)<1> W2(3,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(4,0)<1> W3(0,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(5,0)<1> W3(1,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(6,0)<1> W3(2,0)<1;1,0> 0x7fff:uw\n"
      "and (M1_NM,32) U(7,0)<1> W3(3,0)<1;1,0> 0x7fff:uw\n"
      "max (M1_NM,32) T(0,0)<1> T(0,0)<1;1,0> U(0,0)<1;1,0>\n"
      "max (M1_NM,32) T(1,0)<1> T(1,0)<1;1,0> U(1,0)<1;1,0>\n"
      "max (M1_NM,32) T(2,0)<1> T(2,0)<1;1,0> U(2,0)<1;1,0>\n"
      "max (M1_NM,32) T(3,0)<1> T(3,0)<1;1,0> U(3,0)<1;1,0>\n"
      "max (M1_NM,32) T(4,0)<1> T(4,0)<1;1,0> U(4,0)<1;1,0>\n"
      "max (M1_NM,32) T(5,0)<1> T(5,0)<1;1,0> U(5,0)<1;1,0>\n"
      "max (M1_NM,32) T(6,0)<1> T(6,0)<1;1,0> U(6,0)<1;1,0>\n"
      "max (M1_NM,32) T(7,0)<1> T(7,0)<1;1,0> U(7,0)<1;1,0>\n"
      "max (M1_NM,32) T(0,0)<1> T(0,0)<1;1,0> T(4,0)<1;1,0>\n"
      "max (M1_NM,32) T(1,0)<1> T(1,0)<1;1,0> T(5,0)<1;1,0>\n"
      "max (M1_NM,32) T(2,0)<1> T(2,0)<1;1,0> T(6,0)<1;1,0>\n"
      "max (M1_NM,32) T(3,0)<1> T(3,0)<1;1,0> T(7,0)<1;1,0>\n"
      "max (M1_NM,32) T(0,0)<1> T(0,0)<1;1,0> T(2,0)<1;1,0>\n"
      "max (M1_NM,32) T(1,0)<1> T(1,0)<1;1,0> T(3,0)<1;1,0>\n"
      "max (M1_NM,32) T(0,0)<1> T(0,0)<1;1,0> T(1,0)<1;1,0>\n"
      "max (M1,16) MW(0,0)<2> T(0,0)<2;1,0> T(0,1)<2;1,0>\n"
      "mov (M1,16) MW(0,1)<2> 0x0:uw\n"
      "}\n"
      : "=rw"(m)
      : "rw"(x0), "rw"(x1), "rw"(x2), "rw"(x3));
#else
  m = 0;
#endif
  return m;
}

// Fast-path codes of one group: every BF16 times 2^-se (mult = that BF16 in
// both halves), then the hardware RNE convert. Word w of the result = elements
// 8w..8w+7 (low nibble first). Exact where quantize_bf16_pair_e2m1_fast is.
CUTLASS_DEVICE QuantU32x4 group_codes_fast(QuantU32x4 const &x0,
                                           QuantU32x4 const &x1,
                                           QuantU32x4 const &x2,
                                           QuantU32x4 const &x3,
                                           uint32_t mult) {
  QuantU32x4 out;
#if defined(__SYCL_DEVICE_ONLY__)
  asm("{\n"
      ".decl B0 v_type=G type=BF num_elts=128 alias=<%1,0>\n"
      ".decl B1 v_type=G type=BF num_elts=128 alias=<%2,0>\n"
      ".decl B2 v_type=G type=BF num_elts=128 alias=<%3,0>\n"
      ".decl B3 v_type=G type=BF num_elts=128 alias=<%4,0>\n"
      ".decl MB v_type=G type=BF num_elts=32 alias=<%5,0>\n"
      ".decl S v_type=G type=BF num_elts=512\n"
      ".decl SD0 v_type=G type=UD num_elts=16 alias=<S,0>\n"
      ".decl SD1 v_type=G type=UD num_elts=16 alias=<S,64>\n"
      ".decl SD2 v_type=G type=UD num_elts=16 alias=<S,128>\n"
      ".decl SD3 v_type=G type=UD num_elts=16 alias=<S,192>\n"
      ".decl SD4 v_type=G type=UD num_elts=16 alias=<S,256>\n"
      ".decl SD5 v_type=G type=UD num_elts=16 alias=<S,320>\n"
      ".decl SD6 v_type=G type=UD num_elts=16 alias=<S,384>\n"
      ".decl SD7 v_type=G type=UD num_elts=16 alias=<S,448>\n"
      ".decl SD8 v_type=G type=UD num_elts=16 alias=<S,512>\n"
      ".decl SD9 v_type=G type=UD num_elts=16 alias=<S,576>\n"
      ".decl SD10 v_type=G type=UD num_elts=16 alias=<S,640>\n"
      ".decl SD11 v_type=G type=UD num_elts=16 alias=<S,704>\n"
      ".decl SD12 v_type=G type=UD num_elts=16 alias=<S,768>\n"
      ".decl SD13 v_type=G type=UD num_elts=16 alias=<S,832>\n"
      ".decl SD14 v_type=G type=UD num_elts=16 alias=<S,896>\n"
      ".decl SD15 v_type=G type=UD num_elts=16 alias=<S,960>\n"
      ".decl C0 v_type=G type=UD num_elts=16\n"
      ".decl C1 v_type=G type=UD num_elts=16\n"
      ".decl C2 v_type=G type=UD num_elts=16\n"
      ".decl C3 v_type=G type=UD num_elts=16\n"
      ".decl C4 v_type=G type=UD num_elts=16\n"
      ".decl C5 v_type=G type=UD num_elts=16\n"
      ".decl C6 v_type=G type=UD num_elts=16\n"
      ".decl C7 v_type=G type=UD num_elts=16\n"
      ".decl O v_type=G type=UD num_elts=64 alias=<%0,0>\n"
      "mul (M1_NM,32) S(0,0)<1> B0(0,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(1,0)<1> B0(1,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(2,0)<1> B0(2,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(3,0)<1> B0(3,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(4,0)<1> B1(0,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(5,0)<1> B1(1,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(6,0)<1> B1(2,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(7,0)<1> B1(3,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(8,0)<1> B2(0,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(9,0)<1> B2(1,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(10,0)<1> B2(2,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(11,0)<1> B2(3,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(12,0)<1> B3(0,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(13,0)<1> B3(1,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(14,0)<1> B3(2,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "mul (M1_NM,32) S(15,0)<1> B3(3,0)<1;1,0> MB(0,0)<1;1,0>\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C0.0 SD0.0 SD2.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C1.0 SD1.0 SD3.0 %%null.0\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C2.0 SD4.0 SD6.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C3.0 SD5.0 SD7.0 %%null.0\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C4.0 SD8.0 SD10.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C5.0 SD9.0 SD11.0 %%null.0\n"
      "dnscl.bftoe2m1.mode0.rne (M1,16) C6.0 SD12.0 SD14.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1,16) C7.0 SD13.0 SD15.0 %%null.0\n"
      "or (M1,16) O(0,0)<1> C0(0,0)<1;1,0> C1(0,0)<1;1,0>\n"
      "or (M1,16) O(1,0)<1> C2(0,0)<1;1,0> C3(0,0)<1;1,0>\n"
      "or (M1,16) O(2,0)<1> C4(0,0)<1;1,0> C5(0,0)<1;1,0>\n"
      "or (M1,16) O(3,0)<1> C6(0,0)<1;1,0> C7(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(out)
      : "rw"(x0), "rw"(x1), "rw"(x2), "rw"(x3), "rw"(mult));
#endif
  return out;
}

// Codes of one 32-element group outside the fast domain, read again from the
// source (scalar RNE).
__attribute__((noinline)) inline QuantU32x4
group_codes_slow(uint32_t const *src, int scale_exponent) {
  QuantU32x4 out;
#pragma unroll 1
  for (int w = 0; w < 4; ++w) {
    uint32_t word = 0;
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      uint32_t const pair = src[4 * w + i];
      word |= uint32_t(mxquant::quantize_bf16_pair_e2m1_rne(
                  uint16_t(pair), uint16_t(pair >> 16), scale_exponent))
              << (8 * i);
    }
    out[w] = word;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Q / K: one work-item per row quantizes the whole 128-element row, all four
// group loads issued before any packing. Rows at or past the logical length
// give the 0x00 code and 127 scale pad pair.
// ---------------------------------------------------------------------------
// Sum over the 32 codes of a group of (2 |E2M1 value|)^2, from the bit planes
// of the magnitudes m = 4 b2 + 2 b1 + b0: b0 + 4 b1 + 4 b1 b0 + b2 (16 + 19 b0 +
// 44 b1 + 56 b1 b0) (0, 1, 4, 9, 16, 36, 64, 144).
CUTLASS_DEVICE uint32_t group_code_sq4(QuantU32x4 const &c) {
  uint32_t n0 = 0, n1 = 0, n10 = 0, n2 = 0, n20 = 0, n21 = 0, n210 = 0;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) {
    uint32_t const b0 = c[j] & 0x11111111u, b1 = (c[j] >> 1) & 0x11111111u,
                   b2 = (c[j] >> 2) & 0x11111111u, b10 = b1 & b0;
    n0 += sycl::popcount(b0);
    n1 += sycl::popcount(b1);
    n10 += sycl::popcount(b10);
    n2 += sycl::popcount(b2);
    n20 += sycl::popcount(b2 & b0);
    n21 += sycl::popcount(b2 & b1);
    n210 += sycl::popcount(b2 & b10);
  }
  return n0 + 4 * (n1 + n10) + 16 * n2 + 19 * n20 + 44 * n21 + 56 * n210;
}

struct QuantizeQkFoldFields {
  float q_mult; // see fold_multiplier
  // Per 16 K rows (h * (kv_rows / 16) + row / 16) / 16 Q rows (h * (q_rows /
  // 16) + row / 16): the largest bound >= squared L2 norm of a quantized row
  // (exact from the E2M1 codes; outside the fast domain 36 * 128 4^scale per
  // group, +inf for a non-finite group), read by fold_wrap_guard.
  float *k_n2;
  float *q_n2;
};
struct QuantizeQkNoFold {};

// Fused Q quantize (TQK_FUSE_Q_REGS): optional per-group sink of quantize_row. The default (QuantizeNoSink) compiles
// exactly the standalone quantizer; the fused first round passes a sink that also keeps the row's codes / scale bytes
// in registers (its own Q^T operand) and may suppress duplicate stores.
struct QuantizeNoSink {
  static constexpr bool kOn = false;
  static constexpr bool store = true;
};

// FoldQ: Q rows are quantized times fold.q_mult.
template <class DstElement, class ElementScale, bool FoldQ = false>
struct QuantizeQkRowsFunctor {
  // [0] = Q, [1] = K.
  DstElement *dst_buffer[2];
  bfloat16_t const *src_buffer[2];
  ElementScale *scale_buffer[2];
  int dim0[2];
  int64_t op_s0, op_s1,
      op_s2[2]; // destination strides in elements (Q: row, column; head)
  int64_t sc_s0, sc_s1, sc_s2[2]; // Q scale strides (row, group, head); K
                                  // scales use prepacked_k_scale
  SourceStrides src[2];
  int src_seq_len[2];
  // Empty unless FoldQ: the kernel arguments of the unfolded quantizer stay
  // as they are.
  [[no_unique_address]] std::conditional_t<FoldQ, QuantizeQkFoldFields,
                                           QuantizeQkNoFold> fold;

  int64_t src_offset(int which, int mn) const {
    return int64_t(mn) * src[which].s0;
  }

  // Row of W into dst_buffer[W] / scale_buffer[W]; Out 1 (FoldQ, W = 0): times
  // fold.q_mult. n2: adds the squared-norm bound of the quantized row (see
  // QuantizeQkFoldFields).
  template <int W, int Out = 0, bool Norm = false, class Sink = QuantizeNoSink>
  void quantize_row(int mn, int h, float *n2 = nullptr, Sink sink = {}) const {
    if (mn >= dim0[W]) {
      return;
    }
    constexpr int kBlocks = kHeadDim / kGroupSize;
    QuantU32x4 x[kBlocks * 4] = {};
    uint32_t const *const row = reinterpret_cast<uint32_t const *>(
        src_buffer[W] + src_offset(W, mn) + int64_t(h) * src[W].s2);
    // One branch around all loads (per-load selects may compile to one branch
    // each).
    // With a sink (the fused first round, inside the mainloop) the row is loaded one
    // 32-element group at a time below, so that only 16 registers of it are live at once (same values).
    if constexpr (!Sink::kOn) {
      if (mn < src_seq_len[W]) {
        CUTE_UNROLL
        for (int i = 0; i < kBlocks * 4; ++i)
          x[i] = *reinterpret_cast<QuantU32x4 const *>(row + 4 * i);
      }
    }
    if constexpr (Out == 1) {
      auto mul = [&](uint32_t p) {
        auto h = [&](uint32_t bits) {
          return uint32_t(
              bfloat16_t(sycl::bit_cast<float>(bits) * fold.q_mult).storage);
        };
        return h(p << 16) | (h(p & 0xffff0000u) << 16);
      };
      CUTE_UNROLL
      for (int i = 0; i < kBlocks * 4; ++i)
        CUTE_UNROLL
      for (int j = 0; j < 4; ++j)
        x[i][j] = mul(x[i][j]);
    }
    DstElement *dst = dst_buffer[W];
    ElementScale *scales = scale_buffer[W];
    uint8_t *const head_bytes =
        reinterpret_cast<uint8_t *>(dst) + int64_t(h) * op_s2[W] / 2;
    QuantU32x4 half[2];
    CUTE_UNROLL
    for (int b = 0; b < kBlocks; ++b) {
      if constexpr (Sink::kOn) {
        static_assert(Out == 0, "sink path: unfolded Q only");
        if (mn < src_seq_len[W]) {
          CUTE_UNROLL
          for (int i = 4 * b; i < 4 * b + 4; ++i)
            x[i] = *reinterpret_cast<QuantU32x4 const *>(row + 4 * i);
        }
      }
      uint32_t const amax_bits =
          group_amax_bits(x[4 * b], x[4 * b + 1], x[4 * b + 2], x[4 * b + 3]) &
          0xffffu;
      int const scale_exponent = scale_exponent_from_amax(uint16_t(amax_bits));
      int64_t const scale_offset =
          W == 1 ? prepacked_k_scale(mn, b)
                 : int64_t(mn) * sc_s0 + int64_t(b) * sc_s1;
      if (!Sink::kOn || sink.store)
        scales[scale_offset + int64_t(h) * sc_s2[W]] =
            ElementScale::bitcast(uint8_t(scale_exponent + 127));
      uint32_t const mult = uint32_t(127 - scale_exponent) << 7;
      QuantU32x4 out;
      if (e2m1_fast_domain(uint16_t(amax_bits), scale_exponent)) {
        out = group_codes_fast(x[4 * b], x[4 * b + 1], x[4 * b + 2],
                               x[4 * b + 3], mult | (mult << 16));
        if constexpr (Norm)
          *n2 += sycl::ldexp(float(group_code_sq4(out)), 2 * scale_exponent - 2);
      } else {
        if constexpr (Norm)
          *n2 += amax_bits < 0x7f80u
                     ? sycl::ldexp(36.f * kGroupSize, 2 * scale_exponent)
                     : std::numeric_limits<float>::infinity();
        if constexpr (Out == 1) {
          uint32_t scaled[16];
          CUTE_UNROLL
          for (int i = 0; i < 16; ++i)
            scaled[i] = x[4 * b + i / 4][i % 4];
          out = group_codes_slow(scaled, scale_exponent);
        } else {
          out = group_codes_slow(row + 16 * b, scale_exponent);
        }
      }
      if constexpr (W == 1) {
        half[b & 1] = out;
        if (b & 1) {
          store_prepacked_k8(reinterpret_cast<uint32_t *>(head_bytes),
                             prepacked_k_word(mn, (b >> 1) * 8), half[0],
                             half[1]);
        }
      } else {
        int64_t const offset =
            int64_t(mn) * op_s0 + int64_t(b * kGroupSize) * op_s1;
        if (!Sink::kOn || sink.store)
          *reinterpret_cast<QuantU32x4 *>(head_bytes + offset / 2) = out;
      }
      if constexpr (Sink::kOn)
        sink(b, out, uint8_t(scale_exponent + 127));
    }
  }

  void operator()(sycl::nd_item<3> item) const {
    int const mn = int(item.get_global_id(0)), h = int(item.get_global_id(2));
    if constexpr (FoldQ) {
      if (item.get_global_id(1) & 1) {
        // The work-group is all K: the sub-group reduction is uniform.
        float n2 = 0.f;
        quantize_row<1, 0, true>(mn, h, &n2);
        auto sg = item.get_sub_group();
        int const r0 = mn - int(sg.get_local_id()[0]);
        n2 = sycl::reduce_over_group(sg, n2, sycl::maximum<float>());
        if (sg.get_local_id()[0] == 0 && r0 < dim0[1])
          fold.k_n2[int64_t(h) * (dim0[1] / 16) + r0 / 16] = n2;
        return;
      }
    }
    if (item.get_global_id(1) & 1) {
      quantize_row<1>(mn, h);
    } else if constexpr (FoldQ) {
      float n2 = 0.f;
      quantize_row<0, 1, true>(mn, h, &n2);
      auto sg = item.get_sub_group();
      int const r0 = mn - int(sg.get_local_id()[0]);
      n2 = sycl::reduce_over_group(sg, n2, sycl::maximum<float>());
      if (sg.get_local_id()[0] == 0 && r0 < dim0[0])
        fold.q_n2[int64_t(h) * (dim0[0] / 16) + r0 / 16] = n2;
    } else {
      quantize_row<0>(mn, h);
    }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{syclex::sub_group_size<16>,
                              DEEPSYMM_GRF_PROP(128)};
  }
};

// Q and K of one head set in one launch. q_mult != 0: FoldQ (Q times q_mult,
// see fold_multiplier). Q / K
// layouts: padded (rows, 128) per head, element strides q_head_stride /
// k_head_stride; `q_scale_*` the Q scale strides in bytes. The caller
// zero-initialises nothing: pad rows are written.
template <class DstElement, class ElementScale>
void quantize_qk_rows(sycl::queue &queue, DstElement *dst_q,
                      bfloat16_t const *src_q, ElementScale *scale_q,
                      DstElement *dst_k, bfloat16_t const *src_k,
                      ElementScale *scale_k, int q_rows, int kv_rows, int heads,
                      int64_t q_head_stride, int64_t k_head_stride,
                      int64_t q_scale_row_stride, int64_t q_scale_group_stride,
                      int64_t q_scale_head_stride, int64_t k_scale_head_stride,
                      SourceStrides src_q_strides, SourceStrides src_k_strides,
                      int q_seq_len, int kv_seq_len, float q_mult = 0.f,
                      float *k_n2 = nullptr, float *q_n2 = nullptr) {
  auto launch = [&](auto fold_q) {
    constexpr bool kFoldQ = decltype(fold_q)::value;
    using Functor = QuantizeQkRowsFunctor<DstElement, ElementScale, kFoldQ>;
    using Fold = decltype(Functor::fold);
    Fold fold{};
    if constexpr (kFoldQ)
      fold = Fold{q_mult, k_n2, q_n2};
    Functor const functor{{dst_q, dst_k},
                          {src_q, src_k},
                          {scale_q, scale_k},
                          {q_rows, kv_rows},
                          kHeadDim,
                          1,
                          {q_head_stride, k_head_stride},
                          q_scale_row_stride,
                          q_scale_group_stride,
                          {q_scale_head_stride, k_scale_head_stride},
                          {src_q_strides, src_k_strides},
                          {q_seq_len, kv_seq_len},
                          fold};
    size_t const rows = size_t(std::max(q_rows, kv_rows));
    nd_launch<QuantizeQkRowsKernel<Functor>>(
        queue, sycl::range<3>((rows + 31) / 32 * 32, 2, size_t(heads)),
        sycl::range<3>(32, 1, 1), functor);
  };
  // The ring never folds Q, so only
  // the unfolded quantizer is instantiated.
  (void)q_mult;
  (void)k_n2;
  (void)q_n2;
  launch(std::false_type{});
}

// ---------------------------------------------------------------------------
// V: BF16 -> V^T panels (see the file comment) + UE8M0 group scales along the
// SEQUENCE axis. One work-group quantizes a 128 (dim) x 64 (key) tile: the tile
// goes through SLM in P^T slot order, scales are computed per (dim, 32 keys),
// and each work-item writes one 16 B chunk of the 4 KB panel. Pad-tail keys
// read as +0.0 bits.
// ---------------------------------------------------------------------------
template <class DstElement, class ElementScale> struct QuantizeVtFunctor {
  DstElement *dst_buffer;
  bfloat16_t const *src_buffer;
  ElementScale *scale_buffer;
  SourceStrides src;    // caller pitches in (dim, seq, head) mode order
  int64_t op_s1, op_s2; // destination strides in elements (key, head)
  int64_t sc_s2;        // scale head stride
  int src_seq_len;
  int k_tiles, dim_h;

  static constexpr int kTileN = 128;
  static constexpr int kTileK = 64;
  static constexpr int kWorkgroupSize = 256;
  // SLM strides padded away from kTileN so the payload pass's lanes (two rows
  // apart per instruction) hit distinct banks; the tile contents are those of
  // the unpadded layout. A row of kTileStride elements is a whole number of
  // 16 B vectors, so the tile fill stores each vector with one aligned store.
  static constexpr int kTileStride = kTileN + 8;
  static constexpr int kScaleStride = kTileN + 4;
  static constexpr int kTileElements = kTileN * kTileK;
  static constexpr int kTileStorage = kTileStride * kTileK;
  static constexpr int kScalesPerTile = kTileN * (kTileK / kGroupSize);
  static constexpr int kScaleStorage = kScaleStride * (kTileK / kGroupSize);
  static_assert(kTileElements / 2 / kWorkgroupSize == 16);
  static_assert((kTileStride * sizeof(uint16_t)) % 16 == 0);

  int64_t src_offset(int d, int k, int h) const {
    return int64_t(d) * src.s0 + int64_t(k) * src.s1 + int64_t(h) * src.s2;
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<16>, DEEPSYMM_GRF_PROP(128),
        syclex::work_group_scratch_size(kTileStorage * sizeof(uint16_t) +
                                        kScaleStorage * sizeof(uint8_t))};
  }

  // Tiles per work-group: each work-group walks tiles group, group + groups,
  // ... and loads the next tile into registers before the SLM phases of the
  // current one. The barriers fence local memory only.
  static constexpr int kTilesPerGroup = 4;
  static constexpr int kVecsPerItem = kTileElements / (kWorkgroupSize * 8);

  // 8 consecutive head_dim elements per lane (one 16 B load, one 16 B SLM
  // store); the pad guard is whole-vector.
  struct alignas(16) TileVec {
    uint16_t v[8];
  };

  // Heads fastest: concurrent work-groups read neighbouring heads of the same
  // sequence rows.
  void load_tile(int local_id, size_t tile,
                 TileVec (&vals)[kVecsPerItem]) const {
    int const h = int(tile % dim_h);
    int const k_tile = int(tile / dim_h);
    CUTE_UNROLL
    for (int i = 0; i < kVecsPerItem; ++i) {
      int const vec = local_id + i * kWorkgroupSize; // 8-element group id
      int const n0 = (vec * 8) % kTileN;
      int const seq = (vec * 8) / kTileN + k_tile * kTileK;
      vals[i] = TileVec{};
      if (seq < src_seq_len) {
        vals[i] = *reinterpret_cast<TileVec const *>(src_buffer +
                                                     src_offset(n0, seq, h));
      }
    }
  }

  void operator()(sycl::nd_item<1> item) const {
    uint16_t *tile_storage = scratch_ptr<uint16_t>();
    uint8_t *scale_storage =
        reinterpret_cast<uint8_t *>(tile_storage + kTileStorage);
    int const local_id = int(item.get_local_linear_id());
    size_t const tiles = size_t(dim_h) * k_tiles;
    size_t const groups = item.get_group_range(0);
    TileVec vals[kVecsPerItem];
    size_t tile = item.get_group_linear_id();
    load_tile(local_id, tile, vals);
    for (; tile < tiles; tile += groups) {
      (*this)(item, tile_storage, scale_storage, tile, vals);
      item.barrier(sycl::access::fence_space::local_space); // the next tile
                                                            // overwrites the
                                                            // SLM tile
    }
  }

  void operator()(sycl::nd_item<1> item, uint16_t *tile_storage,
                  uint8_t *scale_storage, size_t tile,
                  TileVec (&vals)[kVecsPerItem]) const {
    int const local_id = int(item.get_local_linear_id());
    int const h = int(tile % dim_h);
    int const k_tile = int(tile / dim_h);

    // Set when a group of this work-item is outside the fast E2M1 domain.
    bool slow = false;
    CUTE_UNROLL
    for (int i = 0; i < kVecsPerItem; ++i) {
      int const vec = local_id + i * kWorkgroupSize;
      int const n0 = (vec * 8) % kTileN;
      int const k = (vec * 8) / kTileN;
      *reinterpret_cast<TileVec *>(tile_storage + n0 +
                                   tqk_v_slot(k) * kTileStride) = vals[i];
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tile + item.get_group_range(0) < size_t(dim_h) * k_tiles) {
      load_tile(local_id, tile + item.get_group_range(0), vals);
    }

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
      int const scale_exponent = scale_exponent_from_amax(amax_bits);
      uint8_t const scale_bits = uint8_t(scale_exponent + 127);
      scale_storage[n + block_in_tile * kScaleStride] = scale_bits;
      if (!e2m1_fast_domain(amax_bits, scale_exponent)) {
        slow = true;
      }
      // A-scale: per panel 256 B, row n / 32 = [slot group 0 of dims 32 (n /
      // 32).. | slot group 1].
      int64_t const scale_offset = int64_t(k_tile) * 256 + (n >> 5) * 64 +
                                   block_in_tile * 32 + (n & 31) +
                                   int64_t(h) * sc_s2;
      scale_buffer[scale_offset] = ElementScale::bitcast(scale_bits);
    }
    item.barrier(sycl::access::fence_space::local_space);

    // V^T panel (dim-major 32 B image rows, slot 2c low nibble, 2c + 1 high)
    // stored in VNNI order (vnni_panel_byte): work-item = stored row R, columns
    // 16c..16c+15 = image bytes j + 4i (j = R % 4, i = 0..7) of dims 2dp, 2dp +
    // 1, one 16 B store.
    int const chunk = local_id;
    int const R = chunk >> 2, j = R & 3;
    int const dp = 32 * (R >> 5) + 4 * ((R & 31) >> 2) + (chunk & 3);
    uint32_t rows[16];
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) {
      rows[i] = *reinterpret_cast<uint32_t const *>(
          tile_storage + 2 * dp +
          (2 * j + 8 * (i >> 1) + (i & 1)) * kTileStride);
    }
    uint8_t *const panel =
        reinterpret_cast<uint8_t *>(dst_buffer) +
        (int64_t(k_tile) * kTileK * op_s1 + int64_t(h) * op_s2) / 2;
    // Collective over the work-group: every work-item reaches it.
    bool const fast = !sycl::any_of_group(item.get_group(), slow);
    struct alignas(16) RowChunk {
      uint8_t v[16];
    };
    RowChunk out{};
    CUTE_UNROLL
    for (int dn = 0; dn < 2; ++dn) {
      int const shift = 16 * dn;
      CUTE_UNROLL
      for (int i = 0; i < 8; ++i) {
        int const se =
            int(scale_storage[2 * dp + dn + (i >> 2) * kScaleStride]) - 127;
        out.v[8 * dn + i] = fast ? quantize_bf16_pair_e2m1_fast(
                                       ((rows[2 * i] >> shift) & 0xffffu) |
                                           ((rows[2 * i + 1] >> shift) << 16),
                                       se)
                                 : mxquant::quantize_bf16_pair_e2m1_rne(
                                       uint16_t(rows[2 * i] >> shift),
                                       uint16_t(rows[2 * i + 1] >> shift), se);
      }
    }
    *reinterpret_cast<RowChunk *>(panel + 16 * chunk) = out;
  }
};

// V of `heads` heads, padded to `padded_kv` keys: payload strides in elements
// (key pitch 128 -> op_s1 = kHeadDim).
template <class DstElement, class ElementScale>
void quantize_vt(sycl::queue &queue, DstElement *dst_buffer,
                 bfloat16_t const *src_buffer, ElementScale *scale_buffer,
                 SourceStrides src, int src_seq_len, int padded_kv, int heads,
                 int64_t head_stride, int64_t scale_head_stride) {
  using Functor = QuantizeVtFunctor<DstElement, ElementScale>;
  int const k_tiles = padded_kv / Functor::kTileK;
  size_t const workgroups =
      (size_t(heads) * k_tiles + Functor::kTilesPerGroup - 1) /
      Functor::kTilesPerGroup;
  nd_launch<QuantizeVtKernel<DstElement, ElementScale>>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(workgroups * Functor::kWorkgroupSize),
                        sycl::range<1>(Functor::kWorkgroupSize)),
      Functor{dst_buffer, src_buffer, scale_buffer, src, int64_t(kHeadDim),
              head_stride, scale_head_stride, src_seq_len, k_tiles, heads});
}

} // namespace deep_symm::ring_attn::tqk
