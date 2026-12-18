/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once
// Vendored VERBATIM from cutlass-mxfp4 example 64 (Try77 pure-MXFP4 campaign, results/try77_native_denominator_20260924). Only edits:
//   * include swap xe_common_blockscaled_mxfp -> xe_mma_blockscaled_scale_traits
//   * Xe2D copy-payload API converted to the internal-sycl-tla submodule form
//     (same recipe v3_hybrid used; see docs/sageattn_v3.md Prerequisites)
#include <array>
#include <type_traits>

#ifndef DEEPSYMM_SAGE_V3_PURE_LAZY_TAU
#define DEEPSYMM_SAGE_V3_PURE_LAZY_TAU 8
#endif
#ifndef DEEPSYMM_SAGE_V3_PURE_PREFETCH_SCALEV
#define DEEPSYMM_SAGE_V3_PURE_PREFETCH_SCALEV 0
#endif

// ---------------------------------------------------------------------------
// Softmax cost-attribution probes.
//
// The original fake-softmax control removed two independent costs at once:
// the 64 probability `math.exp` instructions and the Online-P history
// rescale / historical-output rebase. The macros below split that control so
// each half of the roughly 30 ms gap can be attributed separately.
//
//   SAGE_V3_PROBE_FAKE_EXP     replace probability exp2 with a bounded,
//                              score-dependent linear surrogate (invalid)
//   SAGE_V3_PROBE_NO_HISTORY   force history rescale to one and disable the
//                              historical output rebase (invalid)
//
// SAGE_V3_FAKE_SOFTMAX_DPAS_PROBE remains the combined control.
//
// SAGE_V3_ONLINE_P_HYBRID_EXP_SPLIT routes the first
// SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_STRIPES of the four score stripes through
// the extended-math unit and the rest through the ALU polynomial, to test
// whether the two pipelines overlap. Four stripes means the fraction sent to
// the ALU is (4 - stripes) / 4.
// ---------------------------------------------------------------------------
#if defined(SAGE_V3_ONLINE_P_HYBRID_EXP_SPLIT) && \
    !defined(SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_STRIPES)
#define SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_STRIPES 2
#endif

// The split predicate. Stripe granularity only reaches quarters, which is too
// coarse to locate the balance point, so SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS
// selects M of the 32 two-element units instead. The Bresenham-style test
// distributes the extended-math units evenly through the unrolled body rather
// than clustering them, so both pipes stay fed throughout.
#if defined(SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS)
#define SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_PREDICATE \
  ((((pair * 4 + stripe) * SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS) % 32) < \
   SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS)
#else
#define SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_PREDICATE \
  (stripe < SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_STRIPES)
#endif
#if defined(SAGE_V3_FAKE_SOFTMAX_DPAS_PROBE)
#define SAGE_V3_PROBE_FAKE_EXP 1
#define SAGE_V3_PROBE_NO_HISTORY 1
#endif
#if defined(SAGE_V3_PROBE_FAKE_EXP_ONLY)
#define SAGE_V3_PROBE_FAKE_EXP 1
#endif
#if defined(SAGE_V3_PROBE_NO_HISTORY_ONLY)
#define SAGE_V3_PROBE_NO_HISTORY 1
#endif

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "flash_attention_v2/utils/mha_varlen.hpp"
#include "online_p_direct_ue8m0_scale.hpp"
#include "sage_v3_online_p_region_reduce.hpp"
#include "sage_v3_online_p_p_reorder.hpp"
#include "sage_v3_online_p_packed_v_bdpas.hpp"
#include "sage_v3_online_p_fused_pv_asm.hpp"
#include "sage_v3_online_p_fused_qk_asm.hpp"
#include "../common/schraudolph_exp2.hpp"

namespace sage_v3_online_p {

template <int Stages> class XeDefault {};   // Default FMHA mainloop, P in registers.

};

namespace sage_v3_online_p::collective {

using namespace cute;

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
uint32_t
subgroup_any_less(float const& lhs, float const& rhs)
{
  uint32_t result;
  asm (
    "{\n"
    ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
    ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
    ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
    ".decl ANY_LESS v_type=P num_elts=16\n"
    "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
    "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
    "}\n"
    : "=rw"(result)
    : "rw"(lhs), "rw"(rhs)
  );
  return result;
}
#else
CUTE_DEVICE
uint32_t
subgroup_any_less(float const&, float const&)
{
  CUTE_INVALID_CONTROL_PATH(
      "subgroup_any_less requires Intel Xe SYCL device target");
}
#endif

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool CachedKV_,
          bool PagedKV_,
          bool AssumeAlignedK_,       // K % 64 == 0 envelope: compile out the
                                      // remainder-panel score mask
          bool BF16Scores_,
          bool FixedMaxPass_,         // BF16 scores: the K loop starts with a
                                      // fixed-max pass (bridge dispatch on
                                      // the KV length)
          bool PairPass_,             // the fixed-max pass runs two panels
                                      // per trip (bridge dispatch on the
                                      // device)
          bool ImageLoads_,           // K and V stored and read as load
                                      // register images (one-call bridge
                                      // path only)
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          class TensorQ_,             // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void>   // Optional TiledCopy for loading V_cache
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool CachedKV_, bool PagedKV_,
          bool AssumeAlignedK_, bool BF16Scores_, bool FixedMaxPass_, bool PairPass_, bool ImageLoads_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_>
struct FMHAFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, CachedKV_, PagedKV_, AssumeAlignedK_, BF16Scores_, FixedMaxPass_, PairPass_,
                       ImageLoads_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                       TensorK_cache_, TensorV_cache_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_,
                       TiledCopyK_cache_, TiledCopyV_cache_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  static_assert((VTiles * decltype(get<1>(TileShapePV{}))::value)
                    % decltype(get<2>(TileShapeQK{}))::value == 0,
                "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile (BLK_QK_D); "
                "check the ShapeQK/ShapePV tile configuration for this head dimension.");
  static constexpr int DTiles = VTiles * decltype(get<1>(TileShapePV{}))::value
                            / decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using ElementQ = typename TensorQ::element_type;
  using ElementV = typename TensorV::element_type;
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));
  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  // ImageLoads: the quantizers store the MXFP4 K and V tiles as the register images of the
  // MMA-derived loads (K: transposed 16 x 16 dwords, V: 4 x (8 x 32) block arrays), so each 1 KB is fetched as one
  // plain 16-row x 64-byte block, which the dataport returns faster (its cost follows the row count).
  // TiledCopyKRef names the K fragment layout. Only DeepSymm's one-call attention stores that layout; prepared
  // (ring / external) operands keep the MMA-derived layout.
  static constexpr bool ImageLoads = ImageLoads_;
  static_assert(!ImageLoads || (FP4Input && BF16Scores_ && FixedMaxPass_ && is_void_v<TiledCopyK_> && is_void_v<TiledCopyV_>));
  using TiledCopyKRef = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyK = conditional_t<ImageLoads,
                                   decltype(make_block_2d_copy_B(XE_LOAD_2D<8, 16, 64, 64>{}, TiledMMAQK{}, TensorK2D{})),
                                   TiledCopyKRef>;
  using TiledCopyV = conditional_t<ImageLoads,
                                   decltype(make_block_2d_copy_B(XE_LOAD_2D<8, 16, 64, 64>{}, TiledMMAPV{}, TensorV2D{})),
                                   conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;

  using TensorScaleQ = TensorScaleQ_;
  using TensorScaleK = TensorScaleK_;
  using TensorScaleV = TensorScaleV_;
  using TensorScaleQ2D = decltype(TensorScaleQ_{}(append<rank_v<TensorScaleQ_>>(make_coord(_,_),0)));
  using TensorScaleK2D = decltype(TensorScaleK_{}(append<rank_v<TensorScaleK_>>(make_coord(_,_),0)));
  using TensorScaleV2D = decltype(TensorScaleV_{}(append<rank_v<TensorScaleV_>>(make_coord(_,_),0)));
  using ElementScaleQ = typename TensorScaleQ::element_type;
  using ElementScaleK = typename TensorScaleK::element_type;
  using ElementScaleV = typename TensorScaleV::element_type;
  using StrideScaleQ = decltype(stride(TensorScaleQ{}));
  using StrideScaleK = decltype(stride(TensorScaleK{}));
  using StrideScaleV = decltype(stride(TensorScaleV{}));
  using TensorK_cache = TensorK_cache_;
  using TensorV_cache = TensorV_cache_;
  using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_,_),0)));
  using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_,_),0)));
  using TiledCopyK_cache = conditional_t<is_void_v<TiledCopyK_cache_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})), TiledCopyK_cache_>;
  using TiledCopyV_cache = conditional_t<is_void_v<TiledCopyV_cache_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})), TiledCopyV_cache_>;

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
                           make_identity_tensor(select<0,1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSPartialRow = decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  template <class TM> struct BF16ScoreTwin;
  template <class Atom, class L, class P>
  struct BF16ScoreTwin<cute::TiledMMA<Atom, L, P>> {
    using type = cute::TiledMMA<
      cute::MMA_Atom<cute::XE_BDPAS_TT<
        8, cutlass::bfloat16_t, cutlass::float_e2m1_t,
        cutlass::float_e2m1_t, cutlass::bfloat16_t>>, L, P>;
  };
  static constexpr bool BF16Scores = BF16Scores_;
  using TiledMMAQKRun = cute::conditional_t<
      BF16Scores, typename BF16ScoreTwin<TiledMMAQK>::type, TiledMMAQK>;
  static constexpr bool PrefetchScaleV =
      !BF16Scores || bool(DEEPSYMM_SAGE_V3_PURE_PREFETCH_SCALEV);
  // FixedMaxPass (BF16 scores, long KV): the non-cache K loop first runs with the running max fixed
  // at the first panel's row max and the raw-score producer (see the K loop). Calls with and without LSE take it.
  // The pass uses the existing loads for prepared operands, so external producers and ring peers
  // do not need to change their K / V layout.
  static constexpr bool FixedMaxPass = FixedMaxPass_;
  static_assert(!FixedMaxPass || (FP4Input && BF16Scores_ && !CachedKV_ && !CausalMask_));
  // PairPass: a trip of the pass handles two panels as one block (pair_pass_trip), with the values of two steps.
  static constexpr bool PairPass = PairPass_;
  static_assert(!PairPass || FixedMaxPass);

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  static constexpr bool CachedKV = CachedKV_;
  static constexpr bool PagedKV = PagedKV_;
  static constexpr bool AssumeAlignedK = AssumeAlignedK_;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static constexpr int ATOM_Q = get<1>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_K = get<2>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_QK_D = get<3>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_Q = get<0>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_K = get<1>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_QK_D = get<2>(typename TiledMMAQK::Shape_MNK{});

  static constexpr int ATOM_P = get<1>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_V = get<2>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_PV_D = get<3>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_P = get<0>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_V = get<1>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_PV_D = get<2>(typename TiledMMAPV::Shape_MNK{});

  static constexpr int SG_Q = ceil_div(BLK_Q, ATOM_Q);
  static constexpr int SG_K = ceil_div(BLK_K, ATOM_K);
  static constexpr int SG_QK_D = ceil_div(BLK_QK_D, ATOM_QK_D);

  static constexpr int SG_P = ceil_div(BLK_P, ATOM_P);
  static constexpr int SG_V = ceil_div(BLK_V, ATOM_V);
  static constexpr int SG_PV_D = ceil_div(BLK_PV_D, ATOM_PV_D);

  static constexpr auto GROUP_K = 32;

  using DefScaleType = cutlass::float_ue8m0_t;
  using ElementScaleP = cute::conditional_t<BlockScale, ElementScaleV, DefScaleType>;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

#if defined(SAGE_V3_ONLINE_P_LAZY_HISTORY_RESCALE)
  CUTE_DEVICE __attribute__((noinline))
  static ElementS lazy_history_exp(ElementS delta) {
    return sycl::native::exp2(delta);
  }
#endif

#if defined(SAGE_V3_TRY61_INLINE_HISTORY_EXP)
  CUTE_DEVICE
  static ElementS inline_history_exp(ElementS delta) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    ElementS result;
    asm volatile ("{\n"
                  ".decl SV3_HEXP_IN v_type=G type=F num_elts=16 alias=<%1,0>\n"
                  ".decl SV3_HEXP_OUT v_type=G type=F num_elts=16 alias=<%0,0>\n"
                  "exp (M1,16) SV3_HEXP_OUT(0,0)<1> SV3_HEXP_IN(0,0)<1;1,0>\n"
                  "}\n"
                  : "=rw"(result) : "rw"(delta));
    return result;
#else
    return sycl::native::exp2(delta);
#endif
  }
#endif

#if defined(SAGE_V3_STAGED_HYBRID)
  CUTE_DEVICE
  static ElementS staged_probability_exp(ElementS x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    ElementS result;
    asm volatile ("{\n"
                  ".decl SV3_PEXP_IN v_type=G type=F num_elts=16 alias=<%1,0>\n"
                  ".decl SV3_PEXP_OUT v_type=G type=F num_elts=16 alias=<%0,0>\n"
                  "exp (M1,16) SV3_PEXP_OUT(0,0)<1> SV3_PEXP_IN(0,0)<1;1,0>\n"
                  "}\n"
                  : "=rw"(result) : "rw"(x));
    return result;
#else
    return sycl::native::exp2(x);
#endif
  }
#endif

  // ------------------------------------------------------------------
  // ALU-only exp2 approximations for the probability producer.
  //
  // Attribution measurement showed the 64 probability `math.exp`
  // instructions account for essentially the whole gap between the
  // retained kernel and the fake-softmax ceiling, while the Online-P
  // history recurrence costs nothing. The probability feeds a
  // 1-bit-mantissa E2M1 payload whose quantization step is roughly 20%,
  // so an exp2 accurate to a few percent is numerically irrelevant on
  // the P path; only the row-denominator sum sees the residual error.
  // ------------------------------------------------------------------

  // Exponent-field injection. Maximum relative error is about 3%.
  // Three ALU operations, no extended-math pipe traffic.
  CUTE_DEVICE
  static float fast_exp2_schraudolph(float x) {
    // Clamping keeps the injected biased exponent positive, so the
    // float-to-int truncation the constant assumes is always valid and
    // masked (very negative) scores flush smoothly toward zero.
    float const clamped = sycl::max(x, -126.0f);
    int const bits = int(sycl::fma(clamped, 8388608.0f, 1064866805.0f));
    return sycl::bit_cast<float>(bits);
  }

  // Saturating float-to-unsigned convert. Xe clamps out-of-range sources to
  // the destination type, so a negative Schraudolph argument becomes zero --
  // the correct exp2 underflow -- in the same instruction as the convert,
  // rather than needing a separate clamp.
  CUTE_DEVICE
  static float schraudolph_saturating_bits(float x) {
    return deep_symm::exp2_detail::schraudolph_saturating_bits(x);
  }

  // Branchless history-rescale approximation.  Unlike the minimax probability
  // bias, this exponent-field bias is exact at x=0, so blocks which keep the
  // running maximum do not repeatedly attenuate the accumulated output.
  CUTE_DEVICE
  static float history_schraudolph_exact_zero(float x) {
    return deep_symm::exp2_detail::schraudolph_exp2_exact_zero(x);
  }

  // Exponent split plus a degree-two minimax mantissa polynomial.  // Relative error stays below 2e-3 for about six ALU operations.
  CUTE_DEVICE
  static float fast_exp2_poly2(float x) {
    float const clamped = sycl::max(x, -126.0f);
    float const whole = sycl::floor(clamped);
    float const frac = clamped - whole;
    float const mantissa =
        sycl::fma(frac, sycl::fma(frac, 0.3371894346f, 0.6576388422f),
                  1.0017247f);
    int const bits = sycl::bit_cast<int>(mantissa) + (int(whole) << 23);
    return sycl::bit_cast<float>(bits);
  }

  CUTE_DEVICE
  static ElementS probability_exp2(ElementS x) {
#if defined(SAGE_V3_ONLINE_P_FAST_EXP_SCHRAUDOLPH)
    return fast_exp2_schraudolph(x);
#elif defined(SAGE_V3_ONLINE_P_FAST_EXP_POLY2)
    return fast_exp2_poly2(x);
#elif defined(SAGE_V3_ONLINE_P_HALF_EXP)
    return ElementS(sycl::native::exp2(sycl::half(x)));
#else
    return sycl::native::exp2(x);
#endif
  }

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_DEVICE
  int get_physical_k_tile(int K, int l_coord, int seq_len_kv_cache) {
    int next_page_logical_idx = K * get<1>(TileShapeQK{}) / params.page_size;
    // get<1>(TileShapeQK{}) usually smaller than page_size.
    // assuming page_size is multiple of get<1>(TileShapeQK{})
    int tiles_per_page = params.page_size / get<1>(TileShapeQK{});
    int batch_offset = params.num_pages_per_seq ? params.num_pages_per_seq[l_coord] : l_coord * (seq_len_kv_cache / params.page_size);

    return params.ptr_page_table[
          batch_offset +
          next_page_logical_idx] * tiles_per_page +
          K % tiles_per_page;
  }

  template <typename QVCoord>
  CUTLASS_DEVICE
  void
  operator()(TensorQ2D const& Q_2D,     // (q,d)
             TensorK2D const& K_2D,     // (k,d)
             TensorV2D const& V_2D,     // (d,k)
             FragA          & tArA,     // Output accumulator (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPartialRow & tA_sum,   // Softmax row-wise sum accumulator
             QVCoord          blk_qv,   // WG tile indices: (Q,V)
             int              blk_k0,   // K block range: [K0,K1)
             int              blk_k1,
             int              total_blk, // Total # of K blocks
             int              thr_id,
             int              seq_len,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
             TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
             TensorV_cache2D const& V_cache_2D = TensorV_cache2D{},
             float            scale_k = 1.0f,
             float            scale_v = 1.0f,
             float            scale_q = 1.0f,
             TensorScaleQ2D    const& scaleQ = TensorScaleQ2D{},
             TensorScaleK2D    const& scaleK = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV = TensorScaleV2D{}) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    Tensor cQ = make_identity_tensor(Q_2D.shape());             // (q,d)
    Tensor cK = make_identity_tensor(K_2D.shape());             // (k,d)
    Tensor cV = make_identity_tensor(V_2D.shape());             // (v,k)
    Tensor cK_cache = make_identity_tensor(K_cache_2D.shape()); // (k,d)
    Tensor cV_cache = make_identity_tensor(V_cache_2D.shape()); // (v,k)
    Tensor cP = make_identity_tensor(take<0,2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ       = local_tile(cQ, TileShapeQK{}, append(blk_qv,_),             Step<_1,X,_1>{});   // (q,d,D)
    Tensor gK       = local_tile(cK, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                                  // (k,d,K)
    Tensor gK_cache       = local_tile(cK_cache, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV_cache       = local_tile(cV_cache, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    /* Create global -> register copies */
    TiledCopyQ copy_q{Q_2D};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};
    TiledCopyK_cache copy_k_cache{K_cache_2D};
    TiledCopyV_cache copy_v_cache{V_cache_2D};

    /* Create MMAs */
    TiledMMAQKRun mma_qk{};
    TiledMMAPV mma_pv{};

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_copy_k_cache = copy_k_cache.get_slice(thr_id);
    auto thr_copy_v_cache = copy_v_cache.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);                // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);                // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);          // (atom_val,v',k',VV,K)
    auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
    auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));
    std::array<decltype(tSrQ), DTiles> tSrQ_arr;

    auto tKrK = [&] {
      if constexpr (ImageLoads) {
        return TiledCopyKRef{K_2D}.get_slice(thr_id).partition_sg_fragment_D(gK(_,_,0,0));
      } else {
        return thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
      }
    }();
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));
#if defined(SAGE_V3_PREPACKED_K)
    auto tMmaK = make_tensor(tKrK.data(), make_layout(tSrK.shape()));
#else
    auto& tMmaK = tSrK;
#endif

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    // Let QK write directly into the eight atom destinations read by vISA;
    // avoid assembling a new aggregate vector for each probability step.
    cute::intel::vector_t<uint16_t, 64> tSrS_bits;
    auto tSrS_bf = make_subgroup_tensor(
        make_tensor(make_rmem_ptr(reinterpret_cast<cutlass::bfloat16_t*>(&tSrS_bits)), tSrS.layout()),
        tSrS.tv_layout());
    auto& score_fragment = [&]() -> auto& {
      if constexpr (BF16Scores) return tSrS_bf; else return tSrS;
    }();
    // QK-ahead: each K step consumes the scores of panel k (computed during step k-1) and issues
    // the QK of panel k+1 into the other buffer right after its own PV, so the producer never waits on fresh
    // BDPAS results and the K / V loads of a step get the whole producer to land. Non-cache, non-causal
    // BF16-score steps only; the other paths keep one buffer.
    static constexpr bool QKAhead = BF16Scores && !CachedKV && !CausalMask;
    cute::intel::vector_t<uint16_t, 64> tSrS_bits_b;
    auto tSrS_bf_b = make_subgroup_tensor(
        make_tensor(make_rmem_ptr(reinterpret_cast<cutlass::bfloat16_t*>(&tSrS_bits_b)), tSrS.layout()),
        tSrS.tv_layout());
#if defined(SAGE_V3_QK_AHEAD_FULL)
    auto tSrS_next = thr_mma_qk.partition_sg_fragment_C(cP);
#elif defined(SAGE_V3_QK_AHEAD_PARTIAL)
    auto tSrS_ahead = make_fragment_like(tSrS(_, Int<0>{}, _));
#endif
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
    auto tArP_next = thr_mma_pv.partition_sg_fragment_A(cP);
#endif

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));
#if defined(SAGE_V3_PREPACKED_V)
#if defined(SAGE_V3_PACKED_V_ASM_MATERIALIZE)
    auto tMmaV = make_tensor(tArV.data(), make_layout(tArV.shape()));
#else
    auto tMmaV = make_tensor(tVrV.data(), make_layout(tArV.shape()));
#endif
#else
    auto& tMmaV = tArV;
#endif
    // P and V of the second panel of a paired fixed-max trip.
    auto tArP2 = [&] {
      if constexpr (PairPass) return thr_mma_pv.partition_sg_fragment_A(cP); else return cute::tuple<>{};
    }();
    auto tVrV2 = [&] {
      if constexpr (PairPass) return thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0)); else return cute::tuple<>{};
    }();
    auto tMmaV2 = [&] {
      if constexpr (PairPass) return make_tensor(tVrV2.data(), make_layout(tArV.shape())); else return cute::tuple<>{};
    }();

    /* Create TiledCopy objects for prefetches */
    auto prefetch_k = make_block_2d_prefetch<SGPerWG{}>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<SGPerWG{}>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);
    const auto subgroup_id = thr_id / intel::sg_size;

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_Q = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(
                                                      scaleQ, 0, 0, size<4>(tKgK));
        auto scale_copy_K = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
                                                      scaleK, 0, 0, size<4>(tKgK));
        auto scale_prefetch_Q = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
        auto scale_prefetch_K = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
        auto scale_offsets_qk = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tSrQ.shape()))::value,
                                                      decltype(size<1>(tSrK.shape()))::value,
                                                      decltype(size<2>(tSrK.shape()))::value,
                                                      MMA_QK_D, GROUP_K,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_Q))>::BlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_K))>::BlockShape>();
        return cute::make_tuple(scale_copy_Q, scale_copy_K, scale_prefetch_Q, scale_prefetch_K, scale_offsets_qk);
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scale_context_pv = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_P = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(scaleV);
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
#if defined(SAGE_V3_ROUND3_PANEL_N64_SG32_8ROWS)
        using PScaleCopy =
            cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>;
        using PScaleBlockShape = typename PScaleCopy::BlockShape;
        static_assert(SG_P == 8 && SG_PV_D == 64 && MMA_PV_D == 64);
        static_assert(
            decltype(size<0>(PScaleBlockShape{}))::value == 2 &&
                decltype(size<1>(PScaleBlockShape{}))::value == 32,
            "Try 25 P scales require the 2x32 BDPAS scale block");
        static_assert(
            decltype(size<1>(tArP.shape()))::value == 1 &&
                decltype(size<2>(tArP.shape()))::value == 1 &&
                decltype(size<2>(tArV.shape()))::value == 1,
            "Try 25 requires one M8 and one K64 PV atom iteration");
        static_assert(
            (MMA_PV_D / GROUP_K) *
                    decltype(size<1>(PScaleBlockShape{}))::value ==
                64,
            "Try 25's K64 atom must cover exactly two K32 scale groups");
#elif defined(SAGE_V3_ROUND3_PANEL_N128_SG64)
        using PScaleCopy =
            cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>;
        using PScaleBlockShape = typename PScaleCopy::BlockShape;
        static_assert(SG_P == 8 && SG_PV_D == 128 && MMA_PV_D == 64);
        static_assert(
            decltype(size<0>(PScaleBlockShape{}))::value == 4 &&
                decltype(size<1>(PScaleBlockShape{}))::value == 32,
            "Try 19 P scales require the 4x32 BDPAS scale block");
        static_assert(
            decltype(size<1>(tArP.shape()))::value == 1 &&
                decltype(size<2>(tArP.shape()))::value == 2 &&
                decltype(size<2>(tArV.shape()))::value == 2,
            "Try 19 requires one M8 iteration and two K64 iterations");
        static_assert(
            (MMA_PV_D / GROUP_K) *
                    decltype(size<1>(PScaleBlockShape{}))::value ==
                64,
            "Try 19 K64 iterations must advance the P-scale offset by 64");
#endif
        auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tArP.shape()))::value,
                                                      decltype(size<1>(tArV.shape()))::value,
                                                      decltype(size<2>(tArV.shape()))::value,
                                                      MMA_PV_D, GROUP_K,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>::BlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_P, scale_copy_V, scale_prefetch_V, scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    if constexpr (BF16Scores && BlockScale) {
      auto& fragment_scaleP = get<2>(get<0>(scale_context_pv));
      fragment_scaleP(1) = ElementScaleP::bitcast(127);
      fragment_scaleP(3) = ElementScaleP::bitcast(127);
    }

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;

    // Submodule payload advancement is coordinate-form; the hybrid port recorded
    // that the int form steps Y-only in the wrong units (silent long-sequence
    // divergence). K operands walk mode0 = sequence; V walks mode1 = sequence.
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };
#if defined(SAGE_V3_FUSED_PV_ASM)
    // Fused inline-VISA PV: the block-2D V payloads stay in asm-local GRF
    // declarations and are consumed directly by the PV BDPAS operations.
    static_assert(VTiles == 1, "Fused PV assumes the production PV N=128 tile");
    constexpr int VPayloads =
        sage_v3_online_p_mxfp4::payload_count<PreparedV_t>::value;
    static_assert(decltype(tVrV.size())::value * sizeof_bits_v<ElementV> / 8 == 256,
                  "Fused PV expects a 256-byte-per-lane V fragment");
    static_assert(VPayloads == 4, "Fused PV expects four block-2D V payloads");
    intel::uchar64 raw_v[VPayloads];
#endif
#if defined(SAGE_V3_ROUND2_FUSED_QK_ASM)
    static_assert(DTiles == 1, "Fused QK is specialized for D128");
    constexpr int KPayloads =
        sage_v3_online_p_mxfp4::payload_count<PreparedK_t>::value;
    static_assert(KPayloads == 4, "Fused QK expects four K payloads");
    intel::uchar64 raw_k[KPayloads];
#endif

    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      copy(copy_q, tQgQ(_,_,_,d), tQrQ);
      reorder(tQrQ, tSrQ_arr[d]);
    }

#if defined(SAGE_V3_OPT_QK1_CACHE_QSCALE)
    // Q scales are invariant over the K loop.  Materialize the D-tile
    // fragments once after Q is resident, so each QK step only loads K scale.
    // This is intentionally compile-time gated: retaining these fragments can
    // increase the live range and must be evaluated as a separate variant.
    auto cached_scaleQ = [&]() {
      if constexpr (BlockScale) {
        using FragmentScaleQ = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragmentScaleQ, DTiles> fragments;
        const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        copy_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; ++D) {
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), fragments[D]);
        }
        return fragments;
      } else {
        return cute::tuple<>{};
      }
    }();
#endif

    CUTLASS_PRAGMA_UNROLL
    for (int d = 0; d < DTiles; d++) {
      prepared_k[d] = prepare_payloads(copy_k, tKgK(_,_,_,0,d));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,0));
    }

    auto prepared_pk  = prepare_payloads(prefetch_k, pKgK(_,_,_,0));
    auto prepared_pv  = prepare_payloads(prefetch_v, pVgV(_,_,_,0));
    constexpr int kv_stride = get<1>(TileShapeQK{});

    const int k_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
    if (k_start > 0) {
      const int k_start_delta = k_start * kv_stride;
      CUTLASS_PRAGMA_UNROLL
      for (int d = 0; d < DTiles; d++) {
        prepared_k[d] += k_seq_delta(k_start_delta);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prepared_v[VV] += v_seq_delta(k_start_delta);
      }
      prepared_pk += k_seq_delta(k_start_delta);
      prepared_pv += v_seq_delta(k_start_delta);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_k, prepared_pk);
      prepared_pk += k_seq_delta(kv_stride);
    }
#if !defined(SAGE_V3_SKIP_V_PREFETCH)
    CUTLASS_PRAGMA_UNROLL
    for (int K = 0; K < Stages; K++) {
      prefetch(prefetch_v, prepared_pv);
      prepared_pv += v_seq_delta(kv_stride);
    }
#endif

    // Cache K prefetch init, still uses legacy API.
    if constexpr (CachedKV) {
      for (int D = 0; D < size<4>(pKgK_cache); D++) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          if (K < kblocks_cache) {
            if constexpr (PagedKV) {
              int physical_K_tile = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_tile,D));
            } else {
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,K,D));
            }
          }
        }
      }
    }
    if constexpr (BlockScale) {
      const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K)  * SG_Q;
      auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
      auto  prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
      prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
      for (int D = 0; D < DTiles; D++) {
        prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
      }

      for (int K = 0; K < Stages; K++) {
        const int k_coord = K * BLK_K + (subgroup_id % ATOM_K)  * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
    }
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
    using Denom = sage_v3_online_p_mxfp4::OnesDenominator;
    typename Denom::B denominator_ones;
    typename Denom::S denominator_ones_scale;
#if defined(SAGE_V3_DENOMINATOR_HOIST_ONES)
    Denom::initialize_ones(denominator_ones, denominator_ones_scale);
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < sizeof(denominator_ones); ++i) denominator_ones[i] = 0x22;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) denominator_ones_scale[i] = 127;
#endif
    if (blk_k0 != 0) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tA_sum.size(); ++i) tA_sum(i) *= 16.0f;
    }
#endif
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
    static_assert(VTiles == 1 && decltype(tA_sum.size())::value == 16);
    typename Denom::D denominator_acc[2];
#endif
    // Empty accumulators when the K range starts at panel 0; the fixed-max K loop calls this at its (re)start point.
    auto start_accumulators = [&] {
      if (blk_k0 == 0) {
        clear(tArA);
        fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
        clear(tA_sum);
      }
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
      cute::for_each(cute::make_seq<2>{}, [&](auto half) {
        CUTLASS_PRAGMA_UNROLL
        for (int row = 0; row < 8; ++row)
          denominator_acc[decltype(half)::value][row] =
              tA_sum(decltype(half)::value * 8 + row);
      });
#endif
    };
    if constexpr (!(QKAhead && FixedMaxPass)) start_accumulators();
    constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                             / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
#if defined(SAGE_V3_QK_AHEAD_FULL) || defined(SAGE_V3_QK_AHEAD_PARTIAL)
    bool qk_pipeline_ready = false;
#if defined(SAGE_V3_QK_AHEAD_FULL)
    bool qk_pipeline_slot = false;
#endif
#endif
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
    static_assert(!CachedKV && !CausalMask && VTiles == 1,
                  "Cross-panel EXP/PV is specialized for aligned, "
                  "non-causal, non-cache N64 attention");
    bool cross_panel_p_ready = false;
    uint8_t cross_panel_p_scale[2]{};
    uint8_t cross_panel_next_p_scale[2]{};
#endif
    // Q / K scale fragments of the QK BDPAS, kept across calls so a deferred QK (mma_qk_deferred) reads the
    // scales its compute_qk loaded.
    auto qk_scaleQ_frag = [&]() {
      if constexpr (BlockScale) return get<2>(get<0>(scale_context_qk)); else return cute::tuple<>{};
    }();
    auto qk_scaleK_frag = [&]() {
      if constexpr (BlockScale) return get<2>(get<1>(scale_context_qk)); else return cute::tuple<>{};
    }();
    /* QK for one panel: scores = Q K^T (block-scaled), K and its scale demand-loaded here. With defer_mma the
       operands are loaded into tSrK / qk_scaleQ_frag / qk_scaleK_frag and the BDPAS block is left to
      mma_qk_deferred() (QK-ahead). */
    auto qk_panel = [&](auto cached_k, auto& scores, int qk_K, auto m_index,
                        auto advance_payload, auto& copy_k_cur, auto& tKgK_cur, auto defer_mma) {
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool kDefer = decltype(defer_mma)::value;
      constexpr int kMIndex = decltype(m_index)::value;
      constexpr int kScoreRank =
          rank_v<cute::remove_cvref_t<decltype(scores)>>;
      static_assert(kMIndex >= -1 && kMIndex < 2);
      int qk_idx = qk_K;
      if constexpr (is_cache) {
        if constexpr (PagedKV) {
          qk_idx = get_physical_k_tile(qk_K, l_coord, seq_len_kv_cache);
        }
      } else {
        qk_idx = qk_K - kblocks_cache;
      }

      if constexpr (kMIndex < 0) {
        clear(scores);
      } else if constexpr (kScoreRank == 2) {
        clear(scores);
      } else {
        clear(scores(_, Int<kMIndex>{}, _));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (is_cache) {
          copy(copy_k_cur, tKgK_cur(_,_,_,qk_idx,D), tKrK);
        } else {
#if !defined(SAGE_V3_ROUND2_STAGED_K_PAYLOADS) && \
  !defined(SAGE_V3_ROUND2_FUSED_QK_ASM)
          copy(copy_k, prepared_k[D], tKrK);
          if constexpr (decltype(advance_payload)::value) {
            prepared_k[D] += k_seq_delta(kv_stride);
          }
#elif defined(SAGE_V3_ROUND2_STAGED_K_PAYLOADS)
          static_assert(
              std::is_same_v<decltype(advance_payload), std::true_type>,
              "Staged K payloads require the normal advancing path");
          static_assert(
              decltype(tKrK.size())::value * sizeof_bits_v<ElementQ> / 8 ==
                  256,
              "Staged K expects four 64-byte-per-lane payloads");
#endif
        }

#if defined(SAGE_V3_PREPACKED_K)
        static_assert(decltype(tKrK.size())::value ==
                      decltype(tSrK.size())::value);
#elif defined(SAGE_V3_ONLINE_P_K_REORDER_BYPASS_INVALID)
        auto raw_k_load = recast<uint32_t>(tKrK);
        auto raw_k_mma = recast<uint32_t>(tSrK);
        static_assert(decltype(size(raw_k_load))::value ==
                      decltype(size(raw_k_mma))::value);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(raw_k_load); ++i) {
          raw_k_mma(i) = raw_k_load(i);
        }
#else
        reorder(tKrK, tSrK);
#endif

        if constexpr (BlockScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          const int q_coord = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K)  * SG_Q;
          const int k_coord = qk_K * BLK_K + (subgroup_id % ATOM_K)  * SG_K;

          auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
          auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
#if defined(SAGE_V3_OPT_QK1_CACHE_QSCALE)
          auto& fragment_scaleQ = cached_scaleQ[D];
#else
          auto& fragment_scaleQ = qk_scaleQ_frag;
#endif
          auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
          auto  copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
          auto& fragment_scaleK = qk_scaleK_frag;
          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          using scaleQSize = decltype(size(fragment_scaleQ));
          using scaleKSize = decltype(size(fragment_scaleK));

          Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tMmaK.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
          auto zipped_k = make_zip_tensor(tMmaK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

#if !defined(SAGE_V3_OPT_QK1_CACHE_QSCALE)
          copy_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
#endif
          copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};

#if !defined(SAGE_V3_OPT_QK1_CACHE_QSCALE)
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), fragment_scaleQ);
#endif
          copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);

#if defined(SAGE_V3_ROUND2_FUSED_QK_ASM)
          static_assert(is_cache == false);
          static_assert(kMIndex < 0 && kScoreRank != 2);
          static_assert(DTiles == 1);
          sage_v3_online_p_mxfp4::load_fused_k_payload(
              prepared_k[D].payloads[0], raw_k[0]);
          sage_v3_online_p_mxfp4::load_fused_k_payload(
              prepared_k[D].payloads[1], raw_k[1]);
          sage_v3_online_p_mxfp4::gemm_qk_fused_payload<0>(
              zipped_q, tMmaK, raw_k, fragment_scaleK,
              gemm_kn_offsets, gemm_kk_offsets, scores);
          sage_v3_online_p_mxfp4::load_fused_k_payload(
              prepared_k[D].payloads[2], raw_k[2]);
          sage_v3_online_p_mxfp4::gemm_qk_fused_payload<1>(
              zipped_q, tMmaK, raw_k, fragment_scaleK,
              gemm_kn_offsets, gemm_kk_offsets, scores);
          sage_v3_online_p_mxfp4::load_fused_k_payload(
              prepared_k[D].payloads[3], raw_k[3]);
          sage_v3_online_p_mxfp4::gemm_qk_fused_payload<2>(
              zipped_q, tMmaK, raw_k, fragment_scaleK,
              gemm_kn_offsets, gemm_kk_offsets, scores);
          sage_v3_online_p_mxfp4::gemm_qk_fused_payload<3>(
              zipped_q, tMmaK, raw_k, fragment_scaleK,
              gemm_kn_offsets, gemm_kk_offsets, scores);
          if constexpr (decltype(advance_payload)::value) {
            prepared_k[D] += k_seq_delta(kv_stride);
          }
#elif defined(SAGE_V3_ROUND2_STAGED_K_PAYLOADS)
          static_assert(is_cache == false);
          static_assert(kMIndex < 0 && kScoreRank != 2);
          static_assert(DTiles == 1);
          static_assert(
              sizeof(prepared_k[D].payloads) /
                      sizeof(prepared_k[D].payloads[0]) ==
                  4);
          auto const& copy_base = cute::detail::as_xe2d_base(copy_k);
          using CopyBase = cute::remove_cvref_t<decltype(copy_base)>;
          using CopyOp = typename CopyBase::CopyOp;
          auto* packed_k = cute::recast_ptr<uint8_t>(tKrK.data());
          auto load_k_payload = [&](auto payload_c) {
            constexpr int Payload = decltype(payload_c)::value;
            CopyOp::copy(
                prepared_k[D].payloads[Payload],
                packed_k + Payload * 64);
          };

          load_k_payload(Int<0>{});
          load_k_payload(Int<1>{});
          sage_v3_online_p_mxfp4::gemm_qk_n<0>(
              mma_qk, zipped_q, zipped_k, scores);
          load_k_payload(Int<2>{});
          sage_v3_online_p_mxfp4::gemm_qk_n<1>(
              mma_qk, zipped_q, zipped_k, scores);
          load_k_payload(Int<3>{});
          sage_v3_online_p_mxfp4::gemm_qk_n<2>(
              mma_qk, zipped_q, zipped_k, scores);
          sage_v3_online_p_mxfp4::gemm_qk_n<3>(
              mma_qk, zipped_q, zipped_k, scores);
          if constexpr (decltype(advance_payload)::value) {
            prepared_k[D] += k_seq_delta(kv_stride);
          }
#else
          if constexpr (kDefer) {
            static_assert(DTiles == 1 && kMIndex < 0, "deferred QK is specialized for D128");
          } else if constexpr (kMIndex < 0) {
            if (D == 0) {
              cute::gemm(mma_qk.without_acc(), scores,
                         zipped_q, zipped_k, scores);
            } else {
              cute::gemm(mma_qk, zipped_q, zipped_k, scores);
            }
          } else {
            static_assert(DTiles == 1,
                          "Partial QK-ahead is specialized for D128");
            if constexpr (kScoreRank == 2) {
              sage_v3_online_p_mxfp4::gemm_qk_m_to_half<kMIndex>(
                  mma_qk, zipped_q, zipped_k, scores);
            } else {
              sage_v3_online_p_mxfp4::gemm_qk_m<kMIndex>(
                  mma_qk, zipped_q, zipped_k, scores);
            }
          }
#endif
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tSrK, scale_k);
          }
          auto const& tSrQ_d = tSrQ_arr[D];
          if constexpr (kMIndex < 0) {
            if (D == 0) {
              cute::gemm(mma_qk.without_acc(), scores,
                         tSrQ_d(_, _, 0), tSrK(_, _, 0), scores);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 1; k < kAtomsPerD; k++) {
                cute::gemm(
                    mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), scores);
              }
            } else {
              cute::gemm(mma_qk, tSrQ_d, tSrK, scores);
            }
          } else {
            static_assert(BlockScale,
                          "Partial QK-ahead currently requires BlockScale");
          }
        }
      }
    };
    /* The BDPAS block of a deferred qk_panel: operands already in tSrQ_arr[0] / tMmaK / the scale fragments. */
    auto mma_qk_deferred = [&](auto& scores) {
      if constexpr (BlockScale) {
        auto& fragment_scaleQ = qk_scaleQ_frag;
        auto& fragment_scaleK = qk_scaleK_frag;
        auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);
        using scaleQSize = decltype(size(fragment_scaleQ));
        using scaleKSize = decltype(size(fragment_scaleK));
        Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ).data(),
                                         make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
        Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                         make_layout(Shape<_1, decltype(size<1>(tMmaK.shape())), _1>{}, Stride<_1, _0, _0>{}));
        auto zipped_q = make_zip_tensor(tSrQ_arr[0], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
        auto zipped_k = make_zip_tensor(tMmaK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);
        cute::gemm(mma_qk.without_acc(), scores, zipped_q, zipped_k, scores);
      }
    };

    /* Main loop body */
    // fixed_max: the step of the first pass of the QK-ahead loop. The running max is not updated and the BF16
    // producer reads the raw scores (softmax_online_e2m1), so the step has no rarely taken block. That is valid
    // while the scores and the fixed max stay within +-kUncentredGuard log2 units and the accumulators stay
    // finite, which the loop checks afterwards.
    static constexpr int kUncentredGuard = 64;
    float step_seen_raw = 0.f;          // largest raw row max seen by the fixed-max steps
    auto mainloop_body = [&](auto cached_k, int K,
                             auto& copy_k_cur, auto& copy_v_cur,
                             auto& prefetch_v_cur, auto& tKgK_cur,
                             auto& tVgV_cur, auto& pVgV_cur,
                             auto& cur_scores, auto& next_scores, auto has_next, auto fixed_max) {
#if not defined(CUTLASS_TEST_FOR_CRI)
      /* Split barrier to keep threads together */
      barrier_arrive(ScopeWorkgroup);
#endif
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool kQkNext = QKAhead && !is_cache && decltype(has_next)::value;
      constexpr bool kFixedMax = decltype(fixed_max)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
        }
      } else {
        k_idx = K - kblocks_cache;
      }
      // V prefetch for next iteration (non-cache only; cache prefetch lives below).
      if constexpr (!is_cache) {
#if !defined(SAGE_V3_SKIP_V_PREFETCH)
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
#endif
      }
      // This step's QK through the panel helper above (one panel, no deferral).
      auto compute_qk = [&](auto& scores, int qk_K, auto m_index,
                            auto advance_payload) {
        qk_panel(cached_k, scores, qk_K, m_index, advance_payload, copy_k_cur, tKgK_cur, std::false_type{});
      };

#if defined(SAGE_V3_QK_AHEAD_FULL)
      auto& current_scores =
          (!is_cache && qk_pipeline_ready)
              ? (qk_pipeline_slot ? tSrS_next : tSrS)
              : tSrS;
      auto& next_scores = qk_pipeline_slot ? tSrS : tSrS_next;
      if constexpr (is_cache) {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      } else if (!qk_pipeline_ready) {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      }
#elif defined(SAGE_V3_QK_AHEAD_PARTIAL)
      auto& current_scores = tSrS;
      if constexpr (is_cache) {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      } else if (!qk_pipeline_ready) {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      } else {
        cute::copy(tSrS_ahead, current_scores(_, Int<0>{}, _));
        compute_qk(current_scores, K, Int<1>{}, std::true_type{});
      }
#else
      auto& current_scores = cur_scores;
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      if (!cross_panel_p_ready) {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      }
#else
      if constexpr (QKAhead && !is_cache) {
        // cur_scores already holds this panel; load the next panel's K now (latency hidden by the producer)
        // and issue its BDPAS after this panel's PV. The last step (has_next false) has no next panel.
        if constexpr (kQkNext) {
          qk_panel(cached_k, next_scores, K + 1, Int<-1>{}, std::true_type{}, copy_k_cur, tKgK_cur, std::true_type{});
        }
      } else {
        compute_qk(current_scores, K, Int<-1>{}, std::true_type{});
      }
#endif
#endif

      /* K prefetch for next iteration */
      if constexpr (is_cache) {
#if !defined(SAGE_V3_SKIP_V_PREFETCH)
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prefetch(prefetch_v_cache, pVgV_cache(_,_,_,VV,k_idx));
        }
#endif
      } else {
        prefetch(prefetch_k, prepared_pk);
        prepared_pk += k_seq_delta(kv_stride);
      }
      // BF16 scores use the early V-scale demand load below instead.
      if constexpr (BlockScale && PrefetchScaleV) {
#if !defined(SAGE_V3_SKIP_V_PREFETCH)
        auto& tiled_prefetch_scaleV = get<0>(get<2>(scale_context_pv));
        auto  prefetch_iter_scaleV = get<1>(get<2>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, K - kblocks_cache));
        }
#endif
      }
      /* Causal masking - only in non-cache mode */
      if constexpr (!is_cache && CausalMask) {
        if (K == total_blk - 1) {
          // Need to get global col and row indices to mask the elements.
          // Use the logical new-KV tile index (K - kblocks_cache) so that
          // col_idx correctly reflects the position within the new-KV segment
          // even when seq_len_kv_cache is not a multiple of BLK_K (i.e.
          // kblocks_cache * BLK_K > seq_len_kv_cache).
          int new_k_tile = K - kblocks_cache;
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), new_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < current_scores.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            // get<1>(cS_thread(i)) is the new-KV-local column; add seq_len_kv_cache
            // to get the logical full-sequence column coordinate.
            int col_idx = get<1>(cS_thread(i)) + seq_len_kv_cache;
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              current_scores(i) = cute::remove_cvref_t<decltype(current_scores(i))>(ElementS(-INFINITY));
            }
          }
        }
      }
      /* k masking for remainder tiles (cache and new). The Try77 reference
       * example's FragSRow mask block is provably inert on device (a
       * one-element row fragment broadcast across the 64/128-wide QK-C
       * fragment indexes past it and no-ops), so it never validated the
       * remainder path. Replace it with the coordinate predicate the causal
       * block above already uses: identity-partition the panel over the full
       * logical [q,k] grid and set pad columns to -INFINITY. Gated on
       * AssumeAlignedK so the aligned instantiation compiles this branch out
       * and keeps the K-loop instruction multiset byte-identical. */
      if constexpr (!AssumeAlignedK) {
        int seq_len_new = seq_len - seq_len_kv_cache;
        bool check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        bool check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);
        bool has_remainder = is_cache
            ? (check_remainder_k_cache && K == kblocks_cache - 1)
            : (check_remainder_k && K == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len;
          int logical_k_tile = is_cache ? K : (K - kblocks_cache);
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}),
                                 make_coord(get<0>(blk_qv), logical_k_tile));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < current_scores.size(); ++i) {
            if (get<1>(cS_thread(i)) >= seq_bound) {
              current_scores(i) = cute::remove_cvref_t<decltype(current_scores(i))>(ElementS(-INFINITY));
            }
          }
        }
      }

      // Fold Q*K  scale into params.scale
      ElementS qk_scale = params.scale;
      if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      }
      static_assert(VTiles == 1,
                    "Prepacked-V Sage V3 uses the production PV N=128 geometry");
      if constexpr (is_cache) {
        copy(copy_v_cur, tVgV_cur(_,_,_,0,k_idx), tVrV);
      } else {
#if defined(SAGE_V3_FUSED_PV_ASM)
        sage_v3_online_p_mxfp4::load_fused_v_payloads(prepared_v[0], raw_v);
#else
        copy(copy_v, prepared_v[0], tVrV);
#endif
        prepared_v[0] += v_seq_delta(kv_stride);
      }
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK)
      // Overlap the V-scale demand load with probability packing.
      // The fused producer is restricted to this kernel's single-V-tile,
      // non-cached, non-causal, block-scaled D128 configuration.
      if constexpr (!is_cache && !CausalMask && DTiles == 1 &&
                    BlockScale) {
        const int v_coord = get<1>(blk_qv) * VTiles * BLK_V +
                            (subgroup_id % ATOM_V) * SG_V;
        auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
        auto copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
        auto& fragment_scaleV = get<2>(get<1>(scale_context_pv));
        copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
        copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K),
            fragment_scaleV);
      }
#endif
#if defined(SAGE_V3_ONLINE_P_FUSED)
      constexpr int kOnlinePScaleRows = SG_P;
      constexpr int kOnlinePScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
#if defined(SAGE_V3_ROUND3_PANEL_N64_SG32_8ROWS)
      static_assert(kOnlinePScaleGroups == 2 &&
                        kOnlinePScaleRows == 8 &&
                        MMA_PV_D == 64 &&
                        decltype(size<1>(tArP.shape()))::value == 1 &&
                        decltype(size<2>(tArP.shape()))::value == 1 &&
                        decltype(size<2>(tArV.shape()))::value == 1 &&
                        decltype(current_scores.size())::value == 32 &&
                        decltype(tArP.size())::value == 32,
                    "Try 25 requires one M8xK64 PV atom, two K32 scale "
                    "groups, and 32-value QK-C/PV-A fragments");
#elif defined(SAGE_V3_ROUND3_PANEL_N128)
#if defined(SAGE_V3_ROUND3_PANEL_N128_SG64)
      static_assert(kOnlinePScaleGroups == 4 &&
                        kOnlinePScaleRows == 8 &&
                        MMA_PV_D == 64 &&
                        decltype(size<1>(tArP.shape()))::value == 1 &&
                        decltype(size<2>(tArP.shape()))::value == 2 &&
                        decltype(size<2>(tArV.shape()))::value == 2 &&
                        decltype(current_scores.size())::value == 64 &&
                        decltype(tArP.size())::value == 64,
                    "Try 19 requires one M8 iteration, two K64 PV "
                    "iterations, four K32 scale groups, and 64-value "
                    "QK-C/PV-A fragments");
#else
      static_assert(kOnlinePScaleGroups == 4 &&
                        kOnlinePScaleRows == intel::sg_size &&
                        MMA_PV_D == 64 &&
                        decltype(size<2>(tArV.shape()))::value == 2 &&
                        decltype(current_scores.size())::value == 128 &&
                        decltype(tArP.size())::value == 128,
                    "Try 17 requires two K64 PV atom iterations, four K32 "
                    "scale groups, and the 128-value QK-C/PV-A fragments");
#endif
#else
      static_assert(kOnlinePScaleGroups == 2 &&
                        kOnlinePScaleRows == SG_P,
                    "Online-P expects two K=32 E2M1 scale groups");
#endif
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      auto& p_scale = cross_panel_p_scale;
#else
      uint8_t p_scale[kOnlinePScaleGroups]{};
#endif
#else
      float p_scale[kOnlinePScaleGroups]{};
#endif
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      auto [rescale, tS_partial_sum, subgroup_needs_rescale] = [&] {
        if (!cross_panel_p_ready) {
          return softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale,
              [&](auto row_pair) {
                sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                    xe_inline_packed_row_pair_nogate<
                        decltype(row_pair)::value>(current_scores, tArP);
              });
        }
        FragARow identity_rescale;
        FragSPartialRow empty_partial_sum;
        fill(identity_rescale, ElementS(1));
        clear(empty_partial_sum);
        return cute::make_tuple(
            identity_rescale, empty_partial_sum, uint32_t(0));
      }();
#else
      auto [rescale, tS_partial_sum, subgroup_needs_rescale] =
#endif
#else
      auto [rescale, tS_partial_sum] =
#endif
#if !defined(SAGE_V3_CROSS_PANEL_EXP_PV)
#if defined(SAGE_V3_ROUND3_PANEL_N64_SG32_8ROWS)
          softmax_online_e2m1_n64_sg32_8rows(
              current_scores, tA_max, tA_sum, qk_scale, p_scale);
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
          xe_native_packed_8x64(
              sycl::ext::oneapi::this_work_item::get_sub_group(),
              current_scores, tArP);
#elif defined(SAGE_V3_ROUND3_PANEL_N128)
#if defined(SAGE_V3_ROUND3_PANEL_N128_SG64)
          softmax_online_e2m1_n128_sg64(
              current_scores, tA_max, tA_sum, qk_scale, p_scale);
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
          xe_native_packed_8x128(
              sycl::ext::oneapi::this_work_item::get_sub_group(),
              current_scores, tArP);
#else
          softmax_online_e2m1_n128(
              current_scores, tA_max, tA_sum, qk_scale, p_scale);
      // The wide PV-A fragment is physically two contiguous N64 halves.
      // Reuse the proven N64 collective mapping for each half only after all
      // eight local score stripes have been exponentiated and normalized.
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::run(
          sycl::ext::oneapi::this_work_item::get_sub_group(),
          current_scores, tArP);
#endif
#else
#if defined(SAGE_V3_ONLINE_P_PAIR_PACK)
#if defined(SAGE_V3_P_PACK_NATIVE_BRIDGE)
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale,
              [&](auto row_pair) {
                constexpr int kRowPair = decltype(row_pair)::value;
                if constexpr ((kRowPair & 1) == 1) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_native_p_bridge_quarter<kRowPair / 2>(
                          current_scores, tArP);
                }
              });
#elif defined(SAGE_V3_ONLINE_P_FUSED_NORMALIZE_PACK)
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale,
              [&](auto row_pair, float const& row0_scale,
                  float const& row1_scale) {
                sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                    xe_inline_packed_row_pair_scaled_nogate<
                        decltype(row_pair)::value>(
                            current_scores, tArP, row0_scale, row1_scale);
              });
#elif defined(SAGE_V3_ONLINE_P_DIRECT_HALF_EXP)
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale,
              [&](auto row_pair, uint32_t packed) {
                cute::recast_ptr<uint32_t>(tArP.data())[decltype(row_pair)::value] = packed;
              });
#elif defined(SAGE_V3_ONLINE_P_FAKE_PACK_INVALID)
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale, [&](auto row_pair) {
                auto* packed_p = cute::recast_ptr<uint32_t>(tArP.data());
                packed_p[decltype(row_pair)::value] = 0x22222222u;
              });
#else
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale,
              [&](auto row_pair, auto... packed_values) {
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK)
                if constexpr (sizeof...(packed_values) == 1) {
                  using Packed =
                      sage_v3_online_p_mxfp4::PackedE2M1PReorder::Mode02Output;
                  auto* dst = cute::recast_ptr<Packed>(tArP.data());
                  ((dst[decltype(row_pair)::value] = packed_values), ...);
                } else
#endif
                {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair_nogate<
                          decltype(row_pair)::value>(current_scores, tArP);
#if defined(SAGE_V3_QK_AHEAD_FULL) || defined(SAGE_V3_QK_AHEAD_PARTIAL)
                  if constexpr (decltype(row_pair)::value == 3) {
                    if (!is_cache && K + 1 < blk_k1) {
#if defined(SAGE_V3_QK_AHEAD_FULL)
                      compute_qk(
                          next_scores, K + 1, Int<-1>{}, std::true_type{});
#else
                      compute_qk(
                          tSrS_ahead, K + 1, Int<0>{}, std::false_type{});
#endif
                    }
                  }
#endif
                }
              },
              std::bool_constant<kFixedMax>{}, &step_seen_raw);
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (kFixedMax) {
        // Keeps the producer ahead of the PV / QK BDPAS run: without a block boundary here (the fixed-max step has
        // no rescale branch) the vISA scheduler interleaves the two.
        asm volatile("fence_sw\n");
      }
#endif
#endif
#else
          softmax_online_e2m1(
              current_scores, tA_max, tA_sum, qk_scale, p_scale, [](auto) {});
#endif
#endif
#elif defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      // The current panel was produced by the guarded pipeline state above.
#elif defined(SAGE_V3_P_PACK_EXP_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE)
      auto [rescale, tS_partial_sum] = softmax(
          current_scores, tA_max, tA_sum, qk_scale, [&](auto row_pair) {
            sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                xe_inline_packed_row_pair_nogate<
                    decltype(row_pair)::value>(current_scores, tArP);
          });
#elif defined(SAGE_V3_P_PACK_EXP_INTERLEAVE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE)
      auto [rescale, tS_partial_sum] = softmax(
          current_scores, tA_max, tA_sum, qk_scale, [&](auto row_pair) {
            sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                xe_inline_packed_row_pair<decltype(row_pair)::value>(
                    current_scores, tArP,
                    current_scores(2 * decltype(row_pair)::value));
          });
#else
      auto [rescale, tS_partial_sum] =
          softmax(current_scores, tA_max, tA_sum, qk_scale);
#endif
#endif
#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      bool const cross_panel_has_next =
          !is_cache && K + 1 < blk_k1;
      if (cross_panel_has_next) {
        compute_qk(
            current_scores, K + 1, Int<-1>{}, std::true_type{});
      }
      FragARow cross_panel_next_rescale;
      FragSPartialRow cross_panel_next_partial_sum;
      uint32_t cross_panel_next_needs_rescale = 0;
      bool cross_panel_next_ready = false;
#endif
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;
      using ElementP = typename TiledMMAPV::ValTypeA;
#if defined(SAGE_V3_PURE_MXFP4) && !defined(SAGE_V3_PURE_MXFP4_FUSED) && \
    !defined(SAGE_V3_ONLINE_P_FUSED)
#if defined(SAGE_V3_6_SKIP_QUANT_REORDER)
      // perf-only probe: skip P amax quantization and repack (results wrong)
      static_assert(std::is_same_v<ElementP, cutlass::float_e2m1_t>,
                    "SAGE_V3_PURE_MXFP4 requires the E2M1 PV-A element type");
#else
      // MXFP4-PV: amax-quantize P to E2M1 + UE8M0 per (row, K=32 group)
      // before the relayout, exactly as example 52's all-MXFP4 path
      // (mxfp4_sdpa_mainloop.hpp:825-898).
      static_assert(std::is_same_v<ElementP, cutlass::float_e2m1_t>,
                    "SAGE_V3_PURE_MXFP4 requires the E2M1 PV-A element type");
      constexpr int kPScaleRows = SG_P;
      constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
      static_assert(kPScaleGroups == 2 && kPScaleRows == SG_P,
                    "MXFP4-PV expects the 4-slot P-scale fragment geometry "
                    "(2 K=32 groups x 2 SG halves)");
      float p_scale[kPScaleRows * kPScaleGroups]{};
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < current_scores.size(); ++i) {
        auto coord = current_scores.tv_layout()(sg.get_local_id(), i);
        int const row = int(get<0>(coord));
        int const group = int(get<1>(coord)) / int(GROUP_K);
        p_scale[row + group * kPScaleRows] = sycl::fmax(
            p_scale[row + group * kPScaleRows],
            sycl::fabs(static_cast<float>(current_scores(i))));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kPScaleRows * kPScaleGroups; ++i) {
        float const amax = reduce_over_group(sg, p_scale[i], sycl::maximum<float>{});
        // UE8M0 conversion rounds upward, yielding ceil_pow2(amax / max(P)).
        p_scale[i] = amax > 0.0f
            ? static_cast<float>(ElementScaleP(
                amax / float(cutlass::platform::numeric_limits<ElementP>::max())))
            : 1.0f;
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < current_scores.size(); ++i) {
        auto coord = current_scores.tv_layout()(sg.get_local_id(), i);
        int const row = int(get<0>(coord));
        int const group = int(get<1>(coord)) / int(GROUP_K);
        current_scores(i) =
            current_scores(i) / p_scale[row + group * kPScaleRows];
      }
#endif
#endif
      // Use Xe's native collective conversion/relayout in the hot path.
      // It is the validated QK-C to PV-A conversion for this kernel ABI.
#if defined(SAGE_V3_THEORY_FAKE_MXFP4_PACK)
      static_assert(std::is_same_v<ElementP, cutlass::float_e2m1_t>);
      static_assert(decltype(tArP.size())::value * sizeof_bits_v<ElementP> == 256);
      sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::fill(
          *cute::recast_ptr<cute::intel::uchar32>(tArP.data()));
#elif defined(SAGE_V3_PURE_MXFP4)
#if defined(SAGE_V3_P_PACK_EXP_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_INTERLEAVE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE) || \
    defined(SAGE_V3_ONLINE_P_PAIR_PACK)
      // P was packed pair-by-pair as fused softmax produced its FP32 values.
#elif defined(SAGE_V3_P_PACK_SPLIT_M) || defined(SAGE_V3_P_PACK_STAGGER_M) || \
    defined(SAGE_V3_P_PACK_LATE_M) || defined(SAGE_V3_P_PACK_FULL_FIRST_M)
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::xe_inline_packed_half<0>(
          current_scores, tArP, current_scores(0));
#elif defined(SAGE_V3_6_SKIP_REPACK)
      // perf-only probe: quantized P copied lane-locally into PV-A with the
      // real amax scales, but WITHOUT the cross-lane pair-packing repack
      // (PV-A layout is therefore wrong and results are wrong).  Isolates
      // the bridge's cross-lane communication from the scalar conversion.
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < current_scores.size(); ++i)
        tArP(i) = ElementP(current_scores(i));
#elif defined(SAGE_V3_6_SKIP_REORDER)
      // perf-only probe: constant-fill PV-A instead of the pair-packing bridge
      if constexpr (sizeof_bits_v<ElementP> == 4) {
        static_assert(decltype(tArP.size())::value * sizeof_bits_v<ElementP> == 256);
        sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::fill(
            *cute::recast_ptr<cute::intel::uchar32>(tArP.data()));
      } else {
        fill(tArP, ElementP(1.0f));
      }
#elif defined(SAGE_V3_P_PACK_LEGACY)
      // E2M1 BDPAS-A needs the cross-lane pair-packing bridge (52's
      // validated D64 ABI). Keep it as an A/B control for the packed path.
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::run(
          sg, current_scores, tArP);
#else
      // Pack adjacent SIMD lanes directly with two dnscl conversions per
      // row. This emits the PV-A bytes without intermediate subgroup selects.
      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::xe_inline_packed(
          current_scores, tArP);
#endif
#else
      reorder(current_scores, tArP);
#endif

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      // MXFP4 SDPA uses BDPAS for PV as well: P is converted to the MMA
      // E2M1 fragment type after softmax and carries its runtime UE8M0
      // scale; V carries its own UE8M0 scale from global memory.
      // The P-scale fragment is per-block and identical for every VV panel;
      // fill it once here instead of once per VTile iteration.  Must bind a
      // REFERENCE: get<2> returns the fragment by value, and the VV loop's
      // own fetch copies it — filling a discarded copy zeroes the scales.
      if constexpr (BlockScale) {
        auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
        auto& fragment_scaleP = get<2>(get<0>(scale_context_pv));
        using scalePSize = decltype(size(fragment_scaleP));
        // make_scaled_copy() represents P scales as a 32-wide row tile
        // interleaved over SIMD16. N64/Try 17 use rows 0..15; Try 19 uses
        // rows 0..7. Every unused scale column must remain neutral.
        int const lane = sg.get_local_id();
        // One QK N=64 panel feeds two PV K=32 BDPAS blocks. Both must share
        // the QK panel-local max and its UE8M0-compatible scale.
        // They MUST share
        // this QK panel's single row max, m_k. Thus scale slots 0 and 2 both
        // receive 2^ceil(m_k); slots 1 and 3 are SG_P padding. The payloads
        // in both K=32 halves were formed as exp2(logit - m_k + 8), so this
        // shared scale reconstructs one common weight basis, exp2(logit + 8),
        // before cross-QK-block accumulation. Do not independently normalize
        // the two K=32 halves without also changing their payload exponents
        // and denominator factors.
        //
        // The common -64 accumulation bias is already folded into rescale.
        // It keeps multi-panel FP32 numerator/denominator reductions finite
        // and cancels exactly in the final ratio; see
        // docs/handoff_s256_correctness.md.
        //
#if defined(SAGE_V3_PURE_MXFP4) && !defined(SAGE_V3_PURE_MXFP4_FUSED) && \
    !defined(SAGE_V3_ONLINE_P_FUSED)
#if defined(SAGE_V3_6_SKIP_QUANT_REORDER)
        // perf-only probe: neutral P scale
        fill(fragment_scaleP, ElementScaleP(1));
#else
        // MXFP4-PV: 4-slot fragment (2 K=32 groups x 2 SG halves); slots
        // 1/3 are SG_P padding. Each slot carries the amax-derived UE8M0
        // scale of its (row, group) — 52's validated fill.
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < scalePSize::value; ++i) {
          int const row = lane + (i % 2) * intel::sg_size;
          int const group = i / 2;
          fragment_scaleP(i) = ElementScaleP(
              row < kPScaleRows && group < kPScaleGroups
                  ? p_scale[row + group * kPScaleRows]
                  : 1.0f);
        }
#endif
#elif defined(SAGE_V3_ONLINE_P_FUSED)
#if defined(SAGE_V3_ROUND3_PANEL_N64_SG32_8ROWS)
        using PScaleCopy =
            cute::remove_cvref_t<decltype(tiled_copy_scaleP)>;
        using PScaleBlockShape = typename PScaleCopy::BlockShape;
        static_assert(
            scalePSize::value == 2 * kOnlinePScaleGroups &&
                decltype(size<0>(PScaleBlockShape{}))::value == 2 &&
                decltype(size<1>(PScaleBlockShape{}))::value == 32,
            "Try 25 requires four slots in a 2x32 P-scale block");
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < scalePSize::value; ++i) {
          int const row = lane + (i % 2) * intel::sg_size;
          int const group = i / 2;
          fragment_scaleP(i) =
              row < kOnlinePScaleRows
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
                  ? ElementScaleP::bitcast(p_scale[group])
#else
                  ? ElementScaleP(p_scale[group])
#endif
                  : ElementScaleP::bitcast(127);
        }
#elif defined(SAGE_V3_ROUND3_PANEL_N128)
#if defined(SAGE_V3_ROUND3_PANEL_N128_SG64)
        using PScaleCopy =
            cute::remove_cvref_t<decltype(tiled_copy_scaleP)>;
        using PScaleBlockShape = typename PScaleCopy::BlockShape;
        static_assert(
            scalePSize::value == 2 * kOnlinePScaleGroups &&
                decltype(size<0>(PScaleBlockShape{}))::value == 4 &&
                decltype(size<1>(PScaleBlockShape{}))::value == 32,
            "Try 19 requires eight slots in a 4x32 P-scale block");
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < scalePSize::value; ++i) {
          int const row = lane + (i % 2) * intel::sg_size;
          int const group = i / 2;
          fragment_scaleP(i) =
              row < kOnlinePScaleRows
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
                  ? ElementScaleP::bitcast(p_scale[group])
#else
                  ? ElementScaleP(p_scale[group])
#endif
                  : ElementScaleP::bitcast(127);
        }
#else
        static_assert(
            scalePSize::value == 2 * kOnlinePScaleGroups,
            "Try 17 requires one live and one padding P-scale slot per K32 group");
        CUTLASS_PRAGMA_UNROLL
        for (int group = 0; group < kOnlinePScaleGroups; ++group) {
          fragment_scaleP(2 * group) =
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
              ElementScaleP::bitcast(p_scale[group]);
#else
              ElementScaleP(p_scale[group]);
#endif
          fragment_scaleP(2 * group + 1) =
              ElementScaleP::bitcast(127);
        }
#endif
#else
        static_assert(scalePSize::value == 4,
                      "Online-P expects two live and two padding scale slots");
        fragment_scaleP(0) =
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
            ElementScaleP::bitcast(p_scale[0]);
#else
            ElementScaleP(p_scale[0]);
#endif
        if constexpr (!BF16Scores)
          fragment_scaleP(1) = ElementScaleP::bitcast(127);
        fragment_scaleP(2) =
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
            ElementScaleP::bitcast(p_scale[1]);
#else
            ElementScaleP(p_scale[1]);
#endif
        if constexpr (!BF16Scores)
          fragment_scaleP(3) = ElementScaleP::bitcast(127);
#endif
#elif defined(SAGE_V3_6_SKIP_QUANT_REORDER)
        // perf-only probe: neutral P scale in any PV_MXFP4 context
        fill(fragment_scaleP, ElementScaleP(1));
#else
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < scalePSize::value; ++i)
          fragment_scaleP(i) = ElementScaleP((i & 1) ? 1.0f : rescale(lane));
#endif
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
#if defined(SAGE_V3_OPT_PV1_SCALE_EARLY)
        // PV-1: start the V scale block load as soon as the V payload load
        // has been issued, then use the existing reorder and sum update as
        // independent work before the first PV BDPAS consumes either result.
        // Keep this as a compile-time-only experiment so the production path
        // is bit-for-bit unchanged when the macro is not set.
        if constexpr (BlockScale) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
          auto  copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
          auto  fragment_scaleV = get<2>(get<1>(scale_context_pv));
          copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K), fragment_scaleV);

#if defined(SAGE_V3_THEORY_FAKE_MXFP4_PACK)
          static_assert(decltype(tArV.size())::value * sizeof_bits_v<ElementV> == 1024);
          static_assert(decltype(tVrV.size())::value * sizeof_bits_v<ElementV> == 1024);
          auto* fake_v_src = cute::recast_ptr<cute::intel::uchar64>(tVrV.data());
          auto* fake_v = cute::recast_ptr<cute::intel::uchar64>(tArV.data());
          sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[0], fake_v[0]);
          sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[1], fake_v[1]);
#elif defined(SAGE_V3_6_SKIP_VREORDER)
          // perf-only probe: packed constant-fill PV-B instead of the V reorder
          if constexpr (sizeof_bits_v<ElementV> == 4) {
            constexpr int kPackedBytes = decltype(tArV.size())::value / 2;
            auto* packed_v = cute::recast_ptr<uint8_t>(tArV.data());
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kPackedBytes; ++i) {
              packed_v[i] = 0x22;
            }
          } else {
            fill(tArV, ElementV(1.0f));
          }
#else
#if defined(SAGE_V3_PREPACKED_V)
          // V was quantized in compact per-atom BDPAS-B order. The packed
          // trait consumes tMmaV directly from the block-load registers.
#if defined(SAGE_V3_PACKED_V_ASM_MATERIALIZE)
          sage_v3_online_p_mxfp4::PrepackedE2M1VFragment::copy(tVrV, tMmaV);
#endif
#else
          reorder(tVrV, tArV);
#endif
#endif
#if defined(SAGE_V3_PURE_MXFP4) && \
    (!defined(SAGE_V3_PURE_MXFP4_FUSED) || \
     defined(SAGE_V3_ONLINE_P_FUSED) || defined(SAGE_V3_6_FUSED_RESCALE))
          // MXFP4-PV: rescale the O accumulator by the running-max factor.
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
          // perf-only probe: accumulator rescale disabled (results wrong)
#elif defined(SAGE_V3_ROUND2_COMBINED_HISTORY_RARE)
          if (subgroup_needs_rescale != 0u) {
            rescale(0) = sycl::native::exp2(rescale(0));
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--) {
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
            }
            if constexpr (kSumDivVT) {
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < kSumPerVT; ++j) {
                int const i = VV * kSumPerVT + j;
                tA_sum(i) =
                    tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                    tS_partial_sum(i);
              }
            }
          } else if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; ++j) {
              int const i = VV * kSumPerVT + j;
              tA_sum(i) += tS_partial_sum(i);
            }
          }
#elif defined(SAGE_V3_ROUND2_DENOMINATOR_RARE)
          if (subgroup_needs_rescale != 0u) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--) {
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
            }
            if constexpr (kSumDivVT) {
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < kSumPerVT; ++j) {
                int const i = VV * kSumPerVT + j;
                tA_sum(i) =
                    tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                    tS_partial_sum(i);
              }
            }
          } else if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; ++j) {
              int const i = VV * kSumPerVT + j;
              tA_sum(i) += tS_partial_sum(i);
            }
          }
#else
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
          if (subgroup_needs_rescale) {
#endif
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
          cute::for_each(cute::make_seq<2>{}, [&](auto half) {
            Denom::rescale<decltype(half)::value>(
                denominator_acc[decltype(half)::value], rescale(0));
          });
#else
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tA_sum.size(); ++i)
            tA_sum(i) *= group_broadcast(sg, rescale(0), i);
#endif
#endif
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
          }
#endif
#endif
#endif
#if !defined(SAGE_V3_ROUND2_COMBINED_HISTORY_RARE) && \
    !defined(SAGE_V3_ROUND2_DENOMINATOR_RARE) && \
    !defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
#if defined(SAGE_V3_PURE_MXFP4) && \
    (!defined(SAGE_V3_PURE_MXFP4_FUSED) || defined(SAGE_V3_ONLINE_P_FUSED))
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
              tA_sum(i) = tA_sum(i) + tS_partial_sum(i);
#else
              tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                          tS_partial_sum(i)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
                              * ElementS(0.25f)
#endif
                          ;
#endif
#else
              tA_sum(i) = tA_sum(i) + tS_partial_sum(i) * group_broadcast(sg, rescale(0), i);
#endif
            }
          }
#endif

          auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
          // P's scale is computed after softmax; V's scale comes from memory.
          auto  fragment_scaleP = get<2>(get<0>(scale_context_pv));
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);
          using scalePSize = decltype(size(fragment_scaleP));
          using scaleVSize = decltype(size(fragment_scaleV));
          Tensor scaleP_view = make_tensor(recast<intel::vector_t<ElementScaleV, scalePSize::value>>(fragment_scaleP).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));
          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tMmaV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
          static_assert(VTiles == 1 && decltype(tA_sum.size())::value == 16);
          auto& denominator_scale = *cute::recast_ptr<typename Denom::S>(fragment_scaleP.data());
          cute::for_each(cute::make_seq<2>{}, [&](auto half) {
            constexpr int h = decltype(half)::value;
            auto p_atom = cute::recast<typename Denom::A>(tArP(_, h, 0));
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
            auto& d_atom = denominator_acc[h];
#else
            auto& d_atom = cute::recast_ptr<typename Denom::D>(tA_sum.data())[h];
#endif
            Denom::atom<h>(d_atom, p_atom(0), denominator_ones,
                           denominator_scale, denominator_ones_scale);
          });
#endif
#if defined(SAGE_V3_6_SKIP_PVGEMM)
          // perf-only probe: skip the PV BDPAS (results wrong)
#elif defined(SAGE_V3_CROSS_PANEL_EXP_PV)
          if (cross_panel_has_next) {
            auto [next_rescale, next_partial_sum, next_needs_rescale] =
                softmax_online_e2m1(
                    current_scores, tA_max, tA_sum, qk_scale,
                    cross_panel_next_p_scale, [&](auto row_pair) {
                      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                          xe_inline_packed_row_pair_nogate<
                              decltype(row_pair)::value>(
                                  current_scores, tArP_next);
                      sage_v3_online_p_mxfp4::gemm_pv_n<
                          decltype(row_pair)::value>(
                              mma_pv, zipped_p, zipped_v,
                              tArA(_,_,_,VV));
                    });
            cute::copy(next_rescale, cross_panel_next_rescale);
            cute::copy(next_partial_sum, cross_panel_next_partial_sum);
            cross_panel_next_needs_rescale = next_needs_rescale;
            cross_panel_next_ready = true;
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_SPLIT_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_split_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV), [&] {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_half<1>(
                          current_scores, tArP, tArA(0, 0, 0, VV));
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_STAGGER_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_stagger_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto pair, auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair<4 + decltype(pair)::value>(
                          current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_LATE_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_late_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto pair, auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair<4 + decltype(pair)::value>(
                          current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_FULL_FIRST_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_full_first_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_half<1>(current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_FUSED_PV_ASM)
          sage_v3_online_p_mxfp4::gemm_pv_fused<VPayloads>(
              zipped_p, raw_v, tMmaV, scaleV_view,
              gemm_v_offsets, gemm_vk_offsets, tArA(_,_,_,VV));
#else
          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
#endif
#if defined(SAGE_V3_PROBE_EXTRA_PV_DPAS)
          // Perf-only probe (results wrong): issue N additional PV BDPAS into
          // the live accumulator. The accumulator is consumed by the epilogue,
          // so these cannot be eliminated. The marginal ms per BDPAS measures
          // how much spare systolic/issue capacity the loop actually has.
          CUTLASS_PRAGMA_UNROLL
          for (int probe_xd = 0; probe_xd < (SAGE_V3_PROBE_EXTRA_PV_DPAS);
               ++probe_xd) {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#endif
        } else {
#if defined(SAGE_V3_THEORY_FAKE_MXFP4_PACK)
          static_assert(decltype(tArV.size())::value * sizeof_bits_v<ElementV> == 1024);
          static_assert(decltype(tVrV.size())::value * sizeof_bits_v<ElementV> == 1024);
          auto* fake_v_src = cute::recast_ptr<cute::intel::uchar64>(tVrV.data());
          auto* fake_v = cute::recast_ptr<cute::intel::uchar64>(tArV.data());
          sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[0], fake_v[0]);
          sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[1], fake_v[1]);
#elif defined(SAGE_V3_6_SKIP_VREORDER)
          if constexpr (sizeof_bits_v<ElementV> == 4) {
            constexpr int kPackedBytes = decltype(tArV.size())::value / 2;
            auto* packed_v = cute::recast_ptr<uint8_t>(tArV.data());
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kPackedBytes; ++i) {
              packed_v[i] = 0x22;
            }
          } else {
            fill(tArV, ElementV(1.0f));
          }
#else
#if defined(SAGE_V3_PREPACKED_V)
          // V was quantized in compact per-atom BDPAS-B order.
#if defined(SAGE_V3_PACKED_V_ASM_MATERIALIZE)
          sage_v3_online_p_mxfp4::PrepackedE2M1VFragment::copy(tVrV, tMmaV);
#endif
#else
          reorder(tVrV, tArV);
#endif
#endif
#if defined(SAGE_V3_PURE_MXFP4) && (!defined(SAGE_V3_PURE_MXFP4_FUSED) || defined(SAGE_V3_ONLINE_P_FUSED) || defined(SAGE_V3_6_FUSED_RESCALE))
          // MXFP4-PV: rescale the O accumulator by the running-max factor.
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
          // perf-only probe: accumulator rescale disabled (results wrong)
#else
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
          if (subgroup_needs_rescale != 0u) {
#endif
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
          }
#endif
#endif
#endif
          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
#if defined(SAGE_V3_PURE_MXFP4) && (!defined(SAGE_V3_PURE_MXFP4_FUSED) || defined(SAGE_V3_ONLINE_P_FUSED))
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
              tA_sum(i) = tA_sum(i) + tS_partial_sum(i);
#else
              tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                          tS_partial_sum(i)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
                              * ElementS(0.25f)
#endif
                          ;
#endif
#else
              tA_sum(i) = tA_sum(i) + tS_partial_sum(i) * group_broadcast(sg, rescale(0), i);
#endif
            }
          }
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }
#else
#if defined(SAGE_V3_THEORY_FAKE_MXFP4_PACK)
        static_assert(decltype(tArV.size())::value * sizeof_bits_v<ElementV> == 1024);
        static_assert(decltype(tVrV.size())::value * sizeof_bits_v<ElementV> == 1024);
        auto* fake_v_src = cute::recast_ptr<cute::intel::uchar64>(tVrV.data());
        auto* fake_v = cute::recast_ptr<cute::intel::uchar64>(tArV.data());
        sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[0], fake_v[0]);
        sage_v3_online_p_mxfp4::FakePackedE2M1Fragment::copy(fake_v_src[1], fake_v[1]);
#elif defined(SAGE_V3_6_SKIP_VREORDER)
        if constexpr (sizeof_bits_v<ElementV> == 4) {
          constexpr int kPackedBytes = decltype(tArV.size())::value / 2;
          auto* packed_v = cute::recast_ptr<uint8_t>(tArV.data());
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kPackedBytes; ++i) {
            packed_v[i] = 0x22;
          }
        } else {
          fill(tArV, ElementV(1.0f));
        }
#elif defined(SAGE_V3_PREPACKED_V)
        // V was quantized in compact per-atom BDPAS-B order.  tMmaV aliases
        // the block-load registers, so the sub-byte UV reorder network must
        // not run here.  Without this guard the reorder still expands to
        // 256 shl + 256 shr + 64 bfn whose only consumer, tArV, is dead.
#if defined(SAGE_V3_PACKED_V_ASM_MATERIALIZE)
        sage_v3_online_p_mxfp4::PrepackedE2M1VFragment::copy(tVrV, tMmaV);
#endif
#else
        reorder(tVrV, tArV);
#endif
#if defined(SAGE_V3_PURE_MXFP4) && (!defined(SAGE_V3_PURE_MXFP4_FUSED) || defined(SAGE_V3_ONLINE_P_FUSED) || defined(SAGE_V3_6_FUSED_RESCALE))
        // MXFP4-PV: rescale the O accumulator by the running-max factor.
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
        // perf-only probe: accumulator rescale disabled (results wrong)
#else
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
        if (subgroup_needs_rescale != 0u) {
#endif
        CUTLASS_PRAGMA_UNROLL
        for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
          tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
        cute::for_each(cute::make_seq<2>{}, [&](auto half) {
          Denom::rescale<decltype(half)::value>(
              denominator_acc[decltype(half)::value], rescale(0));
        });
#else
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < tA_sum.size(); ++i)
          tA_sum(i) *= group_broadcast(sg, rescale(0), i);
#endif
#endif
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
        }
#endif
#endif
#endif

        if constexpr (kSumDivVT
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
                      && false
#endif
        ) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kSumPerVT; j++) {
            int const i = VV * kSumPerVT + j;
#if defined(SAGE_V3_PURE_MXFP4) && (!defined(SAGE_V3_PURE_MXFP4_FUSED) || defined(SAGE_V3_ONLINE_P_FUSED))
#if defined(SAGE_V3_6_SKIP_RESCALE) || \
    defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_NO_REBASE)
            tA_sum(i) = tA_sum(i) + tS_partial_sum(i);
#else
            tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                        tS_partial_sum(i)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
                            * ElementS(0.25f)
#endif
                        ;
#endif
#else
            tA_sum(i) = tA_sum(i) + tS_partial_sum(i) * group_broadcast(sg, rescale(0), i);
#endif
          }
        }
        if constexpr (BlockScale) {
          auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
          // P's scale is computed after softmax; V's scale comes from memory.
          auto  fragment_scaleP = get<2>(get<0>(scale_context_pv));
          auto  fragment_scaleV = get<2>(get<1>(scale_context_pv));
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);

          using scalePSize = decltype(size(fragment_scaleP));
          using scaleVSize = decltype(size(fragment_scaleV));

          Tensor scaleP_view = make_tensor(recast<intel::vector_t<ElementScaleV, scalePSize::value>>(fragment_scaleP).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tMmaV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
          static_assert(VTiles == 1 && decltype(tA_sum.size())::value == 16);
          auto& denominator_scale = *cute::recast_ptr<typename Denom::S>(fragment_scaleP.data());
          cute::for_each(cute::make_seq<2>{}, [&](auto half) {
            constexpr int h = decltype(half)::value;
            auto p_atom = cute::recast<typename Denom::A>(tArP(_, h, 0));
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
            auto& d_atom = denominator_acc[h];
#else
            typename Denom::D d_atom;
            CUTLASS_PRAGMA_UNROLL
            for (int row = 0; row < 8; ++row) d_atom[row] = tA_sum(h * 8 + row);
#endif
            Denom::atom<h>(d_atom, p_atom(0), denominator_ones,
                           denominator_scale, denominator_ones_scale);
#if !defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
            CUTLASS_PRAGMA_UNROLL
            for (int row = 0; row < 8; ++row) tA_sum(h * 8 + row) = d_atom[row];
#endif
          });
#endif
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK)
          if constexpr (is_cache || CausalMask || DTiles != 1 ||
                        !BlockScale) {
#endif
            const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V +
                                (subgroup_id % ATOM_V) * SG_V;
            auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
            auto copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
            copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
            copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K),
                 fragment_scaleV);
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK)
          }
#endif
#if defined(SAGE_V3_6_SKIP_PVGEMM)
          // perf-only probe: skip the PV BDPAS (results wrong)
#elif defined(SAGE_V3_CROSS_PANEL_EXP_PV)
          if (cross_panel_has_next) {
            auto [next_rescale, next_partial_sum, next_needs_rescale] =
                softmax_online_e2m1(
                    current_scores, tA_max, tA_sum, qk_scale,
                    cross_panel_next_p_scale, [&](auto row_pair) {
                      sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                          xe_inline_packed_row_pair_nogate<
                              decltype(row_pair)::value>(
                                  current_scores, tArP_next);
                      sage_v3_online_p_mxfp4::gemm_pv_n<
                          decltype(row_pair)::value>(
                              mma_pv, zipped_p, zipped_v,
                              tArA(_,_,_,VV));
                    });
            cute::copy(next_rescale, cross_panel_next_rescale);
            cute::copy(next_partial_sum, cross_panel_next_partial_sum);
            cross_panel_next_needs_rescale = next_needs_rescale;
            cross_panel_next_ready = true;
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_SPLIT_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_split_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV), [&] {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_half<1>(
                          current_scores, tArP, tArA(0, 0, 0, VV));
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_STAGGER_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_stagger_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto pair, auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair<4 + decltype(pair)::value>(
                          current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_LATE_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_late_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto pair, auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_row_pair<4 + decltype(pair)::value>(
                          current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_P_PACK_FULL_FIRST_M)
          if (VV == 0) {
            sage_v3_online_p_mxfp4::gemm_pv_full_first_m(
                mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV),
                [&](auto const& gate) {
                  sage_v3_online_p_mxfp4::PAccumulatorToBdpaSA::
                      xe_inline_packed_half<1>(current_scores, tArP, gate);
                });
          } else {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#elif defined(SAGE_V3_FUSED_PV_ASM)
          sage_v3_online_p_mxfp4::gemm_pv_fused<VPayloads>(
              zipped_p, raw_v, tMmaV, scaleV_view,
              gemm_v_offsets, gemm_vk_offsets, tArA(_,_,_,VV));
#else
          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          if constexpr (kQkNext) {
            // Next panel's QK follows this panel's PV on the XMX pipe (its K was loaded at the step start).
            mma_qk_deferred(next_scores);
          }
#endif
#if defined(SAGE_V3_PROBE_EXTRA_PV_DPAS)
          // Perf-only probe (results wrong): issue N additional PV BDPAS into
          // the live accumulator. The accumulator is consumed by the epilogue,
          // so these cannot be eliminated. The marginal ms per BDPAS measures
          // how much spare systolic/issue capacity the loop actually has.
          CUTLASS_PRAGMA_UNROLL
          for (int probe_xd = 0; probe_xd < (SAGE_V3_PROBE_EXTRA_PV_DPAS);
               ++probe_xd) {
            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          }
#endif
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }
#endif
      }

#if defined(SAGE_V3_CROSS_PANEL_EXP_PV)
      if (cross_panel_next_ready) {
        if (cross_panel_next_needs_rescale != 0u) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = tArA.size() - 1; i >= 0; --i) {
            tArA(i) *=
                broadcast<0>(cross_panel_next_rescale, tArA, i);
          }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSumSize; ++i) {
          tA_sum(i) =
              tA_sum(i) *
                  group_broadcast(
                      sg, cross_panel_next_rescale(0), i) +
              cross_panel_next_partial_sum(i);
        }
        cute::copy(tArP_next, tArP);
        CUTLASS_PRAGMA_UNROLL
        for (int group = 0; group < kOnlinePScaleGroups; ++group) {
          cross_panel_p_scale[group] =
              cross_panel_next_p_scale[group];
        }
      }
      cross_panel_p_ready = cross_panel_next_ready;
#endif

      /* K prefetch */
      int K_next = K + Stages;
      if constexpr (is_cache) {
        if (K_next < kblocks_cache) {
          int physical_K_next = K_next;
          if constexpr (PagedKV) {
            physical_K_next = get_physical_k_tile(K_next, l_coord, seq_len_kv_cache);
          }
          for (int D = 0; D < size<4>(pKgK_cache); D++) {
            prefetch(prefetch_k_cache, pKgK_cache(_,_,_,physical_K_next,D));
          }
        }
      }
      // Prefetch K scale
      if constexpr (BlockScale) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = (K_next-kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if defined(SAGE_V3_QK_AHEAD_FULL) || defined(SAGE_V3_QK_AHEAD_PARTIAL)
      if constexpr (!is_cache) {
        qk_pipeline_ready = K + 1 < blk_k1;
#if defined(SAGE_V3_QK_AHEAD_FULL)
        if (qk_pipeline_ready) {
          qk_pipeline_slot = !qk_pipeline_slot;
        }
#endif
      }
#endif
#if not defined(CUTLASS_TEST_FOR_CRI)
      barrier_wait(ScopeWorkgroup);
#endif
    };

    // PairPass runs the two fixed-max steps of panels K and K + 1 as one
    // block. The values are those of the two steps (same P scales, weights and accumulation order per O atom and
    // denominator); the block lets the row max, the scalar chains and the exp chains of the two panels interleave
    // and issues the two panels' PV per O atom back to back. On entry tSrS_bf / tSrS_bf_b hold the scores of
    // K / K + 1; the trip leaves those of K + 2 in tSrS_bf and, with next_b, those of K + 3 in tSrS_bf_b.
    // The lambda exists with PairPass only (its body names the second P / V fragments), hence the factory.
    auto pair_pass_trip = [&] {
      if constexpr (PairPass) {
        return [&](int K, auto next_b) {
#if not defined(CUTLASS_TEST_FOR_CRI)
          barrier_arrive(ScopeWorkgroup);
#endif
          prefetch(prefetch_v, prepared_pv); prepared_pv += v_seq_delta(kv_stride);
          prefetch(prefetch_v, prepared_pv); prepared_pv += v_seq_delta(kv_stride);
          copy(copy_v, prepared_v[0], tVrV);  prepared_v[0] += v_seq_delta(kv_stride);
          copy(copy_v, prepared_v[0], tVrV2); prepared_v[0] += v_seq_delta(kv_stride);
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          auto& tiled_copy_scaleV = get<0>(get<1>(scale_context_pv));
          auto  copy_iter_scaleV = get<1>(get<1>(scale_context_pv));
          auto  fragment_scaleV1 = get<2>(get<1>(scale_context_pv));
          auto  fragment_scaleV2 = fragment_scaleV1;
          copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K), fragment_scaleV1);
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, K + 1), fragment_scaleV2);
          // K tile and scale of one panel, read by the next mma_qk_deferred.
          auto qk_load = [&](int qk_K) {
            copy(copy_k, prepared_k[0], tKrK);
            prepared_k[0] += k_seq_delta(kv_stride);
            reorder(tKrK, tSrK);
            const int k_coord = qk_K * BLK_K + (subgroup_id % ATOM_K) * SG_K;
            auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
            auto  copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
            copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, 0), qk_scaleK_frag);
          };
          auto prefetch_k_next = [&](int qk_K) {
            prefetch(prefetch_k, prepared_pk);
            prepared_pk += k_seq_delta(kv_stride);
            auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
            auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
            const int k_coord_next = (qk_K + Stages) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
            prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, 0));
          };
          // The next trip's first K tile lands under the producer. A trip without next_b prefetches nothing: the lead
          // already put the stream where the general steps expect it.
          qk_load(K + 2);
          if constexpr (decltype(next_b)::value) prefetch_k_next(K + 2);
#if defined(__SYCL_DEVICE_ONLY__)
          asm volatile("fence_sw\n");  // the loads stay ahead of the producer
#endif
          ElementS qk_scale = params.scale;
          if constexpr (PerTensorScale) {
            qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
          }
          uint8_t p_scale_a[2]{}, p_scale_b[2]{};
          using Packed = sage_v3_online_p_mxfp4::PackedE2M1PReorder::Mode02Output;
          auto* const packed_p1 = cute::recast_ptr<Packed>(tArP.data());
          auto* const packed_p2 = cute::recast_ptr<Packed>(tArP2.data());
          softmax_fixed_pair(
              tSrS_bf, tSrS_bf_b, tA_max, qk_scale, p_scale_a, p_scale_b,
              [&](auto row_pair, Packed const& v) { packed_p1[decltype(row_pair)::value] = v; },
              [&](auto row_pair, Packed const& v) { packed_p2[decltype(row_pair)::value] = v; },
              step_seen_raw);
          // Per-panel P scales; the padding slots 1 / 3 were set to the neutral 127 before the K loop.
          auto fragment_scaleP1 = get<2>(get<0>(scale_context_pv));
          auto fragment_scaleP2 = fragment_scaleP1;
          fragment_scaleP1(0) = ElementScaleP::bitcast(p_scale_a[0]);
          fragment_scaleP1(2) = ElementScaleP::bitcast(p_scale_a[1]);
          fragment_scaleP2(0) = ElementScaleP::bitcast(p_scale_b[0]);
          fragment_scaleP2(2) = ElementScaleP::bitcast(p_scale_b[1]);
          {
            auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);
            using scalePSize = decltype(size(fragment_scaleP1));
            using scaleVSize = decltype(size(fragment_scaleV1));
            auto p_scale_view = [&](auto& frag) {
              return make_tensor(recast<intel::vector_t<ElementScaleV, scalePSize::value>>(frag).data(),
                                 make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
            };
            auto v_scale_view = [&](auto& frag) {
              return make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(frag).data(),
                                 make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));
            };
            auto zipped_p1 = make_zip_tensor(tArP, p_scale_view(fragment_scaleP1), gemm_p_offsets, gemm_pk_offsets);
            auto zipped_v1 = make_zip_tensor(tMmaV, v_scale_view(fragment_scaleV1), gemm_v_offsets, gemm_vk_offsets);
            auto zipped_p2 = make_zip_tensor(tArP2, p_scale_view(fragment_scaleP2), gemm_p_offsets, gemm_pk_offsets);
            auto zipped_v2 = make_zip_tensor(tMmaV2, v_scale_view(fragment_scaleV2), gemm_v_offsets, gemm_vk_offsets);
            auto& denominator_scale1 = *cute::recast_ptr<typename Denom::S>(fragment_scaleP1.data());
            auto& denominator_scale2 = *cute::recast_ptr<typename Denom::S>(fragment_scaleP2.data());
            cute::for_each(cute::make_seq<2>{}, [&](auto half) {
              constexpr int h = decltype(half)::value;
              auto p_atom1 = cute::recast<typename Denom::A>(tArP(_, h, 0));
              auto p_atom2 = cute::recast<typename Denom::A>(tArP2(_, h, 0));
              auto& d_atom = denominator_acc[h];
              Denom::atom<h>(d_atom, p_atom1(0), denominator_ones, denominator_scale1, denominator_ones_scale);
              Denom::atom<h>(d_atom, p_atom2(0), denominator_ones, denominator_scale2, denominator_ones_scale);
            });
            sage_v3_online_p_mxfp4::gemm_pv_pair(mma_pv, zipped_p1, zipped_v1, zipped_p2, zipped_v2, tArA(_,_,_,0));
          }
#if defined(__SYCL_DEVICE_ONLY__)
          asm volatile("fence_sw\n");  // PV stays ahead of the next trip's QK
#endif
          clear(tSrS_bf);
          mma_qk_deferred(tSrS_bf);
          if constexpr (decltype(next_b)::value) {
            qk_load(K + 3);
            prefetch_k_next(K + 3);
            clear(tSrS_bf_b);
            mma_qk_deferred(tSrS_bf_b);
          }
#if not defined(CUTLASS_TEST_FOR_CRI)
          barrier_wait(ScopeWorkgroup);
#endif
        };
      } else {
        return cute::tuple<>{};
      }
    }();

    /* Main loop, blocked in k. */
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache,
                      score_fragment, score_fragment, std::false_type{}, std::false_type{});
      }
    }

    int const k_first = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
    if constexpr (QKAhead) {
      int K = k_first;
      if constexpr (FixedMaxPass) {
      // First pass with the running max fixed at the first panel's row max rounded up to an integer: no accumulator
      // rescale, and the BF16 producer reads the raw scores. A sub-group whose scores leave the range in which that
      // is valid, or whose numerators overflow, restarts its K range with the general steps below; one whose first
      // panel is already outside that range skips the pass. Written as a loop of at most two trips so that
      // one site starts the accumulators and computes the leading QK: a second site under a branch makes IGC copy
      // registers around the join on every call.
      bool fixed_pass = FixedMaxPass && blk_k0 == 0 && K + 2 < blk_k1;
      for (;;) {
        start_accumulators();
        if (K < blk_k1) {
          qk_panel(std::bool_constant<false>{}, tSrS_bf, K, Int<-1>{}, std::true_type{}, copy_k, tKgK, std::false_type{});
        }
        if (!fixed_pass) break;
        ElementS qk_scale = params.scale;
        if constexpr (PerTensorScale) {
          qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
        }
        auto const pass_sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        sage_v3_online_p_mxfp4::bf16s_row_max(
            step_seen_raw, *reinterpret_cast<sage_v3_online_p_mxfp4::BF16ScoreAtoms const*>(tSrS_bf.data()));
        float const first = float(qk_scale * ElementS(step_seen_raw));
        if (sycl::any_of_group(pass_sg, sycl::fabs(first) > float(kUncentredGuard))) break;
        tA_max(0) = ElementS(sycl::ceil(first));
        if constexpr (PairPass) {
          // The same panels as the two-step trips below. A trip also computes the scores of the two panels that
          // follow its own, so the loop runs while both exist: all its trips are the same block, which IGC then
          // keeps as a bottom-tested loop.
          qk_panel(std::bool_constant<false>{}, tSrS_bf_b, K + 1, Int<-1>{}, std::true_type{}, copy_k, tKgK, std::false_type{});
          // A trip loads the K tiles of the next trip, a panel further ahead than a step does: two prefetches here
          // keep the prefetch stream a trip ahead of those loads.
          prefetch(prefetch_k, prepared_pk); prepared_pk += k_seq_delta(kv_stride);
          prefetch(prefetch_k, prepared_pk); prepared_pk += k_seq_delta(kv_stride);
          for (; K + 3 < blk_k1; K += 2) pair_pass_trip(K, std::true_type{});
          if (K + 2 < blk_k1) {
            // Odd number of panels in the K range: one more pair, with one panel after it. Its trip computes that
            // panel's scores only and issues no K prefetch, which leaves the streams where the steps do.
            pair_pass_trip(K, std::false_type{});
            K += 2;
          } else {
            // Even number: the last trip also loaded the K tile of panel K + 1 and computed its scores, which the
            // general steps do themselves, and the prefetch stream is the two panels of the lead ahead. Put both
            // streams where the steps leave them.
            prepared_k[0] += k_seq_delta(-kv_stride);
            prepared_pk   += k_seq_delta(-2 * kv_stride);
          }
        } else {
          for (; K + 2 < blk_k1; K += 2) {
            mainloop_body(std::bool_constant<false>{}, K,
                          copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                          tSrS_bf, tSrS_bf_b, std::true_type{}, std::true_type{});
            mainloop_body(std::bool_constant<false>{}, K + 1,
                          copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                          tSrS_bf_b, tSrS_bf, std::true_type{}, std::true_type{});
          }
        }
        // Valid while every panel max stays within the guard and within 96 of the basis (P scale byte and FP32 range).
        float const seen = float(qk_scale * ElementS(step_seen_raw));
        float const basis = float(tA_max(0));
        float const rise = seen - basis;
        float const excess = sycl::fmax(seen * (1.f / float(kUncentredGuard)), rise * (1.f / 96.f));
        bool restart = sycl::any_of_group(pass_sg, excess > 1.f);
        // The weights of the pass are relative to the first panel's max, so P x V can leave the FP32 range where
        // the general steps, whose max follows the scores, stay inside it. Up to a rise of TAU - 1 those steps
        // would have kept the first panel's max too (it is less than 1 below the basis) and their numerators are
        // the ones of this pass times 2^(basis - max) >= 1. Above that, restart on a non-finite numerator (bit
        // test: independent of the floating-point model). The denominators (weights only) stay below 2^117.
        if (!restart && sycl::any_of_group(pass_sg, rise > float(DEEPSYMM_SAGE_V3_PURE_LAZY_TAU - 1))) {
          uint32_t largest = 0u;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size(); ++i)
            largest = sycl::max(largest, sycl::bit_cast<uint32_t>(float(tArA(i))) & 0x7fffffffu);
          restart = sycl::any_of_group(pass_sg, largest >= 0x7f800000u);
        }
        if (!restart) {
          // The producer's slope qk / 32 is a BF16 value (8 significant bits, up to 0.4% off), so the weights
          // of the pass are 2^(qk' s - basis) with qk' = 32 bf16(qk / 32). Around the row's largest score that is
          // 2^(qk s - (basis - (qk' - qk) s_max)): continue from that basis (LSE, and the weights of the general
          // steps that follow, which are exact at their panel max).
          uint32_t slope_bits = sycl::bit_cast<uint32_t>(float(qk_scale) * (1.f / 32.f));
          slope_bits = (slope_bits + 0x7fffu + ((slope_bits >> 16) & 1u)) & 0xffff0000u;
          float const slope_excess = 32.f * sycl::bit_cast<float>(slope_bits) - float(qk_scale);
          tA_max(0) = ElementS(basis - slope_excess * step_seen_raw);
          break;
        }
        // Rewind the K / V load and prefetch streams for the restart.
        const int done = K - k_first;
        prepared_k[0] += k_seq_delta(-(done + 1) * kv_stride);
        prepared_pk   += k_seq_delta(-done * kv_stride);
        prepared_v[0] += v_seq_delta(-done * kv_stride);
        prepared_pv   += v_seq_delta(-done * kv_stride);
        K = k_first;
        fixed_pass = false;
      }
      } else if (K < blk_k1) {
        qk_panel(std::bool_constant<false>{}, tSrS_bf, K, Int<-1>{}, std::true_type{}, copy_k, tKgK, std::false_type{});
      }
      // Two steps per trip so each step's buffers are static: a consumes while QK(K+1) lands in b, and back.
      // The loop stops before the last one or two panels: the final step is peeled without a next-panel QK.
      for (; K + 2 < blk_k1; K += 2) {
        mainloop_body(std::bool_constant<false>{}, K,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                      tSrS_bf, tSrS_bf_b, std::true_type{}, std::false_type{});
        mainloop_body(std::bool_constant<false>{}, K + 1,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                      tSrS_bf_b, tSrS_bf, std::true_type{}, std::false_type{});
      }
      if (K + 1 < blk_k1) {
        mainloop_body(std::bool_constant<false>{}, K,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                      tSrS_bf, tSrS_bf_b, std::true_type{}, std::false_type{});
        mainloop_body(std::bool_constant<false>{}, K + 1,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                      tSrS_bf_b, tSrS_bf, std::false_type{}, std::false_type{});
      } else if (K < blk_k1) {
        mainloop_body(std::bool_constant<false>{}, K,
                      copy_k, copy_v, prefetch_v, tKgK, tVgV, pVgV,
                      tSrS_bf, tSrS_bf_b, std::false_type{}, std::false_type{});
      }
    } else {
      for (int K = k_first; K < blk_k1; K++) {
        mainloop_body(std::bool_constant<false>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV,
                      score_fragment, score_fragment, std::false_type{}, std::false_type{});
      }
    }
#if defined(SAGE_V3_TRY58_ONES_DENOMINATOR)
    // Preserve the epilogue ABI, which sums sixteen lane partials per row.
#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
    cute::for_each(cute::make_seq<2>{}, [&](auto half) {
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 8; ++row)
        tA_sum(decltype(half)::value * 8 + row) =
            denominator_acc[decltype(half)::value][row] * 0.0625f;
    });
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_sum.size(); ++i) tA_sum(i) *= 0.0625f;
#endif
#endif
  }

  // Single step of blocked softmax.
#if defined(SAGE_V3_ROUND3_PANEL_N64_SG32_8ROWS)
  template <int PScaleCount, class PScaleStorage>
  CUTLASS_DEVICE
  auto
  softmax_online_e2m1_n64_sg32_8rows(
      FragS           & tS,
      FragARow        & tA_max,
      FragSPartialRow & tA_sum,
      ElementS          qk_scale,
      PScaleStorage    (&p_scale)[PScaleCount]) {
    constexpr int kPScaleRows = SG_P;
    constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
    constexpr int kStripes = 4;
    static_assert(kPScaleRows == 8);
    static_assert(2 * kPScaleRows == intel::sg_size);
    static_assert(kPScaleGroups == 2);
    static_assert(PScaleCount == kPScaleGroups);
    static_assert(decltype(tS.size())::value ==
                  kStripes * kPScaleRows);
    static_assert(decltype(tA_max.size())::value == 1);
    static_assert(decltype(tA_sum.size())::value == kPScaleRows);
    static_assert(std::is_same_v<ElementScaleP, cutlass::float_ue8m0_t>);

    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

    // CuTe QK-C is stripe-major for this one-M-iteration tile. Collapse the
    // four N16 stripes locally, then reduce each of the eight rows over
    // SIMD16. Lanes r and r+8 mirror row r's running state.
    using RowMaxVector = intel::vector_t<float, kPScaleRows>;
    RowMaxVector score_max;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kPScaleRows; ++row) {
      score_max[row] = sycl::fmax(
          sycl::fmax(float(tS(row)), float(tS(8 + row))),
          sycl::fmax(float(tS(16 + row)), float(tS(24 + row))));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int mask = 1; mask < intel::sg_size; mask <<= 1) {
      RowMaxVector const peer =
          sycl::permute_group_by_xor(sg, score_max, mask);
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kPScaleRows; ++row) {
        score_max[row] = sycl::fmax(score_max[row], peer[row]);
      }
    }

    int const state_row = int(sg.get_local_id()) % kPScaleRows;
    float const owned_panel_max = score_max[state_row];
    ElementS const old_max = tA_max(0);
    ElementS const new_max =
        sycl::max(old_max, qk_scale * ElementS(owned_panel_max));

    FragARow rescale;
    rescale(0) = sycl::native::exp2(old_max - new_max);
    tA_max(0) = new_max;
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    uint32_t const subgroup_needs_rescale =
        subgroup_any_less(old_max, new_max);
#endif

#if defined(SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE)
    auto const direct =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_panel_max - float(new_max));
#else
    float const kNoScore =
        cutlass::platform::numeric_limits<float>::lowest();
    auto const direct =
        sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
            float(qk_scale) * owned_panel_max - float(new_max),
            owned_panel_max > kNoScore);
#endif
    CUTLASS_PRAGMA_UNROLL
    for (int group = 0; group < kPScaleGroups; ++group) {
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
      p_scale[group] = direct.scale;
#else
      p_scale[group] =
          float(ElementScaleP::bitcast(direct.scale));
#endif
    }
    float const reciprocal_scale =
        float(ElementScaleP::bitcast(direct.reciprocal));

    FragSPartialRow tS_partial_sum;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < kPScaleRows / 2; ++pair) {
      int const row0 = 2 * pair;
      int const row1 = row0 + 1;
      ElementS const row_max0 =
          sycl::select_from_group(sg, tA_max(0), row0);
      ElementS const row_max1 =
          sycl::select_from_group(sg, tA_max(0), row1);

      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < kStripes; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) = sycl::native::exp2(
            qk_scale * tS(i0) - row_max0);
        tS(i1) = sycl::native::exp2(
            qk_scale * tS(i1) - row_max1);
      }

      tS_partial_sum(row0) =
          ((tS(row0) + tS(8 + row0)) +
           (tS(16 + row0) + tS(24 + row0)));
      tS_partial_sum(row1) =
          ((tS(row1) + tS(8 + row1)) +
           (tS(16 + row1) + tS(24 + row1)));

      float const reciprocal_row0 =
          sycl::select_from_group(sg, reciprocal_scale, row0);
      float const reciprocal_row1 =
          sycl::select_from_group(sg, reciprocal_scale, row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < kStripes; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) *= reciprocal_row0;
        tS(i1) *= reciprocal_row1;
      }
    }

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    if constexpr (!kSumDivVT) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; ++i) {
        tA_sum(i) =
            tA_sum(i) * group_broadcast(sg, rescale(0), i) +
            tS_partial_sum(i);
      }
    }

#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    return cute::make_tuple(
        rescale, tS_partial_sum, subgroup_needs_rescale);
#else
    return cute::make_tuple(rescale, tS_partial_sum);
#endif
  }
#endif

#if defined(SAGE_V3_ROUND3_PANEL_N128)
#if defined(SAGE_V3_ROUND3_PANEL_N128_SG64)
  template <int PScaleCount, class PScaleStorage>
  CUTLASS_DEVICE
  auto
  softmax_online_e2m1_n128_sg64(
      FragS           & tS,
      FragARow        & tA_max,
      FragSPartialRow & tA_sum,
      ElementS          qk_scale,
      PScaleStorage    (&p_scale)[PScaleCount]) {
    constexpr int kPScaleRows = SG_P;
    constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
    constexpr int kStripesPerHalf = 4;
    static_assert(kPScaleRows == 8);
    static_assert(2 * kPScaleRows == intel::sg_size);
    static_assert(kPScaleGroups == 4);
    static_assert(PScaleCount == kPScaleGroups);
    static_assert(decltype(tS.size())::value ==
                  2 * kStripesPerHalf * kPScaleRows);
    static_assert(decltype(tA_max.size())::value == 1);
    static_assert(decltype(tA_sum.size())::value == kPScaleRows);
    static_assert(std::is_same_v<ElementScaleP, cutlass::float_ue8m0_t>);

    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

    // QK-C is stripe-major: local slot stripe*8+row owns
    // (row, lane+16*stripe). Reduce four stripes for each K64 half, then
    // reduce those per-row values across SIMD16.
    using RowMaxVector = intel::vector_t<float, kPScaleRows>;
    RowMaxVector half_score_max0;
    RowMaxVector half_score_max1;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kPScaleRows; ++row) {
      half_score_max0[row] = sycl::fmax(
          sycl::fmax(float(tS(row)), float(tS(8 + row))),
          sycl::fmax(float(tS(16 + row)), float(tS(24 + row))));
      half_score_max1[row] = sycl::fmax(
          sycl::fmax(float(tS(32 + row)), float(tS(40 + row))),
          sycl::fmax(float(tS(48 + row)), float(tS(56 + row))));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int mask = 1; mask < intel::sg_size; mask <<= 1) {
      RowMaxVector const peer0 =
          sycl::permute_group_by_xor(sg, half_score_max0, mask);
      RowMaxVector const peer1 =
          sycl::permute_group_by_xor(sg, half_score_max1, mask);
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kPScaleRows; ++row) {
        half_score_max0[row] =
            sycl::fmax(half_score_max0[row], peer0[row]);
        half_score_max1[row] =
            sycl::fmax(half_score_max1[row], peer1[row]);
      }
    }

    // FragARow has one scalar per lane but only eight logical rows. Mirror
    // row r in lanes r and r+8 so all lanes execute the same recurrence;
    // logical broadcasts and BDPAS scale offsets consume lanes 0..7 only.
    int const state_row = int(sg.get_local_id()) % kPScaleRows;
    float const owned_half_max0 = half_score_max0[state_row];
    float const owned_half_max1 = half_score_max1[state_row];
    float const panel_score_max =
        sycl::fmax(owned_half_max0, owned_half_max1);
    ElementS const old_max = tA_max(0);
    ElementS const new_max =
        sycl::max(old_max, qk_scale * ElementS(panel_score_max));

    FragARow rescale;
    rescale(0) = sycl::native::exp2(old_max - new_max);
    tA_max(0) = new_max;
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    uint32_t const subgroup_needs_rescale =
        subgroup_any_less(old_max, new_max);
#endif

#if defined(SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE)
    auto const direct0 =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_half_max0 - float(new_max));
    auto const direct1 =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_half_max1 - float(new_max));
#else
    float const kNoScore =
        cutlass::platform::numeric_limits<float>::lowest();
    auto const direct0 =
        sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
            float(qk_scale) * owned_half_max0 - float(new_max),
            owned_half_max0 > kNoScore);
    auto const direct1 =
        sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
            float(qk_scale) * owned_half_max1 - float(new_max),
            owned_half_max1 > kNoScore);
#endif
    CUTLASS_PRAGMA_UNROLL
    for (int group = 0; group < kPScaleGroups; ++group) {
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
      p_scale[group] = group < 2 ? direct0.scale : direct1.scale;
#else
      p_scale[group] =
          float(ElementScaleP::bitcast(
              group < 2 ? direct0.scale : direct1.scale));
#endif
    }
    float const reciprocal_scale0 =
        float(ElementScaleP::bitcast(direct0.reciprocal));
    float const reciprocal_scale1 =
        float(ElementScaleP::bitcast(direct1.reciprocal));

    FragSPartialRow tS_partial_sum;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < kPScaleRows / 2; ++pair) {
      int const row0 = 2 * pair;
      int const row1 = row0 + 1;
      ElementS const row_max0 =
          sycl::select_from_group(sg, tA_max(0), row0);
      ElementS const row_max1 =
          sycl::select_from_group(sg, tA_max(0), row1);

      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 2 * kStripesPerHalf; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) = sycl::native::exp2(
            qk_scale * tS(i0) - row_max0);
        tS(i1) = sycl::native::exp2(
            qk_scale * tS(i1) - row_max1);
      }

      tS_partial_sum(row0) =
          ((tS(row0) + tS(8 + row0)) +
           (tS(16 + row0) + tS(24 + row0))) +
          ((tS(32 + row0) + tS(40 + row0)) +
           (tS(48 + row0) + tS(56 + row0)));
      tS_partial_sum(row1) =
          ((tS(row1) + tS(8 + row1)) +
           (tS(16 + row1) + tS(24 + row1))) +
          ((tS(32 + row1) + tS(40 + row1)) +
           (tS(48 + row1) + tS(56 + row1)));

      float const reciprocal0_row0 =
          sycl::select_from_group(sg, reciprocal_scale0, row0);
      float const reciprocal0_row1 =
          sycl::select_from_group(sg, reciprocal_scale0, row1);
      float const reciprocal1_row0 =
          sycl::select_from_group(sg, reciprocal_scale1, row0);
      float const reciprocal1_row1 =
          sycl::select_from_group(sg, reciprocal_scale1, row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 2 * kStripesPerHalf; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) *= stripe < kStripesPerHalf
            ? reciprocal0_row0 : reciprocal1_row0;
        tS(i1) *= stripe < kStripesPerHalf
            ? reciprocal0_row1 : reciprocal1_row1;
      }
    }

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    if constexpr (!kSumDivVT) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; ++i) {
        tA_sum(i) =
            tA_sum(i) * group_broadcast(sg, rescale(0), i) +
            tS_partial_sum(i);
      }
    }

#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    return cute::make_tuple(
        rescale, tS_partial_sum, subgroup_needs_rescale);
#else
    return cute::make_tuple(rescale, tS_partial_sum);
#endif
  }
#else
  template <int PScaleCount, class PScaleStorage>
  CUTLASS_DEVICE
  auto
  softmax_online_e2m1_n128(
      FragS           & tS,
      FragARow        & tA_max,
      FragSPartialRow & tA_sum,
      ElementS          qk_scale,
      PScaleStorage    (&p_scale)[PScaleCount]) {
    constexpr int kPScaleRows = SG_P;
    constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
    static_assert(kPScaleRows == intel::sg_size);
    static_assert(kPScaleGroups == 4);
    static_assert(PScaleCount == kPScaleGroups);
    static_assert(decltype(tS.size())::value == 128);
    static_assert(decltype(tA_max.size())::value == 1);
    static_assert(std::is_same_v<ElementScaleP, cutlass::float_ue8m0_t>);

    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

    // Treat the physical fragment as two proven N64 halves. Each half keeps
    // the production shared-K64 scale, while the exact Online-Softmax update
    // uses the maximum across both halves.
    using RowMaxVector = intel::vector_t<float, kPScaleRows>;
    RowMaxVector half_score_max0;
    RowMaxVector half_score_max1;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kPScaleRows; ++row) {
      half_score_max0[row] = sycl::fmax(
          sycl::fmax(float(tS(row)), float(tS(16 + row))),
          sycl::fmax(float(tS(32 + row)), float(tS(48 + row))));
      half_score_max1[row] = sycl::fmax(
          sycl::fmax(float(tS(64 + row)), float(tS(80 + row))),
          sycl::fmax(float(tS(96 + row)), float(tS(112 + row))));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int mask = 1; mask < intel::sg_size; mask <<= 1) {
      RowMaxVector const peer0 =
          sycl::permute_group_by_xor(sg, half_score_max0, mask);
      RowMaxVector const peer1 =
          sycl::permute_group_by_xor(sg, half_score_max1, mask);
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kPScaleRows; ++row) {
        half_score_max0[row] =
            sycl::fmax(half_score_max0[row], peer0[row]);
        half_score_max1[row] =
            sycl::fmax(half_score_max1[row], peer1[row]);
      }
    }
    int const lane_row = int(sg.get_local_id());
    float const owned_half_max0 = half_score_max0[lane_row];
    float const owned_half_max1 = half_score_max1[lane_row];
    float const panel_score_max =
        sycl::fmax(owned_half_max0, owned_half_max1);
    ElementS const old_max = tA_max(0);
    ElementS const new_max =
        sycl::max(old_max, qk_scale * ElementS(panel_score_max));

    FragARow rescale;
    rescale(0) = sycl::native::exp2(old_max - new_max);
    tA_max(0) = new_max;
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    uint32_t const subgroup_needs_rescale =
        subgroup_any_less(old_max, new_max);
#endif

#if defined(SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE)
    auto const direct0 =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_half_max0 - float(new_max));
    auto const direct1 =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_half_max1 - float(new_max));
#else
    float const kNoScore =
        cutlass::platform::numeric_limits<float>::lowest();
    auto const direct0 =
        sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
            float(qk_scale) * owned_half_max0 - float(new_max),
            owned_half_max0 > kNoScore);
    auto const direct1 =
        sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
            float(qk_scale) * owned_half_max1 - float(new_max),
            owned_half_max1 > kNoScore);
#endif
    CUTLASS_PRAGMA_UNROLL
    for (int group = 0; group < kPScaleGroups; ++group) {
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
      p_scale[group] = group < 2 ? direct0.scale : direct1.scale;
#else
      p_scale[group] =
          float(ElementScaleP::bitcast(
              group < 2 ? direct0.scale : direct1.scale));
#endif
    }
    float const reciprocal_scale0 =
        float(ElementScaleP::bitcast(direct0.reciprocal));
    float const reciprocal_scale1 =
        float(ElementScaleP::bitcast(direct1.reciprocal));

    FragSPartialRow tS_partial_sum;
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < 8; ++pair) {
      int const row0 = 2 * pair;
      int const row1 = row0 + 1;
      ElementS const row_max0 =
          sycl::select_from_group(sg, tA_max(0), row0);
      ElementS const row_max1 =
          sycl::select_from_group(sg, tA_max(0), row1);

      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 2 * kPScaleGroups; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) = sycl::native::exp2(
            qk_scale * tS(i0) - row_max0);
        tS(i1) = sycl::native::exp2(
            qk_scale * tS(i1) - row_max1);
      }

      tS_partial_sum(row0) =
          ((tS(row0) + tS(16 + row0)) +
           (tS(32 + row0) + tS(48 + row0))) +
          ((tS(64 + row0) + tS(80 + row0)) +
           (tS(96 + row0) + tS(112 + row0)));
      tS_partial_sum(row1) =
          ((tS(row1) + tS(16 + row1)) +
           (tS(32 + row1) + tS(48 + row1))) +
          ((tS(64 + row1) + tS(80 + row1)) +
           (tS(96 + row1) + tS(112 + row1)));

      float const reciprocal0_row0 =
          sycl::select_from_group(sg, reciprocal_scale0, row0);
      float const reciprocal0_row1 =
          sycl::select_from_group(sg, reciprocal_scale0, row1);
      float const reciprocal1_row0 =
          sycl::select_from_group(sg, reciprocal_scale1, row0);
      float const reciprocal1_row1 =
          sycl::select_from_group(sg, reciprocal_scale1, row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 2 * kPScaleGroups; ++stripe) {
        int const i0 = stripe * kPScaleRows + row0;
        int const i1 = i0 + 1;
        tS(i0) *= stripe < 4 ? reciprocal0_row0 : reciprocal1_row0;
        tS(i1) *= stripe < 4 ? reciprocal0_row1 : reciprocal1_row1;
      }
    }

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    if constexpr (!kSumDivVT) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; ++i) {
        tA_sum(i) =
            tA_sum(i) * group_broadcast(sg, rescale(0), i) +
            tS_partial_sum(i);
      }
    }

#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    return cute::make_tuple(
        rescale, tS_partial_sum, subgroup_needs_rescale);
#else
    return cute::make_tuple(rescale, tS_partial_sum);
#endif
  }
#endif
#endif

#if defined(SAGE_V3_ONLINE_P_FUSED)
  // The fixed-max branch of softmax_online_e2m1 for two panels at once (same P scale, exp constant and weights per
  // panel): one row-max block for both panels, both scalar chains ahead of the two producers, the producer with
  // eight exp chains per step, and the P scale bytes behind the producers.
  template <class PackA, class PackB, class FragSRun>
  CUTLASS_DEVICE
  void
  softmax_fixed_pair(
      FragSRun        & tSA,
      FragSRun        & tSB,
      FragARow const  & tA_max,
      ElementS          qk_scale,
      uint8_t          (&p_scale_a)[2],
      uint8_t          (&p_scale_b)[2],
      PackA           && pack_a,
      PackB           && pack_b,
      float           & seen_raw) {
    static_assert(BF16Scores && decltype(tSA.size())::value == 64);
    auto const& a_bits = *reinterpret_cast<sage_v3_online_p_mxfp4::BF16ScoreAtoms const*>(tSA.data());
    auto const& b_bits = *reinterpret_cast<sage_v3_online_p_mxfp4::BF16ScoreAtoms const*>(tSB.data());
    float max_a, max_b;                                       // lane = row
    sage_v3_online_p_mxfp4::bf16s_row_max_pair(max_a, max_b, a_bits, b_bits);
    seen_raw = sycl::fmax(seen_raw, sycl::fmax(max_a, max_b));
    ElementS const basis = tA_max(0);
    float const xa = float(qk_scale * ElementS(max_a) - basis);
    float const xb = float(qk_scale * ElementS(max_b) - basis);
    float const eta = sycl::floor(sycl::fmax(xa - 1.5849625f, -100.f));
    float const etb = sycl::floor(sycl::fmax(xb - 1.5849625f, -100.f));
    using Packed = sage_v3_online_p_mxfp4::PackedE2M1PReorder::Mode02Output;
    float const ca = float(qk_scale) / 32.f;
    // Both exp constants before the first producer: computed at its call, the second one's chain is scheduled
    // into the first producer and splits its eight-wide steps.
    float const da_a = (152.f + 8.f * (eta + float(basis))) / 256.f;
    float const da_b = (152.f + 8.f * (etb + float(basis))) / 256.f;
    sage_v3_online_p_mxfp4::bf16s_exp_pack_rows_raw8(
        a_bits, da_a, ca, [&](auto row_pair, Packed const& v) { pack_a(row_pair, v); });
    sage_v3_online_p_mxfp4::bf16s_exp_pack_rows_raw8(
        b_bits, da_b, ca, [&](auto row_pair, Packed const& v) { pack_b(row_pair, v); });
    // The P scale bytes are read by PV only: behind the producers, their conversions are not part of the scalar
    // chain the producers wait for.
    p_scale_a[0] = p_scale_a[1] = static_cast<uint8_t>(sycl::fmin(eta, 128.f) + 127.f);
    p_scale_b[0] = p_scale_b[1] = static_cast<uint8_t>(sycl::fmin(etb, 128.f) + 127.f);
  }

  // FixedMax (std::true_type, BF16 scores): the running max, an integer set by the caller, is not updated, so
  // nothing is rescaled, and the producer reads the raw scores; *seen_raw tracks the largest raw row max and the
  // caller checks afterwards that the fixed max was valid.
  template <int PScaleCount, class PScaleStorage, class PackPair, class FragSRun, class FixedMax = std::false_type>
  CUTLASS_DEVICE
  auto
  softmax_online_e2m1(
      FragSRun        & tS,
      FragARow        & tA_max,
      FragSPartialRow & tA_sum,
      ElementS          qk_scale,
      PScaleStorage    (&p_scale)[PScaleCount],
      PackPair        && pack_pair,
      FixedMax           = {},
      float*            seen_raw = nullptr) {
    if constexpr (BF16Scores) {
      static_assert(PScaleCount == 2 && SG_P == 16 &&
                    decltype(tS.size())::value == 64);
      static_assert(std::is_same_v<PScaleStorage, uint8_t>);
      auto const& scores = *reinterpret_cast<
          sage_v3_online_p_mxfp4::BF16ScoreAtoms const*>(tS.data());
      float row_max;
      sage_v3_online_p_mxfp4::bf16s_row_max(row_max, scores);
      ElementS const old_max = tA_max(0);
      ElementS const panel_max = qk_scale * ElementS(row_max);
      ElementS new_max;
      FragARow rescale;
      uint32_t subgroup_needs_rescale;
      if constexpr (FixedMax::value) {
        *seen_raw = sycl::fmax(*seen_raw, row_max);
        new_max = old_max;
        rescale(0) = ElementS(1);
        subgroup_needs_rescale = 0u;
      } else {
        new_max =
            panel_max > old_max + ElementS(DEEPSYMM_SAGE_V3_PURE_LAZY_TAU)
                ? panel_max : old_max;
        rescale(0) = sycl::native::exp2(old_max - new_max);
        tA_max(0) = new_max;
        subgroup_needs_rescale = subgroup_any_less(old_max, new_max);
      }

      // Choose one UE8M0 exponent for the panel. fmax also handles an
      // all-masked panel without a separate branch on the critical path.
      // (A fixed max can lie below the panel max: x up to 96, which the caller checks.)
      float const x = float(panel_max - new_max);
      float const et = sycl::floor(sycl::fmax(x - 1.5849625f, -100.f));
      if constexpr (FixedMax::value) {
        // The direct conversion skips an int / byte / word round trip. et is an integer in [-100, 96] in a pass the
        // caller accepts; the bound keeps the conversion defined in a pass it will reject.
        p_scale[0] = p_scale[1] = static_cast<uint8_t>(sycl::fmin(et, 128.f) + 127.f);
      } else {
        p_scale[0] = p_scale[1] = static_cast<uint8_t>(int(et) + 127);
      }
      FragSPartialRow tS_partial_sum;
      clear(tS_partial_sum);  // The native ones-dot sums the packed P payload.
      using Packed = sage_v3_online_p_mxfp4::PackedE2M1PReorder::Mode02Output;
      if constexpr (FixedMax::value) {
        // With a fixed max the chain reads the raw scores with the constant (152 + 8 (et + new_max)) / 256, a BF16
        // value because new_max is an integer.
        sage_v3_online_p_mxfp4::bf16s_exp_pack_rows_raw(
            scores, (152.f + 8.f * (et + float(new_max))) / 256.f, float(qk_scale) / 32.f,
            [&](auto row_pair, Packed const& packed) { pack_pair(row_pair, packed); });
      } else {
        // Centre in score space before the BF16 affine exp chain. Its bias
        // then stays O(1), including for large positive or negative logits.
        sage_v3_online_p_mxfp4::bf16s_exp_pack_rows(
            scores, (152.f + 8.f * (et - x)) / 256.f,
            float(qk_scale) / 32.f, row_max,
            [&](auto row_pair, Packed const& packed) { pack_pair(row_pair, packed); });
      }
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
      return cute::make_tuple(rescale, tS_partial_sum, subgroup_needs_rescale);
#else
      return cute::make_tuple(rescale, tS_partial_sum);
#endif
    } else {
    constexpr int kPScaleRows = SG_P;
    constexpr int kPScaleGroups = ceil_div(SG_PV_D, int(GROUP_K));
    static_assert(kPScaleGroups == 2);
    static_assert(PScaleCount == kPScaleGroups);
    static_assert(decltype(tA_max.size())::value == 1);
    static_assert(std::is_same_v<ElementScaleP, cutlass::float_ue8m0_t>);

    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    float const kNoScore =
        cutlass::platform::numeric_limits<float>::lowest();
#if defined(SAGE_V3_ONLINE_P_NO_GROUP_SCALE_INVALID) || \
    defined(SAGE_V3_ONLINE_P_K64_SHARED_SCALE)
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(
        tS, sycl::maximum<void>{});
    float const owned_group_max[2] = {
        float(tS_bmax(0)), float(tS_bmax(0))};
#elif defined(SAGE_V3_ONLINE_P_REGION_REDUCE)
    float owned_group_max[2] = {kNoScore, kNoScore};
    cute::for_each(cute::make_seq<kPScaleRows>{}, [&](auto row_c) {
      constexpr int row = decltype(row_c)::value;
      float max0 = sycl::fmax(kNoScore, sycl::fmax(float(tS(row)), float(tS(16 + row))));
      float max1 = sycl::fmax(kNoScore, sycl::fmax(float(tS(32 + row)), float(tS(48 + row))));
      sage_v3_online_p_mxfp4::FusedRegionSubgroupMax2::reduce(max0, max1);
      if (int(sg.get_local_id()) == row) { owned_group_max[0] = max0; owned_group_max[1] = max1; }
    });
#else
    using RowMaxVector = intel::vector_t<float, kPScaleRows>;
    RowMaxVector group_score_max0;
    RowMaxVector group_score_max1;
    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kPScaleRows; ++row) {
      group_score_max0[row] = sycl::fmax(
          kNoScore, sycl::fmax(float(tS(row)), float(tS(16 + row))));
      group_score_max1[row] = sycl::fmax(
          kNoScore, sycl::fmax(float(tS(32 + row)), float(tS(48 + row))));
    }

    // Reduce the two K=32 maxima for all 16 rows together. This avoids the
    // independent 32-scalar subgroup reductions while preserving the exact
    // two-max Online-P basis.
    CUTLASS_PRAGMA_UNROLL
    for (int mask = 1; mask < intel::sg_size; mask <<= 1) {
      RowMaxVector const peer0 =
          sycl::permute_group_by_xor(sg, group_score_max0, mask);
      RowMaxVector const peer1 =
          sycl::permute_group_by_xor(sg, group_score_max1, mask);
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kPScaleRows; ++row) {
        group_score_max0[row] =
            sycl::fmax(group_score_max0[row], peer0[row]);
        group_score_max1[row] =
            sycl::fmax(group_score_max1[row], peer1[row]);
      }
    }

    int const lane_row = int(sg.get_local_id());
    float const owned_group_max[2] = {
        group_score_max0[lane_row], group_score_max1[lane_row]};
#endif
    ElementS const block_score_max = ElementS(sycl::fmax(
        owned_group_max[0], owned_group_max[1]));
    ElementS const old_max = tA_max(0);
#if defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_BASIS)
    bool const history_valid = old_max > ElementS(kNoScore);
    ElementS const new_max = history_valid
        ? old_max
        : qk_scale * block_score_max + ElementS(120);
#elif defined(SAGE_V3_ONLINE_P_INTEGER_ANCHOR)
    bool const history_valid = old_max > ElementS(kNoScore);
    ElementS const panel_anchor =
        sycl::ceil(qk_scale * block_score_max);
    ElementS const new_max =
        history_valid ? sycl::max(old_max, panel_anchor) : panel_anchor;
#elif defined(SAGE_V3_ONLINE_P_HEADROOM_ANCHOR)
    bool const history_valid = old_max > ElementS(kNoScore);
    ElementS const panel_max = qk_scale * block_score_max;
    ElementS const new_max =
        !history_valid || panel_max > old_max + ElementS(8)
        ? panel_max
        : old_max;
#else
    ElementS const panel_max = qk_scale * block_score_max;
    ElementS const new_max =
        panel_max > old_max + ElementS(DEEPSYMM_SAGE_V3_PURE_LAZY_TAU)
            ? panel_max : old_max;
#endif
#if defined(SAGE_V3_PROBE_NO_HISTORY)
    uint32_t const subgroup_needs_rescale = 0;
#elif defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_BASIS)
    uint32_t const subgroup_needs_rescale = 0;
#elif defined(SAGE_V3_ONLINE_P_HEADROOM_ANCHOR)
    uint32_t const subgroup_needs_rescale =
        sycl::any_of_group(sg, history_valid && new_max != old_max) ? 1u : 0u;
#endif
    FragARow rescale;
#if defined(SAGE_V3_PROBE_NO_HISTORY)
    rescale(0) = ElementS(1);
#elif defined(SAGE_V3_ONLINE_P_FAKE_HISTORY_RESCALE_INVALID)
    rescale(0) = ElementS(1);
#elif defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_BASIS)
    rescale(0) = ElementS(1);
#elif defined(SAGE_V3_ONLINE_P_LAZY_HISTORY_RESCALE)
    uint32_t const subgroup_needs_rescale =
        sycl::any_of_group(sg, new_max != old_max) ? 1u : 0u;
    rescale(0) = ElementS(1);
    if (subgroup_needs_rescale) {
      rescale(0) = lazy_history_exp(old_max - new_max);
    }
#elif defined(SAGE_V3_ONLINE_P_DEFER_HISTORY_EXP)
    rescale(0) = ElementS(1);
#elif defined(SAGE_V3_ONLINE_P_INTEGER_ANCHOR)
    rescale(0) = history_valid
        ? sycl::ldexp(ElementS(1), int(old_max - new_max))
        : ElementS(1);
#elif defined(SAGE_V3_ONLINE_P_HEADROOM_ANCHOR)
    rescale(0) = ElementS(1);
    if (subgroup_needs_rescale) {
      rescale(0) = sycl::native::exp2(old_max - new_max);
    }
#elif defined(SAGE_V3_ROUND2_COMBINED_HISTORY_RARE)
    // Delay the history EXP until the existing output-rebase rare branch.
    rescale(0) = old_max - new_max;
#elif defined(SAGE_V3_APPROX_HISTORY_INT)
    rescale(0) = history_schraudolph_exact_zero(old_max - new_max);
#elif defined(SAGE_V3_TRY61_INLINE_HISTORY_EXP)
    rescale(0) = inline_history_exp(old_max - new_max);
#else
    rescale(0) = sycl::native::exp2(old_max - new_max);
#endif
#if defined(SAGE_V3_TRY60_EARLY_HISTORY_EXP)
    // Pin the single history EXP before the independent probability
    // integer-convert/packing region.  This tests latency hiding between
    // instructions that may share dispatch arbitration without changing the
    // Online-P recurrence or the probability approximation.
    ElementS pinned_rescale;
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile ("{\n"
                  ".decl SV3_HIST_IN v_type=G type=F num_elts=16 alias=<%1,0>\n"
                  ".decl SV3_HIST_OUT v_type=G type=F num_elts=16 alias=<%0,0>\n"
                  "mov (M1,16) SV3_HIST_OUT(0,0)<1> SV3_HIST_IN(0,0)<1;1,0>\n"
                  "}\n"
                  : "=rw"(pinned_rescale) : "rw"(rescale(0)));
#else
    pinned_rescale = rescale(0);
#endif
    rescale(0) = pinned_rescale;
#endif
    tA_max(0) = new_max;
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
#if !defined(SAGE_V3_PROBE_NO_HISTORY) && \
    !defined(SAGE_V3_ONLINE_P_LAZY_HISTORY_RESCALE) && \
    !defined(SAGE_V3_ONLINE_P_HEADROOM_ANCHOR) && \
    !defined(SAGE_V3_ONLINE_P_FIXED_REFERENCE_BASIS)
#if defined(SAGE_V3_ONLINE_P_INTEGER_ANCHOR)
    uint32_t const subgroup_needs_rescale =
        sycl::any_of_group(
            sg,
            history_valid &&
                new_max != old_max)
        ? 1u : 0u;
#else
    uint32_t const subgroup_needs_rescale =
        subgroup_any_less(old_max, new_max);
#endif
#endif
#endif

#if defined(SAGE_V3_ONLINE_P_NO_GROUP_SCALE_INVALID)
    float reciprocal_scale[2] = {1.0f, 1.0f};
    p_scale[0] = 1.0f;
    p_scale[1] = 1.0f;
#elif defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
    // Since Online-P probabilities are in [0, 1], use one fixed E2M1 scale:
    // scale=0.25 and payload=4*P. The factor four is folded into exp2 below.
    p_scale[0] = p_scale[1] = 0.25f;
#elif defined(SAGE_V3_ONLINE_P_K64_SHARED_SCALE)
#if defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
    float reciprocal_exponent[2];
#elif defined(SAGE_V3_ONLINE_P_LDEXP_NORMALIZE)
    int reciprocal_exponent[2];
#elif defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE)
    // Fold log2(1/scale) into the running-max subtrahend consumed by
    // the exp2 argument, so the existing per-element mad absorbs the whole
    // P normalization and all 64 normalize multiplies disappear. The E2M1
    // scale is UE8M0, so log2(1/scale) is an exact integer and the fold is
    // numerically identical to the multiply it replaces.
    float maxbias_reciprocal_exponent;
    float maxbias_denominator_fix;
#else
    float reciprocal_scale[2];
#endif
#if defined(SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE)
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK) && \
    defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE) && \
    defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
    // Same clamped UE8M0 exponent as fast_e2m1_scale_clamped, expressed
    // in FP32 so the fused running bias reuses -scale_exponent.
    float const scale_exponent = sycl::clamp(
        sycl::ceil(float(qk_scale) * owned_group_max[0] -
                   float(new_max) - 0x1.4ae00ep+1f),
        -127.0f, 127.0f);
    uint8_t const scale_byte =
        static_cast<uint8_t>(scale_exponent + 127.0f);
    sage_v3_online_p_mxfp4::DirectUE8M0Scale const direct{
        scale_byte, static_cast<uint8_t>(254u - scale_byte)};
#else
    auto const direct =
        sage_v3_online_p_mxfp4::fast_e2m1_scale_clamped(
            float(qk_scale) * owned_group_max[0] - float(new_max));
#endif
#elif defined(SAGE_V3_ONLINE_P_FAST_FIXED_REFERENCE_SCALE_SAFE)
    auto const direct =
        sage_v3_online_p_mxfp4::fast_fixed_reference_e2m1_scale_safe(
            float(qk_scale) * owned_group_max[0] - float(new_max));
#elif defined(SAGE_V3_ONLINE_P_FAST_FIXED_REFERENCE_SCALE_CLAMPED)
    auto const direct =
        sage_v3_online_p_mxfp4::fast_fixed_reference_e2m1_scale_clamped(
            float(qk_scale) * owned_group_max[0] - float(new_max));
#elif defined(SAGE_V3_ONLINE_P_FAST_FIXED_REFERENCE_SCALE)
    auto const direct =
        sage_v3_online_p_mxfp4::fast_fixed_reference_e2m1_scale(
            float(qk_scale) * owned_group_max[0] - float(new_max));
#else
    auto const direct = sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
        float(qk_scale) * owned_group_max[0] - float(new_max),
        owned_group_max[0] > kNoScore);
#endif
#if defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
    p_scale[0] = p_scale[1] = direct.scale;
#else
    p_scale[0] = p_scale[1] = float(ElementScaleP::bitcast(direct.scale));
#endif
#if defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
    reciprocal_exponent[0] = reciprocal_exponent[1] =
        float(int(direct.reciprocal) - 127);
#elif defined(SAGE_V3_ONLINE_P_LDEXP_NORMALIZE)
    reciprocal_exponent[0] = reciprocal_exponent[1] =
        int(direct.reciprocal) - 127;
#elif defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE)
#if defined(SAGE_V3_PROBE_MAXBIAS_CONST)
    // Diagnostic only: identical instruction count and dependency structure to
    // Try 40 except the bias no longer depends on the E2M1 scale computation.
    // Isolates critical-path cost from issue cost. Output is invalid.
    maxbias_reciprocal_exponent = 2.0f;
    maxbias_denominator_fix = 0.25f;
#else
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK) && \
    defined(SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE) && \
    defined(SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES)
    maxbias_reciprocal_exponent = -scale_exponent;
#else
    maxbias_reciprocal_exponent = float(int(direct.reciprocal) - 127);
#endif
    // Recovers the unnormalized row sum for the denominator recurrence, which
    // must stay in the true-probability basis.
    maxbias_denominator_fix =
        float(ElementScaleP::bitcast(direct.scale));
#endif
#else
    reciprocal_scale[0] = reciprocal_scale[1] =
        float(ElementScaleP::bitcast(direct.reciprocal));
#endif
#else
    float reciprocal_scale[2];
    // Directly form each row's two E2M1 scales before exp2. The reciprocal is
    // used only for the P payload, not the denominator recurrence.
    CUTLASS_PRAGMA_UNROLL
    for (int group = 0; group < kPScaleGroups; ++group) {
      auto const direct =
          sage_v3_online_p_mxfp4::direct_e2m1_ue8m0_scale(
              float(qk_scale) * owned_group_max[group] - float(new_max),
              owned_group_max[group] > kNoScore);
      p_scale[group] = float(ElementScaleP::bitcast(direct.scale));
      reciprocal_scale[group] =
          float(ElementScaleP::bitcast(direct.reciprocal));
    }
#endif

#if defined(SAGE_V3_ONLINE_P_PAIR_PACK)
    // Produce, sum, normalize, and pack one pair at a time. The pack call
    // consumes exactly the normalized pair, giving the compiler only natural
    // producer-consumer dependencies and eliminating both later full scans.
    FragSPartialRow tS_partial_sum;
#if defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE)
    // Both hardware EXP and the fused ALU producer must use the normalized
    // basis. Apply the bias before constructing the Schraudolph constants.
    // Restore the persistent running maximum after packing below.
    tA_max(0) = new_max - maxbias_reciprocal_exponent;
#endif
#if defined(SAGE_V3_ONLINE_P_HYBRID_EXP_FUSED)
    // exp2(q*S - m) via Schraudolph is bitcast(int(2^23*(q*S - m + 127 - C))).
    // Distributing 2^23 lets the existing per-element mad carry the whole
    // affine part, leaving only the convert. With max-bias normalization the
    // subtrahend also depends on the current panel's P scale.
    ElementS const qk_scale_schraudolph = qk_scale * ElementS(128.0f);
    FragARow tA_max_schraudolph;
    tA_max_schraudolph(0) =
      tA_max(0) * ElementS(128.0f) - ElementS(1064866805.0f / 65536.0f);
#endif
#if defined(SAGE_V3_ONLINE_P_DIRECT_HALF_EXP)
    ElementS const half_qscale = qk_scale * ElementS(1024.0f);
    FragARow half_bias;
    half_bias(0) = ElementS((1064866805.0 - 112.0 * 8388608.0) / 8192.0) -
        tA_max(0) * ElementS(1024.0f);
    cute::for_each(cute::make_seq<8>{}, [&](auto p) {
      constexpr int row = 2 * decltype(p)::value;
      uint32_t packed;
      sage_v3_online_p_mxfp4::PackedE2M1PReorder::pack_half_exp_pair<row>(
          half_qscale, group_broadcast(sg, half_bias(0), row),
          group_broadcast(sg, half_bias(0), row + 1),
          tS(row), tS(16 + row), tS(32 + row), tS(48 + row),
          tS(row + 1), tS(17 + row), tS(33 + row), tS(49 + row),
          tS_partial_sum(row), tS_partial_sum(row + 1), packed);
      pack_pair(p, packed);
    });
#else
#if defined(SAGE_V3_STAGED_HYBRID)
#if defined(SAGE_V3_FUSED_DWORD_EXP_PACK) && \
    defined(SAGE_V3_ONLINE_P_HYBRID_EXP_FUSED) && \
    defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE) && \
    defined(SAGE_V3_TRY58_ONES_DENOMINATOR) && \
    defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
    if constexpr (!CachedKV && !CausalMask && DTiles == 1 && BlockScale) {
      static_assert(VTiles == 1 && SG_P == 16 &&
                    decltype(tS.size())::value == 64,
                    "Fused DWORD packing requires SIMD16 N64 QK-C");
      // The native packed-P denominator sums the quantized payload, not
      // tS_partial_sum. No FP32 probability fragment is materialized here.
      clear(tS_partial_sum);
      cute::for_each(cute::make_seq<8>{}, [&](auto pair_c) {
        constexpr int row = 2 * decltype(pair_c)::value;
        using Packer = sage_v3_online_p_mxfp4::PackedE2M1PReorder;
        typename Packer::Mode02Output packed;
        Packer::pack_dword_exp_pair<row>(
            qk_scale_schraudolph, tA_max_schraudolph(0),
            tS(row), tS(16 + row), tS(32 + row), tS(48 + row),
            tS(row + 1), tS(17 + row), tS(33 + row),
            tS(49 + row), packed);
        pack_pair(pair_c, packed);
      });
    } else
#endif
    {
    constexpr int kStagedMathUnits =
        SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS;
    static_assert(kStagedMathUnits >= 0 && kStagedMathUnits < 32,
                  "Staged producer requires at least one INT unit");
    // Issue one selected set of hardware-EXP producers.
#if defined(SAGE_V3_STAGED_HYBRID_TWO_WAVE)
    // Cross the two row-pair halves so that each EXP burst is followed by the
    // independent INT producers from the other half.  EXP and INT still take
    // turns at their shared arbiter, but the INT window can cover EXP result
    // latency without immediately consuming either half.
    cute::for_each(cute::make_seq<4>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = staged_probability_exp(
              qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0));
          tS(i1) = staged_probability_exp(
              qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1));
        }
      });
    });
    cute::for_each(cute::make_seq<4>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = 4 + decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (!use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i0) -
              broadcast<0>(tA_max_schraudolph, tS, i0));
          tS(i1) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i1) -
              broadcast<0>(tA_max_schraudolph, tS, i1));
        }
      });
    });
    cute::for_each(cute::make_seq<4>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = 4 + decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = staged_probability_exp(
              qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0));
          tS(i1) = staged_probability_exp(
              qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1));
        }
      });
    });
    cute::for_each(cute::make_seq<4>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (!use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i0) -
              broadcast<0>(tA_max_schraudolph, tS, i0));
          tS(i1) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i1) -
              broadcast<0>(tA_max_schraudolph, tS, i1));
        }
      });
    });
#else
    // Issue all selected hardware-EXP producers before the INT window.
    cute::for_each(cute::make_seq<8>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = staged_probability_exp(
              qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0));
          tS(i1) = staged_probability_exp(
              qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1));
        }
      });
    });
    // Fill the shared-arbiter window with all remaining INT producers.
    cute::for_each(cute::make_seq<8>{}, [&](auto pair_c) {
      cute::for_each(cute::make_seq<4>{}, [&](auto stripe_c) {
        constexpr int pair = decltype(pair_c)::value;
        constexpr int stripe = decltype(stripe_c)::value;
        constexpr int unit = pair * 4 + stripe;
        constexpr bool use_math =
            ((unit * kStagedMathUnits) % 32) < kStagedMathUnits;
        if constexpr (!use_math) {
          constexpr int i0 = stripe * 16 + pair * 2;
          constexpr int i1 = i0 + 1;
          tS(i0) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i0) -
              broadcast<0>(tA_max_schraudolph, tS, i0));
          tS(i1) = schraudolph_saturating_bits(
              qk_scale_schraudolph * tS(i1) -
              broadcast<0>(tA_max_schraudolph, tS, i1));
        }
      });
    });
#endif
    // Phase 3: consume both producer stages only after the INT window.
    cute::for_each(cute::make_seq<8>{}, [&](auto pair_c) {
      constexpr int pair = decltype(pair_c)::value;
      constexpr int row0 = pair * 2;
      constexpr int row1 = row0 + 1;
      tS_partial_sum(row0) =
          ((tS(row0) + tS(16 + row0)) + tS(32 + row0)) + tS(48 + row0);
      tS_partial_sum(row1) =
          ((tS(row1) + tS(16 + row1)) + tS(32 + row1)) + tS(48 + row1);
      pack_pair(pair_c);
    });
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int pair_step = 0; pair_step < 8; ++pair_step) {
#if defined(SAGE_V3_ONLINE_P_PAIR_ORDER_HALF_INTERLEAVE)
      int const pair = pair_step / 2 + 4 * (pair_step % 2);
#else
      int const pair = pair_step;
#endif
#if defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
      int const row0 = pair * 2;
      int const row1 = row0 + 1;
      float const reciprocal_exponent_row0 =
          sycl::select_from_group(sg, reciprocal_exponent[0], row0);
      float const reciprocal_exponent_row1 =
          sycl::select_from_group(sg, reciprocal_exponent[0], row1);
#endif
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 4; ++stripe) {
        int const i0 = stripe * 16 + pair * 2;
        int const i1 = i0 + 1;
#if defined(SAGE_V3_ROUND2_VECTOR_PAIR_PRODUCER)
        sycl::float2 const shifted{
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0),
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1)};
        sycl::float2 const probability = sycl::native::exp2(shifted);
        tS(i0) = probability[0];
        tS(i1) = probability[1];
#else
#if defined(SAGE_V3_PROBE_FAKE_EXP)
        // Keep every QK score live through P conversion while removing the
        // transcendental cost. The bounded linear surrogate is deliberately
        // invalid as softmax, but remains finite and score-dependent so the
        // compiler cannot constant-fold away QK or the P-packing bridge.
        ElementS const shifted0 =
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0);
        ElementS const shifted1 =
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1);
        tS(i0) = sycl::clamp(
            ElementS(1) + ElementS(0.125f) * shifted0,
            ElementS(0), ElementS(1));
        tS(i1) = sycl::clamp(
            ElementS(1) + ElementS(0.125f) * shifted1,
            ElementS(0), ElementS(1));
#elif defined(SAGE_V3_ONLINE_P_HYBRID_EXP_SPLIT)
        // Pipe load-balancing rather than substitution: route a fixed subset of
        // the 64 probabilities through the ALU polynomial and the remainder
        // through the extended-math unit, so the two pipelines can overlap.
        // `stripe` is a fully unrolled constant, so the branch is resolved at
        // compile time and each element keeps exactly one producer.
        {
#if defined(SAGE_V3_ONLINE_P_HYBRID_EXP_FUSED)
          // The Schraudolph scale and bias are folded into the mad the exp
          // argument already needs, so an ALU element costs one extra
          // instruction (the float-to-int convert) rather than three.
          if (SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_PREDICATE) {
            tS(i0) = sycl::native::exp2(
                qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0));
            tS(i1) = sycl::native::exp2(
                qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1));
          } else {
#if defined(SAGE_V3_ONLINE_P_HYBRID_EXP_VSAT)
            tS(i0) = schraudolph_saturating_bits(
                qk_scale_schraudolph * tS(i0) -
                broadcast<0>(tA_max_schraudolph, tS, i0));
            tS(i1) = schraudolph_saturating_bits(
                qk_scale_schraudolph * tS(i1) -
                broadcast<0>(tA_max_schraudolph, tS, i1));
#elif defined(SAGE_V3_ONLINE_P_HYBRID_EXP_USAT)
            // Scores far below the running max drive the biased argument
            // negative, which a signed convert would bitcast into a huge
            // negative float and propagate as NaN. A saturating unsigned
            // convert flushes those to zero, which is the correct exp2
            // underflow result, without spending a separate clamp.
            tS(i0) = sycl::bit_cast<float>(uint32_t(sycl::max(
                qk_scale_schraudolph * tS(i0) -
                    broadcast<0>(tA_max_schraudolph, tS, i0),
                ElementS(0))));
            tS(i1) = sycl::bit_cast<float>(uint32_t(sycl::max(
                qk_scale_schraudolph * tS(i1) -
                    broadcast<0>(tA_max_schraudolph, tS, i1),
                ElementS(0))));
#else
            tS(i0) = sycl::bit_cast<float>(int(
                qk_scale_schraudolph * tS(i0) -
                broadcast<0>(tA_max_schraudolph, tS, i0)));
            tS(i1) = sycl::bit_cast<float>(int(
                qk_scale_schraudolph * tS(i1) -
                broadcast<0>(tA_max_schraudolph, tS, i1)));
#endif
          }
#else
          ElementS const arg0 =
              qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0);
          ElementS const arg1 =
              qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1);
          if (SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_PREDICATE) {
            tS(i0) = sycl::native::exp2(arg0);
            tS(i1) = sycl::native::exp2(arg1);
          } else {
            tS(i0) = fast_exp2_schraudolph(arg0);
            tS(i1) = fast_exp2_schraudolph(arg1);
          }
#endif
        }
#elif defined(SAGE_V3_ONLINE_P_HALF_EXP) || \
      defined(SAGE_V3_ONLINE_P_FAST_EXP_SCHRAUDOLPH) || \
      defined(SAGE_V3_ONLINE_P_FAST_EXP_POLY2)
        // ALU-only or reduced-precision exp2. The Online-P recurrence, the
        // 16-instruction contiguous PV BDPAS burst, and the E2M1 conversion
        // and packing bridge are all unchanged.
        tS(i0) = probability_exp2(
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0));
        tS(i1) = probability_exp2(
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1));
#else
        tS(i0) = sycl::native::exp2(
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
            + ElementS(2)
#elif defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
            + reciprocal_exponent_row0
#endif
        );
        tS(i1) = sycl::native::exp2(
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
            + ElementS(2)
#elif defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
            + reciprocal_exponent_row1
#endif
        );
#endif
#endif
      }
#if !defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
      int const row0 = pair * 2;
      int const row1 = row0 + 1;
#endif
      tS_partial_sum(row0) =
          ((tS(row0) + tS(16 + row0)) + tS(32 + row0)) + tS(48 + row0);
      tS_partial_sum(row1) =
          ((tS(row1) + tS(16 + row1)) + tS(32 + row1)) + tS(48 + row1);
#if defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
      float const scale_row0 =
          sycl::select_from_group(sg, p_scale[0], row0);
      float const scale_row1 =
          sycl::select_from_group(sg, p_scale[0], row1);
      tS_partial_sum(row0) *= scale_row0;
      tS_partial_sum(row1) *= scale_row1;
#endif
#if !defined(SAGE_V3_ONLINE_P_NO_NORMALIZE_INVALID) && \
    !defined(SAGE_V3_ONLINE_P_NO_GROUP_SCALE_INVALID) && \
    !defined(SAGE_V3_ONLINE_P_FIXED_PMAX1) && \
    !defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE) && \
    !defined(SAGE_V3_ONLINE_P_FOLD_RECIPROCAL_EXP)
#if defined(SAGE_V3_ONLINE_P_FUSED_NORMALIZE_PACK)
      float const reciprocal_for_pack_row0 =
          sycl::select_from_group(sg, reciprocal_scale[0], row0);
      float const reciprocal_for_pack_row1 =
          sycl::select_from_group(sg, reciprocal_scale[0], row1);
#elif defined(SAGE_V3_ONLINE_P_LDEXP_NORMALIZE)
      int const reciprocal_exponent_row0 =
          sycl::select_from_group(sg, reciprocal_exponent[0], row0);
      int const reciprocal_exponent_row1 =
          sycl::select_from_group(sg, reciprocal_exponent[0], row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 4; ++stripe) {
        int const i0 = stripe * 16 + row0;
        int const i1 = i0 + 1;
        tS(i0) = sycl::ldexp(tS(i0), reciprocal_exponent_row0);
        tS(i1) = sycl::ldexp(tS(i1), reciprocal_exponent_row1);
      }
#elif defined(SAGE_V3_ONLINE_P_K64_DEDUP_RECIPROCAL)
      static_assert(
          PScaleCount == 2,
          "K64 reciprocal deduplication expects the two scale slots");
      float const reciprocal_row0 =
          sycl::select_from_group(sg, reciprocal_scale[0], row0);
      float const reciprocal_row1 =
          sycl::select_from_group(sg, reciprocal_scale[0], row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 4; ++stripe) {
        int const i0 = stripe * 16 + row0;
        int const i1 = i0 + 1;
        tS(i0) *= reciprocal_row0;
        tS(i1) *= reciprocal_row1;
      }
#else
      float const reciprocal0_row0 =
          sycl::select_from_group(sg, reciprocal_scale[0], row0);
      float const reciprocal0_row1 =
          sycl::select_from_group(sg, reciprocal_scale[0], row1);
      float const reciprocal1_row0 =
          sycl::select_from_group(sg, reciprocal_scale[1], row0);
      float const reciprocal1_row1 =
          sycl::select_from_group(sg, reciprocal_scale[1], row1);
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 4; ++stripe) {
        int const i0 = stripe * 16 + row0;
        int const i1 = i0 + 1;
#if defined(SAGE_V3_ROUND2_VECTOR_PAIR_PRODUCER)
        sycl::float2 const probability{tS(i0), tS(i1)};
        sycl::float2 const reciprocal{
            stripe < 2 ? reciprocal0_row0 : reciprocal1_row0,
            stripe < 2 ? reciprocal0_row1 : reciprocal1_row1};
        sycl::float2 const normalized = probability * reciprocal;
        tS(i0) = normalized[0];
        tS(i1) = normalized[1];
#else
        tS(i0) *= stripe < 2 ? reciprocal0_row0 : reciprocal1_row0;
        tS(i1) *= stripe < 2 ? reciprocal0_row1 : reciprocal1_row1;
#endif
      }
#endif
#endif
      cute::for_each(cute::make_seq<8>{}, [&](auto p) {
        if (pair == decltype(p)::value) {
#if defined(SAGE_V3_ONLINE_P_FUSED_NORMALIZE_PACK)
          pack_pair(p, reciprocal_for_pack_row0, reciprocal_for_pack_row1);
#else
          pack_pair(p);
#endif
        }
      });
    }
#endif // SAGE_V3_STAGED_HYBRID
#endif // SAGE_V3_ONLINE_P_DIRECT_HALF_EXP
#if defined(SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE)
    tA_max(0) = new_max;
    // tS now holds P/scale, so the row sums are in the scaled basis. Restore
    // the true-probability basis the denominator recurrence expects.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < decltype(tS_partial_sum.size())::value; ++i) {
      tS_partial_sum(i) *=
          group_broadcast(sg, maxbias_denominator_fix, i);
    }
#endif
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); ++i) {
      tS(i) = sycl::native::exp2(
          qk_scale * tS(i) - broadcast<0>(tA_max, tS, i));
    }
    auto tS_partial_sum =
        reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});

    CUTLASS_PRAGMA_UNROLL
    for (int row = 0; row < kPScaleRows; ++row) {
      float const reciprocal0 =
          sycl::select_from_group(sg, reciprocal_scale[0], row);
      float const reciprocal1 =
          sycl::select_from_group(sg, reciprocal_scale[1], row);
      tS(row) *= reciprocal0;
      tS(16 + row) *= reciprocal0;
      tS(32 + row) *= reciprocal1;
      tS(48 + row) *= reciprocal1;
    }
#endif

#if defined(SAGE_V3_ONLINE_P_DEFER_HISTORY_EXP)
    rescale(0) = sycl::native::exp2(old_max - new_max);
#endif
    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
    if constexpr (!kSumDivVT) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; ++i) {
        tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) +
                    tS_partial_sum(i)
#if defined(SAGE_V3_ONLINE_P_FIXED_PMAX1)
                        * ElementS(0.25f)
#endif
                    ;
      }
    }
#if defined(SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE)
    return cute::make_tuple(rescale, tS_partial_sum, subgroup_needs_rescale);
#else
    return cute::make_tuple(rescale, tS_partial_sum);
#endif
    }
  }
#endif

  CUTLASS_DEVICE
  auto
  softmax(FragS          & tS,        // Softmax src/dst block
          FragARow       & tA_max,    // Softmax row-wise max accumulator
          FragSPartialRow& tA_sum,    // Softmax row-wise partial sum (per-lane)
          ElementS         qk_scale) {//  Q*K scale fold with original scale
    return softmax(tS, tA_max, tA_sum, qk_scale, [](auto) {});
  }

  template <class PackPair>
  CUTLASS_DEVICE
  auto
  softmax(FragS          & tS,
          FragARow       & tA_max,
          FragSPartialRow& tA_sum,
          ElementS         qk_scale,
          PackPair       && pack_pair) {
#if defined(SAGE_V3_PURE_MXFP4) && !defined(SAGE_V3_PURE_MXFP4_FUSED)
    // MXFP4-PV study: E2M1 P cannot use the fixed-bias scheme (payloads are
    // bounded by E2M1 max=6 and the +8 headroom would overflow), so P is
    // amax-quantized per K=32 group after softmax and cross-K-block
    // alignment moves to the accumulator via a running max (the validated
    // all-MXFP4 scheme from example 52).
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});
    FragARow rescale;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS new_max = sycl::max(tA_max(i), qk_scale * tS_bmax(i));
      rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
      tA_max(i) = new_max;
    }
#else
    // Per-panel max keeps the E4M3 P payload in range.  P =
    // exp2(qk_scale*S - m_k + 8)
    // stays within E4M3 range because m_k is this block's own max.  The
    // cross-block alignment factor 2^m_k is folded into the UE8M0 P-scale
    // fragment (payload*scale = 2^(qk_scale*S + 8) exactly), so the PV
    // accumulator needs no per-block rescale; only the 16-value sum carries
    // the same factor.  A common power-of-two bias keeps intermediate
    // cross-panel sums finite; it is applied to both paths and cancels in
    // the final numerator/denominator ratio.  This retains m_k as the
    // panel-local max which bounds the E4M3 payload.
    constexpr int kBlockmaxAccumulationBias = 64;
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});
    FragARow rescale;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tA_max.size(); i++) {
      ElementS const m_k = qk_scale * tS_bmax(i);
      tA_max(i) = m_k;                    // this block's exponent reference
      // IMPORTANT: the PV accumulator's scale fragment converts 2^m_k to
      // UE8M0, which rounds UP to 2^ceil(m_k).  The sum factor must use the
      // SAME converted value, otherwise acc/sum carry different scales and
      // the output is off by 2^(ceil(m_k)-m_k) (measured 15.7% for row 0
      // with m=80.79 -> 2^0.21).  UE8M0(2^m_k) == 2^ceil(m_k), so build the
      // converted value directly with ldexp+ceil instead of the exp2 +
      // float->UE8M0->float round-trip. The common -64 exponent is also
      // used for tA_sum and therefore cancels in the epilogue. This avoids
      // FP32 overflow when S=256 accumulates several panels with m_k~80.
#if defined(SAGE_V3_POW2_SCALE_BITS)
      int const exponent =
          static_cast<int>(sycl::ceil(m_k)) - kBlockmaxAccumulationBias;
      uint32_t bits;
      if (exponent > 127) {
        bits = 0x7f800000u;
      } else if (exponent >= -126) {
        bits = uint32_t(exponent + 127) << 23;
      } else if (exponent >= -149) {
        bits = uint32_t(1) << uint32_t(exponent + 149);
      } else {
        bits = 0;
      }
      rescale(i) = sycl::bit_cast<ElementS>(bits);
#else
      rescale(i) = sycl::ldexp(
          ElementS(1), static_cast<int>(sycl::ceil(m_k)) - kBlockmaxAccumulationBias);
#endif
    }
#endif

    /* Scale S and subtract maxima, then exponentiate */
#if defined(SAGE_V3_PURE_MXFP4) && !defined(SAGE_V3_PURE_MXFP4_FUSED)
    // MXFP4-PV: no +8 payload bias (E2M1 max=6 cannot hold exp2(x+8));
    // P is amax-quantized after exponentiation instead.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(qk_scale * tS(i) - broadcast<0>(tA_max, tS, i));
    }
#elif defined(SAGE_V3_PURE_MXFP4_FUSED)
    // Fused E2M1 quantization: the +2 shift (x4) keeps the panel-max
    // payloads <= 4.0 <= E2M1 max=6 (the x4 cancels in the epilogue ratio),
    // so no amax pass is needed — the scale fragment carries 2^ceil(m_k)
    // like the E4M3 fixed-bias scheme.
#if defined(SAGE_V3_P_PACK_EXP_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_INTERLEAVE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE)
    static_assert(decltype(tS.size())::value == 64);
#if defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE)
    decltype(reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{}))
        tS_partial_sum;
#endif
    CUTLASS_PRAGMA_UNROLL
    for (int pair_step = 0; pair_step < 8; ++pair_step) {
#if defined(SAGE_V3_P_PAIR_ORDER_HALF_INTERLEAVE)
      int const pair = (pair_step / 2) + 4 * (pair_step % 2);
#else
      int const pair = pair_step;
#endif
      CUTLASS_PRAGMA_UNROLL
      for (int stripe = 0; stripe < 4; ++stripe) {
        int const i0 = stripe * 16 + pair * 2;
        int const i1 = i0 + 1;
#if defined(SAGE_V3_P_PACK_VECTOR_EXP2)
        sycl::float2 const shifted{
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0) +
                ElementS(2),
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1) +
                ElementS(2)};
        sycl::float2 const exponent = sycl::native::exp2(shifted);
        tS(i0) = exponent[0];
        tS(i1) = exponent[1];
#else
        tS(i0) = sycl::native::exp2(
            qk_scale * tS(i0) - broadcast<0>(tA_max, tS, i0) +
            ElementS(2));
        tS(i1) = sycl::native::exp2(
            qk_scale * tS(i1) - broadcast<0>(tA_max, tS, i1) +
            ElementS(2));
#endif
      }
#if defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE)
      int const row0 = pair * 2;
      int const row1 = row0 + 1;
      tS_partial_sum(row0) =
          ((tS(row0) + tS(16 + row0)) + tS(32 + row0)) + tS(48 + row0);
      tS_partial_sum(row1) =
          ((tS(row1) + tS(16 + row1)) + tS(32 + row1)) + tS(48 + row1);
#endif
      cute::for_each(cute::make_seq<8>{}, [&](auto p) {
        if (pair == decltype(p)::value) {
          pack_pair(p);
        }
      });
#if defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE) || \
    defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE)
      int const row0 = pair * 2;
      int const row1 = row0 + 1;
      tS_partial_sum(row0) =
          ((tS(row0) + tS(16 + row0)) + tS(32 + row0)) + tS(48 + row0);
      tS_partial_sum(row1) =
          ((tS(row1) + tS(16 + row1)) + tS(32 + row1)) + tS(48 + row1);
#endif
    }
#elif !defined(DISABLE_SAGE_V3_OPT_SM1_FUSE_EXP)
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(qk_scale * tS(i) - broadcast<0>(tA_max, tS, i) + ElementS(2));
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = qk_scale * tS(i) - broadcast<0>(tA_max, tS, i) + ElementS(2);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(tS(i));
    }
#endif
#elif !defined(DISABLE_SAGE_V3_OPT_SM1_FUSE_EXP)
    // SM-1: consume each scaled score immediately.  This shortens the source
    // temporary's lifetime without changing the expression or the reduction.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(qk_scale * tS(i) - broadcast<0>(tA_max, tS, i) + ElementS(8));
    }
#else
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = qk_scale * tS(i) - broadcast<0>(tA_max, tS, i) + ElementS(8);
    }

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++) {
      tS(i) = sycl::native::exp2(tS(i));
    }
#endif

    /* Per-lane vertical partial sum (deferred horizontal reduction) */
#if !defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE) && \
    !defined(SAGE_V3_P_PACK_EXP_SUM_INTERLEAVE_NOGATE) && \
    !defined(SAGE_V3_P_PACK_EXP_SUM_BEFORE_PACK_NOGATE)
    auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tS, sycl::plus<void>{});
#endif

    constexpr int kSumSize = decltype(tA_sum.size())::value;
    constexpr bool kSumDivVT = (kSumSize % VTiles == 0);

    // When tA_sum.size() does not divide VTiles (e.g. decode with q=1),
    // rescale + accumulate sums once here instead of fusing per VTile.
    if constexpr (!kSumDivVT) {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kSumSize; i++) {
#if defined(SAGE_V3_PURE_MXFP4) && !defined(SAGE_V3_PURE_MXFP4_FUSED)
        // MXFP4-PV: running-max domain — the accumulated sum is rescaled by
        // the same factor as the O accumulator, then the new partial adds.
        tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
#else
        tA_sum(i) = tA_sum(i) + tS_partial_sum(i) * group_broadcast(sg, rescale(0), i);
#endif
      }
    }

    return cute::make_tuple(rescale, tS_partial_sum);
  }
};


template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE
constexpr auto
get_sg_layout_pv(SGLayoutQK const&)
{
  return make_layout(
    get<0>(SGLayoutQK{}),
    Layout<_1, _0>{},
    get<1>(SGLayoutQK{})
  );
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp,
          typename WGTileQK,
          typename SGLayoutQK,
          typename TileV>
CUTLASS_HOST_DEVICE
constexpr auto
get_tiled_mma_pv(MMAOp const&, WGTileQK const& wg_tile_qk, SGLayoutQK const& sg_layout_qk, TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}),
                "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

} // namespace sage_v3_online_p::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
