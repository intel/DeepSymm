/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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
 * Fork of sycl-tla's cutlass::mha::collective::FMHAFwdMainloop.
 * Re-synced against v0.1.0_next (2026-09-03): subgroup_any_less-based
 * conditional rescale, causal barrier_scope (ScopeSubgroup instead of
 * disabling split barriers), IsLastBlock remainder-tile peeling, and
 * preload_v software pipelining. NOT ported: the preload_k + gemm_qk_wide_b
 * DPAS packing trick (needs GPU validation before porting; also gated off
 * upstream for BlockScale kernels like this one).
 *
 **************************************************************************************************/


#pragma once

#include <array>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "cute/util/xe_split_barrier.hpp"
#include "flash_attention_v2/collective/mha_fwd_mainloop.hpp"

#include "../common/schraudolph_exp2.hpp"

namespace deep_symm::mxfp8_detail {

using namespace cute;
using cutlass::mha::XeDefault;

struct MXFP8OnesDenominator {
  using Op = XE_BDPAS_TT<8, float, cutlass::float_e4m3_t>;
  using D = typename Op::DVector;
  using A = typename Op::AVector;
  using B = intel::uchar32;
  using S = intel::vector_t<uint8_t, 4>;

  CUTE_DEVICE static void initialize_ones(B& ones, S& scale) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm volatile("{\n"
                 ".decl ONE v_type=G type=UD num_elts=128 alias=<%0,0>\n"
                 ".decl OS v_type=G type=UD num_elts=16 alias=<%1,0>\n"
                 "mov (M1_NM,16) ONE(0,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(1,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(2,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(3,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(4,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(5,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(6,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) ONE(7,0)<1> 0x38383838:ud\n"
                 "mov (M1_NM,16) OS(0,0)<1> 0x7f7f7f7f:ud\n"
                 "}\n"
                 : "=rw"(ones), "=rw"(scale));
#else
    CUTE_INVALID_CONTROL_PATH("MXFP8 ones denominator requires Intel Xe");
#endif
  }
};

// Schraudolph 2^x evaluated directly in the FP16 bit
// domain, fused into the P -> E4M3 coalesced reorder.  The stock path is
//   mov.sat f->ud (Schraudolph FP32 bits) ; mov f->hf ; fcvt hf->hf8
// = 64 + 64 + 32 instructions per 16x64 trip.  Here the caller leaves the
// affine Schraudolph argument x*2^10 + B16 in FP32 (same per-element mad) and
// the stage writes trunc(sat(.)) as UW straight into the packed HF staging
// registers, so the f->hf moves disappear (64 + 32).  B16 = (1064866805 -
// 112*2^23)/2^13 + 0.5 = 15301.123: identical to RNE(f32 bits -> f16) of the
// stock path up to exact ties; E4M3 rounding (fcvt) is unchanged.
struct Schraudolph16E4M3Reorder {
  using CoalescedStage = intel::half4;

  // Same packed-HF stage layout as the stock coalesced path (words 0-15 =
  // src0, words 16-31 = src1), written by the shared FP16-domain convert.
  CUTE_DEVICE static void
  reorder_stage(float const& src0, float const& src1, float const& src2, float const& src3,
                CoalescedStage& dst) {
    deep_symm::exp2_detail::schraudolph16_saturating_hf4(src0, src1, src2, src3, dst);
  }

  CUTE_DEVICE static void
  reorder_pack(CoalescedStage const& src, intel::uchar4& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm ("{\n"
         ".decl S16_OUT_B v_type=G type=B num_elts=64 alias=<%0,0>\n"
         ".decl S16_TMP_HF v_type=G type=HF num_elts=64 alias=<%1,0>\n"
         "fcvt (M1_NM, 32) S16_OUT_B(0,0)<1>  S16_TMP_HF(0,0)<1;1,0>\n"
         "fcvt (M1_NM, 32) S16_OUT_B(0,32)<1> S16_TMP_HF(1,0)<1;1,0>\n"
         "}\n"
         : "=rw"(dst)
         : "rw"(src));
#else
    CUTE_INVALID_CONTROL_PATH("Schraudolph16 reorder requires Intel Xe");
#endif
  }

  // Same src-value -> dst-value mapping as cute::reorder_impl's coalesced path
  // for float -> float_e4m3_t; static_asserts keep it on that path.
  template <class TS, class TP>
  CUTE_DEVICE static void apply(TS const& src, TP& dst) {
    using _SG = intel::_SGSize;
    auto slayout = project_strides(src.tv_layout());
    auto dlayout = project_strides(dst.tv_layout());
    using SL = decltype(slayout);
    constexpr int values = size(SL{}) / size<0>(SL{});
    static_assert(!(size(decltype(dst.layout()){}) > size(decltype(src.layout()){})),
                  "broadcasting reorder not supported");
    auto rlayout = coalesce(composition(right_inverse(dlayout), slayout));
    auto vrlayout = composition(composition(Layout<Shape<_SG, Int<values>>, Stride<_0, _1>>{}, rlayout),
                                Layout<Shape<_1, Int<values>>, Stride<_0, _SG>>{});
    using DstStorage = cute::detail::CoalescedReorderDstStorage<cutlass::float_e4m3_t>;
    using ValueLayout = decltype(vrlayout);
    constexpr int packed = DstStorage::value;
    static_assert(packed == 4, "stage takes 4 FP32 values per E4M3 dword");
    static_assert(values % packed == 0, "whole chunks");
    static_assert(cute::detail::CoalescedReorderLayoutSupported<0, packed, values, ValueLayout>::value,
                  "P layout not coalescable");
    cute::detail::coalesced_reorder_staged<Schraudolph16E4M3Reorder, typename DstStorage::DRegister,
                                           packed, values, ValueLayout>(src, dst);
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool PagedKV_,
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
struct SageMXFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TensorK_cache_, class TensorV_cache_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_,
          class TiledCopyK_cache_, class TiledCopyV_cache_>
struct SageMXFwdMainloop<XeDefault<Stages>, CausalMask_, BlockScale_, F8kvF16mma_,
                         PerTensorScale_, PagedKV_, TiledMMAQK_, TiledMMAPV_, VTiles_,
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
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  using ElementQ = typename TensorQ::element_type;
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));
  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;
  // Native block-scaled (BDPAS) path = BlockScale without the fp16-register-dequant variant.
  static constexpr bool HardwareBlockScale = BlockScale && !F8kvF16mma;
  // Keep the alias for mainloop references. HardwareBlockScale is equivalent
  // to BlockScale when F8kvF16mma is false.
  static constexpr bool UseScale = HardwareBlockScale;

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
  // Indexed by key (mode 1); required by broadcast<1>.
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using FragSPartialRow =
      decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  // PagedKV and the runtime seq_len_kv_cache control the paged path.
  // The separate CachedKV path is disabled. This constant
  // keeps the (always-dead) cache branches below compiling until they are removed.
  static constexpr bool CachedKV = false;
  static constexpr bool PagedKV = PagedKV_;
  static constexpr bool AlignedHeadWindow = false;
  static constexpr bool BlhdGqa = false;
  static constexpr int kMaxBlock2DRows = (1 << 24) - 1;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});
  static constexpr int kMaxHeadSizeQK = VTiles * BLK_V;

  static_assert((VTiles * BLK_V) % BLK_QK_D == 0,
                "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile");
  static constexpr int DTiles = VTiles * BLK_V / BLK_QK_D;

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
  using ElementScaleP = cute::conditional_t<UseScale, ElementScaleV, DefScaleType>;

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    int const* ptr_page_table = nullptr;
    int page_size = 0;
    int const* num_pages_per_seq = nullptr;
    // Type-only P-scale pointer. The value is always null: the GEMM2 path uses a
    // null-scale atom, and upstream KernelArguments no longer exposes scaleP.
    ElementScaleV const* scaleP = nullptr;
    int max_seq_kv_rows = 0;
    int page_pool_rows = 0;
  };

  // Kernel-facing parameters
  using Params = Arguments;

  // SLM data
  struct SharedStorage {};

  Params params;
  FragARow tS_true;

  //
  // Methods
  //

  SageMXFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq,
                  args.scaleP};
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

  template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false, typename QVCoord>
  CUTLASS_DEVICE
  void
  operator()(TensorQ2D const& Q_2D,     // (q,d)
             TensorK2D const& K_2D,     // (k,d)
             TensorV2D const& V_2D,     // (d,k)
             FragA          & tArA,     // Output accumulator (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPartialRow& tA_sum,   // Softmax row-wise partial sum (per-lane)
             QVCoord          blk_qv,   // WG tile indices: (Q,V)
             int              blk_k0,   // K block range: [K0,K1)
             int              blk_k1,
             int              total_blk, // Total # of K blocks
             int              prefetch_k1, // WG-wide K-block bound for prefetch
             int              thr_id,
             int              seq_len,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
             int              q_pos_base = 0,         // Tile-row offset of this block (unused by SA MX)
             int              gqa_fusion_q_per_head = 0,
             TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
             TensorV_cache2D const& V_cache_2D = TensorV_cache2D{},
             float            scale_k = 1.0f,
             float            scale_v = 1.0f,
             float            scale_q = 1.0f,
             TensorScaleQ2D    const& scaleQ = TensorScaleQ2D{},
             TensorScaleK2D    const& scaleK = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV = TensorScaleV2D{},
             TensorScaleV2D    const& scaleP = TensorScaleV2D{},   // type-only P-scale view
             TensorScaleK2D    const& scaleK_cache = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV_cache = TensorScaleV2D{},
             bool              compute_sg_active = true) {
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
    auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});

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
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                              // (k,d,K)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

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
    TiledMMAQK mma_qk{};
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

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
    auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0));

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0));

    /* Create TiledCopy objects for prefetches */
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    constexpr bool kAllSGsPrefetch = (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
    int const prefetch_thr_id = kAllSGsPrefetch ? thr_id : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);
    auto prefetch_k_cache = make_block_2d_prefetch(copy_k_cache);
    auto prefetch_v_cache = make_block_2d_prefetch(copy_v_cache);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
    auto pKgK_cache = prefetch_k_cache.get_slice(thr_id).partition_S(gK_cache);
    auto pVgV_cache = prefetch_v_cache.get_slice(thr_id).partition_S(gV_cache_split);
    const auto subgroup_id = thr_id / intel::sg_size;
    bool const prefetch_sg_active = kAllSGsPrefetch || (subgroup_id < RegularKVPrefetchSGs);

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (UseScale) {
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
      if constexpr (UseScale) {
        // Keep the P-scale copy context type-compatible with the V scale path,
        // but GEMM2 below substitutes a null-scale atom and never loads scaleP.
        auto scale_copy_P = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(
                                                      scaleP, 0, 0, blk_k1);
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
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

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    int kblocks_cache = ceil_div(seq_len_kv_cache, get<1>(TileShapeQK{}));
    constexpr int kv_stride = get<1>(TileShapeQK{});

    if (blk_k0 == 0) {
      clear(tArA);
      fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
      fill(tS_true, cutlass::platform::numeric_limits<ElementA>::lowest());
      clear(tA_sum);
    }

    using Denom = MXFP8OnesDenominator;
    static_assert(
        UseScale &&
        is_same_v<typename TiledMMAPV::ValTypeA, cutlass::float_e4m3_t>);
    constexpr int kDenomAtoms = decltype(size<1>(tArP.shape()))::value;
    static_assert(decltype(tA_sum.size())::value == kDenomAtoms * 8);
    typename Denom::B denominator_ones;
    typename Denom::S denominator_ones_scale;
    Denom::initialize_ones(denominator_ones, denominator_ones_scale);
    std::array<typename Denom::D, kDenomAtoms> denominator_acc;
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < kDenomAtoms; ++m) {
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 8; ++row) {
        denominator_acc[m][row] = tA_sum(m * 8 + row) * 16.0f;
      }
    }

    /* Preload + reorder Q once; reused across all K iterations. */
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      copy(copy_q, tQgQ(_,_,_,D), tQrQ);
      reorder(tQrQ, tSrQ_arr[D]);
    }

    /* 2D block descriptors for the K/V load + prefetch pipelines: the payloads
       are stepped by one KV tile per iteration instead of recomputing the
       addresses from the coordinate tensors. The deltas are logical tile
       coordinates; the copy traits map them onto the 2D block X/Y axes. */
    auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
    auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_,_,_,0,D));
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,0));
    }
    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_,_,_,0));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_,_,_,0));

    using PreparedK_cache_t = decltype(prepare_payloads(copy_k_cache, tKgK_cache(_,_,_,0,0)));
    using PreparedV_cache_t = decltype(prepare_payloads(copy_v_cache, tVgV_cache(_,_,_,0,0)));
    std::array<PreparedK_cache_t, DTiles> prepared_k_cache;
    std::array<PreparedV_cache_t, VTiles> prepared_v_cache;
    if constexpr (CachedKV && !PagedKV) {
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        prepared_k_cache[D] = prepare_payloads(copy_k_cache, tKgK_cache(_,_,_,0,D));
      }
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        prepared_v_cache[VV] = prepare_payloads(copy_v_cache, tVgV_cache(_,_,_,VV,0));
      }
      if (blk_k0 > 0) {
        int const delta = blk_k0 * kv_stride;
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) prepared_k_cache[D] += k_seq_delta(delta);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) prepared_v_cache[VV] += v_seq_delta(delta);
      }
    }

    int const k_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache) - kblocks_cache;
    if (k_start > 0) {
      int const delta = k_start * kv_stride;
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) prepared_k[D] += k_seq_delta(delta);
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) prepared_v[VV] += v_seq_delta(delta);
      if (prefetch_sg_active) {
        prepared_pk += k_seq_delta(delta);
        prepared_pv += v_seq_delta(delta);
      }
    }

    /* Upfront K/V prefetch for the new-KV segment. */
    if constexpr (!DisableKVPrefetch) {
      if (prefetch_k1 > kblocks_cache && prefetch_sg_active) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(kv_stride);
        }
        if constexpr (!DisableVPrefetch) {
          CUTLASS_PRAGMA_UNROLL
          for (int K = 0; K < Stages; K++) {
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(kv_stride);
          }
        }
      }
    }
    if constexpr (CachedKV) {
      for (int D = 0; D < size<4>(pKgK_cache); D++) {
        CUTLASS_PRAGMA_UNROLL
        for (int K = 0; K < Stages; K++) {
          int logical_k = blk_k0 + K;
          if (logical_k < kblocks_cache) {
            if constexpr (PagedKV) {
              prefetch(prefetch_k_cache,
                       pKgK_cache(_,_,_,get_physical_k_tile(logical_k, l_coord, seq_len_kv_cache),D));
            } else {
              prefetch(prefetch_k_cache, pKgK_cache(_,_,_,logical_k,D));
            }
          }
        }
      }
    }

    auto prefetch_next_regular_kv = [&]() {
      if constexpr (!DisableVPrefetch) {
        prefetch(prefetch_v, prepared_pv);
        prepared_pv += v_seq_delta(kv_stride);
      }
      prefetch(prefetch_k, prepared_pk);
      prepared_pk += k_seq_delta(kv_stride);
    };

    if (!compute_sg_active) {
      if constexpr (!DisableKVPrefetch) {
        for (int K = blk_k0; K < prefetch_k1; K++) {
#if not defined(SYCLTLA_TARGET_XESIM)
          barrier_arrive(ScopeSubgroup);
#endif
          if (prefetch_sg_active) {
            prefetch_next_regular_kv();
          }
#if not defined(SYCLTLA_TARGET_XESIM)
          barrier_wait(ScopeSubgroup);
#endif
        }
      }
      return;
    }

    if constexpr (UseScale) {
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

    /* scaleQ only depends on (q_coord, l_coord, D), so hoist it out of the K
       loop the same way Q itself is hoisted. */
    auto scaleQ_arr_ctx = [&]() {
      if constexpr (UseScale) {
        using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragScaleQ_t, DTiles> arr{};
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        const int q_coord_sc = get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
        copy_iter_scaleQ.data().coord_ = {q_coord_sc, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), arr[D]);
        }
        return arr;
      } else {
        return cute::tuple<>{};
      }
    }();

    constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                             / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;

    // Matches upstream's is_any_of_v<ElementQ, e4m3, e5m2> gate: P and V share
    // the same quantized operand format on this path.
    constexpr bool preload_v = cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t, cutlass::float_e5m2_t>;

    /* Main loop body */
    auto mainloop_body = [&](auto cached_k, auto is_last_block, int K,
                             auto& copy_k_cur, auto& copy_v_cur,
                             auto& prefetch_v_cur, auto& tKgK_cur,
                             auto& tVgV_cur, auto& pVgV_cur) {
#if not defined(SYCLTLA_TARGET_XESIM)
      /* Split barrier to keep threads together; causal K-block counts are
         subgroup-divergent, so only sync within the subgroup then. */
      // GRF-resident K/V: each subgroup owns its operands, so a workgroup-wide
      // barrier is not required. Subgroup scope lets the resident subgroups
      // drift and overlap softmax with MMA.
      constexpr auto barrier_scope = ScopeSubgroup;
      barrier_arrive(barrier_scope);
#endif
      constexpr bool is_cache = decltype(cached_k)::value;
      constexpr bool IsLastBlock = decltype(is_last_block)::value;

      int k_idx;
      if constexpr (is_cache) {
        k_idx = K;
        if constexpr (PagedKV) {
          k_idx = get_physical_k_tile(K, l_coord, seq_len_kv_cache);
        }
      } else {
        k_idx = K - kblocks_cache;
      }

      /* Load+reorder V[vv] into tArV; shared by the preload_v pipeline (issued
         ahead of the softmax) and the non-preload in-loop path below. */
      auto load_v = [&](int vv) {
        if constexpr (is_cache) {
          if constexpr (!PagedKV) {
            copy(copy_v_cache, prepared_v_cache[vv], tVrV);
            prepared_v_cache[vv] += v_seq_delta(kv_stride);
          } else {
            copy(copy_v_cur, tVgV_cur(_,_,_,vv,k_idx), tVrV);
          }
        } else {
          copy(copy_v, prepared_v[vv], tVrV);
          prepared_v[vv] += v_seq_delta(kv_stride);
        }
        reorder(tVrV, tArV);
      };

      /* V prefetch for a later iteration */
      if constexpr (!is_cache && !DisableKVPrefetch && !DisableVPrefetch) {
        if (prefetch_sg_active) {
          prefetch(prefetch_v, prepared_pv);
          prepared_pv += v_seq_delta(kv_stride);
        }
      }

      /* GEMM 1: S = K * Q */
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (is_cache) {
          if constexpr (!PagedKV) {
            copy(copy_k_cache, prepared_k_cache[D], tKrK);
            prepared_k_cache[D] += k_seq_delta(kv_stride);
          } else {
            copy(copy_k_cur, tKgK_cur(_,_,_,k_idx,D), tKrK);
          }
        } else {
          copy(copy_k, prepared_k[D], tKrK);
          prepared_k[D] += k_seq_delta(kv_stride);
        }
        reorder(tKrK, tSrK);

        if constexpr (UseScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          const int k_coord = K * BLK_K + (subgroup_id % ATOM_K)  * SG_K;

          auto& tiled_copy_scaleK = get<0>(get<1>(scale_context_qk));
          auto  copy_iter_scaleK = get<1>(get<1>(scale_context_qk));
          auto  fragment_scaleK = get<2>(get<1>(scale_context_qk));
          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
          using scaleQSize = decltype(size(fragment_scaleQ_d));
          using scaleKSize = decltype(size(fragment_scaleK));

          Tensor scaleQ_view = make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrQ.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_q = make_zip_tensor(tSrQ_arr[D], scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
          auto zipped_k = make_zip_tensor(tSrK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

          copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};

          copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), fragment_scaleK);

          if (D == 0) {
            cute::gemm(mma_qk.without_acc(), zipped_q, zipped_k, tSrS);
          } else {
            cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
          }
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tSrK, scale_k);
          }
          auto const& tSrQ_d = tSrQ_arr[D];
          if (D == 0) {
            cute::gemm(mma_qk.without_acc(), tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 1; k < kAtomsPerD; k++) {
              cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
            }
          } else {
            cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
          }
        }
      }

      /* K prefetch for a later iteration */
      if constexpr (!is_cache && !DisableKVPrefetch) {
        if (prefetch_sg_active) {
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(kv_stride);
        }
      }

      /* Cache V prefetch (still on the legacy coordinate path) */
      if constexpr (is_cache) {
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          prefetch(prefetch_v_cache, pVgV_cache(_,_,_,VV,k_idx));
        }
      }
      // Prefetch V scale
      if constexpr (UseScale) {
        auto& tiled_prefetch_scaleV = get<0>(get<2>(scale_context_pv));
        auto  prefetch_iter_scaleV = get<1>(get<2>(scale_context_pv));
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, K - kblocks_cache));
        }
      }
      /* Causal masking - only in non-cache mode; only possible on this
         invocation's last K tile, so IsLastBlock compiles it out elsewhere. */
      if constexpr (!is_cache && CausalMask && IsLastBlock) {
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
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            // get<1>(cS_thread(i)) is the new-KV-local column; add seq_len_kv_cache
            // to get the logical full-sequence column coordinate.
            int col_idx = get<1>(cS_thread(i)) + seq_len_kv_cache;
            if (col_idx - seq_len_kv_cache - full_tile_offset > row_idx - discard_seq_coord) {
              tSrS(i) = ElementS(-INFINITY);
            }
          }
        }
      }
      /* k masking for remainder tiles (cache and new); only possible on this
         invocation's last K tile of each segment, so IsLastBlock compiles it
         out elsewhere for the new-KV segment. */
      if constexpr (IsLastBlock || is_cache) {
        int seq_len_new = seq_len - seq_len_kv_cache;
        bool check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        bool check_remainder_k_cache = CachedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);
        bool has_remainder = is_cache
            ? (check_remainder_k_cache && K == kblocks_cache - 1)
            : (check_remainder_k && K == total_blk - 1);
        if (has_remainder) {
          int seq_bound = is_cache ? seq_len_kv_cache : seq_len_new;
          FragSCol k_rem_mask;
          // Use logical tile index to compute k_val, so the mask is correct even
          // when PagedKV is enabled (k_idx is physical in that case).
          int logical_k_tile = is_cache ? K : (K - kblocks_cache);
          int k_val = get<0>(tKgK_cur(0,0,0,logical_k_tile,0));
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_bound) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }

      // Keep each V tile's scales live across softmax instead of loading
      // them immediately before the dependent PV instructions.
      auto v_scale_fragments = [&]() {
        if constexpr (UseScale && !FP4Input) {
          auto& scale_copy_V = get<1>(scale_context_pv);
          auto copy_iter_scaleV = get<1>(scale_copy_V);
          using FragmentScaleV =
              cute::remove_cvref_t<decltype(get<2>(scale_copy_V))>;
          std::array<FragmentScaleV, VTiles> fragments;
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; ++VV) {
            const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V +
                                (subgroup_id % ATOM_V) * SG_V;
            copy_iter_scaleV.data().coord_ = {v_coord, 0, l_coord};
            copy(get<0>(scale_copy_V), copy_iter_scaleV(_, _, _, K),
                 fragments[VV]);
          }
          return fragments;
        } else {
          return cute::tuple<>{};
        }
      }();

      // Preload V[0] here so its load+reorder latency hides behind the
      // softmax passes below (independent of V).
      if constexpr (preload_v) {
        load_v(0);
      }

      /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
      auto [rescale, subgroup_needs_rescale] = softmax(tSrS, tA_max);
      bool const rescale_A = (K != blk_k0) && subgroup_needs_rescale;
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();

      /* Convert P to the GEMM2 A operand. */
      Schraudolph16E4M3Reorder::apply(tSrS, tArP);

      // Sum the exact packed P consumed by PV. Its hardware scale is one;
      // the dynamic row scale is already folded into the softmax anchor.
      for_each(make_seq<kDenomAtoms>{}, [&](auto m_c) {
        constexpr int m = decltype(m_c)::value;
        auto& d = denominator_acc[m];
        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int row = 0; row < 8; ++row) {
            constexpr int first_row = m * 8;
            d[row] *=
                group_broadcast(sg, rescale((first_row + row) / intel::sg_size),
                                (first_row + row) % intel::sg_size);
          }
        }
        for_each(
            make_seq<decltype(size<2>(tArP.shape()))::value>{}, [&](auto k_c) {
              auto p = recast<typename Denom::A>(tArP(_, m_c, k_c));
              Denom::Op::fma(d, p(0), denominator_ones, d, XeBdpasNullScale{},
                             denominator_ones_scale, 0, 0);
            });
      });

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      CUTLASS_PRAGMA_UNROLL
      for (int VV = 0; VV < VTiles; VV++) {
        if constexpr (!preload_v) {
          load_v(VV);
        }
        if (rescale_A) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tArA.size() / VTiles; i++)
            tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
        }
        if constexpr (UseScale && !FP4Input) {
          auto& fragment_scaleV = v_scale_fragments[VV];
          auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);

          using scaleVSize = decltype(size(fragment_scaleV));

          // A tag, not a numeric scale tensor: the atom emits a null SFA
          // operand, preserving the unit hardware scale without loading it.
          Tensor scaleP_view = make_tensor<XeBdpasNullScale>(
              make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{},
                          Stride<_0, _0, _0>{}));
          Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                           make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

          auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
          auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

          cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
        } else {
          if constexpr (F8kvF16mma) {
            dequantize(tArV, scale_v);
          }
          cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
        }

        // Pipeline: load the next VTile's V while this VTile's GEMM2 DPAS
        // chain is still in flight, instead of loading it up front serially.
        if constexpr (preload_v) {
          if (VV + 1 < VTiles) {
            load_v(VV + 1);
          }
        }
      }

      /* Cache K prefetch (still on the legacy coordinate path) */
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
      if constexpr (UseScale) {
        auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
        auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
        const int k_coord_next = (K_next-kblocks_cache) * BLK_K + (subgroup_id % ATOM_K) * SG_K;
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
#if not defined(SYCLTLA_TARGET_XESIM)
      barrier_wait(barrier_scope);
#endif
    };

    /* Main loop, blocked in k. The new-KV loop peels its last iteration so the
       causal/remainder masking (IsLastBlock) is compiled out everywhere else. */
    if constexpr (CachedKV) {
      for (int K = blk_k0; K < kblocks_cache; K++) {
        mainloop_body(std::bool_constant<true>{}, std::bool_constant<false>{}, K,
                      copy_k_cache, copy_v_cache,
                      prefetch_v_cache, tKgK_cache,
                      tVgV_cache, pVgV_cache);
      }
    }

    {
      int const new_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
      int K = new_start;
      for (; K < blk_k1 - 1; K++) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<false>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV);
      }
      if (K < blk_k1) {
        mainloop_body(std::bool_constant<false>{}, std::bool_constant<true>{}, K,
                      copy_k, copy_v,
                      prefetch_v, tKgK,
                      tVgV, pVgV);
      }
    }

    if constexpr (!DisableKVPrefetch) {
      for (int K = blk_k1; K < prefetch_k1; K++) {
#if not defined(SYCLTLA_TARGET_XESIM)
        // GRF-resident K/V: each subgroup owns its operands, so a workgroup-wide
      // barrier is not required. Subgroup scope lets the resident subgroups
      // drift and overlap softmax with MMA.
      constexpr auto barrier_scope = ScopeSubgroup;
        barrier_arrive(barrier_scope);
#endif
        if (prefetch_sg_active) {
          prefetch_next_regular_kv();
        }
#if not defined(SYCLTLA_TARGET_XESIM)
        barrier_wait(barrier_scope);
#endif
      }
    }
    // Each XMX row sum is replicated across SIMD16 columns; the epilogue
    // horizontally sums sixteen lane partials.
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < kDenomAtoms; ++m) {
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < 8; ++row) {
        tA_sum(m * 8 + row) = denominator_acc[m][row] * 0.0625f;
      }
    }
  }

  // Single step of blocked softmax. Returns the accumulator rescale factors and
  // a subgroup-uniform flag that is false when no lane produced a new row
  // maximum (letting the caller skip the numerator and denominator rescale).
  CUTLASS_DEVICE
  auto
  softmax(FragS    & tS,          // Softmax src/dst block
          FragSRow & tS_max) {    // Softmax row-wise max accumulator
    /* Compute row-wise maxima for this block */
    auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tS, sycl::maximum<void>{});

    FragSRow rescale;
    // subgroup_any_less() fuses the compare + cross-lane "any" into a single hardware
    // instruction (see upstream xe_fmha_fwd_mainloop.hpp), cheaper than a scalar OR
    // followed by a separate sycl::any_of_group() reduction.
    // Option A: dynamic per-row P scale folded into the softmax anchor.
    // The PV GEMM still consumes P with a UE8M0 scale of one, so P must stay
    // below the E4M3 max of 448.  Instead of a fixed max slack, choose a
    // per-row exponent e such that
    //     exp2(block_max - true_max - e) <= 448,
    // and use eff_max = true_max + e as the exponent anchor.  The payload is
    // then P / 2^e; the factor cancels between the PV accumulator and the row
    // sum, and LSE remains eff_max + log2(sum).  tS_true keeps the true
    // running max needed to choose e; tS_max becomes the effective anchor.
    // The effective anchor is monotonic, so the existing lazy rescale branch
    // still skips the 128-mul tArA rescale when it does not move.
    constexpr ElementS kLog2E4M3Max = ElementS(8.8f);  // log2(448), small margin
    constexpr ElementS kMinScaleExp = ElementS(-127.0f);
    constexpr ElementS kMaxScaleExp = ElementS(127.0f);
    uint32_t subgroup_needs_rescale = 0;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++) {
      ElementS const block_max = params.scale * tS_bmax(i);
      ElementS const true_max = sycl::max(tS_true(i), block_max);
      ElementS e = sycl::ceil(block_max - true_max - kLog2E4M3Max);
      e = sycl::max(e, kMinScaleExp);
      e = sycl::min(e, kMaxScaleExp);
      ElementS const eff_candidate = true_max + e;
      ElementS const eff_max = sycl::max(tS_max(i), eff_candidate);
      subgroup_needs_rescale |= cutlass::mha::collective::subgroup_any_less(tS_max(i), eff_max);
      rescale(i) = sycl::native::exp2(tS_max(i) - eff_max);
      tS_max(i) = eff_max;
      tS_true(i) = true_max;
    }

    /* Scale S and subtract maxima, then exponentiate. The Schraudolph form
       folds 2^23 into both the scale and the max bias, so the existing
       per-element mad carries the affine part and only a saturating
       float->uint convert remains (same trick as v3 pure / Try147). */
    // FP16-domain Schraudolph; the saturating convert happens in
    // Schraudolph16E4M3Reorder (tS keeps the affine argument in FP32).
    using namespace deep_symm::exp2_detail;
    ElementS const qk_scale_schraudolph = params.scale * ElementS(kSchraudolph16Scale);
    FragSRow tS_max_schraudolph;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS_max.size(); i++)
      tS_max_schraudolph(i) = tS_max(i) * ElementS(kSchraudolph16Scale) - ElementS(kSchraudolph16Bias);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tS.size(); i++)
      tS(i) = qk_scale_schraudolph * tS(i) - broadcast<0>(tS_max_schraudolph, tS, i);

    return cute::make_tuple(rescale, subgroup_needs_rescale);
  }
};

}  // namespace deep_symm::mxfp8_detail

/////////////////////////////////////////////////////////////////////////////////////////////////
