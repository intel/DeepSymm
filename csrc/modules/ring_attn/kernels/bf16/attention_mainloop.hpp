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
#include "flash_attention_v2/utils/mha_varlen.hpp"
#include "../common/schraudolph_exp2.hpp"

namespace cutlass::fmha {

template <int Stages>
class XeDefault {};  // Default FMHA mainloop, P in registers.

};  // namespace cutlass::fmha

namespace cutlass::fmha::collective {

using namespace cute;

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
uint32_t subgroup_any_less(float const& lhs, float const& rhs) {
    uint32_t result;
    asm("{\n"
        ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
        ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
        ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
        ".decl ANY_LESS v_type=P num_elts=16\n"
        "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
        "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
        "}\n"
        : "=rw"(result)
        : "rw"(lhs), "rw"(rhs));
    return result;
}
#else
CUTE_DEVICE
uint32_t subgroup_any_less(float const& /* lhs */, float const& /* rhs */) {
    CUTE_INVALID_CONTROL_PATH("subgroup_any_less requires Intel Xe SYCL device target");
}
#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool PagedKV_,
          class TiledMMAQK_,  // Tiling for Q*K GEMM
          class TiledMMAPV_,  // Tiling for P*V GEMM
          int VTiles_,        // # of tiles in V dimension
          class TensorQ_,     // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_ = void,  // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,  // Optional TiledCopy for loading K
          class TiledCopyV_ = void,  // Optional TiledCopy for loading V
          class TiledCopyK_cache_ = void,
          class TiledCopyV_cache_ = void>  // Optional TiledCopy for loading V_cache
struct FMHAFwdMainloop {
    static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool PagedKV_,
          class TiledMMAQK_,
          class TiledMMAPV_,
          int VTiles_,
          class TensorQ_,
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TensorK_cache_,
          class TensorV_cache_,
          class TiledCopyQ_,
          class TiledCopyK_,
          class TiledCopyV_,
          class TiledCopyK_cache_,
          class TiledCopyV_cache_>
struct FMHAFwdMainloop<XeDefault<Stages>,
                       CausalMask_,
                       BlockScale_,
                       F8kvF16mma_,
                       PerTensorScale_,
                       PagedKV_,
                       TiledMMAQK_,
                       TiledMMAPV_,
                       VTiles_,
                       TensorQ_,
                       TensorK_,
                       TensorV_,
                       TensorScaleQ_,
                       TensorScaleK_,
                       TensorScaleV_,
                       TensorK_cache_,
                       TensorV_cache_,
                       TiledCopyQ_,
                       TiledCopyK_,
                       TiledCopyV_,
                       TiledCopyK_cache_,
                       TiledCopyV_cache_> {
    //
    // Type Aliases
    //
    using TiledMMAQK = TiledMMAQK_;
    using TiledMMAPV = TiledMMAPV_;
    using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
    using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
    static constexpr int VTiles = VTiles_;
    static_assert((VTiles * decltype(get<1>(TileShapePV{}))::value) % decltype(get<2>(TileShapeQK{}))::value == 0,
                  "Head size (VTiles * PV N-tile) must be divisible by the QK K-tile (BLK_QK_D); "
                  "check the ShapeQK/ShapePV tile configuration for this head dimension.");
    static constexpr int DTiles = VTiles * decltype(get<1>(TileShapePV{}))::value / decltype(get<2>(TileShapeQK{}))::value;
    using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
    using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

    using TensorQ = TensorQ_;
    using TensorK = TensorK_;
    using TensorV = TensorV_;
    using ElementQ = typename TensorQ::element_type;
    static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
    using TensorQ2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_, _), 0)));
    using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_, _), 0)));
    using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_, _), 0)));
    static constexpr int kAtomsPerD =
        decltype(get<2>(TileShapeQK{}))::value / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;

    // Cross-iteration operand preloading is only suitable when both PV
    // operands are compact. In the mixed E4M3-QK/BF16-PV path, retaining a
    // BF16 V fragment across softmax/PV overlaps it with the FP32 S and O
    // accumulators and causes GRF spilling.
    static constexpr bool kNarrowPVOperands =
        sizeof_bits_v<typename TiledMMAPV::ValTypeA> <= 8 && sizeof_bits_v<typename TiledMMAPV::ValTypeB> <= 8;

    // TODO: remove these constraints like BlockScale and F8kvF16mma
    static constexpr bool preload_k = !BlockScale_ && !F8kvF16mma_ && is_void_v<TiledCopyK_> &&
        (!PagedKV_ || is_void_v<TiledCopyK_cache_>)&&sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8 && kNarrowPVOperands &&
        DTiles == 1 && (kAtomsPerD == 2 || kAtomsPerD == 4);

    using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{})), TiledCopyQ_>;
    using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
    using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
    static constexpr bool BlockScale = BlockScale_;
    static constexpr bool F8kvF16mma = F8kvF16mma_;
    static constexpr bool HardwareBlockScale = BlockScale && !F8kvF16mma;
    static constexpr bool HardwareBlockScalePV =
        HardwareBlockScale && cute::is_any_of_v<typename TensorV_::element_type, cute::float_e5m2_t, cute::float_e4m3_t>;
    static constexpr bool PerTensorScale = PerTensorScale_;

    // PerTensorScale covers the Q/K per-tensor quantization path as well as the
    // legacy Q/K/V FP8 path. V only needs a dequantization scale when it is
    // actually stored as FP8. A BF16 V tensor must not be multiplied by scale_v.
    static constexpr bool PerTensorScaleV =
        PerTensorScale && cute::is_any_of_v<typename TensorV_::element_type, cute::float_e5m2_t, cute::float_e4m3_t>;

    using TensorScaleQ = TensorScaleQ_;
    using TensorScaleK = TensorScaleK_;
    using TensorScaleV = TensorScaleV_;
    using TensorScaleQ2D = decltype(TensorScaleQ_{}(append<rank_v<TensorScaleQ_>>(make_coord(_, _), 0)));
    using TensorScaleK2D = decltype(TensorScaleK_{}(append<rank_v<TensorScaleK_>>(make_coord(_, _), 0)));
    using TensorScaleV2D = decltype(TensorScaleV_{}(append<rank_v<TensorScaleV_>>(make_coord(_, _), 0)));
    using TensorScaleP2D = TensorScaleV2D;
    using ElementScaleQ = typename TensorScaleQ::element_type;
    using ElementScaleK = typename TensorScaleK::element_type;
    using ElementScaleV = typename TensorScaleV::element_type;
    using StrideScaleQ = decltype(stride(TensorScaleQ{}));
    using StrideScaleK = decltype(stride(TensorScaleK{}));
    using StrideScaleV = decltype(stride(TensorScaleV{}));
    using TensorK_cache = TensorK_cache_;
    using TensorV_cache = TensorV_cache_;
    using TensorK_cache2D = decltype(TensorK_cache_{}(append<rank_v<TensorK_cache_>>(make_coord(_, _), 0)));
    using TensorV_cache2D = decltype(TensorV_cache_{}(append<rank_v<TensorV_cache_>>(make_coord(_, _), 0)));
    using TiledCopyK_cache =
        conditional_t<is_void_v<TiledCopyK_cache_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK_cache2D{})), TiledCopyK_cache_>;
    using TiledCopyV_cache =
        conditional_t<is_void_v<TiledCopyV_cache_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV_cache2D{})), TiledCopyV_cache_>;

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
    using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(make_identity_tensor(select<0, 1>(TiledMMA{}.tile_mnk()))));

    using FragS = FragC<TiledMMAQK>;
    using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
    using FragSPartialRow = decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}));
    using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
    using ElementS = typename TiledMMAQK::ValTypeD;

    using SingleFragA = FragC<TiledMMAPV>;                       // (atom val,q',v')
    using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;  // (atom val,q',v',VV)
    using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
    using ElementA = typename TiledMMAPV::ValTypeD;
    // Scaled 8-bit P: the exact exp2 can be replaced by a Schraudolph-style
    // integer exponentiation on the ALU pipe (see the softmax section below).
    // Block-scaled variants keep the native path because their P scale is
    // already folded into the block-scale epilogue.
    using ElementP = typename TiledMMAPV::ValTypeA;
    static constexpr bool UseSchraudolphExp2 = !BlockScale_ && sizeof_bits_v<ElementP> == 8;

    static constexpr bool CausalMask = CausalMask_;
    static constexpr bool PagedKV = PagedKV_;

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

    // Scale the online-softmax numerator P before converting it to the
    // low-precision operand used by the FP8 P*V MMA.
    //
    // P is in [0, 1]. Shifting the stored log2-domain maximum down by 8 makes
    // the existing exp2(score - max) produce P * 2^8. A block-scaled MMA
    // applies the reciprocal UE8M0 scale 2^-8; a per-tensor FP8 MMA retains
    // the factor in both its numerator and softmax denominator:
    //
    //   cast_fp8(P * 2^8) * 2^-8 ~= P
    //
    // The denominator is accumulated from P * 2^8 as well, so the epilogue
    // compensates by using 2^8 / sum instead of 1 / sum.
    static constexpr float kPQuantLog2Multiplier = 8.0f;
    static constexpr float kPQuantMultiplier = 0x1p8f;
    static constexpr float kPScale = 0x1p-8f;
    static constexpr bool ScalePBy256 = (HardwareBlockScalePV && !FP4Input) || PerTensorScaleV;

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

    CUTE_DEVICE
    static ElementS schraudolph_saturating_bits(ElementS x) {
        static_assert(std::is_same_v<ElementS, float>, "Schraudolph exp2 expects FP32 scores");
        return deep_symm::exp2_detail::schraudolph_saturating_bits(x);
    }

    CUTE_DEVICE
    static intel::vector_t<ElementS, 2> schraudolph_saturating_pair(ElementS x0, ElementS x1) {
        static_assert(std::is_same_v<ElementS, float>, "Schraudolph exp2 expects FP32 scores");
        return deep_symm::exp2_detail::schraudolph_saturating_bits_x2(x0, x1);
    }

    static constexpr Params to_underlying_arguments(Arguments const& args, void* /* workspace */) {
        constexpr double kLog2e = 1.4426950408889634074;  // log_2(e)
        ElementS val = args.scale * static_cast<ElementS>(kLog2e);
        return Params{val, args.ptr_page_table, args.page_size, args.num_pages_per_seq};
    }

    CUTLASS_HOST_DEVICE static bool can_implement(Arguments const& args) {
        if constexpr (PagedKV) {
            constexpr int kv_tile_size = get<1>(TileShapeQK{});
            return args.ptr_page_table != nullptr && args.page_size >= kv_tile_size && args.page_size % kv_tile_size == 0;
        }
        return true;
    }

    template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor>
    CUTE_DEVICE static constexpr void gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
        using MMAOp = typename TiledMMAQK::MMA_Op;
        using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
        using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
        using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
        using BWideVector = typename MMAOp::BWideVector;
        using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

        constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
        constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
        constexpr int Owner = NAtoms * (KAtom / 2);
        constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

        static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

        auto rB = recast<BWideVector>(B);
        for_each(make_seq<NAtoms>{}, [&](auto n) {
            for_each(make_seq<MAtoms>{}, [&](auto m) {
                auto rD = recast<DVector>(C(_, m, n));
                auto rA = recast<AVector>(A(_, m));
                auto rC = recast<CVector>(C(_, m, n));
                if constexpr (NoAcc) {
                    MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value]);
                } else {
                    MMAOp::template fma<BByteOffset>(rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
                }
            });
        });
    }

    CUTLASS_DEVICE
    int get_physical_k_tile(int K, int batch_offset, int tiles_per_page) {
        int page_idx;
        int tile_in_page;

        // Fast path for common paged-KV setups where tiles_per_page is power-of-two
        // (e.g. page_size=512, BLK_K=128 => tiles_per_page=4).
        if (tiles_per_page > 0 && (tiles_per_page & (tiles_per_page - 1)) == 0) {
            unsigned shift = static_cast<unsigned>(__builtin_ctz(static_cast<unsigned>(tiles_per_page)));
            page_idx = K >> shift;
            tile_in_page = K & (tiles_per_page - 1);
        } else {
            page_idx = K / tiles_per_page;
            tile_in_page = K % tiles_per_page;
        }

        return params.ptr_page_table[batch_offset + page_idx] * tiles_per_page + tile_in_page;
    }

    template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false, typename QVCoord>
    CUTLASS_DEVICE void operator()(TensorQ2D const& Q_2D,    // (q,d)
                                   TensorK2D const& K_2D,    // (k,d)
                                   TensorV2D const& V_2D,    // (d,k)
                                   FragA& tArA,              // Output accumulator (q,v)
                                   FragARow& tA_max,         // Softmax row-wise max accumulator
                                   FragSPartialRow& tA_sum,  // Softmax row-wise sum accumulator
                                   QVCoord blk_qv,           // WG tile indices: (Q,V)
                                   int blk_k0,               // K block range: [K0,K1)
                                   int blk_k1,
                                   int total_blk,    // Total # of K blocks
                                   int prefetch_k1,  // WG-wide K-block bound for prefetch
                                   int thr_id,
                                   int seq_len,
                                   int seq_len_kv_cache,
                                   int l_coord,
                                   int full_tile_offset,
                                   int discard_seq_coord,
                                   int q_pos_base = 0,  // Tile-row offset of this block (GQA fusion / spec-decode)
                                   int gqa_fusion_q_per_head = 0,
                                   TensorK_cache2D const& K_cache_2D = TensorK_cache2D{},
                                   TensorV_cache2D const& V_cache_2D = TensorV_cache2D{},
                                   float scale_k = 1.0f,
                                   float scale_v = 1.0f,
                                   float scale_q = 1.0f,
                                   TensorScaleQ2D const& scaleQ = TensorScaleQ2D{},
                                   TensorScaleK2D const& scaleK = TensorScaleK2D{},
                                   TensorScaleV2D const& scaleV = TensorScaleV2D{},
                                   TensorScaleP2D const& scaleP = TensorScaleP2D{},
                                   TensorScaleK2D const& scaleK_cache = TensorScaleK2D{},
                                   TensorScaleV2D const& scaleV_cache = TensorScaleV2D{},
                                   bool compute_sg_active = true,
                                   float const* score_correction = nullptr,
                                   int score_correction_stride_h = 0,
                                   int score_correction_head = 0,
                                   int score_correction_q_per_head = 0) {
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
        Tensor cQ = make_identity_tensor(Q_2D.shape());               // (q,d)
        Tensor cK = make_identity_tensor(K_2D.shape());               // (k,d)
        Tensor cV = make_identity_tensor(V_2D.shape());               // (v,k)
        Tensor cK_cache = make_identity_tensor(K_cache_2D.shape());   // (k,d)
        Tensor cV_cache = make_identity_tensor(V_cache_2D.shape());   // (v,k)
        Tensor cP = make_identity_tensor(take<0, 2>(TileShapeQK{}));  // (q,k)

        /* Partition global tensors into workgroup tiles */
        Tensor gQ = local_tile(cQ, TileShapeQK{}, append(blk_qv, _), Step<_1, X, _1>{});          // (q,d,D)
        Tensor gK = local_tile(cK, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});        // (k,d,K,D)
        Tensor gV = local_tile(cV, tile_shape_v, make_coord(get<1>(blk_qv), _));                  // (v,k,K)
        Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});  // (v,k,VV,K)

        auto tile_shape_k = make_shape(get<1>(TileShapeQK{}), get<2>(TileShapeQK{}) * C<DTiles>{});
        Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_, 0));                                  // (k,d,K)
        Tensor gK_cache = local_tile(cK_cache, TileShapeQK{}, make_coord(_, _, _), Step<X, _1, _1>{});        // (k,d,K,D)
        Tensor gV_cache = local_tile(cV_cache, tile_shape_v, make_coord(get<1>(blk_qv), _));                  // (v,k,K)
        Tensor gV_cache_split = local_tile(gV_cache, TileShapePV{}, make_coord(_, _, 0), Step<X, _1, _1>{});  // (v,k,VV,K)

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
        auto tQgQ = thr_copy_q.partition_S(gQ);        // (atom_val,q',d',D)
        auto tKgK = thr_copy_k.partition_S(gK);        // (atom_val,k',d',K,D)
        auto tVgV = thr_copy_v.partition_S(gV_split);  // (atom_val,v',k',VV,K)
        auto tKgK_cache = thr_copy_k_cache.partition_S(gK_cache);
        auto tVgV_cache = thr_copy_v_cache.partition_S(gV_cache_split);

        /* Create register fragments for MMA and copies */
        auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0));
        [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_, _, 0));
        std::array<decltype(tSrQ), DTiles> tSrQ_arr;

        auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_, _, 0, 0));
        auto tSrK = thr_mma_qk.partition_sg_fragment_B(gK(_, _, 0, 0));
        Tensor cK_mma = make_identity_tensor(select<1, 2>(TileShapeQK{}));
        auto tScK = thr_mma_qk.partition_B(cK_mma);

        auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
        auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

        auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_, _, 0, 0));
        auto tArV = thr_mma_pv.partition_sg_fragment_B(gV_split(_, _, 0, 0));
        Tensor cV_mma = make_identity_tensor(select<1, 2>(TileShapePV{}));
        auto tAcV = thr_mma_pv.partition_B(cV_mma);

        /* Create TiledCopy objects for prefetches */
        constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(SGPerWG::value));
        constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
        // When SGPerWG is already a power of two, every subgroup participates in the
        // block-2d prefetch, so the runtime guard below is statically true and must
        // fold away to avoid emitting divergent branches around the prefetch sends.
        constexpr bool kAllSGsPrefetch = (RegularKVPrefetchSGs == static_cast<int>(SGPerWG::value));
        int const prefetch_thr_id = kAllSGsPrefetch ? thr_id : (thr_id < RegularKVPrefetchThreads ? thr_id : 0);
        auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
        auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v, V_2D);
        auto prefetch_k_cache = make_block_2d_prefetch<RegularKVPrefetchSGs>(select<1, 2>(TileShapeQK{}), K_cache_2D);
        auto prefetch_v_cache = make_block_2d_prefetch<RegularKVPrefetchSGs>(select<1, 2>(TileShapePV{}), V_cache_2D);

        /* Partition global tensors for prefetch */
        auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
        auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV);
        auto pKgK_cache = prefetch_k_cache.get_slice(prefetch_thr_id).partition_S(gK_cache);
        auto pVgV_cache = prefetch_v_cache.get_slice(prefetch_thr_id).partition_S(gV_cache_split);
        const auto subgroup_id = thr_id / intel::sg_size;
        // Statically true when every subgroup prefetches (power-of-two SGPerWG); the
        // `||` short-circuits on the constant so the comparison is dropped entirely.
        bool const prefetch_sg_active = kAllSGsPrefetch || (subgroup_id < RegularKVPrefetchSGs);

        using ScaleCopyQK = void;
        using ScaleCopyPV = void;
        auto scale_context_qk = [&]() {
            if constexpr (HardwareBlockScale) {
                auto scale_copy_Q =
                    gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(scaleQ, 0, 0, size<4>(tKgK));
                auto scale_copy_K =
                    gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(scaleK, 0, 0, size<4>(tKgK));
                auto scale_prefetch_Q = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                    get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
                auto scale_prefetch_K = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                    get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
                auto scale_offsets_qk =
                    gemm::collective::make_scaled_offsets<decltype(size<1>(tSrQ.shape()))::value,
                                                          decltype(size<1>(tSrK.shape()))::value,
                                                          decltype(size<2>(tSrK.shape()))::value,
                                                          MMA_QK_D,
                                                          GROUP_K,
                                                          typename cute::remove_cvref_t<decltype(get<0>(scale_copy_Q))>::BlockShape,
                                                          typename cute::remove_cvref_t<decltype(get<0>(scale_copy_K))>::BlockShape>();
                return cute::make_tuple(scale_copy_Q, scale_copy_K, scale_prefetch_Q, scale_prefetch_K, scale_offsets_qk);
            } else {
                return cute::tuple<>{};
            }
        }();

        auto scale_context_pv = [&]() {
            if constexpr (HardwareBlockScalePV) {
                // P-scale is loaded from a dedicated global buffer via the
                // same copy path as V (built with the K extent blk_k1 so the iterator can be
                // sliced by K below). This mirrors scaleV -- the only mechanism breaks compiler's
                // uniform value optimization -- making compiler treat scale P as a non-uniform value,
                // then avoiding the per-bdpas mov broadcast produced for vectorizing scale P.
                auto scale_copy_P =
                    gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleP, SG_P, SG_PV_D, GROUP_K>(scaleP, 0, 0, blk_k1);
                auto scale_copy_V =
                    gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(scaleV, 0, 0, blk_k1);
                auto scale_prefetch_V = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                    get<0>(scale_copy_V), 0, l_coord, blk_k1);
                auto scale_offsets_pv =
                    gemm::collective::make_scaled_offsets<decltype(size<1>(tArP.shape()))::value,
                                                          decltype(size<1>(tArV.shape()))::value,
                                                          decltype(size<2>(tArV.shape()))::value,
                                                          MMA_PV_D,
                                                          GROUP_K,
                                                          typename cute::remove_cvref_t<decltype(get<0>(scale_copy_P))>::BlockShape,
                                                          typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
                return cute::make_tuple(scale_copy_P, scale_copy_V, scale_prefetch_V, scale_offsets_pv);
            } else {
                return cute::tuple<>{};
            }
        }();

        auto scale_context_qk_cache = [&]() {
            if constexpr (HardwareBlockScale && PagedKV) {
                auto scale_copy_K = gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
                    scaleK_cache, 0, 0, size<4>(tKgK));
                auto scale_prefetch_K = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                    get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
                return cute::make_tuple(cute::tuple<>{}, scale_copy_K, cute::tuple<>{}, scale_prefetch_K, cute::tuple<>{});
            } else {
                return cute::tuple<>{};
            }
        }();

        auto scale_context_pv_cache = [&]() {
            if constexpr (HardwareBlockScalePV && PagedKV) {
                auto scale_copy_V =
                    gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(scaleV_cache, 0, 0, blk_k1);
                auto scale_prefetch_V = gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                    get<0>(scale_copy_V), 0, l_coord, blk_k1);
                return cute::make_tuple(cute::tuple<>{}, scale_copy_V, scale_prefetch_V, cute::tuple<>{});
            } else {
                return cute::tuple<>{};
            }
        }();

        // ------
        // Kernel
        // ------

        /* Initialization steps for first block: Q/K prefetch, O init */
        /* TODO: limit D prefetch for large head size, and reorder K prefetches */
        using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_, _, _, 0, 0)));
        using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_, _, _, 0, 0)));
        std::array<PreparedK_t, DTiles> prepared_k;
        std::array<PreparedV_t, VTiles> prepared_v;

        auto k_seq_delta = [](auto n) { return make_coord(n, _0{}); };
        auto v_seq_delta = [](auto n) { return make_coord(_0{}, n); };

        constexpr int kv_stride = get<1>(TileShapeQK{});
        int kblocks_cache = ceil_div(seq_len_kv_cache, kv_stride);

        /* Preload + reorder Q once; reused across all K iterations. */
        CUTLASS_PRAGMA_UNROLL
        for (int d = 0; d < DTiles; d++) {
            copy(copy_q, tQgQ(_, _, _, d), tQrQ);
            reorder(tQrQ, tSrQ_arr[d]);
        }

        CUTLASS_PRAGMA_UNROLL
        for (int d = 0; d < DTiles; d++) {
            prepared_k[d] = prepare_payloads(copy_k, tKgK(_, _, _, 0, d));
        }
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
            prepared_v[VV] = prepare_payloads(copy_v, tVgV(_, _, _, VV, 0));
        }

        [[maybe_unused]] auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_, _, _, 0));
        [[maybe_unused]] auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_, _, _, 0));
        [[maybe_unused]] int const tiles_per_page = params.page_size / kv_stride;
        [[maybe_unused]] int const batch_offset =
            params.num_pages_per_seq ? params.num_pages_per_seq[l_coord] : l_coord * cute::ceil_div(seq_len_kv_cache, params.page_size);

        std::array<int, Stages> physical_k_tiles_cache{};
#ifdef PREFILL
        using PreparedK_cache_t = decltype(prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, 0, 0)));
        std::array<PreparedK_cache_t, DTiles> prepared_k_cache;
#endif
        [[maybe_unused]] int last_prefetched_logical_k = -1;
        [[maybe_unused]] int last_prefetched_physical_k = 0;

        if constexpr (PagedKV) {
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < Stages; s++) {
                int logical_k = blk_k0 + s;
                if (logical_k < kblocks_cache) {
                    physical_k_tiles_cache[s] = get_physical_k_tile(logical_k, batch_offset, tiles_per_page);
                }
            }

            int const init_last_logical_k = blk_k0 + (Stages - 1);
            if (init_last_logical_k < kblocks_cache) {
                last_prefetched_logical_k = init_last_logical_k;
                last_prefetched_physical_k = physical_k_tiles_cache[(Stages - 1) % Stages];
            }
        }

#ifdef PREFILL
        if constexpr (PagedKV) {
            int cache_k_end = cute::min(blk_k1, kblocks_cache);
            if (blk_k0 < cache_k_end) {
                int init_k_idx_cache = physical_k_tiles_cache[0];
                CUTLASS_PRAGMA_UNROLL
                for (int D = 0; D < DTiles; D++) {
                    prepared_k_cache[D] = prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, init_k_idx_cache, D));
                }
            }
        }
#endif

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
            if (prefetch_sg_active) {
                prepared_pk += k_seq_delta(k_start_delta);
                prepared_pv += v_seq_delta(k_start_delta);
            }
        }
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
        // Cache K prefetch init, still uses legacy API.
        if constexpr (PagedKV && !DisableKVPrefetch) {
            if (prefetch_sg_active) {
                for (int D = 0; D < size<4>(pKgK_cache); D++) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int K = 0; K < Stages; K++) {
                        int logical_k = blk_k0 + K;
                        if (logical_k < kblocks_cache) {
                            int physical_K_tile = physical_k_tiles_cache[K];
                            prefetch(prefetch_k_cache, pKgK_cache(_, _, _, physical_K_tile, D));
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

        auto prefetch_next_k_cache = [&](int K) {
            int K_next = K + Stages;
            if (K_next >= kblocks_cache) {
                return K_next;
            }

            constexpr int stage_mask = (Stages & (Stages - 1)) == 0 ? Stages - 1 : -1;
            int slot_next = (stage_mask >= 0) ? ((K_next - blk_k0) & stage_mask) : ((K_next - blk_k0) % Stages);
            bool const is_continuous_next = (K_next == last_prefetched_logical_k + 1);
            int physical_next;
            if (is_continuous_next) {
                if (tiles_per_page > 0 && (tiles_per_page & (tiles_per_page - 1)) == 0) {
                    int const page_mask = tiles_per_page - 1;
                    int const tile_in_page = K_next & page_mask;
                    physical_next =
                        (tile_in_page != 0) ? (last_prefetched_physical_k + 1) : get_physical_k_tile(K_next, batch_offset, tiles_per_page);
                } else {
                    int const tile_in_page = K_next % tiles_per_page;
                    physical_next =
                        (tile_in_page != 0) ? (last_prefetched_physical_k + 1) : get_physical_k_tile(K_next, batch_offset, tiles_per_page);
                }
            } else {
                physical_next = get_physical_k_tile(K_next, batch_offset, tiles_per_page);
            }

            physical_k_tiles_cache[slot_next] = physical_next;
            last_prefetched_logical_k = K_next;
            last_prefetched_physical_k = physical_next;
            if constexpr (!DisableKVPrefetch) {
                if (prefetch_sg_active) {
                    for (int D = 0; D < size<4>(pKgK_cache); D++) {
                        prefetch(prefetch_k_cache, pKgK_cache(_, _, _, physical_next, D));
                    }
                }
            }
            return physical_next;
        };

        if (!compute_sg_active) {
            // No Q rows are valid for this subgroup, so its compute range is empty
            if constexpr (!DisableKVPrefetch) {
                for (int K = blk_k0; K < prefetch_k1; K++) {
#if not defined(CUTLASS_TEST_FOR_CRI)
                    barrier_arrive(ScopeWorkgroup);
#endif
                    if constexpr (PagedKV) {
                        if (K < kblocks_cache) {
                            constexpr int stage_mask = (Stages & (Stages - 1)) == 0 ? Stages - 1 : -1;
                            int slot = (stage_mask >= 0) ? ((K - blk_k0) & stage_mask) : ((K - blk_k0) % Stages);
                            int physical_k = physical_k_tiles_cache[slot];
                            if (prefetch_sg_active) {
                                CUTLASS_PRAGMA_UNROLL
                                for (int VV = 0; VV < VTiles; VV++) {
                                    prefetch(prefetch_v_cache, pVgV_cache(_, _, _, VV, physical_k));
                                }
                            }
                            prefetch_next_k_cache(K);
                        } else if (prefetch_sg_active) {
                            prefetch_next_regular_kv();
                        }
                    } else if (prefetch_sg_active) {
                        prefetch_next_regular_kv();
                    }
#if not defined(CUTLASS_TEST_FOR_CRI)
                    barrier_wait(ScopeWorkgroup);
#endif
                }
            }
            return;
        }

        if constexpr (HardwareBlockScale) {
            const int q_coord = q_pos_base + get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
            auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
            auto prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
            auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
            auto prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));
            prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
            for (int D = 0; D < DTiles; D++) {
                prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
            }

            if constexpr (PagedKV && !DisableKVPrefetch) {
                auto& tiled_prefetch_scaleK_cache = get<0>(get<3>(scale_context_qk_cache));
                auto prefetch_iter_scaleK_cache = get<1>(get<3>(scale_context_qk_cache));
                for (int K = 0; K < Stages; K++) {
                    int const logical_k = blk_k0 + K;
                    if (logical_k >= kblocks_cache) {
                        break;
                    }
                    int const physical_k = physical_k_tiles_cache[K];
                    const int k_coord = physical_k * BLK_K + (subgroup_id % ATOM_K) * SG_K;
                    prefetch_iter_scaleK_cache.data().coord_ = {k_coord, 0, l_coord};
                    for (int D = 0; D < DTiles; D++) {
                        prefetch(tiled_prefetch_scaleK_cache, prefetch_iter_scaleK_cache(_, _, _, D));
                    }
                }
            }

            if constexpr (!DisableKVPrefetch) {
                if (blk_k1 > kblocks_cache) {
                    for (int K = 0; K < Stages; K++) {
                        const int k_coord = K * BLK_K + (subgroup_id % ATOM_K) * SG_K;
                        prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
                        for (int D = 0; D < DTiles; D++) {
                            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
                        }
                    }
                }
            }
        }

        /* Preload scaleQ once; reused across all K iterations (BlockScale only).
         * scaleQ depends on (q_coord, l_coord, D) only -- all KV-loop invariants. */
        auto scaleQ_arr_ctx = [&]() {
            if constexpr (HardwareBlockScale) {
                using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
                std::array<FragScaleQ_t, DTiles> arr{};
                auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
                auto copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
                const int q_coord_sc = q_pos_base + get<0>(blk_qv) * BLK_Q + (subgroup_id / ATOM_K) * SG_Q;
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

        /* Preload scaleP once. */
        auto scaleP_ctx = [&]() {
            if constexpr (HardwareBlockScalePV && !FP4Input) {
                using FragScaleP_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_pv)))>;
                FragScaleP_t frag{};
                auto& tiled_copy_scaleP = get<0>(get<0>(scale_context_pv));
                auto copy_iter_scaleP = get<1>(get<0>(scale_context_pv));
                // The buffer is uniformly initialized to kPScale (UE8M0 0x77 for
                // 2^-8), so any in-bounds coordinate is valid. Use the VV=0 coordinate,
                // which is the same one the first PV iteration would have used.
                const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + (subgroup_id % ATOM_V) * SG_V;
                copy_iter_scaleP.data().coord_ = {v_coord, 0, l_coord};
                copy(tiled_copy_scaleP, copy_iter_scaleP(_, _, _, 0), frag);
                return frag;
            } else {
                return cute::tuple<>{};
            }
        }();

        clear(tArA);
        fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
        clear(tA_sum);

        if constexpr (preload_k) {
            if constexpr (PagedKV) {
                int const cache_k_end = cute::min(blk_k1, kblocks_cache);
                if (blk_k0 < cache_k_end) {
#ifdef PREFILL
                    copy(copy_k_cache, prepared_k_cache[0], tKrK);
#else
                    int const init_k_idx_cache = physical_k_tiles_cache[0];
                    auto prepared_k_cache_wide = prepare_payloads(copy_k_cache, tKgK_cache(_, _, _, init_k_idx_cache, 0));
                    copy(copy_k_cache, prepared_k_cache_wide, tKrK);
#endif
                } else if (blk_k1 > kblocks_cache) {
                    copy(copy_k, prepared_k[0], tKrK);
                    prepared_k[0] += k_seq_delta(kv_stride);
                }
            } else if (blk_k1 > kblocks_cache) {
                copy(copy_k, prepared_k[0], tKrK);
                prepared_k[0] += k_seq_delta(kv_stride);
            }
        }

        /* Remainder-tile detection is loop-invariant; hoist out of the per-K body. */
        int const seq_len_new = seq_len - seq_len_kv_cache;
        bool const check_remainder_k = (seq_len_new % get<1>(TileShapeQK{}) != 0);
        [[maybe_unused]] bool const check_remainder_k_cache = PagedKV && (seq_len_kv_cache % get<1>(TileShapeQK{}) != 0);

        // Do not infer V preload suitability from ElementQ. Q may be E4M3 while
        // the PV operands and V storage are BF16. Preloading that BF16 fragment
        // before softmax substantially extends its live range and spills GRFs.
        constexpr bool preload_v = kNarrowPVOperands;

        /* Main loop body */
        auto mainloop_body = [&](auto cached_k,
                                 auto is_last_block,
                                 int K,
                                 auto& copy_k_cur,
                                 auto& copy_v_cur,
                                 auto& prefetch_v_cur,
                                 auto& tKgK_cur,
                                 auto& tVgV_cur,
                                 auto& pVgV_cur,
                                 auto& scale_ctx_qk_cur,
                                 auto& scale_ctx_pv_cur,
                                 auto const& scale_k_cur,
                                 auto const& scale_v_cur) {
#if not defined(CUTLASS_TEST_FOR_CRI)
            /* Split barrier to keep threads together */
            constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
            barrier_arrive(barrier_scope);
#endif
            constexpr bool is_cache = decltype(cached_k)::value;
            constexpr bool IsLastBlock = decltype(is_last_block)::value;

            int k_idx;
            if constexpr (is_cache) {
                constexpr int stage_mask = (Stages & (Stages - 1)) == 0 ? Stages - 1 : -1;
                int slot = (stage_mask >= 0) ? ((K - blk_k0) & stage_mask) : ((K - blk_k0) % Stages);
                k_idx = physical_k_tiles_cache[slot];
            } else {
                k_idx = K - kblocks_cache;
            }

            // V prefetch for next iteration (non-cache only; cache prefetch lives below).
            if constexpr (!is_cache && !DisableKVPrefetch && !DisableVPrefetch) {
                if (prefetch_sg_active) {
                    prefetch(prefetch_v, prepared_pv);
                    prepared_pv += v_seq_delta(kv_stride);
                }
            }
/* GEMM 1: S = K * Q */
#ifdef PREFILL
            int cache_k_end = cute::min(blk_k1, kblocks_cache);
#endif
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) {
                if constexpr (!preload_k) {
                    if constexpr (is_cache) {
#ifdef PREFILL
                        copy(copy_k_cur, prepared_k_cache[D], tKrK);
#else
                        copy(copy_k_cur, tKgK_cur(_, _, _, k_idx, D), tKrK);
#endif
                    } else {
                        copy(copy_k, prepared_k[D], tKrK);
                        prepared_k[D] += k_seq_delta(kv_stride);
                    }
                    reorder(tKrK, tSrK);
                }

                if constexpr (HardwareBlockScale) {
                    if constexpr (sizeof_bits_v<ElementQ> <= 8) {
                        static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
                        static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
                    }

                    static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

                    const int k_coord = k_idx * BLK_K + (subgroup_id % ATOM_K) * SG_K;

                    auto& scale_copy_K_ctx = get<1>(scale_ctx_qk_cur);
                    auto& tiled_copy_scaleK = get<0>(scale_copy_K_ctx);
                    auto copy_iter_scaleK = get<1>(scale_copy_K_ctx);
                    auto fragment_scaleK = get<2>(scale_copy_K_ctx);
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
                        cute::gemm(mma_qk.without_acc(), tSrS, zipped_q, zipped_k, tSrS);
                    } else {
                        cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
                    }
                } else {
                    if constexpr (preload_k) {
                        auto const& tSrQ_d = tSrQ_arr[0];
                        for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
                            constexpr int KAtom = decltype(k)::value;
                            gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_d(_, _, k), tKrK, tSrS);
                        });
                    } else {
                        if constexpr (F8kvF16mma) {
                            if constexpr (BlockScale) {
                                CUTLASS_PRAGMA_UNROLL
                                for (int i = 0; i < tSrK.size(); ++i) {
                                    auto const coord = tScK(i);
                                    int const k_row = k_idx * BLK_K + get<0>(coord);
                                    int const d_group = (D * BLK_QK_D + get<1>(coord)) / GROUP_K;
                                    tSrK(i) = static_cast<typename TiledMMAQK::ValTypeB>(static_cast<float>(scale_k_cur(k_row, d_group)) *
                                                                                         static_cast<float>(tSrK(i)));
                                }
                            }
                        }
                        auto const& tSrQ_d = tSrQ_arr[D];
                        if (D == 0) {
                            cute::gemm(mma_qk.without_acc(), tSrS, tSrQ_d(_, _, 0), tSrK(_, _, 0), tSrS);
                            CUTLASS_PRAGMA_UNROLL
                            for (int k = 1; k < kAtomsPerD; k++) {
                                cute::gemm(mma_qk, tSrQ_d(_, _, k), tSrK(_, _, k), tSrS);
                            }
                        } else {
                            cute::gemm(mma_qk, tSrQ_d, tSrK, tSrS);
                        }
                    }
                }
            }

            /* Prefetch V current and K next after QK to cover K latency with softmax/PV. */
            int K_next = K + Stages;
            [[maybe_unused]] int k_idx_next_cache = K_next;
            if constexpr (is_cache) {
                if constexpr (!DisableKVPrefetch) {
                    if (prefetch_sg_active) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int VV = 0; VV < VTiles; VV++) {
                            prefetch(prefetch_v_cache, pVgV_cache(_, _, _, VV, k_idx));
                        }
                    }
                }
                k_idx_next_cache = prefetch_next_k_cache(K);
#ifdef PREFILL
                if (K + 1 < cache_k_end) {
                    constexpr int stage_mask = (Stages & (Stages - 1)) == 0 ? Stages - 1 : -1;
                    int slot_next = (stage_mask >= 0) ? ((K + 1 - blk_k0) & stage_mask) : ((K + 1 - blk_k0) % Stages);
                    int k_idx_next = physical_k_tiles_cache[slot_next];
                    CUTLASS_PRAGMA_UNROLL
                    for (int D = 0; D < DTiles; D++) {
                        prepared_k_cache[D] = prepare_payloads(copy_k_cur, tKgK_cur(_, _, _, k_idx_next, D));
                    }
                }
#endif
            } else if constexpr (!DisableKVPrefetch) {
                if (prefetch_sg_active) {
                    prefetch(prefetch_k, prepared_pk);
                    prepared_pk += k_seq_delta(kv_stride);
                }
            }

            // Prefetch V scale
            if constexpr (HardwareBlockScalePV && !DisableKVPrefetch) {
                auto& scale_prefetch_V_ctx = get<2>(scale_ctx_pv_cur);
                auto& tiled_prefetch_scaleV = get<0>(scale_prefetch_V_ctx);
                auto prefetch_iter_scaleV = get<1>(scale_prefetch_V_ctx);
                const int kv_coord = k_idx * BLK_PV_D + (subgroup_id % ATOM_K) * SG_PV_D;
                const int kv_group = kv_coord / GROUP_K;
                CUTLASS_PRAGMA_UNROLL
                for (int VV = 0; VV < VTiles; VV++) {
                    const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
                    prefetch_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
                    prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, 0));
                }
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
                    Tensor gP = local_tile(cPgP, take<0, 2>(TileShapeQK{}), make_coord(get<0>(blk_qv), new_k_tile));
                    auto cS_thread = thr_mma_qk.partition_C(gP);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < tSrS.size(); ++i) {
                        int row_idx = get<0>(cS_thread(i));
                        int col_idx = get<1>(cS_thread(i));
                        int seq_coord = (gqa_fusion_q_per_head > 0) ? ((q_pos_base + row_idx) % gqa_fusion_q_per_head) : row_idx;
                        bool masked = (col_idx - full_tile_offset) > (seq_coord - discard_seq_coord);
                        tSrS(i) = sycl::fmin(tSrS(i), masked ? ElementS(-INFINITY) : ElementS(sycl::nan(0u)));
                    }
                }
            }
            /* k masking for remainder tiles; only on peeled last tile. */
            if constexpr (IsLastBlock) {
                bool has_remainder =
                    is_cache ? (check_remainder_k_cache && K == kblocks_cache - 1) : (check_remainder_k && K == total_blk - 1);
                if (has_remainder) {
                    int seq_bound = is_cache ? seq_len_kv_cache : seq_len_new;
                    // Must be a column fragment: it holds one entry per 16-wide column
                    // group. FragSRow only has ceil_div(rows, 16) entries, which leaves
                    // every column group past the first unmasked.
                    FragSCol k_rem_mask;
                    // Use logical tile index to compute k_val, so the mask is correct even
                    // when PagedKV is enabled (k_idx is physical in that case).
                    int logical_k_tile = is_cache ? K : (K - kblocks_cache);
                    int k_val = get<0>(tKgK_cur(0, 0, 0, logical_k_tile, 0));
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
            // Fold Q*K  scale into params.scale
            ElementS qk_scale = params.scale;
            if constexpr (PerTensorScale) {
                qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
            } else if constexpr (F8kvF16mma && !BlockScale) {
                qk_scale = params.scale * ElementS(scale_k);
            }

            ElementS score_scale = qk_scale;
            if (score_correction != nullptr && !is_cache) {
                auto cS_thread = thr_mma_qk.partition_C(cP);
                int logical_k_tile = K - kblocks_cache;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < tSrS.size(); ++i) {
                    int row = q_pos_base + int(get<0>(cS_thread(i)));
                    int col = logical_k_tile * BLK_K + int(get<1>(cS_thread(i)));
                    int correction_head = score_correction_head;
                    if (score_correction_q_per_head > 0) {
                        correction_head += row / score_correction_q_per_head;
                    }
                    ElementS correction =
                        col < seq_len ? ElementS(score_correction[correction_head * score_correction_stride_h + col]) : ElementS(0);
                    tSrS(i) = qk_scale * tSrS(i) + params.scale * correction;
                }
                score_scale = ElementS(1);
            }

            if constexpr (preload_v) {
                if constexpr (is_cache) {
                    copy(copy_v_cur, tVgV_cur(_, _, _, 0, k_idx), tVrV);
                } else {
                    copy(copy_v, prepared_v[0], tVrV);
                    prepared_v[0] += v_seq_delta(kv_stride);
                }
                reorder(tVrV, tArV);
            }

            /* Compute row-wise maxima for this block */
            auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tSrS, sycl::maximum<void>{});

            FragARow rescale;
            uint32_t subgroup_needs_rescale = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tA_max.size(); i++) {
                ElementS block_max = score_scale * tS_bmax(i);

                // Store max - log2(2^8) for FP8 P. This causes the
                // existing exp2 path below to generate P * 2^8 without an additional
                // element-wise pass over the P fragment:
                //
                //   exp2(score - (max - 8)) = exp2(score - max) * 2^8
                //
                // The shift remains consistent across KV iterations, so it cancels
                // from old_max - new_max in the online-softmax rescale.
                if constexpr (ScalePBy256) {
                    block_max -= ElementS(kPQuantLog2Multiplier);
                }

                ElementS new_max = sycl::max(tA_max(i), block_max);
                subgroup_needs_rescale |= subgroup_any_less(tA_max(i), new_max);
                rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
                tA_max(i) = new_max;
            }

            /*
             * Scale S and subtract the maximum, then exponentiate. For scaled
             * FP8 P, tA_max contains true_max - 8, so this produces P * 2^8.
             */
            if constexpr (UseSchraudolphExp2) {
                // Schraudolph's approximation: 2^x is evaluated as an integer
                // multiply-add on the ALU pipe, then reinterpreted as a float.
                // For x in [-126, 0] the result is within ~2% of the exact
                // value, which is well below the E4M3 quantisation error, and it
                // frees the FP pipes for the GEMMs.
                //
                //   2^x  ~=  bits_to_float(x * 2^23 + (127*2^23 - C))
                //
                // 8388608 == 2^23 and 1064866805 is the tuned bias C. `mov.sat`
                // converts to unsigned int with saturation, so the -inf of a
                // fully masked row becomes 0 rather than wrapping around.
                using namespace deep_symm::exp2_detail;
                ElementS const score_scale_schraudolph = score_scale * ElementS(kSchraudolphScale);
                FragARow tA_max_schraudolph;
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < tA_max.size(); i++)
                    tA_max_schraudolph(i) =
                        tA_max(i) * ElementS(kSchraudolphScale) - ElementS(kSchraudolphBias);

                constexpr int NumProbabilities = decltype(tSrS.size())::value;
                if constexpr (NumProbabilities % 2 == 0) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < NumProbabilities; i += 2) {
                        auto probabilities = schraudolph_saturating_pair(
                            score_scale_schraudolph * tSrS(i) - broadcast<0>(tA_max_schraudolph, tSrS, i),
                            score_scale_schraudolph * tSrS(i + 1) - broadcast<0>(tA_max_schraudolph, tSrS, i + 1));
                        tSrS(i) = probabilities[0];
                        tSrS(i + 1) = probabilities[1];
                    }
                } else {
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < NumProbabilities; i++)
                        tSrS(i) = schraudolph_saturating_bits(
                            score_scale_schraudolph * tSrS(i) - broadcast<0>(tA_max_schraudolph, tSrS, i));
                }
            } else {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < tSrS.size(); i++)
                    tSrS(i) = score_scale * tSrS(i) - broadcast<0>(tA_max, tSrS, i);

                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < tSrS.size(); i++)
                    tSrS(i) = sycl::native::exp2(tSrS(i));
            }

            /* Per-lane vertical partial sum (deferred horizontal reduction) */
            auto tS_partial_sum = reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{});

            auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
            constexpr int kSumSize = decltype(tA_sum.size())::value;
            constexpr bool kSumDivVT = (kSumSize % VTiles == 0);
            constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;

            // When tA_sum.size() does not divide VTiles (e.g. decode with q=1),
            // rescale + accumulate sums once here instead of fusing per VTile.
            if constexpr (!kSumDivVT) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < kSumSize; i++) {
                    tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
                }
            }

            /* Reorder and convert P to the GEMM2 input type. For FP8, tSrS contains
             * P * 2^8. Block-scaled MMA applies kPScale (2^-8); per-tensor FP8
             * retains the common factor in both numerator and denominator. */
            reorder(tSrS, tArP);

            if constexpr (preload_k) {
                if constexpr (is_cache) {
                    int const cache_k_end = cute::min(blk_k1, kblocks_cache);
                    if (K + 1 < cache_k_end) {
#ifdef PREFILL
                        copy(copy_k_cur, prepared_k_cache[0], tKrK);
#else
                        constexpr int stage_mask = (Stages & (Stages - 1)) == 0 ? Stages - 1 : -1;
                        int const slot_next = (stage_mask >= 0) ? ((K + 1 - blk_k0) & stage_mask) : ((K + 1 - blk_k0) % Stages);
                        int const k_idx_next = physical_k_tiles_cache[slot_next];
                        auto prepared_k_cache_wide = prepare_payloads(copy_k_cur, tKgK_cur(_, _, _, k_idx_next, 0));
                        copy(copy_k_cur, prepared_k_cache_wide, tKrK);
#endif
                    } else if (blk_k1 > kblocks_cache) {
                        copy(copy_k, prepared_k[0], tKrK);
                        prepared_k[0] += k_seq_delta(kv_stride);
                    }
                } else {
                    if constexpr (!IsLastBlock) {
                        copy(copy_k, prepared_k[0], tKrK);
                        prepared_k[0] += k_seq_delta(kv_stride);
                    }
                }
            }

            /* GEMM 2: A += P * V, split in v dimension.
              tArA rescaling is fused to per-VTile */
            CUTLASS_PRAGMA_UNROLL
            for (int VV = 0; VV < VTiles; VV++) {
                if constexpr (!preload_v) {
                    if constexpr (is_cache) {
                        copy(copy_v_cur, tVgV_cur(_, _, _, VV, k_idx), tVrV);
                    } else {
                        copy(copy_v, prepared_v[VV], tVrV);
                        prepared_v[VV] += v_seq_delta(kv_stride);
                    }
                    reorder(tVrV, tArV);
                }

                if (subgroup_needs_rescale) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
                        tArA(_, _, _, VV)(i) *= broadcast<0>(rescale, tArA, i);
                }

                if constexpr (kSumDivVT) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < kSumPerVT; j++) {
                        int const i = VV * kSumPerVT + j;
                        tA_sum(i) = tA_sum(i) * group_broadcast(sg, rescale(0), i) + tS_partial_sum(i);
                    }
                }
                if constexpr (HardwareBlockScalePV && !FP4Input) {
                    const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
                    // P-scale is a KV-loop invariant; it was preloaded once
                    // into scaleP_ctx before the mainloop, so reuse it here instead of
                    // re-issuing a global load every (K, VV) iteration.
                    auto& fragment_scaleP = scaleP_ctx;
                    auto& scale_copy_V_ctx = get<1>(scale_ctx_pv_cur);
                    auto& tiled_copy_scaleV = get<0>(scale_copy_V_ctx);
                    auto copy_iter_scaleV = get<1>(scale_copy_V_ctx);
                    auto fragment_scaleV = get<2>(scale_copy_V_ctx);
                    auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<3>(scale_context_pv);

                    using scalePSize = decltype(size(fragment_scaleP));
                    using scaleVSize = decltype(size(fragment_scaleV));

                    Tensor scaleP_view = make_tensor(recast<intel::vector_t<ElementScaleV, scalePSize::value>>(fragment_scaleP).data(),
                                                     make_layout(Shape<_1, decltype(size<1>(tArP.shape())), _1>{}, Stride<_1, _0, _0>{}));
                    Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                                     make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

                    auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
                    auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);
                    const int kv_coord = k_idx * BLK_PV_D + (subgroup_id % ATOM_K) * SG_PV_D;
                    const int kv_group = kv_coord / GROUP_K;
                    copy_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
                    copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, 0), fragment_scaleV);

                    cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_, _, _, VV));
                } else {
                    if constexpr (F8kvF16mma) {
                        if constexpr (BlockScale) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int i = 0; i < tArV.size(); ++i) {
                                auto const coord = tAcV(i);
                                int const v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + get<0>(coord);
                                int const kv_group = (k_idx * BLK_PV_D + get<1>(coord)) / GROUP_K;
                                tArV(i) = static_cast<typename TiledMMAPV::ValTypeB>(static_cast<float>(scale_v_cur(v_coord, kv_group)) *
                                                                                     static_cast<float>(tArV(i)));
                            }
                        }
                    }
                    cute::gemm(mma_pv, tArP, tArV, tArA(_, _, _, VV));
                }

                if constexpr (preload_v) {
                    if (VV + 1 < VTiles) {
                        int next_vv = VV + 1;
                        if constexpr (is_cache) {
                            copy(copy_v_cur, tVgV_cur(_, _, _, next_vv, k_idx), tVrV);
                        } else {
                            copy(copy_v, prepared_v[next_vv], tVrV);
                            prepared_v[next_vv] += v_seq_delta(kv_stride);
                        }
                        reorder(tVrV, tArV);
                    }
                }
            }

            // Prefetch K scale
            if constexpr (HardwareBlockScale && !DisableKVPrefetch) {
                auto& scale_prefetch_K_ctx = get<3>(scale_ctx_qk_cur);
                bool const has_next = !is_cache || (K_next < kblocks_cache);
                if (has_next) {
                    auto& tiled_prefetch_scaleK = get<0>(scale_prefetch_K_ctx);
                    auto prefetch_iter_scaleK = get<1>(scale_prefetch_K_ctx);
                    int const k_idx_next = is_cache ? k_idx_next_cache : (K_next - kblocks_cache);
                    const int k_coord_next = k_idx_next * BLK_K + (subgroup_id % ATOM_K) * SG_K;
                    prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
                    for (int D = 0; D < DTiles; D++) {
                        prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
                    }
                }
            }
#if not defined(CUTLASS_TEST_FOR_CRI)
            barrier_wait(barrier_scope);
#endif
        };

        /* Main loop, blocked in k. Peel the last tile so the remainder mask is
           compiled out of every non-final iteration. */
        if constexpr (PagedKV) {
            int const cache_end = cute::min(blk_k1, kblocks_cache);
            int K = blk_k0;
            for (; K < cache_end - 1; K++) {
                mainloop_body(std::bool_constant<true>{},
                              std::bool_constant<false>{},
                              K,
                              copy_k_cache,
                              copy_v_cache,
                              prefetch_v_cache,
                              tKgK_cache,
                              tVgV_cache,
                              pVgV_cache,
                              scale_context_qk_cache,
                              scale_context_pv_cache,
                              scaleK_cache,
                              scaleV_cache);
            }
            if (K < cache_end) {
                mainloop_body(std::bool_constant<true>{},
                              std::bool_constant<true>{},
                              K,
                              copy_k_cache,
                              copy_v_cache,
                              prefetch_v_cache,
                              tKgK_cache,
                              tVgV_cache,
                              pVgV_cache,
                              scale_context_qk_cache,
                              scale_context_pv_cache,
                              scaleK_cache,
                              scaleV_cache);
            }
        }

        {
            int const new_start = (blk_k0 > kblocks_cache ? blk_k0 : kblocks_cache);
            int K = new_start;
            for (; K < blk_k1 - 1; K++) {
                mainloop_body(std::bool_constant<false>{},
                              std::bool_constant<false>{},
                              K,
                              copy_k,
                              copy_v,
                              prefetch_v,
                              tKgK,
                              tVgV,
                              pVgV,
                              scale_context_qk,
                              scale_context_pv,
                              scaleK,
                              scaleV);
            }
            if (K < blk_k1) {
                mainloop_body(std::bool_constant<false>{},
                              std::bool_constant<true>{},
                              K,
                              copy_k,
                              copy_v,
                              prefetch_v,
                              tKgK,
                              tVgV,
                              pVgV,
                              scale_context_qk,
                              scale_context_pv,
                              scaleK,
                              scaleV);
            }
        }

        if constexpr (!DisableKVPrefetch) {
            for (int K = blk_k1; K < prefetch_k1; K++) {
#if not defined(CUTLASS_TEST_FOR_CRI)
                constexpr auto barrier_scope = CausalMask ? ScopeSubgroup : ScopeWorkgroup;
                barrier_arrive(barrier_scope);
#endif
                if (prefetch_sg_active) {
                    prefetch_next_regular_kv();
                }
#if not defined(CUTLASS_TEST_FOR_CRI)
                barrier_wait(barrier_scope);
#endif
            }
        }
    }
};

template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE constexpr auto get_sg_layout_pv(SGLayoutQK const&) {
    return make_layout(get<0>(SGLayoutQK{}), Layout<_1, _0>{}, get<1>(SGLayoutQK{}));
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp, typename WGTileQK, typename SGLayoutQK, typename TileV>
CUTLASS_HOST_DEVICE constexpr auto get_tiled_mma_pv(MMAOp const&,
                                                    WGTileQK const& wg_tile_qk,
                                                    SGLayoutQK const& sg_layout_qk,
                                                    TileV const&) {
    using TileQ = decltype(get<0>(wg_tile_qk));
    using TileK = decltype(get<1>(wg_tile_qk));

    using WGTilePV = Shape<TileQ, TileV, TileK>;
    using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

    static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}), "Q*K cannot be parallelized in the head size dimension");

    return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

}  // namespace cutlass::fmha::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
