/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fused inline-VISA PV microkernel for the prepacked-V Sage V3 kernel.
 *
 * The production PV path routes the V block-2D load result through a CuTe
 * sub-byte tensor and lets `cute::gemm` slice a logical `float_e2m1_t` operand
 * per BDPAS.  This header bypasses that boundary completely:
 *
 *   1. Each of the four `lsc_load_block2d ... d8.4x8x32nn` operations writes a
 *      raw 64-byte-per-lane payload that is only ever named by an inline-asm
 *      output operand.  It never becomes an addressable C++ object, so it
 *      cannot be lowered to private memory.
 *   2. The exact load-to-atom permutation is expressed as a VISA `.decl` alias
 *      offset instead of register moves.  PV BDPAS-B atom `a` is
 *      `alias=<payload a/2, (a % 2) * 512>`; 512 bytes is one 32-byte-per-lane
 *      atom across the 16-lane subgroup.  The mapping is proven by
 *      `sage_v3_v_mapping_dump.cpp` and matches the production ISA.
 *   3. The BDPAS itself is emitted from the same inline-asm region, so the
 *      block-load destination register is the BDPAS source register.
 *
 * Only the FP32 accumulator, the PV-A operand, and the UE8M0 scale fragments
 * cross the asm boundary; they keep the production ABI.
 **************************************************************************************************/
#pragma once

#include "cute/arch/mma_xe.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_traits_xe.hpp"
#include "cute/util/sycl_vec.hpp"

namespace sage_v3_online_p_mxfp4 {

// Try58: sum the quantized P rows on XMX using a replicated ones column.
// Each atom produces eight row sums replicated over its sixteen columns.
struct OnesDenominator {
    using Op = cute::XE_BDPAS_TT<8, float, cutlass::float_e2m1_t, cutlass::float_e2m1_t, float>;
    using D = typename cute::remove_extent<typename Op::DRegisters>::type;
    using A = typename cute::remove_extent<typename Op::ARegisters>::type;
    using B = cute::intel::uchar32;
    using S = cute::intel::vector_t<uint8_t, 4>;

#if defined(SAGE_V3_DENOMINATOR_HOIST_ONES)
    CUTE_DEVICE static void initialize_ones(B& ones, S& scale) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
        // Materialize varying register operands once, not scalar byte broadcasts
        // at every BDPAS call. NM fills the complete subgroup payload.
        asm volatile(
            "{\n"
            ".decl ONE v_type=G type=UD num_elts=128 alias=<%0,0>\n"
            ".decl OS v_type=G type=UD num_elts=16 alias=<%1,0>\n"
            "mov (M1_NM,16) ONE(0,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(1,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(2,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(3,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(4,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(5,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(6,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) ONE(7,0)<1> 0x22222222:ud\n"
            "mov (M1_NM,16) OS(0,0)<1> 0x7f7f7f7f:ud\n"
            "}\n"
            : "=rw"(ones), "=rw"(scale));
#else
        CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
    }
#endif

#if defined(SAGE_V3_DENOMINATOR_NATIVE_ACC)
    template <int Half>
    CUTE_DEVICE static void rescale(D& d, float const& factor) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
        asm("{\n"
            ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl R v_type=G type=F num_elts=8 alias=<%1,%2>\n"
            "mul (M1,16) D(0,0)<1> D(0,0)<1;1,0> R(0,0)<0;1,0>\n"
            "mul (M1,16) D(1,0)<1> D(1,0)<1;1,0> R(0,1)<0;1,0>\n"
            "mul (M1,16) D(2,0)<1> D(2,0)<1;1,0> R(0,2)<0;1,0>\n"
            "mul (M1,16) D(3,0)<1> D(3,0)<1;1,0> R(0,3)<0;1,0>\n"
            "mul (M1,16) D(4,0)<1> D(4,0)<1;1,0> R(0,4)<0;1,0>\n"
            "mul (M1,16) D(5,0)<1> D(5,0)<1;1,0> R(0,5)<0;1,0>\n"
            "mul (M1,16) D(6,0)<1> D(6,0)<1;1,0> R(0,6)<0;1,0>\n"
            "mul (M1,16) D(7,0)<1> D(7,0)<1;1,0> R(0,7)<0;1,0>\n"
            "}\n"
            : "+rw"(d)
            : "rw"(factor), "P"(Half * 8 * sizeof(float)));
#else
        CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
    }
#endif

    template <int Half>
    CUTE_DEVICE static void atom(D& d, A const& p, B const& ones, S const& ps, S const& ones_scale) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
#if defined(SAGE_V3_TRY59_ONES_IMMEDIATE)
        asm volatile(
            "{\n"
            ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl P v_type=G type=UD num_elts=64 alias=<%1,0>\n"
            ".decl PS v_type=G type=UB num_elts=64 alias=<%2,0>\n"
            ".decl ONE v_type=G type=UD num_elts=128 align=wordx32\n"
            ".decl OSUD v_type=G type=UD num_elts=16 align=wordx32\n"
            ".decl OS v_type=G type=UB num_elts=64 alias=<OSUD,0>\n"
            "mov (M1,32) ONE(0,0)<1> 0x22222222:ud\n"
            "mov (M1,32) ONE(2,0)<1> 0x22222222:ud\n"
            "mov (M1,32) ONE(4,0)<1> 0x22222222:ud\n"
            "mov (M1,32) ONE(6,0)<1> 0x22222222:ud\n"
            "mov (M1,16) OSUD(0,0)<1> 0x7f7f7f7f:ud\n"
            "bdpas.e2m1.e2m1.8.8 (M1,16) D.0 D.0 ONE.0 P.0 OS(0,0) PS(0,%3)\n"
            "}\n"
            : "+rw"(d)
            : "rw"(p), "rw"(ps), "P"(Half * 8));
#else
        asm volatile(
            "{\n"
            ".decl D v_type=G type=F num_elts=128 alias=<%0,0>\n"
            ".decl P v_type=G type=UD num_elts=64 alias=<%1,0>\n"
            ".decl ONE v_type=G type=UD num_elts=128 alias=<%2,0>\n"
            ".decl PS v_type=G type=UB num_elts=64 alias=<%3,0>\n"
            ".decl OS v_type=G type=UB num_elts=64 alias=<%4,0>\n"
            "bdpas.e2m1.e2m1.8.8 (M1,16) D.0 D.0 ONE.0 P.0 OS(0,0) PS(0,%5)\n"
            "}\n"
            : "+rw"(d)
            : "rw"(p), "rw"(ones), "rw"(ps), "rw"(ones_scale), "P"(Half * 8));
#endif
#else
        CUTE_INVALID_CONTROL_PATH("Ones denominator requires Intel Xe");
#endif
    }
};

template <class T>
struct payload_count;
template <int N>
struct payload_count<cute::Xe2DPreparedPayloads<N>> {
    static constexpr int value = N;
};

// One block-2D V payload: d8, 4 blocks x 8 rows x 32 columns => 64 bytes per
// lane, i.e. exactly two PV BDPAS-B atoms.  Returned by value so the result
// stays a virtual GRF declaration.
CUTE_DEVICE void load_fused_v_payload(int* payload, cute::intel::uchar64& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm("lsc_load_block2d.ugm.ca.ca.uc (M1,1) %0:d8.4x8x32nn flat[%1+(0,0)]" : "=rw"(dst) : "rw.u"(payload));
#else
    CUTE_INVALID_CONTROL_PATH("Fused PV V load requires Intel Xe");
#endif
}

template <int Atoms>
CUTE_DEVICE void load_fused_v_payloads(cute::Xe2DPreparedPayloads<Atoms> const& prepared, cute::intel::uchar64 (&raw)[Atoms]) {
    cute::for_each(cute::make_seq<Atoms>{}, [&](auto i) { load_fused_v_payload(prepared.payloads[i], raw[i]); });
}

// PV BDPAS whose B operand is the raw block-load payload register, selected by
// a compile-time VISA alias offset instead of an extraction move.
template <int Half, class DVector, class AVector, class SFAVector, class SFBVector>
CUTE_DEVICE void fused_pv_bdpas(DVector& d,
                                AVector const& a,
                                cute::intel::uchar64 const& v,
                                SFAVector const& sfa,
                                SFBVector const& sfb,
                                uint16_t sfa_offset,
                                uint16_t sfb_offset) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    constexpr int SFASize = sizeof(SFAVector);
    constexpr int SFBSize = sizeof(SFBVector);
    // 512 = 32 bytes/lane * 16 lanes: the second BDPAS-B atom of the payload.
    constexpr int AtomByteOffset = Half * 512;
    asm("{\n"
        ".decl DST     v_type=G type=F  num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%9>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
        ".decl SRC3_UB v_type=G type=UB num_elts=%8 alias=<%4,%6>\n"
        ".decl SRC4_UB v_type=G type=UB num_elts=%7 alias=<%3,%5>\n"
        "bdpas.e2m1.e2m1.8.8 (M1,16) DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(a),
          "rw"(v),
          "rw"(sfa),
          "rw"(sfb),
          "P"(sfa_offset),
          "P"(sfb_offset),
          "P"(SFASize * 16),
          "P"(SFBSize * 16),
          "P"(AtomByteOffset));
#else
    CUTE_INVALID_CONTROL_PATH("Fused PV BDPAS requires Intel Xe");
#endif
}

template <int Half, class D, class TA, class ALayout, class SFB, class NO, class KO>
CUTE_DEVICE void mma_fused_pv_atom(D&& Dst,
                                   cute::Tensor<TA, ALayout> const& A_zipped,
                                   cute::intel::uchar64 const& payload,
                                   SFB const& sfb,
                                   NO const& n_offset,
                                   KO const& k_offset) {
    using Op = cute::XE_BDPAS_TT<8, float, cutlass::float_e2m1_t, cutlass::float_e2m1_t, float>;
    using RegD = typename cute::remove_extent<typename Op::DRegisters>::type;
    using RegA = typename cute::remove_extent<typename Op::ARegisters>::type;
    auto unzipped_a = cute::unzip_tensor(A_zipped);
    auto& A = cute::get<0>(unzipped_a);
    auto& sfa = cute::get<1>(unzipped_a);
    auto& m_offset = cute::get<2>(unzipped_a);
    auto& ak_offset = cute::get<3>(unzipped_a);
    auto rD = cute::recast<RegD>(Dst);
    auto rA = cute::recast<RegA>(A);
    CUTE_STATIC_ASSERT_V(cute::size(rD) == cute::Int<1>{});
    CUTE_STATIC_ASSERT_V(cute::size(rA) == cute::Int<1>{});
    fused_pv_bdpas<Half>(rD(0), rA(0), payload, sfa(0), sfb(0), uint16_t(m_offset[0] + ak_offset[0]), uint16_t(n_offset[0] + k_offset[0]));
}

// Full PV GEMM: (V,M,K) x (V,N,K) => (V,M,N) with the B operand taken from the
// raw block-load payloads.  Loop order matches cute::gemm's column-major
// serpentine traversal so the accumulator schedule is unchanged.
template <int Atoms, class AP, class MV, class SV, class NO, class KO, class C>
CUTE_DEVICE void gemm_pv_fused(AP const& a,
                               cute::intel::uchar64 const (&raw)[Atoms],
                               MV const& mma_v,
                               SV const& scale_v,
                               NO const& n_offsets,
                               KO const& k_offsets,
                               C&& c) {
    using namespace cute;
    constexpr int M = decltype(size<1>(a))::value;
    constexpr int N = decltype(size<1>(mma_v))::value;
    constexpr int K = decltype(size<2>(mma_v))::value;
    constexpr int AtomElems = 64;                // 64 e2m1 = 32 bytes/lane
    constexpr int PayloadElems = AtomElems * 2;  // 64 bytes/lane per payload
    static_assert(decltype(size(mma_v))::value == Atoms * PayloadElems,
                  "Fused PV expects the whole V fragment to be covered by the "
                  "prepared block-2D payloads");
    for_each(make_seq<K>{}, [&](auto k) {
        for_each(make_seq<N>{}, [&](auto n) {
            constexpr int Elem = decltype(mma_v.layout()(make_coord(Int<0>{}, n, k)))::value;
            static_assert(Elem % AtomElems == 0, "PV BDPAS-B atom is not aligned to the block-load payload");
            constexpr int Payload = Elem / PayloadElems;
            constexpr int Half = (Elem % PayloadElems) / AtomElems;
            static_assert(Payload < Atoms, "PV atom outside the prepared payloads");
            for_each(make_seq<M>{}, [&](auto m) {
                constexpr int ms = (decltype(n)::value & 1) ? M - 1 - decltype(m)::value : decltype(m)::value;
                mma_fused_pv_atom<Half>(
                    c(_, Int<ms>{}, n), a(_, Int<ms>{}, k), raw[Payload], scale_v(_, n, k), n_offsets(_, n, k), k_offsets(_, n, k));
            });
        });
    });
}

}  // namespace sage_v3_online_p_mxfp4
