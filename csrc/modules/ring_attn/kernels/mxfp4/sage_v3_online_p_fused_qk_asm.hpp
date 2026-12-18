/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Inline-vISA QK load/BDPAS path for consumer-ordered prepacked K payloads.
 **************************************************************************************************/
#pragma once

#include "sage_v3_online_p_fused_pv_asm.hpp"

namespace sage_v3_online_p_mxfp4 {

CUTE_DEVICE void load_fused_k_payload(int* payload, cute::intel::uchar64& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    asm("lsc_load_block2d.ugm.ca.ca.uc (M1,1) %0:d32.16x16tn flat[%1+(0,0)]" : "=rw"(dst) : "rw.u"(payload));
#else
    CUTE_INVALID_CONTROL_PATH("Fused QK K load requires Intel Xe");
#endif
}

template <int Half, class DVector, class AVector, class SFAVector, class SFBVector>
CUTE_DEVICE void fused_qk_bdpas(DVector& d,
                                AVector const& q,
                                cute::intel::uchar64 const& k,
                                SFAVector const& sfq,
                                SFBVector const& sfk,
                                uint16_t sfq_offset,
                                uint16_t sfk_offset) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    constexpr int SFQSize = sizeof(SFAVector);
    constexpr int SFKSize = sizeof(SFBVector);
    constexpr int AtomByteOffset = Half * 512;
    asm("{\n"
        ".decl DST     v_type=G type=F  num_elts=128 alias=<%0,0>\n"
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%9>\n"
        ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
        ".decl SRC3_UB v_type=G type=UB num_elts=%8 alias=<%4,%6>\n"
        ".decl SRC4_UB v_type=G type=UB num_elts=%7 alias=<%3,%5>\n"
        "bdpas.e2m1.e2m1.8.8 (M1,16) "
        "DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n"
        "}\n"
        : "+rw"(d)
        : "rw"(q),
          "rw"(k),
          "rw"(sfq),
          "rw"(sfk),
          "P"(sfq_offset),
          "P"(sfk_offset),
          "P"(SFQSize * 16),
          "P"(SFKSize * 16),
          "P"(AtomByteOffset));
#else
    CUTE_INVALID_CONTROL_PATH("Fused QK BDPAS requires Intel Xe");
#endif
}

template <int Half, class D, class TQ, class QLayout, class SFK, class NO, class KO>
CUTE_DEVICE void mma_fused_qk_atom(D&& dst,
                                   cute::Tensor<TQ, QLayout> const& q_zipped,
                                   cute::intel::uchar64 const& payload,
                                   SFK const& sfk,
                                   NO const& n_offset,
                                   KO const& k_offset) {
    using Op = cute::XE_BDPAS_TT<8, float, cutlass::float_e2m1_t, cutlass::float_e2m1_t, float>;
    using RegD = typename cute::remove_extent<typename Op::DRegisters>::type;
    using RegA = typename cute::remove_extent<typename Op::ARegisters>::type;
    auto unzipped_q = cute::unzip_tensor(q_zipped);
    auto& q = cute::get<0>(unzipped_q);
    auto& sfq = cute::get<1>(unzipped_q);
    auto& m_offset = cute::get<2>(unzipped_q);
    auto& qk_offset = cute::get<3>(unzipped_q);
    auto rD = cute::recast<RegD>(dst);
    auto rQ = cute::recast<RegA>(q);
    CUTE_STATIC_ASSERT_V(cute::size(rD) == cute::Int<1>{});
    CUTE_STATIC_ASSERT_V(cute::size(rQ) == cute::Int<1>{});
    fused_qk_bdpas<Half>(rD(0), rQ(0), payload, sfq(0), sfk(0), uint16_t(m_offset[0] + qk_offset[0]), uint16_t(n_offset[0] + k_offset[0]));
}

template <int Payload, int Atoms, class AQ, class MK, class SK, class NO, class KO, class C>
CUTE_DEVICE void gemm_qk_fused_payload(AQ const& q,
                                       MK const& mma_k,
                                       cute::intel::uchar64 const (&raw)[Atoms],
                                       SK const& scale_k,
                                       NO const& n_offsets,
                                       KO const& k_offsets,
                                       C&& c) {
    using namespace cute;
    constexpr int M = decltype(size<1>(q))::value;
    constexpr int N = decltype(size<1>(mma_k))::value;
    constexpr int K = decltype(size<2>(mma_k))::value;
    constexpr int AtomElems = 64;
    constexpr int PayloadElems = 2 * AtomElems;
    static_assert(decltype(size(mma_k))::value == Atoms * PayloadElems);
    for_each(make_seq<K>{}, [&](auto k) {
        for_each(make_seq<N>{}, [&](auto n) {
            constexpr int Elem = decltype(mma_k.layout()(make_coord(Int<0>{}, n, k)))::value;
            constexpr int AtomPayload = Elem / PayloadElems;
            constexpr int Half = (Elem % PayloadElems) / AtomElems;
            if constexpr (AtomPayload == Payload) {
                for_each(make_seq<M>{}, [&](auto m) {
                    constexpr int ms = (decltype(n)::value & 1) ? M - 1 - decltype(m)::value : decltype(m)::value;
                    mma_fused_qk_atom<Half>(
                        c(_, Int<ms>{}, n), q(_, Int<ms>{}, k), raw[Payload], scale_k(_, n, k), n_offsets(_, n, k), k_offsets(_, n, k));
                });
            }
        });
    });
}

}  // namespace sage_v3_online_p_mxfp4
