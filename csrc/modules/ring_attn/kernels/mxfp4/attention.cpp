/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Pure-MXFP4 (E2M1 QK + E2M1 PV) attention bridge for DeepSymm.
 * BF16 HND [B,H,S,D] or NHD [B,S,H,D] in (B=1, MHA, D=128, non-causal, S a
 * multiple of 64 in v1), BF16 output of the caller's layout. This TU owns the torch-side
 * pipeline: MX quantization with the 64-row pad folded in, the Try77 pure
 * FMHA (online-P fused softmax with the dequantized-P XMX denominator), FP32
 * staged output, and the BF16 crop.
 *
 * Numerics are intentionally target-specific: the probability denominator is
 * the BDPAS sum of the SAME dequantized E2M1 probabilities the PV atoms
 * multiply (Try58/Try76/Try77 scheme), not the FP32 pre-quantization sum, so
 * output is not bitwise-equal to sageattn_v3_hybrid or the FP32 baseline.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <cmath>
#include <type_traits>
#include <vector>

// The MX / BDPAS / stride helper types must be visible in this order for the
// single-TU instantiation below. The device side (mainloop + kernel +
// quantizer/crop) is pulled in after these.
//
// The SAGE_V3_* set reproduces, verbatim in name and value, the compile
// definitions of the reference target
// 64_sage_v3_online_p_pure_mxfp4_try77_native_denominator from the
// cutlass-mxfp4 600-TOPS campaign. They are defined for exactly this TU and
// undefined right after the include block, because one extension means a global
// -D would leak into every other translation unit.
//
// The mainloop's preprocessor skeleton selects its PV scale/denominator path
// from this set. Without SAGE_V3_PURE_MXFP4 it falls into a branch that
// references the online-P rescale tuple from outside the scope that defines it,
// which does not compile, so this block is load-bearing rather than tuning.
#define PREFILL 1
#define CUTLASS_TEST_FOR_CRI 1
#define SAGE_V3_PURE_MXFP4 1
#define SAGE_V3_PREPACKED_V 1
#define SAGE_V3_ONLINE_P_FUSED 1
#define SAGE_V3_ONLINE_P_CONDITIONAL_O_RESCALE 1
#define SAGE_V3_ONLINE_P_PAIR_PACK 1
#define SAGE_V3_ONLINE_P_K64_SHARED_SCALE 1
#define SAGE_V3_ONLINE_P_FAST_CLAMPED_SCALE 1
#define SAGE_V3_ONLINE_P_DIRECT_SCALE_BYTES 1
#define SAGE_V3_ONLINE_P_HYBRID_EXP_SPLIT 1
#define SAGE_V3_ONLINE_P_HYBRID_EXP_FUSED 1
#define SAGE_V3_ONLINE_P_HYBRID_EXP_VSAT 1
#define SAGE_V3_ONLINE_P_HYBRID_EXP_MATH_UNITS 0
#define SAGE_V3_ONLINE_P_MAXBIAS_NORMALIZE 1
#define SAGE_V3_STAGED_HYBRID 1
#define SAGE_V3_TRY58_ONES_DENOMINATOR 1
#define SAGE_V3_DENOMINATOR_HOIST_ONES 1
#define SAGE_V3_DENOMINATOR_NATIVE_ACC 1
#define SAGE_V3_FUSED_DWORD_EXP_PACK 1
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"
#include "flash_attention_v2/collective/mha_fwd_mainloop.hpp"
#include "flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp"

#include "../../namespace_config.h"
#include "../../quantization/mx_quantization.hpp"
#include "../../quantization/mxfp4_quantization.hpp"
#include "sageattn_v3_pure_device.hpp"
// Compile the transposed-QK BF16-score kernel and panel quantizers with
// CUTLASS_TEST_FOR_CRI defined.
#include "tqk/sage_v3_tqk_kernel.hpp"
#include "tqk/sage_v3_tqk_mainloop.hpp"
#include "tqk/sage_v3_tqk_quant.hpp"

#undef CUTLASS_TEST_FOR_CRI

namespace FLASH_NAMESPACE {
namespace {

using namespace cute;
using sycl_pure::kHeadDim;
using sycl_pure::kGroupSize;
using sycl_pure::kSequenceAlignment;
namespace mx_quant = deep_symm::quantization::mx;
namespace mxfp4_quant = deep_symm::quantization::mxfp4;
constexpr int kQ256MaxSequence = 351168;

// BF16 scores are the default v3-pure score mode.
// DEEPSYMM_SAGE_V3_BF16_SCORES=0 keeps the FP32-score path for callers
// that need its extra mantissa bits. Prepared V is mode-specific: producers
// and all consumers, including remote ring ranks, must keep this unchanged.
bool bf16_scores_enabled() {
    char const* value = std::getenv("DEEPSYMM_SAGE_V3_BF16_SCORES");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

// Ordinary MXFP4 v3-pure Q/K/V use the UOS scale rule (104, Qmax 7.25) by
// default. DEEPSYMM_MXFP4_QKV_UOS=0
// selects the standard MXFP4 rule (64, Qmax 6). BF16/image V already uses UOS
// unconditionally, as part of their score-mode contract.
bool qkv_uos_enabled() {
    char const* value = std::getenv("DEEPSYMM_MXFP4_QKV_UOS");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

// Minimum valid KV length for the fixed-max pass in BF16-score kernels.
// Below this threshold the K loop is only a few panels long and uses the original kernels, so outputs
// below 512 keys do not change. Dispatch depends only on the valid KV length and score mode.
// The fixed-max pass does not change the prepared K / V layout shared with ring peers
// and external producers.
constexpr int kFixedMaxMinSequence = 512;

// CRI SKU1 (PCI device id 0x674c) is the default target for two-panel trips
// in the fixed-max pass.
bool is_cri_sku1(sycl::queue const& queue) {
    sycl::device const device = queue.get_device();
    return device.has(sycl::aspect::ext_intel_device_id) &&
           device.get_info<sycl::ext::intel::info::device::device_id>() == 0x674c;
}

// The fixed-max pass runs two panels per trip where its K loop is bound by the softmax instruction stream and not
// by the XMX (CRI SKU1); same results as the one-panel steps. DEEPSYMM_SAGE_V3_PAIR=1 / =0 forces it on / off on
// any device (read on every call). From 1024 keys only.
constexpr int kPairPassMinSequence = 1024;

// DEEPSYMM_SAGE_V3_KV_IMAGE=0 keeps the one-call path on the prepared layout (A/B and bisection switch).
bool kv_image_disabled() {
    char const* value = std::getenv("DEEPSYMM_SAGE_V3_KV_IMAGE");
    return value != nullptr && std::strcmp(value, "0") == 0;
}
bool pair_pass_enabled(sycl::queue const& queue, int kv_sequence) {
    if (kv_sequence < kPairPassMinSequence) return false;
    if (char const* value = std::getenv("DEEPSYMM_SAGE_V3_PAIR")) {
        if (std::strcmp(value, "1") == 0) return true;
        if (std::strcmp(value, "0") == 0) return false;
    }
    return is_cri_sku1(queue);
}

// Prepared (quantized + padded) pure-MXFP4 operands; the at::Tensors keep the
// device buffers alive for the attention phase. Unlike the hybrid, ALL THREE
// operands are E2M1: Q/K row-packed along head_dim, V prepacked along the PV
// BDPAS B-fragment order with sequence-major group scales.
struct PurePrep {
    at::Tensor q_quant, k_quant, v_quant;  // packed E2M1 payloads
    at::Tensor q_scale, k_scale, v_scale;  // UE8M0 block scales
    at::Tensor workspace;                  // FMHA workspace (always empty)
    int padded_sequence = 0;
    // K / V stored as load register images. Only attn_mxfp4_fwd sets it: its buffers
    // never leave the call, while prepared operands keep the layout that ring peers and external producers write.
    bool kv_image = false;
};

// The quantizers read four contiguous head_dim elements per 64-bit access for
// Q/K (and 16-bit access for V), so the head_dim pitch must be 1 and every
// row start must be 8-byte aligned: the storage base pointer on an 8-byte
// boundary, and each pitch with a size greater than 1 a multiple of four BF16
// elements. Canonical HND, canonical NHD and sliced QKV-projection views all
// satisfy this; a view with an odd-element base offset or a 4-byte row pitch
// does not and is rejected instead of performing misaligned device loads. The
// prep/crop kernels also index element offsets with int, so the storage span
// must fit the int index math as well.
bool validate_pure(const at::Tensor& tensor, char const* name) {
    (void)name;
    if (!tensor.defined() || !tensor.device().is_xpu() || tensor.scalar_type() != at::kBFloat16 || tensor.dim() != 4 ||
        tensor.stride(3) != 1) {
        return false;
    }
    if (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 != 0) {
        return false;
    }
    for (int dim = 0; dim < 3; ++dim) {
        if (tensor.size(dim) > 1 && (tensor.stride(dim) * 2) % 8 != 0) {
            return false;
        }
    }
    // Bound the largest addressable offset rather than the element count,
    // because a sliced view addresses a storage span wider than the view
    // itself.
    int64_t span = 1;
    for (int dim = 0; dim < 4; ++dim) {
        span += (tensor.size(dim) - 1) * tensor.stride(dim);
    }
    return span <= std::numeric_limits<int>::max();
}

// (heads, sequence) of a [1,H,S,D] (HND) or [1,S,H,D] (NHD) tensor.
std::pair<int, int> pure_heads_sequence(at::Tensor const& tensor, bool nhd) {
    return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
               : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

// Element pitches of a rank-4 QKV input in (sequence, head_dim, head) mode
// order, read straight off the tensor (same zero-copy NHD reasoning as
// v3_hybrid's logical_source_strides).
mxfp4_quant::PureSourceStrides pure_source_strides(at::Tensor const& tensor, bool nhd) {
    return mxfp4_quant::PureSourceStrides{
        int(nhd ? tensor.stride(1) : tensor.stride(2)), int(tensor.stride(3)), int(nhd ? tensor.stride(2) : tensor.stride(1))};
}

// The V quantizer walks the transposed mode order (head_dim, sequence, head).
mxfp4_quant::PureSourceStrides pure_transposed_strides(mxfp4_quant::PureSourceStrides seq_first) {
    return mxfp4_quant::PureSourceStrides{seq_first.s1, seq_first.s0, seq_first.s2};
}

// Vector types for the crop epilogue: one work item converts 8 head_dim
// elements, i.e. one 32 B FP32 load and one 16 B BF16 store. Both layouts keep
// head_dim contiguous and kHeadDim (128) is a multiple of 8, so a vector never
// crosses a row and every access stays naturally aligned.
struct alignas(32) PureF8 {
    float v[8];
};
struct alignas(16) PureB8 {
    uint16_t v[8];
};

// Compile-time instantiation shared by the V quantizer and the FMHA phase:
// the prepacked-V destination order IS the PV copy-fragment order of the
// TiledCopyV that this exact CollectiveMainloop builds from TiledMMAPV, so
// the quantizer must consume the mainloop's own typedefs (the reference
// example does the same: its runner passes
// `CollectiveMainloop::TiledCopyV, CollectiveMainloop::TiledMMAPV` to
// sage_v3_device_quant::quantize_prepacked_v). Type parameters depend only
// on the stride/dtype types and constexpr shapes, never on runtime values.
// Unevaluated-operand helper (the hybrid bridge uses a local lambda; a struct
// cannot decltype its own deduced-return static member before it is defined).
template <class V, class S>
auto pure_dummy_tensor(V value, S stride) {
    return make_tensor(make_gmem_ptr(&value), make_layout(repeat<rank_v<S>>(1), stride));
}

template <int QueryTile, bool BF16Scores = false>
struct PureTypes {
    static_assert(QueryTile == 32 || QueryTile == 64 || QueryTile == 128 || QueryTile == 256 || QueryTile == 512);
    using ElementMX = cutlass::mx_float4_t<float_e2m1_t>;
    using ElementScale = typename ElementMX::ScaleFactorType;
    using ElementQ = typename ElementMX::DataType;
    using StrideQ = Stride<int, _1, int, int>;
    using StrideK = Stride<int, _1, int, int>;
    using StrideV = Stride<_1, int, int, int>;
    using StrideO = Stride<int, _1, int, int>;
    using StrideScaleQ = Stride<_1, int, int, int>;
    using StrideScaleK = Stride<_1, int, int, int>;
    using StrideScaleV = Stride<_1, int, int, int>;

    using TensorQ = decltype(pure_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(pure_dummy_tensor(ElementQ{}, StrideK{}));
    using TensorV = decltype(pure_dummy_tensor(ElementQ{}, StrideV{}));
    using TensorScaleQ = decltype(pure_dummy_tensor(ElementScale{}, StrideScaleQ{}));
    using TensorScaleK = decltype(pure_dummy_tensor(ElementScale{}, StrideScaleK{}));
    using TensorScaleV = decltype(pure_dummy_tensor(ElementScale{}, StrideScaleV{}));

    using QKOp = cute::XE_BDPAS_TT<8, float, ElementQ>;
    using PVOp = sage_v3_online_p_mxfp4::PackedVBDPAS;
    using ShapeQK = Shape<C<QueryTile>, _64, _128>;
    using ShapePV = Shape<C<QueryTile>, _128, _64>;
    using ShapeOut = Shape<C<QueryTile>, C<kHeadDim>>;
    using SubgroupLayoutQK = Layout<Shape<C<QueryTile / 16>, _1, _1>>;
    using SubgroupLayoutPV = decltype(cutlass::mha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
    using TiledMMAQK = typename cute::TiledMMAHelper<MMA_Atom<QKOp>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename cute::TiledMMAHelper<MMA_Atom<PVOp>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;

    using ProblemShape = cutlass::fmha::kernel::PureFMHAProblemShape<false>;
    using Scheduler = cutlass::mha::kernel::XeFHMAIndividualTileScheduler<true, true>;

    // Aligned instantiation: PureTypes exists only to derive the layout-geometry
    // typedefs the prepacked-V quantizer needs (TiledCopyV / TiledMMAPV), which do
    // not depend on AssumeAlignedK. The FMHA phase re-instantiates the mainloop
    // per-alignment via PureTypes::CollectiveMainloopT<AssumeAlignedK>.
    template <bool AssumeAlignedK, bool UseBF16Scores = BF16Scores,
              bool FixedMaxPass = false, bool PairPass = false, bool ImageLoads = false>
    using CollectiveMainloopT = sage_v3_online_p::collective::FMHAFwdMainloop<sage_v3_online_p::XeDefault<2>,
                                                                              false,
                                                                              true,
                                                                              false,
                                                                              false,
                                                                              false,
                                                                              false,
                                                                              AssumeAlignedK,
                                                                              UseBF16Scores,
                                                                              FixedMaxPass,
                                                                              PairPass,
                                                                              ImageLoads,
                                                                              TiledMMAQK,
                                                                              TiledMMAPV,
                                                                              1,
                                                                              TensorQ,
                                                                              TensorK,
                                                                              TensorV,
                                                                              TensorScaleQ,
                                                                              TensorScaleK,
                                                                              TensorScaleV,
                                                                              TensorK,
                                                                              TensorV>;
    using CollectiveMainloop = CollectiveMainloopT<true>;
    using TiledCopyV = typename CollectiveMainloop::TiledCopyV;
};

// Phase 1: MX quantization of Q/K/V. Non-64-aligned sequence lengths are
// padded by the quantizers themselves, which read the logical BF16 tensors
// and write the pad tail's code+scale pairs, so no BF16 padding buffer or pad
// kernel exists. V is written directly in the PV BDPAS prepacked layout.
template <int QueryTile>
PurePrep pure_prep(const at::Tensor& q,
                   const at::Tensor& k,
                   const at::Tensor& v,
                   sycl::queue& queue,
                   int heads,
                   int sequence,
                   bool nhd,
                   bool bf16_scores,
                   const std::vector<at::Tensor>& kv_outputs = {},
                   int valid_kv_len = -1,
                   const int* head_map = nullptr,
                   bool hmt = false,
                   bool kv_image = false) {
    PurePrep prep;
    TORCH_CHECK(!kv_image || (bf16_scores && kv_outputs.empty()), "register-image K / V are internal only");
    prep.kv_image = kv_image;
    int const padded_sequence = cutlass::round_up(sequence, kSequenceAlignment);
    prep.padded_sequence = padded_sequence;
    auto const byte_options = q.options().dtype(at::kByte);
    int64_t const padded_elements = int64_t(heads) * padded_sequence * kHeadDim;
    using Types = PureTypes<QueryTile>;

    using StrideQ = typename Types::StrideQ;
    using StrideK = typename Types::StrideK;
    using StrideV = typename Types::StrideV;
    using StrideScaleQ = typename Types::StrideScaleQ;
    using StrideScaleK = typename Types::StrideScaleK;
    using StrideScaleV = typename Types::StrideScaleV;
    using ElementQ = typename Types::ElementQ;
    using ElementScale = typename Types::ElementScale;

    auto shape_q = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_k = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_v = make_shape(kHeadDim, padded_sequence, heads, 1);
    auto stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_q);
    auto stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_k);
    auto stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_v);
    auto shape_scale_q = make_shape(padded_sequence, kHeadDim / kGroupSize, heads, 1);
    auto shape_scale_k = make_shape(padded_sequence, kHeadDim / kGroupSize, heads, 1);
    auto shape_scale_v = make_shape(kHeadDim, padded_sequence / kGroupSize, heads, 1);
    auto stride_scale_q = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_q);
    auto stride_scale_k = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_k);
    auto stride_scale_v = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_v);

    // The quantizers read the caller's tensors in place, so these are the
    // inputs themselves: no BF16 buffer is ever padded.
    auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
    auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
    auto* v_src = reinterpret_cast<bfloat16_t const*>(v.data_ptr());

    prep.q_quant = at::empty({padded_elements / 2}, byte_options);
    prep.q_scale = at::empty({int64_t(size(shape_scale_q))}, byte_options);
    if (kv_outputs.empty()) {
        prep.k_quant = at::empty({padded_elements / 2}, byte_options);
        prep.v_quant = at::empty({padded_elements / 2}, byte_options);
        prep.k_scale = at::empty({int64_t(size(shape_scale_k))}, byte_options);
        prep.v_scale = at::empty({int64_t(size(shape_scale_v))}, byte_options);
    } else {
        TORCH_CHECK(kv_outputs.size() == 4, "MXFP4 direct preparation expects four K/V outputs");
        int64_t const sizes[] = {padded_elements / 2, padded_elements / 2, int64_t(size(shape_scale_k)), int64_t(size(shape_scale_v))};
        char const* names[] = {"key", "value", "key_scale", "value_scale"};
        for (size_t index = 0; index < kv_outputs.size(); ++index) {
            auto const& output = kv_outputs[index];
            TORCH_CHECK(output.is_xpu() && output.device() == q.device() && output.scalar_type() == at::kByte && output.is_contiguous() &&
                            output.dim() == 1 && output.numel() == sizes[index] && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
                        "invalid MXFP4 ",
                        names[index],
                        " output");
        }
        prep.k_quant = kv_outputs[0];
        prep.v_quant = kv_outputs[1];
        prep.k_scale = kv_outputs[2];
        prep.v_scale = kv_outputs[3];
    }

    mxfp4_quant::PureSourceStrides const q_read = pure_source_strides(q, nhd);
    mxfp4_quant::PureSourceStrides const k_read = pure_source_strides(k, nhd);
    mxfp4_quant::PureSourceStrides const v_read = pure_transposed_strides(pure_source_strides(v, nhd));
    int const kv_seq_len = valid_kv_len < 0 ? sequence : valid_kv_len;
    // Q and K go through ONE merged launch: the functor carries both pointer
    // sets and the slowest grid axis selects the operand. The two operands
    // share shape and packed layout; only their source pitches may differ.
    (void)stride_k;
    (void)shape_k;
    // Q and K are the only operands HMT rotates; V is never rotated because the
    // transform conditions Q.K^T, and rotating V would change the result rather
    // than its numerical range.
    //
    // Under phhybrid the source read is redirected through `head_map` while the
    // destination planes stay compact, so a scattered main-head set needs one
    // launch. The merged pair launcher grows the same optional map; a null map
    // is the identity, which is what every pre-existing caller passes.
    if (hmt) {
        mxfp4_quant::quantize_e2m1_hmt_from_bf16_device(
            queue,
            reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
            q_src,
            reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
            make_layout(shape_q, stride_q),
            make_layout(shape_scale_q, stride_scale_q),
            q_read, sequence, head_map);
        if (kv_image) {
            mxfp4_quant::quantize_e2m1_hmt_from_bf16_device<true>(
                queue,
                reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                k_src,
                reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                make_layout(shape_k, stride_k),
                make_layout(shape_scale_k, stride_scale_k),
                k_read, kv_seq_len, head_map);
        } else {
            mxfp4_quant::quantize_e2m1_hmt_from_bf16_device<false>(
                queue,
                reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                k_src,
                reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                make_layout(shape_k, stride_k),
                make_layout(shape_scale_k, stride_scale_k),
                k_read, kv_seq_len, head_map);
        }
    } else if (kv_image) {
        // Internal long-KV path: K is stored as the QK B-operand register
        // image. The destination planes stay compact; head_map only redirects
        // the source read, like the non-image branch.
        mxfp4_quant::quantize_e2m1_from_bf16_device<true>(queue,
                                                        reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                                        q_src,
                                                        reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
                                                        reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                                        k_src,
                                                        reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                                                        make_layout(shape_q, stride_q),
                                                        make_layout(shape_scale_q, stride_scale_q),
                                                        q_read,
                                                        k_read,
                                                        sequence,
                                                        kv_seq_len,
                                                        head_map,
                                                        qkv_uos_enabled() ? 104 : 64);
    } else {
        mxfp4_quant::quantize_e2m1_from_bf16_device(queue,
                                                  reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                                  q_src,
                                                  reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
                                                  reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                                  k_src,
                                                  reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                                                  make_layout(shape_q, stride_q),
                                                  make_layout(shape_scale_q, stride_scale_q),
                                                  q_read,
                                                  k_read,
                                                  sequence,
                                                  kv_seq_len,
                                                  head_map,
                                                  qkv_uos_enabled() ? 104 : 64);
    }
    // Prepacked V needs the same TiledCopyV / TiledMMAPV geometry the FMHA
    // mainloop builds its loads from -- the destination slot order IS the PV
    // copy-fragment order.
    {
        auto layout_v = make_layout(shape_v, stride_v);
        auto layout_scale_v = make_layout(shape_scale_v, stride_scale_v);
        // UseUosScale + bf16_scores come from main's faster prepacked-V
        // producer; head_map is phhybrid's compact slot mapping. All three are
        // independent: the first two pick the payload/interleave recipe, the
        // last only redirects the source read. The register image is the
        // one-call long-KV layout and never carries a map.
        if (kv_image) {
            // UseUosScale matches the BF16-score prepared-V pass; the image
            // only changes the byte positions, not the codes or scales.
            mxfp4_quant::quantize_prepacked_v_e2m1_device<true,
                                                       ElementQ,
                                                       decltype(layout_v),
                                                       ElementScale,
                                                       decltype(layout_scale_v),
                                                       typename Types::TiledCopyV,
                                                       typename Types::TiledMMAPV,
                                                       true>(
                queue,
                reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                v_src,
                layout_v,
                reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                layout_scale_v,
                v_read,
                kv_seq_len,
                head_map,
                /*interleave_keys=*/true,
                bf16_scores);
        } else if (bf16_scores) {
            mxfp4_quant::quantize_prepacked_v_e2m1_device<true,
                                                       ElementQ,
                                                       decltype(layout_v),
                                                       ElementScale,
                                                       decltype(layout_scale_v),
                                                       typename Types::TiledCopyV,
                                                       typename Types::TiledMMAPV>(
                queue,
                reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                v_src,
                layout_v,
                reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                layout_scale_v,
                v_read,
                kv_seq_len,
                head_map,
                /*interleave_keys=*/true,
                bf16_scores);
        } else if (qkv_uos_enabled()) {
            mxfp4_quant::quantize_prepacked_v_e2m1_device<true,
                                                       ElementQ,
                                                       decltype(layout_v),
                                                       ElementScale,
                                                       decltype(layout_scale_v),
                                                       typename Types::TiledCopyV,
                                                       typename Types::TiledMMAPV>(
                queue,
                reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                v_src,
                layout_v,
                reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                layout_scale_v,
                v_read,
                kv_seq_len,
                head_map,
                /*interleave_keys=*/true,
                bf16_scores);
        } else if (kv_image) {
            mxfp4_quant::quantize_prepacked_v_e2m1_device<false,
                                                       ElementQ,
                                                       decltype(layout_v),
                                                       ElementScale,
                                                       decltype(layout_scale_v),
                                                       typename Types::TiledCopyV,
                                                       typename Types::TiledMMAPV,
                                                       true>(
                queue,
                reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                v_src,
                layout_v,
                reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                layout_scale_v,
                v_read,
                kv_seq_len,
                head_map,
                /*interleave_keys=*/true,
                bf16_scores);
        } else {
            mxfp4_quant::quantize_prepacked_v_e2m1_device<false,
                                                       ElementQ,
                                                       decltype(layout_v),
                                                       ElementScale,
                                                       decltype(layout_scale_v),
                                                       typename Types::TiledCopyV,
                                                       typename Types::TiledMMAPV>(
                queue,
                reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                v_src,
                layout_v,
                reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                layout_scale_v,
                v_read,
                kv_seq_len,
                head_map,
                /*interleave_keys=*/true,
                bf16_scores);
        }
    }
    return prep;
}

// Phase 2: ordinary HND retains its padded FP32 output and BF16 crop;
// ordinary NHD writes BF16 directly. Ring merge writes BF16 directly in
// either layout, reading the previous BF16 output in the epilogue.
//
// Store cache policy: the reference tree hard-codes
// lsc_store_block2d.ugm.uc.wb.uc for every CRI O-store (ref asm pc 0x47B0:
// sendgx 0x49007 = store_block2d.ugm.d32.a64 with the .uc.wb.uc modifier),
// while the newer submodule header parameterizes it and the no-modifier
// kDefault was the port's prior behavior (port asm pc 0x48F0: sendgx
// 0x9007). kUC_WB_UC restores the reference policy for the O-write stream.
template <int QueryTile,
          bool AssumeAlignedK,
          typename OutputElement = bfloat16_t,
          bool Accumulate = false,
          bool BF16Scores = false,
          bool FixedMaxPass = false,
          bool PairPass = false,
          bool ImageLoads = false>
void pure_attn(const PurePrep& prep,
               sycl::queue& queue,
               OutputElement* output,
               int heads,
               int sequence,
               int device_id,
               const at::TensorOptions& byte_options,
               float* lse_ptr = nullptr,
               int valid_kv_len = -1,
               bool nhd = false,
               const int* head_map = nullptr,
               int output_heads = -1) {
    using Types = PureTypes<QueryTile, BF16Scores>;
    using ElementQ = typename Types::ElementQ;
    using ElementScale = typename Types::ElementScale;
    int const padded_sequence = prep.padded_sequence;
    using StrideQ = typename Types::StrideQ;
    using StrideK = typename Types::StrideK;
    using StrideV = typename Types::StrideV;
    using StrideO = typename Types::StrideO;
    using StrideScaleQ = typename Types::StrideScaleQ;
    using StrideScaleK = typename Types::StrideScaleK;
    using StrideScaleV = typename Types::StrideScaleV;

    auto shape_q = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_k = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_v = make_shape(kHeadDim, padded_sequence, heads, 1);
    auto shape_o = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_q);
    auto stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_k);
    auto stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_v);
    auto stride_o = cutlass::make_cute_packed_stride(StrideO{}, shape_o);
    if constexpr (sizeof(OutputElement) == 2) {
        // Q/K/V storage is padded; the caller's BF16 O is not.
        //
        // `output_heads` is the head count of the DESTINATION tensor. It equals
        // `heads` for an ordinary call, and the caller's full H when a head map
        // scatters compact slots into an H-head output. The pitch must follow
        // the destination, not the compact staging.
        int const o_heads = output_heads > 0 ? output_heads : heads;
        shape_o = make_shape(sequence, kHeadDim, o_heads, 1);
        if (nhd)
            stride_o = make_stride(o_heads * kHeadDim, _1{}, kHeadDim, sequence * o_heads * kHeadDim);
        else
            stride_o = make_stride(kHeadDim, _1{}, sequence * kHeadDim, sequence * o_heads * kHeadDim);
    }
    auto shape_scale_q = make_shape(padded_sequence, kHeadDim / kGroupSize, heads, 1);
    auto shape_scale_k = make_shape(padded_sequence, kHeadDim / kGroupSize, heads, 1);
    auto shape_scale_v = make_shape(kHeadDim, padded_sequence / kGroupSize, heads, 1);
    auto stride_scale_q = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_q);
    auto stride_scale_k = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_k);
    auto stride_scale_v = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_v);

    using ProblemShape = typename Types::ProblemShape;

    ProblemShape problem_shape;
    problem_shape.batch = 1;
    problem_shape.num_heads_q = heads;
    problem_shape.num_heads_kv = heads;
    problem_shape.seq_len_qo = sequence;
    problem_shape.seq_len_kv = valid_kv_len < 0 ? sequence : valid_kv_len;
    problem_shape.seq_len_kv_cache = 0;
    problem_shape.head_size_qk = kHeadDim;
    problem_shape.head_size_vo = kHeadDim;

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = device_id;
    auto const& sycl_device = queue.get_device();
    hw_info.sm_count = int(sycl_device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                           sycl_device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());

    ElementScale const one(1);
    using TensorO = decltype(pure_dummy_tensor(OutputElement{}, StrideO{}));
    using CollectiveMainloop = typename Types::template CollectiveMainloopT<
        AssumeAlignedK, BF16Scores, FixedMaxPass, PairPass, ImageLoads>;
    using CollectiveEpilogue = cutlass::fmha::collective::PureFwdEpilogue<CollectiveMainloop,
                                                                          typename Types::ShapeOut,
                                                                          TensorO,
                                                                          void,
                                                                          cute::XeStoreCachePolicy::kUC_WB_UC,
                                                                          Accumulate>;
    using FMHAKernel = cutlass::fmha::kernel::PureXeFMHAFwdKernel<ProblemShape,
                                                                  CollectiveMainloop,
                                                                  CollectiveEpilogue,
                                                                  typename Types::Scheduler>;

    typename FMHAKernel::Arguments arguments{{problem_shape,
                                              reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                              stride_q,
                                              reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                              stride_k,
                                              reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>()),
                                              stride_v,
                                              output,
                                              stride_o,
                                              reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
                                              stride_scale_q,
                                              reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                                              stride_scale_k,
                                              reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                                              stride_scale_v,
                                              one,
                                              one,
                                              one,
                                              kGroupSize,
                                              nullptr,
                                              stride_k,
                                              nullptr,
                                              stride_v,
                                              head_map},
                                             {1.0f / sycl::sqrt(float(kHeadDim)), nullptr, 0, nullptr},
                                             {lse_ptr, sequence, heads},
                                             hw_info};

    TORCH_CHECK(FMHAKernel::can_implement(arguments), "attn_mxfp4: kernel cannot implement S=", sequence, ", H=", heads, ", D=", kHeadDim);
    size_t const workspace_size = FMHAKernel::get_workspace_size(arguments);
    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_size != 0) {
        workspace = at::empty({int64_t(workspace_size)}, byte_options);
        workspace_ptr = workspace.data_ptr();
    }
    auto const status = FMHAKernel::initialize_workspace(arguments, workspace_ptr);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "attn_mxfp4: failed to initialize the kernel workspace");
    auto params = FMHAKernel::to_underlying_arguments(arguments, workspace_ptr);
    sycl_pure::launch_fmha<FMHAKernel>(queue, params);
}

template <int QueryTile, bool BF16Scores, bool FixedMaxPass = false, bool PairPass = false, bool ImageLoads = false>
void pure_prepared_with_mode(const PurePrep& prep,
                             sycl::queue& queue,
                             bfloat16_t* output,
                             int heads,
                             int sequence,
                             int device_id,
                             const at::TensorOptions& byte_options,
                             float* lse_ptr,
                             float* merge_lse_ptr,
                             int valid_kv_len,
                             bool nhd,
                             bool aligned,
                             const int* head_map = nullptr,
                             int output_heads = -1) {
    if constexpr (ImageLoads) {
        // The internal mapped path owns its image-layout buffers (phhybrid main
        // heads and ring rounds), so it can merge LSE and scatter O through the
        // same head map as the prepared path.
        if (merge_lse_ptr != nullptr) {
            if (aligned)
                pure_attn<QueryTile, true, bfloat16_t, true, BF16Scores, FixedMaxPass, PairPass, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
            else
                pure_attn<QueryTile, false, bfloat16_t, true, BF16Scores, FixedMaxPass, PairPass, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        } else {
            if (aligned)
                pure_attn<QueryTile, true, bfloat16_t, false, BF16Scores, FixedMaxPass, PairPass, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
            else
                pure_attn<QueryTile, false, bfloat16_t, false, BF16Scores, FixedMaxPass, PairPass, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        }
        return;
    }
    if (merge_lse_ptr != nullptr) {
        if (aligned)
            pure_attn<QueryTile, true, bfloat16_t, true, BF16Scores, FixedMaxPass, PairPass>(
                prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        else
            pure_attn<QueryTile, false, bfloat16_t, true, BF16Scores, FixedMaxPass, PairPass>(
                prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
    } else {
        if (aligned)
            pure_attn<QueryTile, true, bfloat16_t, false, BF16Scores, FixedMaxPass, PairPass>(
                prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        else
            pure_attn<QueryTile, false, bfloat16_t, false, BF16Scores, FixedMaxPass, PairPass>(
                prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
    }
}

// BF16-score calls from kFixedMaxMinSequence valid keys take the fixed-max kernels, with two panels per trip where
// pair_pass_enabled() says so. This also applies to calls with LSE (ring blocks and merge).
template <int QueryTile, bool BF16Scores>
void pure_prepared_with_tile(const PurePrep& prep,
                             sycl::queue& queue,
                             bfloat16_t* output,
                             int heads,
                             int sequence,
                             int device_id,
                             const at::TensorOptions& byte_options,
                             float* lse_ptr,
                             float* merge_lse_ptr,
                             int valid_kv_len,
                             bool nhd,
                             bool aligned,
                             const int* head_map = nullptr,
                             int output_heads = -1) {
    if constexpr (BF16Scores) {
        int const kv_sequence = valid_kv_len < 0 ? sequence : valid_kv_len;
        if (prep.kv_image) {
            TORCH_CHECK(kv_sequence >= kFixedMaxMinSequence, "register-image K / V need the long-KV kernels");
            if (pair_pass_enabled(queue, kv_sequence))
                pure_prepared_with_mode<QueryTile, true, true, true, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
            else
                pure_prepared_with_mode<QueryTile, true, true, false, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
            return;
        }
        if (kv_sequence >= kFixedMaxMinSequence) {
            if (pair_pass_enabled(queue, kv_sequence))
                pure_prepared_with_mode<QueryTile, true, true, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
            else
                pure_prepared_with_mode<QueryTile, true, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
            return;
        }
    }
    pure_prepared_with_mode<QueryTile, BF16Scores>(
        prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
}

void pure_prepared_into(const PurePrep& prep,
                        at::Tensor& o,
                        bool nhd,
                        int heads,
                        int sequence,
                        float* lse_ptr,
                        bool bf16_scores,
                        float* merge_lse_ptr = nullptr,
                        int valid_kv_len = -1,
                        const int* head_map = nullptr,
                        int output_heads = -1) {
    c10::DeviceGuard device_guard(o.device());
    auto xpu_stream = c10::xpu::getCurrentXPUStream(o.get_device());
    sycl::queue& queue = xpu_stream.queue();
    int const device_id = o.get_device();

    int const kv_sequence = valid_kv_len < 0 ? sequence : valid_kv_len;
    bool const aligned = (kv_sequence % kSequenceAlignment == 0);

    auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
    auto const byte_options = o.options().dtype(at::kByte);
    auto dispatch = [&](auto score_mode) {
        constexpr bool BF16Scores = decltype(score_mode)::value;
        if (sequence <= kQ256MaxSequence)
            pure_prepared_with_tile<256, BF16Scores>(
                prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
        else
            pure_prepared_with_tile<512, BF16Scores>(
                prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, merge_lse_ptr, valid_kv_len, nhd, aligned, head_map, output_heads);
    };
    if (bf16_scores)
        dispatch(std::true_type{});
    else
        dispatch(std::false_type{});
}

// Host-side transposed-QK preparation and dispatch.
#include "tqk/attention_tqk.hpp"

}  // namespace

void attn_mxfp4_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, bool nhd, const at::Tensor& lse) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                "attn_mxfp4 requires BF16 XPU rank-4 Q/K/V with a "
                "contiguous head_dim and int-range element offsets");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "attn_mxfp4: q, k, and v must be on the same XPU device");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "attn_mxfp4 is forward/inference-only");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "attn_mxfp4: q, k, and v must have identical [B,H,S,D]");
    TORCH_CHECK(o.is_xpu() && o.device() == q.device() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.sizes() == q.sizes(),
                "attn_mxfp4: o must be packed contiguous BF16 on the "
                "same device as Q, matching Q's sizes");
    TORCH_CHECK(q.size(0) == 1, "attn_mxfp4 supports B=1 only");
    TORCH_CHECK(q.size(3) == kHeadDim, "attn_mxfp4: only D=128");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(heads > 0, "attn_mxfp4: Hq=Hkv must be positive");
    TORCH_CHECK(sequence > 0, "attn_mxfp4: S must be positive");
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() && sequence <= std::numeric_limits<int>::max() - (kSequenceAlignment - 1),
                "attn_mxfp4: H and padded S must fit in a 32-bit index");
    if (lse.defined() && lse.numel() > 0) {
        TORCH_CHECK(lse.is_xpu() && lse.device() == q.device() && lse.dim() == 3 && lse.scalar_type() == at::kFloat &&
                        lse.is_contiguous() && ((lse.size(0) == q.size(0) && lse.size(1) == heads && lse.size(2) == sequence) ||
                         (lse.size(0) == q.size(0) && lse.size(1) == sequence && lse.size(2) == heads)),
                    "attn_mxfp4: lse must be packed contiguous float32 "
                    "[B, H, S] (or empty to disable the LSE store)");
    }
    float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    bool const bf16_scores = bf16_scores_enabled();
    // The one-call path owns its K / V buffers, so from kFixedMaxMinSequence keys (BF16 scores) it stores them as
    // the load register images the long-KV kernels read; prepared operands keep their layout.
    bool const kv_image = bf16_scores && sequence >= kFixedMaxMinSequence && !kv_image_disabled();
    auto prep = sequence <= kQ256MaxSequence
                    ? pure_prep<256>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, -1, nullptr, false, kv_image)
                    : pure_prep<512>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, -1, nullptr, false, kv_image);
    pure_prepared_into(prep, o, nhd, heads, sequence, lse_ptr, bf16_scores);
}

std::vector<at::Tensor> quantize_mxfp4(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                                "quantize_mxfp4 requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                                "quantize_mxfp4 requires matching Q/K/V shapes and devices");
        TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_mxfp4 is inference-only");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
        TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0, "quantize_mxfp4 requires B=1, H>0, S>0, D=128");
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    bool const bf16_scores = bf16_scores_enabled();
    auto prep = sequence <= kQ256MaxSequence ? pure_prep<256>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, int(valid_kv_len))
                                             : pure_prep<512>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, int(valid_kv_len));
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

std::vector<at::Tensor> quantize_mxfp4_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                                "quantize_mxfp4_into requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                                "quantize_mxfp4_into requires matching Q/K/V shapes and devices");
        TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_mxfp4_into is inference-only");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                                "quantize_mxfp4_into requires B=1, H>0, S>0, D=128");
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    bool const bf16_scores = bf16_scores_enabled();
    auto prep = sequence <= kQ256MaxSequence ? pure_prep<256>(q, k, v, queue, heads, sequence, nhd, bf16_scores, kv_outputs, int(valid_kv_len))
                                             : pure_prep<512>(q, k, v, queue, heads, sequence, nhd, bf16_scores, kv_outputs, int(valid_kv_len));
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

std::vector<at::Tensor> quantize_mxfp4_hmt(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                "quantize_mxfp4_hmt requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "quantize_mxfp4_hmt requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_mxfp4_hmt is inference-only");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                "quantize_mxfp4_hmt requires B=1, H>0, S>0, D=128");
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    bool const bf16_scores = bf16_scores_enabled();
    auto prep = sequence <= kQ256MaxSequence ? pure_prep<256>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, int(valid_kv_len), nullptr, true)
                                             : pure_prep<512>(q, k, v, queue, heads, sequence, nhd, bf16_scores, {}, int(valid_kv_len), nullptr, true);
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

std::vector<at::Tensor> quantize_mxfp4_hmt_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                "quantize_mxfp4_hmt_into requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "quantize_mxfp4_hmt_into requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_mxfp4_hmt_into is inference-only");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                "quantize_mxfp4_hmt_into requires B=1, H>0, S>0, D=128");
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    bool const bf16_scores = bf16_scores_enabled();
    auto prep = sequence <= kQ256MaxSequence
                    ? pure_prep<256>(q, k, v, queue, heads, sequence, nhd, bf16_scores, kv_outputs, int(valid_kv_len), nullptr, true)
                    : pure_prep<512>(q, k, v, queue, heads, sequence, nhd, bf16_scores, kv_outputs, int(valid_kv_len), nullptr, true);
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

void attn_mxfp4_from_prepared(const std::vector<at::Tensor>& tensors,
                              at::Tensor& o,
                              bool nhd,
                              int64_t heads,
                              int64_t sequence,
                              const at::Tensor& lse,
                              bool merge,
                              int64_t valid_kv_len) {
    TORCH_CHECK(heads > 0 && sequence > 0 && sequence <= std::numeric_limits<int>::max() - kSequenceAlignment &&
                    heads <= std::numeric_limits<int>::max(),
                "invalid prepared heads or sequence length");
    int64_t const padded = cutlass::round_up(sequence, int64_t(kSequenceAlignment));
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() / (padded * kHeadDim), "prepared operand offsets must fit in int32");
    int64_t const elements = heads * padded * kHeadDim;
    TORCH_CHECK(tensors.size() == 6, "expected six prepared tensors");
    TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.dim() == 4 && o.size(0) == 1 &&
                    o.size(3) == kHeadDim && o.size(nhd ? 1 : 2) == sequence && o.size(nhd ? 2 : 1) == heads,
                "invalid prepared output shape, dtype, or layout");
    int64_t const sizes[] = {elements / 2, elements / 2, elements / 2, elements / kGroupSize, elements / kGroupSize, elements / kGroupSize};
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto const& tensor = tensors[i];
        TORCH_CHECK(tensor.is_xpu() && tensor.device() == o.device() && tensor.scalar_type() == at::kByte && tensor.is_contiguous() &&
                        tensor.dim() == 1 && tensor.numel() == sizes[i] && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
                    "invalid prepared operand ",
                    i,
                    ": expected aligned packed uint8 storage");
    }
    TORCH_CHECK(lse.is_xpu() && lse.device() == o.device() && lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                    (lse.numel() == 0 || (lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == heads && lse.size(2) == sequence)),
                "prepared LSE must be empty or float32 [1,H,S] on the output device");
    TORCH_CHECK(!merge || lse.numel() != 0, "merging requires the running float32 [1,H,S] LSE accumulator");
    TORCH_CHECK(valid_kv_len > 0 && valid_kv_len <= sequence, "valid_kv_len must be in [1, sequence]");
    PurePrep prep;
    prep.q_quant = tensors[0];
    prep.k_quant = tensors[1];
    prep.v_quant = tensors[2];
    prep.q_scale = tensors[3];
    prep.k_scale = tensors[4];
    prep.v_scale = tensors[5];
    prep.padded_sequence = int(padded);
    float* lse_ptr = lse.numel() ? lse.data_ptr<float>() : nullptr;
    pure_prepared_into(prep, o, nhd, int(heads), int(sequence), merge ? nullptr : lse_ptr,
                       bf16_scores_enabled(), merge ? lse_ptr : nullptr, int(valid_kv_len));
}

// ---------------------------------------------------------------------------
// Transposed-QK kernel with K / V^T stored as 64-key VNNI panels.
// quantize_mxfp4_tqk(_into) produce the six prepared buffers (sizes of quantize_mxfp4) in the panel format;
// attn_mxfp4_tqk_from_prepared consumes them (contract of attn_mxfp4_from_prepared). mxfp4_tqk_format tells whether
// a K/V block of `sequence` rows uses the format under the current environment (the Python dispatch rule).
// ---------------------------------------------------------------------------
bool mxfp4_tqk_format(int64_t sequence) {
    return sequence > 0 && sequence <= std::numeric_limits<int>::max() && tqk_format(int(sequence));
}

namespace {
std::vector<at::Tensor> quantize_mxfp4_tqk_impl(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len,
                                                bool skip_q = false) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                "quantize_mxfp4_tqk requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "quantize_mxfp4_tqk requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_mxfp4_tqk is inference-only");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                "quantize_mxfp4_tqk requires B=1, H>0, S>0, D=128");
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    TORCH_CHECK(bf16_scores_enabled() && qkv_uos_enabled(),
                "the MXFP4 panel format needs BF16 scores and the UOS scale rule (set DEEPSYMM_SAGE_V3_BF16_SCORES "
                "and DEEPSYMM_MXFP4_QKV_UOS to 1 or leave both unset)");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = tqk_prep(q, k, v, queue, heads, sequence, nhd, kv_outputs, int(valid_kv_len), skip_q);
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}
}  // namespace

std::vector<at::Tensor> quantize_mxfp4_tqk(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len) {
    return quantize_mxfp4_tqk_impl(q, k, v, {}, nhd, valid_kv_len);
}

std::vector<at::Tensor> quantize_mxfp4_tqk_into(const at::Tensor& q,
                                                const at::Tensor& k,
                                                const at::Tensor& v,
                                                const std::vector<at::Tensor>& kv_outputs,
                                                bool nhd,
                                                int64_t valid_kv_len) {
    TORCH_CHECK(kv_outputs.size() == 4, "MXFP4 direct preparation expects four K/V outputs");
    return quantize_mxfp4_tqk_impl(q, k, v, kv_outputs, nhd, valid_kv_len);
}

// As quantize_mxfp4_tqk_into, but Q is NOT quantized: the returned Q / Q-scale buffers stay
// unwritten until the first attn_mxfp4_tqk_from_prepared_fuse_q round on them quantizes Q inside its kernel.
std::vector<at::Tensor> quantize_mxfp4_tqk_kv_into(const at::Tensor& q,
                                                   const at::Tensor& k,
                                                   const at::Tensor& v,
                                                   const std::vector<at::Tensor>& kv_outputs,
                                                   bool nhd,
                                                   int64_t valid_kv_len) {
    TORCH_CHECK(kv_outputs.size() == 4, "MXFP4 direct preparation expects four K/V outputs");
    return quantize_mxfp4_tqk_impl(q, k, v, kv_outputs, nhd, valid_kv_len, true);
}

namespace {
void attn_mxfp4_tqk_from_prepared_impl(const std::vector<at::Tensor>& tensors,
                                       at::Tensor& o,
                                       bool nhd,
                                       int64_t heads,
                                       int64_t sequence,
                                       const at::Tensor& lse,
                                       bool merge,
                                       int64_t valid_kv_len,
                                       const at::Tensor* q_src) {
    // Same operand / output / LSE contract as attn_mxfp4_from_prepared.
    TORCH_CHECK(heads > 0 && sequence > 0 && sequence <= std::numeric_limits<int>::max() - kSequenceAlignment &&
                    heads <= std::numeric_limits<int>::max(),
                "invalid prepared heads or sequence length");
    int64_t const padded = cutlass::round_up(sequence, int64_t(kSequenceAlignment));
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() / (padded * kHeadDim), "prepared operand offsets must fit in int32");
    int64_t const elements = heads * padded * kHeadDim;
    TORCH_CHECK(tensors.size() == 6, "expected six prepared tensors");
    TORCH_CHECK(o.is_xpu() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.dim() == 4 && o.size(0) == 1 &&
                    o.size(3) == kHeadDim && o.size(nhd ? 1 : 2) == sequence && o.size(nhd ? 2 : 1) == heads,
                "invalid prepared output shape, dtype, or layout");
    int64_t const sizes[] = {elements / 2, elements / 2, elements / 2, elements / kGroupSize, elements / kGroupSize, elements / kGroupSize};
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto const& tensor = tensors[i];
        TORCH_CHECK(tensor.is_xpu() && tensor.device() == o.device() && tensor.scalar_type() == at::kByte && tensor.is_contiguous() &&
                        tensor.dim() == 1 && tensor.numel() == sizes[i] && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
                    "invalid prepared operand ",
                    i,
                    ": expected aligned packed uint8 storage");
    }
    TORCH_CHECK(lse.is_xpu() && lse.device() == o.device() && lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                    (lse.numel() == 0 || (lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == heads && lse.size(2) == sequence)),
                "prepared LSE must be empty or float32 [1,H,S] on the output device");
    TORCH_CHECK(!merge || lse.numel() != 0, "merging requires the running float32 [1,H,S] LSE accumulator");
    TORCH_CHECK(valid_kv_len > 0 && valid_kv_len <= sequence, "valid_kv_len must be in [1, sequence]");
    PurePrep prep;
    prep.q_quant = tensors[0];
    prep.k_quant = tensors[1];
    prep.v_quant = tensors[2];
    prep.q_scale = tensors[3];
    prep.k_scale = tensors[4];
    prep.v_scale = tensors[5];
    prep.padded_sequence = int(padded);
    float* lse_ptr = lse.numel() ? lse.data_ptr<float>() : nullptr;
    if (q_src == nullptr) {
        tqk_prepared_into(prep, o, nhd, int(heads), int(sequence), lse_ptr, merge, int(valid_kv_len));
        return;
    }
    TORCH_CHECK(validate_pure(*q_src, "q") && q_src->device() == o.device() && q_src->size(0) == 1 &&
                    q_src->size(3) == kHeadDim && q_src->size(nhd ? 1 : 2) == sequence && q_src->size(nhd ? 2 : 1) == heads,
                "fused Q quantize: BF16 Q must be [1, S, H, 128] (NHD) / [1, H, S, 128] (HND) on the output device");
    // Same source rule as tqk_prep: unaligned sources are copied (stream-ordered before the round).
    at::Tensor const q = tqk_source_aligned(*q_src) ? *q_src : q_src->clone(at::MemoryFormat::Contiguous);
    tqk_prepared_into(prep, o, nhd, int(heads), int(sequence), lse_ptr, merge, int(valid_kv_len), &q);
}
}  // namespace

void attn_mxfp4_tqk_from_prepared(const std::vector<at::Tensor>& tensors,
                                  at::Tensor& o,
                                  bool nhd,
                                  int64_t heads,
                                  int64_t sequence,
                                  const at::Tensor& lse,
                                  bool merge,
                                  int64_t valid_kv_len) {
    attn_mxfp4_tqk_from_prepared_impl(tensors, o, nhd, heads, sequence, lse, merge, valid_kv_len, nullptr);
}

// Fused Q quantize: one prepared round that first quantizes BF16 `q` into tensors[0] / tensors[3] inside the
// kernel (each work-group its own Q tile), for Q buffers from quantize_mxfp4_tqk_kv_into. Bit-identical to
// quantize_mxfp4_tqk_into + attn_mxfp4_tqk_from_prepared.
void attn_mxfp4_tqk_from_prepared_fuse_q(const std::vector<at::Tensor>& tensors,
                                         at::Tensor& o,
                                         bool nhd,
                                         int64_t heads,
                                         int64_t sequence,
                                         const at::Tensor& lse,
                                         bool merge,
                                         int64_t valid_kv_len,
                                         const at::Tensor& q) {
    attn_mxfp4_tqk_from_prepared_impl(tensors, o, nhd, heads, sequence, lse, merge, valid_kv_len, &q);
}

// Hybrid attention main path: Pure-MXFP4 over an arbitrary, possibly
// non-contiguous subset of the caller's heads.
//
// Only the selected heads are quantized (the quantizer redirects its SOURCE
// read through `head_map` while the compact staging stays slot-indexed), and
// the FMHA's epilogue writes each result straight back to its original head in
// the caller's own tensor. No BF16 gather, no staging output, no scatter pass:
// the outlier heads are simply never touched.
//
// `output.heads` sizing below is the SELECTED head count, which is why the
// staging tensors are `selected` heads wide while the tensors themselves carry
// all H heads for the source read.
void attn_mxfp4_fwd_mapped(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           at::Tensor& o, bool nhd, const at::Tensor& lse,
                           const at::Tensor& head_map, bool merge = false,
                           bool hmt = false, int64_t valid_kv_len = -1) {
    TORCH_CHECK(validate_pure(q, "q") && validate_pure(k, "k") && validate_pure(v, "v"),
                "attn_mxfp4_fwd_mapped requires BF16 XPU rank-4 Q/K/V with a "
                "contiguous head_dim and int-range element offsets");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && o.device() == q.device(),
                "attn_mxfp4_fwd_mapped: Q/K/V/O must be on the same XPU device");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
                "attn_mxfp4_fwd_mapped is forward/inference-only");
    // A ring round passes a full-length Q block with one K/V block, so only the
    // non-sequence axes must match; the single-card path still has Sq == Skv.
    TORCH_CHECK(o.sizes() == q.sizes(),
                "attn_mxfp4_fwd_mapped: O must have Q's shape");
    // NHD is [B, S, H, D] (head axis 2); HND is [B, H, S, D] (head axis 1).
    // The sequence axis is intentionally not compared: ring Q is full-length
    // while K/V is one incoming block.
    int const head_axis = nhd ? 2 : 1;
    TORCH_CHECK(k.sizes() == v.sizes() && k.size(0) == q.size(0) &&
                    k.size(head_axis) == q.size(head_axis) &&
                    k.size(3) == q.size(3),
                "attn_mxfp4_fwd_mapped: K/V must match Q on batch, heads, and "
                "head_dim");
    TORCH_CHECK(o.scalar_type() == at::kBFloat16 && o.dim() == 4,
                "attn_mxfp4_fwd_mapped: o must be BF16 rank-4");
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim,
                "attn_mxfp4_fwd_mapped requires B=1 and D=128");
    TORCH_CHECK(head_map.defined() && head_map.is_xpu() && head_map.device() == q.device() &&
                    head_map.scalar_type() == at::kInt && head_map.is_contiguous() && head_map.dim() == 1,
                "attn_mxfp4_fwd_mapped requires a contiguous int32 head map on Q's device");
    auto const [heads, sequence] = pure_heads_sequence(q, nhd);
    TORCH_CHECK(heads > 0 && sequence > 0,
                "attn_mxfp4_fwd_mapped: H and S must be positive");
    int64_t const selected = head_map.numel();
    TORCH_CHECK(selected > 0 && selected <= heads,
                "attn_mxfp4_fwd_mapped: the head map must select between 1 and H heads");
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                    sequence <= std::numeric_limits<int>::max() - (kSequenceAlignment - 1),
                "attn_mxfp4_fwd_mapped: H and padded S must fit in a 32-bit index");
    if (lse.defined() && lse.numel() > 0) {
        TORCH_CHECK(lse.is_xpu() && lse.device() == q.device() && lse.dim() == 3 &&
                        lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                        ((lse.size(0) == q.size(0) && lse.size(1) == heads && lse.size(2) == sequence) ||
                         (lse.size(0) == q.size(0) && lse.size(1) == sequence && lse.size(2) == heads)),
                    "attn_mxfp4_fwd_mapped: lse must be packed contiguous float32 "
                    "[B, H, S] (or empty to disable the LSE store)");
    }
    float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    const int* map = head_map.data_ptr<int>();
    int const selected_heads = int(selected);
    // A ring round may carry a trimmed K/V block, so the quantizer's group
    // scales and the attention bound must stop at the valid rows instead of the
    // physical seq_kv. -1 keeps the whole block, which is what every
    // pre-existing caller gets.
    int const kv_len = valid_kv_len < 0 ? sequence : int(valid_kv_len);
    TORCH_CHECK(kv_len > 0 && kv_len <= sequence,
                "attn_mxfp4_fwd_mapped: valid_kv_len must be in [1, Skv] or -1");

    // Staging is `selected` heads wide; the quantizers read all H heads and
    // remap the source through the map. The K / V buffers never leave this
    // call, so the same long-KV register-image layout as the one-call entry is
    // safe here: phhybrid's main heads and the ring rounds get the 16-row
    // block loads without changing the external prepared contract.
    bool const bf16_scores = bf16_scores_enabled();
    bool const kv_image = bf16_scores && kv_len >= kFixedMaxMinSequence && !kv_image_disabled();
    auto prep = sequence <= kQ256MaxSequence
        ? pure_prep<256>(q, k, v, queue, selected_heads, sequence, nhd, bf16_scores, {}, kv_len, map, hmt, kv_image)
        : pure_prep<512>(q, k, v, queue, selected_heads, sequence, nhd, bf16_scores, {}, kv_len, map, hmt, kv_image);
    pure_prepared_into(prep, o, nhd, selected_heads, sequence, lse_ptr, bf16_scores, merge ? lse_ptr : nullptr, kv_len, map, heads);
}

}  // namespace FLASH_NAMESPACE
