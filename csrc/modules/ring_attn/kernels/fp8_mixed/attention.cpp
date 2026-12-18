/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Mixed FP8 attention (MXFP4 E2M1 Q/K + MXFP8 E4M3 P/V) bridge for
 * DeepSymm. BF16 HND [B,H,S,D] or NHD [B,S,H,D] in (B=1, MHA, D=128,
 * non-causal, any S), BF16 output of the caller's layout. This TU owns the
 * torch-side pipeline: MX quantization (with the 64-row pad folded in), the
 * hybrid FMHA, direct NHD BF16 output, and the HND output crop.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <cmath>
#include <vector>

// The MX / BDPAS / stride helper types must be visible in this order for the
// single-TU instantiation below. The device side (mainloop + kernel +
// quantizer/crop) is pulled in after these.
//
// PREFILL selects the prepared-K prefetch cache in the shared FA2 mainloop.
// Keep it local to this TU so the V2 TUs retain the non-PREFILL path.
#define PREFILL 1
#define CUTLASS_TEST_FOR_CRI 1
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
#include "attention_device.hpp"

#undef PREFILL
#undef CUTLASS_TEST_FOR_CRI

namespace FLASH_NAMESPACE {
namespace {

using namespace cute;
using sycl_hybrid::kHeadDim;
using sycl_hybrid::kGroupSize;
using sycl_hybrid::kSequenceAlignment;
namespace mx_quant = deep_symm::quantization::mx;

// Prepared (quantized + aligned) hybrid operands; the at::Tensors keep the
// device buffers alive for the attention phase.
struct HybridPrep {
    at::Tensor q_quant, k_quant, v_quant;  // MXFP4 Q/K, MXFP8 V payloads
    at::Tensor q_scale, k_scale, v_scale;  // block scales
    at::Tensor workspace;                  // FMHA workspace (may be empty)
    int padded_sequence = 0;
};

// The quantizer reads four contiguous head_dim elements per 64-bit access,
// so the head_dim pitch must be 1 and every row start must be 8-byte aligned:
// the storage base pointer on an 8-byte boundary, and each pitch with a size
// greater than 1 a multiple of four BF16 elements. Canonical HND, canonical
// NHD and sliced QKV-projection views all satisfy this; a view with an
// odd-element base offset (e.g. t[..., 1:129]) or a 4-byte row pitch does
// not and is rejected instead of performing misaligned device loads. The
// prep/quant/crop kernels also index element offsets with int, so the
// storage span must fit the int index math as well.
bool validate_hybrid(const at::Tensor& tensor, char const* name) {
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
std::pair<int, int> hybrid_heads_sequence(at::Tensor const& tensor, bool nhd) {
    return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
               : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

// Element pitches of a rank-4 QKV input in (sequence, head_dim, head) mode
// order, read straight off the tensor. The head_dim pitch is validated to be 1
// and the batch is 1, so the sequence and head pitches are the only layout
// information a reader needs -- which is what lets canonical NHD and a sliced
// QKV-projection view feed the quantizer without a staging copy.
mx_quant::HybridSourceStrides logical_source_strides(at::Tensor const& tensor, bool nhd) {
    return mx_quant::HybridSourceStrides{
        int(nhd ? tensor.stride(1) : tensor.stride(2)), int(tensor.stride(3)), int(nhd ? tensor.stride(2) : tensor.stride(1))};
}

// The V quantizer walks the transposed mode order (head_dim, sequence, head).
mx_quant::HybridSourceStrides transposed_source_strides(mx_quant::HybridSourceStrides seq_first) {
    return mx_quant::HybridSourceStrides{seq_first.s1, seq_first.s0, seq_first.s2};
}

// Vector types for the crop epilogue: one work item converts 8 head_dim
// elements, i.e. one 32 B FP32 load and one 16 B BF16 store. Both layouts keep
// head_dim contiguous and kHeadDim (128) is a multiple of 8, so a vector never
// crosses a row and every access stays naturally aligned.
struct alignas(32) HybridF8 {
    float v[8];
};
struct alignas(16) HybridB8 {
    uint16_t v[8];
};

// Phase 1: MX quantization of Q/K/V. Non-64-aligned sequence lengths are padded
// by the quantizer itself, which reads the logical BF16 tensors and writes the
// pad tail's code+scale pair, so no BF16 padding buffer or pad kernel exists.
HybridPrep hybrid_prep(const at::Tensor& q,
                       const at::Tensor& k,
                       const at::Tensor& v,
                       sycl::queue& queue,
                       int heads,
                       int sequence,
                       bool nhd,
                       const std::vector<at::Tensor>& kv_outputs = {},
                       int valid_kv_len = -1,
                       const int* head_map = nullptr,
                       bool hmt = false) {
    HybridPrep prep;
    int const padded_sequence = cutlass::round_up(sequence, kSequenceAlignment);
    prep.padded_sequence = padded_sequence;
    auto const byte_options = q.options().dtype(at::kByte);
    int64_t const padded_elements = int64_t(heads) * padded_sequence * kHeadDim;

    using ElementQK = cutlass::mx_float4_t<float_e2m1_t>;
    using ElementPV = cutlass::mx_float8_t<float_e4m3_t>;
    using ElementScale = typename ElementQK::ScaleFactorType;
    using ElementQ = typename ElementQK::DataType;
    using ElementV = typename ElementPV::DataType;
    using StrideQ = Stride<int, _1, int, int>;
    using StrideK = Stride<int, _1, int, int>;
    using StrideV = Stride<_1, int, int, int>;
    using StrideScaleQ = Stride<_1, int, int, int>;
    using StrideScaleK = Stride<_1, int, int, int>;
    using StrideScaleV = Stride<_1, int, int, int>;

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

    // The quantizer reads the caller's tensors in place, so these are the
    // inputs themselves: no BF16 buffer is ever padded.
    auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
    auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
    auto* v_src = reinterpret_cast<bfloat16_t const*>(v.data_ptr());

    prep.q_quant = at::empty({padded_elements / 2}, byte_options);
    prep.q_scale = at::empty({int64_t(size(shape_scale_q))}, byte_options);
    if (kv_outputs.empty()) {
        prep.k_quant = at::empty({padded_elements / 2}, byte_options);
        prep.v_quant = at::empty({padded_elements}, byte_options);
        prep.k_scale = at::empty({int64_t(size(shape_scale_k))}, byte_options);
        prep.v_scale = at::empty({int64_t(size(shape_scale_v))}, byte_options);
    } else {
        TORCH_CHECK(kv_outputs.size() == 4, "FP8-mixed direct preparation expects four K/V outputs");
        int64_t const sizes[] = {padded_elements / 2, padded_elements, int64_t(size(shape_scale_k)), int64_t(size(shape_scale_v))};
        char const* names[] = {"key", "value", "key_scale", "value_scale"};
        for (size_t index = 0; index < kv_outputs.size(); ++index) {
            auto const& output = kv_outputs[index];
            TORCH_CHECK(output.is_xpu() && output.device() == q.device() && output.scalar_type() == at::kByte && output.is_contiguous() &&
                            output.dim() == 1 && output.numel() == sizes[index] && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
                        "invalid FP8-mixed ",
                        names[index],
                        " output");
        }
        prep.k_quant = kv_outputs[0];
        prep.v_quant = kv_outputs[1];
        prep.k_scale = kv_outputs[2];
        prep.v_scale = kv_outputs[3];
    }

    // Quantizer SOURCE pitches (mode0, mode1, mode2) are always the caller's
    // LOGICAL pitches. Q/K walk mode0 = sequence, mode1 = head_dim; V walks the
    // transposed mode0 = head_dim, mode1 = sequence; mode2 is always the head.
    // The head_dim pitch is 1 for every accepted layout (checked at the entry),
    // which is what the quantizer's 64-bit loads require, so a layout only
    // changes the sequence/head pitches:
    //   HND  Q/K {D, 1, S*D}    V {1, D, S*D}
    //   NHD  Q/K {H*D, 1, D}    V {1, H*D, D}
    // src_seq_len makes the quantizer write the pad tail itself, which is why no
    // BF16 padding pass runs at all; the padded layouts and scale grids still
    // cover every row the FMHA may read.
    mx_quant::HybridSourceStrides const q_read = logical_source_strides(q, nhd);
    mx_quant::HybridSourceStrides const k_read = logical_source_strides(k, nhd);
    mx_quant::HybridSourceStrides const v_read = transposed_source_strides(logical_source_strides(v, nhd));
    // Keep every query row, but mask invalid K/V before computing group scales.
    // In particular, V scales span 32 tokens, including partially valid groups.
    int const kv_seq_len = valid_kv_len < 0 ? sequence : valid_kv_len;
    // With HMT the Q/K pair is rotated before quantization, so the two operands
    // go through the rotating producer instead of the plain pair launcher. V is
    // never rotated: the transform conditions Q.K^T, and rotating V would change
    // the result rather than its numerical range.
    if (hmt) {
        mx_quant::quantize_mx_qk_hmt_pair_from_bf16_device(queue,
                                                           reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                                           reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                                           q_src,
                                                           k_src,
                                                           make_layout(shape_q, stride_q),
                                                           reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
                                                           reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                                                           make_layout(shape_scale_q, stride_scale_q),
                                                           q_read,
                                                           k_read,
                                                           sequence,
                                                           kv_seq_len);
    } else {
        mx_quant::quantize_mx_pair_from_bf16_device(queue,
                                                       reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                                       reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                                       q_src,
                                                       k_src,
                                                       make_layout(shape_q, stride_q),
                                                       reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>()),
                                                       reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>()),
                                                       make_layout(shape_scale_q, stride_scale_q),
                                                       q_read,
                                                       k_read,
                                                       sequence,
                                                       kv_seq_len,
                                                       head_map);
    }
    mx_quant::quantize_mx_from_bf16_device(queue,
                                              reinterpret_cast<ElementV*>(prep.v_quant.data_ptr<uint8_t>()),
                                              v_src,
                                              make_layout(shape_v, stride_v),
                                              reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>()),
                                              make_layout(shape_scale_v, stride_scale_v),
                                              v_read,
                                              kv_seq_len,
                                              head_map);
    return prep;
}

// Phase 2: hybrid FMHA. Float output uses padded HND storage; BF16 output
// writes directly to the logical NHD tensor through the 16-bit epilogue.
template <int QueryTile, bool AssumeAlignedK, typename OutputElement = bfloat16_t, bool Accumulate = false>
void hybrid_attn(const HybridPrep& prep,
                 sycl::queue& queue,
                 OutputElement* output_padded,
                 int heads,
                 int sequence,
                 int device_id,
                 const at::TensorOptions& byte_options,
                 float* lse_ptr = nullptr,
                 int valid_kv_len = -1,
                 bool nhd = false,
                 const int* head_map = nullptr,
                 int output_heads = -1) {
    using ElementQK = cutlass::mx_float4_t<float_e2m1_t>;
    using ElementPV = cutlass::mx_float8_t<float_e4m3_t>;
    using ElementScale = typename ElementQK::ScaleFactorType;
    using ElementQ = typename ElementQK::DataType;
    using ElementV = typename ElementPV::DataType;
    int const padded_sequence = prep.padded_sequence;
    using StrideQ = Stride<int, _1, int, int>;
    using StrideK = Stride<int, _1, int, int>;
    using StrideV = Stride<_1, int, int, int>;
    using StrideO = Stride<int, _1, int, int>;
    using StrideScaleQ = Stride<_1, int, int, int>;
    using StrideScaleK = Stride<_1, int, int, int>;
    using StrideScaleV = Stride<_1, int, int, int>;

    auto shape_q = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_k = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto shape_v = make_shape(kHeadDim, padded_sequence, heads, 1);
    auto shape_o = make_shape(padded_sequence, kHeadDim, heads, 1);
    auto stride_q = cutlass::make_cute_packed_stride(StrideQ{}, shape_q);
    auto stride_k = cutlass::make_cute_packed_stride(StrideK{}, shape_k);
    auto stride_v = cutlass::make_cute_packed_stride(StrideV{}, shape_v);
    auto stride_o = cutlass::make_cute_packed_stride(StrideO{}, shape_o);
    if constexpr (sizeof(OutputElement) == 2) {
        // The caller's BF16 output is logical-sized, not sequence-padded.
        //
        // `output_heads` is the head count of the DESTINATION tensor: equal to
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

    using QKOp = cute::XE_BDPAS_TT<8, float, ElementQ>;
    using PVOp = cute::XE_BDPAS_TT<8, float, ElementV>;
    static_assert(QueryTile == 256 || QueryTile == 512);
    using ShapeQK = Shape<C<QueryTile>, _64, _128>;
    using ShapePV = Shape<C<QueryTile>, _128, _64>;
    using ShapeOut = Shape<C<QueryTile>, C<kHeadDim>>;
    using SubgroupLayoutQK = Layout<Shape<C<QueryTile / 16>, _1, _1>>;
    using SubgroupLayoutPV = decltype(cutlass::mha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
    using TiledMMAQK = typename cute::TiledMMAHelper<MMA_Atom<QKOp>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename cute::TiledMMAHelper<MMA_Atom<PVOp>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;

    auto make_dummy_tensor = [](auto value, auto stride) {
        return make_tensor(make_gmem_ptr(&value), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };
    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementQ{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(OutputElement{}, StrideO{}));
    using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
    using TensorScaleK = decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
    using TensorScaleV = decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));
    using ProblemShape = cutlass::fmha::kernel::HybridFMHAProblemShape<false>;
    using Scheduler = cutlass::mha::kernel::XeFHMAIndividualTileScheduler<true, true>;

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
    using CollectiveMainloop = fp8_mixed::collective::FMHAFwdMainloop<fp8_mixed::XeDefault<2>,
                                                                      false,
                                                                      true,
                                                                      false,
                                                                      false,
                                                                      false,
                                                                      false,
                                                                      AssumeAlignedK,
                                                                      TiledMMAQK,
                                                                      TiledMMAPV,
                                                                      1,
                                                                      1,
                                                                      TensorQ,
                                                                      TensorK,
                                                                      TensorV,
                                                                      TensorScaleQ,
                                                                      TensorScaleK,
                                                                      TensorScaleV,
                                                                      TensorK,
                                                                      TensorV>;
    using CollectiveEpilogue = cutlass::fmha::collective::
        FMHAFwdEpilogue<CollectiveMainloop, ShapeOut, TensorO, void, void, cute::XeStoreCachePolicy::kUC_WB_UC, Accumulate>;
    using FMHAKernel = cutlass::fmha::kernel::HybridXeFMHAFwdKernel<ProblemShape, CollectiveMainloop, CollectiveEpilogue, Scheduler>;

    typename FMHAKernel::Arguments arguments{{problem_shape,
                                              reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>()),
                                              stride_q,
                                              reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>()),
                                              stride_k,
                                              reinterpret_cast<ElementV*>(prep.v_quant.data_ptr<uint8_t>()),
                                              stride_v,
                                              output_padded,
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

    TORCH_CHECK(
        FMHAKernel::can_implement(arguments), "attn_fp8_mixed: kernel cannot implement S=", sequence, ", H=", heads, ", D=", kHeadDim);
    size_t const workspace_size = FMHAKernel::get_workspace_size(arguments);
    at::Tensor workspace;
    void* workspace_ptr = nullptr;
    if (workspace_size != 0) {
        workspace = at::empty({int64_t(workspace_size)}, byte_options);
        workspace_ptr = workspace.data_ptr();
    }
    auto const status = FMHAKernel::initialize_workspace(arguments, workspace_ptr);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "attn_fp8_mixed: failed to initialize the kernel workspace");
    auto params = FMHAKernel::to_underlying_arguments(arguments, workspace_ptr);
    sycl_hybrid::launch_fmha<FMHAKernel>(queue, params);
}

// Ring merge is an epilogue specialization: no round LSE, FP32 output
// scratch, crop/merge launch, or workgroup barrier is required for merging.
void hybrid_prepared_into(const HybridPrep& prep,
                          at::Tensor& o,
                          bool nhd,
                          int heads,
                          int sequence,
                          float* lse_ptr,
                          float* merge_lse_ptr = nullptr,
                          int valid_kv_len = -1,
                          const int* head_map = nullptr,
                          int output_heads = -1) {
    c10::DeviceGuard device_guard(o.device());
    auto xpu_stream = c10::xpu::getCurrentXPUStream(o.get_device());
    sycl::queue& queue = xpu_stream.queue();
    int const device_id = o.get_device();

    // The final KV panel, not the query storage length, decides whether the
    // mainloop must mask its K remainder.
    bool const aligned_k = ((valid_kv_len < 0 ? sequence : valid_kv_len) % kSequenceAlignment) == 0;
    // Use Q256/SG16 through the 37th complete 256-row tile.
    bool const short_sequence = sequence <= 37 * 256;
    auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
    auto const byte_options = o.options().dtype(at::kByte);
    if (merge_lse_ptr != nullptr) {
        if (short_sequence) {
            if (aligned_k)
                hybrid_attn<256, true, bfloat16_t, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
            else
                hybrid_attn<256, false, bfloat16_t, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        } else {
            if (aligned_k)
                hybrid_attn<512, true, bfloat16_t, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
            else
                hybrid_attn<512, false, bfloat16_t, true>(
                    prep, queue, output, heads, sequence, device_id, byte_options, merge_lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        }
        return;
    }
    if (short_sequence) {
        if (aligned_k)
            hybrid_attn<256, true>(prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        else
            hybrid_attn<256, false>(prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
    } else {
        if (aligned_k)
            hybrid_attn<512, true>(prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
        else
            hybrid_attn<512, false>(prep, queue, output, heads, sequence, device_id, byte_options, lse_ptr, valid_kv_len, nhd, head_map, output_heads);
    }
}

}  // namespace

// Hybrid attention main path: MXFP4 Q/K + MXFP8 P/V over an arbitrary, possibly
// non-contiguous subset of the caller's heads.
//
// Only the selected heads are quantized (the quantizers redirect their SOURCE
// read through `head_map` while compact staging stays slot-indexed) and the
// FMHA epilogue writes each result straight back to its original head in the
// caller's own tensor. No BF16 gather and no separate scatter pass.
void attn_fp8_mixed_fwd_mapped(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                               at::Tensor& o, bool nhd, const at::Tensor& lse,
                               const at::Tensor& head_map, bool merge = false,
                               int64_t valid_kv_len = -1) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
                "attn_fp8_mixed_fwd_mapped requires BF16 XPU rank-4 Q/K/V with a "
                "contiguous head_dim and int-range element offsets");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && o.device() == q.device(),
                "attn_fp8_mixed_fwd_mapped: Q/K/V/O must be on the same XPU device");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(),
                "attn_fp8_mixed_fwd_mapped is forward/inference-only");
    // A ring round passes a full-length Q block with one K/V block, so only the
    // non-sequence axes must match; the single-card path still has Sq == Skv.
    TORCH_CHECK(o.sizes() == q.sizes(),
                "attn_fp8_mixed_fwd_mapped: O must have Q's shape");
    TORCH_CHECK(k.sizes() == v.sizes(),
                "attn_fp8_mixed_fwd_mapped: K/V must have identical shapes");
    // NHD is [B, S, H, D] (head axis 2); HND is [B, H, S, D] (head axis 1).
    // Do not compare the sequence axis: ring Q is full-length, K/V is a block.
    int const head_axis = nhd ? 2 : 1;
    TORCH_CHECK(k.size(0) == q.size(0) &&
                    k.size(head_axis) == q.size(head_axis) &&
                    k.size(3) == q.size(3),
                "attn_fp8_mixed_fwd_mapped: K/V must match Q on batch, heads, "
                "and head_dim");
    TORCH_CHECK(o.scalar_type() == at::kBFloat16 && o.dim() == 4,
                "attn_fp8_mixed_fwd_mapped: o must be BF16 rank-4");
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim,
                "attn_fp8_mixed_fwd_mapped requires B=1 and D=128");
    TORCH_CHECK(head_map.defined() && head_map.is_xpu() && head_map.device() == q.device() &&
                    head_map.scalar_type() == at::kInt && head_map.is_contiguous() && head_map.dim() == 1,
                "attn_fp8_mixed_fwd_mapped requires a contiguous int32 head map on Q's device");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(heads > 0 && sequence > 0,
                "attn_fp8_mixed_fwd_mapped: H and S must be positive");
    // A ring round pairs a full-length Q block with one K/V block, so Skv may
    // differ from Sq. The single-card path still passes Sq == Skv.
    int const kv_sequence = hybrid_heads_sequence(k, nhd).second;
    TORCH_CHECK(kv_sequence > 0,
                "attn_fp8_mixed_fwd_mapped: Skv must be positive");
    int64_t const selected = head_map.numel();
    TORCH_CHECK(selected > 0 && selected <= heads,
                "attn_fp8_mixed_fwd_mapped: the head map must select between 1 and H heads");
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                    sequence <= std::numeric_limits<int>::max() - (kSequenceAlignment - 1),
                "attn_fp8_mixed_fwd_mapped: H and padded S must fit in a 32-bit index");
    if (lse.defined() && lse.numel() > 0) {
        TORCH_CHECK(lse.is_xpu() && lse.device() == q.device() && lse.dim() == 3 &&
                        lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                        ((lse.size(0) == q.size(0) && lse.size(1) == heads && lse.size(2) == sequence) ||
                         (lse.size(0) == q.size(0) && lse.size(1) == sequence && lse.size(2) == heads)),
                    "attn_fp8_mixed_fwd_mapped: lse must be packed contiguous float32 "
                    "[B, H, S] (or empty to disable the LSE store)");
    }
    float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    const int* map = head_map.data_ptr<int>();
    int const selected_heads = int(selected);
    // Same contract as the MXFP4 mapped path: bound the quantizer's group scales
    // and the attention extent at the valid rows when a ring round trims K/V.
    int const kv_len = valid_kv_len < 0 ? sequence : int(valid_kv_len);
    TORCH_CHECK(kv_len > 0 && kv_len <= sequence,
                "attn_fp8_mixed_fwd_mapped: valid_kv_len must be in [1, Skv] or -1");
    auto prep = hybrid_prep(q, k, v, queue, selected_heads, sequence, nhd, {}, kv_len, map);
    hybrid_prepared_into(prep, o, nhd, selected_heads, sequence, lse_ptr, merge ? lse_ptr : nullptr, kv_len, map, heads);
}

void attn_fp8_mixed_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, bool nhd, const at::Tensor& lse) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
                "attn_fp8_mixed requires BF16 XPU rank-4 Q/K/V with a "
                "contiguous head_dim and int-range element offsets");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "attn_fp8_mixed: q, k, and v must be on the same XPU device");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "attn_fp8_mixed is forward/inference-only");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "attn_fp8_mixed: q, k, and v must have identical [B,H,S,D]");
    // The crop epilogue addresses the output directly on q's queue, so unlike
    // Q/K/V the output must be packed in its own layout on the same device.
    TORCH_CHECK(o.is_xpu() && o.device() == q.device() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.sizes() == q.sizes(),
                "attn_fp8_mixed: o must be packed contiguous BF16 on the "
                "same device as Q, matching Q's sizes");
    TORCH_CHECK(q.size(0) == 1, "attn_fp8_mixed supports B=1 only");
    TORCH_CHECK(q.size(3) == kHeadDim, "attn_fp8_mixed: only D=128");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(heads > 0, "attn_fp8_mixed: Hq=Hkv must be positive");
    TORCH_CHECK(sequence > 0, "attn_fp8_mixed: S must be positive");
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() && sequence <= std::numeric_limits<int>::max() - (kSequenceAlignment - 1),
                "attn_fp8_mixed: H and padded S must fit in a 32-bit index");
    if (lse.defined() && lse.numel() > 0) {
        TORCH_CHECK(lse.is_xpu() && lse.device() == q.device() && lse.dim() == 3 && lse.scalar_type() == at::kFloat &&
                        lse.is_contiguous() && ((lse.size(0) == q.size(0) && lse.size(1) == heads && lse.size(2) == sequence) ||
                         (lse.size(0) == q.size(0) && lse.size(1) == sequence && lse.size(2) == heads)),
                    "attn_fp8_mixed: lse must be packed contiguous float32 "
                    "[B, H, S] (or empty to disable the LSE store)");
    }
    float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = hybrid_prep(q, k, v, queue, heads, sequence, nhd);
    hybrid_prepared_into(prep, o, nhd, heads, sequence, lse_ptr);
}

// Storage order is Q, K, V, Q-scale, K-scale, V-scale. Only K/V and their
// scales need transport; the same prepared Q is reused for every ring round.
std::vector<at::Tensor> quantize_fp8_mixed(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
        "quantize_fp8_mixed requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
        "quantize_fp8_mixed requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_fp8_mixed is inference-only");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
        "quantize_fp8_mixed requires B=1, H>0, S>0, D=128");
    if (valid_kv_len == -1) valid_kv_len = sequence;  // Legacy calls omit the length.
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = hybrid_prep(q, k, v, queue, heads, sequence, nhd, {}, int(valid_kv_len));
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

std::vector<at::Tensor> quantize_fp8_mixed_into(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const std::vector<at::Tensor>& kv_outputs, bool nhd, int64_t valid_kv_len) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
                "quantize_fp8_mixed_into requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "quantize_fp8_mixed_into requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_fp8_mixed_into is inference-only");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                "quantize_fp8_mixed_into requires B=1, H>0, S>0, D=128");
    if (valid_kv_len == -1) valid_kv_len = sequence;
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = hybrid_prep(q, k, v, queue, heads, sequence, nhd, kv_outputs, int(valid_kv_len));
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

// Whole-tensor HMT variants: same prepare path, but with the Q/K Walsh-Hadamard
// rotation enabled. Kept as separate entry points so a caller that wants the
// rotation on every head does not have to go through phhybrid's head split.
std::vector<at::Tensor> quantize_fp8_mixed_hmt(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool nhd, int64_t valid_kv_len) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
        "quantize_fp8_mixed_hmt requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
        "quantize_fp8_mixed_hmt requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_fp8_mixed_hmt is inference-only");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
        "quantize_fp8_mixed_hmt requires B=1, H>0, S>0, D=128");
    if (valid_kv_len == -1) valid_kv_len = sequence;
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = hybrid_prep(q, k, v, queue, heads, sequence, nhd, {}, int(valid_kv_len), nullptr, true);
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

std::vector<at::Tensor> quantize_fp8_mixed_hmt_into(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const std::vector<at::Tensor>& kv_outputs,
    bool nhd,
    int64_t valid_kv_len) {
    TORCH_CHECK(validate_hybrid(q, "q") && validate_hybrid(k, "k") && validate_hybrid(v, "v"),
                "quantize_fp8_mixed_hmt_into requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device() && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "quantize_fp8_mixed_hmt_into requires matching Q/K/V shapes and devices");
    TORCH_CHECK(!q.requires_grad() && !k.requires_grad() && !v.requires_grad(), "quantize_fp8_mixed_hmt_into is inference-only");
    auto const [heads, sequence] = hybrid_heads_sequence(q, nhd);
    TORCH_CHECK(q.size(0) == 1 && q.size(3) == kHeadDim && heads > 0 && sequence > 0,
                "quantize_fp8_mixed_hmt_into requires B=1, H>0, S>0, D=128");
    if (valid_kv_len == -1) valid_kv_len = sequence;
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence, "valid_kv_len must be in [0, sequence]");
    int64_t const padded = cutlass::round_up(int64_t(sequence), int64_t(kSequenceAlignment));
    TORCH_CHECK(int64_t(heads) * padded * kHeadDim <= std::numeric_limits<int>::max(), "prepared operand offsets must fit in int32");
    c10::DeviceGuard device_guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto prep = hybrid_prep(q, k, v, queue, heads, sequence, nhd, kv_outputs, int(valid_kv_len), nullptr, true);
    return {prep.q_quant, prep.k_quant, prep.v_quant, prep.q_scale, prep.k_scale, prep.v_scale};
}

void attn_fp8_mixed_from_prepared(const std::vector<at::Tensor>& tensors,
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
    int64_t const sizes[] = {elements / 2, elements / 2, elements, elements / kGroupSize, elements / kGroupSize, elements / kGroupSize};
    for (size_t i = 0; i < tensors.size(); ++i) {
        auto const& t = tensors[i];
        TORCH_CHECK(t.is_xpu() && t.device() == o.device() && t.scalar_type() == at::kByte && t.is_contiguous() && t.dim() == 1 &&
                        t.numel() == sizes[i] && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                    "invalid prepared operand ",
                    i,
                    ": expected aligned packed uint8 storage");
    }
    TORCH_CHECK(lse.is_xpu() && lse.device() == o.device() && lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                    (lse.numel() == 0 || (lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == heads && lse.size(2) == sequence)),
                "prepared LSE must be empty or float32 [1,H,S] on the output device");
    TORCH_CHECK(!merge || lse.numel() != 0, "merging requires the running float32 [1,H,S] LSE accumulator");
    TORCH_CHECK(valid_kv_len > 0 && valid_kv_len <= sequence, "valid_kv_len must be in [1, sequence]");
    HybridPrep prep;
    prep.q_quant = tensors[0];
    prep.k_quant = tensors[1];
    prep.v_quant = tensors[2];
    prep.q_scale = tensors[3];
    prep.k_scale = tensors[4];
    prep.v_scale = tensors[5];
    prep.padded_sequence = int(padded);
    float* lse_ptr = lse.numel() ? lse.data_ptr<float>() : nullptr;
    hybrid_prepared_into(prep, o, nhd, int(heads), int(sequence), merge ? nullptr : lse_ptr, merge ? lse_ptr : nullptr, int(valid_kv_len));
}

}  // namespace FLASH_NAMESPACE
