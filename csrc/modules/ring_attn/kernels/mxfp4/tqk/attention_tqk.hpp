/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Host dispatch for the transposed-QK dense BF16-score MXFP4 FMHA
 * (TqkXeFMHAFwdKernel) and its panel-format quantizers. Included by attention.cpp inside
 * FLASH_NAMESPACE's anonymous namespace (the only MXFP4 build unit), after PureTypes / bf16_scores_enabled /
 * qkv_uos_enabled.
 *
 * Operand format ("panel format", tqk_format below): Q plain (the same bytes layout as DeepSymm's Q), K and V^T as
 * 64-key 4 KB VNNI panels with per-panel A-scale order (sage_v3_tqk_quant.hpp). The six buffers have the sizes of
 * DeepSymm's prepared operands, so the ring's staging slots, IPC arenas and copies are unchanged.
 *
 * Prepared operand and ring contracts:
 *   - the ring merge runs in the kernel's epilogue (TqkFwdEpilogue<..., Accumulate=true>, DeepSymm's formula) on the
 *     caller's BF16 O and [1, H, S] log2 LSE;
 *   - O is written as BF16 in the caller's NHD or HND layout;
 *   - the K/V extent is valid_kv_len (padded chunk), the Q rows are all `sequence` rows;
 *   - Q tile: 256 rows, or 512 above kQ256MaxSequence, for every prepared call;
 *   - no fold, no hmt repack, no head map (those calls keep DeepSymm's kernel and format).
 **************************************************************************************************/
#pragma once

namespace tqk_q = ::deep_symm::ring_attn::tqk;

// Minimum K/V block length for panel storage.
constexpr int kTqkMinSequenceKV = 1024;

// DEEPSYMM_MXFP4_TQK=0 disables TQK at run time (read on every call, like the score-mode variable): the
// quantizers then never write the panel format. The Python side applies the same rule (quantization.py).
bool tqk_env_enabled() {
    char const* value = std::getenv("DEEPSYMM_MXFP4_TQK");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

// The panel format applies to a K/V block of `sequence` rows (the block length, equal on every ring rank, not the
// per-rank valid length). The tqk kernel is BF16-score only and its quantizers use the UOS rule only.
bool tqk_format(int sequence) {
    return tqk_env_enabled() && bf16_scores_enabled() && qkv_uos_enabled() && sequence >= kTqkMinSequenceKV;
}

// The TQK row and V^T quantizers use 16-byte loads.
bool tqk_source_aligned(at::Tensor const& t) {
    if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 != 0) return false;
    for (int dim = 0; dim < 3; ++dim) {
        if (t.size(dim) > 1 && (t.stride(dim) * 2) % 16 != 0) return false;
    }
    return true;
}

// (sequence, head_dim, head) pitches of a rank-4 input, and the transposed (head_dim, sequence, head) order of V.
tqk_q::SourceStrides tqk_source_strides(at::Tensor const& t, bool nhd) {
    return tqk_q::SourceStrides{nhd ? t.stride(1) : t.stride(2), t.stride(3), nhd ? t.stride(2) : t.stride(1)};
}
tqk_q::SourceStrides tqk_transposed(tqk_q::SourceStrides s) { return tqk_q::SourceStrides{s.s1, s.s0, s.s2}; }

// Quantize Q / K / V for the panel-format path without folding or HMT. K / V rows at or past valid_kv_len
// (and the 64-row pad) get code 0 / scale 127, as DeepSymm's quantizers write them. Sources that are not 16-byte
// aligned are copied first so the format does not depend on per-rank alignment.
PurePrep tqk_prep(const at::Tensor& q_in,
                  const at::Tensor& k_in,
                  const at::Tensor& v_in,
                  sycl::queue& queue,
                  int heads,
                  int sequence,
                  bool nhd,
                  const std::vector<at::Tensor>& kv_outputs,
                  int valid_kv_len,
                  bool skip_q = false) {
    // skip_q: Q is not read here (the fused first round reads its own, aligned, Q source), so no Q copy.
    at::Tensor const q = skip_q || tqk_source_aligned(q_in) ? q_in : q_in.clone(at::MemoryFormat::Contiguous);
    at::Tensor const k = tqk_source_aligned(k_in) ? k_in : k_in.clone(at::MemoryFormat::Contiguous);
    at::Tensor const v = tqk_source_aligned(v_in) ? v_in : v_in.clone(at::MemoryFormat::Contiguous);
    using Types = PureTypes<256, true>;
    using ElementQ = typename Types::ElementQ;
    using ElementScale = typename Types::ElementScale;
    constexpr int kScaleGroups = kHeadDim / kGroupSize;
    PurePrep prep;
    int const padded = cutlass::round_up(sequence, kSequenceAlignment);
    prep.padded_sequence = padded;
    auto const byte_options = q.options().dtype(at::kByte);
    int64_t const elements = int64_t(heads) * padded * kHeadDim;
    int64_t const scale_bytes = int64_t(heads) * padded * kScaleGroups;
    prep.q_quant = at::empty({elements / 2}, byte_options);
    prep.q_scale = at::empty({scale_bytes}, byte_options);
    if (kv_outputs.empty()) {
        prep.k_quant = at::empty({elements / 2}, byte_options);
        prep.v_quant = at::empty({elements / 2}, byte_options);
        prep.k_scale = at::empty({scale_bytes}, byte_options);
        prep.v_scale = at::empty({scale_bytes}, byte_options);
    } else {
        TORCH_CHECK(kv_outputs.size() == 4, "MXFP4 direct preparation expects four K/V outputs");
        int64_t const sizes[] = {elements / 2, elements / 2, scale_bytes, scale_bytes};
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
    int const kv_seq_len = valid_kv_len < 0 ? sequence : valid_kv_len;
    auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
    auto* k_src = reinterpret_cast<bfloat16_t const*>(k.data_ptr());
    auto* v_src = reinterpret_cast<bfloat16_t const*>(v.data_ptr());
    auto* q_quant = reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>());
    auto* k_quant = reinterpret_cast<ElementQ*>(prep.k_quant.data_ptr<uint8_t>());
    auto* v_quant = reinterpret_cast<ElementQ*>(prep.v_quant.data_ptr<uint8_t>());
    auto* q_scale = reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>());
    auto* k_scale = reinterpret_cast<ElementScale*>(prep.k_scale.data_ptr<uint8_t>());
    auto* v_scale = reinterpret_cast<ElementScale*>(prep.v_scale.data_ptr<uint8_t>());
    // skip_q: Q rows are left to the first attention round (fused Q quantize, tqk_attn fuse_q_src).
    tqk_q::quantize_qk_rows(queue, q_quant, q_src, q_scale, k_quant, k_src, k_scale, skip_q ? 0 : padded, padded, heads,
                            int64_t(padded) * kHeadDim, int64_t(padded) * kHeadDim, 1, padded,
                            int64_t(padded) * kScaleGroups, int64_t(padded) * kScaleGroups, tqk_source_strides(q, nhd),
                            tqk_source_strides(k, nhd), sequence, kv_seq_len);
    tqk_q::quantize_vt(queue, v_quant, v_src, v_scale, tqk_transposed(tqk_source_strides(v, nhd)), kv_seq_len, padded,
                       heads, int64_t(padded) * kHeadDim, int64_t(padded) * kScaleGroups);
    // Clones (if any) are released on return; the caching allocator reuses them in stream order, after the
    // quantizers queued above on the same in-order queue.
    return prep;
}

// TQK FMHA on panel-format operands without folding (FoldPass 0), writing BF16 O in the caller's layout. Accumulate:
// merge into O and the running LSE (lse_ptr = the [1, H, S] accumulator); otherwise lse_ptr (may be null) receives
// the round's log2 LSE.
template <int QueryTile, bool AssumeAlignedK, bool Accumulate, int PVOrder = TQK_PV_ORDER, bool FuseQ = false>
void tqk_attn(const PurePrep& prep,
              sycl::queue& queue,
              bfloat16_t* output,
              int heads,
              int sequence,
              int kv_len,
              int device_id,
              float* lse_ptr,
              bool nhd,
              const at::Tensor* fuse_q_src = nullptr) {
    using Types = PureTypes<QueryTile, true>;
    using ElementQ = typename Types::ElementQ;
    using ElementScale = typename Types::ElementScale;
    int const padded = prep.padded_sequence;

    auto shape_q = make_shape(padded, kHeadDim, heads, 1);
    auto shape_k = make_shape(padded, kHeadDim, heads, 1);
    auto shape_v = make_shape(kHeadDim, padded, heads, 1);
    auto stride_q = cutlass::make_cute_packed_stride(typename Types::StrideQ{}, shape_q);
    auto stride_k = cutlass::make_cute_packed_stride(typename Types::StrideK{}, shape_k);
    auto stride_v = cutlass::make_cute_packed_stride(typename Types::StrideV{}, shape_v);
    // BF16 O, not padded, in the caller's layout (DeepSymm's pure_attn does the same).
    typename Types::StrideO stride_o = nhd ? make_stride(heads * kHeadDim, _1{}, kHeadDim, sequence * heads * kHeadDim)
                                           : make_stride(kHeadDim, _1{}, sequence * kHeadDim, sequence * heads * kHeadDim);
    auto stride_scale_q = cutlass::make_cute_packed_stride(typename Types::StrideScaleQ{},
                                                           make_shape(padded, kHeadDim / kGroupSize, heads, 1));
    auto stride_scale_k = cutlass::make_cute_packed_stride(typename Types::StrideScaleK{},
                                                           make_shape(padded, kHeadDim / kGroupSize, heads, 1));
    auto stride_scale_v = cutlass::make_cute_packed_stride(typename Types::StrideScaleV{},
                                                           make_shape(kHeadDim, padded / kGroupSize, heads, 1));

    using ProblemShape = typename Types::ProblemShape;
    ProblemShape problem_shape;
    problem_shape.batch = 1;
    problem_shape.num_heads_q = heads;
    problem_shape.num_heads_kv = heads;
    problem_shape.seq_len_qo = sequence;
    problem_shape.seq_len_kv = kv_len;
    problem_shape.seq_len_kv_cache = 0;
    problem_shape.head_size_qk = kHeadDim;
    problem_shape.head_size_vo = kHeadDim;

    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = device_id;
    // Xe-core count (tqk_phase_delay maps first-wave work-groups to cores with it).
    auto const& sycl_device = queue.get_device();
    hw_info.sm_count = int(sycl_device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                           sycl_device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());

    using TensorO = decltype(pure_dummy_tensor(bfloat16_t{}, typename Types::StrideO{}));
    using Mainloop = sage_v3_tqk::collective::FMHAFwdMainloop<TQK_STAGES,
                                                              AssumeAlignedK,
                                                              typename Types::TiledMMAQK,
                                                              typename Types::TiledMMAPV,
                                                              typename Types::TensorQ,
                                                              typename Types::TensorK,
                                                              typename Types::TensorV,
                                                              typename Types::TensorScaleQ,
                                                              typename Types::TensorScaleK,
                                                              typename Types::TensorScaleV,
                                                              0,
                                                              PVOrder>;
    using Epilogue = cutlass::fmha::collective::
        TqkFwdEpilogue<Mainloop, typename Types::ShapeOut, TensorO, void, cute::XeStoreCachePolicy::kUC_WB_UC, Accumulate>;
    using FMHAKernel =
        cutlass::fmha::kernel::TqkXeFMHAFwdKernel<ProblemShape, Mainloop, Epilogue, cutlass::fmha::kernel::TqkGroupedTileScheduler,
                                                  FuseQ>;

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
                                              kGroupSize},
                                             {1.0f / sycl::sqrt(float(kHeadDim))},
                                             {lse_ptr, sequence, heads},
                                             hw_info};
    TORCH_CHECK(FMHAKernel::can_implement(arguments), "attn_mxfp4 (tqk): kernel cannot implement S=", sequence, ", Skv=", kv_len,
                ", H=", heads);
    auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
    if constexpr (FuseQ) {
        TORCH_CHECK(fuse_q_src != nullptr, "attn_mxfp4 (tqk): fused-Q instantiation without a BF16 Q source");
        // Same functor fields as tqk_prep's quantize_qk_rows for Q (W = 0); the [1] entries are unused.
        constexpr int kScaleGroups = kHeadDim / kGroupSize;
        using FuseQFn = typename FMHAKernel::FuseQFunctor;
        auto* q_quant = reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>());
        auto* q_scale = reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>());
        auto* q_src = reinterpret_cast<bfloat16_t const*>(fuse_q_src->data_ptr());
        auto const q_strides = tqk_source_strides(*fuse_q_src, nhd);
        int64_t const head_stride = int64_t(padded) * kHeadDim, scale_head_stride = int64_t(padded) * kScaleGroups;
        params.fuse_q = FuseQFn{{q_quant, q_quant},
                              {q_src, q_src},
                              {q_scale, q_scale},
                              {padded, 0},
                              kHeadDim,
                              1,
                              {head_stride, head_stride},
                              1,
                              padded,
                              {scale_head_stride, scale_head_stride},
                              {q_strides, q_strides},
                              {sequence, sequence},
                              {}};
    }
    sycl_pure::launch_fmha<FMHAKernel>(queue, params);
}

// Q-only standalone quantize (the same quantize_qk_rows launch as tqk_prep, 0 K rows) into the
// prepared Q / Q-scale buffers of a deferred query. Used when a fused-Q source reaches a merge round (the ring never
// does this: its first executed round is a non-merge one), so that every caller stays correct.
void tqk_quantize_q_only(const PurePrep& prep, sycl::queue& queue, const at::Tensor& q, int heads, int sequence, bool nhd) {
    using Types = PureTypes<256, true>;
    using ElementQ = typename Types::ElementQ;
    using ElementScale = typename Types::ElementScale;
    constexpr int kScaleGroups = kHeadDim / kGroupSize;
    int const padded = prep.padded_sequence;
    auto* q_src = reinterpret_cast<bfloat16_t const*>(q.data_ptr());
    auto* q_quant = reinterpret_cast<ElementQ*>(prep.q_quant.data_ptr<uint8_t>());
    auto* q_scale = reinterpret_cast<ElementScale*>(prep.q_scale.data_ptr<uint8_t>());
    tqk_q::quantize_qk_rows(queue, q_quant, q_src, q_scale, q_quant, q_src, q_scale, padded, 0, heads,
                            int64_t(padded) * kHeadDim, int64_t(padded) * kHeadDim, 1, padded,
                            int64_t(padded) * kScaleGroups, int64_t(padded) * kScaleGroups, tqk_source_strides(q, nhd),
                            tqk_source_strides(q, nhd), sequence, sequence);
}

// The fused-Q kernel is instantiated for non-merge rounds only (FuseQ = true); merge rounds always use the plain
// kernel (a deferred Q reaching a merge round is quantized first by tqk_quantize_q_only).
template <int QueryTile, bool Accumulate, int PVOrder = TQK_PV_ORDER>
void tqk_attn_aligned(const PurePrep& prep, sycl::queue& queue, bfloat16_t* output, int heads, int sequence, int kv_len,
                      int device_id, float* lse_ptr, bool nhd, const at::Tensor* fuse_q_src = nullptr) {
    bool const aligned = kv_len % kSequenceAlignment == 0;
    if constexpr (!Accumulate) {
        if (fuse_q_src != nullptr) {
            if (aligned)
                tqk_attn<QueryTile, true, Accumulate, PVOrder, true>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
            else
                tqk_attn<QueryTile, false, Accumulate, PVOrder, true>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
            return;
        }
    } else {
        if (fuse_q_src != nullptr)
            tqk_quantize_q_only(prep, queue, *fuse_q_src, heads, sequence, nhd);
    }
    if (aligned)
        tqk_attn<QueryTile, true, Accumulate, PVOrder>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd);
    else
        tqk_attn<QueryTile, false, Accumulate, PVOrder>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd);
}

// TQK_DEVICE_SELECT (tqk_tune.hpp): the SKU4 tuning (Q tile TQK_SKU4_QTILE, unpaired PV TQK_SKU4_PV_ORDER) only on
// CRI SKU4 (PCI device 0x674f / 0x6751), where every bdpas costs 8.8 clk paired or not; elsewhere (SKU1 0x674c, where a {Fwd}
// pair costs half, and unknown devices) use Q256 with paired PV. Timing-only choice: same results.
bool tqk_sku4(sycl::queue& queue) {
    sycl::device const dev = queue.get_device();
    if (!dev.has(sycl::aspect::ext_intel_device_id)) return false;
    unsigned const id = dev.get_info<sycl::ext::intel::info::device::device_id>();
    return id == 0x674f || id == 0x6751;
}

// One prepared round on panel-format operands: Q tile 256 (512 above kQ256MaxSequence).
void tqk_prepared_into(const PurePrep& prep, at::Tensor& o, bool nhd, int heads, int sequence, float* lse_ptr, bool merge,
                       int kv_len, const at::Tensor* fuse_q_src = nullptr) {
    c10::DeviceGuard device_guard(o.device());
    sycl::queue& queue = c10::xpu::getCurrentXPUStream(o.get_device()).queue();
    int const device_id = o.get_device();
    auto* output = reinterpret_cast<bfloat16_t*>(o.data_ptr());
#if TQK_DEVICE_SELECT
    if (sequence <= kQ256MaxSequence && tqk_sku4(queue)) {
        constexpr int kTile = TQK_SKU4_QTILE;
        constexpr int kPV = TQK_SKU4_PV_ORDER;
        if (merge)
            tqk_attn_aligned<kTile, true, kPV>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
        else
            tqk_attn_aligned<kTile, false, kPV>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
        return;
    }
#endif
    if (sequence <= kQ256MaxSequence) {
        constexpr int kTile = TQK_QTILE;
        if (merge)
            tqk_attn_aligned<kTile, true>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
        else
            tqk_attn_aligned<kTile, false>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
    } else {
        if (merge)
            tqk_attn_aligned<512, true>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
        else
            tqk_attn_aligned<512, false>(prep, queue, output, heads, sequence, kv_len, device_id, lse_ptr, nhd, fuse_q_src);
    }
}
