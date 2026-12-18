// Verbatim port of vllm-xpu-kernels' MoE-layout MXFP4 / MXFP8 activation quantizers.
//
// The kernels live in ./vllm_quant (copied unchanged from vllm-xpu-kernels csrc/). The launch heuristics below are
// copied from per_token_group_quant_mxfp4 (csrc/quantization/fp4/mxfp4_quant.cpp) and per_token_group_quant_fp8
// (csrc/quantization/fp8/fp8_quant.cpp), restricted to the expert_scale_desc (MoE) path with BF16 input. The mxfp8
// kernel class is defined in vllm's fp8_quant.cpp, so it is copied here unchanged as well.
#define VLLM_QUANT_KERNEL_NS deepsymm_quant_kernels
#define VLLM_XPU_ENABLE_XE3 1

#include "quantize.hpp"

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <algorithm>
#include <limits>
#include <type_traits>

#include "quant_ns.h"
#include "quantization/fp4/mxfp4_quant.h"
#include "quantization/fp8/fp8_quant_asm.h"
#include "quantization/moe_scale_layout.h"
#include "quantization/mx_quant_utils.h"

namespace vllm {
inline namespace VLLM_QUANT_KERNEL_NS {

// MXFP8 of 16-bit input, one lane per 16-byte vector, so a group consists of 4
// lanes: vector v is in group v / 4. kMoE selects the routed MoE scale
// surface; row- vs column-major is a uniform runtime switch (binary size).
template <typename scalar_t, typename fp8_type, typename scale_t, bool kMoE>
class per_token_group_quant_mxfp8_kernel {
private:
    fp8_type* __restrict__ out;
    scale_t* __restrict__ scale;
    scalar_t const* __restrict__ input;
    const int num_vecs;
    float eps;
    const int scale_num_rows;
    const int scale_stride;
    MoEScaleLayout moe_layout;
    mx::ScaleLayout layout;
    // deepsymm: device-side routed row count and vectors per row; vectors past them are skipped.
    const int* num_valid_tokens_ptr;
    const int vecs_per_row;

public:
    per_token_group_quant_mxfp8_kernel(fp8_type* out_,
                                       scale_t* scale_,
                                       scalar_t const* input_,
                                       const int num_vecs_,
                                       float eps_,
                                       const int scale_num_rows_,
                                       const int scale_stride_,
                                       MoEScaleLayout moe_layout_,
                                       mx::ScaleLayout layout_,
                                       const int* num_valid_tokens_ptr_ = nullptr,
                                       const int vecs_per_row_ = 1)
        : out(out_),
          scale(scale_),
          input(input_),
          num_vecs(num_vecs_),
          eps(eps_),
          scale_num_rows(scale_num_rows_),
          scale_stride(scale_stride_),
          moe_layout(moe_layout_),
          layout(layout_),
          num_valid_tokens_ptr(num_valid_tokens_ptr_),
          vecs_per_row(vecs_per_row_) {}

    void operator() [[sycl::reqd_sub_group_size(32), sycl::reqd_work_group_size(mx::kWorkGroupSize)]] (sycl::nd_item<1> item) const {
        constexpr int VEC = mx::kVec;
        const int v = mx::flat_index(item);
        const int valid_vecs = num_valid_tokens_ptr != nullptr
            ? static_cast<int>(std::min<int64_t>(num_vecs, static_cast<int64_t>(std::max(*num_valid_tokens_ptr, 0)) * vecs_per_row))
            : num_vecs;
        const bool active = v < valid_vecs;

        float x[VEC];
        float absmax = eps;
        if (active) {
            const auto xv = reinterpret_cast<const vec_n_t<scalar_t, VEC>*>(input)[v];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                x[k] = static_cast<float>(xv.val[k]);
                absmax = sycl::fmax(absmax, sycl::fabs(x[k]));
            }
        }
        auto sg = item.get_sub_group();
        absmax = mx::group_absmax(sg, absmax, mx::kLanesPerGroup);
        float inv_scale;
        const float y_s = mx::mxfp8_scale<fp8_type>(absmax, inv_scale);

        const bool packed_e8m0 = !kMoE && !std::is_same_v<scale_t, float> && layout == mx::ScaleLayout::kRowMajor;
        if (packed_e8m0) {
            using scale8_t = vec_n_t<uint8_t, 8>;
            const uint32_t e = MoEScaleLayout::encode(y_s);
            scale8_t packed;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                packed.val[k] = static_cast<uint8_t>(sycl::select_from_group(sg, e, k * mx::kLanesPerGroup));
            }
            if (active && sg.get_local_linear_id() == 0) {
                const int g = v / mx::kLanesPerGroup;
                const int num_g = num_vecs / mx::kLanesPerGroup;
                if (g + 8 <= num_g && reinterpret_cast<uintptr_t>(scale + g) % 8 == 0) {
                    *reinterpret_cast<scale8_t*>(scale + g) = packed;
                } else {
                    for (int k = 0; k < 8 && g + k < num_g; ++k) {
                        scale[g + k] = packed.val[k];
                    }
                }
            }
        }
        if (!active)
            return;

        if (!packed_e8m0 && v % mx::kLanesPerGroup == 0) {
            const int g = v / mx::kLanesPerGroup;
            scale_t s;
            if constexpr (std::is_same_v<scale_t, float>) {
                s = y_s;
            } else {
                s = MoEScaleLayout::encode(y_s);
            }
            if constexpr (kMoE) {
                moe_layout.store(g / moe_layout.scale_k, g % moe_layout.scale_k, y_s);
            } else if (layout == mx::ScaleLayout::kColMajor) {
                scale[(g % scale_num_rows) * scale_stride + g / scale_num_rows] = s;
            } else {
                scale[g] = s;
            }
        }
        reinterpret_cast<mx::fp8x8_t*>(out)[v] = mx::mxfp8_pack8<fp8_type, /*EXACT_IN_FP16=*/true>(x, inv_scale);
    }
};

}  // namespace VLLM_QUANT_KERNEL_NS
}  // namespace vllm

namespace deep_ep::mega_moe {

namespace {

using scalar_t = c10::BFloat16;
constexpr double kEps = 1e-10;

void mxfp4_moe(sycl::queue& queue,
               const torch::Tensor& input,
               const torch::Tensor& output_q,
               const vllm::MoEScaleLayout& moe_layout,
               const int* num_valid) {
    constexpr int group_size = 32;
    const int hidden = static_cast<int>(input.size(-1));
    const int64_t num_rows = input.numel() / hidden;
    const int eu_count = static_cast<int>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
    const float eps = static_cast<float>(kEps);

    constexpr int VEC = 16 / sizeof(scalar_t);
    const int num_chunks = hidden / VEC;
    const int chunks_per_group = group_size / VEC;
    const int64_t saturate_wi = static_cast<int64_t>(eu_count) * 128;
    const int64_t base_wi = num_rows * num_chunks;
    int cpt = 1;
    for (int c : {4, 2}) {
        if (chunks_per_group % c == 0 && base_wi / c >= saturate_wi) {
            cpt = c;
            break;
        }
    }
    const int threads_per_row = num_chunks / cpt;
    const int rows_per_wg = threads_per_row >= 32 ? 1 : 32 / threads_per_row;
    int64_t wg_size = std::min<int64_t>(((static_cast<int64_t>(threads_per_row) * rows_per_wg + 31) / 32) * 32, 1024);
    if (wg_size < 32)
        wg_size = 32;
    const int64_t num_wgs = (num_rows + rows_per_wg - 1) / rows_per_wg;
    // Same grid clamp vllm applies to its num_valid_tokens path (silu_and_mul variant).
    const int64_t num_wgs_vec = std::clamp<int64_t>(static_cast<int64_t>(eu_count) * 2048 / wg_size, 1, num_wgs);
    auto* q = output_q.data_ptr<uint8_t>();
    const auto* in = reinterpret_cast<const scalar_t*>(input.data_ptr());

    auto launch = [&](auto cpt_tag) {
        constexpr int CPT = decltype(cpt_tag)::value;
        if constexpr (CPT * VEC == 32) {
            constexpr int64_t kMinStagingRows = 4096;
            const bool narrow_rows = threads_per_row * rows_per_wg < 32;
            const bool scatter_amortised = num_rows >= kMinStagingRows;
            if (narrow_rows || scatter_amortised) {
                constexpr int kMaxWorkGroup = 1024;
                constexpr int kMinScaleRun = 4;
                constexpr int kMinWorkGroup = 256;
                const int groups_per_row = hidden / group_size;
                const int max_rows = static_cast<int>(std::min<int64_t>(kMaxWorkGroup / groups_per_row, num_rows));
                int slm_rows = kMinScaleRun;
                while (slm_rows * groups_per_row < kMinWorkGroup && slm_rows * 2 <= max_rows)
                    slm_rows *= 2;
                while (slm_rows > max_rows)
                    slm_rows /= 2;
                if (slm_rows >= kMinScaleRun) {
                    const int64_t tile_threads = static_cast<int64_t>(groups_per_row) * slm_rows;
                    const int64_t slm_wg = (tile_threads + 31) / 32 * 32;
                    const int64_t slm_wgs = (num_rows + slm_rows - 1) / slm_rows;
                    auto kernel = vllm::mxfp4::per_token_group_quant_mxfp4_moe_slm_kernel<scalar_t, CPT>(
                        q, in, tile_threads, hidden, eps, static_cast<int>(num_rows), slm_rows, moe_layout, num_valid);
                    vllm::xpu::sycl_kernel_submit(queue, sycl::nd_range<1>(slm_wgs * slm_wg, slm_wg), kernel);
                    return;
                }
            }
        }
        auto kernel = vllm::mxfp4::per_token_group_quant_mxfp4_vec_kernel<scalar_t, CPT>(q,
                                                                                         nullptr,
                                                                                         in,
                                                                                         hidden,
                                                                                         group_size,
                                                                                         eps,
                                                                                         static_cast<int64_t>(1),
                                                                                         static_cast<int64_t>(1),
                                                                                         static_cast<int>(num_rows),
                                                                                         rows_per_wg,
                                                                                         moe_layout,
                                                                                         vllm::kSwigluLimitDisabled,
                                                                                         num_valid);
        vllm::xpu::sycl_kernel_submit(queue, sycl::nd_range<1>(num_wgs_vec * wg_size, wg_size), kernel);
    };
    if (cpt == 4)
        launch(std::integral_constant<int, 4>{});
    else if (cpt == 2)
        launch(std::integral_constant<int, 2>{});
    else
        launch(std::integral_constant<int, 1>{});
}

void mxfp8_moe(sycl::queue& queue,
               const torch::Tensor& input,
               const torch::Tensor& output_q,
               const vllm::MoEScaleLayout& moe_layout,
               const int* num_valid) {
    using fp8_t = c10::Float8_e4m3fn;
    const int64_t mx_num_vecs = input.numel() / vllm::mx::kVec;
    TORCH_CHECK(mx_num_vecs <= std::numeric_limits<int>::max(), "input too large");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(output_q.data_ptr()) % 8 == 0,
                "input/output must be 16/8-byte aligned");
    if (mx_num_vecs == 0)
        return;
    const int64_t wg = vllm::mx::kWorkGroupSize;
    sycl::range<1> mgrid((mx_num_vecs + wg - 1) / wg);
    sycl::range<1> mblock(wg);
    vllm::xpu::sycl_kernel_submit(queue,
                                  sycl::nd_range<1>(mgrid * mblock, mblock),
                                  vllm::per_token_group_quant_mxfp8_kernel<scalar_t, fp8_t, float, true>(
                                      reinterpret_cast<fp8_t*>(output_q.data_ptr()),
                                      static_cast<float*>(nullptr),
                                      reinterpret_cast<const scalar_t*>(input.data_ptr()),
                                      static_cast<int>(mx_num_vecs),
                                      static_cast<float>(kEps),
                                      0,
                                      0,
                                      moe_layout,
                                      std::integral_constant<vllm::mx::ScaleLayout, vllm::mx::ScaleLayout::kMoE>::value,
                                      num_valid,
                                      static_cast<int>(input.size(-1) / vllm::mx::kVec)));
}

}  // namespace

void quantize_l2_acts(
    const torch::Tensor& input, const torch::Tensor& desc, const torch::Tensor& output, const torch::Tensor& scales, bool fp4) {
    TORCH_CHECK(
        input.is_xpu() && input.dim() == 2 && input.is_contiguous() && input.scalar_type() == at::kBFloat16 && input.size(1) % 32 == 0,
        "input must be contiguous BF16 [rows, K] with K divisible by 32");
    const c10::DeviceGuard guard(input.device());
    const int64_t rows = input.size(0), k = input.size(1);
    TORCH_CHECK(output.is_contiguous() && output.element_size() == 1 && output.numel() == (fp4 ? rows * k / 2 : rows * k),
                "output must be contiguous 1-byte [rows, K] (K/2 for fp4)");
    if (rows == 0)
        return;
    const auto scales_u8 = scales.scalar_type() == at::kByte ? scales : scales.view(at::kByte);
    const auto moe_layout = vllm::make_moe_scale_layout(scales_u8, desc, static_cast<int>(k / 32), rows);
    // desc[0][E] is the total routed rows.
    const int* num_valid = desc.data_ptr<int32_t>() + desc.size(1) - 1;
    auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
    if (fp4)
        mxfp4_moe(queue, input, output, moe_layout, num_valid);
    else
        mxfp8_moe(queue, input, output, moe_layout, num_valid);
}

}  // namespace deep_ep::mega_moe
