#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/extension.h>

#include <cmath>
#include <limits>

#include "../../namespace_config.h"
#include "../../quantization/fp8_quantization.hpp"
#include "attention_device.hpp"

namespace FLASH_NAMESPACE {
namespace {

void check_bf16_input(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_xpu(), name, " must be an XPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " must have dtype bfloat16");
    TORCH_CHECK(tensor.dim() == 4 && tensor.is_contiguous(), name, " must be contiguous rank-4");
}

void check_fp8_input(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_xpu(), name, " must be an XPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kFloat8_e4m3fn, name, " must have dtype float8_e4m3fn");
    TORCH_CHECK(tensor.dim() == 4, name, " must have shape [B, S, H, D]");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.numel() > 0, name, " must not be empty");
    for (int dim = 0; dim < tensor.dim(); ++dim) {
        TORCH_CHECK(tensor.size(dim) <= std::numeric_limits<int>::max(), name, " dimensions must fit in int32");
    }
}

template <bool OneBatch, bool NoGQA, bool Accumulate>
void dispatch(const at::Tensor& q,
              const at::Tensor& k,
              const at::Tensor& v,
              at::Tensor& out,
              at::Tensor& lse,
              float softmax_scale,
              float scale_q,
              float scale_k,
              float scale_v,
              int valid_kv_len,
              sycl::queue& queue) {
    deep_symm::ring_attn::fp8::run<OneBatch, NoGQA, Accumulate>(
        q, k, v, out, lse, softmax_scale, scale_q, scale_k, scale_v, valid_kv_len, queue);
}

template <bool Accumulate>
void dispatch_layout(const at::Tensor& q,
                     const at::Tensor& k,
                     const at::Tensor& v,
                     at::Tensor& out,
                     at::Tensor& lse,
                     float softmax_scale,
                     float scale_q,
                     float scale_k,
                     float scale_v,
                     int valid_kv_len,
                     sycl::queue& queue) {
    const bool one_batch = q.size(0) == 1;
    const bool no_gqa = q.size(2) == k.size(2);
    if (one_batch && no_gqa) {
        dispatch<true, true, Accumulate>(q, k, v, out, lse, softmax_scale, scale_q, scale_k, scale_v, valid_kv_len, queue);
    } else if (one_batch) {
        dispatch<true, false, Accumulate>(q, k, v, out, lse, softmax_scale, scale_q, scale_k, scale_v, valid_kv_len, queue);
    } else if (no_gqa) {
        dispatch<false, true, Accumulate>(q, k, v, out, lse, softmax_scale, scale_q, scale_k, scale_v, valid_kv_len, queue);
    } else {
        dispatch<false, false, Accumulate>(q, k, v, out, lse, softmax_scale, scale_q, scale_k, scale_v, valid_kv_len, queue);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double> quantize_fp8_into(const at::Tensor& q,
                                                                                             const at::Tensor& k,
                                                                                             const at::Tensor& v,
                                                                                             const std::vector<at::Tensor>& kv_outputs);

std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double> quantize_fp8(const at::Tensor& q,
                                                                                        const at::Tensor& k,
                                                                                        const at::Tensor& v) {
    return quantize_fp8_into(q, k, v, {});
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, double, double, double> quantize_fp8_into(const at::Tensor& q,
                                                                                             const at::Tensor& k,
                                                                                             const at::Tensor& v,
                                                                                             const std::vector<at::Tensor>& kv_outputs) {
    check_bf16_input(q, "q");
    check_bf16_input(k, "k");
    check_bf16_input(v, "v");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "q, k, and v must be on the same XPU device");
    TORCH_CHECK(k.sizes() == v.sizes(), "k and v shapes must match");
    TORCH_CHECK(kv_outputs.empty() || kv_outputs.size() == 2, "FP8 direct preparation expects K and V outputs");

    c10::DeviceGuard guard(q.device());
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    c10::optional<at::Tensor> k_output;
    c10::optional<at::Tensor> v_output;
    if (!kv_outputs.empty()) {
        k_output = kv_outputs[0];
        v_output = kv_outputs[1];
    }
    auto [q_quant, k_quant, v_quant, scale_q, scale_k, scale_v] =
                deep_symm::quantization::fp8::quantize_qkv(q, k, v, k_output, v_output, queue);
    return {q_quant, k_quant, v_quant, double(scale_q), double(scale_k), double(scale_v)};
}

std::tuple<at::Tensor, at::Tensor> attn_fp8_ring_round(const at::Tensor& q,
                                                       const at::Tensor& k,
                                                       const at::Tensor& v,
                                                       const c10::optional<at::Tensor>& out_arg,
                                                       const c10::optional<at::Tensor>& lse_arg,
                                                       const c10::optional<double>& softmax_scale,
                                                       double scale_q,
                                                       double scale_k,
                                                       double scale_v,
                                                       int64_t valid_kv_len) {
    check_fp8_input(q, "q");
    check_fp8_input(k, "k");
    check_fp8_input(v, "v");
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device(), "q, k, and v must be on the same XPU device");
    TORCH_CHECK(k.size(0) == q.size(0) && v.size(0) == q.size(0), "q, k, and v batch dimensions must match");
    TORCH_CHECK(k.size(1) == v.size(1) && k.size(2) == v.size(2), "k and v sequence/head dimensions must match");
    TORCH_CHECK(q.size(2) % k.size(2) == 0, "q heads must be divisible by kv heads");
    TORCH_CHECK(q.size(3) == 128 && k.size(3) == 128 && v.size(3) == 128, "FP8 ring prefill supports head dimension 128 only");
    TORCH_CHECK(out_arg.has_value() == lse_arg.has_value(), "out and lse must both be provided or both be omitted");
    TORCH_CHECK(std::isfinite(scale_q) && scale_q > 0.0, "scale_q must be finite and positive");
    TORCH_CHECK(std::isfinite(scale_k) && scale_k > 0.0, "scale_k must be finite and positive");
    TORCH_CHECK(std::isfinite(scale_v) && scale_v > 0.0, "scale_v must be finite and positive");

    const int kv_length = valid_kv_len < 0 ? int(k.size(1)) : int(valid_kv_len);
    TORCH_CHECK(kv_length > 0 && kv_length <= k.size(1), "valid_kv_len must be in [1, k.size(1)] or -1");
    const double scale_value = softmax_scale.value_or(1.0 / std::sqrt(128.0));
    TORCH_CHECK(std::isfinite(scale_value) && scale_value > 0.0, "softmax_scale must be finite and positive");

    at::Tensor out = out_arg.has_value() ? *out_arg : at::empty({q.size(0), q.size(1), q.size(2), 128}, q.options().dtype(at::kBFloat16));
    at::Tensor lse = lse_arg.has_value() ? *lse_arg : at::empty({q.size(0), q.size(1), q.size(2)}, q.options().dtype(at::kFloat));
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.dim() == 4 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({q.size(0), q.size(1), q.size(2), 128}),
                "out must be contiguous BF16 [B, Sq, Hq, 128] on q's device");
    TORCH_CHECK(lse.device() == q.device() && lse.scalar_type() == at::kFloat && lse.dim() == 3 && lse.is_contiguous() &&
                    lse.sizes() == at::IntArrayRef({q.size(0), q.size(1), q.size(2)}),
                "lse must be contiguous float32 [B, Sq, Hq] on q's device");

    c10::DeviceGuard guard(q.device());
    auto stream = c10::xpu::getCurrentXPUStream(q.get_device());
    sycl::queue& queue = stream.queue();
    if (out_arg.has_value()) {
        dispatch_layout<true>(q, k, v, out, lse, float(scale_value), float(scale_q), float(scale_k), float(scale_v), kv_length, queue);
    } else {
        dispatch_layout<false>(q, k, v, out, lse, float(scale_value), float(scale_q), float(scale_k), float(scale_v), kv_length, queue);
    }
    return {out, lse};
}

}  // namespace FLASH_NAMESPACE
