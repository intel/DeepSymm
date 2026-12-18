#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <cmath>
#include <limits>

#include "../../namespace_config.h"
#include "attention_device.hpp"

namespace FLASH_NAMESPACE {
namespace {

void check_input(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_xpu(), name, " must be an XPU tensor");
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " must have dtype bfloat16");
    TORCH_CHECK(tensor.dim() == 4, name, " must have shape [B, S, H, D]");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.numel() > 0, name, " must not be empty");
    for (int dim = 0; dim < tensor.dim(); ++dim) {
        TORCH_CHECK(tensor.size(dim) <= std::numeric_limits<int>::max(), name, " dimensions must fit in int32");
    }
}

template <int HeadDim, bool OneBatch, bool NoGQA>
void dispatch(const at::Tensor& q,
              const at::Tensor& k,
              const at::Tensor& v,
              at::Tensor& out,
              at::Tensor& lse,
              float scale,
              int valid_kv_len,
              bool accumulate,
              sycl::queue& queue) {
    deep_symm::ring_attn::bf16::run<HeadDim, OneBatch, NoGQA>(q, k, v, out, lse, scale, valid_kv_len, accumulate, queue);
}

template <int HeadDim>
void dispatch_layout(const at::Tensor& q,
                     const at::Tensor& k,
                     const at::Tensor& v,
                     at::Tensor& out,
                     at::Tensor& lse,
                     float scale,
                     int valid_kv_len,
                     bool accumulate,
                     sycl::queue& queue) {
    const bool one_batch = q.size(0) == 1;
    const bool no_gqa = q.size(2) == k.size(2);
    if (one_batch && no_gqa) {
        dispatch<HeadDim, true, true>(q, k, v, out, lse, scale, valid_kv_len, accumulate, queue);
    } else if (one_batch) {
        dispatch<HeadDim, true, false>(q, k, v, out, lse, scale, valid_kv_len, accumulate, queue);
    } else if (no_gqa) {
        dispatch<HeadDim, false, true>(q, k, v, out, lse, scale, valid_kv_len, accumulate, queue);
    } else {
        dispatch<HeadDim, false, false>(q, k, v, out, lse, scale, valid_kv_len, accumulate, queue);
    }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> attn_bf16_ring_round(const at::Tensor& q,
                                                        const at::Tensor& k,
                                                        const at::Tensor& v,
                                                        const c10::optional<at::Tensor>& out_arg,
                                                        const c10::optional<at::Tensor>& lse_arg,
                                                        const c10::optional<double>& softmax_scale,
                                                        bool causal,
                                                        int64_t valid_kv_len) {
    check_input(q, "q");
    check_input(k, "k");
    check_input(v, "v");
    TORCH_CHECK(!causal, "BF16 ring attention supports non-causal prefill only");
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device(), "q, k, and v must be on the same XPU device");
    TORCH_CHECK(k.size(0) == q.size(0) && v.size(0) == q.size(0), "q, k, and v batch dimensions must match");
    TORCH_CHECK(k.size(1) == v.size(1) && k.size(2) == v.size(2), "k and v sequence/head dimensions must match");
    TORCH_CHECK(q.size(2) % k.size(2) == 0, "q heads must be divisible by kv heads");
    TORCH_CHECK(q.size(3) == k.size(3) && q.size(3) == v.size(3), "q, k, and v head dimensions must match");
    TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "BF16 ring prefill supports head dimensions 64 and 128");
    TORCH_CHECK(out_arg.has_value() == lse_arg.has_value(), "out and lse must both be provided or both be omitted");

    const int kv_length = valid_kv_len < 0 ? int(k.size(1)) : int(valid_kv_len);
    TORCH_CHECK(kv_length > 0 && kv_length <= k.size(1), "valid_kv_len must be in [1, k.size(1)] or -1");
    const double scale_value = softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(3))));
    TORCH_CHECK(std::isfinite(scale_value) && scale_value > 0.0, "softmax_scale must be finite and positive");

    at::Tensor out = out_arg.has_value() ? *out_arg : at::empty({q.size(0), q.size(1), q.size(2), v.size(3)}, q.options());
    at::Tensor lse = lse_arg.has_value() ? *lse_arg : at::empty({q.size(0), q.size(1), q.size(2)}, q.options().dtype(at::kFloat));
    check_input(out, "out");
    TORCH_CHECK(out.sizes() == at::IntArrayRef({q.size(0), q.size(1), q.size(2), v.size(3)}), "out must have shape [B, Sq, Hq, D]");
    TORCH_CHECK(lse.device() == q.device() && lse.scalar_type() == at::kFloat && lse.dim() == 3 && lse.is_contiguous(),
                "lse must be a contiguous float32 XPU tensor");
    TORCH_CHECK(lse.sizes() == at::IntArrayRef({q.size(0), q.size(1), q.size(2)}), "lse must have shape [B, Sq, Hq]");

    c10::DeviceGuard guard(q.device());
    auto stream = c10::xpu::getCurrentXPUStream(q.get_device());
    sycl::queue& queue = stream.queue();
    if (q.size(3) == 64) {
        dispatch_layout<64>(q, k, v, out, lse, float(scale_value), kv_length, out_arg.has_value(), queue);
    } else {
        dispatch_layout<128>(q, k, v, out, lse, float(scale_value), kv_length, out_arg.has_value(), queue);
    }
    return {out, lse};
}

}  // namespace FLASH_NAMESPACE