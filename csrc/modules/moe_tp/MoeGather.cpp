// Ported from applications.ai.gpu.vllm-xpu-kernels: csrc/moe/moe_gather.cpp
// (torch.ops._moe_C.moe_gather). The kernel logic (Cvt, DirectRowOps,
// MoeGather, launch_direct_moe_gather, MoeGatherLauncher and the dispatch
// heuristics) lives in MoeGatherKernel.hpp, shared with the accelerated
// local_unpermute_copy_ path in UnpermuteReduceScatter.cpp; only the host
// glue below (queue/device-guard retrieval and the torch op
// registration/namespace) has been adapted to this repo's conventions so it
// can be exposed as torch.ops.symm_mem.moe_gather and benchmarked
// head-to-head against local_unpermute_copy_.
#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <limits>

#include "MoeGatherKernel.hpp"

namespace deep_symm {

// Host entry point, exposed as torch.ops.symm_mem.moe_gather. Same arguments
// and in-place-write/compute semantics as vllm-xpu-kernels'
// torch.ops._moe_C.moe_gather; the output tensor is also returned (Tensor(a!))
// to match this repo's other symm_mem ops, instead of upstream's `-> ()`.
at::Tensor moe_gather(at::Tensor& output,                                // [num_tokens, hidden_size]
                      const at::Tensor& moe_output,                      // [num_tokens * topk, hidden_size]
                      const at::Tensor& topk_weights,                    // [num_tokens, topk]
                      const at::Tensor& unpermuted_row_to_permuted_row,  // [num_tokens, topk]
                      int64_t num_experts) {
    const int num_tokens = static_cast<int>(topk_weights.size(0));
    const int topk = static_cast<int>(topk_weights.size(1));
    const int hidden_size = static_cast<int>(output.size(1));

    TORCH_CHECK(topk_weights.scalar_type() == at::kFloat, "moe_gather: topk_weights must be float32");
    TORCH_CHECK(output.is_contiguous(), "moe_gather: output must be contiguous");
    TORCH_CHECK(unpermuted_row_to_permuted_row.scalar_type() == at::kInt, "moe_gather: unpermuted_row_to_permuted_row must be int32");

    const int64_t src_stride64 = moe_output.stride(-2);
    TORCH_CHECK(moe_output.stride(-1) == 1, "moe_gather: moe_output must be unit-stride along the hidden dimension");
    TORCH_CHECK(
        src_stride64 >= hidden_size, "moe_gather: moe_output row stride ", src_stride64, " is smaller than hidden_size ", hidden_size);
    TORCH_CHECK(src_stride64 <= std::numeric_limits<int>::max(), "moe_gather: moe_output row stride does not fit in int32");
    const int src_stride = static_cast<int>(src_stride64);

    c10::Device device(c10::DeviceType::XPU, output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

#define LAUNCH_MOE_GATHER(T)                                                                                   \
    moe_gather_detail::MoeGatherLauncher<T>(reinterpret_cast<T*>(output.data_ptr()),                           \
                                            reinterpret_cast<T*>(moe_output.data_ptr()),                       \
                                            reinterpret_cast<float*>(topk_weights.data_ptr()),                 \
                                            reinterpret_cast<int*>(unpermuted_row_to_permuted_row.data_ptr()), \
                                            num_experts,                                                       \
                                            num_tokens,                                                        \
                                            topk,                                                              \
                                            hidden_size,                                                       \
                                            src_stride,                                                        \
                                            queue)

    if (output.scalar_type() == at::kHalf) {
        using scalar_t = sycl::half;
        LAUNCH_MOE_GATHER(scalar_t);
    } else if (output.scalar_type() == at::kBFloat16) {
        using scalar_t = sycl::ext::oneapi::bfloat16;
        LAUNCH_MOE_GATHER(scalar_t);
    } else if (output.scalar_type() == at::kFloat) {
        using scalar_t = float;
        LAUNCH_MOE_GATHER(scalar_t);
    } else {
        TORCH_CHECK(false, "moe_gather: unsupported dtype");
    }
#undef LAUNCH_MOE_GATHER

    return output;
}

}  // namespace deep_symm

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "moe_gather(Tensor(a!) output, Tensor moe_output, Tensor topk_weights, "
        "Tensor unpermuted_row_to_permuted_row, int num_experts) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("moe_gather", deep_symm::moe_gather);
}
