#include "dispatch_gemm.hpp"

#include "grouped_gemm/xe_3/runner/greedy_traits_w16.hpp"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <limits>

namespace deep_ep::dispatch_gemm {
namespace gg = gpu::cutlass_kernel::grouped_gemm;

void l1_forward(
    const torch::Tensor& input, const torch::Tensor& weights, const torch::Tensor& counts, const torch::Tensor& output, int num_tokens) {
    TORCH_CHECK(input.is_xpu(), "input must be on XPU");
    const c10::DeviceGuard guard(input.device());
    for (const auto& tensor : {input, weights, output}) {
        TORCH_CHECK(tensor.device() == input.device() && tensor.is_contiguous() && tensor.scalar_type() == at::kBFloat16,
                    "input, weights and output must be contiguous BF16 on the same XPU");
    }
    TORCH_CHECK(counts.device() == input.device() && counts.is_contiguous() && counts.scalar_type() == at::kInt && counts.dim() == 1 &&
                    counts.numel() > 0,
                "counts must be contiguous int32 [experts] on the input's XPU");
    TORCH_CHECK(input.dim() == 2 && weights.dim() == 3 && output.dim() == 2 && weights.size(0) == counts.numel() &&
                    weights.size(1) == input.size(1) && output.size(0) == input.size(0) && output.size(1) == weights.size(2),
                "expected input [rows,H], weights [experts,H,2I] and output [rows,2I]");
    TORCH_CHECK(input.size(1) > 0 && input.size(1) % 8 == 0 && output.size(1) > 0 && output.size(1) % 16 == 0 && num_tokens >= 0,
                "H and I must be positive multiples of 8; num_tokens must be nonnegative");
    for (auto extent : {input.size(0), input.size(1), output.size(1), counts.numel()}) {
        TORCH_CHECK(extent <= std::numeric_limits<int32_t>::max(), "dimensions must fit int32");
    }
    auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
    gg::GreedyArguments args{};
    args.a = input.data_ptr();
    args.b = weights.data_ptr();
    args.d = output.data_ptr();
    args.counts = counts.data_ptr<int32_t>();
    args.n = output.size(1);
    args.k = input.size(1);
    args.b_k = args.k;
    args.groups = counts.numel();
    args.total_rows = input.size(0);
    args.dynamic_scheduler =
        gg::greedy_wants_dynamic<gg::GreedyDtype::BF16>(queue, args.n, args.k, args.groups, args.total_rows, num_tokens);
    torch::Tensor counter;
    if (args.dynamic_scheduler) {
        counter = torch::zeros({1}, counts.options());
        args.tile_counter = counter.data_ptr<int32_t>();
    }
    gg::launch_greedy<gg::GreedyDtype::BF16>(queue, args, num_tokens);
}

void silu_mul_forward(const torch::Tensor& input, const torch::Tensor& output) {
    TORCH_CHECK(input.is_xpu(), "input must be on XPU");
    const c10::DeviceGuard guard(input.device());
    TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && output.device() == input.device() && input.is_contiguous() &&
                    output.is_contiguous() && input.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16 &&
                    input.size(0) == output.size(0) && input.size(1) == 2 * output.size(1),
                "expected contiguous BF16 input [rows,2I] and output [rows,I] on the same XPU");
    const int64_t elements = output.numel();
    if (elements == 0)
        return;
    const int64_t width = output.size(1);
    const auto* source = reinterpret_cast<const cutlass::bfloat16_t*>(input.data_ptr());
    auto* target = reinterpret_cast<cutlass::bfloat16_t*>(output.data_ptr());
    auto& queue = c10::xpu::getCurrentXPUStream(input.get_device()).queue();
    queue.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> id) {
        const int64_t index = id[0];
        const int64_t offset = (index / width) * (2 * width) + index % width;
        const float gate = float(source[offset]);
        const float up = float(source[offset + width]);
        target[index] = cutlass::bfloat16_t((gate / (1.0f + sycl::exp(-gate))) * up);
    });
}

}  // namespace deep_ep::dispatch_gemm
