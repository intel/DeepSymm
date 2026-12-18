#include "dispatch_gemm.hpp"
#include "mxfp4_checks.hpp"

#include "grouped_gemm/xe_3/runner/greedy_dispatch.hpp"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <cmath>
#include <limits>

namespace deep_ep::dispatch_gemm {
namespace gg = gpu::cutlass_kernel::grouped_gemm;

namespace {

constexpr int kBlock = 32;

}  // namespace

// L2 grouped GEMM on quantized activations. a: [rows, K] e4m3 bytes (fp4=false, W4A8) or [rows, K/2] e2m1 bytes
// (fp4=true, MXFP4W2, the w2 entry); a_scale: UE8M0 in quantize_l2_acts' layout; b: prepacked [E, N, K/2]; b_scale: logical [E, N, K/32],
// N-major memory.
void l2_forward_quant(const torch::Tensor& a,
                      const torch::Tensor& a_scale,
                      const torch::Tensor& b,
                      const torch::Tensor& b_scale,
                      const torch::Tensor& counts,
                      const torch::Tensor& output,
                      bool fp4,
                      int num_tokens) {
    TORCH_CHECK(a.is_xpu(), "a must be on XPU");
    const c10::DeviceGuard guard(a.device());
    for (const auto& tensor : {a, a_scale, b}) {
        TORCH_CHECK(tensor.device() == a.device() && tensor.is_contiguous() && tensor.element_size() == 1,
                    "a, a_scale and b must be contiguous 1-byte tensors on the same XPU");
    }
    TORCH_CHECK(b_scale.device() == a.device() && b_scale.element_size() == 1, "b_scale must be a 1-byte tensor on the same XPU");
    TORCH_CHECK(output.device() == a.device() && output.is_contiguous() && output.scalar_type() == at::kBFloat16 && output.dim() == 2,
                "output must be contiguous BF16 [rows, N]");
    TORCH_CHECK(counts.device() == a.device() && counts.is_contiguous() && counts.scalar_type() == at::kInt && counts.dim() == 1 &&
                    counts.numel() > 0,
                "counts must be contiguous int32 [experts]");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && b.size(0) == counts.numel() && output.size(0) == a.size(0) && b.size(1) == output.size(1),
                "expected a [rows,K], b [experts,N,K/2], output [rows,N]");
    const int64_t k = fp4 ? 2 * a.size(1) : a.size(1);
    TORCH_CHECK(b.size(2) * 2 == k && k % 64 == 0 && output.size(1) % 16 == 0 && num_tokens >= 0,
                "K must be a multiple of 64, N a multiple of 16, and b prepacked [experts,N,K/2]");
    TORCH_CHECK(deep_ep::mega_checks::is_mxfp4_weight_dtype(b.scalar_type()), "b must be uint8 or float4_e2m1fn_x2");
    TORCH_CHECK(deep_ep::mega_checks::is_ue8m0_scale_dtype(b_scale.scalar_type()) &&
                    deep_ep::mega_checks::is_n_major_scale(b_scale, b.size(0), b.size(1), k / kBlock),
                "b_scale must be N-major uint8/float8_e8m0fnu [experts, N, K / 32] (contiguous when transposed on the last two dims)");
    TORCH_CHECK(a_scale.numel() >= (a.size(0) + 3 * counts.numel()) * (k / kBlock), "a_scale buffer is too small");
    for (auto extent : {a.size(0), k, output.size(1), counts.numel()}) {
        TORCH_CHECK(extent <= std::numeric_limits<int32_t>::max(), "dimensions must fit int32");
    }
    auto& queue = c10::xpu::getCurrentXPUStream(a.get_device()).queue();
    gg::GreedyArguments args{};
    args.a = a.data_ptr();
    args.sa = a_scale.data_ptr();
    args.b = b.data_ptr();
    args.sb = b_scale.data_ptr();
    args.d = output.data_ptr();
    args.counts = counts.data_ptr<int32_t>();
    args.n = output.size(1);
    args.k = k;
    args.b_k = k;
    args.groups = counts.numel();
    args.total_rows = a.size(0);
    torch::Tensor counter;
    auto run = [&](auto dtype_tag) {
        constexpr gg::GreedyDtype dtype = decltype(dtype_tag)::value;
        // The MXFP4 decode launchers pick their own schedule and need the static one.
        args.dynamic_scheduler = !gg::mxfp4_decode_takes(dtype, args.n, args.k, args.groups, args.total_rows, num_tokens, false, false) &&
            gg::greedy_wants_dynamic<dtype>(queue, args.n, args.k, args.groups, args.total_rows, num_tokens);
        if (args.dynamic_scheduler) {
            counter = torch::zeros({1}, counts.options());
            args.tile_counter = counter.data_ptr<int32_t>();
        }
        gg::launch_greedy<dtype>(queue, args, num_tokens);
    };
    if (fp4)
        run(std::integral_constant<gg::GreedyDtype, gg::GreedyDtype::MXFP4W2>{});
    else
        run(std::integral_constant<gg::GreedyDtype, gg::GreedyDtype::W4A8>{});
}

}  // namespace deep_ep::dispatch_gemm
