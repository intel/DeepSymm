#include "dispatch_gemm.hpp"

#include "mxfp4_checks.hpp"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace deep_ep::dispatch_gemm {

void launch_fused_dispatch_gemm(DispatchGemmParams, sycl::queue&);
void launch_standalone_gate_up(DispatchGemmParams, int32_t*, sycl::queue&);
void launch_fused_dispatch_gemm_fp4(DispatchGemmParams, sycl::queue&);
void launch_standalone_gate_up_fp4(DispatchGemmParams, int32_t*, sycl::queue&);

int64_t dispatch_gemm_workspace_size(int64_t rows, int block_m) {
    TORCH_CHECK(rows >= 0 && block_m > 0, "rows must be nonnegative and block_m positive");
    TORCH_CHECK(rows <= std::numeric_limits<int32_t>::max(), "rows must fit int32");
    return WorkspaceLayout::compute(rows, block_m).size;
}

namespace {

enum class Mode { DispatchL1Silu, Dispatch, L1Silu };

// FP8 x FP4 / FP4 x FP4 extras; all undefined for BF16.
struct Fp8Tensors {
    torch::Tensor weights_sf;
    torch::Tensor post_sf;
    torch::Tensor peer_sf_ptrs;
    torch::Tensor sf_index;
    bool fp4 = false;
    torch::Tensor output_sf;
    bool enabled() const { return post_sf.defined(); }
};

// `weights` and `output` are undefined for Mode::Dispatch; the routing tensors
// are unused (and may be undefined) for Mode::L1Silu.
void run(Mode mode,
         const torch::Tensor& indices,
         const torch::Tensor& weights,
         const torch::Tensor& workspace,
         const torch::Tensor& post_tokens,
         const torch::Tensor& output,
         const torch::Tensor& counts,
         const torch::Tensor& peer_ptrs,
         const torch::Tensor& dup_list,
         const torch::Tensor& dup_next,
         const torch::Tensor& block_need,
         const torch::Tensor& owner_rows,
         int block_m,
         const Fp8Tensors& fp8 = {},
         float activation_clamp = 0.0f,
         int routed_rows = 0) {
    TORCH_CHECK(activation_clamp >= 0.0f && activation_clamp <= std::numeric_limits<float>::max(),
                "activation_clamp must be finite and nonnegative");
    const bool dispatch_only = mode == Mode::Dispatch;
    const bool quantized = fp8.enabled();
    const bool quant_out = fp8.output_sf.defined();
    TORCH_CHECK(!quant_out || (!dispatch_only && quantized), "output_sf is only supported for quantized L1+SiLU (W4A8 / MXFP4)");
    TORCH_CHECK(post_tokens.defined() && post_tokens.is_xpu(), "post_tokens must be on XPU");
    const c10::DeviceGuard guard(post_tokens.device());
    auto check = [&](const torch::Tensor& tensor, at::ScalarType dtype, const char* name) {
        TORCH_CHECK(tensor.defined() && tensor.device() == post_tokens.device() && tensor.scalar_type() == dtype && tensor.is_contiguous(),
                    name,
                    " must be contiguous, have the required dtype and be on the same XPU");
    };
    const bool fp4 = quantized && fp8.fp4;
    // FP4 tokens are packed two per byte, so the element count is twice the row width.
    const int64_t hidden = post_tokens.defined() && post_tokens.dim() == 2 ? post_tokens.size(1) * (fp4 ? 2 : 1) : 0;
    check(post_tokens, fp4 ? at::kByte : quantized ? at::kFloat8_e4m3fn : at::kBFloat16, "post_tokens");
    if (!dispatch_only) {
        if (quantized) {
            TORCH_CHECK(weights.defined() && weights.device() == post_tokens.device() &&
                            mega_checks::is_mxfp4_weight_dtype(weights.scalar_type()) && weights.is_contiguous(),
                        "weights must be contiguous uint8 or float4_e2m1fn_x2 on the same XPU");
        } else {
            check(weights, at::kBFloat16, "weights");
        }
        if (quant_out) {
            if (fp4) {
                TORCH_CHECK(output.defined() && output.device() == post_tokens.device() &&
                                mega_checks::is_mxfp4_weight_dtype(output.scalar_type()) && output.is_contiguous(),
                            "quantized MXFP4 output must be contiguous uint8 or float4_e2m1fn_x2 on the same XPU");
            } else {
                TORCH_CHECK(output.defined() && output.device() == post_tokens.device() &&
                                (output.scalar_type() == at::kByte || output.scalar_type() == at::kFloat8_e4m3fn) && output.is_contiguous(),
                            "quantized W4A8 output must be contiguous uint8 or float8_e4m3fn on the same XPU");
            }
            TORCH_CHECK(fp8.output_sf.device() == post_tokens.device() && mega_checks::is_ue8m0_scale_dtype(fp8.output_sf.scalar_type()) &&
                            fp8.output_sf.is_contiguous(),
                        "output_sf must be contiguous uint8 or float8_e8m0fnu on the same XPU");
        } else {
            check(output, at::kBFloat16, "output");
        }
    }
    if (quantized) {
        TORCH_CHECK(fp8.post_sf.defined() && fp8.post_sf.device() == post_tokens.device() &&
                        mega_checks::is_ue8m0_scale_dtype(fp8.post_sf.scalar_type()) && fp8.post_sf.is_contiguous(),
                    "post_sf must be contiguous uint8 or float8_e8m0fnu on the same XPU");
        TORCH_CHECK(hidden % 128 == 0, "FP8/FP4 hidden must be divisible by 128");
        if (!dispatch_only) {
            TORCH_CHECK(fp8.weights_sf.defined() && fp8.weights_sf.device() == post_tokens.device() &&
                            mega_checks::is_ue8m0_scale_dtype(fp8.weights_sf.scalar_type()),
                        "weights_sf must be uint8 or float8_e8m0fnu on the same XPU");
        }
    }
    check(workspace, at::kByte, "workspace");
    check(counts, at::kInt, "counts");
    TORCH_CHECK(post_tokens.dim() == 2 && hidden > 0 && post_tokens.size(1) % 8 == 0,
                "post_tokens must be [rows, hidden] ([rows, hidden / 2] bytes for FP4)");
    // Quantized MXFP4 output packs two e2m1 elements per byte.
    const int64_t intermediate =
        (!dispatch_only && output.defined() && output.dim() == 2) ? output.size(1) * (quant_out && fp4 ? 2 : 1) : 0;
    if (!dispatch_only) {
        TORCH_CHECK(output.dim() == 2 && output.size(0) == post_tokens.size(0) && intermediate > 0 && intermediate % 8 == 0,
                    "output must be [rows, intermediate] ([rows, intermediate / 2] bytes for quantized MXFP4)");
        if (quant_out) {
            TORCH_CHECK(intermediate % 32 == 0, "fused quantized output requires intermediate divisible by 32");
            TORCH_CHECK(fp8.output_sf.numel() >= post_tokens.size(0) * (intermediate / 32),
                        "output_sf is too small for [rows, intermediate / 32]");
        }
    }
    TORCH_CHECK(counts.dim() == 1 && counts.numel() > 0,
                "counts must have one int32 entry per expert; rows must be compact, without expert padding");
    if (!dispatch_only && !quantized) {
        TORCH_CHECK(
            weights.dim() == 3 && weights.size(0) == counts.numel() && weights.size(1) == hidden && weights.size(2) == 2 * intermediate,
            "weights must be dense-N [experts, hidden, 2 * intermediate]");
    }
    if (!dispatch_only && quantized) {
        TORCH_CHECK(
            weights.dim() == 3 && weights.size(0) == counts.numel() && weights.size(1) == 2 * intermediate && weights.size(2) == hidden / 2,
            "weights must be W4A8-prepacked e2m1 [experts, 2 * intermediate, hidden / 2]");
        TORCH_CHECK(intermediate % 16 == 0, "FP4 weights need intermediate divisible by 16");
        TORCH_CHECK(
            mega_checks::is_n_major_scale(fp8.weights_sf, counts.numel(), 2 * intermediate, hidden / 32),
            "weights_sf must be N-major UE8M0 [experts, 2 * intermediate, hidden / 32] (contiguous when transposed on the last two dims)");
    }
    for (auto extent : {post_tokens.size(0), counts.numel(), hidden}) {
        TORCH_CHECK(extent <= std::numeric_limits<int32_t>::max(), "dimensions must fit int32");
    }
    if (!dispatch_only) {
        TORCH_CHECK(2 * intermediate <= std::numeric_limits<int32_t>::max(), "dimensions must fit int32");
    }
    TORCH_CHECK(block_m > 0, "block_m must be positive");
    const auto layout = WorkspaceLayout::compute(post_tokens.size(0), block_m);
    TORCH_CHECK(workspace.dim() == 1 && workspace.numel() >= layout.size,
                "workspace must be a zero-initialized uint8 buffer of workspace_size(rows, block_m) bytes");
    auto& queue = c10::xpu::getCurrentXPUStream(post_tokens.get_device()).queue();
    const auto device = queue.get_device();
    const int workers = device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
    TORCH_CHECK(workers > 1, "Cannot determine a multi-core Xe3 persistent grid");
    DispatchGemmParams params{};
    params.weights = dispatch_only ? nullptr : weights.data_ptr();
    params.post_tokens = post_tokens.data_ptr();
    params.output = dispatch_only ? nullptr : output.data_ptr();
    params.output_sf = quant_out ? fp8.output_sf.data_ptr() : nullptr;
    params.fp8 = quantized;
    params.fp4 = fp4;
    params.activation_clamp = activation_clamp;
    if (quantized) {
        params.post_sf = static_cast<uint8_t*>(fp8.post_sf.data_ptr());
        params.weights_sf = dispatch_only ? nullptr : fp8.weights_sf.data_ptr();
    }
    params.counts = counts.data_ptr<int32_t>();
    params.workspace = workspace.data_ptr<uint8_t>();
    params.layout = layout;
    params.rows = post_tokens.size(0);
    params.routed_rows = routed_rows > 0 ? routed_rows : params.rows;
    params.hidden = hidden;
    params.intermediate = dispatch_only ? 0 : intermediate;
    params.experts = counts.numel();
    params.block_m = block_m;
    params.workers = workers;
    params.dispatch_only = dispatch_only;
    // Matches vLLM's kGateUpQuantLargeRows = 48 threshold for MXFP4 general QuantD SkipDead.
    params.quant_large = quant_out && fp4 && int64_t(params.routed_rows) > int64_t(params.experts) * 48;
    if (mode == Mode::L1Silu) {
        auto tile_counter = torch::zeros({1}, counts.options());
        (fp4 ? launch_standalone_gate_up_fp4 : launch_standalone_gate_up)(params, tile_counter.data_ptr<int32_t>(), queue);
        return;
    }
    check(indices, at::kInt, "indices");
    check(peer_ptrs, at::kLong, "peer_ptrs");
    check(dup_list, at::kInt, "dup_list");
    check(dup_next, at::kInt, "dup_next");
    check(block_need, at::kInt, "block_need");
    check(owner_rows, at::kInt, "owner_rows");
    TORCH_CHECK(indices.dim() == 2 && indices.size(0) == params.rows && indices.size(1) == 2,
                "indices must be int32 [rows, 2] (peer rank, source row)");
    TORCH_CHECK(peer_ptrs.dim() == 1 && peer_ptrs.numel() > 0, "peer_ptrs must be int64 peer addresses");
    TORCH_CHECK(dup_list.dim() == 1 && dup_list.numel() == params.rows && dup_next.dim() == 1 && dup_next.numel() == params.rows,
                "dup_list and dup_next must have one int32 entry per destination row");
    TORCH_CHECK(block_need.dim() == 1 && block_need.numel() == (int64_t(params.rows) + block_m - 1) / block_m,
                "block_need must count valid rows per dispatch block");
    TORCH_CHECK(owner_rows.dim() == 1 && owner_rows.numel() == int64_t(params.rows) + 1,
                "owner_rows must be [1 + rows]: the owner count, then the unique source-token owner rows");
    params.indices = indices.data_ptr<int32_t>();
    params.peer_ptrs = peer_ptrs.data_ptr<int64_t>();
    params.dup_list = dup_list.data_ptr<int32_t>();
    params.dup_next = dup_next.data_ptr<int32_t>();
    params.block_need = block_need.data_ptr<int32_t>();
    params.owner_rows = owner_rows.data_ptr<int32_t>();
    if (quantized) {
        check(fp8.peer_sf_ptrs, at::kLong, "peer_sf_ptrs");
        check(fp8.sf_index, at::kInt, "sf_index");
        TORCH_CHECK(fp8.peer_sf_ptrs.dim() == 1 && fp8.peer_sf_ptrs.numel() == peer_ptrs.numel(),
                    "peer_sf_ptrs must hold one int64 scale address per peer");
        TORCH_CHECK(fp8.sf_index.dim() == 2 && fp8.sf_index.size(0) == params.rows && fp8.sf_index.size(1) == 2,
                    "sf_index must be int32 [rows, 2] (post_sf offset, pitch)");
        params.peer_sf_ptrs = fp8.peer_sf_ptrs.data_ptr<int64_t>();
        params.sf_index = fp8.sf_index.data_ptr<int32_t>();
    }
    params.dispatch_wgs = fp4 ? std::max(1, (workers + 1) / 3) : std::max(1, workers / 2);
    if (const char* value = std::getenv("DEEPEP_DISPATCH_GEMM_DISPATCH_WGS")) {
        const std::string_view text(value);
        const auto result = std::from_chars(text.data(), text.data() + text.size(), params.dispatch_wgs);
        TORCH_CHECK(result.ec == std::errc{} && result.ptr == text.data() + text.size() && params.dispatch_wgs >= 0 &&
                        params.dispatch_wgs < workers,
                    "DEEPEP_DISPATCH_GEMM_DISPATCH_WGS must be an integer in [0, Xe3 cores - 1]");
    }
    if (fp4) {
        launch_fused_dispatch_gemm_fp4(params, queue);
    } else {
        launch_fused_dispatch_gemm(params, queue);
    }
}

}  // namespace

void dispatch(const torch::Tensor& post_tokens,
              const torch::Tensor& workspace,
              const torch::Tensor& counts,
              const torch::Tensor& indices,
              const torch::Tensor& peer_ptrs,
              const torch::Tensor& dup_list,
              const torch::Tensor& dup_next,
              const torch::Tensor& block_need,
              const torch::Tensor& owner_rows,
              int block_m) {
    run(Mode::Dispatch, indices, {}, workspace, post_tokens, {}, counts, peer_ptrs, dup_list, dup_next, block_need, owner_rows, block_m);
}

void mega_dispatch_l1_silu(const torch::Tensor& weights,
                           const torch::Tensor& post_tokens,
                           const torch::Tensor& output,
                           const torch::Tensor& workspace,
                           const torch::Tensor& counts,
                           const torch::Tensor& indices,
                           const torch::Tensor& peer_ptrs,
                           const torch::Tensor& dup_list,
                           const torch::Tensor& dup_next,
                           const torch::Tensor& block_need,
                           const torch::Tensor& owner_rows,
                           int block_m,
                           float activation_clamp) {
    run(Mode::DispatchL1Silu,
        indices,
        weights,
        workspace,
        post_tokens,
        output,
        counts,
        peer_ptrs,
        dup_list,
        dup_next,
        block_need,
        owner_rows,
        block_m,
        {},
        activation_clamp);
}

void l1_silu(const torch::Tensor& weights,
             const torch::Tensor& post_tokens,
             const torch::Tensor& output,
             const torch::Tensor& workspace,
             const torch::Tensor& counts,
             int block_m) {
    run(Mode::L1Silu, {}, weights, workspace, post_tokens, output, counts, {}, {}, {}, {}, {}, block_m);
}

void dispatch_fp8(const torch::Tensor& post_tokens,
                  const torch::Tensor& post_sf,
                  const torch::Tensor& workspace,
                  const torch::Tensor& counts,
                  const torch::Tensor& indices,
                  const torch::Tensor& peer_ptrs,
                  const torch::Tensor& peer_sf_ptrs,
                  const torch::Tensor& sf_index,
                  const torch::Tensor& dup_list,
                  const torch::Tensor& dup_next,
                  const torch::Tensor& block_need,
                  const torch::Tensor& owner_rows,
                  int block_m) {
    run(Mode::Dispatch,
        indices,
        {},
        workspace,
        post_tokens,
        {},
        counts,
        peer_ptrs,
        dup_list,
        dup_next,
        block_need,
        owner_rows,
        block_m,
        {{}, post_sf, peer_sf_ptrs, sf_index});
}

void mega_dispatch_l1_silu_fp8_fp4(const torch::Tensor& weights,
                                   const torch::Tensor& weights_sf,
                                   const torch::Tensor& post_tokens,
                                   const torch::Tensor& post_sf,
                                   const torch::Tensor& output,
                                   const torch::Tensor& workspace,
                                   const torch::Tensor& counts,
                                   const torch::Tensor& indices,
                                   const torch::Tensor& peer_ptrs,
                                   const torch::Tensor& peer_sf_ptrs,
                                   const torch::Tensor& sf_index,
                                   const torch::Tensor& dup_list,
                                   const torch::Tensor& dup_next,
                                   const torch::Tensor& block_need,
                                   const torch::Tensor& owner_rows,
                                   int block_m,
                                   float activation_clamp,
                                   const std::optional<torch::Tensor>& output_sf,
                                   int routed_rows) {
    run(Mode::DispatchL1Silu,
        indices,
        weights,
        workspace,
        post_tokens,
        output,
        counts,
        peer_ptrs,
        dup_list,
        dup_next,
        block_need,
        owner_rows,
        block_m,
        {weights_sf, post_sf, peer_sf_ptrs, sf_index, false, output_sf.value_or(torch::Tensor{})},
        activation_clamp,
        routed_rows);
}

void l1_silu_fp8_fp4(const torch::Tensor& weights,
                     const torch::Tensor& weights_sf,
                     const torch::Tensor& post_tokens,
                     const torch::Tensor& post_sf,
                     const torch::Tensor& output,
                     const torch::Tensor& workspace,
                     const torch::Tensor& counts,
                     int block_m,
                     const std::optional<torch::Tensor>& output_sf,
                     int routed_rows) {
    run(Mode::L1Silu,
        {},
        weights,
        workspace,
        post_tokens,
        output,
        counts,
        {},
        {},
        {},
        {},
        {},
        block_m,
        {weights_sf, post_sf, {}, {}, false, output_sf.value_or(torch::Tensor{})},
        0.0f,
        routed_rows);
}

void dispatch_fp4(const torch::Tensor& post_tokens,
                  const torch::Tensor& post_sf,
                  const torch::Tensor& workspace,
                  const torch::Tensor& counts,
                  const torch::Tensor& indices,
                  const torch::Tensor& peer_ptrs,
                  const torch::Tensor& peer_sf_ptrs,
                  const torch::Tensor& sf_index,
                  const torch::Tensor& dup_list,
                  const torch::Tensor& dup_next,
                  const torch::Tensor& block_need,
                  const torch::Tensor& owner_rows,
                  int block_m) {
    run(Mode::Dispatch,
        indices,
        {},
        workspace,
        post_tokens,
        {},
        counts,
        peer_ptrs,
        dup_list,
        dup_next,
        block_need,
        owner_rows,
        block_m,
        {{}, post_sf, peer_sf_ptrs, sf_index, true});
}

void mega_dispatch_l1_silu_fp4_fp4(const torch::Tensor& weights,
                                   const torch::Tensor& weights_sf,
                                   const torch::Tensor& post_tokens,
                                   const torch::Tensor& post_sf,
                                   const torch::Tensor& output,
                                   const torch::Tensor& workspace,
                                   const torch::Tensor& counts,
                                   const torch::Tensor& indices,
                                   const torch::Tensor& peer_ptrs,
                                   const torch::Tensor& peer_sf_ptrs,
                                   const torch::Tensor& sf_index,
                                   const torch::Tensor& dup_list,
                                   const torch::Tensor& dup_next,
                                   const torch::Tensor& block_need,
                                   const torch::Tensor& owner_rows,
                                   int block_m,
                                   float activation_clamp,
                                   const std::optional<torch::Tensor>& output_sf,
                                   int routed_rows) {
    run(Mode::DispatchL1Silu,
        indices,
        weights,
        workspace,
        post_tokens,
        output,
        counts,
        peer_ptrs,
        dup_list,
        dup_next,
        block_need,
        owner_rows,
        block_m,
        {weights_sf, post_sf, peer_sf_ptrs, sf_index, true, output_sf.value_or(torch::Tensor{})},
        activation_clamp,
        routed_rows);
}

void l1_silu_fp4_fp4(const torch::Tensor& weights,
                     const torch::Tensor& weights_sf,
                     const torch::Tensor& post_tokens,
                     const torch::Tensor& post_sf,
                     const torch::Tensor& output,
                     const torch::Tensor& workspace,
                     const torch::Tensor& counts,
                     int block_m,
                     const std::optional<torch::Tensor>& output_sf,
                     int routed_rows) {
    run(Mode::L1Silu,
        {},
        weights,
        workspace,
        post_tokens,
        output,
        counts,
        {},
        {},
        {},
        {},
        {},
        block_m,
        {weights_sf, post_sf, {}, {}, true, output_sf.value_or(torch::Tensor{})},
        0.0f,
        routed_rows);
}

}  // namespace deep_ep::dispatch_gemm
