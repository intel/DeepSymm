#include "dispatch_gemm_kernel.hpp"

namespace deep_ep::dispatch_gemm {

// FP4 (e2m1) tokens x MXFP4-prepacked FP4 weights, UE8M0 per-32 scales.
void launch_standalone_gate_up_fp4(DispatchGemmParams p, int32_t* counter, sycl::queue& queue) {
    auto args = gate_up_args(p);
    args.tile_counter = counter;
    gg::launch_gate_up_act_clamp<gg::GreedyDtype::MXFP4, gg::MoEActivationType::SILU, false>(queue, args);
}

void launch_fused_dispatch_gemm_fp4(DispatchGemmParams p, sycl::queue& queue) {
    launch_fused<gg::GreedyDtype::MXFP4>(p, queue);
}

}  // namespace deep_ep::dispatch_gemm
