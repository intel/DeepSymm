#include "dispatch_gemm_kernel.hpp"

namespace deep_ep::dispatch_gemm {

void launch_standalone_gate_up(DispatchGemmParams p, int32_t* counter, sycl::queue& queue) {
    auto args = gate_up_args(p);
    args.tile_counter = counter;
    if (p.fp8) {
        gg::launch_gate_up_act_clamp<gg::GreedyDtype::W4A8, gg::MoEActivationType::SILU, false>(queue, args);
    } else {
        gg::launch_gate_up_act_clamp<gg::GreedyDtype::BF16, gg::MoEActivationType::SILU, false>(queue, args);
    }
}

void launch_fused_dispatch_gemm(DispatchGemmParams p, sycl::queue& queue) {
    if (p.fp8) {
        launch_fused<gg::GreedyDtype::W4A8>(p, queue);
    } else {
        launch_fused<gg::GreedyDtype::BF16>(p, queue);
    }
}

}  // namespace deep_ep::dispatch_gemm
