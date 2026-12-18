#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/backend.hpp>

#include "../../common/exception.hpp"
#include "../../device/comm/barrier.hpp"
#include "../../runtime/jit.hpp"

namespace deep_symm::ep_v2::comm {

static void launch_barrier(const SymmHandle& handle,
                           void* signals,
                           const int& scaleout_rank_idx,
                           const int& scaleup_rank_idx,
                           const int& num_scaleout_ranks,
                           const int& num_scaleup_ranks,
                           const int64_t& num_timeout_cycles,
                           const bool& is_scaleup_pcie,
                           const bool& flush_stores,
                           const bool& sequential,
                           const c10::xpu::XPUStream& stream) {
    // Number of threads equals to the number of ranks
    constexpr auto kNumThreads = 512;

    // Only intranode PCIe barriers are implemented, other configurations end the process
    if (num_scaleout_ranks != 1 or not is_scaleup_pcie) {
        std::fprintf(stderr,
                     "DeepEP barrier: unsupported configuration (num_scaleout_ranks=%d, is_scaleup_pcie=%d), "
                     "only intranode PCIe barriers are supported\n",
                     num_scaleout_ranks,
                     static_cast<int>(is_scaleup_pcie));
        std::abort();
    }
    const auto num_sms = 1;

    // Compile
    const auto kernel = jit->compile("barrier",
                                     std::format(R"(
#define EP_BARRIER_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/comm/barrier.hpp>
)",
                                                 is_scaleup_pcie,
                                                 num_sms,
                                                 kNumThreads,
                                                 num_scaleout_ranks,
                                                 num_scaleup_ranks,
                                                 num_timeout_cycles,
                                                 flush_stores,
                                                 sequential));

    // Launch (cooperative, as the kernel has grid barriers)
    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .num_slm_bytes = 0,
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_sms)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(kNumThreads)),
                    .num_dims = 1,
                    .cooperative = true,
                },
                handle,
                signals,
                scaleout_rank_idx,
                scaleup_rank_idx);
}

}  // namespace deep_symm::ep_v2::comm
