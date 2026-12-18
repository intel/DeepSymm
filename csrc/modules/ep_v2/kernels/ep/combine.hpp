#pragma once

#include <algorithm>
#include <cstdint>
#include <format>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/backend.hpp>

#include "../../common/exception.hpp"
#include "../../config/ep.hpp"
#include "../../device/comm/barrier.hpp"
#include "../../device/common/compiled.hpp"
#include "../../runtime/device.hpp"
#include "../../runtime/jit.hpp"

namespace deep_symm::ep_v2::ep {

// Kernels are JIT-compiled per launch configuration (DeepJIT); the reduce epilogue uses the Xe cores of the combine kernel
// unless `EP_COMBINE_EPILOGUE_NUM_SMS` overrides
// Warps per work-group of the combine kernel: tuned per shape and tokens (config/ep.hpp), by default (and for unlisted
// shapes) the platform policy (runtime/device.hpp) as for the reduce epilogue

static void* launch_combine(void* x,
                            void* topk_weights,
                            int* src_metadata,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* token_metadata_at_forward,
                            int* channel_linked_list,
                            const comm::SymmHandle& handle,
                            void* buffer,
                            void* workspace,
                            const int& num_reduced_tokens,
                            const int& num_combined_tokens,
                            const int& num_max_tokens_per_rank,
                            const int& hidden,
                            const int& num_experts,
                            const int& num_topk,
                            const int& num_qps,
                            const int64_t& num_timeout_cycles,
                            const int& num_scaleout_ranks,
                            const int& num_scaleup_ranks,
                            const int& scaleout_rank_idx,
                            const int& scaleup_rank_idx,
                            const bool& is_scaleup_pcie,
                            const int& num_sms,
                            const int& num_channels,
                            const bool& use_expanded_layout,
                            const bool& allow_multiple_reduction,
                            const bool& apply_weights,
                            const c10::xpu::XPUStream& stream) {
    // TODO(scale-out): hybrid combine (scale-up and forward warps) is the next step
    EP_HOST_ASSERT(num_scaleout_ranks == 1 and num_channels == 1 and "Hybrid combine is not supported yet");
    EP_HOST_ASSERT(channel_linked_list == nullptr);
    EP_HOST_ASSERT(not apply_weights or (use_expanded_layout and topk_weights != nullptr));

    // Cross-NUMA forwarding through the partner rank, enabled by the dispatch handle's forward metadata
    const bool forward = token_metadata_at_forward != nullptr;
    EP_HOST_ASSERT(not forward or num_scaleup_ranks == 4 or num_scaleup_ranks == 8);

    EP_HOST_ASSERT(is_scaleup_pcie and "Non-PCIe scaleup combine is not supported yet");
    EP_HOST_ASSERT(not forward or not use_expanded_layout or allow_multiple_reduction);

    // No shared memory staging on Xe, so the number of warps is not bounded by shared memory
    const int num_ranks = num_scaleup_ranks * num_scaleout_ranks;
    const int eff_num_sms = deep_jit::get_env<int>("EP_COMBINE_NUM_SMS", num_sms);
    int num_warps = runtime::get_num_combine_warps(num_ranks);
    if (const int config_idx = config::find_config(num_ranks, hidden, num_experts, num_topk); config_idx >= 0)
        num_warps = config::get_tuned_num_warps(config_idx, config::Kernel::Combine, eff_num_sms, num_combined_tokens, num_warps);
    num_warps = deep_jit::get_env<int>("EP_COMBINE_NUM_WARPS", num_warps);
    EP_HOST_ASSERT(num_warps > 0 and num_warps <= runtime::kNumMaxWarpsPerWorkGroup and "Too many warps per work-group");
    int num_forward_warps = 0;
    bool slm_pipe = false;
    int slm_sender_warps = 4, slm_slots_per_prod = use_expanded_layout ? 4 : 8;
    int num_groups = num_sms;
    int num_slm_bytes = 64;
    if (forward) {
        // Tuned per shape and tokens (config/ep.hpp), else 12 contributor and 8 forwarder warps
        int default_warps = 12, default_forward_warps = 8;
        if (const int forward_idx = config::find_forward_config(num_ranks, hidden, num_experts, num_topk); forward_idx >= 0) {
            const auto launch = config::get_forward_launch_config(forward_idx, true, num_combined_tokens);
            default_warps = launch.num_warps, default_forward_warps = launch.num_forward_warps;
        }
        num_warps = deep_jit::get_env<int>("EP_COMBINE_NUM_WARPS", default_warps);
        num_forward_warps = deep_jit::get_env<int>("EP_V2_COMBINE_FORWARD_NUM_WARPS", default_forward_warps);
        num_warps = std::min(num_warps, runtime::kNumMaxWarpsPerWorkGroup - num_forward_warps);
        EP_HOST_ASSERT(num_forward_warps > 0 and num_warps > 0);
    } else {
        // Intra-NUMA SLM producer-sender pipeline (enabled for EP4 T >= 384 when the SLM budget fits the device, e.g. 384 KB on
        // CRI and 128 KB on BMG):
        // decouples local HBM gather/reduce producer warps from PCIe sender warps via on-chip Xe Core SLM (zero L2/HBM writeback
        // and zero sysrel eviction overhead). Expanded combine uses `6 SMs x (4 sender + 8 producer warps)` with 4 SLM slots/producer
        // (2:1 producer:sender to hide multi-slot HBM gather/reduce), while non-expanded combine already has contiguous pre-reduced
        // rows so `6 SMs x (4 sender + 4 producer warps)` with 8 SLM slots/producer avoids extra HBM read contention and hits ~47 GB/s
        constexpr int kSlmMinTokens = 384;
        constexpr int kSlmSms = 6;
        constexpr int kSlmSenderWarps = 4;
        const int num_max_slm_bytes = static_cast<int>(
            std::min<uint64_t>(384 * 1024, deep_jit::xpu::get_current_sycl_device().get_info<sycl::info::device::local_mem_size>()));
        const int slm_prod_warps = use_expanded_layout ? 8 : 4;
        const int slot_bytes = hidden * static_cast<int>(sizeof(uint16_t)) + 64;
        const int required_slm_bytes = slm_prod_warps * slm_slots_per_prod * slot_bytes + slm_prod_warps * 2 * 64;
        const bool allow_slm_pipe = (not use_expanded_layout or allow_multiple_reduction) and (num_topk <= 13);
        slm_pipe =
            allow_slm_pipe and (num_ranks == 4) and (num_combined_tokens >= kSlmMinTokens) and (required_slm_bytes <= num_max_slm_bytes);
        if (slm_pipe) {
            slm_sender_warps = kSlmSenderWarps;
            num_groups = kSlmSms;
            num_warps = slm_sender_warps + slm_prod_warps;
            EP_HOST_ASSERT(num_warps <= runtime::kNumMaxWarpsPerWorkGroup);
            num_slm_bytes = required_slm_bytes;
        }
    }
    const int num_threads = (num_warps + num_forward_warps) * 32;

    // Compile
    const auto kernel = jit->compile("combine",
                                     std::format(R"(
#define EP_V2_COMBINE_SLM_PIPE {}
#define EP_V2_COMBINE_SLM_SEND_WARPS {}
#define EP_V2_COMBINE_SLM_SLOTS {}
#define EP_V2_PACK_META64 {}
#define EP_V2_COMBINE_WAVEFRONT {}
#define EP_COMBINE_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/combine.hpp>
)",
                                                 slm_pipe ? 1 : 0,
                                                 slm_sender_warps,
                                                 slm_slots_per_prod,
                                                 1,
                                                 num_combined_tokens >= 512 ? 1 : 0,
                                                 is_scaleup_pcie,
                                                 use_expanded_layout,
                                                 allow_multiple_reduction,
                                                 forward,
                                                 apply_weights,
                                                 num_groups,
                                                 num_warps,
                                                 num_forward_warps,
                                                 num_ranks,
                                                 hidden,
                                                 num_max_tokens_per_rank,
                                                 num_experts,
                                                 num_topk,
                                                 num_qps,
                                                 num_timeout_cycles));

    // Launch (cooperative, as the kernel has grid barriers)
    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .num_slm_bytes = static_cast<uint32_t>(num_slm_bytes),
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_groups)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_threads)),
                    .num_dims = 1,
                    .cooperative = true,
                },
                x,
                static_cast<float*>(topk_weights),
                src_metadata,
                psum_num_recv_tokens_per_scaleup_rank,
                token_metadata_at_forward,
                handle,
                buffer,
                workspace,
                scaleup_rank_idx,
                num_reduced_tokens);

    // Return the buffer to be reduced
    return buffer;
}

static void launch_combine_reduce_epilogue(void* combined_x,
                                           float* combined_topk_weights,
                                           topk_idx_t* combined_topk_idx,
                                           const int& num_combined_tokens,
                                           const int& num_max_tokens_per_rank,
                                           const int& hidden,
                                           const int& num_experts,
                                           const int& num_topk,
                                           void* reduce_buffer,
                                           void* bias_0,
                                           void* bias_1,
                                           const int& num_scaleout_ranks,
                                           const int& num_scaleup_ranks,
                                           const int& scaleout_rank_idx,
                                           const int& scaleup_rank_idx,
                                           const int& num_sms,
                                           const bool& use_expanded_layout,
                                           const bool& allow_multiple_reduction,
                                           const bool& forward,
                                           const c10::xpu::XPUStream& stream,
                                           const int num_warps = runtime::kNumCombineEpilogueWarps,
                                           const bool& bypass_l2_store = false,
                                           const int& split_h = 1) {
    // TODO(scale-out): hybrid mode (`num_scaleout_ranks > 1`)
    EP_HOST_ASSERT(num_scaleout_ranks == 1 and "Hybrid combine epilogue is not supported yet");
    EP_HOST_ASSERT(not forward or not use_expanded_layout or allow_multiple_reduction);

    // No shared memory staging on Xe, so the number of warps is not bounded by shared memory
    const int kNumWarps = deep_jit::get_env<int>("EP_COMBINE_EPILOGUE_NUM_WARPS", num_warps);
    EP_HOST_ASSERT(kNumWarps > 0 and kNumWarps <= 32 and "Invalid combine epilogue warp count");
    const int kNumThreads = kNumWarps * 32;
    const int kBypassL2Store = deep_jit::get_env<int>("EP_COMBINE_EPILOGUE_BYPASS_L2_STORE", bypass_l2_store ? 1 : 0);
    const int kSplitH = deep_jit::get_env<int>("EP_COMBINE_EPILOGUE_SPLIT_H", split_h);
    EP_HOST_ASSERT(kSplitH >= 1 and kSplitH <= 32 and "Invalid combine epilogue split_h");

    // Compile
    const auto kernel = jit->compile("combine_reduce_epilogue",
                                     std::format(R"(
#define EP_V2_PACK_META64 {}
#define EP_V2_EPI_BYPASS_L2_STORE {}
#define EP_V2_COMBINE_EPI_SPLIT_H {}
#define EP_COMBINE_REDUCE_EPILOGUE_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/combine_reduce_epilogue.hpp>
)",
                                                 forward ? 0 : 1,
                                                 kBypassL2Store ? 1 : 0,
                                                 kSplitH,
                                                 use_expanded_layout,
                                                 allow_multiple_reduction,
                                                 forward,
                                                 num_sms,
                                                 kNumWarps,
                                                 num_scaleout_ranks,
                                                 num_scaleup_ranks,
                                                 hidden,
                                                 num_max_tokens_per_rank,
                                                 num_experts,
                                                 num_topk));

    // Launch
    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .num_slm_bytes = 0,
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_sms)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(kNumThreads)),
                    .num_dims = 1,
                    .cooperative = false,
                },
                combined_x,
                combined_topk_weights,
                combined_topk_idx,
                reduce_buffer,
                bias_0,
                bias_1,
                num_combined_tokens,
                scaleout_rank_idx,
                scaleup_rank_idx);
}

}  // namespace deep_symm::ep_v2::ep
