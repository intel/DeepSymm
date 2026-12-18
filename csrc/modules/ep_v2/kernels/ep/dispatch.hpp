#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/backend.hpp>

#include "../../common/exception.hpp"
#include "../../config/ep.hpp"
#include "../../device/comm/barrier.hpp"
#include "../../device/common/compiled.hpp"
#include "../../device/common/math.hpp"
#include "../../runtime/device.hpp"
#include "../../runtime/jit.hpp"

namespace deep_symm::ep_v2::ep {

constexpr int kNumNotifyWarps = 4;

static int get_num_notify_smem_bytes(const int& num_ranks, const int& num_experts) {
    return math::align(num_ranks + num_experts, kNumNotifyWarps * 32) * static_cast<int>(sizeof(int));
}

static void launch_dispatch(void* x,
                            void* sf,
                            topk_idx_t* topk_idx,
                            float* topk_weights,
                            int* cumulative_local_expert_recv_stats,
                            int* psum_num_recv_tokens_per_scaleup_rank,
                            int* psum_num_recv_tokens_per_expert,
                            int* num_unaligned_recv_tokens_per_expert,
                            int* dst_buffer_slot_idx,
                            int* token_metadata_at_forward,
                            const int& num_tokens,
                            const int& num_max_tokens_per_rank,
                            const int& logical_hidden,
                            const int& num_hidden_bytes,
                            const int& num_sf_packs,
                            const int& sf_token_stride,
                            const int& sf_hidden_stride,
                            const int& num_experts,
                            const int& num_topk,
                            const int& expert_alignment,
                            const comm::SymmHandle& handle,
                            void* buffer,
                            void* workspace,
                            void* mapped_host_workspace,
                            const int& scaleout_rank_idx,
                            const int& scaleup_rank_idx,
                            const int& num_scaleout_ranks,
                            const int& num_scaleup_ranks,
                            const bool& is_scaleup_pcie,
                            const int& num_sms,
                            const int& num_channels_per_sm,
                            const int& num_qps,
                            const int64_t& num_timeout_cycles,
                            const bool& cached_mode,
                            const bool& do_cpu_sync,
                            const c10::xpu::XPUStream& stream,
                            const int sched_num_tokens = -1,
                            const bool dispatch_forward = false) {
    const int tuned_tokens = sched_num_tokens >= 0 ? sched_num_tokens : num_tokens;
    // Cached mode does not support expert token counting
    if (cached_mode)
        EP_HOST_ASSERT(cumulative_local_expert_recv_stats == nullptr);

    // TODO(scale-out): hybrid kernels (scaleout + forward warps, `token_metadata_at_forward`) are the next step
    EP_HOST_ASSERT(num_scaleout_ranks == 1 and "Hybrid dispatch is not supported yet");

    // Notify warps
    const int num_notify_warps = cached_mode ? 0 : kNumNotifyWarps;
    const bool reuse_slot_indices = cached_mode;
    EP_HOST_ASSERT(num_notify_warps % 4 == 0);

    // TODO(scale-out): non-PCIe scaleup
    EP_HOST_ASSERT(is_scaleup_pcie and "Non-PCIe scaleup dispatch is not supported yet");
    const bool use_sf = num_sf_packs > 0;
    const bool valid_bf16 = not use_sf and num_hidden_bytes == logical_hidden * 2;
    const bool valid_fp8 = use_sf and num_hidden_bytes == logical_hidden;
    const bool valid_mxfp4 = use_sf and logical_hidden % 2 == 0 and num_hidden_bytes == logical_hidden / 2;
    EP_HOST_ASSERT((valid_bf16 or valid_fp8 or valid_mxfp4) and
                   "Dispatch data must be BF16, FP8 E4M3 with scales, or packed MXFP4 with scales");
    EP_HOST_ASSERT(
        (not use_sf or (logical_hidden % config::kNumSFChannels == 0 and num_sf_packs == logical_hidden / config::kNumSFChannels)) and
        "Quantized dispatch takes one SF pack per `config::kNumSFChannels` channels");

    // Other warps: no shared memory staging on Xe, the data-copy warp count is tuned per shape and tokens
    // (`config::get_tuned_num_warps`), by default (and for unlisted shapes) the platform policy
    // `runtime::get_num_dispatch_copy_warps`
    int num_dispatch_warps = runtime::get_num_dispatch_copy_warps(num_notify_warps);
    if (const int config_idx = config::find_config(num_scaleup_ranks, logical_hidden, num_experts, num_topk); config_idx >= 0) {
        const auto kernel = use_sf ? config::Kernel::DispatchFP8 : config::Kernel::DispatchBF16;
        num_dispatch_warps = config::get_tuned_num_warps(config_idx, kernel, num_sms, tuned_tokens, num_dispatch_warps);
    }
    num_dispatch_warps = deep_jit::get_env<int>("EP_DISPATCH_NUM_WARPS", num_dispatch_warps);

    // Cross-NUMA forwarding through the partner rank; when `dispatch_forward` is false while `token_metadata_at_forward`
    // is provided, dispatch runs direct P2P and still emits `forward_metadata` so combine can use its cross-NUMA forwarder
    const bool forward = dispatch_forward;
    const bool emit_forward_metadata = (not forward) and (token_metadata_at_forward != nullptr);
    EP_HOST_ASSERT(not forward or token_metadata_at_forward != nullptr);
    int num_forward_warps = 0;
    if (forward) {
        if (const int forward_idx = config::find_forward_config(num_scaleup_ranks, logical_hidden, num_experts, num_topk);
            forward_idx >= 0) {
            const auto launch = config::get_forward_launch_config(forward_idx, false, tuned_tokens);
            num_dispatch_warps = deep_jit::get_env<int>("EP_DISPATCH_NUM_WARPS", launch.num_warps);
            num_forward_warps = launch.num_forward_warps;
        } else {
            num_forward_warps = std::min(4, runtime::kNumMaxWarpsPerWorkGroup - num_notify_warps - num_dispatch_warps);
            if (num_forward_warps <= 0) {
                num_dispatch_warps = (runtime::kNumMaxWarpsPerWorkGroup - num_notify_warps) / 2;
                num_forward_warps = num_dispatch_warps;
            }
        }
        num_forward_warps = deep_jit::get_env<int>("EP_V2_FORWARD_NUM_WARPS", num_forward_warps);
    }
    EP_HOST_ASSERT(num_dispatch_warps > 0 and
                   num_notify_warps + num_dispatch_warps + num_forward_warps <= runtime::kNumMaxWarpsPerWorkGroup and
                   "Too many warps per work-group");
    EP_HOST_ASSERT(not forward or num_forward_warps > 0);
    const int num_threads = (num_notify_warps + num_dispatch_warps + num_forward_warps) * 32;

    // Notify shared memory, bound as the trailing dynamic SLM argument of the kernel entry (at least one int)
    const int num_slm_bytes =
        std::max<int>(num_notify_warps > 0 ? get_num_notify_smem_bytes(num_scaleup_ranks, num_experts) : 0, static_cast<int>(sizeof(int)));

    EP_HOST_ASSERT(not(forward or emit_forward_metadata) or
                   ((num_scaleup_ranks == 4 or num_scaleup_ranks == 8) and not reuse_slot_indices));

    // Compile
    // here some define is for tuning, reserve here for furture different platform
    const auto kernel = jit->compile("dispatch",
                                     std::format(R"(
#define EP_V2_PACK_META64 {}
#define EP_V2_SKIP_SELF_DISPATCH {}
#define EP_V2_FORWARD_TAIL_BATCH {}
#define EP_V2_FORWARD_NUM_CHANNELS {}
#define EP_V2_FORWARD_LOCAL_WARPS {}
#define EP_V2_EMIT_FORWARD_METADATA {}
#define EP_DISPATCH_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/dispatch.hpp>
)",
                                                 forward ? 0 : 1,
                                                 forward ? 0 : 1,
                                                 tuned_tokens <= 4096 ? 2 : 4,
                                                 num_max_tokens_per_rank >= 8192 ? 256 : 128,
                                                 forward and num_dispatch_warps >= 8 ? num_dispatch_warps / 2 : 0,
                                                 emit_forward_metadata ? 1 : 0,
                                                 is_scaleup_pcie,
                                                 do_cpu_sync,
                                                 reuse_slot_indices,
                                                 forward,
                                                 num_sms,
                                                 num_notify_warps,
                                                 num_dispatch_warps,
                                                 num_forward_warps,
                                                 num_scaleup_ranks,
                                                 num_hidden_bytes,
                                                 num_sf_packs,
                                                 num_max_tokens_per_rank,
                                                 num_experts,
                                                 num_topk,
                                                 expert_alignment,
                                                 num_qps,
                                                 num_timeout_cycles));

    // Launch (cooperative, as the kernel has grid barriers)
    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .num_slm_bytes = num_slm_bytes,
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_sms)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_threads)),
                    .num_dims = 1,
                    .cooperative = true,
                },
                x,
                static_cast<sf_pack_t*>(sf),
                topk_idx,
                topk_weights,
                cumulative_local_expert_recv_stats,
                psum_num_recv_tokens_per_scaleup_rank,
                psum_num_recv_tokens_per_expert,
                num_unaligned_recv_tokens_per_expert,
                dst_buffer_slot_idx,
                token_metadata_at_forward,
                num_tokens,
                tuned_tokens,
                sf_token_stride,
                sf_hidden_stride,
                handle,
                buffer,
                workspace,
                mapped_host_workspace,
                scaleup_rank_idx);
}

// NOTES: the epilogue uses the Xe cores of the dispatch kernel unless `EP_EPILOGUE_NUM_SMS` overrides
static void launch_dispatch_copy_epilogue(void* buffer,
                                          void* workspace,
                                          int* psum_num_recv_tokens_per_scaleup_rank,
                                          int* psum_num_recv_tokens_per_expert,
                                          void* recv_x,
                                          void* recv_sf,
                                          topk_idx_t* recv_topk_idx,
                                          float* recv_topk_weights,
                                          int* recv_src_metadata,
                                          int* channel_linked_list,
                                          int* num_unaligned_recv_tokens_per_expert,
                                          const int& num_recv_tokens,
                                          const int& num_max_tokens_per_rank,
                                          const int& num_hidden_bytes,
                                          const int& num_sf_packs,
                                          const int& num_experts,
                                          const int& num_topk,
                                          const int& expert_alignment,
                                          const int& scaleout_rank_idx,
                                          const int& scaleup_rank_idx,
                                          const int& num_scaleout_ranks,
                                          const int& num_scaleup_ranks,
                                          const int& num_sms,
                                          const int& num_channels,
                                          const bool& do_expand,
                                          const bool& cached_mode,
                                          const bool& do_zero_padding,
                                          const bool& numa_forward,
                                          const c10::xpu::XPUStream& stream,
                                          const int num_warps = runtime::kNumDispatchEpilogueWarps,
                                          void* src_x = nullptr,
                                          void* src_sf = nullptr,
                                          topk_idx_t* src_topk_idx = nullptr,
                                          float* src_topk_weights = nullptr,
                                          const int& sf_token_stride = 0,
                                          const int& sf_hidden_stride = 0,
                                          const bool& bypass_l2_store = false) {
    // TODO(scale-out): hybrid mode (`num_scaleout_ranks > 1`, multiple channels)
    EP_HOST_ASSERT(num_scaleout_ranks == 1 and num_channels == 1 and "Hybrid dispatch epilogue is not supported yet");
    EP_HOST_ASSERT((not do_zero_padding or do_expand) and "Zero padding needs expand mode");

    // No shared memory staging on Xe, so the number of warps is not bounded by shared memory
    const int kNumWarps = deep_jit::get_env<int>("EP_DISPATCH_EPILOGUE_NUM_WARPS", num_warps);
    EP_HOST_ASSERT(kNumWarps > 0 and kNumWarps <= 32 and "Invalid dispatch epilogue warp count");
    const int kNumThreads = kNumWarps * 32;
    const int kBypassL2Store = deep_jit::get_env<int>("EP_DISPATCH_EPILOGUE_BYPASS_L2_STORE", bypass_l2_store ? 1 : 0);
    const int kTileVecs = deep_jit::get_env<int>("EP_DISPATCH_EPILOGUE_TILE_VECS", 8);

    // Compile
    const auto kernel = jit->compile("dispatch_copy_epilogue",
                                     std::format(R"(
#define EP_V2_PACK_META64 {}
#define EP_V2_SKIP_SELF_DISPATCH {}
#define EP_V2_EPI_BYPASS_L2_STORE {}
#define EP_V2_EPI_TILE_VECS {}
#define EP_DISPATCH_COPY_EPILOGUE_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/dispatch_copy_epilogue.hpp>
)",
                                                 numa_forward ? 0 : 1,
                                                 numa_forward ? 0 : 1,
                                                 kBypassL2Store ? 1 : 0,
                                                 kTileVecs,
                                                 do_expand,
                                                 cached_mode,
                                                 do_zero_padding,
                                                 numa_forward,
                                                 num_sms,
                                                 num_channels,
                                                 kNumWarps,
                                                 num_scaleout_ranks,
                                                 num_scaleup_ranks,
                                                 num_hidden_bytes,
                                                 num_sf_packs,
                                                 num_max_tokens_per_rank,
                                                 num_experts,
                                                 num_topk,
                                                 expert_alignment));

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
                buffer,
                workspace,
                psum_num_recv_tokens_per_scaleup_rank,
                psum_num_recv_tokens_per_expert,
                recv_x,
                static_cast<sf_pack_t*>(recv_sf),
                recv_topk_idx,
                recv_topk_weights,
                recv_src_metadata,
                channel_linked_list,
                num_unaligned_recv_tokens_per_expert,
                num_recv_tokens,
                scaleout_rank_idx,
                scaleup_rank_idx,
                src_x,
                static_cast<sf_pack_t*>(src_sf),
                src_topk_idx,
                src_topk_weights,
                sf_token_stride,
                sf_hidden_stride);
}

}  // namespace deep_symm::ep_v2::ep
