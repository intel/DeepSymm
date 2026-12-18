#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <memory>
#include <vector>

#include <c10/xpu/XPUStream.h>

#include <deep_jit/backend/xpu/backend.hpp>

#include "../../common/exception.hpp"
#include "../../config/ep.hpp"
#include "../../device/common/compiled.hpp"
#include "../../device/common/math.hpp"
#include "../../runtime/device.hpp"
#include "../../runtime/jit.hpp"

namespace deep_symm::ep_v2::ep {

static void launch_direct_ll_dispatch_expanded(void* x,
                                               void* sf,
                                               const topk_idx_t* topk_idx,
                                               const float* topk_weights,
                                               int* cumulative_local_expert_recv_stats,
                                               int* psum_num_recv_tokens_per_scaleup_rank,
                                               int* psum_num_recv_tokens_per_expert,
                                               int* num_unaligned_recv_tokens_per_expert,
                                               void* recv_x,
                                               void* recv_sf,
                                               float* recv_topk_weights,
                                               int* recv_src_metadata,
                                               const int& num_tokens,
                                               const int& num_max_tokens_per_rank,
                                               const int& meta_token_stride,
                                               const int& logical_hidden,
                                               const int& num_hidden_bytes,
                                               const int& num_sf_packs,
                                               const int& sf_token_stride,
                                               const int& sf_hidden_stride,
                                               const int& num_experts,
                                               const int& num_topk,
                                               const int& expert_alignment,
                                               const bool& do_zero_padding,
                                               const bool& write_host_counts,
                                               const comm::SymmHandle& handle,
                                               void* buffer,
                                               void* workspace,
                                               void* mapped_host_workspace,
                                               const int& rank_idx,
                                               const int& num_ranks,
                                               const int& num_sms,
                                               const int& num_warps,
                                               const int64_t& num_timeout_cycles,
                                               const c10::xpu::XPUStream& stream) {
    EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= layout::EPSignals::kDirectLLExpMaxTokens and
                   "Expanded DW-LL dispatch supports num_max_tokens_per_rank in [1, 8192]");
    EP_HOST_ASSERT(num_tokens >= 0 and num_tokens <= num_max_tokens_per_rank);
    EP_HOST_ASSERT(num_sms > 0 and num_warps > 0 and num_warps <= runtime::kNumMaxWarpsPerWorkGroup);
    EP_HOST_ASSERT(expert_alignment > 0);
    const bool use_sf = num_sf_packs > 0;
    const bool valid_bf16 = not use_sf and num_hidden_bytes == logical_hidden * 2;
    const bool valid_fp8 = use_sf and num_hidden_bytes == logical_hidden;
    const bool valid_mxfp4 = use_sf and logical_hidden % 2 == 0 and num_hidden_bytes == logical_hidden / 2;
    EP_HOST_ASSERT((valid_bf16 or valid_fp8 or valid_mxfp4) and
                   "Expanded DW-LL dispatch data must be BF16, FP8 E4M3 with scales, or packed MXFP4 with scales");
    EP_HOST_ASSERT(
        (not use_sf or (logical_hidden % config::kNumSFChannels == 0 and num_sf_packs == logical_hidden / config::kNumSFChannels)) and
        "Quantized expanded DW-LL dispatch takes one SF pack per `config::kNumSFChannels` channels");

    const int num_threads = num_warps * 32;

    struct DirectLLExpandedKernelKey {
        const void* runtime_ptr;
        int num_sms;
        int num_warps;
        int num_ranks;
        int num_hidden_bytes;
        int num_sf_packs;
        int num_max_tokens_per_rank;
        int num_experts;
        int num_topk;
        int expert_alignment;
        bool do_zero_padding;
        bool write_host_counts;
        int64_t num_timeout_cycles;

        bool operator==(const DirectLLExpandedKernelKey& o) const = default;
    };
    thread_local std::vector<std::pair<DirectLLExpandedKernelKey, std::shared_ptr<deep_jit::XPU::Kernel>>> kernel_cache;

    const DirectLLExpandedKernelKey key{
        jit.operator->(),
        num_sms,
        num_warps,
        num_ranks,
        num_hidden_bytes,
        num_sf_packs,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        expert_alignment,
        do_zero_padding,
        write_host_counts,
        num_timeout_cycles,
    };

    std::shared_ptr<deep_jit::XPU::Kernel> kernel;
    for (const auto& [k, v] : kernel_cache) {
        if (k == key) {
            kernel = v;
            break;
        }
    }
    if (not kernel) {
        kernel = jit->compile("direct_ll_dispatch_expanded",
                              std::format(R"(
#define EP_DIRECT_LL_DISPATCH_EXPANDED_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/direct_ll_dispatch_expanded.hpp>
)",
                                          num_sms,
                                          num_warps,
                                          num_ranks,
                                          num_hidden_bytes,
                                          num_sf_packs,
                                          num_max_tokens_per_rank,
                                          num_experts,
                                          num_topk,
                                          expert_alignment,
                                          do_zero_padding ? "true" : "false",
                                          write_host_counts ? "true" : "false",
                                          num_timeout_cycles));
        if (kernel != nullptr)
            kernel_cache.emplace_back(key, kernel);
    }

    // Fused single-kernel DW-LL Expanded Dispatch (Phases 1-4 + optional zero padding)
    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_sms)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_threads)),
                    .num_dims = 1,
                    .cooperative = false,
                },
                x,
                static_cast<sf_pack_t*>(sf),
                topk_idx,
                topk_weights,
                cumulative_local_expert_recv_stats,
                psum_num_recv_tokens_per_scaleup_rank,
                psum_num_recv_tokens_per_expert,
                num_unaligned_recv_tokens_per_expert,
                recv_x,
                static_cast<sf_pack_t*>(recv_sf),
                recv_topk_weights,
                recv_src_metadata,
                num_tokens,
                meta_token_stride,
                sf_token_stride,
                sf_hidden_stride,
                handle,
                buffer,
                workspace,
                mapped_host_workspace,
                rank_idx);
}

static void launch_direct_ll_combine_expanded(const void* x,
                                              const float* topk_weights,
                                              const int* src_metadata,
                                              const int* psum_num_recv_tokens_per_scaleup_rank,
                                              const topk_idx_t* topk_idx,
                                              const void* bias_0,
                                              const void* bias_1,
                                              void* combined_x,
                                              float* combined_topk_weights,
                                              const int& num_tokens,
                                              const int& num_max_tokens_per_rank,
                                              const int& meta_token_stride,
                                              const int& hidden,
                                              const int& num_experts,
                                              const int& num_topk,
                                              const bool& has_topk_weights,
                                              const bool& apply_weights,
                                              const comm::SymmHandle& handle,
                                              void* combine_buffer,
                                              void* workspace,
                                              const int& rank_idx,
                                              const int& num_ranks,
                                              const int& num_sms,
                                              const int& num_warps,
                                              const int64_t& num_timeout_cycles,
                                              const c10::xpu::XPUStream& stream) {
    EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= layout::EPSignals::kDirectLLExpMaxTokens and
                   "Expanded DW-LL combine supports num_max_tokens_per_rank in [1, 1024]");
    EP_HOST_ASSERT(num_tokens >= 0 and num_tokens <= num_max_tokens_per_rank);
    EP_HOST_ASSERT(num_sms > 0 and num_warps > 0 and num_warps <= runtime::kNumMaxWarpsPerWorkGroup);
    EP_HOST_ASSERT((hidden * static_cast<int>(sizeof(uint16_t))) % static_cast<int>(sizeof(int4_t)) == 0);
    EP_HOST_ASSERT(not apply_weights or has_topk_weights);

    const int num_threads = num_warps * 32;

    struct DirectLLCombineExpandedKernelKey {
        const void* runtime_ptr;
        int num_sms;
        int num_warps;
        int num_ranks;
        int hidden;
        int num_max_tokens_per_rank;
        int num_experts;
        int num_topk;
        bool has_topk_weights;
        bool apply_weights;
        int64_t num_timeout_cycles;

        bool operator==(const DirectLLCombineExpandedKernelKey& o) const = default;
    };
    thread_local std::vector<std::pair<DirectLLCombineExpandedKernelKey, std::shared_ptr<deep_jit::XPU::Kernel>>> kernel_cache;

    const DirectLLCombineExpandedKernelKey key{
        jit.operator->(),
        num_sms,
        num_warps,
        num_ranks,
        hidden,
        num_max_tokens_per_rank,
        num_experts,
        num_topk,
        has_topk_weights,
        apply_weights,
        num_timeout_cycles,
    };

    std::shared_ptr<deep_jit::XPU::Kernel> kernel;
    for (const auto& [k, v] : kernel_cache) {
        if (k == key) {
            kernel = v;
            break;
        }
    }
    if (not kernel) {
        kernel = jit->compile("direct_ll_combine_expanded",
                              std::format(R"(
#define EP_DIRECT_LL_COMBINE_EXPANDED_TEMPLATE_ARGS {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
#include <ep_v2/device/entries/ep/direct_ll_combine_expanded.hpp>
)",
                                          num_sms,
                                          num_warps,
                                          num_ranks,
                                          hidden,
                                          num_max_tokens_per_rank,
                                          num_experts,
                                          num_topk,
                                          has_topk_weights ? "true" : "false",
                                          apply_weights ? "true" : "false",
                                          num_timeout_cycles));
        if (kernel != nullptr)
            kernel_cache.emplace_back(key, kernel);
    }

    jit->launch(kernel,
                {
                    .stream = &stream.queue(),
                    .grid_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_sms)),
                    .block_dim = deep_jit::xpu::Dim3(static_cast<uint32_t>(num_threads)),
                    .num_dims = 1,
                    .cooperative = false,
                },
                x,
                topk_weights,
                src_metadata,
                psum_num_recv_tokens_per_scaleup_rank,
                topk_idx,
                bias_0,
                bias_1,
                combined_x,
                combined_topk_weights,
                num_tokens,
                meta_token_stride,
                handle,
                combine_buffer,
                workspace,
                rank_idx);
}

}  // namespace deep_symm::ep_v2::ep
