#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/direct_ll_dispatch_expanded.hpp>

#ifndef EP_DIRECT_LL_DISPATCH_EXPANDED_TEMPLATE_ARGS
#error "EP_DIRECT_LL_DISPATCH_EXPANDED_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void direct_ll_dispatch_expanded(
    void* x,
    deep_symm::ep_v2::sf_pack_t* sf,
    const deep_symm::ep_v2::topk_idx_t* topk_idx,
    const float* topk_weights,
    int* cumulative_local_expert_recv_stats,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    int* num_unaligned_recv_tokens_per_expert,
    void* recv_x,
    deep_symm::ep_v2::sf_pack_t* recv_sf,
    float* recv_topk_weights,
    int* recv_src_metadata,
    int num_tokens,
    int meta_token_stride,
    int sf_token_stride,
    int sf_hidden_stride,
    deep_symm::ep_v2::comm::SymmHandle handle,
    void* buffer,
    void* workspace,
    void* mapped_host_workspace,
    int rank_idx) {
    deep_symm::ep_v2::ep::direct_ll_dispatch_expanded_impl<EP_DIRECT_LL_DISPATCH_EXPANDED_TEMPLATE_ARGS>{
        x,
        sf,
        topk_idx,
        topk_weights,
        cumulative_local_expert_recv_stats,
        psum_num_recv_tokens_per_scaleup_rank,
        psum_num_recv_tokens_per_expert,
        num_unaligned_recv_tokens_per_expert,
        recv_x,
        recv_sf,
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
        rank_idx,
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
