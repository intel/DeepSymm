#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/direct_ll_combine_expanded.hpp>

#ifndef EP_DIRECT_LL_COMBINE_EXPANDED_TEMPLATE_ARGS
#error "EP_DIRECT_LL_COMBINE_EXPANDED_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void direct_ll_combine_expanded(
    const void* x,
    const float* topk_weights,
    const int* src_metadata,
    const int* psum_num_recv_tokens_per_scaleup_rank,
    const deep_symm::ep_v2::topk_idx_t* topk_idx,
    const void* bias_0,
    const void* bias_1,
    void* combined_x,
    float* combined_topk_weights,
    int num_tokens,
    int meta_token_stride,
    deep_symm::ep_v2::comm::SymmHandle handle,
    void* combine_buffer,
    void* workspace,
    int rank_idx) {
    deep_symm::ep_v2::ep::direct_ll_combine_expanded_impl<EP_DIRECT_LL_COMBINE_EXPANDED_TEMPLATE_ARGS>{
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
        rank_idx,
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
