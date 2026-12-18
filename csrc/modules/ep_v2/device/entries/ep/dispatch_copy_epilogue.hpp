#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/dispatch_copy_epilogue.hpp>

// Free-function kernel entry for the dispatch copy epilogue. The JIT source
// defines `EP_DISPATCH_COPY_EPILOGUE_TEMPLATE_ARGS` with the concrete template
// arguments for `dispatch_copy_epilogue_impl` before including this header.
//
// The epilogue does not synchronize across the launch, so it is launched
// non-cooperatively and uses no dynamic shared local memory.
#ifndef EP_DISPATCH_COPY_EPILOGUE_TEMPLATE_ARGS
#error "EP_DISPATCH_COPY_EPILOGUE_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void dispatch_copy_epilogue(
    void* buffer,
    void* workspace,
    int* psum_num_recv_tokens_per_scaleup_rank,
    int* psum_num_recv_tokens_per_expert,
    void* recv_x,
    deep_symm::ep_v2::sf_pack_t* recv_sf,
    deep_symm::ep_v2::topk_idx_t* recv_topk_idx,
    float* recv_topk_weights,
    int* recv_src_metadata,
    int* channel_linked_list,
    int* num_unaligned_recv_tokens_per_expert,
    int num_recv_tokens,
    int scaleout_rank_idx,
    int scaleup_rank_idx,
    void* src_x,
    deep_symm::ep_v2::sf_pack_t* src_sf,
    deep_symm::ep_v2::topk_idx_t* src_topk_idx,
    float* src_topk_weights,
    int sf_token_stride,
    int sf_hidden_stride) {
    deep_symm::ep_v2::ep::dispatch_copy_epilogue_impl<EP_DISPATCH_COPY_EPILOGUE_TEMPLATE_ARGS>{
        buffer,
        workspace,
        psum_num_recv_tokens_per_scaleup_rank,
        psum_num_recv_tokens_per_expert,
        recv_x,
        recv_sf,
        recv_topk_idx,
        recv_topk_weights,
        recv_src_metadata,
        channel_linked_list,
        num_unaligned_recv_tokens_per_expert,
        num_recv_tokens,
        scaleout_rank_idx,
        scaleup_rank_idx,
        src_x,
        src_sf,
        src_topk_idx,
        src_topk_weights,
        sf_token_stride,
        sf_hidden_stride,
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
