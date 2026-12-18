#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/dispatch.hpp>

// Free-function kernel entry for the dispatch kernel, used by the DeepJIT XPU
// runtime. The JIT source defines `EP_DISPATCH_TEMPLATE_ARGS` with the concrete
// template arguments for `dispatch_impl` before including this header, so each
// compiled module contains exactly one specialized kernel (mirroring DeepEP's
// `__instantiate_kernel` pattern on CUDA).
//
// The dispatch kernel synchronizes across the whole launch (`get_root_group`),
// so it must be launched cooperatively (`LaunchOptions::cooperative = true`),
// and its notify shared memory is bound as the trailing dynamic SLM argument.
#ifndef EP_DISPATCH_TEMPLATE_ARGS
#error "EP_DISPATCH_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void dispatch(void* x,
                                                                                         deep_symm::ep_v2::sf_pack_t* sf,
                                                                                         deep_symm::ep_v2::topk_idx_t* topk_idx,
                                                                                         float* topk_weights,
                                                                                         int* cumulative_local_expert_recv_stats,
                                                                                         int* psum_num_recv_tokens_per_scaleup_rank,
                                                                                         int* psum_num_recv_tokens_per_expert,
                                                                                         int* num_unaligned_recv_tokens_per_expert,
                                                                                         int* dst_buffer_slot_idx,
                                                                                         int* forward_metadata,
                                                                                         int num_tokens,
                                                                                         int max_peer_tokens,
                                                                                         int sf_token_stride,
                                                                                         int sf_hidden_stride,
                                                                                         deep_symm::ep_v2::comm::SymmHandle handle,
                                                                                         void* buffer,
                                                                                         void* workspace,
                                                                                         void* mapped_host_workspace,
                                                                                         int rank_idx,
                                                                                         syclex::work_group_memory<uint8_t[]> slm) {
    deep_symm::ep_v2::ep::dispatch_impl<EP_DISPATCH_TEMPLATE_ARGS>{
        x,
        sf,
        topk_idx,
        topk_weights,
        cumulative_local_expert_recv_stats,
        psum_num_recv_tokens_per_scaleup_rank,
        psum_num_recv_tokens_per_expert,
        num_unaligned_recv_tokens_per_expert,
        dst_buffer_slot_idx,
        forward_metadata,
        num_tokens,
        max_peer_tokens,
        sf_token_stride,
        sf_hidden_stride,
        handle,
        buffer,
        workspace,
        mapped_host_workspace,
        rank_idx,
        reinterpret_cast<int*>(slm.get_multi_ptr().get()),
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
