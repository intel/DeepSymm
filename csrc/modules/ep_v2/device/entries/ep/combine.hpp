#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/combine.hpp>

// Free-function kernel entry for the combine kernel. The JIT source defines
// `EP_COMBINE_TEMPLATE_ARGS` with the concrete template arguments for
// `combine_impl` before including this header.
//
// The combine kernel synchronizes across the whole launch (`get_root_group`),
// so it must be launched cooperatively (`LaunchOptions::cooperative = true`).
#ifndef EP_COMBINE_TEMPLATE_ARGS
#error "EP_COMBINE_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void combine(void* x,
                                                                                        float* topk_weights,
                                                                                        int* src_metadata,
                                                                                        int* psum_num_recv_tokens_per_scaleup_rank,
                                                                                        int* forward_metadata,
                                                                                        deep_symm::ep_v2::comm::SymmHandle handle,
                                                                                        void* buffer,
                                                                                        void* workspace,
                                                                                        int rank_idx,
                                                                                        int num_reduced_tokens,
                                                                                        syclex::work_group_memory<uint8_t[]> slm) {
    deep_symm::ep_v2::ep::combine_impl<EP_COMBINE_TEMPLATE_ARGS>{
        x,
        topk_weights,
        src_metadata,
        psum_num_recv_tokens_per_scaleup_rank,
        forward_metadata,
        handle,
        buffer,
        workspace,
        rank_idx,
        num_reduced_tokens,
        slm.get_multi_ptr().get(),
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
