#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/ep/combine_reduce_epilogue.hpp>

// Free-function kernel entry for the combine reduce epilogue. The JIT source
// defines `EP_COMBINE_REDUCE_EPILOGUE_TEMPLATE_ARGS` with the concrete template
// arguments for `combine_reduce_epilogue_impl` before including this header.
//
// The epilogue does not synchronize across the launch, so it is launched
// non-cooperatively and uses no dynamic shared local memory.
#ifndef EP_COMBINE_REDUCE_EPILOGUE_TEMPLATE_ARGS
#error "EP_COMBINE_REDUCE_EPILOGUE_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void combine_reduce_epilogue(
    void* combined_x,
    float* combined_topk_weights,
    deep_symm::ep_v2::topk_idx_t* combined_topk_idx,
    void* recv_buffer,
    void* bias_0,
    void* bias_1,
    int num_combined_tokens,
    int scaleout_rank_idx,
    int scaleup_rank_idx) {
    deep_symm::ep_v2::ep::combine_reduce_epilogue_impl<EP_COMBINE_REDUCE_EPILOGUE_TEMPLATE_ARGS>{
        combined_x,
        combined_topk_weights,
        combined_topk_idx,
        recv_buffer,
        bias_0,
        bias_1,
        num_combined_tokens,
        scaleout_rank_idx,
        scaleup_rank_idx,
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
