#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include <ep_v2/device/impls/comm/barrier.hpp>

// Free-function kernel entry for the barrier kernel. The JIT source defines
// `EP_BARRIER_TEMPLATE_ARGS` with the concrete template arguments for
// `barrier_impl` before including this header.
//
// The barrier kernel synchronizes across the whole launch (`get_root_group`),
// so it must be launched cooperatively (`LaunchOptions::cooperative = true`).
#ifndef EP_BARRIER_TEMPLATE_ARGS
#error "EP_BARRIER_TEMPLATE_ARGS must be defined before including this header"
#endif

namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>)) void barrier(deep_symm::ep_v2::comm::SymmHandle handle,
                                                                                        void* signals,
                                                                                        int scaleout_rank_idx,
                                                                                        int scaleup_rank_idx) {
    deep_symm::ep_v2::comm::barrier_impl<EP_BARRIER_TEMPLATE_ARGS>{
        handle,
        signals,
        scaleout_rank_idx,
        scaleup_rank_idx,
    }(sycl::ext::oneapi::this_work_item::get_nd_item<1>());
}
