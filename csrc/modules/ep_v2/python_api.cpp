#include <pybind11/pybind11.h>
#include <torch/python.h>

#include "buffers/base.hpp"
#include "buffers/ep.hpp"
#include "comm/api.hpp"
#include "common/exception.hpp"
#include "config/ep.hpp"
#include "device/common/atomic.hpp"
#include "device/common/compiled.hpp"
#include "device/common/math.hpp"
#include "device/common/named_barrier.hpp"
#include "device/common/visa.hpp"
#include "device/common/warp.hpp"
#include "kernels/ep/dispatch.hpp"
#include "runtime/device.hpp"
#include "runtime/jit.hpp"
#include "utils/event.hpp"
#include "utils/system.hpp"
#include "utils/tensor.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME deep_ep_v2_cpp
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepSymm EP v2: an efficient expert-parallel communication library for XPU";

    m.def("get_num_allocation_alignment", []() { return deep_symm::ep_v2::kNumAllocationAlignmentBytes; });
    m.def("get_num_rdma_alignment", []() { return deep_symm::ep_v2::kNumRDMAAlignmentBytes; });
    m.def("get_num_xe_cores", []() { return deep_symm::ep_v2::runtime::get_num_xe_cores(); });
    m.def("can_access_peer", [](const int& src_device_idx, const int& dst_device_idx) {
        return deep_symm::ep_v2::runtime::can_access_peer(src_device_idx, dst_device_idx);
    });
    m.attr("topk_idx_t") = pybind11::cast(c10::CppTypeToScalarType<deep_symm::ep_v2::topk_idx_t>::value);

    // Tuned Xe cores of the dispatch / combine kernel for a shape of config/ep.hpp; falls back by `(num_ranks, num_tokens)`
    // if the exact shape is not listed
    m.def(
        "get_tuned_num_sms",
        [](const int& num_ranks,
           const int& hidden,
           const int& num_experts,
           const int& num_topk,
           const int& num_tokens,
           const bool& is_combine,
           const bool& use_fp8) {
            namespace config = deep_symm::ep_v2::config;
            const auto kernel = is_combine ? config::Kernel::Combine : use_fp8 ? config::Kernel::DispatchFP8 : config::Kernel::DispatchBF16;
            const int config_idx = config::find_config(num_ranks, hidden, num_experts, num_topk);
            if (config_idx < 0)
                return config::get_fallback_num_sms(num_ranks, kernel, num_tokens);
            return config::get_tuned_num_sms(config_idx, kernel, num_tokens);
        });

    // Tuned Xe cores of the cross-NUMA forwarded dispatch / combine kernel, -1 if the shape is not listed
    m.def("get_forward_num_sms",
          [](const int& num_ranks,
             const int& hidden,
             const int& num_experts,
             const int& num_topk,
             const int& num_tokens,
             const bool& is_combine) {
              namespace config = deep_symm::ep_v2::config;
              const int config_idx = config::find_forward_config(num_ranks, hidden, num_experts, num_topk);
              return config_idx < 0 ? -1 : config::get_forward_launch_config(config_idx, is_combine, num_tokens).num_sms;
          });

    // Active tuning policy of the current XPU device (runtime/device.hpp)
    m.def("get_platform_policy", []() {
        namespace runtime = deep_symm::ep_v2::runtime;
        const bool is_cri = runtime::is_cri_device();
        pybind11::dict policy;
        policy["platform"] = is_cri ? "cri" : "bmg";
#ifdef EP_V2_TUNING_OVERRIDE
        policy["ld_recv_cc"] = EP_V2_LD_RECV_CC;
        policy["st_wb_cc"] = EP_V2_ST_WB_CC;
        policy["st_combine_cc"] = EP_V2_ST_COMBINE_CC;
        policy["overridden"] = true;
#else
        policy["ld_recv_cc"] = is_cri ? EP_V2_CRI_LD_RECV_CC : EP_V2_BMG_LD_RECV_CC;
        policy["st_wb_cc"] = is_cri ? EP_V2_CRI_ST_WB_CC : EP_V2_BMG_ST_WB_CC;
        policy["st_combine_cc"] = is_cri ? EP_V2_CRI_ST_COMBINE_CC : EP_V2_BMG_ST_COMBINE_CC;
        policy["overridden"] = false;
#endif
        policy["dispatch_copy_warps"] = runtime::get_num_dispatch_copy_warps(deep_symm::ep_v2::ep::kNumNotifyWarps);
        policy["dispatch_notify_warps"] = deep_symm::ep_v2::ep::kNumNotifyWarps;
        policy["dispatch_epilogue_warps"] = runtime::kNumDispatchEpilogueWarps;
        pybind11::dict combine_warps;
        for (const int num_ranks : {2, 4, 8})
            combine_warps[pybind11::int_(num_ranks)] = runtime::get_num_combine_warps(num_ranks);
        policy["combine_warps"] = combine_warps;
        policy["combine_epilogue_warps"] = runtime::kNumCombineEpilogueWarps;
        return policy;
    });

    // Runtime JIT (DeepJIT) registration: `init_jit` and `get_jit`
    deep_symm::ep_v2::register_apis(m);

    // Event API
    deep_symm::ep_v2::register_event_apis(m);

    // Common communication APIs
    deep_symm::ep_v2::comm::register_apis(m);

    // Common buffer interface
    deep_symm::ep_v2::base::register_apis(m);

    // Register EP buffer APIs
    deep_symm::ep_v2::ep::register_apis(m);
}
