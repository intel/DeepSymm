#pragma once

#if not defined(__SYCL_DEVICE_ONLY__)
#include <c10/xpu/XPUFunctions.h>
#endif
#include <sycl/sycl.hpp>

#include <ep_v2/common/exception.hpp>

// Per-platform tuning policy of EP v2, the one place for every performance choice:
//   - cache controls of the inline vISA loads / stores (`visa.hpp`)
//   - warps (32-wide sub-groups) per work-group of the dispatch / combine kernels and their epilogues
//
// Selection:
//   - JIT-compiled device code receives `-DEP_V2_PLATFORM=EP_V2_PLATFORM_BMG|EP_V2_PLATFORM_CRI` from `runtime/jit.hpp`
//     based on the active XPU device architecture at runtime.
//   - Host code queries the active XPU device architecture at runtime (`is_cri_device()`), so a single build can target
//     multiple platforms (e.g. `XPU_AOT_TARGETS=cri,bmg`).
// Users never set the individual values. Developer sweeps only: define `EP_V2_TUNING_OVERRIDE` and any of
// `EP_V2_LD_RECV_CC`, `EP_V2_ST_WB_CC`, `EP_V2_ST_COMBINE_CC`, `EP_V2_DISPATCH_COPY_WARPS`,
// `EP_V2_DISPATCH_EPILOGUE_WARPS`, `EP_V2_COMBINE_WARPS`, `EP_V2_COMBINE_EPILOGUE_WARPS` with -D in a local edit of the
// `deep_ep_v2_cpp` compile args (setup.py), e.g.
//   -DEP_V2_TUNING_OVERRIDE -DEP_V2_ST_WB_CC='"uc.uc"' -DEP_V2_COMBINE_WARPS=16
// Without `EP_V2_TUNING_OVERRIDE`, a -D of a policy value is an error, so a build never mixes values silently.
//
// Cache control strings are `L1.L3` (BMG) or `L1.L2.L3` (CRI; IGC appends `.uc` to two-level strings). Illegal
// combinations crash IGC (CRI: `ri.ri` expands to the illegal `ri.ri.uc`).

#define EP_V2_PLATFORM_BMG 1
#define EP_V2_PLATFORM_CRI 2

#ifndef EP_V2_PLATFORM
#define EP_V2_PLATFORM EP_V2_PLATFORM_BMG
#endif
#if EP_V2_PLATFORM != EP_V2_PLATFORM_BMG and EP_V2_PLATFORM != EP_V2_PLATFORM_CRI
#error "Unknown EP_V2_PLATFORM (expected EP_V2_PLATFORM_BMG or EP_V2_PLATFORM_CRI)"
#endif

// Former knob names: fail loudly instead of being ignored
#if defined(EP_V2_CRI) or defined(EP_COMBINE_NUM_WARPS) or defined(EP_COMBINE_EPILOGUE_NUM_WARPS) or \
    defined(EP_DISPATCH_NUM_DISPATCH_WARPS) or defined(EP_DISPATCH_EPILOGUE_NUM_WARPS)
#error "EP v2 tuning knobs moved to runtime/device.hpp: use EP_V2_PLATFORM / EP_V2_TUNING_OVERRIDE + EP_V2_* values"
#endif

#if not defined(EP_V2_TUNING_OVERRIDE) and                                                                                         \
    (defined(EP_V2_LD_RECV_CC) or defined(EP_V2_ST_WB_CC) or defined(EP_V2_ST_COMBINE_CC) or defined(EP_V2_DISPATCH_COPY_WARPS) or \
     defined(EP_V2_DISPATCH_EPILOGUE_WARPS) or defined(EP_V2_COMBINE_WARPS) or defined(EP_V2_COMBINE_EPILOGUE_WARPS))
#error "EP v2 policy values come from EP_V2_PLATFORM; define EP_V2_TUNING_OVERRIDE to override them for sweeps"
#endif

// CRI (Xe3P, 32 Xe cores, PCIe Gen5 x16 peers)
//   - ld_recv `ca.uc`: L1 cached, L2 bypassed, the fastest legal load of data just written by peers (epilogues
//     4-9% faster than `ca.ca`, 1.2-1.6x on a cold local read); `ri.*` crashes IGC
//   - stores `wb.wb`: only the L1 level matters; L1-cached stores reach the link rate with few writers, uncached
//     (`uc` / `wt`) stores cap at ~35 GB/s per GPU
//   - dispatch 8 copy warps per Xe core, combine 4 warps per Xe core (8 for 2 ranks): best of 8 / 16 / 28 copy and
//     4 / 8 / 16 combine warps over 2 / 4 / 8 ranks, 1-8192 tokens, BF16 / FP8 (2-50% faster than 28 copy warps
//     below 1024 tokens, equal at the link rate above); fewer writing warps avoid the multi-writer PCIe slowdown
#define EP_V2_CRI_LD_RECV_CC "ca.uc"
#define EP_V2_CRI_ST_WB_CC "wb.wb"
#define EP_V2_CRI_ST_COMBINE_CC "wb.wb"
// Epilogue local HBM output stores (CRI 3-level L1.L2.L3; IGC appends `.uc` to 2-level strings):
//   - Zone 2 (active writes <= 32 MiB L2): `uc.wb` bypasses L1 and absorbs writes in L2 (+0.5-8% vs plain)
//   - Zone 3 (active writes > 32 MiB L2): `uc.uc` bypasses L1+L2 to avoid RFO & L2 set-aliasing (+5-22% on large expand)
#define EP_V2_CRI_ST_EPILOGUE_CACHED_CC "uc.wb"
#define EP_V2_CRI_ST_EPILOGUE_BYPASS_CC "uc.uc"
#define EP_V2_CRI_DISPATCH_COPY_WARPS 8
#define EP_V2_CRI_DISPATCH_EPILOGUE_WARPS 32
#define EP_V2_CRI_COMBINE_WARPS 0
#define EP_V2_CRI_COMBINE_EPILOGUE_WARPS 32

// BMG (Xe2, PCIe Gen5 x16 peers)
//   - ld_recv `ri.ri`: read-invalidate leaves no stale lines for the next round (sweep: ri.* / uc.ca / ca.ca / df.df
//     > st.uc / ca.uc > uc.uc; epilogue 230-240 vs 193-198 GB/s with uc.uc)
//   - stores `wb.wb`: best of all legal store controls for peer token copies (4 / 8 ranks 46.8 / 32.6 vs uc 31.5 / 25)
//   - combine 32 warps per Xe core (4 / 8 ranks ~50 / ~33 GB/s, the link rate)
#define EP_V2_BMG_LD_RECV_CC "ri.ri"
#define EP_V2_BMG_ST_WB_CC "wb.wb"
#define EP_V2_BMG_ST_COMBINE_CC "wb.wb"
#define EP_V2_BMG_ST_EPILOGUE_CACHED_CC "df.df"
#define EP_V2_BMG_ST_EPILOGUE_BYPASS_CC "uc.uc"
#define EP_V2_BMG_DISPATCH_COPY_WARPS 0
#define EP_V2_BMG_DISPATCH_EPILOGUE_WARPS 32
#define EP_V2_BMG_COMBINE_WARPS 32
#define EP_V2_BMG_COMBINE_EPILOGUE_WARPS 32

#if EP_V2_PLATFORM == EP_V2_PLATFORM_CRI
#define EP_V2_POLICY_LD_RECV_CC EP_V2_CRI_LD_RECV_CC
#define EP_V2_POLICY_ST_WB_CC EP_V2_CRI_ST_WB_CC
#define EP_V2_POLICY_ST_COMBINE_CC EP_V2_CRI_ST_COMBINE_CC
#define EP_V2_POLICY_ST_EPILOGUE_CACHED_CC EP_V2_CRI_ST_EPILOGUE_CACHED_CC
#define EP_V2_POLICY_ST_EPILOGUE_BYPASS_CC EP_V2_CRI_ST_EPILOGUE_BYPASS_CC
#define EP_V2_POLICY_DISPATCH_COPY_WARPS EP_V2_CRI_DISPATCH_COPY_WARPS
#define EP_V2_POLICY_DISPATCH_EPILOGUE_WARPS EP_V2_CRI_DISPATCH_EPILOGUE_WARPS
#define EP_V2_POLICY_COMBINE_WARPS EP_V2_CRI_COMBINE_WARPS
#define EP_V2_POLICY_COMBINE_EPILOGUE_WARPS EP_V2_CRI_COMBINE_EPILOGUE_WARPS
#else
#define EP_V2_POLICY_LD_RECV_CC EP_V2_BMG_LD_RECV_CC
#define EP_V2_POLICY_ST_WB_CC EP_V2_BMG_ST_WB_CC
#define EP_V2_POLICY_ST_COMBINE_CC EP_V2_BMG_ST_COMBINE_CC
#define EP_V2_POLICY_ST_EPILOGUE_CACHED_CC EP_V2_BMG_ST_EPILOGUE_CACHED_CC
#define EP_V2_POLICY_ST_EPILOGUE_BYPASS_CC EP_V2_BMG_ST_EPILOGUE_BYPASS_CC
#define EP_V2_POLICY_DISPATCH_COPY_WARPS EP_V2_BMG_DISPATCH_COPY_WARPS
#define EP_V2_POLICY_DISPATCH_EPILOGUE_WARPS EP_V2_BMG_DISPATCH_EPILOGUE_WARPS
#define EP_V2_POLICY_COMBINE_WARPS EP_V2_BMG_COMBINE_WARPS
#define EP_V2_POLICY_COMBINE_EPILOGUE_WARPS EP_V2_BMG_COMBINE_EPILOGUE_WARPS
#endif

// Cache controls stay macros: they are spliced into the inline vISA string literals
// - `ld_recv`: epilogue loads of the local receive buffer (written by peers)
// - `st_wb`: dispatch stores into peers' buffers
// - `st_combine`: push-mode combine stores into peers' buffers
#ifndef EP_V2_LD_RECV_CC
#define EP_V2_LD_RECV_CC EP_V2_POLICY_LD_RECV_CC
#endif
#ifndef EP_V2_ST_WB_CC
#define EP_V2_ST_WB_CC EP_V2_POLICY_ST_WB_CC
#endif
#ifndef EP_V2_ST_COMBINE_CC
#define EP_V2_ST_COMBINE_CC EP_V2_POLICY_ST_COMBINE_CC
#endif
#ifndef EP_V2_ST_EPILOGUE_CACHED_CC
#define EP_V2_ST_EPILOGUE_CACHED_CC EP_V2_POLICY_ST_EPILOGUE_CACHED_CC
#endif
#ifndef EP_V2_ST_EPILOGUE_BYPASS_CC
#define EP_V2_ST_EPILOGUE_BYPASS_CC EP_V2_POLICY_ST_EPILOGUE_BYPASS_CC
#endif
#ifndef EP_V2_DISPATCH_COPY_WARPS
#define EP_V2_DISPATCH_COPY_WARPS EP_V2_POLICY_DISPATCH_COPY_WARPS
#endif
#ifndef EP_V2_DISPATCH_EPILOGUE_WARPS
#define EP_V2_DISPATCH_EPILOGUE_WARPS EP_V2_POLICY_DISPATCH_EPILOGUE_WARPS
#endif
#ifndef EP_V2_COMBINE_WARPS
#define EP_V2_COMBINE_WARPS EP_V2_POLICY_COMBINE_WARPS
#endif
#ifndef EP_V2_COMBINE_EPILOGUE_WARPS
#define EP_V2_COMBINE_EPILOGUE_WARPS EP_V2_POLICY_COMBINE_EPILOGUE_WARPS
#endif

namespace deep_symm::ep_v2::runtime {

// Number of Xe cores of the current device (cached per device index to avoid per-launch SYCL queries)
static int get_num_xe_cores() {
#ifdef __SYCL_DEVICE_ONLY__
    EP_DEVICE_ASSERT(false and "get_num_xe_cores is host-only");
    return 0;
#else
    static int cached[64] = {};
    const int dev_idx = static_cast<int>(c10::xpu::current_device());
    if (dev_idx >= 0 and dev_idx < 64 and cached[dev_idx] > 0)
        return cached[dev_idx];
    const auto& device = c10::xpu::get_raw_device(dev_idx);
    EP_HOST_ASSERT(device.has(sycl::aspect::ext_intel_gpu_slices) and device.has(sycl::aspect::ext_intel_gpu_subslices_per_slice));
    const int num_cores = static_cast<int>(device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                                           device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
    if (dev_idx >= 0 and dev_idx < 64)
        cached[dev_idx] = num_cores;
    return num_cores;
#endif
}

// Check whether two XPU devices (by PyTorch XPU device index) support direct Level Zero P2P access.
static bool can_access_peer(const int& src_device_idx, const int& dst_device_idx) {
#ifdef __SYCL_DEVICE_ONLY__
    EP_DEVICE_ASSERT(false and "can_access_peer is host-only");
    return false;
#else
    if (src_device_idx == dst_device_idx)
        return true;
    const auto& src_dev = c10::xpu::get_raw_device(src_device_idx);
    const auto& dst_dev = c10::xpu::get_raw_device(dst_device_idx);
    const auto ze_src = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(src_dev);
    const auto ze_dst = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dst_dev);
    ze_bool_t can_access = 0;
    const ze_result_t res = zeDeviceCanAccessPeer(ze_src, ze_dst, &can_access);
    if (res != ZE_RESULT_SUCCESS)
        return false;
    return can_access != 0;
#endif
}

// Runtime architecture detection (works across both older oneAPI headers lacking the `intel_gpu_cri` enumerator and
// newer toolchains defining it, since the underlying architecture ID `0x00000008c2c00000` is ABI-stable in SYCL)
template <typename ArchT = sycl::ext::oneapi::experimental::architecture>
inline bool is_cri_arch(ArchT arch) {
    if constexpr (requires { ArchT::intel_gpu_cri; }) {
        return arch == ArchT::intel_gpu_cri;
    } else {
        constexpr uint64_t kIntelGpuCriArchId = 0x00000008c2c00000ULL;
        return static_cast<uint64_t>(arch) == kIntelGpuCriArchId;
    }
}

inline bool is_bmg_arch(sycl::ext::oneapi::experimental::architecture arch) {
    namespace syclex = sycl::ext::oneapi::experimental;
    return arch == syclex::architecture::intel_gpu_bmg_g21 or arch == syclex::architecture::intel_gpu_bmg_g31;
}

static bool is_cri_device() {
#ifdef __SYCL_DEVICE_ONLY__
    return EP_V2_PLATFORM == EP_V2_PLATFORM_CRI;
#else
    static int cached[64] = {};
    const int dev_idx = static_cast<int>(c10::xpu::current_device());
    if (dev_idx >= 0 and dev_idx < 64 and cached[dev_idx] != 0)
        return cached[dev_idx] == EP_V2_PLATFORM_CRI;
    namespace syclex = sycl::ext::oneapi::experimental;
    const auto& device = c10::xpu::get_raw_device(dev_idx);
    const bool is_cri = is_cri_arch(device.get_info<syclex::info::device::architecture>());
    if (dev_idx >= 0 and dev_idx < 64)
        cached[dev_idx] = is_cri ? EP_V2_PLATFORM_CRI : EP_V2_PLATFORM_BMG;
    return is_cri;
#endif
}

// A work-group is at most 1024 work-items = 32 warps of 32 lanes on both platforms
constexpr int kNumMaxWarpsPerWorkGroup = 32;

// Dispatch: data-copy warps next to the notify warps of a work-group; 0 fills the work-group
// (32 - 4 notify warps = 28, flat 45-48 GB/s on 4 CRI ranks for 8..224 copy warps per GPU)
inline int get_num_dispatch_copy_warps(const int& num_notify_warps) {
#ifdef EP_V2_TUNING_OVERRIDE
    const int policy_warps = EP_V2_DISPATCH_COPY_WARPS;
#else
    const int policy_warps = is_cri_device() ? EP_V2_CRI_DISPATCH_COPY_WARPS : EP_V2_BMG_DISPATCH_COPY_WARPS;
#endif
    return policy_warps > 0 ? policy_warps : kNumMaxWarpsPerWorkGroup - num_notify_warps;
}
// Dispatch copy epilogue (local reads of the receive buffer): many warps hide the load latency
constexpr int kNumDispatchEpilogueWarps = EP_V2_DISPATCH_EPILOGUE_WARPS;
// Combine kernel (peer writes); 0: 4 warps per Xe core, 8 for 2 ranks (fewer peers, each warp writes more)
inline int get_num_combine_warps(const int& num_ranks) {
#ifdef EP_V2_TUNING_OVERRIDE
    const int policy_warps = EP_V2_COMBINE_WARPS;
#else
    const int policy_warps = is_cri_device() ? EP_V2_CRI_COMBINE_WARPS : EP_V2_BMG_COMBINE_WARPS;
#endif
    return policy_warps > 0 ? policy_warps : (num_ranks <= 2 ? 8 : 4);
}
// Combine reduce epilogue (local reads)
constexpr int kNumCombineEpilogueWarps = EP_V2_COMBINE_EPILOGUE_WARPS;

static_assert(EP_V2_CRI_DISPATCH_COPY_WARPS >= 0 and EP_V2_CRI_DISPATCH_COPY_WARPS <= kNumMaxWarpsPerWorkGroup);
static_assert(EP_V2_BMG_DISPATCH_COPY_WARPS >= 0 and EP_V2_BMG_DISPATCH_COPY_WARPS <= kNumMaxWarpsPerWorkGroup);
static_assert(kNumDispatchEpilogueWarps > 0 and kNumDispatchEpilogueWarps <= kNumMaxWarpsPerWorkGroup);
static_assert(EP_V2_CRI_COMBINE_WARPS >= 0 and EP_V2_CRI_COMBINE_WARPS <= kNumMaxWarpsPerWorkGroup);
static_assert(EP_V2_BMG_COMBINE_WARPS >= 0 and EP_V2_BMG_COMBINE_WARPS <= kNumMaxWarpsPerWorkGroup);
static_assert(kNumCombineEpilogueWarps > 0 and kNumCombineEpilogueWarps <= kNumMaxWarpsPerWorkGroup);

}  // namespace deep_symm::ep_v2::runtime
