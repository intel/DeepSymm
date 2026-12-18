#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/ext/oneapi/experimental/root_group.hpp>
#include <sycl/ext/oneapi/free_function_queries.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/runtime/device.hpp>

#if defined(__SYCL_DEVICE_ONLY__) and not defined(__SPIR__)
#error "ep_v2 vISA helpers require an Intel GPU (SPIR-V) device target"
#endif

// Cache controls `EP_V2_LD_RECV_CC`, `EP_V2_ST_WB_CC`, `EP_V2_ST_COMBINE_CC`: see runtime/device.hpp

// inline vISA assumes 32-wide sub-groups.
namespace deep_symm::ep_v2::visa {

inline void fence_acq_rel_sys() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

// Bypasses L1/L3 so peer writes landing in local memory over PCIe are observed
inline int ld_acquire_sys(const int* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    int value;
    asm volatile("lsc_load.ugm.uc.uc (M1, 32) %0:d32 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
    return value;
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

// Replaces `red_add_rel_sys`, as PCIe peers have no P2P atomics
inline void st_release_sys(int* ptr, const int& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
    asm volatile("lsc_store.ugm.uc.uc (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_release_sys() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

// do not evict the cache, only for system-level fence (system-level fence without cache eviction)
inline void fence_release_none_sys() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.none.sysrel" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_acquire_sys() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_release_gpu() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.evict.gpu" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_release_none_gpu() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.none.gpu" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_acquire_gpu() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.invalidate.gpu" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void fence_acquire_tg() {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.invalidate.group" ::: "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int ld_volatile(const int* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    int value;
    asm volatile("lsc_load.ugm.uc.uc (M1, 32) %0:d32 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    return value;
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int64_t ld_volatile(const int64_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    int64_t value;
    asm volatile("lsc_load.ugm.uc.uc (M1, 32) %0:d64 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    return value;
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int4_t ld_volatile(const int4_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    vec4_t value;
    asm volatile("lsc_load.ugm.uc.uc (M1, 32) %0:d32x4 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    return {value.x, value.y, value.z, value.w};
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int ld_recv(const int* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    int value;
    asm volatile("lsc_load.ugm." EP_V2_LD_RECV_CC " (M1, 32) %0:d32 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    return value;
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int4_t ld_recv(const int4_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    vec4_t value;
    asm volatile("lsc_load.ugm." EP_V2_LD_RECV_CC " (M1, 32) %0:d32x4 flat[%1]:a64" : "=rw"(value) : "rw"(ptr) : "memory");
    return {value.x, value.y, value.z, value.w};
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_relaxed_sys(int* ptr, const int& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm.uc.uc (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_relaxed_sys(int64_t* ptr, const int64_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm.uc.uc (M1, 32) flat[%0]:a64 %1:d64" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_relaxed_sys(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    asm volatile("lsc_store.ugm.uc.uc (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_wb(int* ptr, const int& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm." EP_V2_ST_WB_CC " (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_wb(int64_t* ptr, const int64_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm." EP_V2_ST_WB_CC " (M1, 32) flat[%0]:a64 %1:d64" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_wb(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    asm volatile("lsc_store.ugm." EP_V2_ST_WB_CC " (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_combine(int* ptr, const int& value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm." EP_V2_ST_COMBINE_CC " (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(ptr), "rw"(value) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_combine(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    asm volatile("lsc_store.ugm." EP_V2_ST_COMBINE_CC " (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

template <bool kBypassL2>
inline void st_epilogue(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    if constexpr (kBypassL2) {
        asm volatile("lsc_store.ugm." EP_V2_ST_EPILOGUE_BYPASS_CC " (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
    } else {
        asm volatile("lsc_store.ugm." EP_V2_ST_EPILOGUE_CACHED_CC " (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
    }
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

// Local epilogue stores on CRI:
// - `st_epilogue_l2` (`uc.wb`): L1 bypass + L2 write-back (~2.1 TB/s when output fits in L2, <= 32 MB)
// - `st_epilogue_hbm` (`wt.uc`): L1 write-through + L2 bypass (~766-792 GB/s when output exceeds L2, > 32 MB)
inline void st_epilogue_l2(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
#if EP_V2_PLATFORM == EP_V2_PLATFORM_CRI
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    asm volatile("lsc_store.ugm.uc.wb (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
    *ptr = value;
#endif
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline void st_epilogue_hbm(int4_t* ptr, const int4_t& value) {
#ifdef __SYCL_DEVICE_ONLY__
#if EP_V2_PLATFORM == EP_V2_PLATFORM_CRI
    using vec4_t = uint32_t __attribute__((ext_vector_type(4)));
    const vec4_t packed = {value.x, value.y, value.z, value.w};
    asm volatile("lsc_store.ugm.wt.uc (M1, 32) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(packed) : "memory");
#else
    *ptr = value;
#endif
#else
    EP_HOST_UNREACHABLE("Device-only vISA helper");
#endif
}

inline int64_t clock64() {
    return static_cast<int64_t>(sycl::ext::oneapi::experimental::clock<sycl::ext::oneapi::experimental::clock_scope::sub_group>());
}

inline void sync_warp() {
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group());
}

inline void sync_threads() {
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_group());
}

// Requires launching with `sycl::ext::oneapi::experimental::use_root_sync`
inline void sync_grid() {
    sycl::group_barrier(sycl::ext::oneapi::experimental::this_work_item::get_root_group<1>());
}

}  // namespace deep_symm::ep_v2::visa
