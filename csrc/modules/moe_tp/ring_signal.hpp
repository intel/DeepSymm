#pragma once
// Ring signal primitives shared by all ring kernels.
// ── Correct pattern ─────
//   store_release_sys (before signaling):
//     1. sycl::atomic_fence(acq_rel, system)   — memory-order fence
//     2. lsc_fence.ugm.evict.sysrel            — evict all pending UGM writes
//                                                to the system coherence point
//     3. lsc_store.ugm.uc.wb                   — L1-uncached store so the flag
//                                                itself isn't trapped in L1 WB
//   wait_eq_sys (polling the incoming flag):
//     lsc_load.ugm.uc.ca in a tight loop       — L1-uncached load bypasses a
//                                                stale L1-cached zero value
//     + sycl::atomic_fence(acquire, system) on exit — order subsequent data reads
//
// ── Note on Signal.hpp (torch-xpu-ops) ──────────────────────────────────────
// Signal.hpp's store_release / load_acquire use the same plain-store + fence
// pattern as the old code here.  They are sufficient for *pure barrier*
// synchronisation (no preceding data writes need to be made visible) but
// insufficient when used after bulk data writes on PCIe — exactly the ring
// reduce-scatter / allgather scenario.

#include <sycl/sycl.hpp>

// Write a signal flag to a peer pad slot with full cache coherence.
template <int32_t SubgroupSize = 32>
inline void store_release_sys(uint32_t* addr, uint32_t val) {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
    // L1-uncached, L3 write-back store — flag bypasses L1, reaches L3+fabric.
    if constexpr (SubgroupSize == 16) {
        asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32" : : "rw"(addr), "rw"(val) : "memory");
    } else {
        static_assert(SubgroupSize == 32);
        asm volatile("lsc_store.ugm.uc.wb (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(addr), "rw"(val) : "memory");
    }
#else
    *addr = val;
#endif
}

// Publish a signal after every writer has completed a system-release clean and
// reached a work-group barrier. The preceding per-WI clean already makes the
// payload visible, so repeating an eviction in the leader is unnecessary.
template <int32_t SubgroupSize = 32>
inline void store_signal_sys(uint32_t* addr, uint32_t val) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (SubgroupSize == 16) {
        asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32" : : "rw"(addr), "rw"(val) : "memory");
    } else {
        static_assert(SubgroupSize == 32);
        asm volatile("lsc_store.ugm.uc.wb (M1, 32) flat[%0]:a64 %1:d32" : : "rw"(addr), "rw"(val) : "memory");
    }
#else
    *addr = val;
#endif
}

// Per-work-item UGM eviction to the system coherence point.
// Must be called by EVERY WI after bulk-data writes to remote HBM, before the
// WG barrier + lid==0 signal: each WI has its own LSC store queue, so a single
// eviction from lid==0 inside store_release_sys does NOT drain other WIs' queued
// writes. Without this, peer's acquire-load can observe partially-stale
// cachelines even after the signal arrives (~sparse element mismatches at
// ~one-peer-contribution magnitude).
inline void drain_ugm_sys_release() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#endif
}

// Write back dirty UGM lines to the system coherence point without evicting
// them. This is sufficient before publishing a producer signal and avoids the
// refill cost of a full cache eviction on the next ring step.
inline void flush_ugm_sys_release() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.clean.gpu" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#endif
}

// System-scope acquire fence with cache invalidate: commits all earlier inbound
// PCIe writes to local device memory and invalidates L1 (IGC currently lowers
// sycl::atomic_fence(acquire, system) to device-scope fence.ugm.invalidate.gpu).
inline void invalidate_ugm_sys_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
}

// Spin-wait on a signal flag using an L1-uncached load.
template <int32_t SubgroupSize = 32>
inline void wait_eq_sys(uint32_t* addr, uint32_t val) {
    for (;;) {
#if defined(__SYCL_DEVICE_ONLY__)
        uint32_t cur;
        // L1UC_L3CA load: bypasses stale L1-cached value, uses L3.
        if constexpr (SubgroupSize == 16) {
            asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(cur) : "rw"(addr));
        } else {
            static_assert(SubgroupSize == 32);
            asm volatile("lsc_load.ugm.uc.ca (M1, 32) %0:d32 flat[%1]:a64" : "=rw"(cur) : "rw"(addr));
        }
        if (cur == val)
            break;
#else
        if (*addr == val)
            break;
#endif
    }
    // Acquire fence after signal seen: orders subsequent reads of the data
    // that the peer flushed before writing the signal.
    invalidate_ugm_sys_acquire();
}

// Poll empty acknowledgements without a data acquire; they only gate later writes.
template <int32_t SubgroupSize = 32>
inline void wait_eq_sys_relaxed(uint32_t* addr, uint32_t val) {
    for (;;) {
#if defined(__SYCL_DEVICE_ONLY__)
        uint32_t cur;
        if constexpr (SubgroupSize == 16) {
            asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(cur) : "rw"(addr) : "memory");
        } else {
            static_assert(SubgroupSize == 32);
            asm volatile("lsc_load.ugm.uc.ca (M1, 32) %0:d32 flat[%1]:a64" : "=rw"(cur) : "rw"(addr) : "memory");
        }
        if (cur == val)
            break;
#else
        if (*addr == val)
            break;
#endif
    }
}
