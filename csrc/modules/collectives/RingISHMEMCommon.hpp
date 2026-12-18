#pragma once

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <ishmem.h>
#include <ishmemx.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <sycl/sycl.hpp>
#include <vector>

#include "../moe_tp/ring_signal.hpp"

namespace deep_symm::ring_ishmem {

constexpr int32_t kMaxWorkGroups = 1024;
constexpr int32_t kDefaultDirectWorkGroups = 1024;
// The single-ring reduce-scatter/all-gather kernels use one QP per work group and synchronize every step, so
// more work groups than QPs (ISHMEM_IBGDA_QPS_PER_PE) is invalid and many small work groups are slow.
constexpr int32_t kDefaultRingWorkGroups = 8;

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
typedef uint32_t RingLscVector __attribute__((ext_vector_type(4)));
enum RingLscStoreCacheControl { kRingL1WriteBackL3WriteBack = 7 };
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) RingLscVector* base,
                                                                  int offset,
                                                                  RingLscVector value,
                                                                  enum RingLscStoreCacheControl cache_control);
#endif

struct Allocation {
    void* data = nullptr;
    size_t data_bytes = 0;
    uint64_t* pad = nullptr;
    size_t pad_slots = 0;
    uint64_t* tag_buf = nullptr;
    uint64_t iteration = 0;
};

struct RuntimeState {
    std::mutex mutex;
    bool initialized = false;
    Allocation allgather;
    Allocation reduce_scatter;
    Allocation one_shot_allreduce;
    Allocation two_shot_allreduce;
    Allocation allgather_permute;
    Allocation reduce_scatter_unpermute;
    Allocation notify_dispatch;
};

inline RuntimeState& runtime_state() {
    static RuntimeState state;
    return state;
}

inline void ensure_initialized(int device_index, int64_t rank, int64_t world_size) {
    (void)device_index;
    auto& state = runtime_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        int initialized = 0;
        ishmemx_query_initialized(&initialized);
        TORCH_CHECK(initialized,
                    "iSHMEM must be initialized with the process-group unique ID "
                    "before launching collectives");
        state.initialized = true;
    }
    TORCH_CHECK(ishmem_my_pe() == rank, "RingISHMEM: iSHMEM PE does not match rank");
    TORCH_CHECK(ishmem_n_pes() == world_size, "RingISHMEM: iSHMEM PE count does not match world_size");
}

// `pad_regions` reserves `pad_regions` independent world_size*kMaxWorkGroups
// signal banks within a single allocation (e.g. two-shot collectives need one
// bank per synchronization phase). Callers that only need one phase of
// signalling (the common case) can omit it.
inline void ensure_allocation(Allocation& allocation, size_t data_bytes, int64_t world_size, sycl::queue& queue, int32_t pad_regions = 1) {
    constexpr size_t kMinAllocation = 4096;
    const size_t requested = std::max(data_bytes, kMinAllocation);
    const size_t pad_slots = static_cast<size_t>(world_size) * static_cast<size_t>(kMaxWorkGroups) * static_cast<size_t>(pad_regions);
    const size_t pad_bytes = pad_slots * sizeof(uint64_t);
    const size_t tag_bytes = static_cast<size_t>(kMaxWorkGroups) * sizeof(uint64_t);

    if (allocation.data != nullptr && allocation.data_bytes >= data_bytes && allocation.pad_slots >= pad_slots) {
        return;
    }

    if (allocation.data != nullptr) {
        queue.wait_and_throw();  // kernels already enqueued may still use the old buffers
        ishmem_barrier_all();
        ishmem_free(allocation.data);
        ishmem_free(allocation.pad);
        ishmem_free(allocation.tag_buf);
        ishmem_barrier_all();
    }

    allocation.data = ishmem_malloc(requested);
    allocation.pad = static_cast<uint64_t*>(ishmem_malloc(pad_bytes));
    allocation.tag_buf = static_cast<uint64_t*>(ishmem_malloc(tag_bytes));
    TORCH_CHECK(allocation.data != nullptr, "RingISHMEM: data allocation failed for ", requested, " bytes");
    TORCH_CHECK(allocation.pad != nullptr, "RingISHMEM: signal-pad allocation failed");
    TORCH_CHECK(allocation.tag_buf != nullptr, "RingISHMEM: tag-buffer allocation failed");
    allocation.data_bytes = requested;
    allocation.pad_slots = pad_slots;
    allocation.iteration = 0;

    queue.memset(allocation.data, 0, requested).wait_and_throw();
    queue.memset(allocation.pad, 0, pad_bytes).wait_and_throw();
    queue.memset(allocation.tag_buf, 0, tag_bytes).wait_and_throw();
    ishmem_barrier_all();
}

inline uint64_t next_tag(Allocation& allocation) {
    ++allocation.iteration;
    TORCH_CHECK(allocation.iteration <= UINT32_MAX, "RingISHMEM: 32-bit signal tag overflow");
    return allocation.iteration;
}

inline int32_t threads_per_work_group() {
    constexpr int32_t kDefaultThreads = 256;
    const char* value = std::getenv("RING_ISHMEM_THREADS");
    if (value == nullptr || value[0] == '\0') {
        return kDefaultThreads;
    }
    const long parsed = std::strtol(value, nullptr, 10);
    TORCH_CHECK(parsed >= 32 && parsed <= 1024 && parsed % 32 == 0, "RING_ISHMEM_THREADS must be a multiple of 32 in [32, 1024]");
    return static_cast<int32_t>(parsed);
}

inline int32_t max_work_groups(const char* name, int32_t default_value = kDefaultDirectWorkGroups) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    const long parsed = std::strtol(value, nullptr, 10);
    TORCH_CHECK(parsed >= 1 && parsed <= kMaxWorkGroups, name, " must be in [1, ", kMaxWorkGroups, "]");
    return static_cast<int32_t>(parsed);
}

template <typename Vector>
inline void store_vector(Vector* dst, const Vector& value, bool remote_store) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if (remote_store && sizeof(Vector) == sizeof(RingLscVector)) {
        const RingLscVector raw = *reinterpret_cast<const RingLscVector*>(&value);
        // Go through an integer to avoid the generic->global pointer cast flagged by -Wsycl-strict.
        auto* global_dst = (__attribute__((opencl_global)) RingLscVector*)(reinterpret_cast<uintptr_t>(dst));
        __builtin_IB_lsc_store_global_uint4(global_dst, 0, raw, kRingL1WriteBackL3WriteBack);
        return;
    }
#endif
    *dst = value;
}

inline std::vector<int32_t> validate_topology(const std::vector<int64_t>& rdma_edges, int64_t world_size, const char* op_name) {
    TORCH_CHECK(static_cast<int64_t>(rdma_edges.size()) == world_size, op_name, ": rdma_edges must have one entry per rank");
    std::vector<int32_t> result(static_cast<size_t>(world_size));
    for (int64_t i = 0; i < world_size; ++i) {
        TORCH_CHECK(rdma_edges[static_cast<size_t>(i)] == 0 || rdma_edges[static_cast<size_t>(i)] == 1,
                    op_name,
                    ": rdma_edges entries must be 0 (PCIe) or 1 (RDMA)");
        result[static_cast<size_t>(i)] = static_cast<int32_t>(rdma_edges[static_cast<size_t>(i)]);
    }
    return result;
}

// This rank's links on the ring rank -> rank + 1. `rdma_edges[i]` describes edge i -> i + 1.
// With IBGDA enabled ishmem_ptr() returns null, so PCIe peers are mapped with ishmemx_ipc_ptr().
struct RingLink {
    int32_t right;
    bool right_uses_nic;
    bool left_uses_nic;
    uint8_t* right_data;  // PCIe-mapped peer address of the symmetric data (null for NIC edges)
    uint64_t* right_pad;  // PCIe-mapped peer address of the signal pad (null for NIC edges)
};

inline RingLink build_ring_link(
    int64_t rank, int64_t world_size, const std::vector<int64_t>& rdma_edges, void* data, uint64_t* pad, const char* op_name) {
    const std::vector<int32_t> edges = validate_topology(rdma_edges, world_size, op_name);
    RingLink link;
    link.right = static_cast<int32_t>((rank + 1) % world_size);
    const int64_t left = (rank + world_size - 1) % world_size;
    link.right_uses_nic = edges[static_cast<size_t>(rank)] != 0;
    link.left_uses_nic = edges[static_cast<size_t>(left)] != 0;
    link.right_data = nullptr;
    link.right_pad = nullptr;
    if (!link.right_uses_nic) {
        link.right_data = static_cast<uint8_t*>(ishmemx_ipc_ptr(data, link.right));
        link.right_pad = static_cast<uint64_t*>(ishmemx_ipc_ptr(pad, link.right));
        TORCH_CHECK(link.right_data != nullptr && link.right_pad != nullptr,
                    op_name,
                    ": right peer ",
                    link.right,
                    " is marked PCIe but is not iSHMEM-pointer-accessible");
    }
    return link;
}

inline void compute_launch(
    int64_t elements, int32_t threads, int64_t vector_width, int32_t max_work_groups, int32_t& num_wg, int64_t& elements_per_wg) {
    const int64_t per_wg = static_cast<int64_t>(threads) * vector_width;
    int64_t nwg = (elements + per_wg - 1) / per_wg;
    nwg = std::clamp<int64_t>(nwg, 1, max_work_groups);
    int64_t epw = (elements + nwg - 1) / nwg;
    epw = ((epw + vector_width - 1) / vector_width) * vector_width;
    nwg = std::max<int64_t>(1, (elements + epw - 1) / epw);
    num_wg = static_cast<int32_t>(nwg);
    elements_per_wg = epw;
}

inline void finalize() {
    auto& state = runtime_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return;
    }

    ishmem_barrier_all();
    for (Allocation* allocation : {
             &state.allgather,
             &state.reduce_scatter,
             &state.one_shot_allreduce,
             &state.two_shot_allreduce,
             &state.allgather_permute,
             &state.reduce_scatter_unpermute,
             &state.notify_dispatch,
         }) {
        if (allocation->data != nullptr) {
            ishmem_free(allocation->data);
            ishmem_free(allocation->pad);
            ishmem_free(allocation->tag_buf);
            *allocation = Allocation{};
        }
    }
    ishmem_barrier_all();

    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    if (initialized) {
        ishmem_finalize();
    }
    state.initialized = false;
}

template <typename T>
inline void copy_work_group(const T* src, T* dst, int64_t count, int32_t lid, int32_t local_size, bool remote_store = false) {
    using Vec = sycl::vec<uint32_t, 4>;
    constexpr int64_t kVecBytes = sizeof(Vec);
    const int64_t count_bytes = count * static_cast<int64_t>(sizeof(T));
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    if ((alignment % kVecBytes) == 0 && count_bytes >= kVecBytes) {
        const int64_t vectors = count_bytes / kVecBytes;
        auto* src_vec = reinterpret_cast<const Vec*>(src);
        auto* dst_vec = reinterpret_cast<Vec*>(dst);
        for (int64_t i = lid; i < vectors; i += local_size) {
            store_vector(dst_vec + i, src_vec[i], remote_store);
        }
        auto* src_bytes = reinterpret_cast<const uint8_t*>(src);
        auto* dst_bytes = reinterpret_cast<uint8_t*>(dst);
        for (int64_t i = vectors * kVecBytes + lid; i < count_bytes; i += local_size) {
            dst_bytes[i] = src_bytes[i];
        }
    } else {
        for (int64_t i = lid; i < count; i += local_size) {
            dst[i] = src[i];
        }
    }
}

template <typename T>
inline void copy_two_work_group(const T* src, T* local_dst, T* remote_dst, int64_t count, int32_t lid, int32_t local_size) {
    using Vec = sycl::vec<uint32_t, 4>;
    constexpr int64_t kVecBytes = sizeof(Vec);
    const int64_t count_bytes = count * static_cast<int64_t>(sizeof(T));
    const uintptr_t alignment =
        reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(local_dst) | reinterpret_cast<uintptr_t>(remote_dst);
    if ((alignment % kVecBytes) == 0 && count_bytes >= kVecBytes) {
        const int64_t vectors = count_bytes / kVecBytes;
        auto* src_vec = reinterpret_cast<const Vec*>(src);
        auto* local_vec = reinterpret_cast<Vec*>(local_dst);
        auto* remote_vec = reinterpret_cast<Vec*>(remote_dst);
        for (int64_t i = lid; i < vectors; i += local_size) {
            const Vec value = src_vec[i];
            local_vec[i] = value;
            store_vector(remote_vec + i, value, true);
        }
        auto* src_bytes = reinterpret_cast<const uint8_t*>(src);
        auto* local_bytes = reinterpret_cast<uint8_t*>(local_dst);
        auto* remote_bytes = reinterpret_cast<uint8_t*>(remote_dst);
        for (int64_t i = vectors * kVecBytes + lid; i < count_bytes; i += local_size) {
            const uint8_t value = src_bytes[i];
            local_bytes[i] = value;
            remote_bytes[i] = value;
        }
    } else {
        for (int64_t i = lid; i < count; i += local_size) {
            const T value = src[i];
            local_dst[i] = value;
            remote_dst[i] = value;
        }
    }
}

inline void wait_for_signal(uint64_t* slot, uint64_t tag, bool use_nic) {
    if (use_nic) {
        ishmem_uint64_wait_until(slot, ISHMEM_CMP_GE, tag);
        return;
    }
    wait_eq_sys(reinterpret_cast<uint32_t*>(slot), static_cast<uint32_t>(tag));
}

inline void signal_nic(sycl::nd_item<1> item, uint64_t* remote_slot, uint64_t* tag_buf, uint64_t tag, int32_t right, uint32_t qp) {
    const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
    if (lid == 0) {
        tag_buf[qp] = tag;
        ishmemx_putmem_nbi_qp(remote_slot, tag_buf + qp, sizeof(uint64_t), right, qp);
    }
    sycl::group_barrier(item.get_group());
    ishmemx_fence_work_group_qp(right, item.get_group(), qp);
}

// A system-scope acquire fence does not invalidate lines cached before the peer's stores landed, so
// payload reads after a signal wait need an explicit UGM invalidate (issued once per group).
inline void acquire_payload(sycl::nd_item<1> item) {
    if (item.get_local_id(0) == 0) {
#if defined(__SYCL_DEVICE_ONLY__)
        asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
    }
    item.barrier(sycl::access::fence_space::local_space);
}

// Writes back this group's dirty lines so a peer or the NIC sees them before the signal/put is issued.
inline void release_payload(sycl::nd_item<1> item) {
    item.barrier(sycl::access::fence_space::local_space);
    if (item.get_local_id(0) == 0) {
        flush_ugm_sys_release();
    }
    item.barrier(sycl::access::fence_space::local_space);
}

inline void signal_direct(sycl::nd_item<1> item, uint64_t* remote_slot, uint64_t tag) {
    release_payload(item);
    if (item.get_local_id(0) == 0) {
        store_signal_sys(reinterpret_cast<uint32_t*>(remote_slot), static_cast<uint32_t>(tag));
    }
}

}  // namespace deep_symm::ring_ishmem
