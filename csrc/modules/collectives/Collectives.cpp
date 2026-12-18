#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <optional>

#include "../moe_tp/ring_signal.hpp"

namespace {

constexpr int64_t kThreads = 256;
constexpr int32_t kMaxWorkGroups = 256;
constexpr int32_t kVectorBytes = 16;
constexpr int32_t kBufferSlots = 2;
constexpr int32_t kGraphSignalStride = 16;
constexpr int32_t kGraphIterationStride = 8;
// The inline-asm signal helpers are SIMD-width specific; kernels must use the same sub-group size.
constexpr int32_t kSubgroupSize = 32;

enum class OneShotKind : uint8_t {
    AllReduce,
    AllGather,
    ReduceScatter,
};

struct alignas(kVectorBytes) PayloadVector {
    uint32_t values[4];
};

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
using DevicePayloadVector = uint32_t __attribute__((ext_vector_type(4)));
enum OneShotStoreCacheControl {
    kL1WriteBackL3WriteBack = 7,
};
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) DevicePayloadVector* base,
                                                                  int offset,
                                                                  DevicePayloadVector value,
                                                                  OneShotStoreCacheControl cache_control);
#endif

inline void store_remote_vector(PayloadVector* destination, const PayloadVector& value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    DevicePayloadVector packed;
    __builtin_memcpy(&packed, &value, sizeof(packed));
    __builtin_IB_lsc_store_global_uint4(
        (__attribute__((opencl_global)) DevicePayloadVector*)(destination), 0, packed, kL1WriteBackL3WriteBack);
#else
    *destination = value;
#endif
}

// A plain system-scope acquire does not invalidate lines cached before the peer's
// remote stores landed; the payload reads after a signal wait need an explicit invalidate.
inline void invalidate_ugm_sys_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
}

// The invalidate is cache-wide, so the group leader issues it once and a barrier
// orders it before every work-item's payload reads.
inline void invalidate_once_per_group(sycl::nd_item<1> item) {
    if (item.get_local_id(0) == 0) {
        invalidate_ugm_sys_acquire();
    }
    item.barrier(sycl::access::fence_space::local_space);
}

inline int64_t round_up(int64_t value, int64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

inline int32_t work_group_count(int64_t work_numel, int32_t elements_per_vector, int64_t threads = kThreads) {
    const int64_t vectors = (work_numel + elements_per_vector - 1) / elements_per_vector;
    int64_t groups = (vectors + threads - 1) / threads;
    groups = std::max<int64_t>(groups, 1);
    return static_cast<int32_t>(std::min<int64_t>(groups, kMaxWorkGroups));
}

struct LaunchConfig {
    int32_t groups;
    int64_t threads;
};

inline int32_t all_reduce_env(const char* name, int32_t fallback, int32_t maximum) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return fallback;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    TORCH_CHECK(end != value && *end == '\0' && parsed >= 1 && parsed <= maximum,
                name,
                " must be an integer in [1, ",
                maximum,
                "], got '",
                value,
                "'");
    return static_cast<int32_t>(parsed);
}

// Default work-group count: one group per 16 KiB of message (rounded up), within [4, 32]. More groups
// make the cross-GPU signal barriers dominate at small/medium sizes (measured on 2/4/8 ranks). Rounding
// up keeps sizes that are not a multiple of 16 KiB from needing an extra grid-stride pass.
inline int32_t all_reduce_default_groups(int64_t total_numel, int32_t elements_per_vector, int64_t work_numel, int64_t threads) {
    constexpr int64_t kBytesPerGroup = 16 * 1024;
    constexpr int64_t kMinGroups = 4;
    constexpr int64_t kMaxDefaultGroups = 32;
    const int64_t total_bytes = total_numel * (kVectorBytes / elements_per_vector);
    const int64_t groups = std::clamp<int64_t>((total_bytes + kBytesPerGroup - 1) / kBytesPerGroup, kMinGroups, kMaxDefaultGroups);
    return static_cast<int32_t>(std::min<int64_t>(groups, work_group_count(work_numel, elements_per_vector, threads)));
}

// Single-signal mode pays one handshake per call, so by default every work-item gets one
// vector, up to this many work-groups. Waiting work-groups hold their slots until every
// work-group has arrived, so all must be co-resident: the cap also bounds DEEPSYMM_ALLREDUCE_NUM_WG.
constexpr int32_t kSingleSignalMaxGroups = 32;

inline LaunchConfig all_reduce_launch_config(int64_t total_numel,
                                             int64_t work_numel,
                                             int32_t elements_per_vector,
                                             int64_t world_size,
                                             const sycl::queue& queue,
                                             bool single_signal = false) {
    const int32_t subgroups = all_reduce_env("DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG", kThreads / kSubgroupSize, 32);
    const int64_t threads = static_cast<int64_t>(subgroups) * kSubgroupSize;
    TORCH_CHECK(threads >= world_size, "DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG must provide at least world_size work-items");
    TORCH_CHECK(static_cast<size_t>(threads) <= queue.get_device().get_info<sycl::info::device::max_work_group_size>(),
                "DEEPSYMM_ALLREDUCE_SUBGROUPS_PER_WG exceeds the device's maximum work-group size");
    const int32_t fallback = single_signal ? std::min(work_group_count(work_numel, elements_per_vector, threads), kSingleSignalMaxGroups)
                                           : all_reduce_default_groups(total_numel, elements_per_vector, work_numel, threads);
    const int32_t groups = all_reduce_env("DEEPSYMM_ALLREDUCE_NUM_WG", fallback, kMaxWorkGroups);
    return {single_signal ? std::min(groups, kSingleSignalMaxGroups) : groups, threads};
}

template <typename scalar_t, OneShotKind kind>
struct OneShotPushKernel {
    const scalar_t* input;
    const int64_t* rank_buffers;
    const int64_t* signal_pads;
    scalar_t* local_buffer;
    scalar_t* output;
    int64_t local_input_offset;
    int64_t work_numel;
    int64_t inbox_stride;
    int64_t slot_stride;
    int32_t rank;
    int32_t world_size;
    int32_t num_work_groups;
    int32_t buffer_slot;
    uint32_t tag;

    static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

    inline scalar_t* peer_inbox(int32_t peer, int32_t source) const {
        auto* base = reinterpret_cast<scalar_t*>(rank_buffers[peer]);
        return base + static_cast<int64_t>(buffer_slot) * slot_stride + static_cast<int64_t>(source) * inbox_stride;
    }

    inline const scalar_t* local_inbox(int32_t source) const {
        return local_buffer + static_cast<int64_t>(buffer_slot) * slot_stride + static_cast<int64_t>(source) * inbox_stride;
    }

    inline const scalar_t* contribution(int32_t source) const {
        if constexpr (kind == OneShotKind::ReduceScatter) {
            return source == rank ? input + local_input_offset : local_inbox(source);
        } else {
            return source == rank ? input : local_inbox(source);
        }
    }

    // Also reached from single_signal_collective; without always_inline IGC stops inlining these
    // helpers and the per-work-group path loses ~0.6 us per call.
    __attribute__((always_inline)) void push_payload(int64_t vector_index, int64_t vector_stride) const {
        const int64_t vector_count = work_numel / kElementsPerVector;
        const int64_t tail_start = vector_count * kElementsPerVector;

        if (kind == OneShotKind::AllGather && reinterpret_cast<uintptr_t>(input) % kVectorBytes != 0) {
            for (int32_t peer = 0; peer < world_size; ++peer) {
                if (peer != rank) {
                    push_slice(input, peer_inbox(peer, rank), peer, vector_index, vector_stride, vector_count, tail_start);
                }
            }
            flush_ugm_sys_release();
            return;
        }

        if constexpr (kind == OneShotKind::ReduceScatter) {
            for (int32_t step = 1; step < world_size; ++step) {
                const int32_t destination_rank = (rank + step) % world_size;
                const scalar_t* source = input + static_cast<int64_t>(destination_rank) * work_numel;
                scalar_t* destination = peer_inbox(destination_rank, rank);
                push_slice(source, destination, destination_rank, vector_index, vector_stride, vector_count, tail_start);
            }
        } else if (world_size == 2) {
            // A single peer, so the destination-rank fan-out collapses to one target;
            // the remote store still goes through store_remote_vector unchanged.
            const int32_t peer = 1 - rank;
            scalar_t* peer_buffer = peer_inbox(peer, rank);
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                const auto value = *reinterpret_cast<const PayloadVector*>(input + offset);
                auto* target = reinterpret_cast<PayloadVector*>(peer_buffer + offset);
                store_remote_vector(target, value);
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                peer_buffer[offset] = input[offset];
            }
        } else {
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                const auto value = *reinterpret_cast<const PayloadVector*>(input + offset);
                for (int32_t destination_rank = 0; destination_rank < world_size; ++destination_rank) {
                    if (destination_rank == rank) {
                        continue;
                    }
                    auto* target = reinterpret_cast<PayloadVector*>(peer_inbox(destination_rank, rank) + offset);
                    store_remote_vector(target, value);
                }
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                const scalar_t value = input[offset];
                for (int32_t destination_rank = 0; destination_rank < world_size; ++destination_rank) {
                    if (destination_rank == rank) {
                        continue;
                    }
                    peer_inbox(destination_rank, rank)[offset] = value;
                }
            }
        }

        flush_ugm_sys_release();
    }

    void push_slice(const scalar_t* source,
                    scalar_t* destination,
                    int32_t destination_rank,
                    int64_t vector_index,
                    int64_t vector_stride,
                    int64_t vector_count,
                    int64_t tail_start) const {
        const bool destination_aligned = (reinterpret_cast<uintptr_t>(destination) % kVectorBytes) == 0;
        const bool source_aligned = (reinterpret_cast<uintptr_t>(source) % kVectorBytes) == 0;
        if (destination_aligned && source_aligned) {
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                const auto value = *reinterpret_cast<const PayloadVector*>(source + offset);
                auto* target = reinterpret_cast<PayloadVector*>(destination + offset);
                if (destination_rank == rank) {
                    *target = value;
                } else {
                    store_remote_vector(target, value);
                }
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                destination[offset] = source[offset];
            }
        } else if (destination_aligned) {
            // The source is only read locally, so an unaligned source is gathered with memcpy while the
            // (possibly remote) destination still gets full 16 B stores instead of element-sized ones.
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                PayloadVector value;
                __builtin_memcpy(&value, source + offset, sizeof(value));
                auto* target = reinterpret_cast<PayloadVector*>(destination + offset);
                if (destination_rank == rank) {
                    *target = value;
                } else {
                    store_remote_vector(target, value);
                }
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                destination[offset] = source[offset];
            }
        } else {
            // Keep the same per-work-group ownership as the vector path: the
            // ready flag only covers the vectors produced by this work-group.
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                    destination[offset + lane] = source[offset + lane];
                }
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                destination[offset] = source[offset];
            }
        }
    }

    // Single-signal mode: work-groups arrive on a local counter and the last one sends each
    // peer one ready flag, instead of one flag per (peer, work-group). Flags sit on their own
    // cache lines and the counter follows them, so the mode needs a workspace of its own.
    int64_t single_signal_base() const {
        return kind == OneShotKind::AllReduce ? 0 : static_cast<int64_t>(kBufferSlots) * world_size * kMaxWorkGroups;
    }

    int64_t single_signal_index(int32_t source) const {
        return single_signal_base() + (static_cast<int64_t>(buffer_slot) * world_size + source) * kGraphSignalStride;
    }

    int64_t arrival_index() const { return single_signal_base() + static_cast<int64_t>(kBufferSlots) * world_size * kGraphSignalStride; }

    void publish_once_and_wait_ready(sycl::nd_item<1> item) const {
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);

        item.barrier(sycl::access::fence_space::local_space);

        if (local_id == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space>
                arrivals(local_pad[arrival_index()]);
            if (arrivals.fetch_add(1u) == static_cast<uint32_t>(num_work_groups - 1)) {
                // The next launch is ordered after this one, so the reset cannot race.
                arrivals.store(0u);
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                for (int32_t peer = 0; peer < world_size; ++peer) {
                    if (peer != rank) {
                        auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[peer]);
                        store_signal_sys<kSubgroupSize>(peer_pad + single_signal_index(rank), tag);
                    }
                }
            }
        }

        item.barrier(sycl::access::fence_space::local_space);

        if (local_id < world_size && local_id != rank) {
            wait_eq_sys<kSubgroupSize>(local_pad + single_signal_index(local_id), tag);
        }

        item.barrier(sycl::access::fence_space::local_space);
        invalidate_once_per_group(item);
    }

    __attribute__((always_inline)) void publish_and_wait_ready(sycl::nd_item<1> item) const {
        const int32_t work_group = static_cast<int32_t>(item.get_group(0));
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int64_t slot_offset = static_cast<int64_t>(buffer_slot) * world_size * num_work_groups;

        item.barrier(sycl::access::fence_space::local_space);

        if (world_size == 2) {
            // With a single peer, the publish and the wait land on the same lane; SIMT
            // program order already sequences them, so no barrier is needed in between
            // (mirrors RingAllReduceKernel::ready()).
            if (local_id == 0) {
                const int32_t peer = 1 - rank;
                auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[peer]);
                auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
                const int64_t outgoing_index = slot_offset + static_cast<int64_t>(rank) * num_work_groups + work_group;
                const int64_t incoming_index = slot_offset + static_cast<int64_t>(peer) * num_work_groups + work_group;
                store_signal_sys<kSubgroupSize>(peer_pad + outgoing_index, tag);
                wait_eq_sys<kSubgroupSize>(local_pad + incoming_index, tag);
                invalidate_ugm_sys_acquire();
            }
            item.barrier(sycl::access::fence_space::local_space);
            return;
        }

        if (local_id < world_size && local_id != rank) {
            const int32_t peer = local_id;
            auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[peer]);
            auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
            const int64_t outgoing_index = slot_offset + static_cast<int64_t>(rank) * num_work_groups + work_group;
            const int64_t incoming_index = slot_offset + static_cast<int64_t>(peer) * num_work_groups + work_group;
            store_signal_sys<kSubgroupSize>(peer_pad + outgoing_index, tag);
            wait_eq_sys<kSubgroupSize>(local_pad + incoming_index, tag);
        }

        item.barrier(sycl::access::fence_space::local_space);
        invalidate_once_per_group(item);
    }

    __attribute__((always_inline)) void consume_local_inbox(int64_t vector_index, int64_t vector_stride) const {
        const int64_t vector_count = work_numel / kElementsPerVector;
        const int64_t tail_start = vector_count * kElementsPerVector;

        if constexpr (kind == OneShotKind::AllGather) {
            for (int32_t source = 0; source < world_size; ++source) {
                const scalar_t* source_buffer = contribution(source);
                scalar_t* destination = output + static_cast<int64_t>(source) * work_numel;
                push_slice(source_buffer, destination, rank, vector_index, vector_stride, vector_count, tail_start);
            }
        } else {
            for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
                const int64_t offset = vector * kElementsPerVector;
                reduce_local_vector(offset, output + offset);
            }
            for (int64_t offset = tail_start + vector_index; offset < work_numel; offset += vector_stride) {
                float sum = 0.0f;
                for (int32_t source = 0; source < world_size; ++source) {
                    const scalar_t* source_buffer = contribution(source);
                    sum += static_cast<float>(source_buffer[offset]);
                }
                output[offset] = static_cast<scalar_t>(sum);
            }
        }
    }

    PayloadVector load_reduction_vector(const scalar_t* source) const {
        if (kind != OneShotKind::ReduceScatter || reinterpret_cast<uintptr_t>(source) % kVectorBytes == 0) {
            return *reinterpret_cast<const PayloadVector*>(source);
        }
        PayloadVector packed;
        __builtin_memcpy(&packed, source, sizeof(packed));
        return packed;
    }

    __attribute__((always_inline)) void reduce_local_vector(int64_t offset, scalar_t* destination) const {
        float sums[kElementsPerVector];
        if (world_size == 2) {
            // Exactly one local and one peer contribution; skip the generic loop and
            // the contribution() branch per iteration.
            const auto packed_a = load_reduction_vector(contribution(0) + offset);
            const auto packed_b = load_reduction_vector(contribution(1) + offset);
            scalar_t av[kElementsPerVector], bv[kElementsPerVector];
            __builtin_memcpy(av, &packed_a, sizeof(packed_a));
            __builtin_memcpy(bv, &packed_b, sizeof(packed_b));
#pragma unroll
            for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                sums[lane] = static_cast<float>(av[lane]) + static_cast<float>(bv[lane]);
            }
        } else {
#pragma unroll
            for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                sums[lane] = 0.0f;
            }
            for (int32_t source = 0; source < world_size; ++source) {
                const scalar_t* source_buffer = contribution(source);
                const auto packed = load_reduction_vector(source_buffer + offset);
                scalar_t values[kElementsPerVector];
                __builtin_memcpy(values, &packed, sizeof(packed));
#pragma unroll
                for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                    sums[lane] += static_cast<float>(values[lane]);
                }
            }
        }
        if ((kind == OneShotKind::ReduceScatter || (kind == OneShotKind::AllReduce && world_size == 2)) &&
            reinterpret_cast<uintptr_t>(destination) % kVectorBytes == 0) {
            scalar_t values[kElementsPerVector];
#pragma unroll
            for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                values[lane] = static_cast<scalar_t>(sums[lane]);
            }
            PayloadVector packed;
            __builtin_memcpy(&packed, values, sizeof(packed));
            *reinterpret_cast<PayloadVector*>(destination) = packed;
        } else {
#pragma unroll
            for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                destination[lane] = static_cast<scalar_t>(sums[lane]);
            }
        }
    }

    // Same push and reduce as operator(), with one ready flag per call instead of one per work-group.
    void single_signal_collective(sycl::nd_item<1> item) const {
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));

        push_payload(vector_index, vector_stride);
        publish_once_and_wait_ready(item);
        consume_local_inbox(vector_index, vector_stride);
    }

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));

        push_payload(vector_index, vector_stride);
        publish_and_wait_ready(item);
        consume_local_inbox(vector_index, vector_stride);
    }
};

template <typename scalar_t, OneShotKind kind, bool single_signal = true>
struct SingleSignalCollectiveKernel {
    OneShotPushKernel<scalar_t, kind> payload;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        if constexpr (single_signal) {
            payload.single_signal_collective(item);
        } else {
            payload(item);
        }
    }
};

template <typename Kernel>
struct GraphIterationCollectiveKernel {
    Kernel kernel;
    int64_t* iteration_state;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        auto current = kernel;
        auto* iteration_flag = iteration_state + item.get_group(0) * kGraphIterationStride;
        current.payload.tag = static_cast<uint32_t>(*iteration_flag);
        current.payload.buffer_slot = static_cast<int32_t>((current.payload.tag - 1) % kBufferSlots);
        current(item);
        const int64_t next = static_cast<int64_t>(current.payload.tag) + 1;
        if (item.get_local_id(0) == 0) {
            *iteration_flag = next;
        }
        // Advance inactive groups too, so a larger subsequent launch sees the
        // same tag and A/B slot without shape-specific iteration tensors.
        for (size_t group = item.get_group_range(0) + item.get_global_id(0); group < kMaxWorkGroups; group += item.get_global_range(0)) {
            iteration_state[group * kGraphIterationStride] = next;
        }
    }
};

template <typename scalar_t, OneShotKind kind, typename Offsets>
struct OneShotVariablePushKernel {
    OneShotPushKernel<scalar_t, kind> payload;
    Offsets offsets;
    bool single_signal;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        auto work = payload;
        const int64_t index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t stride = static_cast<int64_t>(item.get_global_range(0));
        constexpr int32_t elements = kVectorBytes / sizeof(scalar_t);
        if (kind == OneShotKind::AllGather && reinterpret_cast<uintptr_t>(work.input) % kVectorBytes == 0) {
            work.work_numel = offsets[work.rank + 1] - offsets[work.rank];
            work.push_payload(index, stride);
        } else {
            for (int32_t step = 1; step < work.world_size; ++step) {
                const int32_t peer = (work.rank + step) % work.world_size;
                if constexpr (kind == OneShotKind::AllGather) {
                    work.work_numel = offsets[work.rank + 1] - offsets[work.rank];
                } else {
                    work.work_numel = offsets[peer + 1] - offsets[peer];
                }
                if (work.work_numel != 0) {
                    const auto* source = work.input;
                    if constexpr (kind == OneShotKind::ReduceScatter) {
                        source += offsets[peer];
                    }
                    work.push_slice(source,
                                    work.peer_inbox(peer, work.rank),
                                    peer,
                                    index,
                                    stride,
                                    work.work_numel / elements,
                                    work.work_numel / elements * elements);
                }
            }
            flush_ugm_sys_release();
        }
        if (single_signal) {
            work.publish_once_and_wait_ready(item);
        } else {
            work.publish_and_wait_ready(item);
        }

        if constexpr (kind == OneShotKind::AllGather) {
            for (int32_t source = 0; source < work.world_size; ++source) {
                work.work_numel = offsets[source + 1] - offsets[source];
                if (work.work_numel != 0) {
                    work.push_slice(work.contribution(source),
                                    work.output + offsets[source],
                                    work.rank,
                                    index,
                                    stride,
                                    work.work_numel / elements,
                                    work.work_numel / elements * elements);
                }
            }
        } else {
            work.work_numel = offsets[work.rank + 1] - offsets[work.rank];
            work.consume_local_inbox(index, stride);
        }
    }
};

template <typename scalar_t, typename Offsets>
struct VariableRingAllGatherKernel {
    OneShotPushKernel<scalar_t, OneShotKind::AllGather> payload;
    Offsets offsets;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        auto work = payload;
        const int64_t index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t stride = static_cast<int64_t>(item.get_global_range(0));
        const int32_t group = static_cast<int32_t>(item.get_group(0));
        const int32_t right = (work.rank + 1) % work.world_size;
        const int64_t signal_base = static_cast<int64_t>(work.buffer_slot) * work.world_size * kMaxWorkGroups;
        auto* local_pad = reinterpret_cast<uint32_t*>(work.signal_pads[work.rank]);
        auto* right_pad = reinterpret_cast<uint32_t*>(work.signal_pads[right]);
        constexpr int32_t elements = kVectorBytes / sizeof(scalar_t);

        work.work_numel = offsets[work.rank + 1] - offsets[work.rank];
        if (work.work_numel != 0) {
            work.push_slice(work.input,
                            work.output + offsets[work.rank],
                            work.rank,
                            index,
                            stride,
                            work.work_numel / elements,
                            work.work_numel / elements * elements);
            work.push_slice(work.input,
                            work.peer_inbox(right, work.rank),
                            right,
                            index,
                            stride,
                            work.work_numel / elements,
                            work.work_numel / elements * elements);
        }
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::local_space);
        if (item.get_local_id(0) == 0) {
            store_signal_sys<kSubgroupSize>(right_pad + signal_base + group, work.tag);
        }

        for (int32_t step = 1; step < work.world_size; ++step) {
            if (item.get_local_id(0) == 0) {
                wait_eq_sys<kSubgroupSize>(local_pad + signal_base + static_cast<int64_t>(step - 1) * kMaxWorkGroups + group, work.tag);
                invalidate_ugm_sys_acquire();
            }
            item.barrier(sycl::access::fence_space::local_space);
            const int32_t source = (work.rank - step + work.world_size) % work.world_size;
            work.work_numel = offsets[source + 1] - offsets[source];
            if (work.work_numel != 0) {
                work.push_slice(work.local_inbox(source),
                                work.output + offsets[source],
                                work.rank,
                                index,
                                stride,
                                work.work_numel / elements,
                                work.work_numel / elements * elements);
                if (step < work.world_size - 1) {
                    work.push_slice(work.local_inbox(source),
                                    work.peer_inbox(right, source),
                                    right,
                                    index,
                                    stride,
                                    work.work_numel / elements,
                                    work.work_numel / elements * elements);
                }
            }
            if (step < work.world_size - 1) {
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (item.get_local_id(0) == 0) {
                    store_signal_sys<kSubgroupSize>(right_pad + signal_base + static_cast<int64_t>(step) * kMaxWorkGroups + group,
                                                    work.tag);
                }
            }
        }
    }
};

// Single-buffer all-reduce with per-(source, work-group) ready/empty flags.
// No iteration or A/B rotation, so it can be replayed from an XPU graph.
template <typename scalar_t>
struct GraphAllReduceKernel {
    OneShotPushKernel<scalar_t, OneShotKind::AllReduce> payload;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t work_group = static_cast<int32_t>(item.get_group(0));
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));
        const int64_t outgoing_index = (static_cast<int64_t>(payload.rank) * payload.num_work_groups + work_group) * kGraphSignalStride;
        const int64_t incoming_index = (static_cast<int64_t>(local_id) * payload.num_work_groups + work_group) * kGraphSignalStride;
        auto* local_pad = reinterpret_cast<uint32_t*>(payload.signal_pads[payload.rank]);
        const bool is_peer = local_id < payload.world_size && local_id != payload.rank;

        if (is_peer) {
            auto* peer_pad = reinterpret_cast<uint32_t*>(payload.signal_pads[local_id]);
            wait_eq_sys_relaxed<kSubgroupSize>(peer_pad + outgoing_index, 0);
        }
        item.barrier(sycl::access::fence_space::local_space);

        payload.push_payload(vector_index, vector_stride);
        item.barrier(sycl::access::fence_space::local_space);
        if (is_peer) {
            auto* peer_pad = reinterpret_cast<uint32_t*>(payload.signal_pads[local_id]);
            store_signal_sys<kSubgroupSize>(peer_pad + outgoing_index, static_cast<uint32_t>(local_id + 1));
            wait_eq_sys<kSubgroupSize>(local_pad + incoming_index, static_cast<uint32_t>(payload.rank + 1));
        }
        item.barrier(sycl::access::fence_space::local_space);
        invalidate_once_per_group(item);

        payload.consume_local_inbox(vector_index, vector_stride);
        // Reads are done; free the inbox slot for the next call.
        item.barrier(sycl::access::fence_space::local_space);
        if (is_peer) {
            store_signal_sys<kSubgroupSize>(local_pad + incoming_index, 0);
        }
    }
};

template <typename scalar_t, bool kSingleSignal = false>
struct GraphIterationAllReduceKernel {
    OneShotPushKernel<scalar_t, OneShotKind::AllReduce> payload;
    int64_t* iteration_state;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t work_group = static_cast<int32_t>(item.get_group(0));
        auto current = payload;
        auto* iteration_flag = iteration_state + work_group * kGraphIterationStride;
        current.tag = static_cast<uint32_t>(*iteration_flag);
        current.buffer_slot = static_cast<int32_t>((current.tag - 1) % kBufferSlots);
        if constexpr (kSingleSignal) {
            current.single_signal_collective(item);
        } else {
            current(item);
        }

        // Shape-specific workspaces keep data ownership fixed. All work-items
        // read this tag before the ready barriers; the next launch is ordered.
        if (item.get_local_id(0) == 0) {
            *iteration_flag = static_cast<int64_t>(current.tag) + 1;
        }
    }
};

template <typename scalar_t>
struct TwoShotAllReduceKernel {
    const scalar_t* input;
    const int64_t* rank_buffers;
    const int64_t* signal_pads;
    scalar_t* local_buffer;
    scalar_t* output;
    int64_t chunk_numel;
    int64_t input_region_numel;
    int64_t slot_stride;
    int32_t rank;
    int32_t world_size;
    int32_t num_work_groups;
    int32_t buffer_slot;
    uint32_t tag;

    static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

    inline scalar_t* peer_slot_base(int32_t peer) const {
        auto* base = reinterpret_cast<scalar_t*>(rank_buffers[peer]);
        return base + static_cast<int64_t>(buffer_slot) * slot_stride;
    }

    inline scalar_t* local_slot_base() const { return local_buffer + static_cast<int64_t>(buffer_slot) * slot_stride; }

    inline scalar_t* peer_inbox(int32_t peer, int32_t source) const {
        return peer_slot_base(peer) + static_cast<int64_t>(source) * chunk_numel;
    }

    inline scalar_t* local_inbox(int32_t source) const { return local_slot_base() + static_cast<int64_t>(source) * chunk_numel; }

    inline scalar_t* peer_gather(int32_t peer, int32_t chunk_owner) const {
        return peer_slot_base(peer) + input_region_numel + static_cast<int64_t>(chunk_owner) * chunk_numel;
    }

    inline scalar_t* local_gather(int32_t chunk_owner) const {
        return local_slot_base() + input_region_numel + static_cast<int64_t>(chunk_owner) * chunk_numel;
    }

    void ready_barrier(sycl::nd_item<1> item, int32_t phase) const {
        const int32_t work_group = static_cast<int32_t>(item.get_group(0));
        const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
        const int64_t two_shot_region = static_cast<int64_t>(buffer_slot) * 2 + phase;
        const int64_t region_offset = (kBufferSlots + two_shot_region) * static_cast<int64_t>(world_size) * kMaxWorkGroups;

        item.barrier(sycl::access::fence_space::local_space);
        if (local_id < world_size && local_id != rank) {
            auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[local_id]);
            const int64_t signal_index = region_offset + static_cast<int64_t>(rank) * kMaxWorkGroups + work_group;
            store_signal_sys<kSubgroupSize>(peer_pad + signal_index, tag);
        }

        if (local_id < world_size && local_id != rank) {
            auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
            const int64_t signal_index = region_offset + static_cast<int64_t>(local_id) * kMaxWorkGroups + work_group;
            wait_eq_sys<kSubgroupSize>(local_pad + signal_index, tag);
        }

        item.barrier(sycl::access::fence_space::global_and_local);
        invalidate_once_per_group(item);
    }

    void push_input_chunks(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        const auto* source = reinterpret_cast<const PayloadVector*>(input);
        // The local chunk is read straight from `input` during the reduce, so only peers receive a copy.
        for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
            for (int32_t step = 1; step < world_size; ++step) {
                const int32_t destination_rank = (rank + step) % world_size;
                const int64_t chunk_start = static_cast<int64_t>(destination_rank) * chunk_vectors;
                auto* destination = reinterpret_cast<PayloadVector*>(peer_inbox(destination_rank, rank));
                store_remote_vector(destination + vector, source[chunk_start + vector]);
            }
        }
        flush_ugm_sys_release();
    }

    void reduce_and_push(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        auto* output_vectors = reinterpret_cast<PayloadVector*>(output);
        const int64_t rank_chunk_start = static_cast<int64_t>(rank) * chunk_vectors;

        for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
            float sums[kElementsPerVector] = {};
            for (int32_t source_rank = 0; source_rank < world_size; ++source_rank) {
                const auto* source = source_rank == rank ? reinterpret_cast<const PayloadVector*>(input) + rank_chunk_start
                                                         : reinterpret_cast<const PayloadVector*>(local_inbox(source_rank));
                const PayloadVector packed = source[vector];
                scalar_t values[kElementsPerVector];
                __builtin_memcpy(values, &packed, sizeof(packed));
#pragma unroll
                for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                    sums[lane] += static_cast<float>(values[lane]);
                }
            }

            scalar_t reduced[kElementsPerVector];
#pragma unroll
            for (int32_t lane = 0; lane < kElementsPerVector; ++lane) {
                reduced[lane] = static_cast<scalar_t>(sums[lane]);
            }
            PayloadVector packed;
            __builtin_memcpy(&packed, reduced, sizeof(packed));
            output_vectors[rank_chunk_start + vector] = packed;
            for (int32_t destination_rank = 0; destination_rank < world_size; ++destination_rank) {
                if (destination_rank == rank) {
                    continue;
                }
                auto* destination = reinterpret_cast<PayloadVector*>(peer_gather(destination_rank, rank));
                store_remote_vector(destination + vector, packed);
            }
        }
        flush_ugm_sys_release();
    }

    void gather_output(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        auto* destination = reinterpret_cast<PayloadVector*>(output);
        for (int32_t chunk = 0; chunk < world_size; ++chunk) {
            if (chunk == rank) {
                continue;
            }
            const int64_t chunk_start = static_cast<int64_t>(chunk) * chunk_vectors;
            const auto* source = reinterpret_cast<const PayloadVector*>(local_gather(chunk));
            for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
                destination[chunk_start + vector] = source[vector];
            }
        }
    }

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));

        push_input_chunks(vector_index, vector_stride);
        ready_barrier(item, 0);
        reduce_and_push(vector_index, vector_stride);
        ready_barrier(item, 1);
        gather_output(vector_index, vector_stride);
    }
};

// Two-shot all-reduce whose tag and A/B slot come from a device-side per-work-group
// counter, so the kernel arguments stay constant across XPU graph replays.
template <typename scalar_t>
struct GraphIterationTwoShotAllReduceKernel {
    TwoShotAllReduceKernel<scalar_t> payload;
    int64_t* iteration_state;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t work_group = static_cast<int32_t>(item.get_group(0));
        auto current = payload;
        auto* iteration_flag = iteration_state + work_group * kGraphIterationStride;
        current.tag = static_cast<uint32_t>(*iteration_flag);
        current.buffer_slot = static_cast<int32_t>((current.tag - 1) % kBufferSlots);
        current(item);

        // The final ready barrier orders every work-item's tag read before this update.
        if (item.get_local_id(0) == 0) {
            *iteration_flag = static_cast<int64_t>(current.tag) + 1;
        }
    }
};

// ---------------------------------------------------------------------------------------------
// 8-rank hierarchical all-reduce (two sockets x 4 GPUs: ranks 0-3 and 4-7).
//
// Flat one-shot/two-shot collapse once a GPU writes to >= 3 GPUs on the other socket at the same
// time. These kernels reduce within each socket first and exchange partial sums with a single
// cross-socket partner (rank ^ 4), so every GPU has exactly one cross-socket peer.
// ---------------------------------------------------------------------------------------------
constexpr int32_t kHier8WorldSize = 8;
constexpr int32_t kHier8LocalSize = kHier8WorldSize / 2;
// Signal regions (world_size * kMaxWorkGroups uint32 each) after the flat one-shot (0-1) and two-shot (2-5) regions.
constexpr int32_t kHier8OneShotPhases = 2;
constexpr int32_t kHier8OneShotRegion = kBufferSlots + kBufferSlots * 2;
constexpr int32_t kHier8TwoShotPhases = 3;
constexpr int32_t kHier8TwoShotRegion = kHier8OneShotRegion + kBufferSlots * kHier8OneShotPhases;

inline int32_t hier8_partner(int32_t rank) {
    return rank ^ kHier8LocalSize;
}

inline bool hier8_same_socket(int32_t peer, int32_t rank) {
    return peer / kHier8LocalSize == rank / kHier8LocalSize;
}

// Per-work-group ready barrier with either the socket peers (`cross == false`) or the partner rank.
inline void hier8_ready_barrier(sycl::nd_item<1> item, const int64_t* signal_pads, int32_t rank, int32_t region, uint32_t tag, bool cross) {
    const int32_t work_group = static_cast<int32_t>(item.get_group(0));
    const int32_t local_id = static_cast<int32_t>(item.get_local_id(0));
    const int64_t region_offset = static_cast<int64_t>(region) * kHier8WorldSize * kMaxWorkGroups;
    const bool is_peer =
        local_id < kHier8WorldSize && local_id != rank && (cross ? local_id == hier8_partner(rank) : hier8_same_socket(local_id, rank));

    item.barrier(sycl::access::fence_space::local_space);
    if (is_peer) {
        auto* peer_pad = reinterpret_cast<uint32_t*>(signal_pads[local_id]);
        store_signal_sys<kSubgroupSize>(peer_pad + region_offset + static_cast<int64_t>(rank) * kMaxWorkGroups + work_group, tag);
        auto* local_pad = reinterpret_cast<uint32_t*>(signal_pads[rank]);
        wait_eq_sys<kSubgroupSize>(local_pad + region_offset + static_cast<int64_t>(local_id) * kMaxWorkGroups + work_group, tag);
    }
    item.barrier(sycl::access::fence_space::global_and_local);
    invalidate_once_per_group(item);
}

template <typename scalar_t, int32_t kLanes>
inline PayloadVector pack_sums(const float (&sums)[kLanes]) {
    scalar_t reduced[kLanes];
#pragma unroll
    for (int32_t lane = 0; lane < kLanes; ++lane) {
        reduced[lane] = static_cast<scalar_t>(sums[lane]);
    }
    PayloadVector packed;
    __builtin_memcpy(&packed, reduced, sizeof(packed));
    return packed;
}

template <typename scalar_t, int32_t kLanes>
inline void accumulate(float (&sums)[kLanes], const PayloadVector& packed) {
    scalar_t values[kLanes];
    __builtin_memcpy(values, &packed, sizeof(packed));
#pragma unroll
    for (int32_t lane = 0; lane < kLanes; ++lane) {
        sums[lane] += static_cast<float>(values[lane]);
    }
}

// Hierarchical one-shot: push the full input to the 3 socket peers, reduce the socket partial,
// swap partials with the partner, add. Uses the flat one-shot inbox layout; the partner's
// partial lands in inbox[partner], which is otherwise unused.
template <typename scalar_t>
struct Hier8OneShotAllReduceKernel {
    const scalar_t* input;
    const int64_t* rank_buffers;
    const int64_t* signal_pads;
    scalar_t* local_buffer;
    scalar_t* output;
    int64_t numel;
    int64_t inbox_stride;
    int64_t slot_stride;
    int32_t rank;
    int32_t buffer_slot;
    uint32_t tag;

    static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

    inline scalar_t* peer_inbox(int32_t peer, int32_t source) const {
        auto* base = reinterpret_cast<scalar_t*>(rank_buffers[peer]);
        return base + static_cast<int64_t>(buffer_slot) * slot_stride + static_cast<int64_t>(source) * inbox_stride;
    }

    inline const scalar_t* local_inbox(int32_t source) const {
        return local_buffer + static_cast<int64_t>(buffer_slot) * slot_stride + static_cast<int64_t>(source) * inbox_stride;
    }

    inline const scalar_t* contribution(int32_t source) const { return source == rank ? input : local_inbox(source); }

    inline int32_t socket_base() const { return rank & ~(kHier8LocalSize - 1); }

    // Phase 1: push the input to the other ranks of this socket only.
    void push_local(int64_t vector_index, int64_t vector_stride) const {
        const int64_t vector_count = numel / kElementsPerVector;
        const int64_t tail_start = vector_count * kElementsPerVector;
        const int32_t me = rank % kHier8LocalSize;
        for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
            const int64_t offset = vector * kElementsPerVector;
            const auto value = *reinterpret_cast<const PayloadVector*>(input + offset);
#pragma unroll
            for (int32_t step = 1; step < kHier8LocalSize; ++step) {
                const int32_t destination_rank = socket_base() + (me + step) % kHier8LocalSize;
                store_remote_vector(reinterpret_cast<PayloadVector*>(peer_inbox(destination_rank, rank) + offset), value);
            }
        }
        for (int64_t offset = tail_start + vector_index; offset < numel; offset += vector_stride) {
            const scalar_t value = input[offset];
            for (int32_t step = 1; step < kHier8LocalSize; ++step) {
                peer_inbox(socket_base() + (me + step) % kHier8LocalSize, rank)[offset] = value;
            }
        }
        flush_ugm_sys_release();
    }

    // Phase 2: sum the socket's inputs in rank order (identical on every rank of the socket), keep the
    // partial in `output`, and send it to the partner: the only cross-socket traffic.
    void reduce_local(int64_t vector_index, int64_t vector_stride) const {
        const int64_t vector_count = numel / kElementsPerVector;
        const int64_t tail_start = vector_count * kElementsPerVector;
        const int32_t partner = hier8_partner(rank);
        for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
            const int64_t offset = vector * kElementsPerVector;
            float sums[kElementsPerVector] = {};
#pragma unroll
            for (int32_t source = 0; source < kHier8LocalSize; ++source) {
                accumulate<scalar_t>(sums, *reinterpret_cast<const PayloadVector*>(contribution(socket_base() + source) + offset));
            }
            const PayloadVector packed = pack_sums<scalar_t>(sums);
            *reinterpret_cast<PayloadVector*>(output + offset) = packed;
            store_remote_vector(reinterpret_cast<PayloadVector*>(peer_inbox(partner, rank) + offset), packed);
        }
        for (int64_t offset = tail_start + vector_index; offset < numel; offset += vector_stride) {
            float sum = 0.0f;
            for (int32_t source = 0; source < kHier8LocalSize; ++source) {
                sum += static_cast<float>(contribution(socket_base() + source)[offset]);
            }
            output[offset] = static_cast<scalar_t>(sum);
            peer_inbox(partner, rank)[offset] = output[offset];
        }
        flush_ugm_sys_release();
    }

    // Phase 3: add the partner socket's partial; both sockets compute the same a + b.
    void combine(int64_t vector_index, int64_t vector_stride) const {
        const int64_t vector_count = numel / kElementsPerVector;
        const int64_t tail_start = vector_count * kElementsPerVector;
        const scalar_t* remote = local_inbox(hier8_partner(rank));
        for (int64_t vector = vector_index; vector < vector_count; vector += vector_stride) {
            const int64_t offset = vector * kElementsPerVector;
            float sums[kElementsPerVector] = {};
            accumulate<scalar_t>(sums, *reinterpret_cast<const PayloadVector*>(output + offset));
            accumulate<scalar_t>(sums, *reinterpret_cast<const PayloadVector*>(remote + offset));
            *reinterpret_cast<PayloadVector*>(output + offset) = pack_sums<scalar_t>(sums);
        }
        for (int64_t offset = tail_start + vector_index; offset < numel; offset += vector_stride) {
            output[offset] = static_cast<scalar_t>(static_cast<float>(output[offset]) + static_cast<float>(remote[offset]));
        }
    }

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));
        const int32_t region = kHier8OneShotRegion + buffer_slot * kHier8OneShotPhases;

        push_local(vector_index, vector_stride);
        hier8_ready_barrier(item, signal_pads, rank, region, tag, false);
        reduce_local(vector_index, vector_stride);
        hier8_ready_barrier(item, signal_pads, rank, region + 1, tag, true);
        combine(vector_index, vector_stride);
    }
};

// Hierarchical two-shot. Rank r (local index i) owns global chunks i and i + 4, shared with its partner.
// Slot layout, in chunks: inbox[local_source][half] (8), cross[half] (2), gather[local_source][half] (8).
template <typename scalar_t>
struct Hier8TwoShotAllReduceKernel {
    const scalar_t* input;
    const int64_t* rank_buffers;
    const int64_t* signal_pads;
    scalar_t* local_buffer;
    scalar_t* output;
    int64_t chunk_numel;
    int64_t slot_stride;
    int32_t rank;
    int32_t buffer_slot;
    uint32_t tag;

    static constexpr int32_t kElementsPerVector = kVectorBytes / sizeof(scalar_t);

    inline scalar_t* peer_slot_base(int32_t peer) const {
        return reinterpret_cast<scalar_t*>(rank_buffers[peer]) + static_cast<int64_t>(buffer_slot) * slot_stride;
    }

    inline scalar_t* local_slot_base() const { return local_buffer + static_cast<int64_t>(buffer_slot) * slot_stride; }

    inline int32_t local_index() const { return rank % kHier8LocalSize; }

    inline int32_t socket_base() const { return rank - local_index(); }

    inline int64_t inbox_offset(int32_t source_local, int32_t half) const {
        return static_cast<int64_t>(source_local * 2 + half) * chunk_numel;
    }

    inline int64_t cross_offset(int32_t half) const { return static_cast<int64_t>(kHier8WorldSize + half) * chunk_numel; }

    inline int64_t gather_offset(int32_t source_local, int32_t half) const {
        return static_cast<int64_t>(kHier8WorldSize + 2 + source_local * 2 + half) * chunk_numel;
    }

    // Phase 1: send each socket peer the two chunks it reduces (its own and its partner's).
    void push_local(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        const auto* source = reinterpret_cast<const PayloadVector*>(input);
        const int32_t me = local_index();
        for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
#pragma unroll
            for (int32_t step = 1; step < kHier8LocalSize; ++step) {
                const int32_t peer_local = (me + step) % kHier8LocalSize;
                scalar_t* peer_base = peer_slot_base(socket_base() + peer_local);
#pragma unroll
                for (int32_t half = 0; half < 2; ++half) {
                    const int64_t chunk = peer_local + half * kHier8LocalSize;
                    auto* destination = reinterpret_cast<PayloadVector*>(peer_base + inbox_offset(me, half));
                    store_remote_vector(destination + vector, source[chunk * chunk_vectors + vector]);
                }
            }
        }
        flush_ugm_sys_release();
    }

    // Phase 2: reduce the socket partials of both owned chunks into `output` and send them to the partner.
    void reduce_local(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        const auto* source = reinterpret_cast<const PayloadVector*>(input);
        auto* output_vectors = reinterpret_cast<PayloadVector*>(output);
        const int32_t me = local_index();
        scalar_t* partner_base = peer_slot_base(hier8_partner(rank));
        for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
#pragma unroll
            for (int32_t half = 0; half < 2; ++half) {
                const int64_t chunk_vector = (me + half * kHier8LocalSize) * chunk_vectors + vector;
                float sums[kElementsPerVector] = {};
#pragma unroll
                for (int32_t source_local = 0; source_local < kHier8LocalSize; ++source_local) {
                    accumulate<scalar_t>(sums,
                                         source_local == me ? source[chunk_vector]
                                                            : reinterpret_cast<const PayloadVector*>(
                                                                  local_slot_base() + inbox_offset(source_local, half))[vector]);
                }
                const PayloadVector packed = pack_sums<scalar_t>(sums);
                output_vectors[chunk_vector] = packed;
                store_remote_vector(reinterpret_cast<PayloadVector*>(partner_base + cross_offset(half)) + vector, packed);
            }
        }
        flush_ugm_sys_release();
    }

    // Phase 3: add the partner's partial (both partners compute the same a + b) and send the final
    // chunks to the socket peers.
    void combine_and_push(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        auto* output_vectors = reinterpret_cast<PayloadVector*>(output);
        const int32_t me = local_index();
        for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
#pragma unroll
            for (int32_t half = 0; half < 2; ++half) {
                const int64_t chunk_vector = (me + half * kHier8LocalSize) * chunk_vectors + vector;
                float sums[kElementsPerVector] = {};
                accumulate<scalar_t>(sums, output_vectors[chunk_vector]);
                accumulate<scalar_t>(sums, reinterpret_cast<const PayloadVector*>(local_slot_base() + cross_offset(half))[vector]);
                const PayloadVector packed = pack_sums<scalar_t>(sums);
                output_vectors[chunk_vector] = packed;
#pragma unroll
                for (int32_t step = 1; step < kHier8LocalSize; ++step) {
                    const int32_t peer_local = (me + step) % kHier8LocalSize;
                    auto* destination =
                        reinterpret_cast<PayloadVector*>(peer_slot_base(socket_base() + peer_local) + gather_offset(me, half));
                    store_remote_vector(destination + vector, packed);
                }
            }
        }
        flush_ugm_sys_release();
    }

    // Phase 4: copy the socket peers' final chunks into `output`.
    void gather_output(int64_t vector_index, int64_t vector_stride) const {
        const int64_t chunk_vectors = chunk_numel / kElementsPerVector;
        auto* output_vectors = reinterpret_cast<PayloadVector*>(output);
        const int32_t me = local_index();
        for (int32_t source_local = 0; source_local < kHier8LocalSize; ++source_local) {
            if (source_local == me) {
                continue;
            }
            for (int32_t half = 0; half < 2; ++half) {
                const int64_t chunk_start = (source_local + half * kHier8LocalSize) * chunk_vectors;
                const auto* source = reinterpret_cast<const PayloadVector*>(local_slot_base() + gather_offset(source_local, half));
                for (int64_t vector = vector_index; vector < chunk_vectors; vector += vector_stride) {
                    output_vectors[chunk_start + vector] = source[vector];
                }
            }
        }
    }

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        const int64_t vector_index = static_cast<int64_t>(item.get_global_id(0));
        const int64_t vector_stride = static_cast<int64_t>(item.get_global_range(0));
        const int32_t region = kHier8TwoShotRegion + buffer_slot * kHier8TwoShotPhases;

        push_local(vector_index, vector_stride);
        hier8_ready_barrier(item, signal_pads, rank, region, tag, false);
        reduce_local(vector_index, vector_stride);
        hier8_ready_barrier(item, signal_pads, rank, region + 1, tag, true);
        combine_and_push(vector_index, vector_stride);
        hier8_ready_barrier(item, signal_pads, rank, region + 2, tag, false);
        gather_output(vector_index, vector_stride);
    }
};

// Tag and A/B slot come from a device-side per-work-group counter, so the kernel arguments
// stay constant across XPU graph replays.
template <typename Kernel>
struct GraphIterationHier8Kernel {
    Kernel payload;
    int64_t* iteration_state;

    [[sycl::reqd_sub_group_size(kSubgroupSize)]] void operator()(sycl::nd_item<1> item) const {
        auto current = payload;
        auto* iteration_flag = iteration_state + item.get_group(0) * kGraphIterationStride;
        current.tag = static_cast<uint32_t>(*iteration_flag);
        current.buffer_slot = static_cast<int32_t>((current.tag - 1) % kBufferSlots);
        current(item);

        // The ready barriers order every work-item's tag read before this update.
        if (item.get_local_id(0) == 0) {
            *iteration_flag = static_cast<int64_t>(current.tag) + 1;
        }
    }
};

void validate_common(const char* op_name,
                     const at::Tensor& input,
                     const at::Tensor& rank_buffers,
                     const at::Tensor& signal_pads,
                     const at::Tensor& local_buffer,
                     const at::Tensor& output,
                     int64_t rank,
                     int64_t world_size,
                     int64_t iteration) {
    TORCH_CHECK(input.device().is_xpu(), op_name, ": input must be an XPU tensor");
    TORCH_CHECK(input.is_contiguous(), op_name, ": input must be contiguous");
    TORCH_CHECK(output.device() == input.device(), op_name, ": input and output must be on the same device");
    TORCH_CHECK(output.is_contiguous(), op_name, ": output must be contiguous");
    TORCH_CHECK(output.scalar_type() == input.scalar_type(), op_name, ": input and output must have the same dtype");
    TORCH_CHECK(local_buffer.device() == input.device(), op_name, ": local_buffer must be on the input device");
    TORCH_CHECK(local_buffer.is_contiguous(), op_name, ": local_buffer must be contiguous");
    TORCH_CHECK(local_buffer.scalar_type() == input.scalar_type(), op_name, ": local_buffer must have the input dtype");
    TORCH_CHECK(rank_buffers.device() == input.device(), op_name, ": rank_buffers must be on the input device");
    TORCH_CHECK(rank_buffers.scalar_type() == at::kLong && rank_buffers.dim() == 1 && rank_buffers.numel() == world_size,
                op_name,
                ": rank_buffers must be a 1D int64 tensor with world_size entries");
    TORCH_CHECK(signal_pads.device() == input.device(), op_name, ": signal_pads must be on the input device");
    TORCH_CHECK(signal_pads.scalar_type() == at::kLong && signal_pads.dim() == 1 && signal_pads.numel() == world_size,
                op_name,
                ": signal_pads must be a 1D int64 tensor with world_size entries");
    TORCH_CHECK(rank >= 0 && rank < world_size, op_name, ": rank must be in [0, world_size)");
    TORCH_CHECK(world_size > 0 && world_size <= kThreads, op_name, ": world_size must be in [1, 256]");
    TORCH_CHECK(iteration > 0 && iteration <= std::numeric_limits<uint32_t>::max(), op_name, ": iteration must be in [1, 2^32 - 1]");
}

template <typename scalar_t, bool use_iteration = false>
void launch_graph_all_reduce_typed(const at::Tensor& input,
                                   const at::Tensor& rank_buffers,
                                   const at::Tensor& signal_pads,
                                   at::Tensor local_buffer,
                                   at::Tensor output,
                                   int64_t rank,
                                   int64_t world_size,
                                   sycl::queue& queue,
                                   int64_t* iteration_state = nullptr) {
    constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
    const int64_t inbox_stride = round_up(input.numel(), elements_per_vector);
    const int64_t slot_stride = inbox_stride * world_size;
    constexpr int32_t slots = use_iteration ? kBufferSlots : 1;
    TORCH_CHECK(local_buffer.numel() >= slot_stride * slots, "graph_all_reduce: symmetric inbox is too small");
    const auto launch = all_reduce_launch_config(input.numel(), input.numel(), elements_per_vector, world_size, queue);
    const int32_t groups = launch.groups;
    auto payload = OneShotPushKernel<scalar_t, OneShotKind::AllReduce>{input.data_ptr<scalar_t>(),
                                                                       rank_buffers.data_ptr<int64_t>(),
                                                                       signal_pads.data_ptr<int64_t>(),
                                                                       local_buffer.data_ptr<scalar_t>(),
                                                                       output.data_ptr<scalar_t>(),
                                                                       0,
                                                                       input.numel(),
                                                                       inbox_stride,
                                                                       slot_stride,
                                                                       static_cast<int32_t>(rank),
                                                                       static_cast<int32_t>(world_size),
                                                                       groups,
                                                                       0,
                                                                       0};
    if constexpr (use_iteration) {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads),
                           sycl::range<1>(launch.threads),
                           queue,
                           GraphIterationAllReduceKernel<scalar_t>{payload, iteration_state});
    } else {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads),
                           sycl::range<1>(launch.threads),
                           queue,
                           GraphAllReduceKernel<scalar_t>{payload});
    }
}

template <bool use_iteration>
at::Tensor launch_graph_all_reduce(const at::Tensor& input,
                                   const at::Tensor& rank_buffers,
                                   const at::Tensor& signal_pads,
                                   at::Tensor local_buffer,
                                   at::Tensor output,
                                   int64_t rank,
                                   int64_t world_size,
                                   const at::Tensor& iteration_state = {}) {
    constexpr const char* op_name = use_iteration ? "one_shot_all_reduce_out_of_place_graph_ab" : "one_shot_all_reduce_out_of_place_graph";
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1);
    TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");
    TORCH_CHECK(output.data_ptr() != input.data_ptr(), op_name, ": output must not alias input");
    if constexpr (use_iteration) {
        TORCH_CHECK(iteration_state.device() == input.device() && iteration_state.scalar_type() == at::kLong &&
                        iteration_state.is_contiguous() && iteration_state.numel() == kMaxWorkGroups * kGraphIterationStride,
                    op_name,
                    ": iteration_state must be a contiguous int64 tensor on the input device with 2048 elements");
    }
    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), op_name, [&]() {
        TORCH_CHECK(input.scalar_type() != at::kDouble, op_name, ": float64 is not supported");
        launch_graph_all_reduce_typed<scalar_t, use_iteration>(input,
                                                               rank_buffers,
                                                               signal_pads,
                                                               local_buffer,
                                                               output,
                                                               rank,
                                                               world_size,
                                                               queue,
                                                               use_iteration ? iteration_state.data_ptr<int64_t>() : nullptr);
    });
    return output;
}

template <typename scalar_t>
void launch_single_signal_all_reduce_typed(const at::Tensor& input,
                                           const at::Tensor& rank_buffers,
                                           const at::Tensor& signal_pads,
                                           at::Tensor local_buffer,
                                           at::Tensor output,
                                           int64_t rank,
                                           int64_t world_size,
                                           sycl::queue& queue,
                                           int64_t* iteration_state) {
    constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
    const int64_t inbox_stride = round_up(input.numel(), elements_per_vector);
    const int64_t slot_stride = inbox_stride * world_size;
    TORCH_CHECK(local_buffer.numel() >= slot_stride * kBufferSlots, "graph_all_reduce: symmetric inbox is too small");
    const auto launch = all_reduce_launch_config(input.numel(), input.numel(), elements_per_vector, world_size, queue, true);
    auto payload = OneShotPushKernel<scalar_t, OneShotKind::AllReduce>{input.data_ptr<scalar_t>(),
                                                                       rank_buffers.data_ptr<int64_t>(),
                                                                       signal_pads.data_ptr<int64_t>(),
                                                                       local_buffer.data_ptr<scalar_t>(),
                                                                       output.data_ptr<scalar_t>(),
                                                                       input.numel(),
                                                                       input.numel(),
                                                                       inbox_stride,
                                                                       slot_stride,
                                                                       static_cast<int32_t>(rank),
                                                                       static_cast<int32_t>(world_size),
                                                                       launch.groups,
                                                                       0,
                                                                       0};
    sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(launch.groups) * launch.threads),
                       sycl::range<1>(launch.threads),
                       queue,
                       GraphIterationAllReduceKernel<scalar_t, true>{payload, iteration_state});
}

at::Tensor one_shot_all_reduce_out_of_place_graph_ab(const at::Tensor& input,
                                                     const at::Tensor& rank_buffers,
                                                     const at::Tensor& signal_pads,
                                                     at::Tensor local_buffer,
                                                     at::Tensor output,
                                                     int64_t rank,
                                                     int64_t world_size,
                                                     const at::Tensor& iteration_state,
                                                     bool single_signal) {
    if (!single_signal) {
        return launch_graph_all_reduce<true>(input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration_state);
    }
    constexpr const char* op_name = "one_shot_all_reduce_out_of_place_graph_ab";
    // Only measured and tested on two ranks so far.
    TORCH_CHECK(world_size == 2, op_name, ": single_signal supports only two ranks");
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1);
    TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");
    TORCH_CHECK(output.data_ptr() != input.data_ptr(), op_name, ": output must not alias input");
    TORCH_CHECK(iteration_state.device() == input.device() && iteration_state.scalar_type() == at::kLong &&
                    iteration_state.is_contiguous() && iteration_state.numel() == kMaxWorkGroups * kGraphIterationStride,
                op_name,
                ": iteration_state must be a contiguous int64 tensor on the input device with 2048 elements");
    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), op_name, [&]() {
        TORCH_CHECK(input.scalar_type() != at::kDouble, op_name, ": float64 is not supported");
        launch_single_signal_all_reduce_typed<scalar_t>(
            input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, queue, iteration_state.data_ptr<int64_t>());
    });
    return output;
}

at::Tensor one_shot_all_reduce_out_of_place_graph(const at::Tensor& input,
                                                  const at::Tensor& rank_buffers,
                                                  const at::Tensor& signal_pads,
                                                  at::Tensor local_buffer,
                                                  at::Tensor output,
                                                  int64_t rank,
                                                  int64_t world_size) {
    return launch_graph_all_reduce<false>(input, rank_buffers, signal_pads, local_buffer, output, rank, world_size);
}

template <typename scalar_t, OneShotKind kind, bool variable = false>
void launch_typed(const at::Tensor& input,
                  const at::Tensor& rank_buffers,
                  const at::Tensor& signal_pads,
                  at::Tensor local_buffer,
                  at::Tensor output,
                  int64_t work_numel,
                  int64_t rank,
                  int64_t world_size,
                  int64_t iteration,
                  sycl::queue& queue,
                  const std::array<int64_t, kThreads + 1>& offsets = {},
                  int64_t* iteration_state = nullptr,
                  const int64_t* device_offsets = nullptr) {
    constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
    // Keep gather/scatter slots disjoint across consecutive calls, even when
    // split sizes, dtype, or work-group counts change within an allocation.
    const int64_t inbox_stride = kind != OneShotKind::AllReduce
        ? local_buffer.numel() / (kBufferSlots * world_size * elements_per_vector) * elements_per_vector
        : round_up(work_numel, elements_per_vector);
    const int64_t slot_stride = inbox_stride * world_size;
    TORCH_CHECK(inbox_stride >= work_numel, "one_shot_collective: symmetric inbox is too small");
    TORCH_CHECK(local_buffer.numel() >= slot_stride * kBufferSlots, "one_shot_collective: symmetric inbox is too small");

    auto launch = LaunchConfig{work_group_count(work_numel, elements_per_vector), kThreads};
    if constexpr (kind != OneShotKind::AllReduce) {
        launch.groups = std::min(launch.groups, kSingleSignalMaxGroups);
    }
    if constexpr (variable) {
        launch.groups = all_reduce_env("DEEPSYMM_VARIABLE_NUM_WG", launch.groups, kMaxWorkGroups);
    }
    if constexpr (kind == OneShotKind::AllReduce) {
        launch = all_reduce_launch_config(input.numel(), work_numel, elements_per_vector, world_size, queue);
    }
    const bool single_signal = kind != OneShotKind::AllReduce && launch.groups > 4 && launch.groups <= kSingleSignalMaxGroups;
    const int32_t groups = launch.groups;
    const int32_t buffer_slot = static_cast<int32_t>((iteration - 1) % kBufferSlots);
    auto kernel = OneShotPushKernel<scalar_t, kind>{input.data_ptr<scalar_t>(),
                                                    rank_buffers.data_ptr<int64_t>(),
                                                    signal_pads.data_ptr<int64_t>(),
                                                    local_buffer.data_ptr<scalar_t>(),
                                                    output.data_ptr<scalar_t>(),
                                                    kind == OneShotKind::ReduceScatter ? (variable ? offsets[rank] : rank * work_numel) : 0,
                                                    work_numel,
                                                    inbox_stride,
                                                    slot_stride,
                                                    static_cast<int32_t>(rank),
                                                    static_cast<int32_t>(world_size),
                                                    kind != OneShotKind::AllReduce && !single_signal ? kMaxWorkGroups : groups,
                                                    buffer_slot,
                                                    static_cast<uint32_t>(iteration)};
    auto submit_kernel = [&](auto work) {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads),
                           sycl::range<1>(launch.threads),
                           queue,
                           GraphIterationCollectiveKernel<decltype(work)>{work, iteration_state});
    };
    if constexpr (variable) {
        auto submit = [&](auto metadata) {
            if constexpr (kind == OneShotKind::AllGather) {
                if (world_size > 2 && groups <= kSingleSignalMaxGroups && work_numel == output.numel() && output.nbytes() >= 512 * 1024) {
                    submit_kernel(VariableRingAllGatherKernel<scalar_t, decltype(metadata)>{kernel, metadata});
                    return;
                }
            }
            submit_kernel(OneShotVariablePushKernel<scalar_t, kind, decltype(metadata)>{kernel, metadata, single_signal});
        };
        // Inline common group sizes; 256 int64 offsets exceed the device's
        // 2048-byte kernel-argument limit, so larger groups use device metadata.
        if (world_size <= 16) {
            std::array<int64_t, 17> inline_offsets{};
            std::copy_n(offsets.begin(), world_size + 1, inline_offsets.begin());
            submit(inline_offsets);
        } else {
            submit(device_offsets);
        }
    } else if constexpr (kind != OneShotKind::AllReduce) {
        if (single_signal) {
            submit_kernel(SingleSignalCollectiveKernel<scalar_t, kind>{kernel});
        } else {
            submit_kernel(SingleSignalCollectiveKernel<scalar_t, kind, false>{kernel});
        }
    } else {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads), sycl::range<1>(launch.threads), queue, kernel);
    }
}

template <OneShotKind kind, bool variable = false>
at::Tensor launch_one_shot(const char* op_name,
                           const at::Tensor& input,
                           const at::Tensor& rank_buffers,
                           const at::Tensor& signal_pads,
                           at::Tensor local_buffer,
                           at::Tensor output,
                           int64_t rank,
                           int64_t world_size,
                           int64_t iteration,
                           at::IntArrayRef split_sizes = {},
                           const at::Tensor& iteration_state = {},
                           const at::Tensor& device_offsets = {}) {
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration);

    int64_t work_numel = input.numel();
    std::array<int64_t, kThreads + 1> offsets{};
    if constexpr (variable) {
        TORCH_CHECK(input.dim() > 0 && output.dim() == input.dim(), op_name, ": input and output must have the same positive rank");
        TORCH_CHECK(input.sizes().slice(1) == output.sizes().slice(1), op_name, ": trailing dimensions must match");
        TORCH_CHECK(split_sizes.size() == world_size, op_name, ": split_sizes must have world_size entries");
        int64_t row_numel = 1;
        for (int64_t dim = 1; dim < input.dim(); ++dim) {
            row_numel *= input.size(dim);
        }
        int64_t total_rows = 0;
        work_numel = 0;
        for (int64_t peer = 0; peer < world_size; ++peer) {
            const int64_t rows = split_sizes[peer];
            TORCH_CHECK(rows >= 0 && rows <= std::numeric_limits<int64_t>::max() - total_rows,
                        op_name,
                        ": split_sizes must be non-negative and their sum must fit in int64");
            total_rows += rows;
            TORCH_CHECK(row_numel == 0 || total_rows <= std::numeric_limits<int64_t>::max() / row_numel,
                        op_name,
                        ": split_sizes element count overflows int64");
            offsets[peer + 1] = total_rows * row_numel;
            work_numel = std::max(work_numel, rows * row_numel);
        }
        if constexpr (kind == OneShotKind::AllGather) {
            TORCH_CHECK(
                input.size(0) == split_sizes[rank] && output.size(0) == total_rows, op_name, ": dimension zero must match split_sizes");
        } else {
            TORCH_CHECK(
                input.size(0) == total_rows && output.size(0) == split_sizes[rank], op_name, ": dimension zero must match split_sizes");
        }
    } else if constexpr (kind == OneShotKind::AllGather) {
        TORCH_CHECK(output.numel() == input.numel() * world_size, op_name, ": output.numel() must equal input.numel() * world_size");
    } else if constexpr (kind == OneShotKind::ReduceScatter) {
        TORCH_CHECK(input.numel() % world_size == 0, op_name, ": input.numel() must be divisible by world_size");
        work_numel = input.numel() / world_size;
        TORCH_CHECK(output.numel() == work_numel, op_name, ": output.numel() must equal input.numel() / world_size");
    } else {
        TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");
    }

    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    int64_t* state = nullptr;
    const int64_t* metadata = nullptr;
    if constexpr (kind != OneShotKind::AllReduce) {
        TORCH_CHECK(iteration_state.defined() && iteration_state.device() == input.device() && iteration_state.scalar_type() == at::kLong &&
                        iteration_state.is_contiguous() && iteration_state.numel() == kMaxWorkGroups * kGraphIterationStride,
                    op_name,
                    ": iteration_state must be a contiguous int64 tensor on the input device with 2048 elements");
        state = iteration_state.data_ptr<int64_t>();
        if constexpr (variable) {
            if (world_size > 16) {
                TORCH_CHECK(device_offsets.defined() && device_offsets.device() == input.device() &&
                                device_offsets.scalar_type() == at::kLong && device_offsets.is_contiguous() &&
                                device_offsets.numel() == world_size + 1,
                            op_name,
                            ": device_offsets must be a contiguous int64 tensor on the input device with world_size + 1 elements");
                metadata = device_offsets.data_ptr<int64_t>();
            }
        }
    }

    auto launch_for_dtype = [&]<typename scalar_t>() {
        launch_typed<scalar_t, kind, variable>(input,
                                               rank_buffers,
                                               signal_pads,
                                               local_buffer,
                                               output,
                                               work_numel,
                                               rank,
                                               world_size,
                                               iteration,
                                               queue,
                                               offsets,
                                               state,
                                               metadata);
    };
    AT_DISPATCH_SWITCH(input.scalar_type(),
                       "one_shot_collective",
                       AT_DISPATCH_CASE(at::kBFloat16, [&]() { launch_for_dtype.template operator()<scalar_t>(); });
                       AT_DISPATCH_CASE(at::kHalf, [&]() { launch_for_dtype.template operator()<scalar_t>(); });
                       AT_DISPATCH_CASE(at::kFloat, [&]() { launch_for_dtype.template operator()<scalar_t>(); });
                       AT_DISPATCH_CASE(at::kFloat8_e4m3fn,
                                        [&]() {
                                            TORCH_CHECK(kind == OneShotKind::AllGather, op_name, ": FP8 is only supported by all-gather");
                                            launch_for_dtype.template operator()<scalar_t>();
                                        });
                       AT_DISPATCH_CASE(at::kInt,
                                        [&]() {
                                            if constexpr (kind == OneShotKind::AllGather) {
                                                launch_for_dtype.template operator()<scalar_t>();
                                            } else {
                                                TORCH_CHECK(false, op_name, ": integer dtypes are only supported by all-gather");
                                            }
                                        });
                       AT_DISPATCH_CASE(at::kShort,
                                        [&]() {
                                            if constexpr (kind == OneShotKind::AllGather) {
                                                launch_for_dtype.template operator()<scalar_t>();
                                            } else {
                                                TORCH_CHECK(false, op_name, ": integer dtypes are only supported by all-gather");
                                            }
                                        });
                       AT_DISPATCH_CASE(at::kChar,
                                        [&]() {
                                            if constexpr (kind == OneShotKind::AllGather) {
                                                launch_for_dtype.template operator()<scalar_t>();
                                            } else {
                                                TORCH_CHECK(false, op_name, ": integer dtypes are only supported by all-gather");
                                            }
                                        });
                       AT_DISPATCH_CASE(at::kFloat8_e5m2, [&]() {
                           TORCH_CHECK(kind == OneShotKind::AllGather, op_name, ": FP8 is only supported by all-gather");
                           launch_for_dtype.template operator()<scalar_t>();
                       }));
    return output;
}

template <typename scalar_t, bool use_iteration = false>
void launch_two_shot_typed(const at::Tensor& input,
                           const at::Tensor& rank_buffers,
                           const at::Tensor& signal_pads,
                           at::Tensor local_buffer,
                           at::Tensor output,
                           int64_t rank,
                           int64_t world_size,
                           int64_t iteration,
                           sycl::queue& queue,
                           int64_t* iteration_state = nullptr) {
    constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
    TORCH_CHECK(input.numel() % (world_size * elements_per_vector) == 0,
                "two_shot_all_reduce: input.numel() must be divisible by world_size * ",
                elements_per_vector);
    const int64_t chunk_numel = input.numel() / world_size;
    const int64_t input_region_numel = input.numel();
    const int64_t slot_stride = input_region_numel * 2;
    TORCH_CHECK(local_buffer.numel() >= slot_stride * kBufferSlots, "two_shot_all_reduce: symmetric workspace is too small");

    const auto launch = all_reduce_launch_config(input.numel(), chunk_numel, elements_per_vector, world_size, queue);
    const int32_t groups = launch.groups;
    const int32_t buffer_slot = static_cast<int32_t>((iteration - 1) % kBufferSlots);
    auto kernel = TwoShotAllReduceKernel<scalar_t>{input.data_ptr<scalar_t>(),
                                                   rank_buffers.data_ptr<int64_t>(),
                                                   signal_pads.data_ptr<int64_t>(),
                                                   local_buffer.data_ptr<scalar_t>(),
                                                   output.data_ptr<scalar_t>(),
                                                   chunk_numel,
                                                   input_region_numel,
                                                   slot_stride,
                                                   static_cast<int32_t>(rank),
                                                   static_cast<int32_t>(world_size),
                                                   groups,
                                                   buffer_slot,
                                                   static_cast<uint32_t>(iteration)};
    if constexpr (use_iteration) {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads),
                           sycl::range<1>(launch.threads),
                           queue,
                           GraphIterationTwoShotAllReduceKernel<scalar_t>{kernel, iteration_state});
    } else {
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(groups) * launch.threads), sycl::range<1>(launch.threads), queue, kernel);
    }
}

at::Tensor two_shot_all_reduce(const at::Tensor& input,
                               const at::Tensor& rank_buffers,
                               const at::Tensor& signal_pads,
                               at::Tensor local_buffer,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               int64_t iteration) {
    constexpr const char* op_name = "two_shot_all_reduce";
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration);
    TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");

    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    AT_DISPATCH_SWITCH(input.scalar_type(),
                       "two_shot_all_reduce",
                       AT_DISPATCH_CASE(at::kBFloat16,
                                        [&]() {
                                            launch_two_shot_typed<scalar_t>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration, queue);
                                        });
                       AT_DISPATCH_CASE(at::kHalf,
                                        [&]() {
                                            launch_two_shot_typed<scalar_t>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration, queue);
                                        });
                       AT_DISPATCH_CASE(at::kFloat, [&]() {
                           launch_two_shot_typed<scalar_t>(
                               input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration, queue);
                       }));
    return output;
}

at::Tensor two_shot_all_reduce_out_of_place_graph_ab(const at::Tensor& input,
                                                     const at::Tensor& rank_buffers,
                                                     const at::Tensor& signal_pads,
                                                     at::Tensor local_buffer,
                                                     at::Tensor output,
                                                     int64_t rank,
                                                     int64_t world_size,
                                                     const at::Tensor& iteration_state) {
    constexpr const char* op_name = "two_shot_all_reduce_out_of_place_graph_ab";
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1);
    TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");
    TORCH_CHECK(output.data_ptr() != input.data_ptr(), op_name, ": output must not alias input");
    TORCH_CHECK(iteration_state.device() == input.device() && iteration_state.scalar_type() == at::kLong &&
                    iteration_state.is_contiguous() && iteration_state.numel() == kMaxWorkGroups * kGraphIterationStride,
                op_name,
                ": iteration_state must be a contiguous int64 tensor on the input device with 2048 elements");

    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    auto* state = iteration_state.data_ptr<int64_t>();
    AT_DISPATCH_SWITCH(input.scalar_type(),
                       op_name,
                       AT_DISPATCH_CASE(at::kBFloat16,
                                        [&]() {
                                            launch_two_shot_typed<scalar_t, true>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1, queue, state);
                                        });
                       AT_DISPATCH_CASE(at::kHalf,
                                        [&]() {
                                            launch_two_shot_typed<scalar_t, true>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1, queue, state);
                                        });
                       AT_DISPATCH_CASE(at::kFloat, [&]() {
                           launch_two_shot_typed<scalar_t, true>(
                               input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1, queue, state);
                       }));
    return output;
}

at::Tensor one_shot_all_reduce(const at::Tensor& input,
                               const at::Tensor& rank_buffers,
                               const at::Tensor& signal_pads,
                               at::Tensor local_buffer,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               int64_t iteration) {
    return launch_one_shot<OneShotKind::AllReduce>(
        "one_shot_all_reduce", input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration);
}

at::Tensor one_shot_all_gather(const at::Tensor& input,
                               const at::Tensor& rank_buffers,
                               const at::Tensor& signal_pads,
                               at::Tensor local_buffer,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               const at::Tensor& iteration_state) {
    return launch_one_shot<OneShotKind::AllGather>(
        "one_shot_all_gather", input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1, {}, iteration_state);
}

at::Tensor one_shot_reduce_scatter(const at::Tensor& input,
                                   const at::Tensor& rank_buffers,
                                   const at::Tensor& signal_pads,
                                   at::Tensor local_buffer,
                                   at::Tensor output,
                                   int64_t rank,
                                   int64_t world_size,
                                   const at::Tensor& iteration_state) {
    return launch_one_shot<OneShotKind::ReduceScatter>(
        "one_shot_reduce_scatter", input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, 1, {}, iteration_state);
}

template <typename Kernel>
void submit_hier8(const Kernel& kernel, const LaunchConfig& launch, sycl::queue& queue, int64_t* iteration_state) {
    const auto global = sycl::range<1>(static_cast<size_t>(launch.groups) * launch.threads);
    const auto local = sycl::range<1>(launch.threads);
    if (iteration_state != nullptr) {
        sycl_kernel_submit(global, local, queue, GraphIterationHier8Kernel<Kernel>{kernel, iteration_state});
    } else {
        sycl_kernel_submit(global, local, queue, kernel);
    }
}

template <typename scalar_t, bool two_shot>
void launch_hier8_typed(const at::Tensor& input,
                        const at::Tensor& rank_buffers,
                        const at::Tensor& signal_pads,
                        at::Tensor local_buffer,
                        at::Tensor output,
                        int64_t rank,
                        int64_t iteration,
                        int64_t* iteration_state,
                        sycl::queue& queue) {
    constexpr int32_t elements_per_vector = kVectorBytes / sizeof(scalar_t);
    const int32_t buffer_slot = static_cast<int32_t>((iteration - 1) % kBufferSlots);
    if constexpr (two_shot) {
        TORCH_CHECK(input.numel() % (kHier8WorldSize * elements_per_vector) == 0,
                    "two_shot_all_reduce_hier8: input.numel() must be divisible by 8 * ",
                    elements_per_vector);
        const int64_t chunk_numel = input.numel() / kHier8WorldSize;
        // inbox (8 chunks) + cross (2 chunks) + gather (8 chunks)
        const int64_t slot_stride = chunk_numel * (2 * kHier8WorldSize + 2);
        TORCH_CHECK(local_buffer.numel() >= slot_stride * kBufferSlots, "two_shot_all_reduce_hier8: symmetric workspace is too small");
        const auto launch = all_reduce_launch_config(input.numel(), chunk_numel, elements_per_vector, kHier8WorldSize, queue);
        submit_hier8(Hier8TwoShotAllReduceKernel<scalar_t>{input.data_ptr<scalar_t>(),
                                                           rank_buffers.data_ptr<int64_t>(),
                                                           signal_pads.data_ptr<int64_t>(),
                                                           local_buffer.data_ptr<scalar_t>(),
                                                           output.data_ptr<scalar_t>(),
                                                           chunk_numel,
                                                           slot_stride,
                                                           static_cast<int32_t>(rank),
                                                           buffer_slot,
                                                           static_cast<uint32_t>(iteration)},
                     launch,
                     queue,
                     iteration_state);
    } else {
        const int64_t inbox_stride = round_up(input.numel(), elements_per_vector);
        const int64_t slot_stride = inbox_stride * kHier8WorldSize;
        TORCH_CHECK(local_buffer.numel() >= slot_stride * kBufferSlots, "one_shot_all_reduce_hier8: symmetric inbox is too small");
        const auto launch = all_reduce_launch_config(input.numel(), input.numel(), elements_per_vector, kHier8WorldSize, queue);
        submit_hier8(Hier8OneShotAllReduceKernel<scalar_t>{input.data_ptr<scalar_t>(),
                                                           rank_buffers.data_ptr<int64_t>(),
                                                           signal_pads.data_ptr<int64_t>(),
                                                           local_buffer.data_ptr<scalar_t>(),
                                                           output.data_ptr<scalar_t>(),
                                                           input.numel(),
                                                           inbox_stride,
                                                           slot_stride,
                                                           static_cast<int32_t>(rank),
                                                           buffer_slot,
                                                           static_cast<uint32_t>(iteration)},
                     launch,
                     queue,
                     iteration_state);
    }
}

// `iteration_state` selects the graph-replayable A/B variant; otherwise `iteration` drives the tag.
template <bool two_shot>
at::Tensor launch_hier8(const char* op_name,
                        const at::Tensor& input,
                        const at::Tensor& rank_buffers,
                        const at::Tensor& signal_pads,
                        at::Tensor local_buffer,
                        at::Tensor output,
                        int64_t rank,
                        int64_t world_size,
                        int64_t iteration,
                        const at::Tensor* iteration_state) {
    validate_common(op_name, input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration);
    TORCH_CHECK(world_size == kHier8WorldSize, op_name, ": only supports world_size == 8 (two sockets x 4 ranks)");
    TORCH_CHECK(output.sizes() == input.sizes(), op_name, ": output shape must match input shape");
    int64_t* state = nullptr;
    if (iteration_state != nullptr) {
        TORCH_CHECK(output.data_ptr() != input.data_ptr(), op_name, ": output must not alias input");
        TORCH_CHECK(iteration_state->device() == input.device() && iteration_state->scalar_type() == at::kLong &&
                        iteration_state->is_contiguous() && iteration_state->numel() == kMaxWorkGroups * kGraphIterationStride,
                    op_name,
                    ": iteration_state must be a contiguous int64 tensor on the input device with 2048 elements");
        state = iteration_state->data_ptr<int64_t>();
    }

    c10::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    AT_DISPATCH_SWITCH(input.scalar_type(),
                       "all_reduce_hier8",
                       AT_DISPATCH_CASE(at::kBFloat16,
                                        [&]() {
                                            launch_hier8_typed<scalar_t, two_shot>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, iteration, state, queue);
                                        });
                       AT_DISPATCH_CASE(at::kHalf,
                                        [&]() {
                                            launch_hier8_typed<scalar_t, two_shot>(
                                                input, rank_buffers, signal_pads, local_buffer, output, rank, iteration, state, queue);
                                        });
                       AT_DISPATCH_CASE(at::kFloat, [&]() {
                           launch_hier8_typed<scalar_t, two_shot>(
                               input, rank_buffers, signal_pads, local_buffer, output, rank, iteration, state, queue);
                       }));
    return output;
}

at::Tensor one_shot_all_reduce_hier8(const at::Tensor& input,
                                     const at::Tensor& rank_buffers,
                                     const at::Tensor& signal_pads,
                                     at::Tensor local_buffer,
                                     at::Tensor output,
                                     int64_t rank,
                                     int64_t world_size,
                                     int64_t iteration) {
    return launch_hier8<false>(
        "one_shot_all_reduce_hier8", input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration, nullptr);
}

at::Tensor two_shot_all_reduce_hier8(const at::Tensor& input,
                                     const at::Tensor& rank_buffers,
                                     const at::Tensor& signal_pads,
                                     at::Tensor local_buffer,
                                     at::Tensor output,
                                     int64_t rank,
                                     int64_t world_size,
                                     int64_t iteration) {
    return launch_hier8<true>(
        "two_shot_all_reduce_hier8", input, rank_buffers, signal_pads, local_buffer, output, rank, world_size, iteration, nullptr);
}

at::Tensor one_shot_all_reduce_out_of_place_graph_ab_hier8(const at::Tensor& input,
                                                           const at::Tensor& rank_buffers,
                                                           const at::Tensor& signal_pads,
                                                           at::Tensor local_buffer,
                                                           at::Tensor output,
                                                           int64_t rank,
                                                           int64_t world_size,
                                                           const at::Tensor& iteration_state) {
    return launch_hier8<false>("one_shot_all_reduce_out_of_place_graph_ab_hier8",
                               input,
                               rank_buffers,
                               signal_pads,
                               local_buffer,
                               output,
                               rank,
                               world_size,
                               1,
                               &iteration_state);
}

at::Tensor two_shot_all_reduce_out_of_place_graph_ab_hier8(const at::Tensor& input,
                                                           const at::Tensor& rank_buffers,
                                                           const at::Tensor& signal_pads,
                                                           at::Tensor local_buffer,
                                                           at::Tensor output,
                                                           int64_t rank,
                                                           int64_t world_size,
                                                           const at::Tensor& iteration_state) {
    return launch_hier8<true>("two_shot_all_reduce_out_of_place_graph_ab_hier8",
                              input,
                              rank_buffers,
                              signal_pads,
                              local_buffer,
                              output,
                              rank,
                              world_size,
                              1,
                              &iteration_state);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "one_shot_all_gatherv(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state, "
        "int[] split_sizes, Tensor? device_offsets=None) -> Tensor(b!)");
    m.def(
        "one_shot_reduce_scatterv(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state, "
        "int[] split_sizes, Tensor? device_offsets=None) -> Tensor(b!)");
    m.def(
        "one_shot_all_reduce_out_of_place_graph_ab(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state, "
        "bool single_signal=False) -> Tensor(b!)");
    m.def(
        "two_shot_all_reduce_out_of_place_graph_ab(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(b!)");
    m.def(
        "one_shot_all_reduce_out_of_place_graph(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size) -> Tensor(b!)");
    m.def(
        "one_shot_all_reduce(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, int iteration) -> Tensor(b!)");
    m.def(
        "one_shot_all_gather(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(b!)");
    m.def(
        "one_shot_reduce_scatter(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(b!)");
    m.def(
        "two_shot_all_reduce(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, int iteration) -> Tensor(b!)");
    m.def(
        "one_shot_all_reduce_hier8(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, int iteration) -> Tensor(b!)");
    m.def(
        "two_shot_all_reduce_hier8(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, int iteration) -> Tensor(b!)");
    m.def(
        "one_shot_all_reduce_out_of_place_graph_ab_hier8(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(b!)");
    m.def(
        "two_shot_all_reduce_out_of_place_graph_ab_hier8(Tensor input, Tensor rank_buffers, Tensor signal_pads, "
        "Tensor(a!) local_buffer, Tensor(b!) output, int rank, int world_size, Tensor(c!) iteration_state) -> Tensor(b!)");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("one_shot_all_gatherv",
           [](const at::Tensor& input,
              const at::Tensor& rank_buffers,
              const at::Tensor& signal_pads,
              at::Tensor local_buffer,
              at::Tensor output,
              int64_t rank,
              int64_t world_size,
              const at::Tensor& iteration_state,
              at::IntArrayRef split_sizes,
              const std::optional<at::Tensor>& device_offsets) {
               return launch_one_shot<OneShotKind::AllGather, true>("one_shot_all_gatherv",
                                                                    input,
                                                                    rank_buffers,
                                                                    signal_pads,
                                                                    local_buffer,
                                                                    output,
                                                                    rank,
                                                                    world_size,
                                                                    1,
                                                                    split_sizes,
                                                                    iteration_state,
                                                                    device_offsets.value_or(at::Tensor{}));
           });
    m.impl("one_shot_reduce_scatterv",
           [](const at::Tensor& input,
              const at::Tensor& rank_buffers,
              const at::Tensor& signal_pads,
              at::Tensor local_buffer,
              at::Tensor output,
              int64_t rank,
              int64_t world_size,
              const at::Tensor& iteration_state,
              at::IntArrayRef split_sizes,
              const std::optional<at::Tensor>& device_offsets) {
               return launch_one_shot<OneShotKind::ReduceScatter, true>("one_shot_reduce_scatterv",
                                                                        input,
                                                                        rank_buffers,
                                                                        signal_pads,
                                                                        local_buffer,
                                                                        output,
                                                                        rank,
                                                                        world_size,
                                                                        1,
                                                                        split_sizes,
                                                                        iteration_state,
                                                                        device_offsets.value_or(at::Tensor{}));
           });
    m.impl("one_shot_all_reduce_out_of_place_graph_ab", one_shot_all_reduce_out_of_place_graph_ab);
    m.impl("two_shot_all_reduce_out_of_place_graph_ab", two_shot_all_reduce_out_of_place_graph_ab);
    m.impl("one_shot_all_reduce_out_of_place_graph", one_shot_all_reduce_out_of_place_graph);
    m.impl("one_shot_all_reduce", one_shot_all_reduce);
    m.impl("one_shot_all_gather", one_shot_all_gather);
    m.impl("one_shot_reduce_scatter", one_shot_reduce_scatter);
    m.impl("two_shot_all_reduce", two_shot_all_reduce);
    m.impl("one_shot_all_reduce_hier8", one_shot_all_reduce_hier8);
    m.impl("two_shot_all_reduce_hier8", two_shot_all_reduce_hier8);
    m.impl("one_shot_all_reduce_out_of_place_graph_ab_hier8", one_shot_all_reduce_out_of_place_graph_ab_hier8);
    m.impl("two_shot_all_reduce_out_of_place_graph_ab_hier8", two_shot_all_reduce_out_of_place_graph_ab_hier8);
}
