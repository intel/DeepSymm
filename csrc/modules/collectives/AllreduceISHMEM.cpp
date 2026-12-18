// iSHMEM-backed one-shot and two-shot all-reduce.
//
// These mirror the one_shot_all_reduce / two_shot_all_reduce kernels in
// Collectives.cpp, but run over the iSHMEM symmetric heap so that peers that
// sit behind a different switch can be reached over the NIC (IBGDA) while
// peers behind the same switch are accessed with direct pointers. Every rank
// talks to every peer; `rdma_edges[i]` says whether the link between this rank
// and peer i uses RDMA (entry `rdma_edges[rank]` is unused).
//
// Only world_size >= 8 is supported by default: below that the whole job fits
// behind one switch and the intra-node IPC kernels in Collectives.cpp should be
// used. DEEP_SYMM_ISHMEM_ALLREDUCE_MIN_WORLD_SIZE lowers the limit for testing.
//
// One-shot: every rank pushes its whole input into every peer's inbox slot,
// then every rank sums the world_size inbox slots (in rank order, so all ranks
// produce bit-identical results).
//
// Two-shot: reduce-scatter (every rank reduces the chunk it owns) followed by
// an all-gather of the reduced chunks.
//
// Symmetric buffers and signal banks are double buffered by call parity so that
// a rank which runs one call ahead never overwrites data or signals a slower
// peer is still consuming.
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include <torch/library.h>

#include "RingISHMEMCommon.hpp"

namespace deep_symm::ring_ishmem {
namespace {

#ifndef AT_DISPATCH_FLOAT_HALF_BFLOAT16
#define AT_DISPATCH_FLOAT_HALF_BFLOAT16(scalar_type, name, ...)                                                                   \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

constexpr int32_t kMinWorldSize = 8;

// Smaller jobs fit behind one switch; the minimum can only be lowered for testing
// (DEEP_SYMM_ISHMEM_ALLREDUCE_MIN_WORLD_SIZE, at least 2).
inline int64_t min_world_size() {
    static const int64_t value = [] {
        const char* env = std::getenv("DEEP_SYMM_ISHMEM_ALLREDUCE_MIN_WORLD_SIZE");
        return env != nullptr ? std::max<int64_t>(2, std::atoll(env)) : static_cast<int64_t>(kMinWorldSize);
    }();
    return value;
}
constexpr int32_t kOneShotPhases = 1;  // push inputs
constexpr int32_t kTwoShotPhases = 2;  // scatter, gather

// A plain system-scope acquire does not invalidate lines cached before the
// peer's remote stores landed; payload reads after a signal wait need an
// explicit invalidate.
inline void invalidate_ugm_sys_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
}

inline void invalidate_once_per_group(sycl::nd_item<1> item) {
    item.barrier(sycl::access::fence_space::local_space);
    if (item.get_local_id(0) == 0) {
        invalidate_ugm_sys_acquire();
    }
    item.barrier(sycl::access::fence_space::local_space);
}

// Shared signalling helpers. `pad` / `peer_pad_ptrs` already include the parity bank offset.
struct Signals {
    uint64_t* pad;
    uint64_t* tag_buf;
    const int64_t* peer_pad_ptrs;
    const int32_t* uses_nic;
    int32_t world_size;
    int32_t num_wg;
    uint64_t tag;

    inline int32_t slot(int32_t phase, int32_t source, int32_t wg) const { return (phase * world_size + source) * num_wg + wg; }

    // Direct (non-NIC) signal: publish payload writes to the system, then store the tag.
    inline void signal_direct_peer(sycl::nd_item<1> item, int32_t peer, int32_t phase, int32_t source, int32_t wg) const {
        flush_ugm_sys_release();
        auto* peer_pad = reinterpret_cast<uint64_t*>(peer_pad_ptrs[peer]);
        signal_direct(item, peer_pad + slot(phase, source, wg), tag);
    }

    inline void signal_nic_peer(sycl::nd_item<1> item, int32_t peer, int32_t phase, int32_t source, int32_t wg, uint32_t qp) const {
        signal_nic(item, pad + slot(phase, source, wg), tag_buf, tag, peer, qp);
    }

    inline void wait_peer(sycl::nd_item<1> item, int32_t peer, int32_t phase, int32_t wg, uint32_t qp) const {
        const int32_t signal_slot = slot(phase, peer, wg);
        if (uses_nic[peer]) {
            ishmemx_signal_wait_until_work_group_qp(pad + signal_slot, ISHMEM_CMP_GE, tag, peer, item.get_group(), qp);
        } else if (item.get_local_id(0) == 0) {
            wait_for_signal(pad + signal_slot, tag, false);
        }
    }

    // Waits for every peer's signal of `phase`, then invalidates cached payload lines.
    inline void wait_all(sycl::nd_item<1> item, int32_t rank, int32_t phase, int32_t wg, uint32_t qp) const {
        for (int32_t step = 1; step < world_size; ++step) {
            wait_peer(item, (rank + step) % world_size, phase, wg, qp);
        }
        invalidate_once_per_group(item);
    }
};

// Cross-work-group helpers. The sync words of slice `s` are sync[2*s] (arrival counter) and
// sync[2*s+1] (flag holding the tag of the call that finished the slice's reduction).
using DeviceAtomic32 =
    sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space>;

// Returns true (to all work-items) for the work group that arrives last out of `arrivals`.
inline bool arrive_is_last(sycl::nd_item<1> item, uint32_t* counter, uint32_t arrivals) {
    uint32_t old = 0;
    if (item.get_local_id(0) == 0) {
        old = DeviceAtomic32(*counter).fetch_add(1u, sycl::memory_order::acq_rel);
    }
    old = sycl::group_broadcast(item.get_group(), old);
    const bool last = (old + 1) % arrivals == 0;
    if (last) {
        invalidate_once_per_group(item);
    }
    return last;
}

inline void publish_flag(sycl::nd_item<1> item, uint32_t* flag, uint32_t tag) {
    flush_ugm_sys_release();
    item.barrier(sycl::access::fence_space::global_and_local);
    if (item.get_local_id(0) == 0) {
        DeviceAtomic32(*flag).store(tag, sycl::memory_order::release);
    }
}

inline void wait_flag(sycl::nd_item<1> item, uint32_t* flag, uint32_t tag) {
    if (item.get_local_id(0) == 0) {
        DeviceAtomic32 ref(*flag);
        while (static_cast<int32_t>(ref.load(sycl::memory_order::acquire) - tag) < 0) {
        }
    }
    invalidate_once_per_group(item);
}

// Low-latency (LL) transport for small messages over the NIC: every 4-byte payload word travels in an
// 8-byte word together with the call's tag, so the receiver detects arrival by polling the payload itself
// and no separate signal put is needed (an 8-byte aligned RDMA write lands atomically).
using SystemAtomic64 =
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>;

inline void ll_encode(const uint32_t* src, uint64_t* dst, int64_t words, uint32_t tag32, int32_t lid, int32_t local_size) {
    for (int64_t i = lid; i < words; i += local_size) {
        dst[i] = (static_cast<uint64_t>(tag32) << 32) | src[i];
    }
}

inline void ll_decode(const uint64_t* src, uint32_t* dst, int64_t words, uint32_t tag32, int32_t lid, int32_t local_size) {
    for (int64_t i = lid; i < words; i += local_size) {
        uint64_t word;
        do {
            word = SystemAtomic64(*const_cast<uint64_t*>(src + i)).load();
        } while (static_cast<uint32_t>(word >> 32) != tag32);
        dst[i] = static_cast<uint32_t>(word);
    }
}

// Work group `wg` handles one (slice, peer) pair: slice = wg % num_slices, peer = rank + 1 + wg / num_slices.
// Every peer is therefore fed by its own work group and QP, so the NIC posts of different peers overlap
// instead of being issued one after the other.
struct Assignment {
    int32_t wg;
    int32_t slice;
    int32_t peer;
    uint32_t qp;
};

inline Assignment assign(sycl::nd_item<1> item, int32_t num_slices, int32_t rank, int32_t world_size) {
    const int32_t wg = static_cast<int32_t>(item.get_group(0));
    return Assignment{wg, wg % num_slices, (rank + 1 + wg / num_slices) % world_size, static_cast<uint32_t>(wg)};
}

template <typename scalar_t>
struct OneShotAllReduceISHMEMKernel {
    const scalar_t* input;
    scalar_t* buffer;  // world_size inbox slots of shard_numel elements each (symmetric heap, parity selected)
    scalar_t* output;
    Signals signals;
    uint32_t* sync;
    uint64_t* ll;                   // parity-selected LL region (world_size * shard words), nullptr if LL is off
    const int64_t* peer_data_ptrs;  // world_size entries; non-zero only for direct (non-NIC) peers
    int64_t data_offset;            // element offset of the parity buffer inside a peer's data allocation
    int64_t shard_numel;
    int64_t elements_per_wg;
    int32_t num_slices;
    int32_t rank;
    int32_t world_size;

    inline scalar_t* peer_buffer(int32_t peer) const { return reinterpret_cast<scalar_t*>(peer_data_ptrs[peer]) + data_offset; }

    void operator()(sycl::nd_item<1> item) const {
        const auto [wg, slice, peer, qp] = assign(item, num_slices, rank, world_size);
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t base = static_cast<int64_t>(slice) * elements_per_wg;
        const int64_t count = std::max<int64_t>(0, std::min(elements_per_wg, shard_numel - base));
        const int64_t rank_offset = static_cast<int64_t>(rank) * shard_numel + base;

        const bool nic = signals.uses_nic[peer] != 0;
        const bool use_ll = nic && ll != nullptr;
        const uint32_t tag32 = static_cast<uint32_t>(signals.tag);
        const int64_t words_base = base * static_cast<int64_t>(sizeof(scalar_t)) / 4;
        const int64_t words = count * static_cast<int64_t>(sizeof(scalar_t)) / 4;
        const int64_t shard_words = shard_numel * static_cast<int64_t>(sizeof(scalar_t)) / 4;

        // Push our slice to this work group's peer; the signal slot is keyed by the source rank.
        if (use_ll) {
            uint64_t* mine = ll + static_cast<int64_t>(rank) * shard_words + words_base;
            ll_encode(reinterpret_cast<const uint32_t*>(input + base), mine, words, tag32, lid, local_size);
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::global_and_local);
            ishmemx_putmem_nbi_work_group_qp(mine, mine, static_cast<size_t>(words * sizeof(uint64_t)), peer, item.get_group(), qp);
        } else if (nic) {
            // Our own inbox slot doubles as the RDMA source: IBGDA can only DMA from the symmetric heap.
            copy_work_group(input + base, buffer + rank_offset, count, lid, local_size);
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::global_and_local);
            ishmemx_putmem_nbi_work_group_qp(
                buffer + rank_offset, buffer + rank_offset, static_cast<size_t>(count * sizeof(scalar_t)), peer, item.get_group(), qp);
            signals.signal_nic_peer(item, peer, 0, rank, slice, qp);
        } else {
            copy_work_group(input + base, peer_buffer(peer) + rank_offset, count, lid, local_size, true);
            signals.signal_direct_peer(item, peer, 0, rank, slice);
        }
        if (use_ll) {
            ll_decode(ll + static_cast<int64_t>(peer) * shard_words + words_base,
                      reinterpret_cast<uint32_t*>(buffer + static_cast<int64_t>(peer) * shard_numel + base),
                      words,
                      tag32,
                      lid,
                      local_size);
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::global_and_local);
        } else {
            signals.wait_peer(item, peer, 0, slice, qp);
            invalidate_once_per_group(item);
        }

        // Once every peer's data of the slice has arrived (the last work group raises the flag), the
        // slice's work groups each reduce an equal part of it.
        uint32_t* flag = sync + 2 * slice + 1;
        if (arrive_is_last(item, sync + 2 * slice, static_cast<uint32_t>(world_size - 1))) {
            publish_flag(item, flag, tag32);
        } else {
            wait_flag(item, flag, tag32);
        }
        const int64_t part = (count + world_size - 2) / (world_size - 1);
        const int64_t begin = std::min<int64_t>(count, static_cast<int64_t>(wg / num_slices) * part);
        const int64_t end = std::min<int64_t>(count, begin + part);
        for (int64_t offset = begin + lid; offset < end; offset += local_size) {
            float sum = 0.0f;
            for (int32_t source = 0; source < world_size; ++source) {
                sum += source == rank ? static_cast<float>(input[base + offset])
                                      : static_cast<float>(buffer[static_cast<int64_t>(source) * shard_numel + base + offset]);
            }
            output[base + offset] = static_cast<scalar_t>(sum);
        }
    }
};

// Chunk-slot layout (in chunks) of one parity buffer of the two-shot kernel:
//   scatter[source] (world_size), gather[owner] (world_size), stage[peer] (world_size).
// `stage` holds an RDMA-safe copy of the chunks of `input` that are pushed over the NIC.
inline int64_t two_shot_slot_chunks(int64_t world_size) {
    return 3 * world_size;
}

template <typename scalar_t>
struct TwoShotAllReduceISHMEMKernel {
    const scalar_t* input;
    scalar_t* buffer;  // parity-selected slot region described above (symmetric heap)
    scalar_t* output;
    Signals signals;
    uint32_t* sync;
    uint64_t* ll;                   // parity-selected LL region (4 * world_size * chunk words), nullptr if LL is off
    const int64_t* peer_data_ptrs;  // world_size entries; non-zero only for direct (non-NIC) peers
    int64_t data_offset;            // element offset of the parity buffer inside a peer's data allocation
    int64_t chunk_numel;
    int64_t elements_per_wg;
    int32_t num_slices;
    int32_t rank;
    int32_t world_size;
    int64_t block_elems;       // elements per pipeline block (multiple of the vector width)
    int32_t blocks_per_slice;  // ceil(elements_per_wg / block_elems)

    inline scalar_t* peer_buffer(int32_t peer) const { return reinterpret_cast<scalar_t*>(peer_data_ptrs[peer]) + data_offset; }

    inline int64_t scatter_offset(int32_t source) const { return static_cast<int64_t>(source) * chunk_numel; }
    inline int64_t gather_offset(int32_t owner) const { return static_cast<int64_t>(world_size + owner) * chunk_numel; }
    inline int64_t stage_offset(int32_t peer) const { return static_cast<int64_t>(2 * world_size + peer) * chunk_numel; }

    // Reduces part `part_index` (of world_size - 1) of the slice [base, base + count) of our chunk.
    inline void reduce_part(
        sycl::nd_item<1> item, int32_t part_index, int64_t base, int64_t count, int64_t own_chunk, int32_t lid, int32_t local_size) const {
        constexpr int64_t kVec = 16 / sizeof(scalar_t);
        const int64_t part = ((count + world_size - 2) / (world_size - 1) + kVec - 1) / kVec * kVec;
        const int64_t begin = std::min<int64_t>(count, static_cast<int64_t>(part_index) * part);
        const int64_t end = std::min<int64_t>(count, begin + part);
        using Vec = sycl::vec<uint32_t, 4>;
        const bool vectorized = (chunk_numel % kVec) == 0 && (reinterpret_cast<uintptr_t>(input) % 16) == 0 &&
            (reinterpret_cast<uintptr_t>(output) % 16) == 0 && (reinterpret_cast<uintptr_t>(buffer) % 16) == 0;
        int64_t offset = begin + lid * (vectorized ? kVec : 1);
        const int64_t step = static_cast<int64_t>(local_size) * (vectorized ? kVec : 1);
        for (; offset < end; offset += step) {
            if (vectorized && offset + kVec <= end) {
                float acc[kVec] = {};
                for (int32_t source = 0; source < world_size; ++source) {
                    const scalar_t* src = source == rank ? input + own_chunk + offset : buffer + scatter_offset(source) + base + offset;
                    const Vec raw = *reinterpret_cast<const Vec*>(src);
                    scalar_t values[kVec];
                    *reinterpret_cast<Vec*>(values) = raw;
                    for (int64_t k = 0; k < kVec; ++k) {
                        acc[k] += static_cast<float>(values[k]);
                    }
                }
                scalar_t result[kVec];
                for (int64_t k = 0; k < kVec; ++k) {
                    result[k] = static_cast<scalar_t>(acc[k]);
                }
                const Vec packed = *reinterpret_cast<const Vec*>(result);
                *reinterpret_cast<Vec*>(output + own_chunk + offset) = packed;
                *reinterpret_cast<Vec*>(buffer + gather_offset(rank) + base + offset) = packed;
            } else {
                for (int64_t i = offset; i < std::min<int64_t>(end, vectorized ? offset + kVec : offset + 1); ++i) {
                    float sum = 0.0f;
                    for (int32_t source = 0; source < world_size; ++source) {
                        sum += source == rank ? static_cast<float>(input[own_chunk + i])
                                              : static_cast<float>(buffer[scatter_offset(source) + base + i]);
                    }
                    const scalar_t value = static_cast<scalar_t>(sum);
                    output[own_chunk + i] = value;
                    buffer[gather_offset(rank) + base + i] = value;
                }
            }
        }
    }

    // Pipelined transport for large messages. The slice is cut into blocks. All scatter blocks are issued up
    // front (the NIC starts working immediately); then, block by block, once every peer's part has arrived the
    // slice's work groups reduce it and push the reduced block straight away, so the gather transfer of block b
    // overlaps the scatter transfers of the later blocks. Signals and sync words are keyed by slice * blocks + block.
    inline void run_pipelined(
        sycl::nd_item<1> item, const Assignment& a, int64_t base, int64_t count, int64_t block, int32_t blocks_per_slice) const {
        const auto [wg, slice, peer, qp] = a;
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t own_chunk = static_cast<int64_t>(rank) * chunk_numel + base;
        const int64_t peer_chunk = static_cast<int64_t>(peer) * chunk_numel + base;
        const bool nic = signals.uses_nic[peer] != 0;
        const uint32_t tag32 = static_cast<uint32_t>(signals.tag);
        const int32_t used_blocks = static_cast<int32_t>(std::max<int64_t>(1, (count + block - 1) / block));
        auto block_count = [&](int32_t b) {
            return std::max<int64_t>(0, std::min<int64_t>(block, count - static_cast<int64_t>(b) * block));
        };
        auto index = [&](int32_t b) { return slice * blocks_per_slice + b; };

        // Phase 0 (reduce-scatter push) of every block. NIC peers are fed from the symmetric `stage` region
        // (IBGDA cannot DMA from a plain tensor allocation); the signal put follows the block's payload put on the
        // same QP, so it is delivered after the payload.
        for (int32_t b = 0; b < used_blocks; ++b) {
            const int64_t offset = static_cast<int64_t>(b) * block;
            const int64_t n = block_count(b);
            if (nic) {
                copy_work_group(input + peer_chunk + offset, buffer + stage_offset(peer) + base + offset, n, lid, local_size);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::global_and_local);
                ishmemx_putmem_nbi_work_group_qp(buffer + scatter_offset(rank) + base + offset,
                                                 buffer + stage_offset(peer) + base + offset,
                                                 static_cast<size_t>(n * sizeof(scalar_t)),
                                                 peer,
                                                 item.get_group(),
                                                 qp);
                signals.signal_nic_peer(item, peer, 0, rank, index(b), qp);
            } else {
                copy_work_group(
                    input + peer_chunk + offset, peer_buffer(peer) + scatter_offset(rank) + base + offset, n, lid, local_size, true);
                signals.signal_direct_peer(item, peer, 0, rank, index(b));
            }
        }

        // Reduce and push block by block.
        for (int32_t b = 0; b < used_blocks; ++b) {
            const int64_t offset = static_cast<int64_t>(b) * block;
            const int64_t n = block_count(b);
            signals.wait_peer(item, peer, 0, index(b), qp);
            invalidate_once_per_group(item);

            uint32_t* counter = sync + 4 * index(b);
            if (arrive_is_last(item, counter, static_cast<uint32_t>(world_size - 1))) {
                publish_flag(item, counter + 1, tag32);
            } else {
                wait_flag(item, counter + 1, tag32);
            }
            reduce_part(item, wg / num_slices, base + offset, n, own_chunk + offset, lid, local_size);
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::global_and_local);
            if (arrive_is_last(item, counter + 2, static_cast<uint32_t>(world_size - 1))) {
                publish_flag(item, counter + 3, tag32);
            } else {
                wait_flag(item, counter + 3, tag32);
            }

            if (nic) {
                ishmemx_putmem_nbi_work_group_qp(buffer + gather_offset(rank) + base + offset,
                                                 buffer + gather_offset(rank) + base + offset,
                                                 static_cast<size_t>(n * sizeof(scalar_t)),
                                                 peer,
                                                 item.get_group(),
                                                 qp);
                signals.signal_nic_peer(item, peer, 1, rank, index(b), qp);
            } else {
                copy_work_group(
                    output + own_chunk + offset, peer_buffer(peer) + gather_offset(rank) + base + offset, n, lid, local_size, true);
                signals.signal_direct_peer(item, peer, 1, rank, index(b));
            }
        }

        // Phase 2 (gather): copy the peer's reduced blocks into `output`.
        for (int32_t b = 0; b < used_blocks; ++b) {
            const int64_t offset = static_cast<int64_t>(b) * block;
            signals.wait_peer(item, peer, 1, index(b), qp);
            invalidate_once_per_group(item);
            copy_work_group(buffer + gather_offset(peer) + base + offset, output + peer_chunk + offset, block_count(b), lid, local_size);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const auto a = assign(item, num_slices, rank, world_size);
        const int64_t base = static_cast<int64_t>(a.slice) * elements_per_wg;
        const int64_t count = std::max<int64_t>(0, std::min(elements_per_wg, chunk_numel - base));
        if (ll == nullptr || signals.uses_nic[a.peer] == 0) {
            run_pipelined(item, a, base, count, block_elems, blocks_per_slice);
            return;
        }

        // LL transport (small messages) for NIC peers: the tag travels inside the payload, so there is no
        // separate signal put and the whole slice is one block. Direct peers use the flag-signal path above with
        // block 0 keyed like any other block.
        const auto [wg, slice, peer, qp] = a;
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t local_size = static_cast<int32_t>(item.get_local_range(0));
        const int64_t own_chunk = static_cast<int64_t>(rank) * chunk_numel + base;
        const int64_t peer_chunk = static_cast<int64_t>(peer) * chunk_numel + base;
        const uint32_t tag32 = static_cast<uint32_t>(signals.tag);
        const int64_t chunk_words = chunk_numel * static_cast<int64_t>(sizeof(scalar_t)) / 4;
        const int64_t words_base = base * static_cast<int64_t>(sizeof(scalar_t)) / 4;
        const int64_t words = count * static_cast<int64_t>(sizeof(scalar_t)) / 4;
        // LL regions (chunk_words each, per peer): 0 scatter inbox, 1 scatter stage, 2 gather inbox, 3 gather stage.
        auto ll_slot = [&](int32_t region, int32_t who) {
            return ll + (static_cast<int64_t>(region) * world_size + who) * chunk_words + words_base;
        };

        ll_encode(reinterpret_cast<const uint32_t*>(input + peer_chunk), ll_slot(1, peer), words, tag32, lid, local_size);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::global_and_local);
        ishmemx_putmem_nbi_work_group_qp(
            ll_slot(0, rank), ll_slot(1, peer), static_cast<size_t>(words * sizeof(uint64_t)), peer, item.get_group(), qp);
        ll_decode(ll_slot(0, peer), reinterpret_cast<uint32_t*>(buffer + scatter_offset(peer) + base), words, tag32, lid, local_size);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::global_and_local);

        uint32_t* counter = sync + 4 * slice * blocks_per_slice;
        if (arrive_is_last(item, counter, static_cast<uint32_t>(world_size - 1))) {
            publish_flag(item, counter + 1, tag32);
        } else {
            wait_flag(item, counter + 1, tag32);
        }
        reduce_part(item, wg / num_slices, base, count, own_chunk, lid, local_size);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::global_and_local);
        if (arrive_is_last(item, counter + 2, static_cast<uint32_t>(world_size - 1))) {
            publish_flag(item, counter + 3, tag32);
        } else {
            wait_flag(item, counter + 3, tag32);
        }

        ll_encode(reinterpret_cast<const uint32_t*>(output + own_chunk), ll_slot(3, peer), words, tag32, lid, local_size);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::global_and_local);
        ishmemx_putmem_nbi_work_group_qp(
            ll_slot(2, rank), ll_slot(3, peer), static_cast<size_t>(words * sizeof(uint64_t)), peer, item.get_group(), qp);
        ll_decode(ll_slot(2, peer), reinterpret_cast<uint32_t*>(output + peer_chunk), words, tag32, lid, local_size);
    }
};

// Resolves, for every peer marked as non-NIC in `topology`, the local address
// through which that peer's symmetric allocations can be read or written
// directly. NIC peers are left as zero: the kernel instead issues iSHMEM RDMA
// puts to the (PE-independent) symmetric address of `data`/`pad`. With IBGDA
// enabled iSHMEM disables GPU IPC for ishmem_ptr(), so the explicit
// ishmemx_ipc_ptr() mapping is used.
void resolve_direct_peers_uncached(const std::vector<int32_t>& topology,
                                   void* data,
                                   uint64_t* pad,
                                   int64_t rank,
                                   int64_t world_size,
                                   std::vector<int64_t>& peer_data_ptrs,
                                   std::vector<int64_t>& peer_pad_ptrs,
                                   const char* op_name) {
    peer_data_ptrs.assign(static_cast<size_t>(world_size), 0);
    peer_pad_ptrs.assign(static_cast<size_t>(world_size), 0);
    for (int64_t peer = 0; peer < world_size; ++peer) {
        if (peer == rank || topology[static_cast<size_t>(peer)] != 0) {
            continue;
        }
        auto* data_ptr = ishmemx_ipc_ptr(data, static_cast<int>(peer));
        auto* pad_ptr = ishmemx_ipc_ptr(pad, static_cast<int>(peer));
        TORCH_CHECK(data_ptr != nullptr && pad_ptr != nullptr,
                    op_name,
                    ": peer ",
                    peer,
                    " is marked as direct (non-RDMA) but is not iSHMEM-pointer-accessible");
        peer_data_ptrs[static_cast<size_t>(peer)] = reinterpret_cast<int64_t>(data_ptr);
        peer_pad_ptrs[static_cast<size_t>(peer)] = reinterpret_cast<int64_t>(pad_ptr);
    }
}

// ishmemx_ipc_ptr() results only change when the allocation is reallocated or the topology
// changes, so they are cached per (device, allocation, rank, topology) instead of per call.
void resolve_direct_peers(int device_index,
                          const std::vector<int32_t>& topology,
                          void* data,
                          uint64_t* pad,
                          int64_t rank,
                          int64_t world_size,
                          std::vector<int64_t>& peer_data_ptrs,
                          std::vector<int64_t>& peer_pad_ptrs,
                          const char* op_name) {
    using Key = std::tuple<int, void*, uint64_t*, int64_t, std::vector<int32_t>>;
    using Value = std::pair<std::vector<int64_t>, std::vector<int64_t>>;
    static std::mutex mutex;
    static std::map<Key, Value> cache;
    std::lock_guard<std::mutex> lock(mutex);
    Key key{device_index, data, pad, rank, topology};
    auto found = cache.find(key);
    if (found == cache.end()) {
        Value value;
        resolve_direct_peers_uncached(topology, data, pad, rank, world_size, value.first, value.second, op_name);
        found = cache.emplace(std::move(key), std::move(value)).first;
    }
    peer_data_ptrs = found->second.first;
    peer_pad_ptrs = found->second.second;
}

// Uploads the per-call host-side peer-pointer / topology scratch into
// device-visible tensors the kernel can index. These are ordinary (non
// symmetric-heap) XPU allocations: they are only ever read by this rank's own
// kernel instance.
struct PeerScratch {
    at::Tensor peer_data_ptrs;
    at::Tensor peer_pad_ptrs;
    at::Tensor uses_nic;
};

// The pointer tables only depend on the allocation, the parity bank and the topology, so they are
// uploaded once per distinct combination instead of on every call.
PeerScratch upload_peer_scratch(const std::vector<int64_t>& peer_data_ptrs,
                                const std::vector<int64_t>& peer_pad_ptrs,
                                const std::vector<int32_t>& topology,
                                const at::Tensor& reference,
                                sycl::queue& queue) {
    using Key = std::tuple<int, std::vector<int64_t>, std::vector<int64_t>, std::vector<int32_t>>;
    static std::mutex mutex;
    static std::map<Key, PeerScratch> cache;
    std::lock_guard<std::mutex> lock(mutex);
    Key key{static_cast<int>(reference.device().index()), peer_data_ptrs, peer_pad_ptrs, topology};
    if (auto found = cache.find(key); found != cache.end()) {
        return found->second;
    }
    const int64_t world_size = static_cast<int64_t>(topology.size());
    auto long_options = at::TensorOptions().dtype(at::kLong).device(reference.device());
    auto int_options = at::TensorOptions().dtype(at::kInt).device(reference.device());
    PeerScratch scratch{at::empty({world_size}, long_options), at::empty({world_size}, long_options), at::empty({world_size}, int_options)};
    queue.memcpy(scratch.peer_data_ptrs.data_ptr<int64_t>(), peer_data_ptrs.data(), peer_data_ptrs.size() * sizeof(int64_t))
        .wait_and_throw();
    queue.memcpy(scratch.peer_pad_ptrs.data_ptr<int64_t>(), peer_pad_ptrs.data(), peer_pad_ptrs.size() * sizeof(int64_t)).wait_and_throw();
    queue.memcpy(scratch.uses_nic.data_ptr<int32_t>(), topology.data(), topology.size() * sizeof(int32_t)).wait_and_throw();
    cache.emplace(std::move(key), scratch);
    return scratch;
}

// Messages of at most this many bytes per shard/chunk use the LL transport (tag inside the payload) for NIC peers
// (DEEP_SYMM_ISHMEM_ALLREDUCE_LL_MAX_BYTES, 0 disables it).
inline size_t ll_max_bytes() {
    static const size_t value = [] {
        const char* env = std::getenv("DEEP_SYMM_ISHMEM_ALLREDUCE_LL_MAX_BYTES");
        return env != nullptr ? static_cast<size_t>(std::atoll(env)) : static_cast<size_t>(32768);
    }();
    return value;
}

// Block size of the pipelined (non-LL) two-shot transport (DEEP_SYMM_ISHMEM_ALLREDUCE_BLOCK_BYTES).
inline size_t pipeline_block_bytes() {
    static const size_t value = [] {
        const char* env = std::getenv("DEEP_SYMM_ISHMEM_ALLREDUCE_BLOCK_BYTES");
        return env != nullptr ? static_cast<size_t>(std::atoll(env)) : static_cast<size_t>(65536);
    }();
    return std::max<size_t>(value, 16);
}

inline size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// The kernels use one work group (and QP) per (slice, peer), so the work-group budget is split across peers.
inline int32_t slice_limit(const char* env_name, int64_t world_size) {
    return std::max<int32_t>(1, max_work_groups(env_name) / static_cast<int32_t>(world_size - 1));
}

void check_all_reduce_args(const at::Tensor& input, const at::Tensor& output, int64_t rank, int64_t world_size, const char* op_name) {
    TORCH_CHECK(world_size >= min_world_size(), op_name, ": requires world_size >= ", min_world_size(), ", got ", world_size);
    TORCH_CHECK(input.is_xpu() && output.is_xpu(), op_name, ": tensors must be XPU tensors");
    TORCH_CHECK(input.is_contiguous(), op_name, ": input must be contiguous");
    TORCH_CHECK(output.is_contiguous(), op_name, ": output must be contiguous");
    TORCH_CHECK(input.scalar_type() == output.scalar_type(), op_name, ": dtype mismatch");
    TORCH_CHECK(input.sizes() == output.sizes(), op_name, ": output shape must match input shape");
    TORCH_CHECK(rank >= 0 && rank < world_size, op_name, ": invalid rank");
}

}  // namespace

at::Tensor one_shot_all_reduce_ishmem(
    const at::Tensor& input, at::Tensor output, int64_t rank, int64_t world_size, const std::vector<int64_t>& rdma_edges) {
    constexpr const char* op_name = "one_shot_all_reduce_ishmem";
    check_all_reduce_args(input, output, rank, world_size, op_name);
    const auto topology = validate_topology(rdma_edges, world_size, op_name);

    if (input.numel() == 0) {
        return output;
    }

    const int device_index = input.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    // Two parity buffers of world_size inbox slots, and one signal bank set per parity.
    const size_t shard_bytes = static_cast<size_t>(input.numel()) * static_cast<size_t>(input.element_size());
    const size_t parity_bytes = shard_bytes * static_cast<size_t>(world_size);
    auto& allocation = runtime_state().one_shot_allreduce;
    const bool use_ll = shard_bytes % 4 == 0 && shard_bytes <= ll_max_bytes();
    const size_t ll_offset = align_up(parity_bytes * 2, 64);
    const size_t ll_parity_bytes = shard_bytes * 2 * static_cast<size_t>(world_size);  // one 8-byte word per payload word
    ensure_allocation(
        allocation, use_ll ? ll_offset + ll_parity_bytes * 2 : parity_bytes * 2, world_size, queue, /*pad_regions=*/2 * kOneShotPhases + 1);
    auto* data = static_cast<uint8_t*>(allocation.data);

    std::vector<int64_t> peer_data_ptrs;
    std::vector<int64_t> peer_pad_ptrs;
    resolve_direct_peers(device_index, topology, data, allocation.pad, rank, world_size, peer_data_ptrs, peer_pad_ptrs, op_name);

    int32_t num_wg = 1;
    int64_t elements_per_wg = input.numel();
    const int32_t threads = threads_per_work_group();
    const int64_t vector_width = std::max<int64_t>(1, 16 / input.element_size());
    compute_launch(
        input.numel(), threads, vector_width, slice_limit("RING_ISHMEM_ONE_SHOT_ALLREDUCE_MAX_WG", world_size), num_wg, elements_per_wg);
    const uint64_t tag = next_tag(allocation);
    const int64_t parity = static_cast<int64_t>(tag & 1);
    const int64_t pad_offset = parity * kOneShotPhases * world_size * num_wg;
    auto* sync = reinterpret_cast<uint32_t*>(allocation.pad + 2 * kOneShotPhases * world_size * kMaxWorkGroups);
    for (auto& pointer : peer_pad_ptrs) {
        if (pointer != 0) {
            pointer += pad_offset * static_cast<int64_t>(sizeof(uint64_t));
        }
    }
    const auto scratch = upload_peer_scratch(peer_data_ptrs, peer_pad_ptrs, topology, input, queue);

    AT_DISPATCH_FLOAT_HALF_BFLOAT16(input.scalar_type(), op_name, [&] {
        const int64_t data_offset = parity * input.numel() * world_size;
        auto kernel = OneShotAllReduceISHMEMKernel<scalar_t>{
            input.data_ptr<scalar_t>(),
            reinterpret_cast<scalar_t*>(data) + data_offset,
            output.data_ptr<scalar_t>(),
            Signals{allocation.pad + pad_offset,
                    allocation.tag_buf,
                    scratch.peer_pad_ptrs.data_ptr<int64_t>(),
                    scratch.uses_nic.data_ptr<int32_t>(),
                    static_cast<int32_t>(world_size),
                    num_wg,
                    tag},
            sync,
            use_ll ? reinterpret_cast<uint64_t*>(data + ll_offset + parity * ll_parity_bytes) : nullptr,
            scratch.peer_data_ptrs.data_ptr<int64_t>(),
            data_offset,
            input.numel(),
            elements_per_wg,
            num_wg,
            static_cast<int32_t>(rank),
            static_cast<int32_t>(world_size)};
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(world_size - 1) *
                                                              static_cast<size_t>(threads)),
                                               sycl::range<1>(static_cast<size_t>(threads))),
                             kernel);
        });
    });
    return output;
}

at::Tensor two_shot_all_reduce_ishmem(
    const at::Tensor& input, at::Tensor output, int64_t rank, int64_t world_size, const std::vector<int64_t>& rdma_edges) {
    constexpr const char* op_name = "two_shot_all_reduce_ishmem";
    check_all_reduce_args(input, output, rank, world_size, op_name);
    TORCH_CHECK(input.numel() % world_size == 0, op_name, ": input.numel() must be divisible by world_size");
    const auto topology = validate_topology(rdma_edges, world_size, op_name);

    if (input.numel() == 0) {
        return output;
    }

    const int device_index = input.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    const int64_t chunk_numel = input.numel() / world_size;
    const int64_t parity_numel = two_shot_slot_chunks(world_size) * chunk_numel;
    const size_t parity_bytes = static_cast<size_t>(parity_numel) * static_cast<size_t>(input.element_size());
    auto& allocation = runtime_state().two_shot_allreduce;
    const size_t chunk_bytes = static_cast<size_t>(chunk_numel) * static_cast<size_t>(input.element_size());
    const bool use_ll = chunk_bytes % 4 == 0 && chunk_bytes <= ll_max_bytes();
    const size_t ll_offset = align_up(parity_bytes * 2, 64);
    const size_t ll_parity_bytes = chunk_bytes * 2 * 4 * static_cast<size_t>(world_size);  // 4 regions of world_size chunks
    ensure_allocation(
        allocation, use_ll ? ll_offset + ll_parity_bytes * 2 : parity_bytes * 2, world_size, queue, /*pad_regions=*/2 * kTwoShotPhases + 1);
    auto* data = static_cast<uint8_t*>(allocation.data);

    std::vector<int64_t> peer_data_ptrs;
    std::vector<int64_t> peer_pad_ptrs;
    resolve_direct_peers(device_index, topology, data, allocation.pad, rank, world_size, peer_data_ptrs, peer_pad_ptrs, op_name);

    int32_t num_wg = 1;
    int64_t elements_per_wg = chunk_numel;
    const int32_t threads = threads_per_work_group();
    const int64_t vector_width = std::max<int64_t>(1, 16 / input.element_size());
    compute_launch(
        chunk_numel, threads, vector_width, slice_limit("RING_ISHMEM_TWO_SHOT_ALLREDUCE_MAX_WG", world_size), num_wg, elements_per_wg);
    // Large messages are pipelined in blocks; LL messages are a single block.
    int64_t block_elems = elements_per_wg;
    if (!use_ll) {
        const int64_t requested = static_cast<int64_t>(pipeline_block_bytes()) / input.element_size();
        block_elems = std::clamp<int64_t>(requested / vector_width * vector_width, vector_width, elements_per_wg);
    }
    int32_t blocks_per_slice = static_cast<int32_t>((elements_per_wg + block_elems - 1) / block_elems);
    while (static_cast<int64_t>(num_wg) * blocks_per_slice > kMaxWorkGroups) {
        block_elems = std::min<int64_t>(elements_per_wg, block_elems * 2);
        blocks_per_slice = static_cast<int32_t>((elements_per_wg + block_elems - 1) / block_elems);
    }
    const int32_t signal_stride = num_wg * blocks_per_slice;
    const uint64_t tag = next_tag(allocation);
    const int64_t parity = static_cast<int64_t>(tag & 1);
    const int64_t pad_offset = parity * kTwoShotPhases * world_size * signal_stride;
    auto* sync = reinterpret_cast<uint32_t*>(allocation.pad + 2 * kTwoShotPhases * world_size * kMaxWorkGroups);
    for (auto& pointer : peer_pad_ptrs) {
        if (pointer != 0) {
            pointer += pad_offset * static_cast<int64_t>(sizeof(uint64_t));
        }
    }
    const auto scratch = upload_peer_scratch(peer_data_ptrs, peer_pad_ptrs, topology, input, queue);

    AT_DISPATCH_FLOAT_HALF_BFLOAT16(input.scalar_type(), op_name, [&] {
        const int64_t data_offset = parity * parity_numel;
        auto kernel = TwoShotAllReduceISHMEMKernel<scalar_t>{
            input.data_ptr<scalar_t>(),
            reinterpret_cast<scalar_t*>(data) + data_offset,
            output.data_ptr<scalar_t>(),
            Signals{allocation.pad + pad_offset,
                    allocation.tag_buf,
                    scratch.peer_pad_ptrs.data_ptr<int64_t>(),
                    scratch.uses_nic.data_ptr<int32_t>(),
                    static_cast<int32_t>(world_size),
                    signal_stride,
                    tag},
            sync,
            use_ll ? reinterpret_cast<uint64_t*>(data + ll_offset + parity * ll_parity_bytes) : nullptr,
            scratch.peer_data_ptrs.data_ptr<int64_t>(),
            data_offset,
            chunk_numel,
            elements_per_wg,
            num_wg,
            static_cast<int32_t>(rank),
            static_cast<int32_t>(world_size),
            block_elems,
            blocks_per_slice};
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(world_size - 1) *
                                                              static_cast<size_t>(threads)),
                                               sycl::range<1>(static_cast<size_t>(threads))),
                             kernel);
        });
    });
    return output;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "one_shot_all_reduce_ishmem(Tensor input, Tensor(a!) output, int rank, "
        "int world_size, int[] rdma_edges) -> Tensor(a!)");
    m.def(
        "two_shot_all_reduce_ishmem(Tensor input, Tensor(a!) output, int rank, "
        "int world_size, int[] rdma_edges) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("one_shot_all_reduce_ishmem", TORCH_FN(deep_symm::ring_ishmem::one_shot_all_reduce_ishmem));
    m.impl("two_shot_all_reduce_ishmem", TORCH_FN(deep_symm::ring_ishmem::two_shot_all_reduce_ishmem));
}
