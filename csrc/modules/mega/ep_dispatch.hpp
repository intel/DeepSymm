#pragma once

#include <cstdint>
#include <optional>
#include <type_traits>
#include <sycl/sycl.hpp>
#include <torch/types.h>

#include "csrc/modules/moe_tp/ring_signal.hpp"

namespace deep_ep::mega_moe {

constexpr int kLLSubgroup = 16;
constexpr int kLLThreads = 256;
constexpr int kLLPushThreads = 40 * kLLSubgroup;
constexpr int kLLMaxRanks = 32;

struct EpDispatchLLParams {
    const int64_t* peers;
    const uint8_t* x;
    const uint8_t* x_sf;
    const int32_t* topk_idx;
    int64_t data_offset;
    int64_t sf_offset;
    int64_t row_bytes;
    int64_t sf_bytes;
    int tokens;
    int topk;
    int experts_per_rank;
    int rank;
    int ranks;
    int groups;
    int slot;
    uint32_t tag;
    bool direct = false;  // 8 ranks: push straight to every destination, no partner relay
    const float* topk_weights = nullptr;
    int64_t topk_offset = -1;  // < 0: top-k ids are not sent
    int64_t weights_offset = -1;
    int64_t meta_offset = -1;     // >= 0: packed layout, uint32 [8] meta per row (see ep_dispatch_ll_packed_device)
    int32_t* counters = nullptr;  // packed: int32 [2][kLLPackedMaxRanks] sender slot counters, one set per slot
    int valid_tokens = 0;         // actual source rows; tokens is the inbox row stride
};

constexpr int kLLPackedMaxRanks = 8;
constexpr int kLLMetaBytes = 32;

inline void invalidate_ugm_sys_acquire() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#endif
}

inline uint32_t load_uncached_sys(const uint32_t* addr) {
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t value;
    asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(value) : "rw"(addr) : "memory");
    return value;
#else
    return *addr;
#endif
}

inline void wait_ge_sys(const uint32_t* addr, uint32_t tag) {
    while (static_cast<int32_t>(load_uncached_sys(addr) - tag) < 0) {
    }
}

inline void signal_sys(uint32_t* addr, uint32_t tag) {
    store_signal_sys<kLLSubgroup>(addr, tag);
}

enum class EpLLPeers { All, Socket, Partner, SocketAndPartner, SocketIncludingSelf, Self };

inline bool ep_ll_peer(const EpDispatchLLParams& p, int peer, EpLLPeers mode) {
    if (peer >= p.ranks)
        return false;
    if (mode == EpLLPeers::Self)
        return peer == p.rank;
    if (mode == EpLLPeers::SocketIncludingSelf)
        return (peer & 4) == (p.rank & 4);
    if (peer == p.rank)
        return false;
    if (mode == EpLLPeers::All)
        return true;
    if (mode == EpLLPeers::Partner)
        return peer == (p.rank ^ 4);
    if (mode == EpLLPeers::Socket)
        return (peer & 4) == (p.rank & 4);
    return (peer & 4) == (p.rank & 4) || peer == (p.rank ^ 4);
}

inline void publish_ep_ll_group(
    const EpDispatchLLParams& p, sycl::nd_item<1> item, int group, int phase = 0, EpLLPeers mode = EpLLPeers::All) {
    item.barrier(sycl::access::fence_space::global_and_local);
    flush_ugm_sys_release();
    item.barrier(sycl::access::fence_space::global_and_local);
    const int lid = int(item.get_local_id(0));
    if (ep_ll_peer(p, lid, mode)) {
        auto* flags = reinterpret_cast<uint32_t*>(p.peers[lid]);
        signal_sys(flags + (phase * p.ranks + p.rank) * p.groups + group, p.tag);
    }
}

inline void wait_ep_ll_group(const EpDispatchLLParams& p, sycl::nd_item<1> item, int group, int phase, EpLLPeers mode) {
    const int lid = int(item.get_local_id(0));
    if (ep_ll_peer(p, lid, mode)) {
        const auto* flags = reinterpret_cast<const uint32_t*>(p.peers[p.rank]);
        wait_ge_sys(flags + (phase * p.ranks + lid) * p.groups + group, p.tag);
    }
}

inline void finish_ep_ll_acquire(sycl::nd_item<1> item) {
    item.barrier(sycl::access::fence_space::global_and_local);
    if (item.get_local_id(0) == 0)
        invalidate_ugm_sys_acquire();
    item.barrier(sycl::access::fence_space::global_and_local);
}

template <bool WaitAllGroups>
inline void acquire_ep_ll_groups(const EpDispatchLLParams& p, sycl::nd_item<1> item, int phase = 0, EpLLPeers mode = EpLLPeers::All) {
    const int first = WaitAllGroups ? 0 : int(item.get_group(0));
    const int stride = WaitAllGroups ? 1 : int(item.get_group_range(0));
    for (int group = first; group < p.groups; group += stride)
        wait_ep_ll_group(p, item, group, phase, mode);
    finish_ep_ll_acquire(item);
}

// `row` indexes the [ranks][tokens] rows of the current slot: source * tokens + token (or packed position).
inline uint8_t* ep_ll_slot_row(const EpDispatchLLParams& p, int peer, int64_t row, int64_t offset, int64_t bytes) {
    return reinterpret_cast<uint8_t*>(p.peers[peer]) + offset + (int64_t(p.slot) * p.ranks * p.tokens + row) * bytes;
}

inline uint8_t* ep_ll_row(const EpDispatchLLParams& p, int peer, int source, int token, int64_t offset, int64_t bytes) {
    return ep_ll_slot_row(p, peer, int64_t(source) * p.tokens + token, offset, bytes);
}

template <typename Vec>
inline void ep_ll_store_remote(Vec* dst, const Vec& value) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (sizeof(Vec) == 32) {
        using Raw = uint32_t __attribute__((ext_vector_type(8)));
        Raw raw;
        __builtin_memcpy(&raw, &value, 32);
        asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32x8" : : "rw"(dst), "rw"(raw) : "memory");
    } else {
        *dst = value;
    }
#else
    *dst = value;
#endif
}

template <typename Vec>
inline Vec ep_ll_load_uncached(const Vec* src) {
#if defined(__SYCL_DEVICE_ONLY__)
    if constexpr (sizeof(Vec) == 32) {
        using Raw = uint32_t __attribute__((ext_vector_type(8)));
        Raw raw;
        asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32x8 flat[%1]:a64" : "=rw"(raw) : "rw"(src) : "memory");
        Vec value;
        __builtin_memcpy(&value, &raw, 32);
        return value;
    }
#endif
    return *src;
}

template <int Bytes>
inline void push_ep_ll_data(const EpDispatchLLParams& p, int lid, int threads, int token, int source, uint32_t mask, const uint8_t* data) {
    using Vec = sycl::vec<uint32_t, Bytes / 4>;
    for (int64_t v = lid; v < p.row_bytes / Bytes; v += threads) {
        const Vec value = reinterpret_cast<const Vec*>(data)[v];
        for (uint32_t m = mask; m; m &= m - 1)
            reinterpret_cast<Vec*>(ep_ll_row(p, sycl::ctz(m), source, token, p.data_offset, p.row_bytes))[v] = value;
    }
}

template <bool SubgroupRows = false>
inline void push_ep_ll_row(
    const EpDispatchLLParams& p, sycl::nd_item<1> item, int token, int source, uint32_t mask, const uint8_t* data, const uint8_t* scales) {
    const int threads = SubgroupRows ? kLLSubgroup : int(item.get_local_range(0));
    const int lid = SubgroupRows ? int(item.get_local_id(0)) % kLLSubgroup : int(item.get_local_id(0));
    if (SubgroupRows && (p.row_bytes | p.data_offset | reinterpret_cast<uintptr_t>(data)) % 32 == 0)
        push_ep_ll_data<32>(p, lid, threads, token, source, mask, data);
    else
        push_ep_ll_data<16>(p, lid, threads, token, source, mask, data);
    if (p.sf_bytes && p.sf_bytes % 4 == 0) {
        for (int64_t v = lid; v < p.sf_bytes / 4; v += threads) {
            const uint32_t value = reinterpret_cast<const uint32_t*>(scales)[v];
            for (uint32_t m = mask; m; m &= m - 1)
                reinterpret_cast<uint32_t*>(ep_ll_row(p, sycl::ctz(m), source, token, p.sf_offset, p.sf_bytes))[v] = value;
        }
    } else if (p.sf_bytes) {
        for (int64_t v = lid; v < p.sf_bytes; v += threads) {
            const uint8_t value = scales[v];
            for (uint32_t m = mask; m; m &= m - 1)
                ep_ll_row(p, sycl::ctz(m), source, token, p.sf_offset, p.sf_bytes)[v] = value;
        }
    }
}

// Copies one token's top-k ids (and weights) to every rank in `dests`; the rows are 4-byte words.
template <bool SubgroupRows = false>
inline void push_ep_ll_topk(const EpDispatchLLParams& p,
                            sycl::nd_item<1> item,
                            int token,
                            int source,
                            uint32_t dests,
                            const uint32_t* ids,
                            const uint32_t* weights) {
    const int threads = SubgroupRows ? kLLSubgroup : int(item.get_local_range(0));
    const int lid = SubgroupRows ? int(item.get_local_id(0)) % kLLSubgroup : int(item.get_local_id(0));
    const int64_t bytes = int64_t(p.topk) * sizeof(uint32_t);
    for (int v = lid; v < p.topk; v += threads) {
        for (uint32_t m = dests; m; m &= m - 1) {
            const int peer = sycl::ctz(m);
            reinterpret_cast<uint32_t*>(ep_ll_row(p, peer, source, token, p.topk_offset, bytes))[v] = ids[v];
            if (weights)
                reinterpret_cast<uint32_t*>(ep_ll_row(p, peer, source, token, p.weights_offset, bytes))[v] = weights[v];
        }
    }
}

template <bool WaitAllGroups, bool SubgroupRows = false>
inline void ep_dispatch_ll_device(const EpDispatchLLParams& p, const sycl::nd_item<1>& item) {
    const int wg = int(item.get_group(0));
    const int lid = int(item.get_local_id(0));
    const int workers = int(item.get_group_range(0));
    const int row_group = SubgroupRows ? lid / kLLSubgroup : 0;
    const int row_groups = SubgroupRows ? int(item.get_local_range(0)) / kLLSubgroup : 1;
    const int row_lane = SubgroupRows ? lid % kLLSubgroup : lid;
    using TokenIndex = std::conditional_t<SubgroupRows, int64_t, int>;
    const bool hier8 = p.ranks == 8 && !p.direct;
    const uint32_t socket_mask = 0xfu << (p.rank & 4);
    for (int group = wg; group < p.groups; group += workers) {
        for (TokenIndex t = TokenIndex(group) + TokenIndex(row_group) * p.groups; t < p.tokens; t += TokenIndex(p.groups) * row_groups) {
            uint32_t mask = 0;
            for (int k = 0; k < p.topk; ++k) {
                const int expert = p.topk_idx[int64_t(t) * p.topk + k];
                if (expert >= 0)
                    mask |= 1u << (expert / p.experts_per_rank);
            }
            mask &= ~(1u << p.rank);
            if (hier8) {
                const int partner = p.rank ^ 4;
                const uint32_t remote = mask & ~socket_mask;
                // Own-source inbox rows are otherwise unused; reserve their first word
                // for the partner's relay mask without increasing the payload allocation.
                if (row_lane == 0)
                    *reinterpret_cast<uint32_t*>(ep_ll_row(p, partner, partner, t, p.data_offset, p.row_bytes)) = remote;
                mask = (mask & socket_mask) | (remote ? 1u << partner : 0u);
            }
            if (mask)
                push_ep_ll_row<SubgroupRows>(
                    p, item, t, p.rank, mask, p.x + int64_t(t) * p.row_bytes, p.x_sf ? p.x_sf + int64_t(t) * p.sf_bytes : nullptr);
            if (p.topk_offset >= 0) {
                // Ids go to every other rank (not only the routed ones) so no inbox row holds stale ids.
                const uint32_t everyone = (p.ranks >= 32 ? ~0u : (1u << p.ranks) - 1) & ~(1u << p.rank);
                const uint32_t dests = hier8 ? ((socket_mask | (1u << (p.rank ^ 4))) & everyone) : everyone;
                push_ep_ll_topk<SubgroupRows>(
                    p,
                    item,
                    t,
                    p.rank,
                    dests,
                    reinterpret_cast<const uint32_t*>(p.topk_idx) + int64_t(t) * p.topk,
                    p.topk_weights ? reinterpret_cast<const uint32_t*>(p.topk_weights) + int64_t(t) * p.topk : nullptr);
            }
        }
        publish_ep_ll_group(p, item, group, 0, hier8 ? EpLLPeers::SocketAndPartner : EpLLPeers::All);
        if (hier8) {
            wait_ep_ll_group(p, item, group, 0, EpLLPeers::SocketAndPartner);
            finish_ep_ll_acquire(item);
            const int source = p.rank ^ 4;
            for (TokenIndex t = TokenIndex(group) + TokenIndex(row_group) * p.groups; t < p.tokens;
                 t += TokenIndex(p.groups) * row_groups) {
                const uint32_t mask =
                    *reinterpret_cast<const uint32_t*>(ep_ll_row(p, p.rank, p.rank, t, p.data_offset, p.row_bytes)) & ~(1u << p.rank);
                if (mask)
                    push_ep_ll_row<SubgroupRows>(p,
                                                 item,
                                                 t,
                                                 source,
                                                 mask,
                                                 ep_ll_row(p, p.rank, source, t, p.data_offset, p.row_bytes),
                                                 p.sf_bytes ? ep_ll_row(p, p.rank, source, t, p.sf_offset, p.sf_bytes) : nullptr);
                if (p.topk_offset >= 0) {
                    // Relay the partner's ids to this socket; the cross-socket ranks never receive them directly.
                    const int64_t bytes = int64_t(p.topk) * sizeof(uint32_t);
                    push_ep_ll_topk<SubgroupRows>(
                        p,
                        item,
                        t,
                        source,
                        socket_mask & ~(1u << p.rank),
                        reinterpret_cast<const uint32_t*>(ep_ll_row(p, p.rank, source, t, p.topk_offset, bytes)),
                        p.topk_weights ? reinterpret_cast<const uint32_t*>(ep_ll_row(p, p.rank, source, t, p.weights_offset, bytes))
                                       : nullptr);
                }
            }
            publish_ep_ll_group(p, item, group, 1, EpLLPeers::SocketIncludingSelf);
        }
    }
    // A fused compute WG must acquire all producer groups, not only its matching group.
    acquire_ep_ll_groups<WaitAllGroups>(p, item, hier8 ? 1 : 0, hier8 ? EpLLPeers::SocketIncludingSelf : EpLLPeers::All);
}

template <bool SubgroupRows>
inline int ep_ll_broadcast(const sycl::nd_item<1>& item, int value, int lane) {
    if constexpr (SubgroupRows)
        return sycl::select_from_group(item.get_sub_group(), value, lane);
    else
        return sycl::group_broadcast(item.get_group(), value, lane);
}

// Claims the next packed slot of every destination in `mask` (one atomic per destination); slots[d] is meaningful
// only for the set bits. Every lane of the row's work-group (or sub-group) must call it.
template <bool SubgroupRows>
inline void ep_ll_claim_slots(
    const EpDispatchLLParams& p, const sycl::nd_item<1>& item, int* counters, uint32_t mask, int (&slots)[kLLPackedMaxRanks]) {
    const int lane = SubgroupRows ? int(item.get_local_id(0)) % kLLSubgroup : int(item.get_local_id(0));
    int claimed = 0;
    if (lane < p.ranks && ((mask >> lane) & 1u))
        claimed = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                      counters[lane])
                      .fetch_add(1);
    for (int d = 0; d < kLLPackedMaxRanks; ++d)
        slots[d] = d < p.ranks ? ep_ll_broadcast<SubgroupRows>(item, claimed, d) : 0;
}

template <int Bytes>
inline void push_ep_ll_packed_data(
    const EpDispatchLLParams& p, int lid, int threads, uint32_t mask, const int64_t (&rows)[kLLPackedMaxRanks], const uint8_t* data) {
    using Vec = sycl::vec<uint32_t, Bytes / 4>;
    for (int64_t v = lid; v < p.row_bytes / Bytes; v += threads) {
        const Vec value = reinterpret_cast<const Vec*>(data)[v];
        for (uint32_t m = mask; m; m &= m - 1) {
            const int peer = sycl::ctz(m);
            reinterpret_cast<Vec*>(ep_ll_slot_row(p, peer, rows[peer], p.data_offset, p.row_bytes))[v] = value;
        }
    }
}

// Copies one row (data, scales, ids, weights) to row rows[peer] of every peer in `mask`; peers in `meta_mask` also
// get the row's (token, tag) meta entry.
template <bool SubgroupRows>
inline void push_ep_ll_packed(const EpDispatchLLParams& p,
                              const sycl::nd_item<1>& item,
                              uint32_t mask,
                              uint32_t meta_mask,
                              const int64_t (&rows)[kLLPackedMaxRanks],
                              const uint8_t* data,
                              const uint8_t* scales,
                              const uint32_t* ids,
                              const uint32_t* weights,
                              uint32_t token) {
    const int threads = SubgroupRows ? kLLSubgroup : int(item.get_local_range(0));
    const int lid = SubgroupRows ? int(item.get_local_id(0)) % kLLSubgroup : int(item.get_local_id(0));
    if (SubgroupRows && (p.row_bytes | p.data_offset | reinterpret_cast<uintptr_t>(data)) % 32 == 0)
        push_ep_ll_packed_data<32>(p, lid, threads, mask, rows, data);
    else
        push_ep_ll_packed_data<16>(p, lid, threads, mask, rows, data);
    if (p.sf_bytes && p.sf_bytes % 4 == 0) {
        for (int64_t v = lid; v < p.sf_bytes / 4; v += threads) {
            const uint32_t value = reinterpret_cast<const uint32_t*>(scales)[v];
            for (uint32_t m = mask; m; m &= m - 1) {
                const int peer = sycl::ctz(m);
                reinterpret_cast<uint32_t*>(ep_ll_slot_row(p, peer, rows[peer], p.sf_offset, p.sf_bytes))[v] = value;
            }
        }
    } else if (p.sf_bytes) {
        for (int64_t v = lid; v < p.sf_bytes; v += threads) {
            const uint8_t value = scales[v];
            for (uint32_t m = mask; m; m &= m - 1) {
                const int peer = sycl::ctz(m);
                ep_ll_slot_row(p, peer, rows[peer], p.sf_offset, p.sf_bytes)[v] = value;
            }
        }
    }
    const int64_t topk_bytes = int64_t(p.topk) * sizeof(uint32_t);
    for (int v = lid; v < p.topk; v += threads) {
        for (uint32_t m = mask; m; m &= m - 1) {
            const int peer = sycl::ctz(m);
            reinterpret_cast<uint32_t*>(ep_ll_slot_row(p, peer, rows[peer], p.topk_offset, topk_bytes))[v] = ids[v];
            if (weights)
                reinterpret_cast<uint32_t*>(ep_ll_slot_row(p, peer, rows[peer], p.weights_offset, topk_bytes))[v] = weights[v];
        }
    }
    if (lid == 0) {
        for (uint32_t m = meta_mask; m; m &= m - 1) {
            const int peer = sycl::ctz(m);
            *reinterpret_cast<sycl::vec<uint32_t, 2>*>(ep_ll_slot_row(p, peer, rows[peer], p.meta_offset, kLLMetaBytes)) =
                sycl::vec<uint32_t, 2>(token, p.tag);
        }
    }
}

// Packed layout (meta_offset >= 0): the rows a receiver gets from one source fill slots [0, count) of that source's
// region, as in EP v2. The source claims the final slot of every destination from its per-destination atomic
// counter, so the order within a source is not deterministic. Each row carries a meta entry (source token, tag);
// a receiver counts a source's rows as the entries holding the current tag. With the 8-rank relay, a cross-socket
// row is staged by token in the partner's own-source rows with meta (routed ranks of the partner's socket, tag,
// -, -, their slots by rank & 3); the partner forwards it to those slots, including its own.
template <bool SubgroupRows>
inline void ep_dispatch_ll_packed_device(const EpDispatchLLParams& p, const sycl::nd_item<1>& item) {
    const int wg = int(item.get_group(0));
    const int lid = int(item.get_local_id(0));
    const int workers = int(item.get_group_range(0));
    const int row_group = SubgroupRows ? lid / kLLSubgroup : 0;
    const int row_groups = SubgroupRows ? int(item.get_local_range(0)) / kLLSubgroup : 1;
    const int row_lane = SubgroupRows ? lid % kLLSubgroup : lid;
    using TokenIndex = std::conditional_t<SubgroupRows, int64_t, int>;
    using Meta = sycl::vec<uint32_t, kLLMetaBytes / 4>;
    const bool hier8 = p.ranks == 8 && !p.direct;
    const uint32_t socket_mask = 0xfu << (p.rank & 4);
    const int partner = p.rank ^ 4;
    // The other slot's counters were last used by the previous call, which completed earlier on this stream.
    if (wg == 0 && lid < kLLPackedMaxRanks)
        p.counters[(p.slot ^ 1) * kLLPackedMaxRanks + lid] = 0;
    const int64_t topk_bytes = int64_t(p.topk) * sizeof(uint32_t);
    for (int group = wg; group < p.groups; group += workers) {
        for (TokenIndex t = TokenIndex(group) + TokenIndex(row_group) * p.groups; t < p.valid_tokens;
             t += TokenIndex(p.groups) * row_groups) {
            uint32_t mask = 0;
            for (int k = 0; k < p.topk; ++k) {
                const int expert = p.topk_idx[int64_t(t) * p.topk + k];
                if (expert >= 0)
                    mask |= 1u << (expert / p.experts_per_rank);
            }
            mask &= ~(1u << p.rank);
            int slots[kLLPackedMaxRanks];
            ep_ll_claim_slots<SubgroupRows>(p, item, p.counters + p.slot * kLLPackedMaxRanks, mask, slots);
            int64_t rows[kLLPackedMaxRanks];
            for (int d = 0; d < kLLPackedMaxRanks; ++d)
                rows[d] = int64_t(p.rank) * p.tokens + slots[d];
            // Final destinations get a meta entry; the staged partner row instead carries the relay meta.
            const uint32_t final_dests = hier8 ? mask & socket_mask : mask;
            uint32_t direct = final_dests;
            if (hier8) {
                const uint32_t remote = mask & ~socket_mask;
                if (row_lane == 0) {
                    const int base = partner & 4;
                    *reinterpret_cast<Meta*>(ep_ll_slot_row(p, partner, int64_t(partner) * p.tokens + t, p.meta_offset, kLLMetaBytes)) =
                        Meta(remote, p.tag, 0, 0, slots[base], slots[base + 1], slots[base + 2], slots[base + 3]);
                }
                if (remote) {
                    direct |= 1u << partner;
                    rows[partner] = int64_t(partner) * p.tokens + t;
                }
            }
            if (direct)
                push_ep_ll_packed<SubgroupRows>(
                    p,
                    item,
                    direct,
                    final_dests,
                    rows,
                    p.x + int64_t(t) * p.row_bytes,
                    p.x_sf ? p.x_sf + int64_t(t) * p.sf_bytes : nullptr,
                    reinterpret_cast<const uint32_t*>(p.topk_idx) + int64_t(t) * p.topk,
                    p.topk_weights ? reinterpret_cast<const uint32_t*>(p.topk_weights) + int64_t(t) * p.topk : nullptr,
                    uint32_t(t));
        }
        publish_ep_ll_group(p, item, group, 0, hier8 ? EpLLPeers::SocketAndPartner : EpLLPeers::All);
        if (hier8) {
            wait_ep_ll_group(p, item, group, 0, EpLLPeers::SocketAndPartner);
            finish_ep_ll_acquire(item);
            for (TokenIndex t = TokenIndex(group) + TokenIndex(row_group) * p.groups; t < p.tokens;
                 t += TokenIndex(p.groups) * row_groups) {
                const int64_t staged = int64_t(p.rank) * p.tokens + t;
                const Meta meta = *reinterpret_cast<const Meta*>(ep_ll_slot_row(p, p.rank, staged, p.meta_offset, kLLMetaBytes));
                const uint32_t relay = meta[0];
                // The partner tags a meta entry for every one of its tokens, so a stale tag ends its tokens.
                if (meta[1] != p.tag)
                    break;
                if (!relay)
                    continue;
                int64_t rows[kLLPackedMaxRanks];
                for (int d = 0; d < kLLPackedMaxRanks; ++d)
                    rows[d] = int64_t(partner) * p.tokens + meta[4 + (d & 3)];
                push_ep_ll_packed<SubgroupRows>(
                    p,
                    item,
                    relay,
                    relay,
                    rows,
                    ep_ll_slot_row(p, p.rank, staged, p.data_offset, p.row_bytes),
                    p.sf_bytes ? ep_ll_slot_row(p, p.rank, staged, p.sf_offset, p.sf_bytes) : nullptr,
                    reinterpret_cast<const uint32_t*>(ep_ll_slot_row(p, p.rank, staged, p.topk_offset, topk_bytes)),
                    p.weights_offset >= 0
                        ? reinterpret_cast<const uint32_t*>(ep_ll_slot_row(p, p.rank, staged, p.weights_offset, topk_bytes))
                        : nullptr,
                    uint32_t(t));
            }
            publish_ep_ll_group(p, item, group, 1, EpLLPeers::SocketIncludingSelf);
        }
    }
    acquire_ep_ll_groups<false>(p, item, hier8 ? 1 : 0, hier8 ? EpLLPeers::SocketIncludingSelf : EpLLPeers::All);
}

// Collective push, one copy per destination rank. topk_idx must contain -1 or
// expert IDs in [0, ranks * experts_per_rank); all ranks use the same geometry
// and increasing tag. Own tokens stay in x and are not copied into the inbox.
// peers: int64 bases of symmetric byte regions, each containing:
//   flags uint32[phases * ranks * groups], then data [2][ranks][tokens][row_bytes],
//   then (MX types) UE8M0 scales [2][ranks][tokens][hidden / 32].
// The slot is tag & 1. Same-stream consumers must finish before the next call;
// two slots prevent a fast source from overwriting a slower receiver's input.
// MXFP4 x is packed e2m1; MXFP8 x is e4m3/e5m2. Scales are raw UE8M0 bytes
// or four bytes packed into each int32. FP16/BF16 x takes no scales.
// Eight ranks use 2x4 hierarchy (partner=rank^4), two signal phases, and reserve
// own-source inbox rows for relay masks. direct=true skips the relay at 8 ranks and
// pushes straight to each destination (one phase used; the region layout is unchanged).
// Other world sizes use one signal phase.
// topk_offset >= 0 also sends each token's topk_idx and float32 topk_weights (required then, at weights_offset)
// to every other rank: int32 [2][ranks][tokens][topk] regions after the scales, relayed through the
// partner at 8 ranks. Every row is rewritten each call, so a receiver reads a complete (source, token) table.
// meta_offset >= 0 selects the packed layout (at most 8 ranks; topk_offset and topk_weights required): rows are
// packed per source as described at ep_dispatch_ll_packed_device, only routed rows carry ids / weights, and
// 32-byte meta rows [2][ranks][tokens] follow at meta_offset. counters is a zero-initialized int32
// [2 * kLLPackedMaxRanks] tensor owned by the caller and reused by every call on the same buffer.
void ep_dispatch_ll(const torch::Tensor& peers,
                    const torch::Tensor& x,
                    const c10::optional<torch::Tensor>& x_sf,
                    const torch::Tensor& topk_idx,
                    int64_t rank,
                    int64_t experts_per_rank,
                    int64_t groups,
                    int64_t data_offset,
                    int64_t sf_offset,
                    int64_t tag,
                    bool direct = false,
                    int64_t topk_offset = -1,
                    const c10::optional<torch::Tensor>& topk_weights = c10::nullopt,
                    int64_t weights_offset = -1,
                    int64_t meta_offset = -1,
                    const c10::optional<torch::Tensor>& counters = c10::nullopt,
                    int64_t capacity = -1);

// Packed-dispatch copy-out: output row i (and output_sf row i) is recv row index[i] for index[i] >= 0, otherwise
// x row -index[i] - 1 (this rank's own tokens); data and scales are copied in one launch.
void ep_dispatch_copy(const torch::Tensor& recv,
                      const c10::optional<torch::Tensor>& recv_sf,
                      const torch::Tensor& x,
                      const c10::optional<torch::Tensor>& x_sf,
                      const torch::Tensor& index,
                      const torch::Tensor& output,
                      const c10::optional<torch::Tensor>& output_sf);

// Expanded-dispatch local permute: row `token` of x (and x_sf) goes to row scatter[token, k] of output (and
// output_sf) for every k with scatter >= 0; data and scales are copied in one launch. With `index` (packed
// dispatch), token t instead reads recv row index[t] if index[t] >= 0, else x row -index[t] - 1.
void ep_local_permute(const torch::Tensor& x,
                      const c10::optional<torch::Tensor>& x_sf,
                      const torch::Tensor& scatter,
                      const torch::Tensor& output,
                      const c10::optional<torch::Tensor>& output_sf,
                      const c10::optional<torch::Tensor>& recv = c10::nullopt,
                      const c10::optional<torch::Tensor>& recv_sf = c10::nullopt,
                      const c10::optional<torch::Tensor>& index = c10::nullopt);

}  // namespace deep_ep::mega_moe
