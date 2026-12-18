#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <sycl/sycl.hpp>
#include <torch/types.h>

#include "csrc/modules/moe_tp/ring_signal.hpp"

namespace deep_ep::mega_moe {

constexpr int kLLSubgroup = 16;
constexpr int kLLThreads = 256;
constexpr int kLLMaxRanks = 32;

// groups == 0 picks the all-reduce default for the rank's message (tokens * row_bytes): one work-group per
// 16 KiB, rounded up, within [4, 32] (more groups make the cross-GPU signals dominate), capped by the flag area.
inline int64_t ep_ll_resolve_groups(int64_t groups, int64_t tokens, int64_t row_bytes, int64_t ranks, int64_t data_offset) {
    if (groups != 0)
        return groups;
    constexpr int64_t kBytesPerGroup = 16 * 1024, kMinGroups = 4, kMaxGroups = 32;
    const int64_t wanted = std::clamp<int64_t>((tokens * row_bytes + kBytesPerGroup - 1) / kBytesPerGroup, kMinGroups, kMaxGroups);
    const int64_t fit = data_offset / ((ranks == 8 ? 2 : 1) * ranks * int64_t(sizeof(uint32_t)));
    return std::max<int64_t>(1, std::min(wanted, fit));
}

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
};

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

enum class EpLLPeers { All, Socket, Partner, SocketAndPartner, SocketIncludingSelf };

inline bool ep_ll_peer(const EpDispatchLLParams& p, int peer, EpLLPeers mode) {
    if (peer >= p.ranks)
        return false;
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

inline uint8_t* ep_ll_row(const EpDispatchLLParams& p, int peer, int source, int token, int64_t offset, int64_t bytes) {
    const int64_t row = (int64_t(p.slot) * p.ranks + source) * p.tokens + token;
    return reinterpret_cast<uint8_t*>(p.peers[peer]) + offset + row * bytes;
}

inline void push_ep_ll_row(
    const EpDispatchLLParams& p, sycl::nd_item<1> item, int token, int source, uint32_t mask, const uint8_t* data, const uint8_t* scales) {
    using Vec = sycl::vec<uint32_t, 4>;
    const int lid = int(item.get_local_id(0));
    const int threads = int(item.get_local_range(0));
    for (int64_t v = lid; v < p.row_bytes / 16; v += threads) {
        const Vec value = reinterpret_cast<const Vec*>(data)[v];
        for (uint32_t m = mask; m; m &= m - 1)
            reinterpret_cast<Vec*>(ep_ll_row(p, sycl::ctz(m), source, token, p.data_offset, p.row_bytes))[v] = value;
    }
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

template <bool WaitAllGroups>
inline void ep_dispatch_ll_device(const EpDispatchLLParams& p, const sycl::nd_item<1>& item) {
    const int wg = int(item.get_group(0));
    const int lid = int(item.get_local_id(0));
    const int workers = int(item.get_group_range(0));
    const bool hier8 = p.ranks == 8;
    const uint32_t socket_mask = 0xfu << (p.rank & 4);
    for (int group = wg; group < p.groups; group += workers) {
        for (int t = group; t < p.tokens; t += p.groups) {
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
                if (lid == 0)
                    *reinterpret_cast<uint32_t*>(ep_ll_row(p, partner, partner, t, p.data_offset, p.row_bytes)) = remote;
                mask = (mask & socket_mask) | (remote ? 1u << partner : 0u);
            }
            if (mask)
                push_ep_ll_row(
                    p, item, t, p.rank, mask, p.x + int64_t(t) * p.row_bytes, p.x_sf ? p.x_sf + int64_t(t) * p.sf_bytes : nullptr);
        }
        publish_ep_ll_group(p, item, group, 0, hier8 ? EpLLPeers::SocketAndPartner : EpLLPeers::All);
        if (hier8) {
            wait_ep_ll_group(p, item, group, 0, EpLLPeers::SocketAndPartner);
            finish_ep_ll_acquire(item);
            const int source = p.rank ^ 4;
            for (int t = group; t < p.tokens; t += p.groups) {
                const uint32_t mask =
                    *reinterpret_cast<const uint32_t*>(ep_ll_row(p, p.rank, p.rank, t, p.data_offset, p.row_bytes)) & ~(1u << p.rank);
                if (mask)
                    push_ep_ll_row(p,
                                   item,
                                   t,
                                   source,
                                   mask,
                                   ep_ll_row(p, p.rank, source, t, p.data_offset, p.row_bytes),
                                   p.sf_bytes ? ep_ll_row(p, p.rank, source, t, p.sf_offset, p.sf_bytes) : nullptr);
            }
            publish_ep_ll_group(p, item, group, 1, EpLLPeers::SocketIncludingSelf);
        }
    }
    // A fused compute WG must acquire all producer groups, not only its matching group.
    acquire_ep_ll_groups<WaitAllGroups>(p, item, hier8 ? 1 : 0, hier8 ? EpLLPeers::SocketIncludingSelf : EpLLPeers::All);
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
// scatter=true additionally copies received rows into out according to local
// indices int32[rows, 2] = (source rank, token), e.g. expert-major routing.
// out_sf is row-major UE8M0 (bytes or packed int32), not an MMA-specific scale tile.
// Eight ranks use 2x4 hierarchy (partner=rank^4), two signal phases, and reserve
// own-source inbox rows for relay masks. Other world sizes use one signal phase.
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
                    bool scatter = false,
                    const c10::optional<torch::Tensor>& indices = std::nullopt,
                    const c10::optional<torch::Tensor>& out = std::nullopt,
                    const c10::optional<torch::Tensor>& out_sf = std::nullopt);

}  // namespace deep_ep::mega_moe
