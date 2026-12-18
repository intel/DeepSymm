#include <limits>

#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "ep_combine.hpp"
#include "ep_dispatch.hpp"
#include "csrc/modules/moe_tp/MoeGatherKernel.hpp"

namespace deep_ep::mega_moe {

namespace {

template <typename Scalar, int Bytes, bool Compact = false>
struct EpCombineLLKernel {
    using Vec = sycl::vec<uint32_t, Bytes / 4>;
    static constexpr int kElements = Bytes / sizeof(Scalar);

    EpDispatchLLParams p;
    Scalar* output;
    int hidden;
    // Routing: recv_idx [ranks, tokens, topk] holds this rank's local expert ids (or -1) per source token;
    // routes [tokens, topk] are this rank's own global expert ids.
    const int64_t* recv_idx;
    const int32_t* routes;
    int topk;
    int local_experts;
    Scalar* cross_sums;
    sycl::local_accessor<int, 1> push_ticket;
    sycl::local_accessor<uint32_t, 1> source_masks;
    const int32_t* compact_rows = nullptr;
    const Scalar* bias0 = nullptr;
    const Scalar* bias1 = nullptr;
    const int32_t* active_rows = nullptr;
    int active_count = 0;

    // Whether this rank holds a contribution to dest's token: only those rows are pushed.
    bool routed(int dest, int token) const {
        if constexpr (Compact)
            return compact_rows[int64_t(dest) * p.tokens + token] >= 0;
        if (dest == p.rank) {
            const int32_t* r = routes + int64_t(token) * topk;
            for (int k = 0; k < topk; ++k)
                if (r[k] >= p.rank * local_experts && r[k] < (p.rank + 1) * local_experts)
                    return true;
            return false;
        }
        const int64_t* r = recv_idx + (int64_t(dest) * p.tokens + token) * topk;
        for (int k = 0; k < topk; ++k)
            if (r[k] >= 0)
                return true;
        return false;
    }

    // Work units: with fewer tokens than groups each token's columns are split into groups / tokens chunks
    // (as one-shot all-reduce spreads a payload over all WGs). Unit u is token u / chunks, chunk u % chunks;
    // the same WG owns the same unit on every rank, so per-group flags still order each unit.
    int chunks() const { return p.tokens > 0 && p.tokens < p.groups ? p.groups / p.tokens : 1; }

    // Chunk c covers vectors [v0, v1) and scalar columns [c0, c1).
    struct Span {
        int v0, v1, c0, c1;
    };
    Span span(int chunk, int count, int vectors) const {
        if (vectors > 0) {
            const int per = (vectors + count - 1) / count;
            const int v0 = sycl::min(chunk * per, vectors), v1 = sycl::min(v0 + per, vectors);
            return {v0, v1, chunk == count - 1 ? vectors * kElements : hidden, hidden};
        }
        const int per = (hidden + count - 1) / count;
        const int c0 = sycl::min(chunk * per, hidden);
        return {0, 0, c0, sycl::min(c0 + per, hidden)};
    }

    Scalar* inbox(int rank, int source, int token) const {
        auto* base = reinterpret_cast<uint8_t*>(p.peers[rank]) + p.data_offset;
        const int64_t row = (int64_t(p.slot) * p.ranks + source) * p.tokens + token;
        return reinterpret_cast<Scalar*>(base + row * p.row_bytes);
    }

    // Rows are pushed only with a contribution; a row is valid while its mark holds this call's tag.
    uint32_t* mark(int rank, int source, int token) const {
        auto* base = reinterpret_cast<uint8_t*>(p.peers[rank]) + p.data_offset + 2 * int64_t(p.ranks) * p.tokens * p.row_bytes;
        return reinterpret_cast<uint32_t*>(base) + (int64_t(p.slot) * p.ranks + source) * p.tokens + token;
    }

    bool received(int source, int token) const {
        const auto* ptr = mark(p.rank, source, token);
        if constexpr (Bytes == 32)
            return load_uncached_sys(ptr) == p.tag;
        return *ptr == p.tag;
    }

    // Bit s: socket source s holds a contribution to this rank's (half 0) or its partner's (half 1) token.
    uint32_t socket_sources(int token, int half) const {
        uint32_t sources = 0;
        for (int source = 0; source < 4; ++source) {
            const bool valid = source == (p.rank & 3) ? routed(half ? p.rank ^ 4 : p.rank, token) : received(source * 2 + half, token);
            sources |= uint32_t(valid) << source;
        }
        return sources;
    }

    float local_sum(int key, int column) const {
        if constexpr (Compact)
            key = compact_rows[key];
        return static_cast<float>(reinterpret_cast<const Scalar*>(p.x)[int64_t(key) * hidden + column]);
    }

    Vec local_vector(int key, int column) const {
        if constexpr (Compact)
            key = compact_rows[key];
        return *reinterpret_cast<const Vec*>(reinterpret_cast<const Scalar*>(p.x) + int64_t(key) * hidden + column);
    }

    Scalar final_sum(Scalar a, Scalar b, int64_t offset) const {
        if constexpr (Compact) {
            float sum = bias0 ? static_cast<float>(bias0[offset]) : 0.0f;
            if (bias1)
                sum += static_cast<float>(bias1[offset]);
            sum += static_cast<float>(a);
            sum += static_cast<float>(b);
            return static_cast<Scalar>(sum);
        }
        return static_cast<Scalar>(static_cast<float>(a) + static_cast<float>(b));
    }

    Vec socket_vector(int token, int half, int column, uint32_t sources) const {
        Vec partials[4];
        if constexpr (Bytes == 32) {
#pragma unroll
            for (int source = 0; source < 4; ++source) {
                if (!(sources >> source & 1u))
                    continue;
                const auto* remote = reinterpret_cast<const Vec*>(inbox(p.rank, source * 2 + half, token) + column);
                partials[source] = source == (p.rank & 3) ? local_vector((half ? p.rank ^ 4 : p.rank) * p.tokens + token, column)
                                                          : ep_ll_load_uncached(remote);
            }
        }
        float sums[kElements]{};
        for (int source = 0; source < 4; ++source) {
            if (!(sources >> source & 1u))
                continue;
            Vec packed;
            if constexpr (Bytes == 32)
                packed = partials[source];
            else
                packed = source == (p.rank & 3) ? local_vector((half ? p.rank ^ 4 : p.rank) * p.tokens + token, column)
                                                : *reinterpret_cast<const Vec*>(inbox(p.rank, source * 2 + half, token) + column);
            Scalar values[kElements];
            __builtin_memcpy(values, &packed, Bytes);
#pragma unroll
            for (int j = 0; j < kElements; ++j)
                sums[j] += static_cast<float>(values[j]);
        }
        Scalar values[kElements];
#pragma unroll
        for (int j = 0; j < kElements; ++j)
            values[j] = static_cast<Scalar>(sums[j]);
        Vec packed;
        __builtin_memcpy(&packed, values, Bytes);
        return packed;
    }

    Scalar socket_sum(int token, int half, int column, uint32_t sources) const {
        float sum = 0.0f;
        for (int source = 0; source < 4; ++source)
            if (sources >> source & 1u)
                sum += source == (p.rank & 3)
                    ? static_cast<float>(static_cast<Scalar>(local_sum((half ? p.rank ^ 4 : p.rank) * p.tokens + token, column)))
                    : static_cast<float>(inbox(p.rank, source * 2 + half, token)[column]);
        return static_cast<Scalar>(sum);
    }

    void acquire_staged(sycl::nd_item<1> item) const {
        item.barrier(sycl::access::fence_space::global_and_local);
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        item.barrier(sycl::access::fence_space::global_and_local);
    }

    void wait_computed(sycl::nd_item<1> item) const {
        const auto* flags = reinterpret_cast<const uint32_t*>(p.peers[p.rank]) + (p.ranks + p.rank) * p.groups;
        for (int wg = int(item.get_local_id(0)); wg < p.groups; wg += int(item.get_local_range(0)))
            wait_ge_sys(flags + wg, p.tag);
        acquire_staged(item);
    }

    void push_socket(sycl::nd_item<1> item, int vectors) const {
        const int lid = int(item.get_local_id(0)), lane = lid % kLLSubgroup;
        const int threads = int(item.get_local_range(0));
        if (lid == 0)
            push_ticket[0] = 0;
        item.barrier(sycl::access::fence_space::local_space);
        for (;;) {
            int key = 0;
            if (lane == 0) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                    ticket(push_ticket[0]);
                key = ticket.fetch_add(1);
            }
            key = sycl::group_broadcast(item.get_sub_group(), key, 0);
            if (key >= p.tokens * p.ranks)
                break;
            const int dest = (p.rank + key / p.tokens) % p.ranks, token = key % p.tokens;
            const int proxy = (p.rank & 4) | (dest & 3);
            if (proxy == p.rank || !routed(dest, token))
                continue;
            const int source = (p.rank & 3) * 2 + (((dest ^ p.rank) & 4) != 0);
            auto* target = reinterpret_cast<Vec*>(inbox(proxy, source, token));
            int v = lane;
            for (; v + 7 * kLLSubgroup < vectors; v += 8 * kLLSubgroup) {
                Vec values[8];
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    values[u] = local_vector(dest * p.tokens + token, (v + u * kLLSubgroup) * kElements);
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    ep_ll_store_remote(target + v + u * kLLSubgroup, values[u]);
            }
            for (; v < vectors; v += kLLSubgroup)
                ep_ll_store_remote(target + v, local_vector(dest * p.tokens + token, v * kElements));
        }
        for (int key = lid; key < p.tokens * p.ranks; key += threads) {
            const int dest = (p.rank + key / p.tokens) % p.ranks, token = key % p.tokens;
            const int proxy = (p.rank & 4) | (dest & 3);
            if (proxy != p.rank) {
                const int source = (p.rank & 3) * 2 + (((dest ^ p.rank) & 4) != 0);
                *mark(proxy, source, token) = routed(dest, token) ? p.tag : 0;
            }
        }
    }

    // Sends only socket partials that have at least one contributor; the partner reads the rest as zero.
    void push_cross(sycl::nd_item<1> item, int vectors) const {
        const int lid = int(item.get_local_id(0)), lane = lid % kLLSubgroup;
        wait_computed(item);
        if (lid == 0)
            push_ticket[0] = 0;
        item.barrier(sycl::access::fence_space::local_space);
        const int partner = p.rank ^ 4, cross_slot = (p.rank & 3) * 2;
        for (;;) {
            int token = 0;
            if (lane == 0) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                    ticket(push_ticket[0]);
                token = ticket.fetch_add(1);
            }
            token = sycl::group_broadcast(item.get_sub_group(), token, 0);
            if (token >= p.tokens)
                break;
            uint32_t cross = lane == 0 ? socket_sources(token, 1) : 0;
            cross = sycl::group_broadcast(item.get_sub_group(), cross, 0);
            if (!cross)
                continue;
            const auto* src = reinterpret_cast<const Vec*>(cross_sums + int64_t(token) * hidden);
            auto* dst = reinterpret_cast<Vec*>(inbox(partner, cross_slot, token));
            int v = lane;
            for (; v + 7 * kLLSubgroup < vectors; v += 8 * kLLSubgroup) {
                Vec values[8];
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    values[u] = ep_ll_load_uncached(src + v + u * kLLSubgroup);
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    ep_ll_store_remote(dst + v + u * kLLSubgroup, values[u]);
            }
            for (; v < vectors; v += kLLSubgroup)
                ep_ll_store_remote(dst + v, ep_ll_load_uncached(src + v));
            if (lane == 0)
                *mark(partner, cross_slot, token) = p.tag;
        }
        publish_ep_ll_group(p, item, 0, 1, EpLLPeers::Partner);
    }

    void staged_hier8(sycl::nd_item<1> item, int vectors) const {
        // Only WG 0 pushes. Phase-1 self flags publish local sums; the partner
        // flag publishes the BF16/FP16-rounded socket partials of contributed tokens.
        const int group = int(item.get_group(0)), lid = int(item.get_local_id(0));
        const int threads = int(item.get_local_range(0));
        if (group == 0) {
            push_socket(item, vectors);
            publish_ep_ll_group(p, item, 0, 0, EpLLPeers::SocketIncludingSelf);
            push_cross(item, vectors);
            return;
        }

        const int wg = group - 1;
        wait_ep_ll_group(p, item, 0, 0, EpLLPeers::SocketIncludingSelf);
        acquire_staged(item);
        const int64_t total = int64_t(p.tokens) * vectors;
        for (int token = lid; token < p.tokens; token += threads) {
            source_masks[2 * token] = socket_sources(token, 0);
            source_masks[2 * token + 1] = socket_sources(token, 1);
        }
        item.barrier(sycl::access::fence_space::local_space);
        for (int64_t v = int64_t(wg) * threads + lid; v < total; v += int64_t(p.groups) * threads) {
            const int token = int(v / vectors), column = int(v % vectors) * kElements;
            reinterpret_cast<Vec*>(output)[v] = socket_vector(token, 0, column, source_masks[2 * token]);
            if (const uint32_t cross = source_masks[2 * token + 1])
                reinterpret_cast<Vec*>(cross_sums)[v] = socket_vector(token, 1, column, cross);
        }
        publish_ep_ll_group(p, item, wg, 1, EpLLPeers::Self);
        wait_computed(item);
        wait_ep_ll_group(p, item, 0, 1, EpLLPeers::Partner);
        acquire_staged(item);
        const int cross_slot = (p.rank & 3) * 2;
        for (int token = lid; token < p.tokens; token += threads)
            source_masks[2 * token] = received(cross_slot, token);
        item.barrier(sycl::access::fence_space::local_space);
        const auto* remote = reinterpret_cast<const Vec*>(inbox(p.rank, cross_slot, 0));
        auto* out = reinterpret_cast<Vec*>(output);
        for (int64_t v = int64_t(wg) * threads + lid; v < total; v += int64_t(p.groups) * threads) {
            const bool valid = source_masks[2 * (v / vectors)];
            const Vec a = ep_ll_load_uncached(out + v), b = valid ? ep_ll_load_uncached(remote + v) : Vec(uint32_t(0));
            Scalar av[kElements], bv[kElements], values[kElements];
            __builtin_memcpy(av, &a, Bytes);
            __builtin_memcpy(bv, &b, Bytes);
#pragma unroll
            for (int j = 0; j < kElements; ++j)
                values[j] = final_sum(av[j], bv[j], v * kElements + j);
            Vec packed;
            __builtin_memcpy(&packed, values, Bytes);
            out[v] = packed;
        }
    }

    void hier8_reduce(sycl::nd_item<1> item, int vectors) const {
        const int wg = int(item.get_group(0)), lid = int(item.get_local_id(0));
        constexpr int threads = kLLThreads;
        const int partner = p.rank ^ 4;
        // Socket pushes skip own-source slots; one holds the partner partial.
        const int cross_slot = (p.rank & 3) * 2;
        const int count = chunks();
        if (active_rows) {
            // Own tokens: only the valid ones. Partner tokens (count unknown here): scan `threads` tokens per
            // step and skip steps without any socket contribution.
            const Span s = span(0, 1, vectors);
            for (int token = wg; token < p.valid_tokens; token += p.groups) {
                Scalar* out = output + int64_t(token) * hidden;
                const uint32_t own = socket_sources(token, 0);
                for (int v = s.v0 + lid; v < s.v1; v += threads)
                    reinterpret_cast<Vec*>(out)[v] = socket_vector(token, 0, v * kElements, own);
                for (int col = s.c0 + lid; col < s.c1; col += threads)
                    out[col] = socket_sum(token, 0, col, own);
            }
            // Strided like the own tokens so the leading valid partner tokens spread over all WGs.
            const auto group = item.get_group();
            for (int base = 0; wg + int64_t(base) * p.groups < p.tokens; base += threads) {
                const int64_t mine = wg + int64_t(base + lid) * p.groups;
                const uint32_t sources = mine < p.tokens ? socket_sources(int(mine), 1) : 0;
                const int hit = sources != 0;
                const int hits = sycl::reduce_over_group(group, hit, sycl::plus<int>());
                if (!hits)
                    continue;
                // Compact the hits into local memory so only they are walked.
                const int pos = sycl::exclusive_scan_over_group(group, hit, sycl::plus<int>());
                if (hit) {
                    source_masks[2 * pos] = uint32_t(mine);
                    source_masks[2 * pos + 1] = sources;
                }
                item.barrier(sycl::access::fence_space::local_space);
                for (int j = 0; j < hits; ++j) {
                    const int token = int(source_masks[2 * j]);
                    const uint32_t cross = source_masks[2 * j + 1];
                    Scalar* remote = inbox(partner, cross_slot, token);
                    for (int v = s.v0 + lid; v < s.v1; v += threads)
                        reinterpret_cast<Vec*>(remote)[v] = socket_vector(token, 1, v * kElements, cross);
                    for (int col = s.c0 + lid; col < s.c1; col += threads)
                        remote[col] = socket_sum(token, 1, col, cross);
                    if (lid == 0)
                        *mark(partner, cross_slot, token) = p.tag;
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
        } else {
            for (int unit = wg; unit < p.tokens * count; unit += p.groups) {
                const int token = unit / count;
                const Span s = span(unit % count, count, vectors);
                Scalar* out = output + int64_t(token) * hidden;
                Scalar* remote = inbox(partner, cross_slot, token);
                const uint32_t own = socket_sources(token, 0), cross = socket_sources(token, 1);
                for (int v = s.v0 + lid; v < s.v1; v += threads) {
                    reinterpret_cast<Vec*>(out)[v] = socket_vector(token, 0, v * kElements, own);
                    if (cross)
                        reinterpret_cast<Vec*>(remote)[v] = socket_vector(token, 1, v * kElements, cross);
                }
                for (int col = s.c0 + lid; col < s.c1; col += threads) {
                    out[col] = socket_sum(token, 0, col, own);
                    if (cross)
                        remote[col] = socket_sum(token, 1, col, cross);
                }
                if (cross && lid == 0)
                    *mark(partner, cross_slot, token) = p.tag;
            }
        }
        publish_ep_ll_group(p, item, wg, 1, EpLLPeers::Partner);
        // Active rows: the partner's WG for a token differs from ours, so wait for all its groups.
        if (active_rows)
            acquire_ep_ll_groups<true>(p, item, 1, EpLLPeers::Partner);
        else
            acquire_ep_ll_groups<false>(p, item, 1, EpLLPeers::Partner);
        for (int unit = wg; unit < p.valid_tokens * count; unit += p.groups) {
            const int token = unit / count;
            const bool valid = received(cross_slot, token);
            if (!valid && !Compact)
                continue;
            const Span s = span(unit % count, count, vectors);
            Scalar* out = output + int64_t(token) * hidden;
            const Scalar* remote = inbox(p.rank, cross_slot, token);
            for (int v = s.v0 + lid; v < s.v1; v += threads) {
                const Vec a = reinterpret_cast<const Vec*>(out)[v];
                const Vec b = valid ? reinterpret_cast<const Vec*>(remote)[v] : Vec(uint32_t(0));
                Scalar av[kElements], bv[kElements], values[kElements];
                __builtin_memcpy(av, &a, Bytes);
                __builtin_memcpy(bv, &b, Bytes);
#pragma unroll
                for (int j = 0; j < kElements; ++j)
                    values[j] = final_sum(av[j], bv[j], int64_t(token) * hidden + v * kElements + j);
                Vec packed;
                __builtin_memcpy(&packed, values, Bytes);
                reinterpret_cast<Vec*>(out)[v] = packed;
            }
            for (int col = s.c0 + lid; col < s.c1; col += threads)
                out[col] = final_sum(out[col], valid ? remote[col] : Scalar(0.0f), int64_t(token) * hidden + col);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int wg = int(item.get_group(0));
        const int lid = int(item.get_local_id(0));
        constexpr int threads = kLLThreads;
        const int vectors = p.row_bytes % Bytes == 0 ? hidden / kElements : 0;
        if constexpr (Bytes == 32) {
            staged_hier8(item, vectors);
            return;
        }
        const bool hier8 = p.ranks == 8 && !p.direct;
        // A compact active row can run on a different WG on each rank; wait for every producer group.
        const int count = chunks();
        const int push_units = active_rows ? active_count : p.tokens * count;
        for (int unit = wg; unit < push_units; unit += p.groups) {
            const int key = active_rows ? active_rows[unit] : -1;
            const int token = active_rows ? key % p.tokens : unit / count;
            const Span s = active_rows ? span(0, 1, vectors) : span(unit % count, count, vectors);
            for (int dest = 0; dest < p.ranks; ++dest) {
                if (active_rows && dest != key / p.tokens)
                    continue;
                const int proxy = (p.rank & 4) | (dest & 3);
                const int row = dest * p.tokens + token;
                if ((hier8 && proxy == p.rank) || !routed(dest, token))
                    continue;
                const int target_rank = hier8 ? proxy : dest;
                const int target_source = hier8 ? (p.rank & 3) * 2 + (((dest ^ p.rank) & 4) != 0) : p.rank;
                Scalar* target = inbox(target_rank, target_source, token);
                for (int v = s.v0 + lid; v < s.v1; v += threads)
                    reinterpret_cast<Vec*>(target)[v] = local_vector(row, v * kElements);
                for (int col = s.c0 + lid; col < s.c1; col += threads)
                    target[col] = static_cast<Scalar>(local_sum(row, col));
                if (lid == 0)
                    *mark(target_rank, target_source, token) = p.tag;
            }
        }
        publish_ep_ll_group(p, item, wg, 0, hier8 ? EpLLPeers::Socket : EpLLPeers::All);
        if (active_rows)
            acquire_ep_ll_groups<true>(p, item, 0, hier8 ? EpLLPeers::Socket : EpLLPeers::All);
        else
            acquire_ep_ll_groups<false>(p, item, 0, hier8 ? EpLLPeers::Socket : EpLLPeers::All);
        if (hier8) {
            hier8_reduce(item, vectors);
            return;
        }
        for (int unit = wg; unit < p.valid_tokens * count; unit += p.groups) {
            const int token = unit / count;
            const Span s = span(unit % count, count, vectors);
            Scalar* out = output + int64_t(token) * hidden;
            uint32_t sources = 0;
            for (int source = 0; source < p.ranks; ++source)
                sources |= uint32_t(received(source, token)) << source;
            for (int v = s.v0 + lid; v < s.v1; v += threads) {
                float sums[kElements]{};
                if constexpr (Compact) {
#pragma unroll
                    for (int j = 0; j < kElements; ++j) {
                        const int64_t offset = int64_t(token) * hidden + v * kElements + j;
                        if (bias0)
                            sums[j] = static_cast<float>(bias0[offset]);
                        if (bias1)
                            sums[j] += static_cast<float>(bias1[offset]);
                    }
                }
                for (int source = 0; source < p.ranks; ++source) {
                    if (!(sources >> source & 1u))
                        continue;
                    const Vec packed = reinterpret_cast<const Vec*>(inbox(p.rank, source, token))[v];
                    Scalar values[kElements];
                    __builtin_memcpy(values, &packed, Bytes);
#pragma unroll
                    for (int j = 0; j < kElements; ++j)
                        sums[j] += static_cast<float>(values[j]);
                }
                Scalar values[kElements];
#pragma unroll
                for (int j = 0; j < kElements; ++j)
                    values[j] = static_cast<Scalar>(sums[j]);
                Vec packed;
                __builtin_memcpy(&packed, values, Bytes);
                reinterpret_cast<Vec*>(out)[v] = packed;
            }
            for (int col = s.c0 + lid; col < s.c1; col += threads) {
                float sum = 0.0f;
                if constexpr (Compact) {
                    if (bias0)
                        sum = static_cast<float>(bias0[int64_t(token) * hidden + col]);
                    if (bias1)
                        sum += static_cast<float>(bias1[int64_t(token) * hidden + col]);
                }
                for (int source = 0; source < p.ranks; ++source)
                    if (sources >> source & 1u)
                        sum += static_cast<float>(inbox(p.rank, source, token)[col]);
                out[col] = static_cast<Scalar>(sum);
            }
        }
    }
};

}  // namespace

torch::Tensor ep_combine_ll(const torch::Tensor& peers,
                            const torch::Tensor& input,
                            const torch::Tensor& output,
                            int64_t rank,
                            int64_t groups,
                            int64_t data_offset,
                            int64_t tag,
                            const torch::Tensor& recv_idx,
                            const torch::Tensor& routes,
                            int64_t local_experts,
                            bool direct,
                            const std::optional<torch::Tensor>& compact_rows,
                            const std::optional<torch::Tensor>& bias0,
                            const std::optional<torch::Tensor>& bias1,
                            const std::optional<torch::Tensor>& active_rows) {
    TORCH_CHECK(input.is_xpu() && input.is_contiguous(), "input must be contiguous XPU");
    const auto device = input.device();
    const auto dtype = input.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "combine supports FP16 and BF16");
    TORCH_CHECK(peers.device() == device && peers.scalar_type() == at::kLong && peers.dim() == 1 && peers.is_contiguous(),
                "peers must be contiguous int64 [ranks] on input's device");
    const int64_t ranks = peers.numel();
    TORCH_CHECK(1 <= ranks && ranks <= kLLMaxRanks && 0 <= rank && rank < ranks, "invalid rank / world size");
    TORCH_CHECK(
        output.device() == device && output.scalar_type() == dtype && output.is_contiguous() && output.dim() == 2 && output.size(1) > 0,
        "output must be contiguous [tokens, hidden > 0] with input's dtype and device");
    at::assert_no_overlap(input, output);
    const int64_t tokens = output.size(0), hidden = output.size(1);
    TORCH_CHECK(!active_rows || compact_rows, "active rows require compact input");
    const int64_t capacity = active_rows ? compact_rows->size(1) : tokens;
    TORCH_CHECK(capacity >= tokens && capacity <= std::numeric_limits<int>::max() / ranks && hidden <= std::numeric_limits<int>::max(),
                "combine shape exceeds int32 indexing");
    if (active_rows) {
        TORCH_CHECK(active_rows->device() == device && active_rows->scalar_type() == at::kInt && active_rows->is_contiguous() &&
                        active_rows->dim() == 1 && active_rows->numel() <= input.size(0) &&
                        active_rows->numel() <= std::numeric_limits<int>::max(),
                    "active_rows must be contiguous int32 compact source/token rows on input's device");
    }
    TORCH_CHECK(groups >= 1 && groups <= std::numeric_limits<int>::max() / ranks && data_offset >= 0 && data_offset % 16 == 0 &&
                    groups <= data_offset / ((ranks == 8 ? 2 : 1) * ranks * sizeof(uint32_t)),
                "invalid groups / data_offset: flags overlap the inbox or data is unaligned");
    TORCH_CHECK(tag > 0 && tag <= std::numeric_limits<uint32_t>::max(), "tag must be in [1, UINT32_MAX]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
                "input and output bases must be 16-byte aligned");
    if (compact_rows) {
        TORCH_CHECK(compact_rows->device() == device && compact_rows->scalar_type() == at::kInt && compact_rows->is_contiguous() &&
                        compact_rows->dim() == 2 && compact_rows->size(0) == ranks && compact_rows->size(1) == capacity,
                    "compact_rows must be contiguous int32 [ranks, capacity]");
        TORCH_CHECK(input.dim() == 2 && input.size(1) == hidden, "compact input must be [received tokens, hidden]");
    } else {
        TORCH_CHECK(input.dim() == 3 && input.size(0) == ranks && input.size(1) == tokens && input.size(2) == hidden,
                    "input must be [ranks, tokens, hidden]");
        TORCH_CHECK(!bias0 && !bias1, "bias requires compact_rows");
    }
    for (const auto* bias : {&bias0, &bias1})
        if (*bias) {
            TORCH_CHECK((*bias)->device() == device && (*bias)->scalar_type() == dtype && (*bias)->is_contiguous() &&
                            (*bias)->sizes() == output.sizes(),
                        "bias must match output's device, dtype and shape");
            at::assert_no_overlap(**bias, output);
        }
    const int64_t row_bytes = hidden * input.element_size();
    TORCH_CHECK(capacity <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks * (row_bytes + int64_t(sizeof(uint32_t)))),
                "combine inbox extent overflows int64");
    const int64_t topk = routes.dim() == 2 ? routes.size(1) : 0;
    TORCH_CHECK(routes.device() == device && routes.scalar_type() == at::kInt && routes.is_contiguous() && routes.dim() == 2 &&
                    routes.size(0) == capacity && topk > 0,
                "routes must be contiguous int32 [capacity, topk] on input's device");
    TORCH_CHECK(recv_idx.device() == device && recv_idx.scalar_type() == at::kLong && recv_idx.is_contiguous() && recv_idx.dim() == 3 &&
                    recv_idx.size(0) == ranks && recv_idx.size(1) == capacity && recv_idx.size(2) == topk,
                "recv_idx must be contiguous int64 [ranks, capacity, topk] on input's device");
    TORCH_CHECK(local_experts > 0, "local_experts must be positive");
    EpDispatchLLParams p{};
    p.peers = peers.data_ptr<int64_t>();
    p.x = static_cast<const uint8_t*>(input.data_ptr());
    p.data_offset = data_offset;
    p.row_bytes = row_bytes;
    p.tokens = int(capacity);
    p.valid_tokens = int(tokens);
    p.rank = int(rank);
    p.ranks = int(ranks);
    p.groups = int(groups);
    p.slot = int(tag & 1);
    p.tag = uint32_t(tag);
    p.direct = direct;
    const at::DeviceGuard device_guard(device);
    auto& queue = at::xpu::getCurrentXPUStream(device.index()).queue();
    bool staged = ranks == 8 && !direct && !active_rows && groups <= 8 && tokens >= 512 && tokens <= 32768 &&
        (row_bytes | data_offset | reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) % 32 ==
            0;
    if (staged) {
        const auto device = queue.get_device();
        const int eus = device.get_info<sycl::ext::intel::info::device::gpu_eu_count>();
        const int eus_per_core = device.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
        const int threads_per_eu = device.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>();
        const int resident = eus_per_core > 0 ? (eus / eus_per_core) * (eus_per_core * threads_per_eu / (1024 / kLLSubgroup)) : 0;
        // Every WG can spin on the pusher or a compute WG, so the complete
        // grid must fit concurrently, including its per-WG routing masks.
        staged = device.get_info<sycl::info::device::max_work_group_size>() >= 1024 &&
            device.get_info<sycl::info::device::local_mem_size>() >= 2 * tokens * sizeof(uint32_t) + sizeof(int) && resident >= groups + 1;
    }
    const int threads = staged ? 1024 : kLLThreads;
    const auto cross_sums = staged ? torch::empty_like(output) : torch::Tensor();
    auto submit = [&]<typename Scalar, int Bytes, bool Compact>() {
        queue.submit([&](sycl::handler& h) {
            const sycl::nd_range<1> range(size_t(groups + int(staged)) * threads, threads);
            namespace syclex = sycl::ext::oneapi::experimental;
            const auto properties = syclex::properties{syclex::sub_group_size<kLLSubgroup>};
            h.parallel_for(range,
                           properties,
                           EpCombineLLKernel<Scalar, Bytes, Compact>{p,
                                                                     output.data_ptr<Scalar>(),
                                                                     int(hidden),
                                                                     recv_idx.data_ptr<int64_t>(),
                                                                     routes.data_ptr<int32_t>(),
                                                                     int(topk),
                                                                     int(local_experts),
                                                                     staged ? cross_sums.data_ptr<Scalar>() : nullptr,
                                                                     sycl::local_accessor<int, 1>(1, h),
                                                                     sycl::local_accessor<uint32_t, 1>(staged            ? 2 * tokens
                                                                                                           : active_rows ? 2 * kLLThreads
                                                                                                                         : 1,
                                                                                                       h),
                                                                     compact_rows ? compact_rows->data_ptr<int32_t>() : nullptr,
                                                                     bias0 ? bias0->data_ptr<Scalar>() : nullptr,
                                                                     bias1 ? bias1->data_ptr<Scalar>() : nullptr,
                                                                     active_rows ? active_rows->data_ptr<int32_t>() : nullptr,
                                                                     active_rows ? int(active_rows->numel()) : 0});
        });
    };
    auto dispatch = [&]<typename Scalar, int Bytes>() {
        if (compact_rows)
            submit.template operator()<Scalar, Bytes, true>();
        else
            submit.template operator()<Scalar, Bytes, false>();
    };
    if (dtype == at::kHalf) {
        if (staged)
            dispatch.template operator()<at::Half, 32>();
        else
            dispatch.template operator()<at::Half, 16>();
    } else {
        if (staged)
            dispatch.template operator()<at::BFloat16, 32>();
        else
            dispatch.template operator()<at::BFloat16, 16>();
    }
    return output;
}

void ep_local_unpermute(const torch::Tensor& input, const torch::Tensor& scatter, const torch::Tensor& output) {
    TORCH_CHECK(input.is_xpu() && input.scalar_type() == at::kBFloat16 && input.dim() == 2 && input.is_contiguous(),
                "input must be contiguous XPU BF16 [expanded tokens, hidden]");
    TORCH_CHECK(scatter.device() == input.device() && scatter.scalar_type() == at::kInt && scatter.dim() == 2 && scatter.is_contiguous(),
                "scatter must be contiguous int32 [received tokens, topk] on input's device");
    TORCH_CHECK(output.device() == input.device() && output.scalar_type() == input.scalar_type() && output.is_contiguous() &&
                    output.dim() == 2 && output.size(0) == scatter.size(0) && output.size(1) == input.size(1),
                "output must be contiguous BF16 [received tokens, hidden] on input's device");
    TORCH_CHECK(scatter.size(1) > 0 && scatter.size(1) <= deep_symm::moe_gather_detail::kMaxRuntimeTopk, "unsupported topk");
    at::assert_no_overlap(input, output);
    if (output.size(0) == 0)
        return;
    const at::DeviceGuard guard(input.device());
    auto& queue = at::xpu::getCurrentXPUStream(input.device().index()).queue();
    using T = sycl::ext::oneapi::bfloat16;
    deep_symm::moe_gather_detail::MoeGatherLauncher<T, false>(reinterpret_cast<T*>(output.data_ptr()),
                                                              reinterpret_cast<const T*>(input.data_ptr()),
                                                              nullptr,
                                                              scatter.data_ptr<int32_t>(),
                                                              32,
                                                              int(output.size(0)),
                                                              int(scatter.size(1)),
                                                              int(input.size(1)),
                                                              int(input.size(1)),
                                                              queue);
}

}  // namespace deep_ep::mega_moe
