#include <algorithm>

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/extension.h>

#include "ep_dispatch.hpp"
#include "mega_routing.hpp"

namespace deep_ep::mega_routing {
namespace {

using deep_ep::mega_moe::invalidate_ugm_sys_acquire;
using deep_ep::mega_moe::signal_sys;
using deep_ep::mega_moe::wait_ge_sys;

constexpr int kThreads = 256;  // source slots per chunk, one per work-item
constexpr int kSubgroup = 16;
constexpr int kWords = kThreads / 32;
constexpr int kMaxCountGroups = 32;  // resident on every Xe3P part; WG 0 signals while the others wait
constexpr int kMaxExperts = 512;

struct Params {
    const int64_t* peers;
    int32_t* scratch;
    int32_t* counts;
    int32_t* indices;
    int32_t* owner_rows;
    int32_t* dup_list;
    int32_t* dup_next;
    int32_t* block_need;
    int32_t* sf_index;
    float* row_weights;
    int32_t* scale_desc;
    int32_t* row_slot;          // [capacity] combine slot of each row, -1 if none
    int32_t* slot_hits;         // [ranks * active_tokens] rows per combine slot
    int32_t* slot_row_indices;  // [ranks * active_tokens, hits_max] rows of a slot in row order, -1 padded
    int64_t capacity;
    int64_t topk_offset;
    int64_t weights_offset;
    int64_t flags_offset;
    int rank;
    int ranks;
    int tokens;
    int active_tokens;  // combine slots are peer * active_tokens + token; tokens >= active_tokens get none
    int hits_max;
    int topk;
    int experts;  // local experts
    int block_m;
    int scale_k;
    int blocks;
    int chunks;
    uint32_t tag;
};

// int32 scratch: hits[slots * topk] local expert of each (slot, k) or -1 (duplicates and
// non-local experts), owner[slots] lowest local expert of the slot or -1, then per-chunk
// histograms hist[chunks, experts] of rows and ohist[chunks, experts] of owners.
struct Scratch {
    int32_t* hits;
    int32_t* owner;
    int32_t* hist;
    int32_t* ohist;
};

Scratch scratch_of(const Params& p) {
    const int64_t slots = int64_t(p.ranks) * p.tokens;
    Scratch s;
    s.hits = p.scratch;
    s.owner = s.hits + slots * p.topk;
    s.hist = s.owner + slots;
    s.ohist = s.hist + int64_t(p.chunks) * p.experts;
    return s;
}

using LocalAtomic =
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;

// Kernel A (NotifyDispatch-style counting): handshake, then per 256-slot chunk read every source
// token's topk row from its rank, keep this rank's experts once per token and build the chunk's
// row and owner histograms in SLM.
struct CountKernel {
    Params p;
    sycl::local_accessor<int32_t, 1> slm;  // [2 * experts] chunk histograms

    void operator()(sycl::nd_item<1> item) const {
        const int lid = item.get_local_id(0);
        const int group = item.get_group(0);
        const int groups = item.get_group_range(0);
        const auto s = scratch_of(p);
        int32_t* hist = &slm[0];
        int32_t* ohist = hist + p.experts;

        if (group == 0) {
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::global_and_local);
            if (lid < p.ranks) {
                auto* flag = reinterpret_cast<uint32_t*>(p.peers[lid] + p.flags_offset) + p.rank;
                signal_sys(flag, p.tag);
            }
        }
        if (lid < p.ranks)
            wait_ge_sys(reinterpret_cast<const uint32_t*>(p.peers[p.rank] + p.flags_offset) + lid, p.tag);
        item.barrier(sycl::access::fence_space::global_and_local);
        if (lid == 0)
            invalidate_ugm_sys_acquire();
        item.barrier(sycl::access::fence_space::global_and_local);

        const int base = p.rank * p.experts;
        for (int chunk = group; chunk < p.chunks; chunk += groups) {
            for (int e = lid; e < 2 * p.experts; e += kThreads)
                slm[e] = 0;
            item.barrier(sycl::access::fence_space::local_space);
            const int64_t slot = int64_t(chunk) * kThreads + lid;
            if (slot < int64_t(p.ranks) * p.tokens) {
                const auto* row = reinterpret_cast<const int32_t*>(p.peers[slot / p.tokens] + p.topk_offset) + (slot % p.tokens) * p.topk;
                int32_t* hits = s.hits + slot * p.topk;
                int owner = -1;
                for (int k = 0; k < p.topk; ++k) {
                    int expert = row[k] - base;
                    if (expert < 0 || expert >= p.experts)
                        expert = -1;
                    for (int j = 0; j < k && expert >= 0; ++j)
                        if (hits[j] == expert)
                            expert = -1;
                    hits[k] = expert;
                    if (expert >= 0) {
                        LocalAtomic(hist[expert]).fetch_add(1);
                        owner = owner < 0 || expert < owner ? expert : owner;
                    }
                }
                s.owner[slot] = owner;
                if (owner >= 0)
                    LocalAtomic(ohist[owner]).fetch_add(1);
                if (p.slot_hits) {
                    const int token = int(slot % p.tokens);
                    if (token < p.active_tokens) {
                        int n = 0;
                        for (int k = 0; k < p.topk; ++k)
                            n += hits[k] >= 0;
                        p.slot_hits[int64_t(slot / p.tokens) * p.active_tokens + token] = n;
                    }
                }
            }
            item.barrier(sycl::access::fence_space::local_space);
            for (int e = lid; e < p.experts; e += kThreads) {
                s.hist[int64_t(chunk) * p.experts + e] = hist[e];
                s.ohist[int64_t(chunk) * p.experts + e] = ohist[e];
            }
            item.barrier(sycl::access::fence_space::local_space);
        }
    }
};

// Kernel B (one work-group per chunk): expert offsets from the histograms, then each slot's rows in
// (rank, token) order within its expert, owners in row order and the slot's duplicate chain.
struct RowsKernel {
    Params p;
    // [experts] each: first row, rows in earlier chunks, owner base, padded prefix, count;
    // then [experts * kWords] row bits and owner bits of this chunk.
    sycl::local_accessor<int32_t, 1> slm;

    static int rank_in(const int32_t* words, int lid) {
        int n = 0;
        for (int w = 0; w < lid / 32; ++w)
            n += sycl::popcount(uint32_t(words[w]));
        return n + int(sycl::popcount(uint32_t(words[lid / 32]) & ((1u << (lid % 32)) - 1u)));
    }

    void operator()(sycl::nd_item<1> item) const {
        const int lid = item.get_local_id(0);
        const int chunk = item.get_group(0);
        const auto s = scratch_of(p);
        const int E = p.experts;
        int32_t* start = &slm[0];
        int32_t* before = start + E;
        int32_t* owner_base = before + E;
        int32_t* padded = owner_base + E;
        int32_t* count = padded + E;
        int32_t* bits = count + E;
        int32_t* obits = bits + E * kWords;

        // Per expert: rows / owners in earlier chunks and in total.
        for (int e = lid; e < E; e += kThreads) {
            int rows_before = 0, rows = 0, owners_before = 0, owners = 0;
            for (int c = 0; c < p.chunks; ++c) {
                const int h = s.hist[int64_t(c) * E + e], o = s.ohist[int64_t(c) * E + e];
                rows_before += c < chunk ? h : 0;
                owners_before += c < chunk ? o : 0;
                rows += h;
                owners += o;
            }
            before[e] = rows_before;
            owner_base[e] = owners_before;
            count[e] = rows;
            start[e] = owners;  // owner totals until the scan below
        }
        for (int i = lid; i < 2 * E * kWords; i += kThreads)
            bits[i] = 0;
        item.barrier(sycl::access::fence_space::local_space);

        // Exclusive prefixes over experts; each work-item owns a contiguous range.
        const int span = (E + kThreads - 1) / kThreads;
        const int lo = sycl::min(E, lid * span), hi = sycl::min(E, lo + span);
        int rows = 0, owners = 0, pad = 0;
        for (int e = lo; e < hi; ++e) {
            rows += count[e];
            owners += start[e];
            pad += (count[e] + 3) & ~3;
        }
        const auto g = item.get_group();
        int row_acc = sycl::exclusive_scan_over_group(g, rows, sycl::plus<int>());
        int owner_acc = sycl::exclusive_scan_over_group(g, owners, sycl::plus<int>());
        int pad_acc = sycl::exclusive_scan_over_group(g, pad, sycl::plus<int>());
        const int total_rows = sycl::reduce_over_group(g, rows, sycl::plus<int>());
        const int total_owners = sycl::reduce_over_group(g, owners, sycl::plus<int>());
        const int total_pad = sycl::reduce_over_group(g, pad, sycl::plus<int>());
        for (int e = lo; e < hi; ++e) {
            const int c = count[e], o = start[e];
            if (chunk == 0)
                p.counts[e] = c;
            if (chunk == 0 && p.scale_desc) {
                p.scale_desc[e] = row_acc;
                p.scale_desc[E + 1 + e] = pad_acc;
            }
            start[e] = row_acc;
            owner_base[e] += owner_acc;
            padded[e] = pad_acc;
            row_acc += c;
            owner_acc += o;
            pad_acc += (c + 3) & ~3;
        }
        if (chunk == 0) {
            for (int b = lid; b < p.blocks; b += kThreads)
                p.block_need[b] = sycl::min(p.block_m, sycl::max(0, total_rows - b * p.block_m));
            if (lid == 0)
                p.owner_rows[0] = total_owners;
            if (p.scale_desc && lid == 0) {
                p.scale_desc[E] = total_rows;
                p.scale_desc[2 * E + 1] = total_pad;
            }
        }

        // Mark this chunk's slots per expert; a slot's rank is the marked lower work-items.
        const int64_t slot = int64_t(chunk) * kThreads + lid;
        const bool valid = slot < int64_t(p.ranks) * p.tokens;
        const int32_t* hits = s.hits + (valid ? slot : 0) * p.topk;
        const int owner = valid ? s.owner[slot] : -1;
        if (owner >= 0) {
            for (int k = 0; k < p.topk; ++k)
                if (hits[k] >= 0)
                    LocalAtomic(bits[hits[k] * kWords + lid / 32]).fetch_or(int32_t(1u << (lid % 32)));
            LocalAtomic(obits[owner * kWords + lid / 32]).fetch_or(int32_t(1u << (lid % 32)));
        }
        item.barrier(sycl::access::fence_space::local_space);

        // Combine mapping: row_slot beyond the last row is -1 (the fused L2 tail reads whole tiles), and a slot's
        // rows go in ascending row order, i.e. by local expert, then -1 up to hits_max.
        if (p.row_slot) {
            const int64_t stride = int64_t(p.chunks) * kThreads;
            for (int64_t r = total_rows + slot; r < p.capacity; r += stride)
                p.row_slot[r] = -1;
        }
        const int comb_token = valid ? int(slot % p.tokens) : p.active_tokens;
        const int64_t comb_slot = int64_t(slot / p.tokens) * p.active_tokens + comb_token;
        const bool combine = p.slot_row_indices && comb_token < p.active_tokens;
        if (combine && owner < 0)
            for (int j = 0; j < p.hits_max; ++j)
                p.slot_row_indices[comb_slot * p.hits_max + j] = -1;
        if (owner < 0)
            return;

        const int peer = int(slot / p.tokens), token = int(slot % p.tokens);
        int hit_count = 0;
        if (combine)
            for (int k = 0; k < p.topk; ++k)
                hit_count += hits[k] >= 0;
        const int owner_row = start[owner] + before[owner] + rank_in(bits + owner * kWords, lid);
        p.owner_rows[1 + owner_base[owner] + rank_in(obits + owner * kWords, lid)] = owner_row;
        p.dup_list[owner_row] = -1;
        p.dup_next[owner_row] = -1;
        int last = -1;
        for (int k = 0; k < p.topk; ++k) {
            const int e = hits[k];
            if (e < 0)
                continue;
            const int local_row = before[e] + rank_in(bits + e * kWords, lid);
            const int row = start[e] + local_row;
            p.indices[2 * row] = peer;
            p.indices[2 * row + 1] = token;
            if (p.row_slot)
                p.row_slot[row] = token < p.active_tokens ? int(comb_slot) : -1;
            if (combine) {
                int before_hits = 0;
                for (int j = 0; j < p.topk; ++j)
                    before_hits += hits[j] >= 0 && hits[j] < e;
                p.slot_row_indices[comb_slot * p.hits_max + before_hits] = row;
            }
            if (p.row_weights)
                p.row_weights[row] = reinterpret_cast<const float*>(p.peers[peer] + p.weights_offset)[int64_t(token) * p.topk + k];
            if (p.sf_index) {
                p.sf_index[2 * row] = padded[e] * p.scale_k + local_row;
                p.sf_index[2 * row + 1] = (count[e] + 3) & ~3;
            }
            if (row == owner_row)
                continue;
            // Duplicate rows of this source token chain from its owner row.
            p.dup_list[row] = -1;
            p.dup_next[row] = -1;
            if (last < 0)
                p.dup_list[owner_row] = row;
            else
                p.dup_next[last] = row;
            last = row;
        }
        if (combine)
            for (int j = hit_count; j < p.hits_max; ++j)
                p.slot_row_indices[comb_slot * p.hits_max + j] = -1;
    }
};

}  // namespace

int64_t scratch_numel(int64_t ranks, int64_t tokens, int64_t topk, int64_t experts) {
    const int64_t slots = ranks * tokens, chunks = (slots + kThreads - 1) / kThreads;
    return slots * (topk + 1) + 2 * chunks * experts;
}

void route(const torch::Tensor& peers,
           const torch::Tensor& scratch,
           const torch::Tensor& counts,
           const torch::Tensor& indices,
           const torch::Tensor& owner_rows,
           const torch::Tensor& dup_list,
           const torch::Tensor& dup_next,
           const torch::Tensor& block_need,
           int64_t rank,
           int64_t tokens,
           int64_t topk,
           int64_t topk_offset,
           int64_t flags_offset,
           int64_t block_m,
           int64_t scale_k,
           int64_t tag,
           const c10::optional<torch::Tensor>& sf_index,
           int64_t weights_offset,
           const c10::optional<torch::Tensor>& row_weights,
           const c10::optional<torch::Tensor>& scale_desc,
           int64_t active_tokens,
           const c10::optional<torch::Tensor>& row_slot,
           const c10::optional<torch::Tensor>& slot_hits,
           const c10::optional<torch::Tensor>& slot_row_indices) {
    const auto device = counts.device();
    const int64_t ranks = peers.numel();
    const int64_t experts = counts.numel();
    const int64_t capacity = indices.size(0);
    TORCH_CHECK(device.is_xpu(), "routing tensors must be on XPU");
    TORCH_CHECK(tokens > 0 && ranks >= 1 && ranks <= kThreads && ranks * tokens < (1 << 24), "invalid routing extents");
    TORCH_CHECK(experts > 0 && experts <= kMaxExperts, "local experts must be in (0, ", kMaxExperts, "]");
    TORCH_CHECK(scratch.scalar_type() == at::kInt && scratch.numel() >= scratch_numel(ranks, tokens, topk, experts),
                "scratch is too small");
    TORCH_CHECK(peers.scalar_type() == at::kLong, "peers must be int64");
    for (const auto* t : {&counts, &indices, &owner_rows, &dup_list, &dup_next, &block_need}) {
        TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->device() == device,
                    "routing outputs must be int32 on one XPU");
    }
    TORCH_CHECK(indices.dim() == 2 && indices.size(1) == 2 && dup_list.numel() == capacity && dup_next.numel() == capacity &&
                    owner_rows.numel() == capacity + 1 && block_need.numel() >= (capacity + block_m - 1) / block_m,
                "routing outputs must be sized for the row capacity");
    TORCH_CHECK(capacity >= ranks * tokens || topk == 0, "capacity must cover every source slot");
    if (sf_index.has_value()) {
        TORCH_CHECK(sf_index->scalar_type() == at::kInt && sf_index->dim() == 2 && sf_index->size(0) == capacity && sf_index->size(1) == 2,
                    "sf_index must be int32 [capacity, 2]");
    }
    if (row_weights.has_value()) {
        TORCH_CHECK(row_weights->scalar_type() == at::kFloat && row_weights->is_contiguous() && row_weights->device() == device &&
                        row_weights->numel() == capacity,
                    "row_weights must be float32 [capacity] on the routing device");
    }
    if (scale_desc.has_value()) {
        TORCH_CHECK(scale_desc->scalar_type() == at::kInt && scale_desc->is_contiguous() && scale_desc->device() == device &&
                        scale_desc->dim() == 2 && scale_desc->size(0) == 2 && scale_desc->size(1) == experts + 1,
                    "scale_desc must be int32 [2, experts + 1] on the routing device");
    }
    if (active_tokens <= 0)
        active_tokens = tokens;
    TORCH_CHECK(active_tokens <= tokens, "active_tokens must be in [1, tokens]");
    TORCH_CHECK(row_slot.has_value() == slot_hits.has_value() && row_slot.has_value() == slot_row_indices.has_value(),
                "row_slot, slot_hits and slot_row_indices go together");
    int64_t hits_max = 0;
    if (row_slot.has_value()) {
        for (const auto* t : {&*row_slot, &*slot_hits, &*slot_row_indices})
            TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous() && t->device() == device,
                        "combine mapping must be contiguous int32 on the routing device");
        hits_max = slot_row_indices->dim() == 2 ? slot_row_indices->size(1) : 0;
        TORCH_CHECK(row_slot->numel() == capacity && slot_hits->numel() >= ranks * active_tokens && hits_max >= std::min(topk, experts) &&
                        slot_row_indices->size(0) >= ranks * active_tokens,
                    "combine mapping: row_slot[capacity], slot_hits[>= ranks * active_tokens], "
                    "slot_row_indices[>= ranks * active_tokens, >= min(topk, experts)]");
    }
    Params params{peers.data_ptr<int64_t>(),
                  scratch.data_ptr<int32_t>(),
                  counts.data_ptr<int32_t>(),
                  indices.data_ptr<int32_t>(),
                  owner_rows.data_ptr<int32_t>(),
                  dup_list.data_ptr<int32_t>(),
                  dup_next.data_ptr<int32_t>(),
                  block_need.data_ptr<int32_t>(),
                  sf_index.has_value() ? sf_index->data_ptr<int32_t>() : nullptr,
                  row_weights.has_value() ? row_weights->data_ptr<float>() : nullptr,
                  scale_desc.has_value() ? scale_desc->data_ptr<int32_t>() : nullptr,
                  row_slot.has_value() ? row_slot->data_ptr<int32_t>() : nullptr,
                  slot_hits.has_value() ? slot_hits->data_ptr<int32_t>() : nullptr,
                  slot_row_indices.has_value() ? slot_row_indices->data_ptr<int32_t>() : nullptr,
                  capacity,
                  topk_offset,
                  weights_offset,
                  flags_offset,
                  int(rank),
                  int(ranks),
                  int(tokens),
                  int(active_tokens),
                  int(hits_max),
                  int(topk),
                  int(experts),
                  int(block_m),
                  int(scale_k),
                  int(block_need.numel()),
                  int((ranks * tokens + kThreads - 1) / kThreads),
                  uint32_t(tag)};
    const c10::DeviceGuard guard(device);
    auto& queue = c10::xpu::getCurrentXPUStream(device.index()).queue();
    namespace syclex = sycl::ext::oneapi::experimental;
    const int count_groups = std::min(params.chunks, kMaxCountGroups);
    queue.submit([&](sycl::handler& h) {
        CountKernel kernel{params, sycl::local_accessor<int32_t, 1>(2 * experts, h)};
        h.parallel_for(sycl::nd_range<1>(count_groups * kThreads, kThreads), syclex::properties{syclex::sub_group_size<kSubgroup>}, kernel);
    });
    queue.submit([&](sycl::handler& h) {
        RowsKernel kernel{params, sycl::local_accessor<int32_t, 1>(5 * experts + 2 * experts * kWords, h)};
        h.parallel_for(
            sycl::nd_range<1>(int64_t(params.chunks) * kThreads, kThreads), syclex::properties{syclex::sub_group_size<kSubgroup>}, kernel);
    });
}

}  // namespace deep_ep::mega_routing
