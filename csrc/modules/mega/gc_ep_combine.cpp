#include <limits>

#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "gc_ep_combine.hpp"
#include "gc_ep_dispatch.hpp"

namespace deep_ep::mega_moe {

namespace {

template <typename Scalar, bool LocalUnpermute>
struct EpCombineLLKernel {
    using Vec = sycl::vec<uint32_t, 4>;
    static constexpr int kElements = 16 / sizeof(Scalar);

    EpDispatchLLParams p;
    Scalar* output;
    const int32_t* row_offsets;  // CSR form, or
    const int32_t* row_indices;
    const int32_t* slot_hits;  // fixed-width form (slot_hits != nullptr)
    const int32_t* slot_row_indices;
    int hits_max;
    const float* weights;
    const uint8_t* valid;
    int hidden;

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

    bool received(int source, int token) const { return *mark(p.rank, source, token) == p.tag; }

    int num_rows(int key) const { return slot_hits ? slot_hits[key] : row_offsets[key + 1] - row_offsets[key]; }

    int row_at(int key, int i) const {
        return slot_hits ? slot_row_indices[int64_t(key) * hits_max + i] : row_indices[row_offsets[key] + i];
    }

    bool has_local(int key) const {
        if constexpr (LocalUnpermute)
            return num_rows(key) > 0;
        else
            return valid == nullptr || valid[key] != 0;
    }

    // Bit s: socket source s holds a contribution to this rank's (half 0) or its partner's (half 1) token.
    uint32_t socket_sources(int token, int half) const {
        uint32_t sources = 0;
        for (int source = 0; source < 4; ++source) {
            const bool valid =
                source == (p.rank & 3) ? has_local((half ? p.rank ^ 4 : p.rank) * p.tokens + token) : received(source * 2 + half, token);
            sources |= uint32_t(valid) << source;
        }
        return sources;
    }

    float local_sum(int key, int column) const {
        const auto* x = reinterpret_cast<const Scalar*>(p.x);
        if constexpr (!LocalUnpermute) {
            return static_cast<float>(x[int64_t(key) * hidden + column]);
        } else {
            float sum = 0.0f;
            for (int i = 0, n = num_rows(key); i < n; ++i) {
                const int row = row_at(key, i);
                const float weight = weights ? weights[row] : 1.0f;
                sum += static_cast<float>(x[int64_t(row) * hidden + column]) * weight;
            }
            return sum;
        }
    }

    Vec local_vector(int key, int column) const {
        const auto* x = reinterpret_cast<const Scalar*>(p.x);
        if constexpr (!LocalUnpermute) {
            return *reinterpret_cast<const Vec*>(x + int64_t(key) * hidden + column);
        } else {
            float sums[kElements]{};
            for (int i = 0, n = num_rows(key); i < n; ++i) {
                const int row = row_at(key, i);
                const Vec packed = *reinterpret_cast<const Vec*>(x + int64_t(row) * hidden + column);
                Scalar values[kElements];
                __builtin_memcpy(values, &packed, 16);
                const float weight = weights ? weights[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < kElements; ++j)
                    sums[j] += static_cast<float>(values[j]) * weight;
            }
            Scalar values[kElements];
#pragma unroll
            for (int j = 0; j < kElements; ++j)
                values[j] = static_cast<Scalar>(sums[j]);
            Vec packed;
            __builtin_memcpy(&packed, values, 16);
            return packed;
        }
    }

    Vec socket_vector(int token, int half, int column, uint32_t sources) const {
        float sums[kElements]{};
        for (int source = 0; source < 4; ++source) {
            if (!(sources >> source & 1u))
                continue;
            const Vec packed = source == (p.rank & 3) ? local_vector((half ? p.rank ^ 4 : p.rank) * p.tokens + token, column)
                                                      : *reinterpret_cast<const Vec*>(inbox(p.rank, source * 2 + half, token) + column);
            Scalar values[kElements];
            __builtin_memcpy(values, &packed, 16);
#pragma unroll
            for (int j = 0; j < kElements; ++j)
                sums[j] += static_cast<float>(values[j]);
        }
        Scalar values[kElements];
#pragma unroll
        for (int j = 0; j < kElements; ++j)
            values[j] = static_cast<Scalar>(sums[j]);
        Vec packed;
        __builtin_memcpy(&packed, values, 16);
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

    void hier8_reduce(sycl::nd_item<1> item, int vectors) const {
        const int wg = int(item.get_group(0)), lid = int(item.get_local_id(0));
        const int partner = p.rank ^ 4;
        // Socket pushes skip own-source slots; one holds the partner partial.
        const int cross_slot = (p.rank & 3) * 2;
        for (int token = wg; token < p.tokens; token += p.groups) {
            Scalar* out = output + int64_t(token) * hidden;
            Scalar* remote = inbox(partner, cross_slot, token);
            const uint32_t own = socket_sources(token, 0), cross = socket_sources(token, 1);
            for (int v = lid; v < vectors; v += kLLThreads) {
                reinterpret_cast<Vec*>(out)[v] = socket_vector(token, 0, v * kElements, own);
                if (cross)
                    reinterpret_cast<Vec*>(remote)[v] = socket_vector(token, 1, v * kElements, cross);
            }
            for (int col = vectors * kElements + lid; col < hidden; col += kLLThreads) {
                out[col] = socket_sum(token, 0, col, own);
                if (cross)
                    remote[col] = socket_sum(token, 1, col, cross);
            }
            if (cross && lid == 0)
                *mark(partner, cross_slot, token) = p.tag;
        }
        publish_ep_ll_group(p, item, wg, 1, EpLLPeers::Partner);
        acquire_ep_ll_groups<false>(p, item, 1, EpLLPeers::Partner);
        for (int token = wg; token < p.tokens; token += p.groups) {
            if (!received(cross_slot, token))
                continue;
            Scalar* out = output + int64_t(token) * hidden;
            const Scalar* remote = inbox(p.rank, cross_slot, token);
            for (int v = lid; v < vectors; v += kLLThreads) {
                const Vec a = reinterpret_cast<const Vec*>(out)[v], b = reinterpret_cast<const Vec*>(remote)[v];
                Scalar av[kElements], bv[kElements], values[kElements];
                __builtin_memcpy(av, &a, 16);
                __builtin_memcpy(bv, &b, 16);
#pragma unroll
                for (int j = 0; j < kElements; ++j)
                    values[j] = static_cast<Scalar>(static_cast<float>(av[j]) + static_cast<float>(bv[j]));
                Vec packed;
                __builtin_memcpy(&packed, values, 16);
                reinterpret_cast<Vec*>(out)[v] = packed;
            }
            for (int col = vectors * kElements + lid; col < hidden; col += kLLThreads)
                out[col] = static_cast<Scalar>(static_cast<float>(out[col]) + static_cast<float>(remote[col]));
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int wg = int(item.get_group(0));
        const int lid = int(item.get_local_id(0));
        const int vectors = p.row_bytes % 16 == 0 ? hidden / kElements : 0;
        const bool hier8 = p.ranks == 8;
        // The same WG owns token t on every rank, including all of t's destinations.
        // Matching-group ready waits therefore suffice before the local reduction.
        for (int token = wg; token < p.tokens; token += p.groups) {
            for (int dest = 0; dest < p.ranks; ++dest) {
                const int proxy = (p.rank & 4) | (dest & 3);
                const int key = dest * p.tokens + token;
                if ((hier8 && proxy == p.rank) || !has_local(key))
                    continue;
                const int target_rank = hier8 ? proxy : dest;
                const int target_source = hier8 ? (p.rank & 3) * 2 + (((dest ^ p.rank) & 4) != 0) : p.rank;
                Scalar* target = inbox(target_rank, target_source, token);
                for (int v = lid; v < vectors; v += kLLThreads)
                    reinterpret_cast<Vec*>(target)[v] = local_vector(key, v * kElements);
                for (int col = vectors * kElements + lid; col < hidden; col += kLLThreads)
                    target[col] = static_cast<Scalar>(local_sum(key, col));
                if (lid == 0)
                    *mark(target_rank, target_source, token) = p.tag;
            }
        }
        publish_ep_ll_group(p, item, wg, 0, hier8 ? EpLLPeers::Socket : EpLLPeers::All);
        acquire_ep_ll_groups<false>(p, item, 0, hier8 ? EpLLPeers::Socket : EpLLPeers::All);
        if (hier8) {
            hier8_reduce(item, vectors);
            return;
        }
        for (int token = wg; token < p.tokens; token += p.groups) {
            Scalar* out = output + int64_t(token) * hidden;
            uint32_t sources = 0;
            for (int source = 0; source < p.ranks; ++source)
                sources |= uint32_t(received(source, token)) << source;
            for (int v = lid; v < vectors; v += kLLThreads) {
                float sums[kElements]{};
                for (int source = 0; source < p.ranks; ++source) {
                    if (!(sources >> source & 1u))
                        continue;
                    const Vec packed = reinterpret_cast<const Vec*>(inbox(p.rank, source, token))[v];
                    Scalar values[kElements];
                    __builtin_memcpy(values, &packed, 16);
#pragma unroll
                    for (int j = 0; j < kElements; ++j)
                        sums[j] += static_cast<float>(values[j]);
                }
                Scalar values[kElements];
#pragma unroll
                for (int j = 0; j < kElements; ++j)
                    values[j] = static_cast<Scalar>(sums[j]);
                Vec packed;
                __builtin_memcpy(&packed, values, 16);
                reinterpret_cast<Vec*>(out)[v] = packed;
            }
            for (int col = vectors * kElements + lid; col < hidden; col += kLLThreads) {
                float sum = 0.0f;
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
                            bool local_unpermute,
                            const c10::optional<torch::Tensor>& row_offsets,
                            const c10::optional<torch::Tensor>& row_indices,
                            const c10::optional<torch::Tensor>& weights,
                            const c10::optional<torch::Tensor>& valid,
                            const c10::optional<torch::Tensor>& slot_hits,
                            const c10::optional<torch::Tensor>& slot_row_indices) {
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
    TORCH_CHECK(tokens <= std::numeric_limits<int>::max() / ranks && hidden <= std::numeric_limits<int>::max(),
                "combine shape exceeds int32 indexing");
    TORCH_CHECK(groups >= 0 && data_offset >= 0, "groups must be >= 0 (0: auto) and data_offset >= 0");
    groups = ep_ll_resolve_groups(groups, tokens, hidden * input.element_size(), ranks, data_offset);
    TORCH_CHECK(groups >= 1 && groups <= std::numeric_limits<int>::max() / ranks && data_offset % 16 == 0 &&
                    groups <= data_offset / ((ranks == 8 ? 2 : 1) * ranks * sizeof(uint32_t)),
                "invalid groups / data_offset: flags overlap the inbox or data is unaligned");
    TORCH_CHECK(tag > 0 && tag <= std::numeric_limits<uint32_t>::max(), "tag must be in [1, UINT32_MAX]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
                "input and output bases must be 16-byte aligned");
    const int32_t* offsets = nullptr;
    const int32_t* indices = nullptr;
    const int32_t* hits_ptr = nullptr;
    const int32_t* hit_rows_ptr = nullptr;
    int64_t hits_max = 0;
    const float* weight_ptr = nullptr;
    const uint8_t* valid_ptr = nullptr;
    TORCH_CHECK(!local_unpermute || !valid.has_value(), "valid is for local_unpermute=false; CSR already marks empty rows");
    if (local_unpermute) {
        TORCH_CHECK(input.dim() == 2 && input.size(1) == hidden && input.size(0) <= std::numeric_limits<int>::max(),
                    "local unpermute takes input [expert_rows, hidden]");
        const bool csr = row_offsets.has_value() || row_indices.has_value();
        const bool fixed = slot_hits.has_value() || slot_row_indices.has_value();
        TORCH_CHECK(csr != fixed,
                    "local unpermute requires CSR (row_offsets, row_indices) or exactly one fixed-width (slot_hits, slot_row_indices)");
        if (csr) {
            TORCH_CHECK(row_offsets.has_value() && row_indices.has_value(), "local unpermute requires CSR row_offsets and row_indices");
            for (const auto* t : {&*row_offsets, &*row_indices})
                TORCH_CHECK(t->device() == device && t->scalar_type() == at::kInt && t->is_contiguous() && t->dim() == 1,
                            "CSR metadata must be contiguous int32 on input's device");
            TORCH_CHECK(row_offsets->numel() == ranks * tokens + 1 && row_indices->numel() == input.size(0),
                        "CSR requires row_offsets[ranks * tokens + 1] and row_indices[expert_rows]");
            offsets = row_offsets->data_ptr<int32_t>();
            indices = row_indices->data_ptr<int32_t>();
        } else {
            TORCH_CHECK(slot_hits.has_value() && slot_row_indices.has_value(), "local unpermute requires slot_hits and slot_row_indices");
            for (const auto* t : {&*slot_hits, &*slot_row_indices})
                TORCH_CHECK(t->device() == device && t->scalar_type() == at::kInt && t->is_contiguous(),
                            "slot metadata must be contiguous int32 on input's device");
            TORCH_CHECK(slot_hits->dim() == 1 && slot_hits->numel() >= ranks * tokens && slot_row_indices->dim() == 2 &&
                            slot_row_indices->size(0) >= ranks * tokens && slot_row_indices->size(1) >= 1,
                        "slot_hits[>= ranks * tokens] and slot_row_indices[>= ranks * tokens, hits_max] are required");
            hits_ptr = slot_hits->data_ptr<int32_t>();
            hit_rows_ptr = slot_row_indices->data_ptr<int32_t>();
            hits_max = slot_row_indices->size(1);
        }
        if (weights.has_value()) {
            TORCH_CHECK(weights->device() == device && weights->scalar_type() == at::kFloat && weights->is_contiguous() &&
                            weights->dim() == 1 && weights->numel() == input.size(0),
                        "weights must be contiguous FP32 [expert_rows] on input's device");
            weight_ptr = weights->data_ptr<float>();
        }
    } else {
        TORCH_CHECK(input.dim() == 3 && input.size(0) == ranks && input.size(1) == tokens && input.size(2) == hidden,
                    "without local unpermute input must be [ranks, tokens, hidden]");
        TORCH_CHECK(!row_offsets.has_value() && !row_indices.has_value() && !slot_hits.has_value() && !slot_row_indices.has_value() &&
                        !weights.has_value(),
                    "row metadata and weights require local_unpermute=true");
        if (valid.has_value()) {
            TORCH_CHECK(valid->device() == device && valid->scalar_type() == at::kBool && valid->is_contiguous() && valid->dim() == 1 &&
                            valid->numel() == ranks * tokens,
                        "valid must be contiguous bool [ranks * tokens] on input's device");
            valid_ptr = reinterpret_cast<const uint8_t*>(valid->data_ptr());
        }
    }
    const int64_t row_bytes = hidden * input.element_size();
    TORCH_CHECK(tokens <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks * (row_bytes + int64_t(sizeof(uint32_t)))),
                "combine inbox extent overflows int64");
    EpDispatchLLParams p{};
    p.peers = peers.data_ptr<int64_t>();
    p.x = static_cast<const uint8_t*>(input.data_ptr());
    p.data_offset = data_offset;
    p.row_bytes = row_bytes;
    p.tokens = int(tokens);
    p.rank = int(rank);
    p.ranks = int(ranks);
    p.groups = int(groups);
    p.slot = int(tag & 1);
    p.tag = uint32_t(tag);
    const at::DeviceGuard device_guard(device);
    auto& queue = at::xpu::getCurrentXPUStream(device.index()).queue();
    auto submit = [&]<typename Scalar>() {
        queue.submit([&](sycl::handler& h) {
            const sycl::nd_range<1> range(size_t(groups) * kLLThreads, kLLThreads);
            namespace syclex = sycl::ext::oneapi::experimental;
            const auto properties = syclex::properties{syclex::sub_group_size<kLLSubgroup>};
            if (local_unpermute)
                h.parallel_for(range,
                               properties,
                               EpCombineLLKernel<Scalar, true>{p,
                                                               output.data_ptr<Scalar>(),
                                                               offsets,
                                                               indices,
                                                               hits_ptr,
                                                               hit_rows_ptr,
                                                               int(hits_max),
                                                               weight_ptr,
                                                               nullptr,
                                                               int(hidden)});
            else
                h.parallel_for(range,
                               properties,
                               EpCombineLLKernel<Scalar, false>{
                                   p, output.data_ptr<Scalar>(), nullptr, nullptr, nullptr, nullptr, 0, nullptr, valid_ptr, int(hidden)});
        });
    };
    if (dtype == at::kHalf)
        submit.template operator()<at::Half>();
    else
        submit.template operator()<at::BFloat16>();
    return output;
}

}  // namespace deep_ep::mega_moe
