#include <algorithm>
#include <limits>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "ep_dispatch.hpp"

namespace deep_ep::mega_moe {

namespace {

template <bool SubgroupRows, bool Packed>
struct EpDispatchLLKernel {
    EpDispatchLLParams p;

    void operator()(sycl::nd_item<1> item) const {
        if constexpr (Packed)
            ep_dispatch_ll_packed_device<SubgroupRows>(p, item);
        else
            ep_dispatch_ll_device<false, SubgroupRows>(p, item);
    }
};

void copy_row(const uint8_t* src, uint8_t* dst, int bytes, int lid, int threads) {
    using Vec = sycl::vec<uint32_t, 4>;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    const int vectors = aligned ? bytes / int(sizeof(Vec)) : 0;
    for (int i = lid; i < vectors; i += threads)
        reinterpret_cast<Vec*>(dst)[i] = reinterpret_cast<const Vec*>(src)[i];
    for (int i = vectors * int(sizeof(Vec)) + lid; i < bytes; i += threads)
        dst[i] = src[i];
}

// One work-group per compact output row: copies a packed inbox row, or an own token from x, with its scales.
struct EpDispatchCopy {
    const uint8_t* recv;
    const uint8_t* recv_sf;
    const uint8_t* x;
    const uint8_t* x_sf;
    uint8_t* out;
    uint8_t* out_sf;
    const int32_t* index;
    int data_bytes;
    int sf_bytes;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t row = int64_t(item.get_group(0));
        const int32_t source = index[row];
        const bool own = source < 0;
        const int64_t src_row = own ? -int64_t(source) - 1 : int64_t(source);
        const int lid = int(item.get_local_id(0)), threads = int(item.get_local_range(0));
        copy_row((own ? x : recv) + src_row * data_bytes, out + row * data_bytes, data_bytes, lid, threads);
        if (out_sf != nullptr)
            copy_row((own ? x_sf : recv_sf) + src_row * sf_bytes, out_sf + row * sf_bytes, sf_bytes, lid, threads);
    }
};

// One work-group per (token, k) route copies the data row and, if present, the scale row into the
// expert-ordered output, so FP8 data and scales are permuted in a single launch. With `index`, token t reads
// recv row index[t] when index[t] >= 0, otherwise data row -index[t] - 1 (packed dispatch, no copy-out).
struct LocalPermuteCopyFused {
    const uint8_t* data;
    uint8_t* data_out;
    const uint8_t* sf;
    uint8_t* sf_out;
    const int32_t* scatter;
    const uint8_t* recv;
    const uint8_t* recv_sf;
    const int32_t* index;
    int data_bytes;
    int sf_bytes;
    int topk;

    void operator()(sycl::nd_item<1> item) const {
        const int route = int(item.get_group(0));
        const int row = scatter[route];
        if (row < 0)
            return;
        int64_t token = route / topk;
        bool from_recv = false;
        if (index != nullptr) {
            const int32_t source = index[token];
            from_recv = source >= 0;
            token = from_recv ? int64_t(source) : -int64_t(source) - 1;
        }
        const int lid = int(item.get_local_id(0)), threads = int(item.get_local_range(0));
        copy_row((from_recv ? recv : data) + token * data_bytes, data_out + int64_t(row) * data_bytes, data_bytes, lid, threads);
        if (sf_out != nullptr)
            copy_row((from_recv ? recv_sf : sf) + token * sf_bytes, sf_out + int64_t(row) * sf_bytes, sf_bytes, lid, threads);
    }
};

}  // namespace

void ep_local_permute(const torch::Tensor& x,
                      const c10::optional<torch::Tensor>& x_sf,
                      const torch::Tensor& scatter,
                      const torch::Tensor& output,
                      const c10::optional<torch::Tensor>& output_sf,
                      const c10::optional<torch::Tensor>& recv,
                      const c10::optional<torch::Tensor>& recv_sf,
                      const c10::optional<torch::Tensor>& index) {
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && output.dim() == 2 && output.is_contiguous(), "bad data tensors");
    TORCH_CHECK(scatter.dim() == 2 && scatter.is_contiguous() && scatter.scalar_type() == torch::kInt32,
                "scatter must be contiguous int32 [tokens, topk]");
    TORCH_CHECK(output.scalar_type() == x.scalar_type() && output.size(1) == x.size(1), "data shape mismatch");
    TORCH_CHECK(index.has_value() == recv.has_value() && (!recv_sf.has_value() || recv.has_value()),
                "index and recv must be given together");
    if (index.has_value()) {
        TORCH_CHECK(
            index->dim() == 1 && index->is_contiguous() && index->scalar_type() == torch::kInt32 && index->size(0) == scatter.size(0),
            "index must be contiguous int32 [tokens]");
        TORCH_CHECK(recv->dim() == 2 && recv->is_contiguous() && recv->scalar_type() == x.scalar_type() && recv->size(1) == x.size(1),
                    "recv shape mismatch");
        TORCH_CHECK(recv_sf.has_value() == x_sf.has_value(), "recv scales must be given with x scales");
        if (recv_sf.has_value())
            TORCH_CHECK(recv_sf->dim() == 2 && recv_sf->is_contiguous() && recv_sf->size(0) == recv->size(0) &&
                            recv_sf->scalar_type() == x_sf->scalar_type() && recv_sf->size(1) == x_sf->size(1),
                        "recv scale shape mismatch");
    } else {
        TORCH_CHECK(scatter.size(0) == x.size(0), "data shape mismatch");
    }
    TORCH_CHECK(x_sf.has_value() == output_sf.has_value(), "scales must be given for both input and output");
    const int64_t data_bytes = x.size(1) * x.element_size();
    int64_t sf_bytes = 0;
    if (x_sf.has_value()) {
        TORCH_CHECK(x_sf->dim() == 2 && x_sf->is_contiguous() && output_sf->dim() == 2 && output_sf->is_contiguous() &&
                        x_sf->size(0) == x.size(0) && output_sf->size(0) == output.size(0) &&
                        output_sf->scalar_type() == x_sf->scalar_type() && output_sf->size(1) == x_sf->size(1),
                    "scale shape mismatch");
        sf_bytes = x_sf->size(1) * x_sf->element_size();
    }
    const int64_t routes = scatter.numel();
    TORCH_CHECK(data_bytes <= std::numeric_limits<int>::max() && routes <= std::numeric_limits<int>::max(),
                "local_permute: sizes exceed int range");
    if (routes == 0)
        return;
    const LocalPermuteCopyFused kernel{static_cast<const uint8_t*>(x.data_ptr()),
                                       static_cast<uint8_t*>(output.data_ptr()),
                                       x_sf.has_value() ? static_cast<const uint8_t*>(x_sf->data_ptr()) : nullptr,
                                       output_sf.has_value() ? static_cast<uint8_t*>(output_sf->data_ptr()) : nullptr,
                                       scatter.data_ptr<int32_t>(),
                                       recv.has_value() ? static_cast<const uint8_t*>(recv->data_ptr()) : nullptr,
                                       recv_sf.has_value() ? static_cast<const uint8_t*>(recv_sf->data_ptr()) : nullptr,
                                       index.has_value() ? index->data_ptr<int32_t>() : nullptr,
                                       int(data_bytes),
                                       int(sf_bytes),
                                       int(scatter.size(1))};
    const int64_t vectors = (data_bytes + 15) / 16;
    const int threads = int(std::clamp<int64_t>((vectors + 31) / 32 * 32, 32, 256));
    const at::DeviceGuard device_guard(x.device());
    auto& queue = at::xpu::getCurrentXPUStream(x.device().index()).queue();
    queue.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(size_t(routes) * threads, threads), kernel); });
}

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
                    bool direct,
                    int64_t topk_offset,
                    const c10::optional<torch::Tensor>& topk_weights,
                    int64_t weights_offset,
                    int64_t meta_offset,
                    const c10::optional<torch::Tensor>& counters,
                    int64_t capacity) {
    TORCH_CHECK(x.is_xpu() && x.is_contiguous() && x.dim() == 2 && x.size(1) > 0,
                "x must be contiguous XPU [tokens, row] with a nonempty row");
    const auto device = x.device();
    TORCH_CHECK(peers.device() == device && peers.scalar_type() == at::kLong && peers.dim() == 1 && peers.is_contiguous(),
                "peers must be int64 [ranks] on x's device");
    const int64_t ranks = peers.numel();
    TORCH_CHECK(1 <= ranks && ranks <= kLLMaxRanks && 0 <= rank && rank < ranks, "invalid rank / world size");
    TORCH_CHECK(topk_idx.device() == device && topk_idx.scalar_type() == at::kInt && topk_idx.is_contiguous() && topk_idx.dim() == 2 &&
                    topk_idx.size(0) == x.size(0) && topk_idx.size(1) > 0 && topk_idx.size(1) <= std::numeric_limits<int>::max(),
                "topk_idx must be contiguous int32 [tokens, topk > 0] on x's device");
    TORCH_CHECK(x.size(0) <= std::numeric_limits<int>::max(), "too many source tokens");
    if (capacity < 0)
        capacity = x.size(0);
    TORCH_CHECK(capacity >= x.size(0) && capacity <= std::numeric_limits<int>::max(),
                "capacity must be at least x.size(0) and fit in int32");
    TORCH_CHECK(experts_per_rank > 0 && experts_per_rank <= std::numeric_limits<int>::max() / ranks, "invalid experts_per_rank");
    TORCH_CHECK(groups >= 1 && groups <= std::numeric_limits<int>::max() / ranks && data_offset >= 0 &&
                    groups <= data_offset / ((ranks == 8 ? 2 : 1) * ranks * sizeof(uint32_t)),
                "invalid groups / data_offset: flags overlap the inbox");
    TORCH_CHECK(tag > 0 && tag <= std::numeric_limits<uint32_t>::max(), "tag must be in [1, UINT32_MAX]");

    const auto dtype = x.scalar_type();
    const bool fp4 = dtype == at::kByte || dtype == at::kChar || dtype == at::kFloat4_e2m1fn_x2;
    const bool fp8 = dtype == at::kFloat8_e4m3fn || dtype == at::kFloat8_e5m2;
    TORCH_CHECK(fp4 || fp8 || dtype == at::kHalf || dtype == at::kBFloat16,
                "x must be MXFP4 (packed e2m1), MXFP8 (e4m3/e5m2), FP16 or BF16");
    TORCH_CHECK(x_sf.has_value() == (fp4 || fp8), "MXFP4/MXFP8 requires x_sf; FP16/BF16 takes no scales");
    TORCH_CHECK(x.size(1) <= std::numeric_limits<int>::max() / 2, "token row is too wide");
    const int64_t row_bytes = x.size(1) * x.element_size();
    TORCH_CHECK(row_bytes % 16 == 0 && data_offset % 16 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "x rows, x base and data_offset must be 16-byte aligned");
    TORCH_CHECK(row_bytes <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks) &&
                    capacity <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks * row_bytes),
                "inbox data extent overflows int64");
    const int64_t data_end = data_offset + 2 * ranks * capacity * row_bytes;
    int64_t sf_bytes = 0;
    if (x_sf.has_value()) {
        const auto sf_type = x_sf->scalar_type();
        TORCH_CHECK(x_sf->device() == device && x_sf->is_contiguous() && x_sf->dim() == 2 && x_sf->size(0) == x.size(0) &&
                        (sf_type == at::kByte || sf_type == at::kChar || sf_type == at::kInt || sf_type == at::kFloat8_e8m0fnu),
                    "x_sf must be contiguous UE8M0 bytes or packed int32 [tokens, scales] on x's device");
        const int64_t hidden = fp4 ? 2 * x.size(1) : x.size(1);
        sf_bytes = x_sf->size(1) * x_sf->element_size();
        TORCH_CHECK(hidden % 32 == 0 && sf_bytes == hidden / 32, "x_sf must hold exactly one UE8M0 byte per 32 elements");
        TORCH_CHECK(sf_offset >= data_end, "scales overlap the inbox data");
        TORCH_CHECK(sf_bytes % 4 != 0 || (sf_offset % 4 == 0 && reinterpret_cast<uintptr_t>(x_sf->data_ptr()) % 4 == 0),
                    "packed scale rows and scale bases must be 4-byte aligned");
        TORCH_CHECK(capacity <= (std::numeric_limits<int64_t>::max() - sf_offset) / (2 * ranks * sf_bytes),
                    "inbox scale extent overflows int64");
    }
    const int64_t topk_bytes = topk_idx.size(1) * int64_t(sizeof(int32_t));
    const int64_t topk_end = topk_offset + 2 * ranks * capacity * topk_bytes;
    if (topk_offset >= 0) {
        TORCH_CHECK(topk_offset % 16 == 0 && topk_offset >= (x_sf.has_value() ? sf_offset + 2 * ranks * capacity * sf_bytes : data_end),
                    "topk_offset must be 16-byte aligned and not overlap the inbox data or scales");
    }
    TORCH_CHECK(topk_offset < 0 || topk_weights.has_value(), "topk_weights are sent together with the ids");
    if (topk_weights.has_value()) {
        TORCH_CHECK(topk_offset >= 0 && topk_weights->device() == device && topk_weights->scalar_type() == at::kFloat &&
                        topk_weights->is_contiguous() && topk_weights->sizes() == topk_idx.sizes(),
                    "topk_weights must be float32 [tokens, topk] like topk_idx and needs topk_offset");
        TORCH_CHECK(weights_offset % 16 == 0 && weights_offset >= topk_end,
                    "weights_offset must be 16-byte aligned and not overlap the ids");
    }
    const bool packed = meta_offset >= 0;
    TORCH_CHECK(packed || capacity == x.size(0), "unpadded input with a separate inbox capacity requires the packed layout");
    if (packed) {
        TORCH_CHECK(ranks <= kLLPackedMaxRanks && topk_offset >= 0 && topk_weights.has_value(),
                    "the packed layout supports at most 8 ranks and sends ids and weights");
        TORCH_CHECK(meta_offset % kLLMetaBytes == 0 && meta_offset >= weights_offset + 2 * ranks * capacity * topk_bytes,
                    "meta_offset must be 32-byte aligned and not overlap the weights");
        TORCH_CHECK(counters.has_value() && counters->device() == device && counters->scalar_type() == at::kInt &&
                        counters->is_contiguous() && counters->numel() == 2 * kLLPackedMaxRanks,
                    "the packed layout needs int32 counters [2 * 8] on x's device");
    }
    EpDispatchLLParams p{peers.data_ptr<int64_t>(),
                         static_cast<const uint8_t*>(x.data_ptr()),
                         x_sf.has_value() ? static_cast<const uint8_t*>(x_sf->data_ptr()) : nullptr,
                         topk_idx.data_ptr<int32_t>(),
                         data_offset,
                         sf_offset,
                         row_bytes,
                         sf_bytes,
                         int(capacity),
                         int(topk_idx.size(1)),
                         int(experts_per_rank),
                         int(rank),
                         int(ranks),
                         int(groups),
                         int(tag & 1),
                         uint32_t(tag),
                         direct};
    p.topk_offset = topk_offset;
    p.weights_offset = topk_weights.has_value() ? weights_offset : -1;
    p.topk_weights = topk_weights.has_value() ? topk_weights->data_ptr<float>() : nullptr;
    p.meta_offset = meta_offset;
    p.counters = packed ? counters->data_ptr<int32_t>() : nullptr;
    p.valid_tokens = int(x.size(0));
    const at::DeviceGuard device_guard(device);
    auto& queue = at::xpu::getCurrentXPUStream(device.index()).queue();
    namespace syclex = sycl::ext::oneapi::experimental;
    const bool bounded = ranks == 8 && !direct && p.valid_tokens >= 512 &&
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= kLLPushThreads;
    const int threads = bounded ? kLLPushThreads : kLLThreads;
    queue.submit([&](sycl::handler& h) {
        const sycl::nd_range<1> range(size_t(bounded ? 1 : p.groups) * threads, threads);
        const auto properties = syclex::properties{syclex::sub_group_size<kLLSubgroup>};
        if (bounded && packed)
            h.parallel_for(range, properties, EpDispatchLLKernel<true, true>{p});
        else if (bounded)
            h.parallel_for(range, properties, EpDispatchLLKernel<true, false>{p});
        else if (packed)
            h.parallel_for(range, properties, EpDispatchLLKernel<false, true>{p});
        else
            h.parallel_for(range, properties, EpDispatchLLKernel<false, false>{p});
    });
}

void ep_dispatch_copy(const torch::Tensor& recv,
                      const c10::optional<torch::Tensor>& recv_sf,
                      const torch::Tensor& x,
                      const c10::optional<torch::Tensor>& x_sf,
                      const torch::Tensor& index,
                      const torch::Tensor& output,
                      const c10::optional<torch::Tensor>& output_sf) {
    const auto device = output.device();
    for (const auto* t : {&recv, &x, &output})
        TORCH_CHECK(t->device() == device && t->dim() == 2 && t->is_contiguous() && t->scalar_type() == output.scalar_type() &&
                        t->size(1) == output.size(1),
                    "recv, x and output must be contiguous [rows, row] tensors of one dtype on one device");
    TORCH_CHECK(index.device() == device && index.scalar_type() == at::kInt && index.is_contiguous() && index.dim() == 1 &&
                    index.size(0) == output.size(0),
                "index must be contiguous int32 [output rows]");
    TORCH_CHECK(recv_sf.has_value() == x_sf.has_value() && x_sf.has_value() == output_sf.has_value(),
                "scales must be given for recv, x and output together");
    int64_t sf_bytes = 0;
    if (output_sf.has_value()) {
        for (const auto* t : {&*recv_sf, &*x_sf, &*output_sf})
            TORCH_CHECK(t->device() == device && t->dim() == 2 && t->is_contiguous() && t->scalar_type() == output_sf->scalar_type() &&
                            t->size(1) == output_sf->size(1),
                        "scales must be contiguous [rows, scales] tensors of one dtype on one device");
        TORCH_CHECK(recv_sf->size(0) == recv.size(0) && x_sf->size(0) == x.size(0) && output_sf->size(0) == output.size(0),
                    "scale rows must match data rows");
        sf_bytes = output_sf->size(1) * output_sf->element_size();
    }
    const int64_t data_bytes = output.size(1) * output.element_size();
    TORCH_CHECK(data_bytes <= std::numeric_limits<int>::max(), "dispatch_copy: row exceeds int range");
    if (output.size(0) == 0)
        return;
    const EpDispatchCopy kernel{static_cast<const uint8_t*>(recv.data_ptr()),
                                recv_sf.has_value() ? static_cast<const uint8_t*>(recv_sf->data_ptr()) : nullptr,
                                static_cast<const uint8_t*>(x.data_ptr()),
                                x_sf.has_value() ? static_cast<const uint8_t*>(x_sf->data_ptr()) : nullptr,
                                static_cast<uint8_t*>(output.data_ptr()),
                                output_sf.has_value() ? static_cast<uint8_t*>(output_sf->data_ptr()) : nullptr,
                                index.data_ptr<int32_t>(),
                                int(data_bytes),
                                int(sf_bytes)};
    const int64_t vectors = (data_bytes + 15) / 16;
    const int threads = int(std::clamp<int64_t>((vectors + 31) / 32 * 32, 32, 256));
    const at::DeviceGuard device_guard(device);
    auto& queue = at::xpu::getCurrentXPUStream(device.index()).queue();
    queue.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(size_t(output.size(0)) * threads, threads), kernel); });
}

}  // namespace deep_ep::mega_moe
