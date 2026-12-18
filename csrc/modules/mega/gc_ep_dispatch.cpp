#include <limits>

#include <ATen/MemoryOverlap.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "gc_ep_dispatch.hpp"

namespace deep_ep::mega_moe {

namespace {

struct ScatterParams {
    const int32_t* indices;
    uint8_t* out;
    uint8_t* out_sf;
    int rows;
};

inline void scatter_local(const EpDispatchLLParams& p, const ScatterParams& s, sycl::nd_item<1> item) {
    using Vec = sycl::vec<uint32_t, 4>;
    const int lid = int(item.get_local_id(0));
    const auto* inbox = reinterpret_cast<const uint8_t*>(p.peers[p.rank]);
    for (int row = int(item.get_group(0)); row < s.rows; row += p.groups) {
        const int source = s.indices[2 * row];
        const int token = s.indices[2 * row + 1];
        const int64_t inbox_row = (int64_t(p.slot) * p.ranks + source) * p.tokens + token;
        const uint8_t* src = source == p.rank ? p.x + int64_t(token) * p.row_bytes : inbox + p.data_offset + inbox_row * p.row_bytes;
        auto* dst = reinterpret_cast<Vec*>(s.out + int64_t(row) * p.row_bytes);
        for (int64_t v = lid; v < p.row_bytes / 16; v += kLLThreads)
            dst[v] = reinterpret_cast<const Vec*>(src)[v];
        if (p.sf_bytes) {
            const uint8_t* src_sf = source == p.rank ? p.x_sf + int64_t(token) * p.sf_bytes : inbox + p.sf_offset + inbox_row * p.sf_bytes;
            uint8_t* dst_sf = s.out_sf + int64_t(row) * p.sf_bytes;
            if (p.sf_bytes % 4 == 0) {
                for (int64_t v = lid; v < p.sf_bytes / 4; v += kLLThreads)
                    reinterpret_cast<uint32_t*>(dst_sf)[v] = reinterpret_cast<const uint32_t*>(src_sf)[v];
            } else {
                for (int64_t v = lid; v < p.sf_bytes; v += kLLThreads)
                    dst_sf[v] = src_sf[v];
            }
        }
    }
}

template <bool Scatter>
struct EpDispatchLLKernel {
    EpDispatchLLParams p;
    ScatterParams s;

    void operator()(sycl::nd_item<1> item) const {
        ep_dispatch_ll_device<Scatter>(p, item);
        if constexpr (Scatter)
            scatter_local(p, s, item);
    }
};

}  // namespace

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
                    bool scatter,
                    const c10::optional<torch::Tensor>& indices,
                    const c10::optional<torch::Tensor>& out,
                    const c10::optional<torch::Tensor>& out_sf) {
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
    TORCH_CHECK(experts_per_rank > 0 && experts_per_rank <= std::numeric_limits<int>::max() / ranks, "invalid experts_per_rank");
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
    TORCH_CHECK(groups >= 0 && data_offset >= 0, "groups must be >= 0 (0: auto) and data_offset >= 0");
    groups = ep_ll_resolve_groups(groups, x.size(0), row_bytes, ranks, data_offset);
    TORCH_CHECK(groups <= std::numeric_limits<int>::max() / ranks &&
                    groups <= data_offset / ((ranks == 8 ? 2 : 1) * ranks * int64_t(sizeof(uint32_t))),
                "invalid groups / data_offset: flags overlap the inbox");
    TORCH_CHECK(row_bytes <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks) &&
                    x.size(0) <= (std::numeric_limits<int64_t>::max() - data_offset) / (2 * ranks * row_bytes),
                "inbox data extent overflows int64");
    const int64_t data_end = data_offset + 2 * ranks * x.size(0) * row_bytes;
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
        TORCH_CHECK(x.size(0) <= (std::numeric_limits<int64_t>::max() - sf_offset) / (2 * ranks * sf_bytes),
                    "inbox scale extent overflows int64");
    }
    ScatterParams s{};
    if (scatter) {
        TORCH_CHECK(indices.has_value() && out.has_value(), "scatter requires indices and out");
        TORCH_CHECK(indices->device() == device && indices->scalar_type() == at::kInt && indices->is_contiguous() && indices->dim() == 2 &&
                        indices->size(1) == 2 && indices->size(0) <= std::numeric_limits<int>::max(),
                    "indices must be contiguous int32 [rows, 2] on x's device");
        TORCH_CHECK(out->device() == device && out->scalar_type() == dtype && out->is_contiguous() && out->dim() == 2 &&
                        out->size(0) == indices->size(0) && out->size(1) == x.size(1) &&
                        reinterpret_cast<uintptr_t>(out->data_ptr()) % 16 == 0,
                    "out must be contiguous [rows, row] with x's dtype, device and 16-byte alignment");
        at::assert_no_overlap(x, *out);
        TORCH_CHECK(out_sf.has_value() == x_sf.has_value(), "scatter MX types require out_sf; FP16/BF16 takes no scales");
        if (out_sf.has_value()) {
            TORCH_CHECK(out_sf->device() == device && out_sf->scalar_type() == x_sf->scalar_type() && out_sf->is_contiguous() &&
                            out_sf->dim() == 2 && out_sf->size(0) == indices->size(0) && out_sf->size(1) == x_sf->size(1) &&
                            (sf_bytes % 4 != 0 || reinterpret_cast<uintptr_t>(out_sf->data_ptr()) % 4 == 0),
                        "out_sf must be row-major [rows, scales] with x_sf's dtype and device");
            at::assert_no_overlap(*x_sf, *out_sf);
            s.out_sf = static_cast<uint8_t*>(out_sf->data_ptr());
        }
        s.indices = indices->data_ptr<int32_t>();
        s.out = static_cast<uint8_t*>(out->data_ptr());
        s.rows = int(indices->size(0));
    } else {
        TORCH_CHECK(!indices.has_value() && !out.has_value() && !out_sf.has_value(), "scatter outputs require scatter=true");
    }
    const EpDispatchLLParams p{peers.data_ptr<int64_t>(),
                               static_cast<const uint8_t*>(x.data_ptr()),
                               x_sf.has_value() ? static_cast<const uint8_t*>(x_sf->data_ptr()) : nullptr,
                               topk_idx.data_ptr<int32_t>(),
                               data_offset,
                               sf_offset,
                               row_bytes,
                               sf_bytes,
                               int(x.size(0)),
                               int(topk_idx.size(1)),
                               int(experts_per_rank),
                               int(rank),
                               int(ranks),
                               int(groups),
                               int(tag & 1),
                               uint32_t(tag)};
    const at::DeviceGuard device_guard(device);
    auto& queue = at::xpu::getCurrentXPUStream(device.index()).queue();
    if (scatter) {
        const auto dev = queue.get_device();
        const auto cores = dev.get_info<sycl::info::device::max_compute_units>() /
            dev.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
        TORCH_CHECK(groups <= cores, "scatter dispatch requires at most one resident work-group per Xe-core");
    }
    namespace syclex = sycl::ext::oneapi::experimental;
    queue.submit([&](sycl::handler& h) {
        const sycl::nd_range<1> range(size_t(p.groups) * kLLThreads, kLLThreads);
        const auto properties = syclex::properties{syclex::sub_group_size<kLLSubgroup>};
        if (scatter)
            h.parallel_for(range, properties, EpDispatchLLKernel<true>{p, s});
        else
            h.parallel_for(range, properties, EpDispatchLLKernel<false>{p, s});
    });
}

}  // namespace deep_ep::mega_moe
