#include <torch/library.h>

#include <optional>
#include <type_traits>

#include "../collectives/RingISHMEMCommon.hpp"
#include "ring_config.hpp"

namespace deep_symm::ring_ishmem {
namespace {

#ifndef AT_DISPATCH_FLOAT_AND_BFLOAT16
#define AT_DISPATCH_FLOAT_AND_BFLOAT16(scalar_type, name, ...) \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

// ===========================================================================
// Fused MoE unpermute + dual-path iSHMEM ring reduce-scatter.
//
// Local work matches RingReduceScatterUnpermute.cpp: for each global token we
// gather top-k expert rows from expert_output, apply topk_weights, and sum the
// result into either the incoming partial (step>0) or zero (step==0).
//
// Communication matches RingReduceScatterISHMEM.cpp (and shares its house
// style with AllreduceISHMEM.cpp): the direct-vs-NIC transport decision is
// made once per ring edge (`right_uses_nic` / `left_uses_nic`, derived from
// `topology[rank]`/`topology[left]`) rather than per work-group, using the
// shared symmetric iSHMEM accumulation buffer plus the common signal
// pad/tag helpers.
// ===========================================================================

// Fixed-size bound for the per-token top-k routing table kept resident in
// registers across unpermute_token's vector loop (see unpermute_token below).
// Mirrors RingReduceScatterUnpermuteSingleKernel::kRoutingSlots in
// RingReduceScatterUnpermute.cpp (16 comfortably covers production topk
// values, e.g. DeepEP low-latency topk=9).
constexpr int32_t kMaxUnpermuteTopk = 16;

inline int64_t next_pow2(int64_t x) {
    int64_t p = 1;
    while (p < x)
        p <<= 1;
    return p;
}

inline void compute_launch_tokens_ishmem(
    int64_t num_tokens_per_rank, int64_t hidden, int32_t threads, int32_t& num_wg, int64_t& tokens_per_wg) {
    const int32_t max_wg =
        std::min(max_work_groups("RING_ISHMEM_REDUCE_SCATTER_MAX_WG"), deep_symm::moe_tp::ring_reduce_scatter_unpermute_max_wg_runtime());
    int32_t candidate_wg = 1;
    int64_t elements_per_wg = num_tokens_per_rank * hidden;
    compute_launch(num_tokens_per_rank * hidden, threads, 8, max_wg, candidate_wg, elements_per_wg);
    int64_t tpw = next_pow2((num_tokens_per_rank + candidate_wg - 1) / candidate_wg);
    if (tpw < 1)
        tpw = 1;
    int64_t nwg = (num_tokens_per_rank + tpw - 1) / tpw;
    if (nwg < 1)
        nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    tokens_per_wg = tpw;
}

template <typename scalar_t, int VEC_SIZE, int TOPK = 0>
struct RingReduceScatterISHMEMUnpermuteKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    // TOPK > 0 is an exact compile-time top-k count (mirrors
    // RingReduceScatterUnpermuteSingleKernel::kRoutingSlots in
    // RingReduceScatterUnpermute.cpp): every one of its TOPK iterations below
    // does real work since the shape itself guarantees TOPK valid slots (a
    // slot's scatter_idx can still be -1 and is skipped, but there is no
    // padding). TOPK == 0 is the generic fallback for any other runtime topk,
    // using a fixed kMaxUnpermuteTopk-sized array padded with -1 sentinels
    // past the real `topk`.
    static constexpr int kRoutingSlots = (TOPK > 0) ? TOPK : kMaxUnpermuteTopk;

    const scalar_t* expert_output_ptr;
    scalar_t* acc_ptr;
    scalar_t* output_ptr;
    uint64_t* pad;
    uint64_t* tag_buf;
    scalar_t* right_acc_direct;
    uint64_t* right_pad_direct;
    const int32_t* scatter_idx_ptr;
    const float* topk_weights_ptr;
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_wg;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_wg;
    bool right_uses_nic;
    bool left_uses_nic;
    uint64_t tag;

    inline void unpermute_token(
        int64_t gt, const scalar_t* acc_row, scalar_t* dst_row, int32_t lid, int32_t lsize, bool remote_store = false) const {
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const int64_t topk_base = gt * topk;
        // Load this token's top-k routing table ONCE into registers (mirrors
        // RingReduceScatterUnpermuteSingleKernel::unpermute_token in
        // RingReduceScatterUnpermute.cpp) instead of re-reading
        // scatter_idx/topk_weights from global memory on every vh iteration
        // below; for wide hidden rows (hidden_vecs > lsize) a thread visits
        // multiple vh, so this removes a real redundant global read, not just
        // a theoretical one.
        int32_t rows[kRoutingSlots];
        float weights[kRoutingSlots];
        if constexpr (TOPK > 0) {
#pragma unroll
            for (int32_t k = 0; k < TOPK; ++k) {
                rows[k] = scatter_idx_ptr[topk_base + k];
                weights[k] = topk_weights_ptr[topk_base + k];
            }
        } else {
#pragma unroll
            for (int32_t k = 0; k < kMaxUnpermuteTopk; ++k) {
                if (k < topk) {
                    rows[k] = scatter_idx_ptr[topk_base + k];
                    weights[k] = topk_weights_ptr[topk_base + k];
                } else {
                    rows[k] = -1;
                    weights[k] = 0.0f;
                }
            }
        }
        for (int64_t vh = lid; vh < hidden_vecs; vh += lsize) {
            const int64_t h_start = vh * VEC_SIZE;
            float acc[VEC_SIZE];
            if (acc_row != nullptr) {
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i)
                    acc[i] = static_cast<float>(acc_row[h_start + i]);
            } else {
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i)
                    acc[i] = 0.0f;
            }
#pragma unroll
            for (int32_t k = 0; k < kRoutingSlots; ++k) {
                if (rows[k] < 0)
                    continue;
                const scalar_t* src = expert_output_ptr + static_cast<int64_t>(rows[k]) * hidden + h_start;
                const vec_t sv = *reinterpret_cast<const vec_t*>(src);
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i) {
                    const vec_elem_t bits = sv[i];
                    acc[i] = sycl::fma(weights[k], static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits)), acc[i]);
                }
            }
            vec_t out;
#pragma unroll
            for (int i = 0; i < VEC_SIZE; ++i) {
                const scalar_t value = static_cast<scalar_t>(acc[i]);
                out[i] = *reinterpret_cast<const vec_elem_t*>(&value);
            }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
            if (remote_store) {
                store_vector(reinterpret_cast<vec_t*>(dst_row + h_start), out, true);
            } else {
                *reinterpret_cast<vec_t*>(dst_row + h_start) = out;
            }
#else
            *reinterpret_cast<vec_t*>(dst_row + h_start) = out;
#endif
        }
        for (int64_t h = hidden_vecs * VEC_SIZE + lid; h < hidden; h += lsize) {
            float acc = (acc_row != nullptr) ? static_cast<float>(acc_row[h]) : 0.0f;
#pragma unroll
            for (int32_t k = 0; k < kRoutingSlots; ++k) {
                if (rows[k] < 0)
                    continue;
                acc = sycl::fma(weights[k], static_cast<float>(expert_output_ptr[static_cast<int64_t>(rows[k]) * hidden + h]), acc);
            }
            dst_row[h] = static_cast<scalar_t>(acc);
        }
    }

    inline void unpermute_block(int32_t block,
                                const scalar_t* acc_base,
                                scalar_t* dst_base,
                                int64_t token_base,
                                int64_t token_cnt,
                                int32_t lid,
                                int32_t lsize,
                                bool remote_store = false) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
            const int64_t row_off = (static_cast<int64_t>(block) * num_tokens_per_rank + local_t) * hidden;
            const scalar_t* acc_row = (acc_base != nullptr) ? acc_base + row_off : nullptr;
            scalar_t* dst_row = dst_base + row_off;
            unpermute_token(gt, acc_row, dst_row, lid, lsize, remote_store);
        }
    }

    inline void unpermute_final(
        int32_t block, const scalar_t* acc_base, int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
            const int64_t row_off = (static_cast<int64_t>(block) * num_tokens_per_rank + local_t) * hidden;
            const scalar_t* acc_row = acc_base + row_off;
            scalar_t* dst_row = output_ptr + local_t * hidden;
            unpermute_token(gt, acc_row, dst_row, lid, lsize);
        }
    }

    inline void unpermute_local_only(int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(rank) * num_tokens_per_rank + local_t;
            scalar_t* dst_row = output_ptr + local_t * hidden;
            unpermute_token(gt, nullptr, dst_row, lid, lsize);
        }
    }

    // Pin sub-group size explicitly: without it IGC is free to pick
    // SIMD8/SIMD16 for this gather-heavy kernel, which has been observed to
    // crash the IGC JIT translator at first kernel launch.
    void operator() [[sycl::reqd_sub_group_size(32)]] (sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const uint32_t qp = static_cast<uint32_t>(wg);

        const int64_t token_base = static_cast<int64_t>(wg) * tokens_per_wg;
        int64_t token_cnt = num_tokens_per_rank - token_base;
        if (token_cnt > tokens_per_wg)
            token_cnt = tokens_per_wg;
        if (token_cnt < 0)
            token_cnt = 0;

        if (world_size == 1) {
            unpermute_local_only(token_base, token_cnt, lid, lsize);
            return;
        }

        const int32_t first_block = (rank - 1 + world_size) % world_size;
        const int64_t first_signal_slot = wg;
        const int64_t first_count = token_cnt * hidden;
        if (right_uses_nic) {
            unpermute_block(first_block, nullptr, acc_ptr, token_base, token_cnt, lid, lsize);
            item.barrier(sycl::access::fence_space::local_space);
            if (first_count > 0) {
                const int64_t first_offset = (static_cast<int64_t>(first_block) * num_tokens_per_rank + token_base) * hidden;
                ishmemx_putmem_nbi_work_group_qp(acc_ptr + first_offset,
                                                 acc_ptr + first_offset,
                                                 static_cast<size_t>(first_count * sizeof(scalar_t)),
                                                 right,
                                                 item.get_group(),
                                                 qp);
            }
            signal_nic(item, pad + first_signal_slot, tag_buf, tag, right, qp);
        } else {
            unpermute_block(first_block, nullptr, right_acc_direct, token_base, token_cnt, lid, lsize, true);
            signal_direct(item, right_pad_direct + first_signal_slot, tag);
        }

        for (int32_t step = 1; step < world_size; ++step) {
            if (left_uses_nic) {
                ishmemx_signal_wait_until_work_group_qp(
                    pad + (static_cast<int64_t>(step - 1) * num_wg + wg), ISHMEM_CMP_GE, tag, right, item.get_group(), qp);
            } else if (lid == 0) {
                wait_for_signal(pad + (static_cast<int64_t>(step - 1) * num_wg + wg), tag, false);
            }
            item.barrier(sycl::access::fence_space::local_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            const int32_t block = (rank - 1 - step + 2 * world_size) % world_size;
            const int64_t offset = (static_cast<int64_t>(block) * num_tokens_per_rank + token_base) * hidden;
            const int64_t count = token_cnt * hidden;

            if (step < world_size - 1) {
                if (right_uses_nic) {
                    unpermute_block(block, acc_ptr, acc_ptr, token_base, token_cnt, lid, lsize);
                    item.barrier(sycl::access::fence_space::local_space);
                    if (count > 0) {
                        ishmemx_putmem_nbi_work_group_qp(
                            acc_ptr + offset, acc_ptr + offset, static_cast<size_t>(count * sizeof(scalar_t)), right, item.get_group(), qp);
                    }
                    signal_nic(item, pad + (static_cast<int64_t>(step) * num_wg + wg), tag_buf, tag, right, qp);
                } else {
                    unpermute_block(block, acc_ptr, right_acc_direct, token_base, token_cnt, lid, lsize, true);
                    signal_direct(item, right_pad_direct + static_cast<int64_t>(step) * num_wg + wg, tag);
                }
            } else {
                unpermute_final(block, acc_ptr, token_base, token_cnt, lid, lsize);
            }
        }

        if (right_uses_nic) {
            ishmemx_quiet_work_group_qp(right, item.get_group(), qp);
        }
    }
};

// Dispatch over a small set of exact compile-time topk values (mirrors
// RingReduceScatterUnpermute.cpp's RING_UNPERMUTE_DISPATCH_TOPK). An exact
// TOPK match means unpermute_token's gather loop does zero padding
// iterations; `kTopk = 0` selects the generic fallback (padded to
// kMaxUnpermuteTopk) for any topk not in this set. topk == 8 is this repo's
// default/most-tested value (SYMM_TOPK), so it is always included.
#define RING_UNPERMUTE_DISPATCH_TOPK(topk_val, call) \
    do {                                             \
        switch (topk_val) {                          \
            case 1:                                  \
                call(1);                             \
                break;                               \
            case 2:                                  \
                call(2);                             \
                break;                               \
            case 4:                                  \
                call(4);                             \
                break;                               \
            case 6:                                  \
                call(6);                             \
                break;                               \
            case 8:                                  \
                call(8);                             \
                break;                               \
            default:                                 \
                call(0);                             \
                break;                               \
        }                                            \
    } while (0)

}  // namespace

at::Tensor ring_reduce_scatter_ishmem_unpermute(const at::Tensor& expert_output,
                                                at::Tensor output,
                                                const at::Tensor& scatter_idx,
                                                const at::Tensor& topk_weights,
                                                int64_t rank,
                                                int64_t world_size,
                                                const std::vector<int64_t>& rdma_edges,
                                                int64_t num_wg_hint) {
    TORCH_CHECK(expert_output.is_xpu() && output.is_xpu(), "ring_reduce_scatter_ishmem_unpermute: tensors must be XPU tensors");
    TORCH_CHECK(expert_output.dim() == 2 && expert_output.is_contiguous(),
                "ring_reduce_scatter_ishmem_unpermute: expert_output must be contiguous [rows, hidden]");
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous(),
                "ring_reduce_scatter_ishmem_unpermute: output must be contiguous [tokens, hidden]");
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous(),
                "ring_reduce_scatter_ishmem_unpermute: scatter_idx must be contiguous int32[num_tokens, topk]");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous() &&
                    topk_weights.sizes() == scatter_idx.sizes(),
                "ring_reduce_scatter_ishmem_unpermute: topk_weights must be contiguous float with scatter_idx shape");
    TORCH_CHECK(expert_output.scalar_type() == output.scalar_type(), "ring_reduce_scatter_ishmem_unpermute: dtype mismatch");
    TORCH_CHECK(expert_output.scalar_type() == at::kFloat || expert_output.scalar_type() == at::kBFloat16,
                "ring_reduce_scatter_ishmem_unpermute: only float32 and bfloat16 are supported");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_reduce_scatter_ishmem_unpermute: invalid rank");
    TORCH_CHECK(world_size > 0, "ring_reduce_scatter_ishmem_unpermute: world_size must be positive");
    const auto topology = validate_topology(rdma_edges, world_size, "ring_reduce_scatter_ishmem_unpermute");

    const int64_t num_tokens_per_rank = output.size(0);
    const int64_t hidden = output.size(1);
    TORCH_CHECK(expert_output.size(1) == hidden, "ring_reduce_scatter_ishmem_unpermute: expert_output hidden must match output");
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size,
                "ring_reduce_scatter_ishmem_unpermute: scatter_idx first dim must equal world_size * tokens");

    if (output.numel() == 0) {
        return output;
    }

    const int device_index = expert_output.device().index();
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, device_index));
    auto& queue = at::xpu::getCurrentXPUStream(device_index).queue();
    ensure_initialized(device_index, rank, world_size);

    auto& allocation = runtime_state().reduce_scatter_unpermute;
    const size_t acc_bytes = static_cast<size_t>(num_tokens_per_rank * world_size * hidden * expert_output.element_size());
    ensure_allocation(allocation, acc_bytes, world_size, queue);

    auto* acc_base = static_cast<uint8_t*>(allocation.data);
    const int32_t right = static_cast<int32_t>((rank + 1) % world_size);
    const int32_t left = static_cast<int32_t>((rank - 1 + world_size) % world_size);
    const bool right_uses_nic = topology[static_cast<size_t>(rank)] != 0;
    const bool left_uses_nic = topology[static_cast<size_t>(left)] != 0;
    auto* right_acc_direct = reinterpret_cast<uint8_t*>(ishmem_ptr(acc_base, right));
    auto* right_pad_direct = static_cast<uint64_t*>(ishmem_ptr(allocation.pad, right));

    constexpr int VEC_SIZE = 8;
    int32_t threads = static_cast<int32_t>(hidden / VEC_SIZE);
    if (threads < 1)
        threads = 1;
    threads = std::min(threads, threads_per_work_group());
    threads = std::min<int32_t>(threads, queue.get_device().get_info<sycl::info::device::max_work_group_size>());

    int32_t num_wg = 1;
    int64_t tokens_per_wg = num_tokens_per_rank;
    if (num_wg_hint > 0) {
        num_wg = static_cast<int32_t>(std::min<int64_t>(num_wg_hint,
                                                        std::min(max_work_groups("RING_ISHMEM_REDUCE_SCATTER_MAX_WG"),
                                                                 deep_symm::moe_tp::ring_reduce_scatter_unpermute_max_wg_runtime())));
        tokens_per_wg = next_pow2((num_tokens_per_rank + num_wg - 1) / num_wg);
        if (tokens_per_wg < 1)
            tokens_per_wg = 1;
        num_wg = static_cast<int32_t>((num_tokens_per_rank + tokens_per_wg - 1) / tokens_per_wg);
    } else {
        compute_launch_tokens_ishmem(num_tokens_per_rank, hidden, threads, num_wg, tokens_per_wg);
    }

    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    const uint64_t tag = next_tag(allocation);
    // NOTE: this launch macro must be defined/undef'd outside the
    // AT_DISPATCH_FLOAT_AND_BFLOAT16(...) call below -- its body is forwarded as a
    // macro argument, and embedding #define/#undef inside a macro argument is
    // undefined behavior (the directives are not reliably processed there); see
    // RING_UNPERMUTE_PUSH_LAUNCH in RingReduceScatterUnpermute.cpp.
#define RING_ISHMEM_UNPERMUTE_LAUNCH_CASE(kTopk)                                                                                 \
    do {                                                                                                                         \
        auto ring = queue.submit([&](sycl::handler& cgh) {                                                                       \
            cgh.parallel_for(                                                                                                    \
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * static_cast<size_t>(threads)),                    \
                                  sycl::range<1>(static_cast<size_t>(threads))),                                                 \
                RingReduceScatterISHMEMUnpermuteKernel<scalar_t, VEC_SIZE, kTopk>{expert_output.data_ptr<scalar_t>(),            \
                                                                                  reinterpret_cast<scalar_t*>(acc_base),         \
                                                                                  output.data_ptr<scalar_t>(),                   \
                                                                                  allocation.pad,                                \
                                                                                  allocation.tag_buf,                            \
                                                                                  reinterpret_cast<scalar_t*>(right_acc_direct), \
                                                                                  right_pad_direct,                              \
                                                                                  scatter_idx.data_ptr<int32_t>(),               \
                                                                                  topk_weights.data_ptr<float>(),                \
                                                                                  hidden,                                        \
                                                                                  num_tokens_per_rank,                           \
                                                                                  tokens_per_wg,                                 \
                                                                                  topk,                                          \
                                                                                  static_cast<int32_t>(rank),                    \
                                                                                  static_cast<int32_t>(world_size),              \
                                                                                  right,                                         \
                                                                                  num_wg,                                        \
                                                                                  right_uses_nic,                                \
                                                                                  left_uses_nic,                                 \
                                                                                  tag});                                         \
        });                                                                                                                      \
        ring.wait_and_throw();                                                                                                   \
    } while (0)
    AT_DISPATCH_FLOAT_AND_BFLOAT16(output.scalar_type(), "ring_reduce_scatter_ishmem_unpermute", [&]() {
        RING_UNPERMUTE_DISPATCH_TOPK(topk, RING_ISHMEM_UNPERMUTE_LAUNCH_CASE);
    });
#undef RING_ISHMEM_UNPERMUTE_LAUNCH_CASE
    return output;
}

}  // namespace deep_symm::ring_ishmem

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "ring_reduce_scatter_ishmem_unpermute(Tensor expert_output, Tensor(a!) output, Tensor scatter_idx, "
        "Tensor topk_weights, int rank, int world_size, int[] rdma_edges, "
        "int num_wg_hint=-1) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("ring_reduce_scatter_ishmem_unpermute", TORCH_FN(deep_symm::ring_ishmem::ring_reduce_scatter_ishmem_unpermute));
}
