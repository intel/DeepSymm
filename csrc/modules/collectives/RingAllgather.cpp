#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include "../moe_tp/ring_config.hpp"
#include "../moe_tp/ring_signal.hpp"

// ===========================================================================
// Ring allgather using symmetric memory  --  SINGLE-KERNEL chunked variant.
//
// Modeled after oneCCL's allgatherv_large_sycl_ring_chunking_single_kernel:
// the entire ring (all world_size-1 hops) runs inside ONE kernel launch.
// Cross-rank ordering is performed on-device with per-step signal pads, so
// there are no per-step host launches and no host-side barriers.  Data moves
// by PUSH: each rank writes into its right neighbor's buffer (remote stores
// are far cheaper than remote loads on Xe-Link / PCIe).
//
// Chunking / parallelism model
// ----------------------------
// The per-rank shard of `chunk` elements is split into `num_wg` contiguous
// slices, one per work-group.  Each work-group runs a *fully independent*
// ring pipeline over its own slice:
//   - it only ever waits on the SAME work-group index of the LEFT peer, and
//   - it only signals the SAME work-group index of the RIGHT peer.
// Because work-groups on the same rank never wait on each other, the kernel
// cannot deadlock even if the grid is larger than the number of resident
// work-groups: every work-group makes forward progress independently and
// only blocks on remote peers, which themselves keep retiring work-groups.
//
// Topology (push based): right = (rank + 1) % ws.  Each rank WRITES into the
// RIGHT peer's buffer (remote stores are much cheaper than remote loads on
// Xe-Link / PCIe), matching the oneCCL reference.
//   - Phase 0: copy local shard slice into our OWN output slot `rank`, and
//     also push it into the RIGHT peer's output slot `rank`; signal right
//     (slot 0).
//   - Step t (1..ws-1): wait our OWN signal for phase t-1 (the left peer just
//     pushed block idx=(rank-t+ws)%ws into our output), then forward that
//     block by pushing our output slot idx into the RIGHT peer's output slot
//     idx.  Signal right (slot t).  The final step (t==ws-1) only waits to
//     confirm the last block arrived; it has no block left to forward.
//
// Signal-pad layout (per rank): a flat uint32 array indexed by
//   slot(phase, wg) = phase * num_wg + wg
// `iteration` is a strictly-increasing tag so pads never need clearing
// mid-run (the Python wrapper zeroes them once + barriers before each call).
// ===========================================================================

#ifndef AT_DISPATCH_ALLGATHER_DTYPES
#define AT_DISPATCH_ALLGATHER_DTYPES(scalar_type, name, ...)                                                                      \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__);                                                                 \
                       AT_DISPATCH_CASE(at::kFloat8_e4m3fn, __VA_ARGS__);                                                         \
                       AT_DISPATCH_CASE(at::kFloat8_e5m2, __VA_ARGS__))
#endif

// The bandwidth-critical 16-byte store pushes a block into the right peer's
// output slot over the cross-GPU link. Use an Intel GPU LSC store with explicit
// cache control (L1WB_L3WB) so contiguous remote writes get combined through L3
// into larger burst transactions (same lever measured ~18% faster on the
// reduce-scatter-unpermute push path). Enabled by default; define
// RING_NO_LSC_STORE to fall back to the plain vectorized store.
#if !defined(RING_LSC_STORE) && !defined(RING_NO_LSC_STORE)
#define RING_LSC_STORE 1
#endif

#if defined(RING_LSC_STORE) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
typedef uint32_t ring_lsc_u4 __attribute__((ext_vector_type(4)));
enum RingLscStcc { RING_LSC_STCC_L1UC_L3UC = 1, RING_LSC_STCC_L1WB_L3WB = 7 };
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) ring_lsc_u4* base,
                                                                  int off,
                                                                  ring_lsc_u4 val,
                                                                  enum RingLscStcc cc);
#endif

namespace {

// 16-byte vector store with optional LSC cache control (see RING_LSC_STORE).
template <typename vec_t>
inline void ring_vec_store(vec_t* dst, vec_t vd, int32_t cache_policy) {
#if defined(RING_LSC_STORE) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if constexpr (sizeof(vec_t) == 16) {
        ring_lsc_u4 v = *reinterpret_cast<ring_lsc_u4*>(&vd);
        if (cache_policy == RING_LSC_STCC_L1UC_L3UC) {
            __builtin_IB_lsc_store_global_uint4((__attribute__((opencl_global)) ring_lsc_u4*)(dst), 0, v, RING_LSC_STCC_L1UC_L3UC);
        } else {
            __builtin_IB_lsc_store_global_uint4((__attribute__((opencl_global)) ring_lsc_u4*)(dst), 0, v, RING_LSC_STCC_L1WB_L3WB);
        }
    } else {
        *dst = vd;
    }
#else
    *dst = vd;
#endif
}

template <typename scalar_t, int VEC_SIZE>
struct RingAllgatherSingleKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const scalar_t* input_shard_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* output_ptr;
    int64_t chunk;
    int64_t elems_per_wg;
    int32_t rank;
    int32_t world_size;
    int32_t left;
    int32_t right;
    int32_t num_wg;
    int32_t cache_policy;
    uint32_t tag;

    // Coalesced cooperative copy of `n` elements by one work-group.
    // Uses a vectorized path when both pointers are VEC-aligned.
    inline void wg_copy(const scalar_t* src, scalar_t* dst, int64_t n, int32_t lid, int32_t lsize) const {
        if (n <= 0)
            return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
        if ((a % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
            const int64_t nv = n / VEC_SIZE;
            auto sv = reinterpret_cast<const vec_t*>(src);
            auto dv = reinterpret_cast<vec_t*>(dst);
            for (int64_t i = lid; i < nv; i += lsize)
                ring_vec_store(&dv[i], sv[i], cache_policy);
            for (int64_t i = nv * VEC_SIZE + lid; i < n; i += lsize)
                dst[i] = src[i];
        } else {
            for (int64_t i = lid; i < n; i += lsize)
                dst[i] = src[i];
        }
    }

    // Cooperative copy of `n` elements from `src` into TWO destinations in a
    // single read pass (used by phase 0 to write our shard into our own output
    // and push it to the right peer without reading `src` twice).
    inline void wg_copy2(const scalar_t* src, scalar_t* dst0, scalar_t* dst1, int64_t n, int32_t lid, int32_t lsize) const {
        if (n <= 0)
            return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst0) | reinterpret_cast<uintptr_t>(dst1);
        if ((a % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
            const int64_t nv = n / VEC_SIZE;
            auto sv = reinterpret_cast<const vec_t*>(src);
            auto dv0 = reinterpret_cast<vec_t*>(dst0);
            auto dv1 = reinterpret_cast<vec_t*>(dst1);
            for (int64_t i = lid; i < nv; i += lsize) {
                const vec_t v = sv[i];
                dv0[i] = v;                                // local own slot (plain)
                ring_vec_store(&dv1[i], v, cache_policy);  // remote right peer (LSC push)
            }
            for (int64_t i = nv * VEC_SIZE + lid; i < n; i += lsize) {
                const scalar_t v = src[i];
                dst0[i] = v;
                dst1[i] = v;
            }
        } else {
            for (int64_t i = lid; i < n; i += lsize) {
                const scalar_t v = src[i];
                dst0[i] = v;
                dst1[i] = v;
            }
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));

        // This work-group's slice of a single chunk.
        const int64_t base = static_cast<int64_t>(wg) * elems_per_wg;
        int64_t cnt = chunk - base;
        if (cnt > elems_per_wg)
            cnt = elems_per_wg;
        if (cnt < 0)
            cnt = 0;

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        scalar_t* right_out = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);

        // Phase 0: publish our own shard slice (block `rank`).
        {
            const scalar_t* src = input_shard_ptr + base;
            const int64_t slot = static_cast<int64_t>(rank) * chunk + base;
            // Single read pass: place into our own output slot `rank` AND push the
            // same data into the RIGHT peer's output slot `rank`.
            wg_copy2(src, output_ptr + slot, right_out + slot, cnt, lid, lsize);
            // Write back every writer's remote payload before the leader
            // publishes the completion signal, without evicting cachelines.
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::local_space);
            if (lid == 0 && world_size > 1) {
                store_signal_sys(right_pad + (0 * num_wg + wg), tag);
            }
        }

        // Steps 1..ws-1: forward one freshly-received block per step to the right.
        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0) {
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            }
            item.barrier(sycl::access::fence_space::local_space);
            // All work-items acquire the left peer's published writes into our output.
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            // The block the left peer just delivered into our output buffer.
            const int32_t idx = (rank - t + world_size) % world_size;

            // The last received block is final for us; no further forwarding.
            if (t < world_size - 1) {
                const scalar_t* src = output_ptr + static_cast<int64_t>(idx) * chunk + base;
                scalar_t* dst = right_out + static_cast<int64_t>(idx) * chunk + base;
                wg_copy(src, dst, cnt, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0) {
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
                }
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE>
struct RingAllgatherPullSingleKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const scalar_t* input_shard_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* output_ptr;
    int64_t chunk;
    int64_t elems_per_wg;
    int32_t rank;
    int32_t world_size;
    int32_t left;
    int32_t right;
    int32_t num_wg;
    uint32_t tag;

    inline void wg_copy(const scalar_t* src, scalar_t* dst, int64_t n, int32_t lid, int32_t lsize) const {
        if (n <= 0)
            return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
        if ((a % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
            const int64_t nv = n / VEC_SIZE;
            auto sv = reinterpret_cast<const vec_t*>(src);
            auto dv = reinterpret_cast<vec_t*>(dst);
            for (int64_t i = lid; i < nv; i += lsize)
                dv[i] = sv[i];
            for (int64_t i = nv * VEC_SIZE + lid; i < n; i += lsize)
                dst[i] = src[i];
        } else {
            for (int64_t i = lid; i < n; i += lsize)
                dst[i] = src[i];
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t base = static_cast<int64_t>(wg) * elems_per_wg;
        int64_t cnt = chunk - base;
        if (cnt > elems_per_wg)
            cnt = elems_per_wg;
        if (cnt < 0)
            cnt = 0;

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        const scalar_t* left_out = reinterpret_cast<const scalar_t*>(rank_buffers_ptr[left]);

        const int64_t own_slot = static_cast<int64_t>(rank) * chunk + base;
        wg_copy(input_shard_ptr + base, output_ptr + own_slot, cnt, lid, lsize);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::local_space);
        if (lid == 0) {
            store_signal_sys(right_pad + wg, tag);
        }

        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0) {
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            }
            item.barrier(sycl::access::fence_space::local_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            const int32_t idx = (rank - t + world_size) % world_size;
            const int64_t slot = static_cast<int64_t>(idx) * chunk + base;
            wg_copy(left_out + slot, output_ptr + slot, cnt, lid, lsize);

            if (t < world_size - 1) {
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0) {
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
                }
            }
        }
    }
};

// Deterministic (rank-independent) work-group count for a given chunk size.
// The caller supplies the algorithm-specific cap; the result must be identical
// on every rank because the signal-pad slot layout depends on it.
// Each work-group's slice start is rounded to `align_elems` (256 B) because
// slices that are only 16 B-aligned (e.g. odd tokens-per-rank) run ~2x slower.
inline void compute_launch(
    int64_t chunk, int64_t threads, int VEC_SIZE, int64_t align_elems, int32_t max_wg, int32_t& num_wg, int64_t& elems_per_wg) {
    const int64_t per_wg = threads * VEC_SIZE;
    int64_t nwg = (chunk + per_wg - 1) / per_wg;
    if (nwg < 1)
        nwg = 1;
    if (nwg > max_wg)
        nwg = max_wg;
    int64_t epw = (chunk + nwg - 1) / nwg;
    const int64_t align = std::max<int64_t>(align_elems, VEC_SIZE);
    epw = ((epw + align - 1) / align) * align;
    nwg = (chunk + epw - 1) / epw;
    if (nwg < 1)
        nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    elems_per_wg = epw;
}

}  // namespace

// output is rank's slice of symmetric memory and must equal
// rank_buffers_ptr[rank]; peers read it directly.
at::Tensor ring_allgather_push(const at::Tensor& input_shard,
                               const at::Tensor& rank_buffers_ptr,
                               const at::Tensor& signal_pads_ptr,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               int64_t iteration) {
    TORCH_CHECK(input_shard.dim() == 1, "ring_allgather: input_shard must be 1D");
    TORCH_CHECK(input_shard.is_contiguous(), "ring_allgather: input_shard must be contiguous");
    TORCH_CHECK(output.dim() == 1, "ring_allgather: output must be 1D");
    TORCH_CHECK(output.is_contiguous(), "ring_allgather: output must be contiguous");
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ring_allgather: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ring_allgather: rank_buffers_ptr must be int64");
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size,
                "ring_allgather: signal_pads_ptr must be 1D with size == world_size");
    TORCH_CHECK(signal_pads_ptr.scalar_type() == at::kLong, "ring_allgather: signal_pads_ptr must be int64");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_allgather: rank must be in [0, world_size)");
    TORCH_CHECK(input_shard.scalar_type() == output.scalar_type(), "ring_allgather: input_shard and output must have same dtype");
    TORCH_CHECK(iteration > 0, "ring_allgather: iteration must be > 0");

    const int64_t chunk = input_shard.numel();
    TORCH_CHECK(output.numel() == chunk * world_size, "ring_allgather: output.numel() must equal input_shard.numel() * world_size");

    if (chunk == 0 || world_size == 1) {
        if (chunk != 0) {
            // world_size == 1: just copy local shard into the single slot.
            output.narrow(0, 0, chunk).copy_(input_shard);
        }
        return output;
    }

    c10::Device device(c10::DeviceType::XPU, output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    const int32_t left = (r - 1 + ws) % ws;
    const int32_t right = (r + 1) % ws;
    const int32_t cache_policy = deep_symm::moe_tp::kMoeTpCachePolicyWb;
    const uint32_t tag = static_cast<uint32_t>(iteration);

    constexpr int64_t threads = 256;
    int32_t num_wg = 1;
    int64_t elems_per_wg = chunk;

    AT_DISPATCH_ALLGATHER_DTYPES(output.scalar_type(), "ring_allgather", [&]() {
        // Match the fused allgather+permute kernel: keep vec_t at 16 bytes so
        // 8-bit dtypes reach the ring_vec_store LSC fast path (sizeof(vec_t)==16)
        // instead of falling back to the scalar store.
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        compute_launch(
            chunk, threads, VEC_SIZE, 256 / sizeof(scalar_t), deep_symm::moe_tp::ring_allgather_max_wg_runtime(), num_wg, elems_per_wg);
        auto kfn = RingAllgatherSingleKernel<scalar_t, VEC_SIZE>{input_shard.data_ptr<scalar_t>(),
                                                                 rank_buffers_ptr.data_ptr<int64_t>(),
                                                                 signal_pads_ptr.data_ptr<int64_t>(),
                                                                 output.data_ptr<scalar_t>(),
                                                                 chunk,
                                                                 elems_per_wg,
                                                                 r,
                                                                 ws,
                                                                 left,
                                                                 right,
                                                                 num_wg,
                                                                 cache_policy,
                                                                 tag};
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);
    });

    return output;
}

at::Tensor ring_allgather_pull(const at::Tensor& input_shard,
                               const at::Tensor& rank_buffers_ptr,
                               const at::Tensor& signal_pads_ptr,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               int64_t iteration) {
    TORCH_CHECK(input_shard.dim() == 1 && input_shard.is_contiguous(), "ring_allgather_pull: input_shard must be contiguous 1D");
    TORCH_CHECK(output.dim() == 1 && output.is_contiguous(), "ring_allgather_pull: output must be contiguous 1D");
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size && rank_buffers_ptr.scalar_type() == at::kLong,
                "ring_allgather_pull: rank_buffers_ptr must be int64[world_size]");
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size && signal_pads_ptr.scalar_type() == at::kLong,
                "ring_allgather_pull: signal_pads_ptr must be int64[world_size]");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_allgather_pull: rank must be in [0, world_size)");
    TORCH_CHECK(input_shard.scalar_type() == output.scalar_type(), "ring_allgather_pull: input/output dtype mismatch");
    TORCH_CHECK(iteration > 0, "ring_allgather_pull: iteration must be > 0");

    const int64_t chunk = input_shard.numel();
    TORCH_CHECK(output.numel() == chunk * world_size, "ring_allgather_pull: invalid output size");
    if (chunk == 0 || world_size == 1) {
        if (chunk != 0)
            output.copy_(input_shard);
        return output;
    }

    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, output.device().index()));
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    constexpr int64_t threads = 256;
    int32_t num_wg = 1;
    int64_t elems_per_wg = chunk;

    AT_DISPATCH_ALLGATHER_DTYPES(output.scalar_type(), "ring_allgather_pull", [&]() {
        constexpr int VEC_SIZE = sizeof(scalar_t) == 1 ? 16 : 32 / sizeof(scalar_t);
        compute_launch(chunk,
                       threads,
                       VEC_SIZE,
                       256 / sizeof(scalar_t),
                       deep_symm::moe_tp::ring_allgather_pull_max_wg_runtime(),
                       num_wg,
                       elems_per_wg);
        auto kfn = RingAllgatherPullSingleKernel<scalar_t, VEC_SIZE>{input_shard.data_ptr<scalar_t>(),
                                                                     rank_buffers_ptr.data_ptr<int64_t>(),
                                                                     signal_pads_ptr.data_ptr<int64_t>(),
                                                                     output.data_ptr<scalar_t>(),
                                                                     chunk,
                                                                     elems_per_wg,
                                                                     r,
                                                                     ws,
                                                                     (r - 1 + ws) % ws,
                                                                     (r + 1) % ws,
                                                                     num_wg,
                                                                     static_cast<uint32_t>(iteration)};
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);
    });
    return output;
}

at::Tensor ring_allgather(const at::Tensor& input_shard,
                          const at::Tensor& rank_buffers_ptr,
                          const at::Tensor& signal_pads_ptr,
                          at::Tensor output,
                          int64_t rank,
                          int64_t world_size,
                          int64_t iteration,
                          const std::string& algorithm) {
    TORCH_CHECK(algorithm == "push" || algorithm == "pull", "ring_allgather: algorithm must be 'push' or 'pull', got '", algorithm, "'");
    if (algorithm == "pull") {
        return ring_allgather_pull(input_shard, rank_buffers_ptr, signal_pads_ptr, output, rank, world_size, iteration);
    }
    return ring_allgather_push(input_shard, rank_buffers_ptr, signal_pads_ptr, output, rank, world_size, iteration);
}

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "ring_allgather(Tensor input_shard, Tensor rank_buffers_ptr, "
        "Tensor signal_pads_ptr, Tensor(a!) output, int rank, int world_size, "
        "int iteration, str algorithm='push') -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("ring_allgather", ring_allgather);
}
