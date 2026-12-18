#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include "../moe_tp/ring_config.hpp"
#include "../moe_tp/ring_signal.hpp"

// ===========================================================================
// Ring reduce-scatter using symmetric memory  --  SINGLE-KERNEL, PUSH based.
//
// This mirrors the pipelined ring algorithm used by oneCCL's
// reduce_scatter_large_sycl_ring: every rank starts with the full input
// ([world_size, chunk]); over the ring steps the partial sum for each block is
// accumulated one hop at a time, so each link only carries one chunk per step
// (instead of an all-to-all fan-in).  Data moves by PUSH: each rank WRITES the
// running partial into its right neighbor's `acc` buffer (remote stores are
// far cheaper than remote loads on Xe-Link / PCIe).
//
// Topology (push based): right = (rank + 1) % ws.  The partial sum for final
// block b flows b+1 -> b+2 -> ... -> b, gaining one rank's contribution per
// hop, and is finalized on rank b (the standard reduce-scatter mapping where
// rank r receives reduced block r).  See the kernel comment for the per-step
// block schedule.
//
// Cross-rank ordering uses per-step signal pads (system-scope release/acquire)
// just like the oneCCL device-side ring kernels. `iteration` is a strictly
// increasing tag so the signal pads never need to be reset between calls.
// ===========================================================================

#ifndef AT_DISPATCH_RS_DTYPES
#define AT_DISPATCH_RS_DTYPES(scalar_type, name, ...)                                                                             \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

// The bandwidth-critical 16-byte store pushes the running partial into the
// right peer's acc over the cross-GPU link. A per-writer clean fence makes the
// cached payload peer-visible without evicting it and paying a refill cost on
// the next ring step. Define RING_NO_LSC_STORE to use plain vectorized stores.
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

// SINGLE-KERNEL chunked ring reduce-scatter (PUSH based).
//
// Each work-group owns a contiguous slice [base, base+cnt) of the per-block
// `chunk` dimension and runs an independent ring pipeline over that slice,
// waiting only on the SAME work-group index of the LEFT peer and signaling
// only the SAME work-group index of the RIGHT peer (see RingAllgather.cpp for
// why this avoids deadlocks).  Like the oneCCL reference, data moves by PUSH:
// the running partial sum is WRITTEN into the right peer's `acc` buffer
// (remote stores are far cheaper than remote loads on Xe-Link / PCIe).
//
// The partial sum for final block b travels the ring b+1 -> b+2 -> ... -> b,
// gaining one rank's contribution at each hop.  From rank r's view, at step t
// it handles block b_t = (rank - 1 - t + ws) % ws:
//   - Phase 0 (t=0): push our own input[b0] (b0=(rank-1+ws)%ws) into the
//     right peer's acc[b0]; signal right (slot 0).  No incoming partial yet.
//   - Step t (1..ws-2): wait our OWN signal for phase t-1 (left pushed the
//     partial for block b_t into our acc[b_t]); push input[b_t] + acc[b_t]
//     into the right peer's acc[b_t]; signal right (slot t).
//   - Step ws-1: b_t == rank is final for us; wait phase ws-2, then write
//     input[rank] + acc[rank] into `output` (no push).
//
// `acc` only ever receives remote partials (never pre-initialized); local
// contributions are folded in on the fly.
//
// Signal-pad layout (per rank): slot(phase, wg) = phase * num_wg + wg, with
// phase in [0, ws-1].
template <typename scalar_t, int VEC_SIZE>
struct RingReduceScatterSingleKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const scalar_t* input_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* acc_ptr;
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

    // dst = a + b (accumulate in float) for `n` elements.
    // Vectorized path: load `a` and `b` as VEC_SIZE-wide vectors, fold lane by
    // lane in float, and issue a single VEC_SIZE-wide store — so the remote
    // `dst` store is one coalesced block transaction (the bandwidth-critical
    // part), exactly like wg_copy.  Falls back to scalar when not VEC-aligned.
    inline void wg_add2(const scalar_t* a, const scalar_t* b, scalar_t* dst, int64_t n, int32_t lid, int32_t lsize) const {
        if (n <= 0)
            return;
        const uintptr_t al = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(dst);
        if ((al % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
            const int64_t nv = n / VEC_SIZE;
            auto av = reinterpret_cast<const vec_t*>(a);
            auto bv = reinterpret_cast<const vec_t*>(b);
            auto dv = reinterpret_cast<vec_t*>(dst);
            for (int64_t i = lid; i < nv; i += lsize) {
                vec_t va = av[i];
                vec_t vb = bv[i];
                vec_t vd;
#pragma unroll
                for (int k = 0; k < VEC_SIZE; ++k) {
                    const vec_elem_t ra = va[k];
                    const vec_elem_t rb = vb[k];
                    const scalar_t sa = *reinterpret_cast<const scalar_t*>(&ra);
                    const scalar_t sb = *reinterpret_cast<const scalar_t*>(&rb);
                    const scalar_t sres = static_cast<scalar_t>(static_cast<float>(sa) + static_cast<float>(sb));
                    vd[k] = *reinterpret_cast<const vec_elem_t*>(&sres);
                }
                ring_vec_store(&dv[i], vd, cache_policy);
            }
            for (int64_t i = nv * VEC_SIZE + lid; i < n; i += lsize) {
                dst[i] = static_cast<scalar_t>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
            }
        } else {
            for (int64_t i = lid; i < n; i += lsize) {
                dst[i] = static_cast<scalar_t>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
            }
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
        scalar_t* right_acc = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);

        // Phase 0: start the partial for block b0 by pushing our own contribution.
        {
            const int32_t b0 = (rank - 1 + world_size) % world_size;
            const int64_t off = static_cast<int64_t>(b0) * chunk + base;
            wg_copy(input_ptr + off, right_acc + off, cnt, lid, lsize);
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::local_space);
            if (lid == 0) {
                store_signal_sys(right_pad + (0 * num_wg + wg), tag);
            }
        }

        // Steps 1..ws-1: fold our contribution into the incoming partial and push.
        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0) {
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            }
            item.barrier(sycl::access::fence_space::local_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            const int32_t b_t = (rank - 1 - t + 2 * world_size) % world_size;
            const int64_t off = static_cast<int64_t>(b_t) * chunk + base;

            if (t < world_size - 1) {
                // Forward: right.acc[b_t] = input[b_t] + acc[b_t].
                wg_add2(input_ptr + off, acc_ptr + off, right_acc + off, cnt, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0) {
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
                }
            } else {
                // Final: block `rank` is fully reduced here (b_t == rank).
                wg_add2(input_ptr + off, acc_ptr + off, output_ptr + base, cnt, lid, lsize);
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE>
struct RingReduceScatterPullSingleKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;

    const scalar_t* input_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* acc_ptr;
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
        const uintptr_t alignment = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
        if ((alignment % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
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

    inline void wg_add2(const scalar_t* a, const scalar_t* b, scalar_t* dst, int64_t n, int32_t lid, int32_t lsize) const {
        if (n <= 0)
            return;
        const uintptr_t alignment = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(dst);
        if ((alignment % (VEC_SIZE * sizeof(scalar_t))) == 0 && n >= VEC_SIZE) {
            const int64_t nv = n / VEC_SIZE;
            auto av = reinterpret_cast<const vec_t*>(a);
            auto bv = reinterpret_cast<const vec_t*>(b);
            auto dv = reinterpret_cast<vec_t*>(dst);
            for (int64_t i = lid; i < nv; i += lsize) {
                const vec_t va = av[i];
                const vec_t vb = bv[i];
                vec_t vd;
#pragma unroll
                for (int k = 0; k < VEC_SIZE; ++k) {
                    const vec_elem_t ra = va[k];
                    const vec_elem_t rb = vb[k];
                    const scalar_t sa = *reinterpret_cast<const scalar_t*>(&ra);
                    const scalar_t sb = *reinterpret_cast<const scalar_t*>(&rb);
                    const scalar_t v = static_cast<scalar_t>(static_cast<float>(sa) + static_cast<float>(sb));
                    vd[k] = *reinterpret_cast<const vec_elem_t*>(&v);
                }
                dv[i] = vd;
            }
            for (int64_t i = nv * VEC_SIZE + lid; i < n; i += lsize)
                dst[i] = static_cast<scalar_t>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
        } else {
            for (int64_t i = lid; i < n; i += lsize)
                dst[i] = static_cast<scalar_t>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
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
        const scalar_t* left_acc = reinterpret_cast<const scalar_t*>(rank_buffers_ptr[left]);

        const int32_t b0 = (rank - 1 + world_size) % world_size;
        const int64_t off0 = static_cast<int64_t>(b0) * chunk + base;
        wg_copy(input_ptr + off0, acc_ptr + off0, cnt, lid, lsize);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::local_space);
        if (lid == 0)
            store_signal_sys(right_pad + wg, tag);

        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0)
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            item.barrier(sycl::access::fence_space::local_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            const int32_t b = (rank - 1 - t + 2 * world_size) % world_size;
            const int64_t off = static_cast<int64_t>(b) * chunk + base;
            if (t < world_size - 1) {
                wg_add2(input_ptr + off, left_acc + off, acc_ptr + off, cnt, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0)
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
            } else {
                wg_add2(input_ptr + off, left_acc + off, output_ptr + base, cnt, lid, lsize);
            }
        }
    }
};

// Deterministic work-group count using the caller's algorithm-specific cap.
// Each work-group's slice start is rounded to `align_elems` (256 B) because
// slices that are only 16 B-aligned (e.g. odd tokens-per-rank) run slower.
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

// `acc` is rank's symmetric-memory buffer and must equal
// rank_buffers_ptr[rank]; peers read it directly.
at::Tensor ring_reduce_scatter_push(const at::Tensor& input,
                                    const at::Tensor& rank_buffers_ptr,
                                    const at::Tensor& signal_pads_ptr,
                                    at::Tensor acc,
                                    at::Tensor output,
                                    int64_t rank,
                                    int64_t world_size,
                                    int64_t iteration) {
    TORCH_CHECK(input.dim() == 1, "ring_reduce_scatter: input must be 1D");
    TORCH_CHECK(input.is_contiguous(), "ring_reduce_scatter: input must be contiguous");
    TORCH_CHECK(acc.dim() == 1, "ring_reduce_scatter: acc must be 1D");
    TORCH_CHECK(acc.is_contiguous(), "ring_reduce_scatter: acc must be contiguous");
    TORCH_CHECK(output.dim() == 1, "ring_reduce_scatter: output must be 1D");
    TORCH_CHECK(output.is_contiguous(), "ring_reduce_scatter: output must be contiguous");
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ring_reduce_scatter: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ring_reduce_scatter: rank_buffers_ptr must be int64");
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size,
                "ring_reduce_scatter: signal_pads_ptr must be 1D with size == world_size");
    TORCH_CHECK(signal_pads_ptr.scalar_type() == at::kLong, "ring_reduce_scatter: signal_pads_ptr must be int64");
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_reduce_scatter: rank must be in [0, world_size)");
    TORCH_CHECK(input.scalar_type() == output.scalar_type() && input.scalar_type() == acc.scalar_type(),
                "ring_reduce_scatter: input/acc/output must have same dtype");
    TORCH_CHECK(iteration > 0, "ring_reduce_scatter: iteration must be > 0");

    const int64_t chunk = output.numel();
    TORCH_CHECK(input.numel() == chunk * world_size, "ring_reduce_scatter: input.numel() must equal output.numel() * world_size");
    TORCH_CHECK(acc.numel() == input.numel(), "ring_reduce_scatter: acc.numel() must equal input.numel()");

    c10::Device device(c10::DeviceType::XPU, output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    if (chunk == 0) {
        return output;
    }
    if (world_size == 1) {
        output.copy_(input.narrow(0, 0, chunk));
        return output;
    }

    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    const int32_t left = (r - 1 + ws) % ws;
    const int32_t right = (r + 1) % ws;
    const int32_t cache_policy = deep_symm::moe_tp::kMoeTpCachePolicyWb;
    const uint32_t tag = static_cast<uint32_t>(iteration);

    constexpr int64_t threads = 256;
    int32_t num_wg = 1;
    int64_t elems_per_wg = chunk;

    AT_DISPATCH_RS_DTYPES(output.scalar_type(), "ring_reduce_scatter", [&]() {
        // Match ring_allgather / allgather+permute: keep vec_t at 16 bytes so
        // every supported dtype (fp16/bf16/fp32) reaches the ring_vec_store LSC
        // fast path instead of falling back to the scalar store.
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        compute_launch(chunk,
                       threads,
                       VEC_SIZE,
                       256 / sizeof(scalar_t),
                       deep_symm::moe_tp::ring_reduce_scatter_max_wg_runtime(),
                       num_wg,
                       elems_per_wg);
        auto kfn = RingReduceScatterSingleKernel<scalar_t, VEC_SIZE>{input.data_ptr<scalar_t>(),
                                                                     rank_buffers_ptr.data_ptr<int64_t>(),
                                                                     signal_pads_ptr.data_ptr<int64_t>(),
                                                                     acc.data_ptr<scalar_t>(),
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

at::Tensor ring_reduce_scatter_pull(const at::Tensor& input,
                                    const at::Tensor& rank_buffers_ptr,
                                    const at::Tensor& signal_pads_ptr,
                                    at::Tensor acc,
                                    at::Tensor output,
                                    int64_t rank,
                                    int64_t world_size,
                                    int64_t iteration) {
    TORCH_CHECK(input.dim() == 1 && input.is_contiguous(), "ring_reduce_scatter_pull: input must be contiguous 1D");
    TORCH_CHECK(acc.dim() == 1 && acc.is_contiguous(), "ring_reduce_scatter_pull: acc must be contiguous 1D");
    TORCH_CHECK(output.dim() == 1 && output.is_contiguous(), "ring_reduce_scatter_pull: output must be contiguous 1D");
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size && rank_buffers_ptr.scalar_type() == at::kLong,
                "ring_reduce_scatter_pull: rank_buffers_ptr must be int64[world_size]");
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size && signal_pads_ptr.scalar_type() == at::kLong,
                "ring_reduce_scatter_pull: signal_pads_ptr must be int64[world_size]");
    TORCH_CHECK(rank >= 0 && rank < world_size && iteration > 0, "ring_reduce_scatter_pull: invalid rank or iteration");
    TORCH_CHECK(input.scalar_type() == acc.scalar_type() && input.scalar_type() == output.scalar_type(),
                "ring_reduce_scatter_pull: dtype mismatch");
    const int64_t chunk = output.numel();
    TORCH_CHECK(input.numel() == chunk * world_size && acc.numel() == input.numel(), "ring_reduce_scatter_pull: invalid sizes");
    if (chunk == 0)
        return output;
    if (world_size == 1) {
        output.copy_(input);
        return output;
    }

    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, output.device().index()));
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    constexpr int64_t threads = 256;
    int32_t num_wg = 1;
    int64_t elems_per_wg = chunk;
    AT_DISPATCH_RS_DTYPES(output.scalar_type(), "ring_reduce_scatter_pull", [&]() {
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        compute_launch(chunk,
                       threads,
                       VEC_SIZE,
                       256 / sizeof(scalar_t),
                       deep_symm::moe_tp::ring_reduce_scatter_pull_max_wg_runtime(),
                       num_wg,
                       elems_per_wg);
        auto kfn = RingReduceScatterPullSingleKernel<scalar_t, VEC_SIZE>{input.data_ptr<scalar_t>(),
                                                                         rank_buffers_ptr.data_ptr<int64_t>(),
                                                                         signal_pads_ptr.data_ptr<int64_t>(),
                                                                         acc.data_ptr<scalar_t>(),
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

at::Tensor ring_reduce_scatter(const at::Tensor& input,
                               const at::Tensor& rank_buffers_ptr,
                               const at::Tensor& signal_pads_ptr,
                               at::Tensor acc,
                               at::Tensor output,
                               int64_t rank,
                               int64_t world_size,
                               int64_t iteration,
                               const std::string& algorithm) {
    TORCH_CHECK(
        algorithm == "push" || algorithm == "pull", "ring_reduce_scatter: algorithm must be 'push' or 'pull', got '", algorithm, "'");
    if (algorithm == "pull") {
        return ring_reduce_scatter_pull(input, rank_buffers_ptr, signal_pads_ptr, acc, output, rank, world_size, iteration);
    }
    return ring_reduce_scatter_push(input, rank_buffers_ptr, signal_pads_ptr, acc, output, rank, world_size, iteration);
}

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "ring_reduce_scatter(Tensor input, Tensor rank_buffers_ptr, "
        "Tensor signal_pads_ptr, Tensor(a!) acc, Tensor(a!) output, int rank, "
        "int world_size, int iteration, str algorithm='push') -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("ring_reduce_scatter", ring_reduce_scatter);
}
