#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

#include "ring_config.hpp"
#include "ring_signal.hpp"

// ===========================================================================
// Fused MoE unpermute + ring reduce-scatter  --  SINGLE-KERNEL, PUSH based.
//
// This fuses two stages of a TP MoE combine:
//   1. A local MoE unpermute that, for every global token, gathers from
//      expert_output using absolute scatter_idx and forms the weighted
//      partial:  contrib[token, h] = sum_k topk_weights[token, k]
//                    * expert_output[scatter_idx[token, k], h]
//   2. A pipelined ring reduce-scatter that SUMS those per-rank partials so
//      that rank b ends up with the fully combined tokens of block b.
//
// Unlike a precomputed `input` tensor, the partial for each block is produced
// ON THE FLY by the unpermute right where the ring needs it.  The unpermute
// reads only LOCAL expert_output, so while one work-group spins waiting for
// the incoming remote partial, other resident work-groups run their unpermute
// compute (work-group level TLP) -- the local compute is hidden behind the
// cross-rank wait.
//
// Topology (push): right = (rank + 1) % ws; the running partial for final
// block b travels b+1 -> ... -> b, gaining one rank's contribution per hop.
// From rank r's view, at step t it handles block b_t = (rank-1-t+ws)%ws:
//   - Phase 0 (t=0): push our own unpermuted contrib for b0=(rank-1+ws)%ws
//     into the right peer's acc[b0]; signal right (slot 0).
//   - Step t (1..ws-2): wait phase t-1 (left pushed the partial for b_t into
//     our acc[b_t]); push unpermute(b_t) + acc[b_t] into right.acc[b_t];
//     signal right (slot t).
//   - Step ws-1: b_t == rank is final; write unpermute(rank) + acc[rank] into
//     `output` (no push).
//
// chunk = num_tokens_per_rank * hidden; TOKEN-aligned work-group slices.
// Signal-pad slot(phase, wg) = phase * num_wg + wg; `iteration` is a strictly
// increasing tag (pads zeroed once + barriered by the Python wrapper).
// ===========================================================================

#ifndef AT_DISPATCH_FLOAT_AND_BFLOAT16
#define AT_DISPATCH_FLOAT_AND_BFLOAT16(scalar_type, name, ...) \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__))
#endif

// The bandwidth-critical 16-byte store here writes the reduced partial directly
// into the RIGHT peer's acc buffer, which that peer then remote-reads (after a
// system-scope acquire fence) on the next ring step. An Intel GPU LSC store with
// L1WB_L3WB (writeback) cache control leaves the data in the writeback cache; the
// cache control. The push store always uses the WB cache policy. The pull kernel's mirror-image
// bandwidth-critical op is a 16-byte LOAD straight from the LEFT peer's acc
// buffer (see ring_vec_load_remote below); both directions share the same
// opt-out flag: RING_NO_LSC_STORE.
#if !defined(RING_LSC_STORE) && !defined(RING_NO_LSC_STORE)
#define RING_LSC_STORE 1
#endif

#if defined(RING_LSC_STORE) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
typedef uint32_t ring_lsc_u4 __attribute__((ext_vector_type(4)));
enum RingLscStcc { RING_LSC_STCC_L1ST_L3WB = 6, RING_LSC_STCC_L1WB_L3WB = 7 };
enum RingLscLdcc { RING_LSC_LDCC_L1C_L3C = 4 };
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) ring_lsc_u4* base,
                                                                  int off,
                                                                  ring_lsc_u4 val,
                                                                  enum RingLscStcc cc);
SYCL_EXTERNAL extern "C" ring_lsc_u4 __builtin_IB_lsc_load_global_uint4(const __attribute__((opencl_global)) ring_lsc_u4* base,
                                                                        int off,
                                                                        enum RingLscLdcc cc);
#endif

namespace {

// 16-byte vector store with optional LSC cache control (see RING_LSC_STORE).
template <typename vec_t>
inline void ring_vec_store(vec_t* dst, vec_t vd, int32_t cache_policy) {
#if defined(RING_LSC_STORE) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if constexpr (sizeof(vec_t) == 16) {
        ring_lsc_u4 v = *reinterpret_cast<ring_lsc_u4*>(&vd);
        if (cache_policy == RING_LSC_STCC_L1ST_L3WB) {
            __builtin_IB_lsc_store_global_uint4((__attribute__((opencl_global)) ring_lsc_u4*)(dst), 0, v, RING_LSC_STCC_L1ST_L3WB);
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

// 16-byte vector load with optional LSC cache control -- the pull kernel's
// counterpart to ring_vec_store, used to gather the incoming partial straight
// out of the LEFT peer's remote acc buffer (mirrors ring_vec_load_remote in
// RingAllgatherPermute.cpp). L1C_L3C keeps the line cached for reuse by
// neighboring work-items in the same gather instead of bypassing the cache
// outright, which is the right tradeoff for a read (unlike the writeback
// store above, this data IS read again shortly by every lane in the subgroup).
template <typename vec_t>
inline vec_t ring_vec_load_remote(const vec_t* src) {
#if defined(RING_LSC_STORE) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if constexpr (sizeof(vec_t) == 16) {
        const ring_lsc_u4 v =
            __builtin_IB_lsc_load_global_uint4((const __attribute__((opencl_global)) ring_lsc_u4*)(src), 0, RING_LSC_LDCC_L1C_L3C);
        return *reinterpret_cast<const vec_t*>(&v);
    } else {
        return *src;
    }
#else
    return *src;
#endif
}

// Fixed-size bound for the per-token top-k routing table kept resident in
// registers across unpermute_token's vector loop (see unpermute_token below).
// Mirrors MoeGatherRuntimeTopk's kMaxRuntimeTopk in MoeGatherKernel.hpp
// (16 comfortably covers production topk values, e.g. DeepEP low-latency
// topk=9); enforced at the host wrapper with a TORCH_CHECK.
constexpr int32_t kMaxUnpermuteTopk = 16;

template <typename scalar_t, int VEC_SIZE, int TOPK>
struct RingReduceScatterUnpermuteSingleKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    // TOPK > 0 is an exact compile-time top-k count (dispatched from the host for
    // the common production values, e.g. 8); every one of its TOPK iterations
    // below does real work since the shape itself guarantees TOPK valid slots
    // (a slot's scatter_idx can still be -1 and is skipped, but there is no
    // padding). TOPK == 0 is the generic fallback for any other runtime topk,
    // using a fixed kMaxUnpermuteTopk-sized array padded with -1 sentinels past
    // the real `topk` (mirrors MoeGatherRuntimeTopk in MoeGatherKernel.hpp).
    static constexpr int kRoutingSlots = (TOPK > 0) ? TOPK : kMaxUnpermuteTopk;

    const scalar_t* expert_output_ptr;  // [num_tokens*topk, hidden] (local, all experts)
    const int64_t* rank_buffers_ptr;    // symm acc buffers, one per rank
    const int64_t* signal_pads_ptr;     // signal pads, one per rank
    scalar_t* acc_ptr;                  // == rank_buffers_ptr[rank]
    scalar_t* output_ptr;               // [num_tokens_per_rank, hidden] (local)
    const int32_t* scatter_idx_ptr;     // [world_size * tokens, topk] (absolute)
    const float* topk_weights_ptr;      // [world_size * tokens, topk]
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_wg;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_wg;
    int32_t cache_policy;
    uint32_t tag;

    // Unpermute one token: form the weighted sum of expert outputs for all topk
    // slots using absolute scatter_idx, optionally add the incoming partial
    // `acc_row`, and store into `dst_row`.
    inline void unpermute_token(int64_t gt,
                                const scalar_t* acc_row,  // nullptr for phase 0 (no incoming partial)
                                scalar_t* dst_row,
                                int32_t lid,
                                int32_t lsize) const {
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const int64_t topk_base = gt * topk;
        // Load this token's top-k routing table ONCE into registers (mirrors
        // moe_gather_detail::MoeGather{,RuntimeTopk} in MoeGatherKernel.hpp, the
        // approach local_unpermute_copy_ uses) instead of re-reading
        // scatter_idx/topk_weights from global memory on every vh iteration below;
        // for wide hidden rows (hidden_vecs > lsize) a thread visits multiple vh,
        // so this removes a real redundant global read, not just a theoretical one.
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
                // Single coalesced VEC_SIZE-wide load (h_start is VEC_SIZE-aligned and
                // hidden % VEC_SIZE == 0, so `src` is naturally aligned). This replaces
                // VEC_SIZE scalar loads with one wide load per source row -- the gather
                // is the HBM-bandwidth-critical path, so wide loads roughly double its
                // achieved bandwidth vs per-element reads.
                const vec_t sv = *reinterpret_cast<const vec_t*>(src);
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i) {
                    const vec_elem_t bits = sv[i];
                    acc[i] = sycl::fma(weights[k], static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits)), acc[i]);
                }
            }
            // Single coalesced VEC_SIZE-wide store; when dst_row is the remote peer's
            // acc this is one PCIe block transaction instead of VEC_SIZE per-element
            // writes (the bandwidth-critical path).
            vec_t vd;
#pragma unroll
            for (int i = 0; i < VEC_SIZE; ++i) {
                const scalar_t s = static_cast<scalar_t>(acc[i]);
                vd[i] = *reinterpret_cast<const vec_elem_t*>(&s);
            }
            ring_vec_store(reinterpret_cast<vec_t*>(dst_row + h_start), vd, cache_policy);
        }
        // Tail for hidden not divisible by VEC_SIZE.
        for (int64_t h = hidden_vecs * VEC_SIZE + lid; h < hidden; h += lsize) {
            float a = (acc_row != nullptr) ? static_cast<float>(acc_row[h]) : 0.0f;
#pragma unroll
            for (int32_t k = 0; k < kRoutingSlots; ++k) {
                if (rows[k] < 0)
                    continue;
                a = sycl::fma(weights[k], static_cast<float>(expert_output_ptr[static_cast<int64_t>(rows[k]) * hidden + h]), a);
            }
            dst_row[h] = static_cast<scalar_t>(a);
        }
    }

    // Unpermute (+ optional add of acc) for every token in this WG's slice of
    // block `block`, writing into `dst` (the right peer's acc, or our output).
    inline void wg_unpermute_block(int32_t block,
                                   const scalar_t* acc_base,  // nullptr for phase 0
                                   scalar_t* dst_base,
                                   int64_t token_base,
                                   int64_t token_cnt,
                                   int32_t lid,
                                   int32_t lsize) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
            const int64_t row_off = (static_cast<int64_t>(block) * num_tokens_per_rank + local_t) * hidden;
            const scalar_t* acc_row = (acc_base != nullptr) ? acc_base + row_off : nullptr;
            scalar_t* dst_row = dst_base + row_off;
            unpermute_token(gt, acc_row, dst_row, lid, lsize);
        }
    }

    // Final block writes into the compact `output` ([tokens, hidden]); the row
    // offset there is local-token relative (no block dimension).
    inline void wg_unpermute_final(
        int32_t block, const scalar_t* acc_base, int64_t token_base, int64_t token_cnt, int32_t lid, int32_t lsize) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
            const int64_t acc_off = (static_cast<int64_t>(block) * num_tokens_per_rank + local_t) * hidden;
            const scalar_t* acc_row = acc_base + acc_off;
            scalar_t* dst_row = output_ptr + local_t * hidden;
            unpermute_token(gt, acc_row, dst_row, lid, lsize);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));

        const int64_t token_base = static_cast<int64_t>(wg) * tokens_per_wg;
        int64_t token_cnt = num_tokens_per_rank - token_base;
        if (token_cnt > tokens_per_wg)
            token_cnt = tokens_per_wg;
        if (token_cnt < 0)
            token_cnt = 0;

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        scalar_t* right_acc = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);

        // Phase 0: seed the partial for block b0 with our own contribution.
        {
            const int32_t b0 = (rank - 1 + world_size) % world_size;
            wg_unpermute_block(b0, nullptr, right_acc, token_base, token_cnt, lid, lsize);
            // The uncached stores leave no dirty cachelines to evict. Each WI
            // orders its own writes before rendezvous; lid==0 publishes the
            // signal only after every writer has reached the barrier.
            flush_ugm_sys_release();
            item.barrier(sycl::access::fence_space::local_space);
            if (lid == 0) {
                store_signal_sys(right_pad + (0 * num_wg + wg), tag);
            }
        }

        // Steps 1..ws-1: fold our contribution into the incoming partial.
        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0) {
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            }
            item.barrier(sycl::access::fence_space::local_space);
            invalidate_ugm_sys_acquire();

            const int32_t b_t = (rank - 1 - t + 2 * world_size) % world_size;

            if (t < world_size - 1) {
                // right.acc[b_t] = unpermute(b_t) + acc[b_t].
                wg_unpermute_block(b_t, acc_ptr, right_acc, token_base, token_cnt, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0) {
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
                }
            } else {
                // Final: block `rank` (b_t == rank) is fully combined here.
                wg_unpermute_final(b_t, acc_ptr, token_base, token_cnt, lid, lsize);
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE, int TOPK>
struct RingReduceScatterUnpermutePullKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    // See RingReduceScatterUnpermuteSingleKernel::kRoutingSlots above.
    static constexpr int kRoutingSlots = (TOPK > 0) ? TOPK : kMaxUnpermuteTopk;

    const scalar_t* expert_output_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* acc_ptr;
    scalar_t* output_ptr;
    const int32_t* scatter_idx_ptr;
    const float* topk_weights_ptr;
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_wg;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t left;
    int32_t right;
    int32_t num_wg;
    uint32_t tag;

    inline void unpermute_token(int64_t gt, const scalar_t* incoming_row, scalar_t* dst_row, int32_t lid, int32_t lsize) const {
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const int64_t topk_base = gt * topk;
        // Load this token's top-k routing table ONCE into registers (mirrors
        // moe_gather_detail::MoeGather{,RuntimeTopk} in MoeGatherKernel.hpp, the
        // approach local_unpermute_copy_ uses) instead of re-reading
        // scatter_idx/topk_weights from global memory on every vh iteration below.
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
            float sum[VEC_SIZE];
            if (incoming_row != nullptr) {
                // incoming_row points into the LEFT peer's remote acc buffer (the
                // bandwidth-critical gather for the pull algorithm) -- use an LSC
                // load with an explicit cache-control hint instead of a plain
                // dereference, mirroring how the push kernel's ring_vec_store above
                // gives its remote WRITE an explicit cache policy. h_start is
                // VEC_SIZE-aligned and hidden % VEC_SIZE == 0 (the same guarantee the
                // push kernel's acc_row relies on for the identical row_off
                // computation), so this load is always naturally aligned and no
                // per-iteration alignment fallback is needed.
                const vec_t values = ring_vec_load_remote(reinterpret_cast<const vec_t*>(incoming_row + h_start));
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i) {
                    const vec_elem_t bits = values[i];
                    sum[i] = static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits));
                }
            } else {
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i)
                    sum[i] = 0.0f;
            }
#pragma unroll
            for (int32_t k = 0; k < kRoutingSlots; ++k) {
                if (rows[k] < 0)
                    continue;
                const vec_t src = *reinterpret_cast<const vec_t*>(expert_output_ptr + static_cast<int64_t>(rows[k]) * hidden + h_start);
#pragma unroll
                for (int i = 0; i < VEC_SIZE; ++i) {
                    const vec_elem_t bits = src[i];
                    sum[i] = sycl::fma(weights[k], static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits)), sum[i]);
                }
            }
            vec_t result;
#pragma unroll
            for (int i = 0; i < VEC_SIZE; ++i) {
                const scalar_t value = static_cast<scalar_t>(sum[i]);
                result[i] = *reinterpret_cast<const vec_elem_t*>(&value);
            }
            *reinterpret_cast<vec_t*>(dst_row + h_start) = result;
        }
        for (int64_t h = hidden_vecs * VEC_SIZE + lid; h < hidden; h += lsize) {
            float sum = incoming_row != nullptr ? static_cast<float>(incoming_row[h]) : 0.0f;
#pragma unroll
            for (int32_t k = 0; k < kRoutingSlots; ++k) {
                if (rows[k] < 0)
                    continue;
                sum = sycl::fma(weights[k], static_cast<float>(expert_output_ptr[static_cast<int64_t>(rows[k]) * hidden + h]), sum);
            }
            dst_row[h] = static_cast<scalar_t>(sum);
        }
    }

    inline void process_block(int32_t block,
                              const scalar_t* incoming,
                              scalar_t* dst,
                              bool compact,
                              int64_t token_base,
                              int64_t token_cnt,
                              int32_t lid,
                              int32_t lsize) const {
        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
            const int64_t full_off = gt * hidden;
            const scalar_t* incoming_row = incoming != nullptr ? incoming + full_off : nullptr;
            scalar_t* dst_row = dst + (compact ? local_t * hidden : full_off);
            unpermute_token(gt, incoming_row, dst_row, lid, lsize);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t token_base = static_cast<int64_t>(wg) * tokens_per_wg;
        int64_t token_cnt = num_tokens_per_rank - token_base;
        if (token_cnt > tokens_per_wg)
            token_cnt = tokens_per_wg;
        if (token_cnt < 0)
            token_cnt = 0;

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        const scalar_t* left_acc = reinterpret_cast<const scalar_t*>(rank_buffers_ptr[left]);

        const int32_t b0 = (rank - 1 + world_size) % world_size;
        if (world_size == 1) {
            process_block(rank, nullptr, output_ptr, true, token_base, token_cnt, lid, lsize);
            return;
        }
        process_block(b0, nullptr, acc_ptr, false, token_base, token_cnt, lid, lsize);
        flush_ugm_sys_release();
        item.barrier(sycl::access::fence_space::local_space);
        if (lid == 0)
            store_signal_sys(right_pad + wg, tag);

        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0)
                wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
            item.barrier(sycl::access::fence_space::local_space);
            invalidate_ugm_sys_acquire();
            const int32_t block = (rank - 1 - t + 2 * world_size) % world_size;
            if (t < world_size - 1) {
                process_block(block, left_acc, acc_ptr, false, token_base, token_cnt, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0)
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
            } else {
                process_block(block, left_acc, output_ptr, true, token_base, token_cnt, lid, lsize);
            }
        }
    }
};

// Occupancy-based launch geometry.  The kernel is memory-latency-bound on the
// scattered top-k gather, so we size the grid to ~2x oversubscribe the machine's
// resident-subgroup capacity (eu_count) for latency hiding, then snap
// tokens_per_wg to a power of two so the token stream splits evenly across
// work-groups (uneven splits measurably regress due to tail load imbalance and
// per-wg signal skew).  num_wg is additionally clamped to the token count and to
// the signal-pad capacity.
// Decoupled compute / push ring (RING_REDUCE_SCATTER_UNPERMUTE_PUSH_TOTAL_STORE_SGS
// > 0). The PCIe P2P study (cri-pcie-p2p/result.md) shows one direction peaks at
// ~56 GB/s with ~43-44 SIMD16 sub-groups issuing 32-byte stores, and that more
// concurrent pushers (or pushing from the same WG that computes) lowers it. So
// the remote stores are issued by a fixed set of `total_sgs` pusher sub-groups
// while every other WG only computes:
//   groups [0, num_pwg)              : pusher WGs (total_sgs sub-groups overall)
//   groups [num_pwg, num_pwg+num_cwg): compute WGs, balanced token slices
// Compute WG c, ring phase t: wait for the left peer's slot (t-1)*num_cwg+c
// (t>=1), write unpermute(b_t)+acc[b_t] rows into a LOCAL staging buffer, then
// raise local flag (t, c). Pusher sub-groups copy fixed pieces of each staged
// (t, c) unit into the right peer's acc[b_t], flush, and the last finished piece
// publishes slot t*num_cwg+c, so the receiver-side protocol is unchanged.
// Pushers spin on compute WGs, so every WG must be co-resident (host caps the
// grid by hardware-thread capacity).
template <typename scalar_t, int VEC_SIZE>
struct RingReduceScatterUnpermuteDecoupledKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    using push_vec_t = sycl::vec<uint32_t, 8>;  // 32 B per lane, as in the P2P benchmark
    static constexpr int SG = 16;

    const scalar_t* expert_output_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* acc_ptr;
    scalar_t* output_ptr;
    const int32_t* scatter_idx_ptr;
    const float* topk_weights_ptr;
    scalar_t* staging_ptr;  // [(world_size-1) * chunk], local
    uint32_t* flags_ptr;    // [2 * units + 1]: staged flags, piece counters, piece ticket (zeroed per call)
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_cwg;
    int32_t num_blocks;  // pipeline blocks per phase (units); WG c computes blocks c, c + num_cwg, ...
    int32_t num_pwg;
    int32_t total_sgs;
    int32_t pieces_per_phase;
    uint32_t tag;
    int32_t interleave;  // 1: the total_sgs slots of a round grid-stride one contiguous region

    using flag_ref =
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;

    // Block owning token x under the balanced split tb(b) = b * N / num_blocks.
    int64_t owner_of(int64_t x) const { return ((x + 1) * num_blocks - 1) / num_tokens_per_rank; }

    // Each phase's staged chunk is cut into pieces_per_phase equal contiguous
    // pieces walked grid-stride by the total_sgs pusher SGs (as in the P2P
    // benchmark), so the push is balanced independently of num_cwg.  A unit
    // (phase, compute WG) is signalled to the right peer once every piece
    // overlapping it has landed.
    // Batch UNROLL loads per lane before the stores: the staging reads compete
    // with the compute WGs for HBM, so keep more of them in flight.  The
    // contiguous mode passes a compile-time stride, which matters for codegen.
    template <typename Stride>
    static void copy_strided(const push_vec_t* src, push_vec_t* dst, int64_t v, int64_t v1, Stride stride) {
        constexpr int UNROLL = 16;
        for (; v + (UNROLL - 1) * static_cast<int64_t>(stride) < v1; v += UNROLL * static_cast<int64_t>(stride)) {
            push_vec_t x[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                x[u] = src[v + u * static_cast<int64_t>(stride)];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                dst[v + u * static_cast<int64_t>(stride)] = x[u];
        }
        for (; v < v1; v += static_cast<int64_t>(stride))
            dst[v] = src[v];
    }

    void run_pusher(sycl::nd_item<1> item, int32_t pwg) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t sg = lid / SG;
        const int32_t lane = lid % SG;
        const int32_t active = total_sgs / num_pwg + (pwg < total_sgs % num_pwg ? 1 : 0);
        if (sg >= active)
            return;                            // no WG barriers on the pusher path, idle sub-groups just exit
        const int32_t g = sg * num_pwg + pwg;  // unique in [0, total_sgs)

        const int64_t chunk = num_tokens_per_rank * hidden;
        const int64_t row_vecs = hidden * static_cast<int64_t>(sizeof(scalar_t)) / 32;
        const int64_t nv = num_tokens_per_rank * row_vecs;
        const int64_t P = pieces_per_phase;
        const int64_t units = static_cast<int64_t>(world_size - 1) * num_blocks;
        const int64_t total_pieces = static_cast<int64_t>(world_size - 1) * P;
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        scalar_t* right_acc = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);
        // Number of pieces overlapping vec range (contiguous) or round (interleave).
        const int64_t per_round = interleave ? total_sgs : 1;
        const int64_t span_units = interleave ? P / total_sgs : P;
        auto piece_of = [&](int64_t v) { return ((v + 1) * span_units - 1) / nv; };

        // Pieces are handed out in order from a shared ticket: PCIe does not
        // serve the pusher SGs fairly, so static round-robin leaves every phase
        // waiting on its slowest SG.
        uint32_t* ticket = flags_ptr + 2 * units;
        auto sgrp = item.get_sub_group();
        for (;;) {
            int64_t p = 0;
            if (lane == 0)
                p = flag_ref(*ticket).fetch_add(1u, sycl::memory_order::relaxed);
            p = sycl::group_broadcast(sgrp, p, 0);
            if (p >= total_pieces)
                break;
            const int32_t t = static_cast<int32_t>(p / P);
            const int64_t s = p - static_cast<int64_t>(t) * P;
            // Contiguous mode: piece s is the range [v0, v1) walked by one SG.
            // Interleave mode: piece s is slot k of round s / total_sgs; the
            // round's region [v0, v1) is grid-strided by its total_sgs slots, so
            // concurrently active SGs write adjacent addresses (as in the P2P
            // benchmark).
            int64_t v0, v1, vstart, vstride;
            if (interleave) {
                const int64_t rounds = P / total_sgs;
                const int64_t round = s / total_sgs;
                v0 = round * nv / rounds;
                v1 = (round + 1) * nv / rounds;
                vstart = v0 + (s - round * total_sgs) * SG + lane;
                vstride = static_cast<int64_t>(total_sgs) * SG;
            } else {
                v0 = s * nv / P;
                v1 = (s + 1) * nv / P;
                vstart = v0 + lane;
                vstride = SG;
            }
            if (v0 >= v1)
                continue;
            const int64_t c0 = owner_of(v0 / row_vecs);
            const int64_t c1 = owner_of((v1 - 1) / row_vecs);
            const int64_t ubase = static_cast<int64_t>(t) * num_blocks;

            // Relaxed polling (an acquire per poll invalidates L1 every spin and
            // slows the co-resident compute WGs); one acquire fence afterwards.
            for (int64_t c = c0 + lane; c <= c1; c += SG) {
                flag_ref staged(flags_ptr[ubase + c]);
                while (staged.load(sycl::memory_order::relaxed) == 0) {
                }
            }
            sycl::group_barrier(item.get_sub_group());
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

            const int32_t b_t = (rank - 1 - t + 2 * world_size) % world_size;
            const push_vec_t* src = reinterpret_cast<const push_vec_t*>(staging_ptr + t * chunk);
            push_vec_t* dst = reinterpret_cast<push_vec_t*>(right_acc + static_cast<int64_t>(b_t) * num_tokens_per_rank * hidden);
            if (interleave)
                copy_strided(src, dst, vstart, v1, vstride);
            else
                copy_strided(src, dst, vstart, v1, std::integral_constant<int64_t, SG>{});
            flush_ugm_sys_release();
            sycl::group_barrier(item.get_sub_group());
            for (int64_t c = c0 + lane; c <= c1; c += SG) {
                const int64_t tb = c * num_tokens_per_rank / num_blocks;
                const int64_t te = (c + 1) * num_tokens_per_rank / num_blocks;
                const uint32_t expected = static_cast<uint32_t>((piece_of(te * row_vecs - 1) - piece_of(tb * row_vecs) + 1) * per_round);
                const uint32_t prev = flag_ref(flags_ptr[units + ubase + c]).fetch_add(1u, sycl::memory_order::relaxed);
                if (prev == expected - 1)
                    store_signal_sys<SG>(right_pad + ubase + c, tag);
            }
        }
    }

    void run_compute(sycl::nd_item<1> item, int32_t c) const {
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t chunk = num_tokens_per_rank * hidden;
        const int64_t hv = hidden / VEC_SIZE;
        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);

        for (int32_t t = 0; t < world_size; ++t) {
            const int32_t b_t = (rank - 1 - t + 2 * world_size) % world_size;
            const bool final_phase = t == world_size - 1;
            for (int32_t blk = c; blk < num_blocks; blk += num_cwg) {
                const int64_t tb = static_cast<int64_t>(blk) * num_tokens_per_rank / num_blocks;
                const int64_t te = static_cast<int64_t>(blk + 1) * num_tokens_per_rank / num_blocks;
                const int64_t cnt = te - tb;
                if (t > 0) {
                    if (lid == 0)
                        wait_eq_sys_relaxed<SG>(my_pad + (t - 1) * num_blocks + blk, tag);
                    item.barrier(sycl::access::fence_space::local_space);
                    invalidate_ugm_sys_acquire();
                }
                const int64_t row0 = static_cast<int64_t>(b_t) * num_tokens_per_rank + tb;
                const scalar_t* acc_base = t > 0 ? acc_ptr + row0 * hidden : nullptr;
                scalar_t* dst_base = final_phase ? output_ptr + tb * hidden : staging_ptr + t * chunk + tb * hidden;
                for (int64_t idx = lid; idx < cnt * hv; idx += lsize) {
                    const int64_t lt = idx / hv;
                    const int64_t h_start = (idx - lt * hv) * VEC_SIZE;
                    float acc[VEC_SIZE];
                    if (acc_base != nullptr) {
                        const vec_t av = *reinterpret_cast<const vec_t*>(acc_base + lt * hidden + h_start);
#pragma unroll
                        for (int i = 0; i < VEC_SIZE; ++i) {
                            const vec_elem_t bits = av[i];
                            acc[i] = static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < VEC_SIZE; ++i)
                            acc[i] = 0.0f;
                    }
                    // Issue the topk gathers in batches of 4 before accumulating
                    // so each WI keeps several loads in flight.
                    const int64_t topk_base = (row0 + lt) * topk;
                    for (int32_t k0 = 0; k0 < topk; k0 += 4) {
                        vec_t sv[4];
                        float w[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int32_t k = k0 + j;
                            const int32_t src_row = k < topk ? scatter_idx_ptr[topk_base + k] : -1;
                            w[j] = src_row >= 0 ? topk_weights_ptr[topk_base + k] : 0.0f;
                            if (src_row >= 0)
                                sv[j] =
                                    *reinterpret_cast<const vec_t*>(expert_output_ptr + static_cast<int64_t>(src_row) * hidden + h_start);
                            else
                                sv[j] = vec_t(0);
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
#pragma unroll
                            for (int i = 0; i < VEC_SIZE; ++i) {
                                const vec_elem_t bits = sv[j][i];
                                acc[i] += w[j] * static_cast<float>(*reinterpret_cast<const scalar_t*>(&bits));
                            }
                        }
                    }
                    vec_t vd;
#pragma unroll
                    for (int i = 0; i < VEC_SIZE; ++i) {
                        const scalar_t s = static_cast<scalar_t>(acc[i]);
                        vd[i] = *reinterpret_cast<const vec_elem_t*>(&s);
                    }
                    *reinterpret_cast<vec_t*>(dst_base + lt * hidden + h_start) = vd;
                }

                if (!final_phase) {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    item.barrier(sycl::access::fence_space::local_space);
                    if (lid == 0)
                        flag_ref(flags_ptr[static_cast<int64_t>(t) * num_blocks + blk]).store(1u, sycl::memory_order::release);
                }
            }
        }
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t group = static_cast<int32_t>(item.get_group(0));
        if (group < num_pwg)
            run_pusher(item, group);
        else
            run_compute(item, group - num_pwg);
    }
};

inline int64_t next_pow2(int64_t x) {
    int64_t p = 1;
    while (p < x)
        p <<= 1;
    return p;
}

inline void compute_launch_tokens(int64_t num_tokens,
                                  int64_t /*hidden*/,
                                  int64_t /*threads*/,
                                  int /*VEC_SIZE*/,
                                  int32_t world_size,
                                  int64_t eu_count,
                                  int64_t num_wg_hint,
                                  int32_t& num_wg,
                                  int64_t& tokens_per_wg,
                                  bool pull) {
    const int64_t cap = pull ? deep_symm::moe_tp::ring_reduce_scatter_unpermute_pull_max_wg_runtime()
                             : deep_symm::moe_tp::ring_reduce_scatter_unpermute_max_wg_runtime();
    // Autotuner override: a positive hint pins the work-group count (still snapped
    // to an even power-of-two token split and clamped to the pad/token limits).
    int64_t num_wg_target;
    if (num_wg_hint > 0) {
        num_wg_target = num_wg_hint;
    } else {
        // 2x oversubscription of the EU array is the latency-hiding sweet spot for
        // the scattered gather; beyond it per-wg signal overhead dominates.
        num_wg_target = 2 * (eu_count > 0 ? eu_count : 64);
    }
    if (num_wg_target > cap)
        num_wg_target = cap;
    if (num_wg_target < 1)
        num_wg_target = 1;

    // Even (power-of-two) tokens per work-group avoids the load-imbalance spikes
    // seen with odd splits (e.g. 11 or 13 tokens/wg).
    int64_t tpw = next_pow2((num_tokens + num_wg_target - 1) / num_wg_target);
    if (tpw < 1)
        tpw = 1;

    int64_t nwg = (num_tokens + tpw - 1) / tpw;
    if (nwg < 1)
        nwg = 1;
    if (nwg > cap) {
        nwg = cap;
        tpw = (num_tokens + nwg - 1) / nwg;
        nwg = (num_tokens + tpw - 1) / tpw;
    }
    num_wg = static_cast<int32_t>(nwg);
    tokens_per_wg = tpw;
}

// Dispatch over a small set of exact compile-time topk values (mirrors
// MoeGatherKernel.hpp's MoeGatherLauncher, which exact-templates MoeGather on
// the common production topk values -- 1/2/3/4/6/7/8/10 -- and only falls back
// to its generic padded-16 MoeGatherRuntimeTopk for anything else). An exact
// TOPK match means unpermute_token's gather loop does zero padding iterations;
// `kTopk = 0` selects the generic fallback (padded to kMaxUnpermuteTopk, see
// RingReduceScatterUnpermuteSingleKernel/PullKernel::kRoutingSlots above) for
// any topk not in this set, which still works (just without the exact-count
// register savings). topk == 8 is this repo's default/most-tested value
// (SYMM_TOPK), so it is always included.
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

template <int VEC_SIZE>
void launch_decoupled_push(sycl::queue& queue,
                           const at::Tensor& expert_output,
                           const at::Tensor& rank_buffers_ptr,
                           const at::Tensor& signal_pads_ptr,
                           at::Tensor& acc,
                           at::Tensor& output,
                           const at::Tensor& scatter_idx,
                           const at::Tensor& topk_weights,
                           int32_t r,
                           int32_t ws,
                           int32_t right,
                           uint32_t tag) {
    constexpr int SG = 16;
    const int64_t num_tokens_per_rank = output.size(0);
    const int64_t hidden = output.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;
    const int64_t elem = static_cast<int64_t>(output.element_size());
    const int32_t total_sgs = deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_total_store_sgs_runtime(ws);
    // Signal slots actually allocated by the caller (see make_ring_resources).
    const int64_t pad_slots = deep_symm::moe_tp::read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_PAD_SLOTS",
                                                                         deep_symm::moe_tp::kRingSignalPadSlotsPerRank);

    const int64_t max_wg_size = static_cast<int64_t>(queue.get_device().get_info<sycl::info::device::max_work_group_size>()) / SG * SG;
    TORCH_CHECK(max_wg_size >= SG, "decoupled push: device must support a work-group of at least ", SG, " work-items");
    int64_t wg_size = deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_wg_size_runtime();
    if (wg_size <= 0)
        wg_size = max_wg_size;
    wg_size = std::min<int64_t>(max_wg_size, std::max<int64_t>(SG, (wg_size + SG - 1) / SG * SG));
    const int64_t sgs_per_wg = wg_size / SG;

    int64_t num_pwg = deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_store_wgs_runtime();
    num_pwg = std::max<int64_t>(num_pwg, (total_sgs + sgs_per_wg - 1) / sgs_per_wg);
    num_pwg = std::min<int64_t>(num_pwg, total_sgs);

    // Co-residency cap: pushers spin on compute WGs, so the whole grid must fit.
    auto dev = queue.get_device();
    int64_t resident = 0;
    try {
        const int64_t eus = dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>();
        const int64_t eu_per_ss = dev.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
        const int64_t tpe = dev.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>();
        if (eus > 0 && eu_per_ss > 0 && tpe > 0)
            resident = (eus / eu_per_ss) * ((eu_per_ss * tpe) / sgs_per_wg);
    } catch (...) {
    }
    if (resident <= 0)
        resident = static_cast<int64_t>(dev.get_info<sycl::info::device::max_compute_units>()) / sgs_per_wg;
    if (const int64_t override_cap = deep_symm::moe_tp::read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_RESIDENT_WGS", 0))
        resident = override_cap;
    TORCH_CHECK(resident > num_pwg, "decoupled push: grid of ", num_pwg, " pusher WGs does not fit (resident=", resident, ")");

    const int64_t wg_env = deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_num_wg_runtime();
    int64_t num_cwg = wg_env > 0 ? wg_env : resident - num_pwg;
    num_cwg = std::min<int64_t>(num_cwg, resident - num_pwg);
    num_cwg = std::min<int64_t>(num_cwg, num_tokens_per_rank);
    num_cwg = std::min<int64_t>(num_cwg, pad_slots / (ws - 1));
    num_cwg = std::max<int64_t>(num_cwg, 1);

    // Pipeline blocks per phase: blocks are computed and pushed in order so the
    // ring overlaps compute and push across phases and ranks.
    // Pieces per phase: a multiple of total_sgs so every pusher SG gets the same share.
    const int64_t piece_bytes = deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_piece_bytes_runtime();
    const int64_t rounds = std::max<int64_t>(1, (chunk * elem + total_sgs * piece_bytes - 1) / (total_sgs * piece_bytes));
    const int64_t pieces = rounds * total_sgs;
    int64_t num_blocks = deep_symm::moe_tp::read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_BLOCKS", 0);
    if (num_blocks <= 0)
        num_blocks = deep_symm::moe_tp::kRingSignalPadSlotsPerRank;
    num_blocks = std::min<int64_t>(num_blocks, num_tokens_per_rank);
    num_blocks = std::min<int64_t>(num_blocks, pad_slots / (ws - 1));
    num_blocks = std::max<int64_t>(num_blocks, 1);
    num_cwg = std::min<int64_t>(num_cwg, num_blocks);
    const int64_t units = static_cast<int64_t>(ws - 1) * num_blocks;

    at::Tensor staging = at::empty({static_cast<int64_t>(ws - 1) * chunk}, output.options());
    at::Tensor flags = at::zeros({2 * units + 1}, output.options().dtype(at::kInt));

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        fprintf(stderr,
                "[ring_reduce_scatter_unpermute_push decoupled] total_push_sgs=%d pusher_wgs=%lld compute_wgs=%lld "
                "blocks=%lld wg_size=%lld resident=%lld pieces_per_phase=%lld (~%lld B)\n",
                total_sgs,
                static_cast<long long>(num_pwg),
                static_cast<long long>(num_cwg),
                static_cast<long long>(num_blocks),
                static_cast<long long>(wg_size),
                static_cast<long long>(resident),
                static_cast<long long>(pieces),
                static_cast<long long>(chunk * elem / pieces));
    }

    AT_DISPATCH_FLOAT_AND_BFLOAT16(output.scalar_type(), "ring_reduce_scatter_unpermute_decoupled", [&]() {
        auto kfn = RingReduceScatterUnpermuteDecoupledKernel<scalar_t, VEC_SIZE>{
            expert_output.data_ptr<scalar_t>(),
            rank_buffers_ptr.data_ptr<int64_t>(),
            signal_pads_ptr.data_ptr<int64_t>(),
            acc.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            scatter_idx.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            staging.data_ptr<scalar_t>(),
            reinterpret_cast<uint32_t*>(flags.data_ptr<int32_t>()),
            hidden,
            num_tokens_per_rank,
            static_cast<int32_t>(scatter_idx.size(1)),
            r,
            ws,
            right,
            static_cast<int32_t>(num_cwg),
            static_cast<int32_t>(num_blocks),
            static_cast<int32_t>(num_pwg),
            total_sgs,
            static_cast<int32_t>(pieces),
            tag,
            static_cast<int32_t>(deep_symm::moe_tp::read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_INTERLEAVE", 0)),
        };
        sycl_kernel_submit(
            sycl::range<1>(static_cast<size_t>(num_pwg + num_cwg) * wg_size), sycl::range<1>(static_cast<size_t>(wg_size)), queue, kfn);
    });
}

}  // namespace

// `acc` is rank's symmetric-memory buffer and must equal
// rank_buffers_ptr[rank]; peers push into it directly.  `expert_output` and
// `output` are local (non-symmetric) tensors this rank owns.
at::Tensor ring_reduce_scatter_unpermute_push(const at::Tensor& expert_output,
                                              const at::Tensor& rank_buffers_ptr,
                                              const at::Tensor& signal_pads_ptr,
                                              at::Tensor acc,
                                              at::Tensor output,
                                              const at::Tensor& scatter_idx,
                                              const at::Tensor& topk_weights,
                                              int64_t rank,
                                              int64_t world_size,
                                              int64_t iteration,
                                              int64_t num_wg_hint) {
    TORCH_CHECK(expert_output.dim() == 2, "ring_reduce_scatter_unpermute: expert_output must be 2D [rows, hidden]");
    TORCH_CHECK(expert_output.is_contiguous(), "ring_reduce_scatter_unpermute: expert_output must be contiguous");
    TORCH_CHECK(acc.dim() == 1, "ring_reduce_scatter_unpermute: acc must be 1D");
    TORCH_CHECK(acc.is_contiguous(), "ring_reduce_scatter_unpermute: acc must be contiguous");
    TORCH_CHECK(output.dim() == 2, "ring_reduce_scatter_unpermute: output must be 2D [tokens, hidden]");
    TORCH_CHECK(output.is_contiguous(), "ring_reduce_scatter_unpermute: output must be contiguous");
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size,
                "ring_reduce_scatter_unpermute: rank_buffers_ptr must be 1D with size == world_size");
    TORCH_CHECK(rank_buffers_ptr.scalar_type() == at::kLong, "ring_reduce_scatter_unpermute: rank_buffers_ptr must be int64");
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size,
                "ring_reduce_scatter_unpermute: signal_pads_ptr must be 1D with size == world_size");
    TORCH_CHECK(signal_pads_ptr.scalar_type() == at::kLong, "ring_reduce_scatter_unpermute: signal_pads_ptr must be int64");
    TORCH_CHECK(scatter_idx.dim() == 2, "ring_reduce_scatter_unpermute: scatter_idx must be 2D [num_tokens, topk]");
    TORCH_CHECK(scatter_idx.scalar_type() == at::kInt, "ring_reduce_scatter_unpermute: scatter_idx must be int32");
    TORCH_CHECK(scatter_idx.is_contiguous());
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.sizes() == scatter_idx.sizes(),
                "ring_reduce_scatter_unpermute: topk_weights must match scatter_idx shape");
    TORCH_CHECK(topk_weights.scalar_type() == at::kFloat, "ring_reduce_scatter_unpermute: topk_weights must be float32");
    TORCH_CHECK(topk_weights.is_contiguous());
    TORCH_CHECK(rank >= 0 && rank < world_size, "ring_reduce_scatter_unpermute: rank out of range");
    TORCH_CHECK(expert_output.scalar_type() == output.scalar_type() && expert_output.scalar_type() == acc.scalar_type(),
                "ring_reduce_scatter_unpermute: expert_output/acc/output must have same dtype");
    TORCH_CHECK(iteration > 0, "ring_reduce_scatter_unpermute: iteration must be > 0");

    const int64_t num_tokens_per_rank = output.size(0);
    const int64_t hidden = output.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;

    TORCH_CHECK(expert_output.size(1) == hidden, "ring_reduce_scatter_unpermute: expert_output hidden must match output");
    TORCH_CHECK(acc.numel() == chunk * world_size, "ring_reduce_scatter_unpermute: acc.numel() must equal tokens*hidden*world_size");
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size,
                "ring_reduce_scatter_unpermute: scatter_idx first dim must equal world_size * tokens");

    if (chunk == 0) {
        return output;
    }

    c10::Device device(c10::DeviceType::XPU, output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    const int32_t right = (r + 1) % ws;
    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    TORCH_CHECK(
        topk > 0 && topk <= kMaxUnpermuteTopk, "ring_reduce_scatter_unpermute: topk must be in (0, ", kMaxUnpermuteTopk, "], got ", topk);
    const int32_t cache_policy = deep_symm::moe_tp::moe_tp_push_cache_policy();
    const uint32_t tag = static_cast<uint32_t>(iteration);

    constexpr int VEC_SIZE = 8;
    if (deep_symm::moe_tp::ring_reduce_scatter_unpermute_push_total_store_sgs_runtime(ws) > 0 && ws >= 2 && hidden % VEC_SIZE == 0 &&
        (hidden * static_cast<int64_t>(output.element_size())) % 32 == 0) {
        launch_decoupled_push<VEC_SIZE>(
            queue, expert_output, rank_buffers_ptr, signal_pads_ptr, acc, output, scatter_idx, topk_weights, r, ws, right, tag);
        return output;
    }
    // One work-group covers one hidden row with coalesced VEC_SIZE loads.
    int64_t threads = hidden / VEC_SIZE;
    if (threads < 1)
        threads = 1;
    threads = std::min<int64_t>(threads, queue.get_device().get_info<sycl::info::device::max_work_group_size>());
    const int64_t eu_count = static_cast<int64_t>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
    int32_t num_wg = 1;
    int64_t tokens_per_wg = num_tokens_per_rank;
    compute_launch_tokens(num_tokens_per_rank, hidden, threads, VEC_SIZE, ws, eu_count, num_wg_hint, num_wg, tokens_per_wg, /*pull=*/false);

    // NOTE: these launch macros must be defined/undef'd outside the
    // AT_DISPATCH_FLOAT_AND_BFLOAT16(...) call below -- its body is forwarded as a
    // macro argument, and embedding `#define`/`#undef` inside a macro argument is
    // undefined behavior (the directives are not reliably processed there).
#define RING_UNPERMUTE_PUSH_LAUNCH(kTopk)                                                                                  \
    do {                                                                                                                   \
        auto kfn = RingReduceScatterUnpermuteSingleKernel<scalar_t, VEC_SIZE, kTopk>{expert_output.data_ptr<scalar_t>(),   \
                                                                                     rank_buffers_ptr.data_ptr<int64_t>(), \
                                                                                     signal_pads_ptr.data_ptr<int64_t>(),  \
                                                                                     acc.data_ptr<scalar_t>(),             \
                                                                                     output.data_ptr<scalar_t>(),          \
                                                                                     scatter_idx.data_ptr<int32_t>(),      \
                                                                                     topk_weights.data_ptr<float>(),       \
                                                                                     hidden,                               \
                                                                                     num_tokens_per_rank,                  \
                                                                                     tokens_per_wg,                        \
                                                                                     topk,                                 \
                                                                                     r,                                    \
                                                                                     ws,                                   \
                                                                                     right,                                \
                                                                                     num_wg,                               \
                                                                                     cache_policy,                         \
                                                                                     tag};                                 \
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);    \
    } while (0)
    AT_DISPATCH_FLOAT_AND_BFLOAT16(
        output.scalar_type(), "ring_reduce_scatter_unpermute", [&]() { RING_UNPERMUTE_DISPATCH_TOPK(topk, RING_UNPERMUTE_PUSH_LAUNCH); });
#undef RING_UNPERMUTE_PUSH_LAUNCH

    return output;
}

at::Tensor ring_reduce_scatter_unpermute_pull(const at::Tensor& expert_output,
                                              const at::Tensor& rank_buffers_ptr,
                                              const at::Tensor& signal_pads_ptr,
                                              at::Tensor acc,
                                              at::Tensor output,
                                              const at::Tensor& scatter_idx,
                                              const at::Tensor& topk_weights,
                                              int64_t rank,
                                              int64_t world_size,
                                              int64_t iteration,
                                              int64_t num_wg_hint) {
    TORCH_CHECK(expert_output.dim() == 2 && expert_output.is_contiguous());
    TORCH_CHECK(acc.dim() == 1 && acc.is_contiguous());
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous());
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size && rank_buffers_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size && signal_pads_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous());
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.sizes() == scatter_idx.sizes() && topk_weights.scalar_type() == at::kFloat &&
                topk_weights.is_contiguous());
    TORCH_CHECK(rank >= 0 && rank < world_size && iteration > 0);
    TORCH_CHECK(expert_output.scalar_type() == output.scalar_type() && expert_output.scalar_type() == acc.scalar_type());

    const int64_t num_tokens_per_rank = output.size(0);
    const int64_t hidden = output.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;
    TORCH_CHECK(expert_output.size(1) == hidden);
    TORCH_CHECK(acc.numel() == chunk * world_size);
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size);
    if (chunk == 0)
        return output;

    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, output.device().index()));
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    constexpr int VEC_SIZE = 8;
    int64_t threads = hidden / VEC_SIZE;
    if (threads < 1)
        threads = 1;
    threads = std::min<int64_t>(threads, queue.get_device().get_info<sycl::info::device::max_work_group_size>());
    const int64_t eu_count = static_cast<int64_t>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
    int32_t num_wg = 1;
    int64_t tokens_per_wg = num_tokens_per_rank;
    compute_launch_tokens(num_tokens_per_rank, hidden, threads, VEC_SIZE, ws, eu_count, num_wg_hint, num_wg, tokens_per_wg, /*pull=*/true);
    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    TORCH_CHECK(topk > 0 && topk <= kMaxUnpermuteTopk,
                "ring_reduce_scatter_unpermute_pull: topk must be in (0, ",
                kMaxUnpermuteTopk,
                "], got ",
                topk);
    const int32_t left = (r - 1 + ws) % ws;
    const int32_t right = (r + 1) % ws;

#define RING_UNPERMUTE_PULL_LAUNCH(kTopk)                                                                                \
    do {                                                                                                                 \
        auto kfn = RingReduceScatterUnpermutePullKernel<scalar_t, VEC_SIZE, kTopk>{expert_output.data_ptr<scalar_t>(),   \
                                                                                   rank_buffers_ptr.data_ptr<int64_t>(), \
                                                                                   signal_pads_ptr.data_ptr<int64_t>(),  \
                                                                                   acc.data_ptr<scalar_t>(),             \
                                                                                   output.data_ptr<scalar_t>(),          \
                                                                                   scatter_idx.data_ptr<int32_t>(),      \
                                                                                   topk_weights.data_ptr<float>(),       \
                                                                                   hidden,                               \
                                                                                   num_tokens_per_rank,                  \
                                                                                   tokens_per_wg,                        \
                                                                                   topk,                                 \
                                                                                   r,                                    \
                                                                                   ws,                                   \
                                                                                   left,                                 \
                                                                                   right,                                \
                                                                                   num_wg,                               \
                                                                                   static_cast<uint32_t>(iteration)};    \
        sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);  \
    } while (0)
    AT_DISPATCH_FLOAT_AND_BFLOAT16(output.scalar_type(), "ring_reduce_scatter_unpermute_pull", [&]() {
        RING_UNPERMUTE_DISPATCH_TOPK(topk, RING_UNPERMUTE_PULL_LAUNCH);
    });
#undef RING_UNPERMUTE_PULL_LAUNCH
    return output;
}

at::Tensor ring_reduce_scatter_unpermute(const at::Tensor& expert_output,
                                         const at::Tensor& rank_buffers_ptr,
                                         const at::Tensor& signal_pads_ptr,
                                         at::Tensor acc,
                                         at::Tensor output,
                                         const at::Tensor& scatter_idx,
                                         const at::Tensor& topk_weights,
                                         int64_t rank,
                                         int64_t world_size,
                                         int64_t iteration,
                                         int64_t num_wg_hint,
                                         const std::string& algorithm) {
    TORCH_CHECK(algorithm == "push" || algorithm == "pull",
                "ring_reduce_scatter_unpermute: algorithm must be 'push' or 'pull', got '",
                algorithm,
                "'");
    if (algorithm == "pull") {
        return ring_reduce_scatter_unpermute_pull(expert_output,
                                                  rank_buffers_ptr,
                                                  signal_pads_ptr,
                                                  acc,
                                                  output,
                                                  scatter_idx,
                                                  topk_weights,
                                                  rank,
                                                  world_size,
                                                  iteration,
                                                  num_wg_hint);
    }
    return ring_reduce_scatter_unpermute_push(
        expert_output, rank_buffers_ptr, signal_pads_ptr, acc, output, scatter_idx, topk_weights, rank, world_size, iteration, num_wg_hint);
}

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "ring_reduce_scatter_unpermute(Tensor expert_output, Tensor rank_buffers_ptr, "
        "Tensor signal_pads_ptr, Tensor(a!) acc, Tensor(b!) output, "
        "Tensor scatter_idx, Tensor topk_weights, "
        "int rank, int world_size, int iteration, int num_wg_hint=-1, "
        "str algorithm='push') -> Tensor(b!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("ring_reduce_scatter_unpermute", ring_reduce_scatter_unpermute);
}
