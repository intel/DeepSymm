#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <comm/SYCLHelpers.h>
#include <torch/library.h>

#include <cstdlib>

#include "ring_config.hpp"
#include "ring_signal.hpp"

// ===========================================================================
// Fused ring allgather + MoE permute  --  SINGLE-KERNEL, PUSH based.
//
// This fuses two stages that a TP+EP dispatch normally runs back to back:
//   1. A pipelined ring allgather that assembles every rank's token shard
//      ([num_tokens_per_rank, hidden]) into the local symmetric `gather`
//      buffer laid out as [world_size, num_tokens_per_rank, hidden].
//   2. A local MoE permute that, for every gathered token, scatters the
//      hidden vector into this rank's expert-grouped `remap` buffer for each
//      top-k slot whose expert is OWNED by this rank (same routing as
//      EpDispatch / LocalPermuteCopy).
//
// Overlap strategy
// ----------------
// The ring forward (a remote PUSH into the right peer plus the signal) is on
// the cross-rank critical path, while the permute is terminal LOCAL work that
// nobody downstream waits on.  So for every block we FORWARD + SIGNAL FIRST,
// then permute that block.  With many resident work-groups the permute of one
// block naturally fills the bubble while other work-groups wait on the next
// hop (work-group level TLP), so the permute is hidden behind communication.
//
// Chunking model (identical to RingAllgather, but TOKEN aligned)
// --------------------------------------------------------------
// chunk = num_tokens_per_rank * hidden.  The chunk is split into `num_wg`
// TOKEN-aligned slices (each work-group owns a contiguous run of whole
// tokens), so the same slice boundaries work for both the byte-wise ring copy
// and the per-token permute.  Each work-group only ever waits on the SAME
// work-group index of the LEFT peer and signals the SAME index of the RIGHT
// peer (see RingAllgather.cpp for the deadlock-freedom argument).
//
// Topology (push): right = (rank + 1) % ws; each rank WRITES into the right
// peer's gather buffer.  Signal-pad slot(phase, wg) = phase * num_wg + wg.
// `iteration` is a strictly increasing tag (pads zeroed once + barriered by
// the Python wrapper before each call).
// ===========================================================================

// allgather + permute moves hidden vectors by pure byte copies (no arithmetic),
// so it is dtype-agnostic and additionally supports FP16, the 1-byte FP8
// formats, packed FP4, MXFP4 scale bytes, and int8. Used by the ring permute
// kernels below.
#ifndef AT_DISPATCH_NON_FP4_PERMUTE_DTYPES
#define AT_DISPATCH_NON_FP4_PERMUTE_DTYPES(scalar_type, name, ...)                                                                \
    AT_DISPATCH_SWITCH(scalar_type, name, AT_DISPATCH_CASE(at::kBFloat16, __VA_ARGS__); AT_DISPATCH_CASE(at::kHalf, __VA_ARGS__); \
                       AT_DISPATCH_CASE(at::kFloat, __VA_ARGS__);                                                                 \
                       AT_DISPATCH_CASE(at::kFloat8_e4m3fn, __VA_ARGS__);                                                         \
                       AT_DISPATCH_CASE(at::kFloat8_e5m2, __VA_ARGS__);                                                           \
                       AT_DISPATCH_CASE(at::kFloat8_e8m0fnu, __VA_ARGS__);                                                        \
                       AT_DISPATCH_CASE(at::kChar, __VA_ARGS__))
#endif

namespace {

// Optional 16-byte LSC store for posted remote writes.
#if !defined(RING_LSC_COPY) && !defined(RING_NO_LSC_COPY)
#define RING_LSC_COPY 1
#endif

#if defined(RING_LSC_COPY) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
typedef uint32_t ring_lsc_u4 __attribute__((ext_vector_type(4)));
typedef uint32_t ring_lsc_u8 __attribute__((ext_vector_type(8)));
enum RingLscStcc {
    RING_LSC_STCC_L1UC_L3WB = 2,
    RING_LSC_STCC_L1ST_L3WB = 6,
    RING_LSC_STCC_L1WB_L3WB = 7,
};
enum RingLscLdcc {
    RING_LSC_LDCC_L1UC_L3UC = 1,
    RING_LSC_LDCC_L1UC_L3C = 2,
    RING_LSC_LDCC_L1C_L3C = 4,
    RING_LSC_LDCC_L1S_L3C = 6,
    RING_LSC_LDCC_L1IAR_L3C = 7,
};
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) ring_lsc_u4* base,
                                                                  int off,
                                                                  ring_lsc_u4 val,
                                                                  enum RingLscStcc cc);
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uint(__attribute__((opencl_global)) uint32_t* base,
                                                                 int off,
                                                                 uint32_t val,
                                                                 enum RingLscStcc cc);
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_ushort_from_uint(__attribute__((opencl_global)) uint16_t* base,
                                                                             int off,
                                                                             uint32_t val,
                                                                             enum RingLscStcc cc);
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uchar_from_uint(__attribute__((opencl_global)) uint8_t* base,
                                                                            int off,
                                                                            uint32_t val,
                                                                            enum RingLscStcc cc);
SYCL_EXTERNAL extern "C" ring_lsc_u4 __builtin_IB_lsc_load_global_uint4(const __attribute__((opencl_global)) ring_lsc_u4* base,
                                                                        int off,
                                                                        enum RingLscLdcc cc);
SYCL_EXTERNAL extern "C" ring_lsc_u8 __builtin_IB_lsc_load_global_uint8(const __attribute__((opencl_global)) ring_lsc_u8* base,
                                                                        int off,
                                                                        enum RingLscLdcc cc);
#endif

// 16-byte store with optional LSC cache control (L1WB_L3WB). Used for the PUSH
// kernel's posted remote write: contiguous remote writes get combined through
// L3 into larger burst transactions over the cross-GPU link.
template <typename vec_t>
inline void ring_vec_store_remote(vec_t* dst, vec_t vd, int32_t cache_policy) {
#if defined(RING_LSC_COPY) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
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

template <typename vec_t>
inline vec_t ring_vec_load_remote(const vec_t* src) {
#if defined(RING_LSC_COPY) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if constexpr (sizeof(vec_t) == 16) {
        auto* base = (const __attribute__((opencl_global)) ring_lsc_u4*)(src);
        const ring_lsc_u4 value = __builtin_IB_lsc_load_global_uint4(base, 0, RING_LSC_LDCC_L1C_L3C);
        return *reinterpret_cast<const vec_t*>(&value);
    }
#endif
    return *src;
}

template <typename T>
inline void ring_publish_store(T* dst, const T& value) {
#if defined(RING_LSC_COPY) && defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    if constexpr (sizeof(T) == 16) {
        const ring_lsc_u4 raw = *reinterpret_cast<const ring_lsc_u4*>(&value);
        __builtin_IB_lsc_store_global_uint4((__attribute__((opencl_global)) ring_lsc_u4*)dst, 0, raw, RING_LSC_STCC_L1UC_L3WB);
        return;
    } else if constexpr (sizeof(T) == 4) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&value);
        __builtin_IB_lsc_store_global_uint((__attribute__((opencl_global)) uint32_t*)dst, 0, raw, RING_LSC_STCC_L1UC_L3WB);
        return;
    } else if constexpr (sizeof(T) == 2) {
        const uint16_t raw = *reinterpret_cast<const uint16_t*>(&value);
        __builtin_IB_lsc_store_global_ushort_from_uint((__attribute__((opencl_global)) uint16_t*)dst, 0, raw, RING_LSC_STCC_L1UC_L3WB);
        return;
    } else if constexpr (sizeof(T) == 1) {
        const uint8_t raw = *reinterpret_cast<const uint8_t*>(&value);
        __builtin_IB_lsc_store_global_uchar_from_uint((__attribute__((opencl_global)) uint8_t*)dst, 0, raw, RING_LSC_STCC_L1UC_L3WB);
        return;
    }
#endif
    *dst = value;
}

inline void order_publish_stores_sys_release() {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_fence.ugm.none.sysrel" ::: "memory");
#else
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#endif
}

template <int SCALE_BYTES, bool PARALLEL_SCATTER = false, typename scale_elem_t>
inline bool relay_scale_meta_16b(const scale_elem_t* src,
                                 scale_elem_t* remote_dst,
                                 scale_elem_t* global_dst,
                                 scale_elem_t* permuted_dst,
                                 const int32_t* scatter_idx,
                                 int64_t global_token,
                                 int64_t topk_base,
                                 int32_t topk,
                                 int32_t scale_cols,
                                 bool forward,
                                 int32_t lid,
                                 int32_t lsize) {
    constexpr int32_t kVecBytes = 16;
    using vec_t = sycl::vec<uint8_t, kVecBytes>;
    const int32_t row_bytes = scale_cols * SCALE_BYTES;
    const uintptr_t pointers = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(remote_dst) |
        reinterpret_cast<uintptr_t>(global_dst) | reinterpret_cast<uintptr_t>(permuted_dst);
    if (row_bytes % kVecBytes != 0 || pointers % kVecBytes != 0)
        return false;

    const int32_t vecs_per_row = row_bytes / kVecBytes;
    auto src_vec = reinterpret_cast<const vec_t*>(src);
    auto remote_vec = reinterpret_cast<vec_t*>(remote_dst);
    auto global_vec =
        global_dst != nullptr ? reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(global_dst) + global_token * row_bytes) : nullptr;
    for (int32_t vi = lid; vi < vecs_per_row; vi += lsize) {
        const vec_t value = src_vec[vi];
        if (forward)
            remote_vec[vi] = value;
        if (global_vec != nullptr)
            global_vec[vi] = value;
        if constexpr (!PARALLEL_SCATTER) {
            if (permuted_dst != nullptr) {
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t dst_row = scatter_idx[topk_base + k];
                    if (dst_row >= 0) {
                        auto dst_vec =
                            reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(permuted_dst) + static_cast<int64_t>(dst_row) * row_bytes);
                        dst_vec[vi] = value;
                    }
                }
            }
        }
    }
    if constexpr (PARALLEL_SCATTER) {
        if (permuted_dst != nullptr) {
            for (int32_t idx = lid; idx < topk * vecs_per_row; idx += lsize) {
                const int32_t k = idx / vecs_per_row;
                const int32_t vi = idx % vecs_per_row;
                const int32_t dst_row = scatter_idx[topk_base + k];
                if (dst_row >= 0) {
                    auto dst_vec =
                        reinterpret_cast<vec_t*>(reinterpret_cast<uint8_t*>(permuted_dst) + static_cast<int64_t>(dst_row) * row_bytes);
                    dst_vec[vi] = src_vec[vi];
                }
            }
        }
    }
    return true;
}

// ===========================================================================
// Forward each block to the RIGHT peer with posted remote writes
// that are INTERLEAVED with the permute.  For every gathered vec we issue one
// posted write to the right peer's gather slot (drains asynchronously over the
// fabric) and then the topk local remap writes -- so the write drain overlaps
// the HBM permute on the SAME work-items (no separate comm phase, no gather
// readback).
// ===========================================================================
template <typename scalar_t, int VEC_SIZE, int SCALE_BYTES = 4>
struct RingAllgatherPermutePushKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    // Scale is treated as a POD byte-blob (kernel does pure moves).  For fp32
    // scale (FP8 dispatch) SCALE_BYTES=4 -> uint32 element; for float8_e8m0fnu
    // scale (MXFP4 dispatch) SCALE_BYTES=1 -> uint8 element.  Aligned loads/
    // stores at natural width, no per-byte loops.
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
    static_assert(SCALE_BYTES == 1 || SCALE_BYTES == 4, "SCALE_BYTES must be 1 or 4");

    const scalar_t* input_shard_ptr;  // [num_tokens_per_rank, hidden] own shard
    const int64_t* rank_buffers_ptr;  // symm gather buffers, one per rank
    const int64_t* signal_pads_ptr;   // signal pads, one per rank
    scalar_t* gather_ptr;             // == rank_buffers_ptr[rank] (left pushes here)
    scalar_t* remap_ptr;              // [remap_rows, hidden] (local)
    const int32_t* scatter_idx_ptr;   // absolute destination rows
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_wg;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_wg;
    uint32_t tag;
    bool lsc_store;
    int32_t cache_policy;
    // Optional MoE routing-metadata gather (topk weights + FP8 scale) folded into
    // the ring.  Each pointer is null when its output was not requested.  For
    // every gathered block the owner rank == block index, so the metadata for
    // that block's tokens is read from *_rank_ptrs[block].  global_topk_idx is
    // already produced by notify_dispatch and is NOT re-gathered here.
    const int64_t* weights_rank_ptrs;  // [ws] -> float [M, topk_storage_stride]
    float* global_topk_weights_out;    // [num_tokens, topk] (nullable)
    int32_t topk_storage_stride;
    const int64_t* scale_rank_ptrs;    // [ws] -> scale_elem_t [M, scale_cols] (nullable)
    scale_elem_t* global_scale_out;    // [num_tokens, scale_cols] (nullable)
    scale_elem_t* permuted_scale_out;  // [remap_rows, scale_cols] (nullable)
    int32_t scale_cols;
    bool has_scale;
    // When non-null, Phase 0 reads from this raw local weight tensor and
    // simultaneously stages into the workspace slot, fusing the external
    // copy_() kernel into the ring kernel and eliminating its launch overhead.
    // Shape: [num_tokens_per_rank, topk] contiguous float32.
    const float* local_weights_ptr;  // nullable; replaces external copy_()

    // Phase 0 only: read local weights directly from `local_weights_ptr`,
    // stage into our workspace slot (`my_block_w`) for relay by subsequent
    // ranks, forward to the right peer, and write to global output.
    // Eliminates the separate copy_() kernel that pre-stages the workspace.
    inline void stage_and_write_meta(int64_t local_t,
                                     int64_t gt,
                                     int64_t topk_base,
                                     bool fwd,
                                     float* my_block_w,     // workspace slot: my_w_base + rank*M*stride + local_t*stride
                                     float* right_block_w,  // right peer's workspace slot (nullable when !fwd)
                                     int32_t lid) const {
        const int32_t klid = static_cast<int32_t>(lid);
        if (klid < topk) {
            const float w = local_weights_ptr[local_t * topk + klid];
            my_block_w[klid] = w;  // stage into workspace for relay chain
            if (fwd && right_block_w != nullptr)
                right_block_w[klid] = w;
            global_topk_weights_out[topk_base + klid] = w;
        }
    }

    // Gather this block's routing metadata for the work-group's token slice.
    // Ring-fashion: metadata is read from the LOCAL ring-gather section (pre-staged
    // at t==0, or pushed to us by the left peer at t>0 alongside token data) and
    // written to global outputs + forwarded to the right peer's gather section.
    // This replaces direct remote reads from weights_rank_ptrs[block] with the
    // same 1-hop relay chain used for token data.
    //
    // Called INSIDE the per-token loop; weights_rank_ptrs[r] encodes the gather
    // section base as:  base_r = weights_rank_ptrs[r] - r * M * stride (float*).
    inline void relay_and_write_meta(int64_t local_t,
                                     int64_t gt,
                                     int64_t topk_base,
                                     bool fwd,
                                     float* my_block_w,               // my_w_base + block * M * topk_stride + local_t*stride
                                     float* right_block_w,            // right_w_base + block * M * topk_stride + local_t*stride
                                     const scale_elem_t* my_block_s,  // my_s_base + block * M * scale_cols + local_t*scale_cols
                                     scale_elem_t* right_block_s,
                                     int32_t lid,
                                     int32_t lsize) const {
        if (my_block_w != nullptr) {
            const int32_t klid = static_cast<int32_t>(lid);
            if (klid < topk) {
                const float w = my_block_w[klid];
                if (fwd)
                    right_block_w[klid] = w;
                global_topk_weights_out[topk_base + klid] = w;
            }
        }
        if (has_scale && my_block_s != nullptr) {
            if (relay_scale_meta_16b<SCALE_BYTES>(my_block_s,
                                                  right_block_s,
                                                  global_scale_out,
                                                  permuted_scale_out,
                                                  scatter_idx_ptr,
                                                  gt,
                                                  topk_base,
                                                  topk,
                                                  scale_cols,
                                                  fwd,
                                                  lid,
                                                  lsize))
                return;

            for (int32_t c = lid; c < scale_cols; c += lsize) {
                const scale_elem_t sv = my_block_s[c];
                if (fwd)
                    right_block_s[c] = sv;
                if (global_scale_out != nullptr)
                    global_scale_out[gt * scale_cols + c] = sv;
            }
            if (permuted_scale_out != nullptr && lid < topk) {
                const int32_t drow = scatter_idx_ptr[topk_base + lid];
                if (drow >= 0) {
                    scale_elem_t* dst = permuted_scale_out + static_cast<int64_t>(drow) * scale_cols;
                    for (int32_t c = 0; c < scale_cols; ++c)
                        dst[c] = my_block_s[c];
                }
            }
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

        const int64_t chunk = num_tokens_per_rank * hidden;
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const bool vectorizable = ((reinterpret_cast<uintptr_t>(gather_ptr) | reinterpret_cast<uintptr_t>(remap_ptr) |
                                    reinterpret_cast<uintptr_t>(input_shard_ptr) | static_cast<uintptr_t>(rank_buffers_ptr[right])) %
                                       (VEC_SIZE * sizeof(scalar_t)) ==
                                   0) &&
            (hidden % VEC_SIZE == 0);

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        scalar_t* right_gather = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);

        // Ring-gather base pointers for weights/scale.
        // weights_rank_ptrs[r] == base_r + r * M * stride (float*), so
        // base_r = weights_rank_ptrs[r] - r * M * stride.  At t==0 block==rank, so
        // my_w_base + rank*M*stride == weights_rank_ptrs[rank] (pre-staged).  At
        // t>0 the left peer pushed block's weights into our gather section before
        // signalling, so my_w_base + block*M*stride holds valid data.
        const bool want_w = (global_topk_weights_out != nullptr);
        float* my_w_base = (want_w && weights_rank_ptrs != nullptr)
            ? reinterpret_cast<float*>(weights_rank_ptrs[rank]) - static_cast<int64_t>(rank) * num_tokens_per_rank * topk_storage_stride
            : nullptr;
        float* right_w_base = (want_w && weights_rank_ptrs != nullptr)
            ? reinterpret_cast<float*>(weights_rank_ptrs[right]) - static_cast<int64_t>(right) * num_tokens_per_rank * topk_storage_stride
            : nullptr;
        scale_elem_t* my_s_base = (has_scale && scale_rank_ptrs != nullptr)
            ? reinterpret_cast<scale_elem_t*>(scale_rank_ptrs[rank]) - static_cast<int64_t>(rank) * num_tokens_per_rank * scale_cols
            : nullptr;
        scale_elem_t* right_s_base = (has_scale && scale_rank_ptrs != nullptr)
            ? reinterpret_cast<scale_elem_t*>(scale_rank_ptrs[right]) - static_cast<int64_t>(right) * num_tokens_per_rank * scale_cols
            : nullptr;

        // Each rank pushes its own block first, then relays blocks it receives from
        // the left.  At step t it owns block (rank - t); for t>0 it must wait until
        // the left peer has pushed that block into this rank's gather slot.
        for (int32_t t = 0; t < world_size; ++t) {
            const int32_t block = (rank - t + world_size) % world_size;
            const scalar_t* src;
            if (t == 0) {
                src = input_shard_ptr;  // own shard
            } else {
                if (lid == 0) {
                    wait_eq_sys(my_pad + ((t - 1) * num_wg + wg), tag);
                }
                item.barrier(sycl::access::fence_space::local_space);
                invalidate_ugm_sys_acquire();
                src = gather_ptr + static_cast<int64_t>(block) * chunk;
            }

            const bool fwd = (t < world_size - 1);
            scalar_t* fwd_base = right_gather + static_cast<int64_t>(block) * chunk;
            scalar_t* own_base = gather_ptr + static_cast<int64_t>(rank) * chunk;

            // Per-token metadata pointers for this block (strided into gather section).
            // Computed once per step; the token-loop below offsets by local_t inline.
            const int64_t block_slot = static_cast<int64_t>(block) * num_tokens_per_rank;
            float* block_w = (my_w_base != nullptr) ? my_w_base + block_slot * topk_storage_stride : nullptr;
            float* right_bw = (right_w_base != nullptr) ? right_w_base + block_slot * topk_storage_stride : nullptr;
            scale_elem_t* block_s = (my_s_base != nullptr) ? my_s_base + block_slot * scale_cols : nullptr;
            scale_elem_t* right_bs = (right_s_base != nullptr) ? right_s_base + block_slot * scale_cols : nullptr;

            for (int64_t lt = 0; lt < token_cnt; ++lt) {
                const int64_t local_t = token_base + lt;
                const scalar_t* s = src + local_t * hidden;
                scalar_t* d = fwd_base + local_t * hidden;
                const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
                const int64_t topk_base = gt * topk;
                if (vectorizable) {
                    auto sv = reinterpret_cast<const vec_t*>(s);
                    auto dv = reinterpret_cast<vec_t*>(d);
                    for (int64_t i = lid; i < hidden_vecs; i += lsize) {
                        const vec_t v = sv[i];  // single load
                        if (t == 0)
                            reinterpret_cast<vec_t*>(own_base + local_t * hidden)[i] = v;
                        if (fwd) {
                            // LSC write-back store on the remote forward write only pays off
                            // when comm volume is high (many ring hops).  At low world_size
                            // the kernel is dominated by the local topk scatter writes below,
                            // and write-back-caching the remote line pollutes L1/L3 and steals
                            // bandwidth from that dominant stream (measured ~+18% at ws=4).
                            // So use the LSC store only when host enabled it (ws gated).
                            if (lsc_store) {
                                ring_vec_store_remote(&dv[i], v, cache_policy);  // posted remote write (async drain)
                            } else {
                                dv[i] = v;  // plain remote write
                            }
                        }
                        for (int32_t k = 0; k < topk; ++k) {
                            const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                            if (dst_row < 0)
                                continue;
                            auto rv = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row) * hidden);
                            rv[i] = v;  // local HBM write (overlaps drain)
                        }
                    }
                } else {
                    for (int64_t i = lid; i < hidden; i += lsize) {
                        const scalar_t v = s[i];
                        if (t == 0)
                            own_base[local_t * hidden + i] = v;
                        if (fwd)
                            d[i] = v;
                        for (int32_t k = 0; k < topk; ++k) {
                            const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                            if (dst_row < 0)
                                continue;
                            remap_ptr[static_cast<int64_t>(dst_row) * hidden + i] = v;
                        }
                    }
                }

                // Metadata relay (RING FASHION): read from LOCAL gather section
                // (pre-staged or pushed by left), forward to right peer's gather
                // section, and write to global output tensors.  Interleaved with the
                // token loop so the metadata pushes drain in parallel with the HBM
                // remap writes above.
                //
                // Phase 0 (t==0): if local_weights_ptr is set, fuse the staging step
                // directly into the kernel — read from the raw input weight tensor,
                // write into the workspace slot (so subsequent relay steps can read it),
                // and forward/output as usual.  This eliminates the external copy_()
                // kernel launch (~50-60 us overhead on XPU).
                if (t == 0 && local_weights_ptr != nullptr && block_w != nullptr) {
                    stage_and_write_meta(local_t,
                                         gt,
                                         topk_base,
                                         fwd,
                                         block_w + local_t * topk_storage_stride,
                                         right_bw != nullptr ? right_bw + local_t * topk_storage_stride : nullptr,
                                         lid);
                    if (has_scale) {
                        relay_and_write_meta(local_t,
                                             gt,
                                             topk_base,
                                             fwd,
                                             nullptr,  // weights handled above
                                             nullptr,
                                             block_s != nullptr ? block_s + local_t * scale_cols : nullptr,
                                             right_bs != nullptr ? right_bs + local_t * scale_cols : nullptr,
                                             lid,
                                             lsize);
                    }
                } else {
                    relay_and_write_meta(local_t,
                                         gt,
                                         topk_base,
                                         fwd,
                                         block_w != nullptr ? block_w + local_t * topk_storage_stride : nullptr,
                                         right_bw != nullptr ? right_bw + local_t * topk_storage_stride : nullptr,
                                         block_s != nullptr ? block_s + local_t * scale_cols : nullptr,
                                         right_bs != nullptr ? right_bs + local_t * scale_cols : nullptr,
                                         lid,
                                         lsize);
                }
            }

            if (fwd) {
                // Every WI issues remote writes. Flush each WI's UGM queue
                // before lid 0 publishes the block-ready signal.
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0) {
                    store_signal_sys(right_pad + (t * num_wg + wg), tag);
                }
            }
        }
    }
};

// Wait until the flag reaches `val` or a later iteration tag.  The decoupled
// kernel's permuters can lag behind the forwarding chain, so the left peer may
// already have published the next iteration's tag when they look at the slot.
inline void wait_tag_ge_sg16(uint32_t* addr, uint32_t val) {
    for (;;) {
#if defined(__SYCL_DEVICE_ONLY__)
        uint32_t cur;
        asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(cur) : "rw"(addr));
#else
        const uint32_t cur = *addr;
#endif
        if (static_cast<int32_t>(cur - val) >= 0)
            break;
    }
}

// ===========================================================================
// Decoupled push: standard ring (rank only writes to its RIGHT peer and only
// waits on signals from its LEFT peer), but forwarding and permute run in
// different work-groups so the topk-fold local permute writes never sit on the
// forwarding critical path.
//   * pusher WGs  : for each (step t, slice s) wait for the left peer's signal,
//                   copy the slice gather[block] -> right_gather[block], then
//                   signal the right peer.  Pure remote stores.
//   * permuter WGs: wait for the same (t, s) flag (read-only), then scatter the
//                   slice rows into remap_output with topk local writes.
// Signal slot(t, s) = t * slices + s, written by the left peer's pushers.
// All WGs must be co-resident; the host sizes the grid accordingly.
// ===========================================================================
//
// With HAS_META the routing metadata (topk weights, scale) rides the same slice
// flags: pushers relay a slice's metadata to the right peer before publishing
// its flag, permuters write the global/permuted metadata outputs for the slice.
template <typename scalar_t, int VEC_SIZE, int SCALE_BYTES = 4, bool HAS_META = false>
struct RingAllgatherPermuteDecoupledKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
    static_assert(SCALE_BYTES == 1 || SCALE_BYTES == 4, "SCALE_BYTES must be 1 or 4");

    const scalar_t* input_shard_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* gather_ptr;
    scalar_t* remap_ptr;
    const int32_t* scatter_idx_ptr;
    int64_t hidden;
    int64_t num_tokens_per_rank;
    int64_t tokens_per_slice;
    int32_t num_slices;
    int32_t topk;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t push_wgs;
    int32_t perm_wgs;
    uint32_t tag;
    bool lsc_store;
    int32_t cache_policy;
    // Metadata (HAS_META only); same layout/semantics as RingAllgatherPermutePushKernel.
    const int64_t* weights_rank_ptrs = nullptr;
    float* global_topk_weights_out = nullptr;
    int32_t topk_storage_stride = 0;
    const int64_t* scale_rank_ptrs = nullptr;
    scale_elem_t* global_scale_out = nullptr;
    scale_elem_t* permuted_scale_out = nullptr;
    int32_t scale_cols = 0;
    bool has_scale = false;
    const float* local_weights_ptr = nullptr;

    // Relay one slice's weights/scale from our gather section to the right peer.
    // At t==0 with local_weights_ptr, stage the raw local weights into our slot too.
    inline void relay_slice_meta(int32_t t,
                                 int32_t block,
                                 int64_t tok0,
                                 int64_t ntok,
                                 float* my_w_base,
                                 float* right_w_base,
                                 scale_elem_t* my_s_base,
                                 scale_elem_t* right_s_base,
                                 int32_t lid,
                                 int32_t lsize) const {
        const int64_t slot = static_cast<int64_t>(block) * num_tokens_per_rank + tok0;
        if (my_w_base != nullptr) {
            float* mw = my_w_base + slot * topk_storage_stride;
            float* rw = right_w_base + slot * topk_storage_stride;
            const bool stage = (t == 0 && local_weights_ptr != nullptr);
            for (int64_t e = lid; e < ntok * topk; e += lsize) {
                const int64_t idx = (e / topk) * topk_storage_stride + (e % topk);
                float w;
                if (stage) {
                    w = local_weights_ptr[tok0 * topk + e];
                    mw[idx] = w;
                } else {
                    w = mw[idx];
                }
                rw[idx] = w;
            }
        }
        if (my_s_base != nullptr) {
            const scale_elem_t* ms = my_s_base + slot * scale_cols;
            scale_elem_t* rs = right_s_base + slot * scale_cols;
            const int64_t n = ntok * scale_cols;
            constexpr int64_t kPerVec = 16 / SCALE_BYTES;
            using sv_t = sycl::vec<uint8_t, 16>;
            if (((reinterpret_cast<uintptr_t>(ms) | reinterpret_cast<uintptr_t>(rs)) % 16 == 0) && n % kPerVec == 0) {
                auto msv = reinterpret_cast<const sv_t*>(ms);
                auto rsv = reinterpret_cast<sv_t*>(rs);
                for (int64_t v = lid; v < n / kPerVec; v += lsize)
                    rsv[v] = msv[v];
            } else {
                for (int64_t e = lid; e < n; e += lsize)
                    rs[e] = ms[e];
            }
        }
    }

    // Write one slice's global weights and global/permuted scale outputs.
    inline void write_slice_meta(int32_t t,
                                 int32_t block,
                                 int64_t tok0,
                                 int64_t ntok,
                                 const float* my_w_base,
                                 const scale_elem_t* my_s_base,
                                 int32_t lid,
                                 int32_t lsize) const {
        const int64_t slot = static_cast<int64_t>(block) * num_tokens_per_rank + tok0;
        if (my_w_base != nullptr) {
            const bool raw = (t == 0 && local_weights_ptr != nullptr);
            for (int64_t e = lid; e < ntok * topk; e += lsize) {
                const float w = raw ? local_weights_ptr[tok0 * topk + e]
                                    : my_w_base[slot * topk_storage_stride + (e / topk) * topk_storage_stride + (e % topk)];
                global_topk_weights_out[slot * topk + e] = w;
            }
        }
        if (my_s_base != nullptr) {
            constexpr int64_t kVecBytes = 16;
            using scale_vec_t = sycl::vec<uint8_t, kVecBytes>;
            const int64_t row_bytes = static_cast<int64_t>(scale_cols) * SCALE_BYTES;
            const uintptr_t pointers = reinterpret_cast<uintptr_t>(my_s_base) | reinterpret_cast<uintptr_t>(global_scale_out) |
                reinterpret_cast<uintptr_t>(permuted_scale_out);
            if (row_bytes % kVecBytes == 0 && pointers % kVecBytes == 0) {
                const int64_t vecs_per_row = row_bytes / kVecBytes;
                auto src = reinterpret_cast<const scale_vec_t*>(my_s_base) + slot * vecs_per_row;
                if (global_scale_out != nullptr) {
                    auto dst = reinterpret_cast<scale_vec_t*>(global_scale_out) + slot * vecs_per_row;
                    for (int64_t v = lid; v < ntok * vecs_per_row; v += lsize)
                        dst[v] = src[v];
                }
                if (permuted_scale_out != nullptr) {
                    auto dst = reinterpret_cast<scale_vec_t*>(permuted_scale_out);
                    // Distribute all token/topk vectors across the work-group.
                    for (int64_t v = lid; v < ntok * topk * vecs_per_row; v += lsize) {
                        const int64_t route = v / vecs_per_row;
                        const int32_t dst_row = scatter_idx_ptr[slot * topk + route];
                        if (dst_row >= 0) {
                            const int64_t column = v % vecs_per_row;
                            dst[static_cast<int64_t>(dst_row) * vecs_per_row + column] = src[(route / topk) * vecs_per_row + column];
                        }
                    }
                }
                return;
            }
            for (int64_t lt = 0; lt < ntok; ++lt) {
                const int64_t gt = slot + lt;
                const int64_t topk_base = gt * topk;
                const scale_elem_t* row = my_s_base + gt * scale_cols;
                if (relay_scale_meta_16b<SCALE_BYTES, true>(row,
                                                            static_cast<scale_elem_t*>(nullptr),
                                                            global_scale_out,
                                                            permuted_scale_out,
                                                            scatter_idx_ptr,
                                                            gt,
                                                            topk_base,
                                                            topk,
                                                            scale_cols,
                                                            false,
                                                            lid,
                                                            lsize))
                    continue;
                if (global_scale_out != nullptr)
                    for (int32_t c = lid; c < scale_cols; c += lsize)
                        global_scale_out[gt * scale_cols + c] = row[c];
                if (permuted_scale_out != nullptr && lid < topk) {
                    const int32_t drow = scatter_idx_ptr[topk_base + lid];
                    if (drow >= 0)
                        for (int32_t c = 0; c < scale_cols; ++c)
                            permuted_scale_out[static_cast<int64_t>(drow) * scale_cols + c] = row[c];
                }
            }
        }
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t chunk = num_tokens_per_rank * hidden;
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        const bool vectorizable = ((reinterpret_cast<uintptr_t>(gather_ptr) | reinterpret_cast<uintptr_t>(remap_ptr) |
                                    reinterpret_cast<uintptr_t>(input_shard_ptr) | static_cast<uintptr_t>(rank_buffers_ptr[right])) %
                                       (VEC_SIZE * sizeof(scalar_t)) ==
                                   0) &&
            (hidden % VEC_SIZE == 0);

        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        scalar_t* right_gather = reinterpret_cast<scalar_t*>(rank_buffers_ptr[right]);

        // Metadata gather-section bases (see RingAllgatherPermutePushKernel).
        float* my_w_base = nullptr;
        float* right_w_base = nullptr;
        scale_elem_t* my_s_base = nullptr;
        scale_elem_t* right_s_base = nullptr;
        if constexpr (HAS_META) {
            const int64_t m = num_tokens_per_rank;
            if (global_topk_weights_out != nullptr && weights_rank_ptrs != nullptr) {
                my_w_base = reinterpret_cast<float*>(weights_rank_ptrs[rank]) - static_cast<int64_t>(rank) * m * topk_storage_stride;
                right_w_base = reinterpret_cast<float*>(weights_rank_ptrs[right]) - static_cast<int64_t>(right) * m * topk_storage_stride;
            }
            if (has_scale && scale_rank_ptrs != nullptr) {
                my_s_base = reinterpret_cast<scale_elem_t*>(scale_rank_ptrs[rank]) - static_cast<int64_t>(rank) * m * scale_cols;
                right_s_base = reinterpret_cast<scale_elem_t*>(scale_rank_ptrs[right]) - static_cast<int64_t>(right) * m * scale_cols;
            }
        }

        auto wait_left = [&](int32_t t, int32_t s) {
            if (t > 0) {
                if (lid == 0) {
                    wait_tag_ge_sg16(my_pad + ((t - 1) * num_slices + s), tag);
                    invalidate_ugm_sys_acquire();
                }
                item.barrier(sycl::access::fence_space::local_space);
            }
        };

        if (wg < push_wgs) {
            const int64_t fwd_tasks = static_cast<int64_t>(world_size - 1) * num_slices;
            for (int64_t i = wg; i < fwd_tasks; i += push_wgs) {
                const int32_t t = static_cast<int32_t>(i / num_slices);
                const int32_t s = static_cast<int32_t>(i % num_slices);
                const int32_t block = (rank - t + world_size) % world_size;
                const int64_t tok0 = static_cast<int64_t>(s) * tokens_per_slice;
                const int64_t ntok = std::min<int64_t>(tokens_per_slice, num_tokens_per_rank - tok0);
                const int64_t off = tok0 * hidden;
                const int64_t cnt = ntok * hidden;
                wait_left(t, s);
                const scalar_t* src = (t == 0 ? input_shard_ptr : gather_ptr + static_cast<int64_t>(block) * chunk) + off;
                scalar_t* dst = right_gather + static_cast<int64_t>(block) * chunk + off;
                scalar_t* own = gather_ptr + static_cast<int64_t>(rank) * chunk + off;
                if (vectorizable) {
                    const int64_t nv = cnt / VEC_SIZE;
                    auto sv = reinterpret_cast<const vec_t*>(src);
                    auto dv = reinterpret_cast<vec_t*>(dst);
                    auto ov = reinterpret_cast<vec_t*>(own);
                    constexpr int U = 4;
                    int64_t v = lid;
                    for (; v + (U - 1) * lsize < nv; v += U * lsize) {
                        vec_t x[U];
#pragma unroll
                        for (int u = 0; u < U; ++u)
                            x[u] = sv[v + u * lsize];
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            if (t == 0)
                                ov[v + u * lsize] = x[u];
                            if (lsc_store)
                                ring_vec_store_remote(&dv[v + u * lsize], x[u], cache_policy);
                            else
                                dv[v + u * lsize] = x[u];
                        }
                    }
                    for (; v < nv; v += lsize) {
                        const vec_t x0 = sv[v];
                        if (t == 0)
                            ov[v] = x0;
                        dv[v] = x0;
                    }
                } else {
                    for (int64_t e = lid; e < cnt; e += lsize) {
                        const scalar_t x0 = src[e];
                        if (t == 0)
                            own[e] = x0;
                        dst[e] = x0;
                    }
                }
                if constexpr (HAS_META)
                    relay_slice_meta(t, block, tok0, ntok, my_w_base, right_w_base, my_s_base, right_s_base, lid, lsize);
                flush_ugm_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0)
                    store_signal_sys<16>(right_pad + (t * num_slices + s), tag);
            }
        } else {
            const int64_t all_tasks = static_cast<int64_t>(world_size) * num_slices;
            for (int64_t i = wg - push_wgs; i < all_tasks; i += perm_wgs) {
                const int32_t t = static_cast<int32_t>(i / num_slices);
                const int32_t s = static_cast<int32_t>(i % num_slices);
                const int32_t block = (rank - t + world_size) % world_size;
                const int64_t tok0 = static_cast<int64_t>(s) * tokens_per_slice;
                const int64_t ntok = std::min<int64_t>(tokens_per_slice, num_tokens_per_rank - tok0);
                wait_left(t, s);
                if constexpr (HAS_META)
                    write_slice_meta(t, block, tok0, ntok, my_w_base, my_s_base, lid, lsize);
                const scalar_t* src = t == 0 ? input_shard_ptr : gather_ptr + static_cast<int64_t>(block) * chunk;
                for (int64_t lt = 0; lt < ntok; ++lt) {
                    const int64_t local_t = tok0 + lt;
                    const int64_t topk_base = (static_cast<int64_t>(block) * num_tokens_per_rank + local_t) * topk;
                    const scalar_t* srow = src + local_t * hidden;
                    if (vectorizable) {
                        auto sv = reinterpret_cast<const vec_t*>(srow);
                        for (int64_t v = lid; v < hidden_vecs; v += lsize) {
                            const vec_t x = sv[v];
                            for (int32_t k = 0; k < topk; ++k) {
                                const int32_t row = scatter_idx_ptr[topk_base + k];
                                if (row >= 0)
                                    reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(row) * hidden)[v] = x;
                            }
                        }
                    } else {
                        for (int64_t e = lid; e < hidden; e += lsize) {
                            const scalar_t x = srow[e];
                            for (int32_t k = 0; k < topk; ++k) {
                                const int32_t row = scatter_idx_ptr[topk_base + k];
                                if (row >= 0)
                                    remap_ptr[static_cast<int64_t>(row) * hidden + e] = x;
                            }
                        }
                    }
                }
            }
        }
    }
};

template <typename scalar_t, int VEC_SIZE, int SCALE_BYTES = 4, int SUBGROUP_SIZE = 32, bool HAS_SCALE = true, bool PARALLEL_SCALE = false>
struct RingAllgatherPermutePullKernel {
    using vec_elem_t = std::conditional_t<sizeof(scalar_t) == 1, uint8_t, std::conditional_t<sizeof(scalar_t) == 2, uint16_t, uint32_t>>;
    using vec_t = sycl::vec<vec_elem_t, VEC_SIZE>;
    using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;

    const scalar_t* input_shard_ptr;
    const int64_t* rank_buffers_ptr;
    const int64_t* signal_pads_ptr;
    scalar_t* gather_ptr;
    scalar_t* remap_ptr;
    const int32_t* scatter_idx_ptr;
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
    const int64_t* weights_rank_ptrs;
    float* global_topk_weights_out;
    int32_t topk_storage_stride;
    const int64_t* scale_rank_ptrs;
    scale_elem_t* global_scale_out;
    scale_elem_t* permuted_scale_out;
    int32_t scale_cols;
    bool has_scale;
    const float* local_weights_ptr;

    inline void copy_and_permute(int32_t block,
                                 const scalar_t* src,
                                 scalar_t* dst,
                                 int64_t token_base,
                                 int64_t token_cnt,
                                 int32_t lid,
                                 int32_t lsize,
                                 bool remote) const {
        const bool vectorizable =
            ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(remap_ptr)) %
                 (VEC_SIZE * sizeof(scalar_t)) ==
             0) &&
            hidden % VEC_SIZE == 0;
        const int64_t hidden_vecs = hidden / VEC_SIZE;
        if (vectorizable) {
            for (int64_t lt = 0; lt < token_cnt; lt += 2) {
                const int64_t local_t0 = token_base + lt;
                const int64_t local_t1 = local_t0 + 1;
                const bool has_t1 = lt + 1 < token_cnt;
                const int64_t gt0 = static_cast<int64_t>(block) * num_tokens_per_rank + local_t0;
                const int64_t gt1 = gt0 + 1;
                auto sv0 = reinterpret_cast<const vec_t*>(src + local_t0 * hidden);
                auto sv1 = reinterpret_cast<const vec_t*>(src + local_t1 * hidden);
                auto dv0 = reinterpret_cast<vec_t*>(dst + local_t0 * hidden);
                auto dv1 = reinterpret_cast<vec_t*>(dst + local_t1 * hidden);
                for (int64_t i = lid; i < hidden_vecs; i += 2 * lsize) {
                    const int64_t i1 = i + lsize;
                    const vec_t value00 = remote ? ring_vec_load_remote(&sv0[i]) : sv0[i];
                    const vec_t value01 = i1 < hidden_vecs ? (remote ? ring_vec_load_remote(&sv0[i1]) : sv0[i1]) : vec_t{};
                    const vec_t value10 = has_t1 ? (remote ? ring_vec_load_remote(&sv1[i]) : sv1[i]) : vec_t{};
                    const vec_t value11 = has_t1 && i1 < hidden_vecs ? (remote ? ring_vec_load_remote(&sv1[i1]) : sv1[i1]) : vec_t{};
                    ring_publish_store(&dv0[i], value00);
                    if (i1 < hidden_vecs)
                        ring_publish_store(&dv0[i1], value01);
                    if (has_t1) {
                        ring_publish_store(&dv1[i], value10);
                        if (i1 < hidden_vecs)
                            ring_publish_store(&dv1[i1], value11);
                    }
                    for (int32_t k = 0; k < topk; ++k) {
                        const int32_t dst_row0 = scatter_idx_ptr[gt0 * topk + k];
                        if (dst_row0 >= 0) {
                            auto remap = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row0) * hidden);
                            remap[i] = value00;
                            if (i1 < hidden_vecs)
                                remap[i1] = value01;
                        }
                        if (has_t1) {
                            const int32_t dst_row1 = scatter_idx_ptr[gt1 * topk + k];
                            if (dst_row1 >= 0) {
                                auto remap = reinterpret_cast<vec_t*>(remap_ptr + static_cast<int64_t>(dst_row1) * hidden);
                                remap[i] = value10;
                                if (i1 < hidden_vecs)
                                    remap[i1] = value11;
                            }
                        }
                    }
                }
            }
        } else {
            for (int64_t lt = 0; lt < token_cnt; ++lt) {
                const int64_t local_t = token_base + lt;
                const int64_t gt = static_cast<int64_t>(block) * num_tokens_per_rank + local_t;
                const scalar_t* s = src + local_t * hidden;
                scalar_t* d = dst + local_t * hidden;
                const int64_t topk_base = gt * topk;
                for (int64_t h = lid; h < hidden; h += lsize) {
                    const scalar_t value = s[h];
                    ring_publish_store(&d[h], value);
                    for (int32_t k = 0; k < topk; ++k) {
                        const int32_t dst_row = scatter_idx_ptr[topk_base + k];
                        if (dst_row >= 0)
                            remap_ptr[static_cast<int64_t>(dst_row) * hidden + h] = value;
                    }
                }
            }
        }
    }

    inline void pull_and_scatter_meta(int32_t block,
                                      const float* src_w,
                                      float* dst_w,
                                      const scale_elem_t* src_s,
                                      scale_elem_t* dst_s,
                                      bool stage_local_weights,
                                      int64_t token_base,
                                      int64_t token_cnt,
                                      int32_t lid,
                                      int32_t lsize) const {
        const int64_t block_base = static_cast<int64_t>(block) * num_tokens_per_rank;
        const int64_t first_token = block_base + token_base;
        if (dst_w != nullptr || global_topk_weights_out != nullptr) {
            for (int64_t i = lid; i < token_cnt * topk_storage_stride; i += lsize) {
                const int64_t token = first_token + i / topk_storage_stride;
                const int32_t k = i % topk_storage_stride;
                if (stage_local_weights && k >= topk)
                    continue;
                const float value =
                    stage_local_weights ? local_weights_ptr[(token - block_base) * topk + k] : src_w[token * topk_storage_stride + k];
                if (dst_w != nullptr)
                    ring_publish_store(&dst_w[token * topk_storage_stride + k], value);
                if (global_topk_weights_out != nullptr && k < topk)
                    global_topk_weights_out[token * topk + k] = value;
            }
        }
        if constexpr (!HAS_SCALE)
            return;
        if (src_s == nullptr)
            return;

        constexpr int32_t kScaleVecBytes = 16;
        const int32_t row_bytes = scale_cols * SCALE_BYTES;
        const uintptr_t pointers = reinterpret_cast<uintptr_t>(src_s) | reinterpret_cast<uintptr_t>(dst_s) |
            reinterpret_cast<uintptr_t>(global_scale_out) | reinterpret_cast<uintptr_t>(permuted_scale_out);
        if (row_bytes % kScaleVecBytes == 0 && pointers % kScaleVecBytes == 0) {
            using scale_vec_t = sycl::vec<uint8_t, kScaleVecBytes>;
            const int32_t vecs_per_row = row_bytes / kScaleVecBytes;
            const auto* source = reinterpret_cast<const scale_vec_t*>(src_s);
            auto* destination = reinterpret_cast<scale_vec_t*>(dst_s);
            auto* global = reinterpret_cast<scale_vec_t*>(global_scale_out);
            auto* permuted = reinterpret_cast<scale_vec_t*>(permuted_scale_out);
            // Batch tokens as well as columns so short scale rows do not
            // serialize one remote read per token on a mostly idle work-group.
            for (int64_t i = lid; i < token_cnt * vecs_per_row; i += lsize) {
                const int64_t token = first_token + i / vecs_per_row;
                const int32_t column = i % vecs_per_row;
                const int64_t offset = token * vecs_per_row + column;
                const scale_vec_t value = block == rank ? source[offset] : ring_vec_load_remote(&source[offset]);
                if (destination != nullptr && src_s != dst_s)
                    ring_publish_store(&destination[offset], value);
                if (global != nullptr)
                    global[offset] = value;
                if (permuted != nullptr) {
                    for (int32_t k = 0; k < topk; ++k) {
                        const int32_t row = scatter_idx_ptr[token * topk + k];
                        if (row >= 0)
                            permuted[static_cast<int64_t>(row) * vecs_per_row + column] = value;
                    }
                }
            }
            return;
        }

        for (int64_t lt = 0; lt < token_cnt; ++lt) {
            const int64_t local_t = token_base + lt;
            const int64_t gt = block_base + local_t;
            const int64_t topk_base = gt * topk;
            if constexpr (HAS_SCALE) {
                scale_elem_t* ds = dst_s != nullptr ? dst_s + gt * scale_cols : nullptr;
                const scale_elem_t* ss = src_s != nullptr ? src_s + gt * scale_cols : nullptr;
                if (ss != nullptr) {
                    if (ds != nullptr && ss != ds) {
                        for (int32_t c = lid; c < scale_cols; c += lsize)
                            ring_publish_store(&ds[c], ss[c]);
                    }
                    if (global_scale_out != nullptr) {
                        for (int32_t c = lid; c < scale_cols; c += lsize)
                            global_scale_out[gt * scale_cols + c] = ss[c];
                    }
                    if (permuted_scale_out != nullptr && lid < topk) {
                        const int32_t dst_row = scatter_idx_ptr[topk_base + lid];
                        if (dst_row >= 0) {
                            scale_elem_t* permuted = permuted_scale_out + static_cast<int64_t>(dst_row) * scale_cols;
                            for (int32_t c = 0; c < scale_cols; ++c)
                                permuted[c] = ss[c];
                        }
                    }
                }
            }
        }
    }

    [[sycl::reqd_sub_group_size(SUBGROUP_SIZE)]] void operator()(sycl::nd_item<1> item) const {
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));
        const int32_t lsize = static_cast<int32_t>(item.get_local_range(0));
        const int64_t token_base = static_cast<int64_t>(wg) * tokens_per_wg;
        int64_t token_cnt = num_tokens_per_rank - token_base;
        if (token_cnt > tokens_per_wg)
            token_cnt = tokens_per_wg;
        if (token_cnt < 0)
            token_cnt = 0;

        const int64_t chunk = num_tokens_per_rank * hidden;
        uint32_t* my_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[rank]);
        uint32_t* right_pad = reinterpret_cast<uint32_t*>(signal_pads_ptr[right]);
        const scalar_t* left_gather = reinterpret_cast<const scalar_t*>(rank_buffers_ptr[left]);

        const bool want_w = global_topk_weights_out != nullptr;
        float* my_w_base = (want_w && weights_rank_ptrs != nullptr)
            ? reinterpret_cast<float*>(weights_rank_ptrs[rank]) - static_cast<int64_t>(rank) * num_tokens_per_rank * topk_storage_stride
            : nullptr;
        const float* left_w_base = (want_w && weights_rank_ptrs != nullptr) ? reinterpret_cast<const float*>(weights_rank_ptrs[left]) -
                static_cast<int64_t>(left) * num_tokens_per_rank * topk_storage_stride
                                                                            : nullptr;
        scale_elem_t* my_s_base = (has_scale && scale_rank_ptrs != nullptr)
            ? reinterpret_cast<scale_elem_t*>(scale_rank_ptrs[rank]) - static_cast<int64_t>(rank) * num_tokens_per_rank * scale_cols
            : nullptr;
        const scale_elem_t* left_s_base = (has_scale && scale_rank_ptrs != nullptr)
            ? reinterpret_cast<const scale_elem_t*>(scale_rank_ptrs[left]) - static_cast<int64_t>(left) * num_tokens_per_rank * scale_cols
            : nullptr;

        scalar_t* own_dst = gather_ptr + static_cast<int64_t>(rank) * chunk;
        copy_and_permute(rank, input_shard_ptr, own_dst, token_base, token_cnt, lid, lsize, false);
        pull_and_scatter_meta(
            rank, my_w_base, my_w_base, my_s_base, my_s_base, local_weights_ptr != nullptr, token_base, token_cnt, lid, lsize);
        if constexpr (HAS_SCALE)
            flush_ugm_sys_release();
        else
            order_publish_stores_sys_release();
        item.barrier(sycl::access::fence_space::local_space);
        if (lid == 0 && world_size > 1)
            store_signal_sys<SUBGROUP_SIZE>(right_pad + wg, tag);

        for (int32_t t = 1; t < world_size; ++t) {
            const int32_t block = (rank - t + world_size) % world_size;
            if (lid == 0)
                wait_eq_sys<SUBGROUP_SIZE>(my_pad + ((t - 1) * num_wg + wg), tag);
            item.barrier(sycl::access::fence_space::local_space);
            invalidate_ugm_sys_acquire();
            scalar_t* dst = gather_ptr + static_cast<int64_t>(block) * chunk;
            copy_and_permute(block, left_gather + static_cast<int64_t>(block) * chunk, dst, token_base, token_cnt, lid, lsize, true);
            pull_and_scatter_meta(block, left_w_base, my_w_base, left_s_base, my_s_base, false, token_base, token_cnt, lid, lsize);
            if (t < world_size - 1) {
                order_publish_stores_sys_release();
                item.barrier(sycl::access::fence_space::local_space);
                if (lid == 0)
                    store_signal_sys<SUBGROUP_SIZE>(right_pad + (t * num_wg + wg), tag);
            }
        }
    }
};

// Deterministic (rank-independent) TOKEN-aligned work-group split.
inline void compute_launch_tokens(
    int64_t num_tokens, int64_t hidden, int64_t threads, int VEC_SIZE, int32_t max_wg, int32_t& num_wg, int64_t& tokens_per_wg) {
    const int64_t chunk = num_tokens * hidden;
    const int64_t per_wg = threads * VEC_SIZE;
    int64_t nwg = (chunk + per_wg - 1) / per_wg;
    if (nwg < 1)
        nwg = 1;
    if (nwg > max_wg)
        nwg = max_wg;
    int64_t tpw = (num_tokens + nwg - 1) / nwg;
    if (tpw < 1)
        tpw = 1;
    nwg = (num_tokens + tpw - 1) / tpw;
    if (nwg < 1)
        nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    tokens_per_wg = tpw;
}

// Extracted, validated pointers for the optional MoE routing-metadata gather
// that the ring kernels fold into the allgather (topk weights + FP8 scale, so
// notify_dispatch only has to produce abs_scatter_idx + global_topk_idx).
// Any subset of {weights, scale} may be requested; unrequested outputs stay
// null.  global_topk_idx is produced by notify_dispatch and is NOT re-gathered.
struct RingMetaPtrs {
    const int64_t* weights_rank_ptrs = nullptr;
    float* global_topk_weights = nullptr;
    int32_t topk_storage_stride = 0;
    const int64_t* scale_rank_ptrs = nullptr;
    // Scale pointers are stored as void* to allow both fp32 (SCALE_BYTES=4)
    // and float8_e8m0fnu (SCALE_BYTES=1) scales.  scale_elem_bytes selects the
    // kernel template instantiation at launch time.
    void* global_scale = nullptr;
    void* permuted_scale = nullptr;
    int32_t scale_cols = 0;
    int32_t scale_elem_bytes = 0;
    bool has_scale = false;
};

inline RingMetaPtrs extract_ring_meta(const char* who,
                                      int64_t num_tokens,
                                      int64_t topk,
                                      int64_t remap_rows,
                                      int64_t world_size,
                                      const std::optional<at::Tensor>& weights_rank_ptrs,
                                      const std::optional<at::Tensor>& global_topk_weights,
                                      int64_t topk_storage_stride,
                                      const std::optional<at::Tensor>& scale_rank_ptrs,
                                      const std::optional<at::Tensor>& global_scale,
                                      const std::optional<at::Tensor>& permuted_scale,
                                      int64_t scale_cols) {
    RingMetaPtrs m;
    if (global_topk_weights.has_value()) {
        TORCH_CHECK(weights_rank_ptrs.has_value(), who, ": global_topk_weights requires weights_rank_ptrs");
        TORCH_CHECK(
            weights_rank_ptrs->dim() == 1 && weights_rank_ptrs->size(0) == world_size && weights_rank_ptrs->scalar_type() == at::kLong,
            who,
            ": weights_rank_ptrs must be int64[world_size]");
        TORCH_CHECK(global_topk_weights->scalar_type() == at::kFloat && global_topk_weights->is_contiguous() &&
                        global_topk_weights->numel() == num_tokens * topk,
                    who,
                    ": global_topk_weights must be contiguous float[num_tokens*topk]");
        TORCH_CHECK(topk_storage_stride >= topk, who, ": topk_storage_stride must be >= topk");
        m.weights_rank_ptrs = weights_rank_ptrs->data_ptr<int64_t>();
        m.global_topk_weights = global_topk_weights->data_ptr<float>();
        m.topk_storage_stride = static_cast<int32_t>(topk_storage_stride);
    }
    if (scale_rank_ptrs.has_value() && scale_cols > 0 && (global_scale.has_value() || permuted_scale.has_value())) {
        TORCH_CHECK(scale_rank_ptrs->dim() == 1 && scale_rank_ptrs->size(0) == world_size && scale_rank_ptrs->scalar_type() == at::kLong,
                    who,
                    ": scale_rank_ptrs must be int64[world_size]");
        m.scale_rank_ptrs = scale_rank_ptrs->data_ptr<int64_t>();
        m.scale_cols = static_cast<int32_t>(scale_cols);
        m.has_scale = true;
        // Determine scale element width from whichever output tensor is present.
        auto check_scale_dtype = [&](at::ScalarType st) {
            TORCH_CHECK(st == at::kFloat || st == at::kFloat8_e8m0fnu, who, ": scale dtype must be float32 or float8_e8m0fnu");
            return c10::elementSize(st);
        };
        if (global_scale.has_value()) {
            m.scale_elem_bytes = static_cast<int32_t>(check_scale_dtype(global_scale->scalar_type()));
            TORCH_CHECK(global_scale->is_contiguous() && global_scale->size(0) == num_tokens && global_scale->size(1) == scale_cols,
                        who,
                        ": global_scale must be contiguous [num_tokens, scale_cols]");
            m.global_scale = global_scale->data_ptr();
        }
        if (permuted_scale.has_value()) {
            const int32_t eb = static_cast<int32_t>(check_scale_dtype(permuted_scale->scalar_type()));
            if (m.scale_elem_bytes != 0) {
                TORCH_CHECK(eb == m.scale_elem_bytes, who, ": global_scale and permuted_scale must have the same dtype");
            } else {
                m.scale_elem_bytes = eb;
            }
            TORCH_CHECK(permuted_scale->is_contiguous() && permuted_scale->size(0) == remap_rows && permuted_scale->size(1) == scale_cols,
                        who,
                        ": permuted_scale must be contiguous [remap_rows, scale_cols]");
            m.permuted_scale = permuted_scale->data_ptr();
        }
    }
    return m;
}

}  // namespace

// Push-based ring allgather + permute.
at::Tensor ring_allgather_permute_push(const at::Tensor& input_shard,
                                       const at::Tensor& rank_buffers_ptr,
                                       const at::Tensor& signal_pads_ptr,
                                       at::Tensor gather_output,
                                       at::Tensor remap_output,
                                       const at::Tensor& scatter_idx,
                                       int64_t rank,
                                       int64_t world_size,
                                       int64_t iteration,
                                       const std::optional<at::Tensor>& weights_rank_ptrs = std::nullopt,
                                       const std::optional<at::Tensor>& global_topk_weights = std::nullopt,
                                       int64_t topk_storage_stride = 0,
                                       const std::optional<at::Tensor>& scale_rank_ptrs = std::nullopt,
                                       const std::optional<at::Tensor>& global_scale = std::nullopt,
                                       const std::optional<at::Tensor>& permuted_scale = std::nullopt,
                                       int64_t scale_cols = 0,
                                       const std::optional<at::Tensor>& local_weights = std::nullopt) {
    TORCH_CHECK(input_shard.dim() == 2 && input_shard.is_contiguous());
    TORCH_CHECK(gather_output.dim() == 1 && gather_output.is_contiguous());
    TORCH_CHECK(remap_output.dim() == 2 && remap_output.is_contiguous());
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size && rank_buffers_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size && signal_pads_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous());
    TORCH_CHECK(rank >= 0 && rank < world_size);
    TORCH_CHECK(input_shard.scalar_type() == gather_output.scalar_type() && input_shard.scalar_type() == remap_output.scalar_type(),
                "ring_allgather_permute_push: input/gather/remap must have same dtype");
    TORCH_CHECK(iteration > 0);

    const int64_t num_tokens_per_rank = input_shard.size(0);
    const int64_t hidden = input_shard.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;
    TORCH_CHECK(gather_output.numel() == chunk * world_size);
    TORCH_CHECK(remap_output.size(1) == hidden);
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size);
    if (chunk == 0) {
        return remap_output;
    }

    c10::Device device(c10::DeviceType::XPU, remap_output.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    const int32_t right = (r + 1) % ws;
    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    const uint32_t tag = static_cast<uint32_t>(iteration);

    const RingMetaPtrs meta = extract_ring_meta("ring_allgather_permute_push",
                                                num_tokens_per_rank * world_size,
                                                topk,
                                                remap_output.size(0),
                                                world_size,
                                                weights_rank_ptrs,
                                                global_topk_weights,
                                                topk_storage_stride,
                                                scale_rank_ptrs,
                                                global_scale,
                                                permuted_scale,
                                                scale_cols);

    constexpr int64_t threads = 256;

    // Validate and extract local_weights pointer for fused staging.
    const float* local_weights_raw = nullptr;
    if (local_weights.has_value()) {
        TORCH_CHECK(local_weights->scalar_type() == at::kFloat && local_weights->is_contiguous() &&
                        local_weights->size(0) == num_tokens_per_rank && local_weights->size(1) == topk,
                    "ring_allgather_permute_push: local_weights must be contiguous "
                    "float[num_tokens_per_rank, topk]");
        TORCH_CHECK(meta.weights_rank_ptrs != nullptr,
                    "ring_allgather_permute_push: local_weights requires "
                    "weights_rank_ptrs to be provided for relay chain");
        local_weights_raw = local_weights->data_ptr<float>();
    }
    auto launch_typed = [&](auto* scalar_tag) {
        using scalar_t = std::remove_pointer_t<decltype(scalar_tag)>;
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        int32_t num_wg = 1;
        int64_t tokens_per_wg = num_tokens_per_rank;
        const int64_t bytes_per_token = hidden * static_cast<int64_t>(sizeof(scalar_t));
        compute_launch_tokens(num_tokens_per_rank,
                              hidden,
                              threads,
                              VEC_SIZE,
                              deep_symm::moe_tp::ring_allgather_permute_push_max_wg_runtime(bytes_per_token),
                              num_wg,
                              tokens_per_wg);

        // LSC L1WB_L3WB store on the remote forward write helps only when comm
        // volume is high (many ring hops). At low world_size the push kernel is
        // dominated by local topk scatter writes, so gate it on world_size.
        // Override with RING_AGP_LSC=0/1.
        bool lsc_store = ws > 4;
        if (const char* e = std::getenv("RING_AGP_LSC")) {
            lsc_store = (e[0] != '0');
        }
        const int32_t cache_policy = deep_symm::moe_tp::moe_tp_push_cache_policy();

        // Decoupled forward/permute path; routing metadata (weights/scale) rides the slice flags.
        const bool no_meta = meta.weights_rank_ptrs == nullptr && meta.global_topk_weights == nullptr && meta.scale_rank_ptrs == nullptr &&
            meta.global_scale == nullptr && meta.permuted_scale == nullptr && local_weights_raw == nullptr;
        if (deep_symm::moe_tp::read_nonnegative_env_or("RING_AGP_DECOUPLED", 1) != 0) {
            // Tuned defaults: 4 ranks 8/24 WGs with 256 slices, 8 ranks 12/20 WGs with 64 slices.
            const bool small_ring = ws <= 4;
            // Small tokens (e.g. MXFP4, 2KB) with metadata are permute-bound at 8 ranks: shift WGs to permuters.
            const bool permute_heavy = !small_ring && !no_meta && bytes_per_token <= 2048;
            const int32_t push_wgs = static_cast<int32_t>(
                deep_symm::moe_tp::read_nonnegative_env_or("RING_AGP_PUSH_WGS", small_ring ? 8 : (permute_heavy ? 6 : 12)));
            const int32_t perm_wgs = static_cast<int32_t>(
                deep_symm::moe_tp::read_nonnegative_env_or("RING_AGP_PERM_WGS", small_ring ? 24 : (permute_heavy ? 26 : 20)));
            const int64_t wg_size = deep_symm::moe_tp::read_nonnegative_env_or("RING_AGP_WG_SIZE", 256);
            // The permute-heavy case is fastest at ~32 tokens per slice (capped at 64 slices).
            int64_t default_slices = small_ring ? 256 : (permute_heavy ? std::min<int64_t>(64, (num_tokens_per_rank + 31) / 32) : 64);
            // Keep byte-scale dispatch slices near 16 tokens as shards grow.
            if (ws == 8 && sizeof(scalar_t) == 1 && meta.has_scale && meta.scale_elem_bytes == 1 && bytes_per_token > 2048 &&
                bytes_per_token <= 4096) {
                default_slices = std::max<int64_t>(default_slices, (num_tokens_per_rank + 15) / 16);
            }
            int64_t slices = deep_symm::moe_tp::read_nonnegative_env_or("RING_AGP_SLICES", default_slices);
            slices = std::max<int64_t>(
                1, std::min<int64_t>(slices, std::min<int64_t>(num_tokens_per_rank, 1024 / std::max<int32_t>(1, ws - 1))));
            const int64_t tps = (num_tokens_per_rank + slices - 1) / slices;
            const int32_t eff_slices = static_cast<int32_t>((num_tokens_per_rank + tps - 1) / tps);
            // Streaming L1 stores are faster for the permute scatter; MOE_TP_PUSH_STORE still overrides.
            const int32_t decoupled_cache_policy =
                std::getenv("MOE_TP_PUSH_STORE") != nullptr ? cache_policy : deep_symm::moe_tp::kMoeTpCachePolicyL1StL3Wb;
            auto launch_decoupled = [&](auto scale_bytes_ic, auto has_meta_ic) {
                constexpr int SCALE_BYTES = decltype(scale_bytes_ic)::value;
                constexpr bool HAS_META = decltype(has_meta_ic)::value;
                using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
                using kernel_t = RingAllgatherPermuteDecoupledKernel<scalar_t, VEC_SIZE, SCALE_BYTES, HAS_META>;
                auto kfn = kernel_t{static_cast<const scalar_t*>(input_shard.data_ptr()),
                                    rank_buffers_ptr.data_ptr<int64_t>(),
                                    signal_pads_ptr.data_ptr<int64_t>(),
                                    static_cast<scalar_t*>(gather_output.data_ptr()),
                                    static_cast<scalar_t*>(remap_output.data_ptr()),
                                    scatter_idx.data_ptr<int32_t>(),
                                    hidden,
                                    num_tokens_per_rank,
                                    tps,
                                    eff_slices,
                                    topk,
                                    r,
                                    ws,
                                    right,
                                    std::max<int32_t>(push_wgs, 1),
                                    std::max<int32_t>(perm_wgs, 1),
                                    tag,
                                    lsc_store,
                                    decoupled_cache_policy};
                if constexpr (HAS_META) {
                    kfn.weights_rank_ptrs = meta.weights_rank_ptrs;
                    kfn.global_topk_weights_out = meta.global_topk_weights;
                    kfn.topk_storage_stride = meta.topk_storage_stride;
                    kfn.scale_rank_ptrs = meta.scale_rank_ptrs;
                    kfn.global_scale_out = static_cast<scale_elem_t*>(meta.global_scale);
                    kfn.permuted_scale_out = static_cast<scale_elem_t*>(meta.permuted_scale);
                    kfn.scale_cols = meta.scale_cols;
                    kfn.has_scale = meta.has_scale;
                    kfn.local_weights_ptr = local_weights_raw;
                }
                sycl_kernel_submit(
                    sycl::range<1>(static_cast<size_t>(kfn.push_wgs + kfn.perm_wgs) * wg_size), sycl::range<1>(wg_size), queue, kfn);
            };
            if (no_meta) {
                launch_decoupled(std::integral_constant<int, 4>{}, std::false_type{});
            } else if (meta.has_scale && meta.scale_elem_bytes == 1) {
                launch_decoupled(std::integral_constant<int, 1>{}, std::true_type{});
            } else {
                launch_decoupled(std::integral_constant<int, 4>{}, std::true_type{});
            }
            return;
        }
        // Scale element width dispatches the kernel template: fp32 -> 4, e8m0 -> 1.
        // When has_scale is false the choice is inert; default to 4.
        const int32_t scale_bytes = meta.has_scale ? meta.scale_elem_bytes : 4;
        auto launch = [&](auto scale_bytes_ic) {
            constexpr int SCALE_BYTES = decltype(scale_bytes_ic)::value;
            using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
            using kernel_t = RingAllgatherPermutePushKernel<scalar_t, VEC_SIZE, SCALE_BYTES>;
            auto kfn = kernel_t{static_cast<const scalar_t*>(input_shard.data_ptr()),
                                rank_buffers_ptr.data_ptr<int64_t>(),
                                signal_pads_ptr.data_ptr<int64_t>(),
                                static_cast<scalar_t*>(gather_output.data_ptr()),
                                static_cast<scalar_t*>(remap_output.data_ptr()),
                                scatter_idx.data_ptr<int32_t>(),
                                hidden,
                                num_tokens_per_rank,
                                tokens_per_wg,
                                topk,
                                r,
                                ws,
                                right,
                                num_wg,
                                tag,
                                lsc_store,
                                cache_policy,
                                meta.weights_rank_ptrs,
                                meta.global_topk_weights,
                                meta.topk_storage_stride,
                                meta.scale_rank_ptrs,
                                static_cast<scale_elem_t*>(meta.global_scale),
                                static_cast<scale_elem_t*>(meta.permuted_scale),
                                meta.scale_cols,
                                meta.has_scale,
                                local_weights_raw};
            sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);
        };
        if (scale_bytes == 1) {
            launch(std::integral_constant<int, 1>{});
        } else {
            launch(std::integral_constant<int, 4>{});
        }
    };

    if (remap_output.scalar_type() == at::kFloat4_e2m1fn_x2) {
        AT_DISPATCH_SWITCH(remap_output.scalar_type(), "ring_allgather_permute_push_fp4", AT_DISPATCH_CASE(at::kFloat4_e2m1fn_x2, [&]() {
                               launch_typed(static_cast<scalar_t*>(nullptr));
                           }));
    } else {
        AT_DISPATCH_NON_FP4_PERMUTE_DTYPES(
            remap_output.scalar_type(), "ring_allgather_permute_push", [&]() { launch_typed(static_cast<scalar_t*>(nullptr)); });
    }

    return remap_output;
}

at::Tensor ring_allgather_permute_pull(const at::Tensor& input_shard,
                                       const at::Tensor& rank_buffers_ptr,
                                       const at::Tensor& signal_pads_ptr,
                                       at::Tensor gather_output,
                                       at::Tensor remap_output,
                                       const at::Tensor& scatter_idx,
                                       int64_t rank,
                                       int64_t world_size,
                                       int64_t iteration,
                                       const std::optional<at::Tensor>& weights_rank_ptrs = std::nullopt,
                                       const std::optional<at::Tensor>& global_topk_weights = std::nullopt,
                                       int64_t topk_storage_stride = 0,
                                       const std::optional<at::Tensor>& scale_rank_ptrs = std::nullopt,
                                       const std::optional<at::Tensor>& global_scale = std::nullopt,
                                       const std::optional<at::Tensor>& permuted_scale = std::nullopt,
                                       int64_t scale_cols = 0,
                                       const std::optional<at::Tensor>& local_weights = std::nullopt) {
    TORCH_CHECK(input_shard.dim() == 2 && input_shard.is_contiguous());
    TORCH_CHECK(gather_output.dim() == 1 && gather_output.is_contiguous());
    TORCH_CHECK(remap_output.dim() == 2 && remap_output.is_contiguous());
    TORCH_CHECK(rank_buffers_ptr.dim() == 1 && rank_buffers_ptr.size(0) == world_size && rank_buffers_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(signal_pads_ptr.dim() == 1 && signal_pads_ptr.size(0) == world_size && signal_pads_ptr.scalar_type() == at::kLong);
    TORCH_CHECK(scatter_idx.dim() == 2 && scatter_idx.scalar_type() == at::kInt && scatter_idx.is_contiguous());
    TORCH_CHECK(rank >= 0 && rank < world_size && iteration > 0);
    TORCH_CHECK(input_shard.scalar_type() == gather_output.scalar_type() && input_shard.scalar_type() == remap_output.scalar_type(),
                "ring_allgather_permute_pull: input/gather/remap dtype mismatch");

    const int64_t num_tokens_per_rank = input_shard.size(0);
    const int64_t hidden = input_shard.size(1);
    const int64_t chunk = num_tokens_per_rank * hidden;
    TORCH_CHECK(gather_output.numel() == chunk * world_size);
    TORCH_CHECK(remap_output.size(1) == hidden);
    TORCH_CHECK(scatter_idx.size(0) == num_tokens_per_rank * world_size);
    if (chunk == 0)
        return remap_output;

    c10::DeviceGuard guard(c10::Device(c10::DeviceType::XPU, remap_output.device().index()));
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const int32_t ws = static_cast<int32_t>(world_size);
    const int32_t r = static_cast<int32_t>(rank);
    const int32_t topk = static_cast<int32_t>(scatter_idx.size(1));
    const RingMetaPtrs meta = extract_ring_meta("ring_allgather_permute_pull",
                                                num_tokens_per_rank * world_size,
                                                topk,
                                                remap_output.size(0),
                                                world_size,
                                                weights_rank_ptrs,
                                                global_topk_weights,
                                                topk_storage_stride,
                                                scale_rank_ptrs,
                                                global_scale,
                                                permuted_scale,
                                                scale_cols);
    const float* local_weights_raw = nullptr;
    if (local_weights.has_value()) {
        TORCH_CHECK(local_weights->scalar_type() == at::kFloat && local_weights->is_contiguous() &&
                        local_weights->size(0) == num_tokens_per_rank && local_weights->size(1) == topk,
                    "ring_allgather_permute_pull: local_weights must be contiguous float[num_tokens_per_rank, topk]");
        TORCH_CHECK(meta.weights_rank_ptrs != nullptr, "ring_allgather_permute_pull: local_weights requires weights_rank_ptrs");
        local_weights_raw = local_weights->data_ptr<float>();
    }

    auto launch_typed = [&](auto* scalar_tag) {
        using scalar_t = std::remove_pointer_t<decltype(scalar_tag)>;
        constexpr int VEC_SIZE = 16 / sizeof(scalar_t);
        const bool high_scale_workload = meta.has_scale && meta.scale_cols >= deep_symm::moe_tp::kRingPullHighScaleCols;
        const bool dense_float_scale = high_scale_workload && meta.scale_elem_bytes == 4;
        const bool large_workgroup = high_scale_workload && remap_output.scalar_type() != at::kFloat4_e2m1fn_x2;
        const int32_t subgroup_size = deep_symm::moe_tp::ring_allgather_permute_pull_subgroup_size_runtime(dense_float_scale);
        const bool use_simd16 = subgroup_size == 16;
        const int64_t threads = subgroup_size * deep_symm::moe_tp::ring_allgather_permute_pull_subgroups_per_wg_runtime(large_workgroup);
        int32_t num_wg = 1;
        int64_t tokens_per_wg = num_tokens_per_rank;
        compute_launch_tokens(num_tokens_per_rank,
                              hidden,
                              threads,
                              VEC_SIZE,
                              deep_symm::moe_tp::ring_allgather_permute_pull_max_wg_runtime(),
                              num_wg,
                              tokens_per_wg);
        const int32_t scale_bytes = meta.has_scale ? meta.scale_elem_bytes : 4;
        auto launch = [&](auto scale_bytes_ic, auto subgroup_size_ic, auto has_scale_ic, auto parallel_scale_ic) {
            constexpr int SCALE_BYTES = decltype(scale_bytes_ic)::value;
            constexpr int SUBGROUP_SIZE = decltype(subgroup_size_ic)::value;
            constexpr bool HAS_SCALE = decltype(has_scale_ic)::value;
            constexpr bool PARALLEL_SCALE = decltype(parallel_scale_ic)::value;
            using scale_elem_t = std::conditional_t<SCALE_BYTES == 1, uint8_t, uint32_t>;
            auto kfn = RingAllgatherPermutePullKernel<scalar_t, VEC_SIZE, SCALE_BYTES, SUBGROUP_SIZE, HAS_SCALE, PARALLEL_SCALE>{
                static_cast<const scalar_t*>(input_shard.data_ptr()),
                rank_buffers_ptr.data_ptr<int64_t>(),
                signal_pads_ptr.data_ptr<int64_t>(),
                static_cast<scalar_t*>(gather_output.data_ptr()),
                static_cast<scalar_t*>(remap_output.data_ptr()),
                scatter_idx.data_ptr<int32_t>(),
                hidden,
                num_tokens_per_rank,
                tokens_per_wg,
                topk,
                r,
                ws,
                (r - 1 + ws) % ws,
                (r + 1) % ws,
                num_wg,
                static_cast<uint32_t>(iteration),
                meta.weights_rank_ptrs,
                meta.global_topk_weights,
                meta.topk_storage_stride,
                meta.scale_rank_ptrs,
                static_cast<scale_elem_t*>(meta.global_scale),
                static_cast<scale_elem_t*>(meta.permuted_scale),
                meta.scale_cols,
                meta.has_scale,
                local_weights_raw};
            sycl_kernel_submit(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads), queue, kfn);
        };
        auto launch_scale = [&](auto scale_bytes_ic, auto subgroup_size_ic) {
            if (meta.has_scale) {
                launch(scale_bytes_ic, subgroup_size_ic, std::true_type{}, std::true_type{});
            } else {
                launch(scale_bytes_ic, subgroup_size_ic, std::false_type{}, std::false_type{});
            }
        };
        if (scale_bytes == 1) {
            if (use_simd16)
                launch_scale(std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{});
            else
                launch_scale(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_simd16)
                launch_scale(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{});
            else
                launch_scale(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{});
        }
    };

    if (remap_output.scalar_type() == at::kFloat4_e2m1fn_x2) {
        AT_DISPATCH_SWITCH(remap_output.scalar_type(), "ring_allgather_permute_pull_fp4", AT_DISPATCH_CASE(at::kFloat4_e2m1fn_x2, [&]() {
                               launch_typed(static_cast<scalar_t*>(nullptr));
                           }));
    } else {
        AT_DISPATCH_NON_FP4_PERMUTE_DTYPES(
            remap_output.scalar_type(), "ring_allgather_permute_pull", [&]() { launch_typed(static_cast<scalar_t*>(nullptr)); });
    }
    return remap_output;
}

at::Tensor ring_allgather_permute(const at::Tensor& input_shard,
                                  const at::Tensor& rank_buffers_ptr,
                                  const at::Tensor& signal_pads_ptr,
                                  at::Tensor gather_output,
                                  at::Tensor remap_output,
                                  const at::Tensor& scatter_idx,
                                  int64_t rank,
                                  int64_t world_size,
                                  int64_t iteration,
                                  const std::optional<at::Tensor>& weights_rank_ptrs,
                                  const std::optional<at::Tensor>& global_topk_weights,
                                  int64_t topk_storage_stride,
                                  const std::optional<at::Tensor>& scale_rank_ptrs,
                                  const std::optional<at::Tensor>& global_scale,
                                  const std::optional<at::Tensor>& permuted_scale,
                                  int64_t scale_cols,
                                  const std::optional<at::Tensor>& local_weights,
                                  const std::string& algorithm) {
    TORCH_CHECK(
        algorithm == "push" || algorithm == "pull", "ring_allgather_permute: algorithm must be 'push' or 'pull', got '", algorithm, "'");
    if (algorithm == "pull") {
        return ring_allgather_permute_pull(input_shard,
                                           rank_buffers_ptr,
                                           signal_pads_ptr,
                                           gather_output,
                                           remap_output,
                                           scatter_idx,
                                           rank,
                                           world_size,
                                           iteration,
                                           weights_rank_ptrs,
                                           global_topk_weights,
                                           topk_storage_stride,
                                           scale_rank_ptrs,
                                           global_scale,
                                           permuted_scale,
                                           scale_cols,
                                           local_weights);
    }
    return ring_allgather_permute_push(input_shard,
                                       rank_buffers_ptr,
                                       signal_pads_ptr,
                                       gather_output,
                                       remap_output,
                                       scatter_idx,
                                       rank,
                                       world_size,
                                       iteration,
                                       weights_rank_ptrs,
                                       global_topk_weights,
                                       topk_storage_stride,
                                       scale_rank_ptrs,
                                       global_scale,
                                       permuted_scale,
                                       scale_cols,
                                       local_weights);
}

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def(
        "ring_allgather_permute(Tensor input_shard, Tensor rank_buffers_ptr, "
        "Tensor signal_pads_ptr, Tensor(a!) gather_output, Tensor(b!) remap_output, "
        "Tensor scatter_idx, int rank, int world_size, int iteration, "
        "Tensor? weights_rank_ptrs=None, "
        "Tensor(d!)? global_topk_weights=None, "
        "int topk_storage_stride=0, Tensor? scale_rank_ptrs=None, "
        "Tensor(e!)? global_scale=None, Tensor(f!)? permuted_scale=None, "
        "int scale_cols=0, Tensor? local_weights=None, str algorithm='push') -> Tensor(b!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("ring_allgather_permute", ring_allgather_permute);
}
