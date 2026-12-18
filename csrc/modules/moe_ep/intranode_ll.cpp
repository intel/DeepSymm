#include <c10/util/Float8_e4m3fn.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "api.hpp"
#include "configs.h"
#include "utils.hpp"

// ============================================================================
// INTRANODE low-latency dispatch & combine.
//
// Single-node sibling of csrc/deep_ep/internode_ll.cpp: same work-group
// geometry, send-side token split, and vectorized combine reduce, but no
// iSHMEM/RDMA -- every rank-to-rank transfer is a direct PCIe P2P store from
// the EUs into the peer's Level-Zero-IPC-mapped buffer (no QPs/doorbells/CQE
// polling). The symmetric heap is the DeepEP PCIe buffer: each rank allocates
// an identically-laid-out block and imports peers' blocks, so a peer address
// is `peer_base[pe] + (local_addr - local_base)` (see `ill_peer_ptr`).
//
// NO ARRIVAL FLAGS: internode needs per-channel flags because an iSHMEM
// payload spans many QPs with no global completion event. PCIe writes are
// posted stores from this rank's own EUs, so a producer-side flush
// (`lsc_fence.ugm.evict.sysrel`) plus one cross-rank rendezvous
// (`ill_barrier`) replaces all per-channel flags.
//
// Kernels: Dispatch -- (1) ILLDispatchSendKernel casts/copies into `rdma_x`,
// P2P-stores into each top-k expert's slot + per-expert token count;
// ** ill_barrier **; (2) ILLDispatchRecvKernel reads landed counts and copies
// payload/scales into packed receive buffers, no polling.
// Combine -- (3) ILLCombineSendKernel P2P-stores each expert row back to its
// original token slot; ** ill_barrier **; (4) ILLCombineReduceKernel does the
// grid-strided weighted top-k reduce.
//
// Synchronization: the kernel boundary (1/2 vs 3/4) replaces CUDA's grid
// sync. `ill_barrier` does flush -> rendezvous -> invalidate across ranks,
// since GPU L2 is not coherent with inbound PCIe P2P writes on BMG. Dispatch
// counts are double-buffered by call parity so a late peer can't see a
// clobbered count.
//
// DEEP_EP_LL_* tuning knobs are shared with internode (same names/meanings),
// except the flag-protocol knobs which don't exist here.
// ============================================================================

namespace deep_ep {
namespace intranode_ll {
namespace {

class ICleanLowLatencyBufferKernel;
class IUpdateMaskBufferKernel;
class IQueryMaskBufferKernel;
class ICleanMaskBufferKernel;

// Tier-1 multi-work-group low-latency kernels (multi-WG grid + sub-group
// collectives).
class ILLDispatchSendKernel;
class ILLDispatchRecvKernel;
class ILLCombineSendKernel;
class ILLCombineReduceKernel;

// CUDA-parity unified per-token message: [int4 header (src_idx + 3 reserved)]
// [payload (fp8 | bf16)] [fp8 scale_inv floats]. Sized at the bf16 max so one
// allocation serves both dtypes.
inline size_t ll_num_bytes_per_msg(int hidden) {
    const int num_scales = (hidden % 128 == 0) ? hidden / 128 : 0;
    const size_t bf16 = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    const size_t fp8 = static_cast<size_t>(hidden) + static_cast<size_t>(num_scales) * sizeof(float);
    return sizeof(int) * 4 + std::max(bf16, fp8);
}

struct LowLatencyLayout {
    size_t combine_data_bytes;
    size_t combine_flag_bytes;  // unused (legacy flag region, kept for size parity); see ill_barrier.
    size_t mask_bytes;

    // Dispatch unified-message regions (CUDA rdma_recv_x / rdma_x / rdma_recv_count).
    size_t dispatch_data_offset;   // rdma_recv_x: num_dispatch_slots * num_bytes_per_msg
    size_t rdma_x_offset;          // rdma_x    : num_max_dispatch_tokens * num_bytes_per_msg (send staging)
    size_t dispatch_count_offset;  // rdma_recv_count: num_local_experts*num_ranks*2 longs (per-parity counts)
    // Combine staging/regions (unchanged; still per-hidden-row arrays).
    size_t send_data_offset;
    size_t send_count_offset;
    size_t combine_data_offset;
    size_t combine_flag_offset;
    size_t mask_offset;
    size_t sync_offset;
    size_t slot_counter_offset;  // num_experts ints: CUDA atomic_counter_per_expert.
    size_t total_bytes;
};

inline LowLatencyLayout make_layout(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts) {
    const int num_local_experts = num_experts / num_ranks;
    LowLatencyLayout l{};
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    const size_t msg_bytes = ll_num_bytes_per_msg(hidden);
    const size_t num_dispatch_slots = static_cast<size_t>(num_local_experts) * num_ranks * num_max_dispatch_tokens_per_rank;
    const size_t num_send_slots = static_cast<size_t>(num_ranks) * num_local_experts * num_max_dispatch_tokens_per_rank;
    const size_t num_combine_slots = static_cast<size_t>(num_experts) * num_max_dispatch_tokens_per_rank;
    l.combine_data_bytes = num_combine_slots * hidden_bytes;
    l.combine_flag_bytes = static_cast<size_t>(num_experts) * 2 * sizeof(long);
    l.mask_bytes = static_cast<size_t>(num_ranks) * sizeof(int);

    size_t offset = 0;
    auto add = [&](size_t bytes) {
        const size_t old = offset;
        offset = align_up<size_t>(offset + bytes, NUM_BUFFER_ALIGNMENT_BYTES);
        return old;
    };
    // --- Dispatch unified-message regions (CUDA rdma_recv_x / rdma_x / rdma_recv_count).
    // rdma_recv_x: per (local_expert, src_rank, slot) message received from peers.
    l.dispatch_data_offset = add(num_dispatch_slots * msg_bytes);
    // rdma_x: per LOCAL token message staging (cast+packed, then put per (token,expert)).
    l.rdma_x_offset = add(static_cast<size_t>(num_max_dispatch_tokens_per_rank) * msg_bytes);
    // rdma_recv_count: per-(local_expert, src_rank) count pushed by the source rank's
    // send kernel, double-buffered by call parity: (le*num_ranks+src)*2 + p. Ordinary
    // data, not a flag -- `ill_barrier` makes it readable.
    l.dispatch_count_offset = add(static_cast<size_t>(num_local_experts) * num_ranks * 2 * sizeof(long));
    // --- Combine staging/regions (unchanged from the validated combine path).
    l.send_data_offset = add(num_send_slots * hidden_bytes);
    l.send_count_offset = add(static_cast<size_t>(num_ranks) * num_local_experts * sizeof(int));
    l.combine_data_offset = add(l.combine_data_bytes);
    l.combine_flag_offset = add(l.combine_flag_bytes);
    l.mask_offset = add(l.mask_bytes);
    l.sync_offset = add(static_cast<size_t>(num_ranks) * sizeof(int));
    // Per-expert global atomic slot counter (CUDA atomic_counter_per_expert), num_experts ints.
    l.slot_counter_offset = add(static_cast<size_t>(num_experts) * sizeof(int));
    l.total_bytes = offset;
    return l;
}

inline uint64_t pack_range(int count, int begin) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(begin)) << 32) | static_cast<uint32_t>(count);
}

inline void unpack_range(int64_t packed, int& count, int& begin) {
    uint64_t u = static_cast<uint64_t>(packed);
    count = static_cast<int>(u & 0xffffffffu);
    begin = static_cast<int>(u >> 32);
}

inline bool ll_rank_masked(int* mask_buffer_ptr, int rank) {
    return mask_buffer_ptr != nullptr && plain_load(mask_buffer_ptr + rank) != 0;
}

inline sycl::ext::oneapi::bfloat16 bf16_from_float(float value) {
    return sycl::ext::oneapi::bfloat16(value);
}

inline uint8_t ue8m0_from_float(float value) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(value);
    return static_cast<uint8_t>(bits >> 23);
}

// Work-group sizing for the LL dispatch/combine kernels. Grid is num_experts
// WGs; a 1024-work-item WG over-subscribes once num_experts exceeds the
// compute-unit count. Keep 32 warps while it fits, drop to 8 otherwise.
// DEEP_EP_LL_NUM_WARPS overrides; requires num_warps > num_topk (and > 1).
inline int ll_num_warps(int num_topk, int num_experts, int num_device_sms) {
    int w;
    const char* env = std::getenv("DEEP_EP_LL_NUM_WARPS");
    if (env != nullptr && env[0] != '\0' && std::atoi(env) > 0) {
        w = std::atoi(env);
    } else if (num_device_sms <= 0 || num_experts <= num_device_sms) {
        w = 32;
    } else {
        w = 8;
    }
    // Round DOWN to a power of two, then honour num_topk + 1 <= num_warps and the [2,32] range.
    int p = 1;
    while ((p << 1) <= w)
        p <<= 1;
    w = p;
    while (w <= num_topk)
        w <<= 1;
    if (w < 2)
        w = 2;
    if (w > 32)
        w = 32;
    return w;
}

// Channel packing: dispatch-recv/combine-send launch one WG of 1024 work-items
// per CHANNEL (per responsible expert); packing C channels per WG shrinks the
// grid to ceil(num_experts/C), removing per-channel launch/occupancy overhead.
// DEEP_EP_LL_PACK_CHANNELS: 0/unset => auto C; >0 => forced C.
inline int ll_pack_channels(int num_experts, int num_device_sms) {
    int c = 0;
    if (const char* env = std::getenv("DEEP_EP_LL_PACK_CHANNELS"))
        c = std::atoi(env);
    if (c <= 0)
        c = (num_experts + std::max(num_device_sms, 1) - 1) / std::max(num_device_sms, 1);
    return std::max(1, std::min(c, std::max(num_experts, 1)));
}

// Work-group size/grid for token-parallel CONSUME kernels (combine reduce,
// dispatch recv-copy). Pure local-memory ops, grid can be oversubscribed freely.
// DEEP_EP_LL_REDUCE_VEC: BF16 elements per grid-stride step. 1 = scalar; 8
// (default) = vectorized 16-byte loads; requires hidden % 8 == 0 else falls back.
constexpr int kLLReduceVecElems = 8;  // 8 bf16 == 16 B == one uint32x4
inline int ll_reduce_vec(int hidden) {
    int v = kLLReduceVecElems;
    const char* e = std::getenv("DEEP_EP_LL_REDUCE_VEC");
    if (e != nullptr && e[0] != '\0') {
        const int t = std::atoi(e);
        v = (t == 1) ? 1 : kLLReduceVecElems;
    }
    if (v > 1 && (hidden % kLLReduceVecElems) != 0)
        v = 1;
    return v;
}

// DEEP_EP_LL_REDUCE_ACQ: granularity at which combine reduce issues the
// system-scope acquire making peer-written combine_data visible. 1 = per
// work-item; 2 = per sub-group; 3 = per work-group (DEFAULT); 0 = none (debug
// only, NOT correct). Variants >=2 are equally correct, just more refetches.
inline int ll_reduce_acq() {
    const char* e = std::getenv("DEEP_EP_LL_REDUCE_ACQ");
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 3)
            return v;
    }
    return 3;
}

constexpr int kLLConsumeWGSize = 512;
constexpr int kLLConsumeMaxWGs = 512;
inline int ll_consume_wgs(sycl::queue& q, int units, int min_wgs) {
    const char* env = std::getenv("DEEP_EP_LL_REDUCE_WGS");
    int wgs;
    if (env != nullptr && env[0] != '\0' && std::atoi(env) > 0) {
        wgs = std::atoi(env);
    } else {
        int cu = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>());
        if (cu < 1)
            cu = 1;
        wgs = std::min(cu * 4, kLLConsumeMaxWGs);
    }
    if (wgs > units && units > 0)
        wgs = units;  // no point launching more blocks than work items
    if (wgs < min_wgs)
        wgs = min_wgs;
    if (wgs < 1)
        wgs = 1;
    return wgs;
}

// Receiver-side bulk-read acquire mode. Once `ill_barrier` confirms peer
// writes landed, issue one acquire/invalidate then read cached (fast) instead
// of per-byte uncached loads. 0 = uncached uc_load; 1 = atomic_fence(acquire)
// + cached; 2 = LSC invalidate.sysacq + cached reads (DEFAULT).
inline int ll_flag_recv_acq() {
    const char* env = std::getenv("DEEP_EP_LL_FLAG_RECV_ACQ");
    if (env != nullptr && env[0] != '\0') {
        int v = std::atoi(env);
        if (v >= 0)
            return v;
    }
    // Default LSC invalidate: a plain acquire doesn't invalidate lines cached
    // for these addresses from a previous iteration.
    return 2;
}

// Device-side receiver acquire/invalidate (see ll_flag_recv_acq). Issued ONCE per
// work-item at the start of the payload-read kernel, before any cached load.
inline void ll_recv_acquire(int mode) {
#ifdef __SYCL_DEVICE_ONLY__
    if (mode == 1) {
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    } else if (mode >= 2) {
        lsc_fence_sysacq();
    }
#endif
    (void)mode;
}

// Cooperative copy of `n` bytes from src to dst using a strided set of
// cooperating lanes (lane in [0, lanes)). Uses 16-byte vector chunks when both
// pointers are 16-byte aligned (always true for the 128-byte-aligned symmetric
// heap regions and bf16/fp8 payloads here), falling back to bytes for any tail.
inline void coop_copy_bytes(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes) {
    size_t done = 0;
    if ((reinterpret_cast<uintptr_t>(dst) & 0xF) == 0 && (reinterpret_cast<uintptr_t>(src) & 0xF) == 0) {
        const size_t n16 = n >> 4;
        auto* d16 = reinterpret_cast<sycl::vec<uint32_t, 4>*>(dst);
        auto* s16 = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(src);
        for (size_t j = static_cast<size_t>(lane); j < n16; j += static_cast<size_t>(lanes)) {
            d16[j] = s16[j];
        }
        done = n16 << 4;
    }
    for (size_t b = done + static_cast<size_t>(lane); b < n; b += static_cast<size_t>(lanes)) {
        dst[b] = src[b];
    }
}

// Uncached variant of coop_copy_bytes: reads SOURCE via uc_load since GPU L2
// isn't coherent with inbound PCIe P2P writes and addresses are reused every
// iteration. Fallback receiver read path when `ll_flag_recv_acq() == 0`.
inline void coop_copy_bytes_uc(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes) {
    size_t done = 0;
    if ((reinterpret_cast<uintptr_t>(dst) & 0x7) == 0 && (reinterpret_cast<uintptr_t>(src) & 0x7) == 0) {
        const size_t n8 = n >> 3;
        auto* d8 = reinterpret_cast<uint64_t*>(dst);
        auto* s8 = reinterpret_cast<const uint64_t*>(src);
        for (size_t j = static_cast<size_t>(lane); j < n8; j += static_cast<size_t>(lanes)) {
            d8[j] = uc_load(&s8[j]);
        }
        done = n8 << 3;
    }
    for (size_t b = done + static_cast<size_t>(lane); b < n; b += static_cast<size_t>(lanes)) {
        dst[b] = uc_load(&src[b]);
    }
}

// IPC / PCIe-P2P payload copy. Mirrors ishmem's unstrided-push fast path:
// each lane copies its own contiguous chunk with cached 16-byte SIMD stores,
// faster than per-lane 8-byte uc_store. Callsites issue a release fence
// before a flag write, flushing these stores so a remote uc_load observes them.
inline void coop_copy_bytes_ipc(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes) {
    // Unstrided partition: each lane owns [my_off, my_off+my_n).
    const size_t L = static_cast<size_t>(lanes);
    const size_t li = static_cast<size_t>(lane);
    const size_t min_per = n / L;
    const size_t carry = n % L;
    size_t my_n = min_per + (li < carry ? 1 : 0);
    const size_t my_off = li * min_per + (li < carry ? li : carry);
    uint8_t* d = dst + my_off;
    const uint8_t* s = src + my_off;

    // Align the destination to 16B before issuing vector stores.
    while ((reinterpret_cast<uintptr_t>(d) & 0xF) && my_n > 0) {
        *d++ = *s++;
        --my_n;
    }
    auto dd = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(d);
    auto ds = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(s);
    while (my_n >= 16) {
        sycl::vec<uint8_t, 16> v;
        v.load(0, ds);
        v.store(0, dd);
        dd += 16;
        ds += 16;
        my_n -= 16;
    }
    d = dd.get();
    s = ds.get();
    while (my_n > 0) {
        *d++ = *s++;
        --my_n;
    }
}

// Coalesced PCIe-P2P payload push. Unlike `coop_copy_bytes_ipc` (contiguous
// per-lane chunks), consecutive lanes target consecutive 16-byte elements for
// one coalesced burst instead of scattered partial-line writes. `unroll` keeps
// more writes in flight, since PCIe throughput is transaction-count limited.
template <int unroll>
inline void coop_push_bytes_coalesced(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes) {
    size_t done = 0;
    if ((reinterpret_cast<uintptr_t>(dst) & 0xF) == 0 && (reinterpret_cast<uintptr_t>(src) & 0xF) == 0) {
        using V16 = sycl::vec<uint32_t, 4>;
        auto* d16 = reinterpret_cast<V16*>(dst);
        const auto* s16 = reinterpret_cast<const V16*>(src);
        const size_t n16 = n >> 4;
        const size_t L = static_cast<size_t>(lanes);
        const size_t step = L * static_cast<size_t>(unroll);
        size_t j = static_cast<size_t>(lane);
        for (; j + (static_cast<size_t>(unroll) - 1) * L < n16; j += step) {
            V16 tmp[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u)
                tmp[u] = s16[j + static_cast<size_t>(u) * L];
#pragma unroll
            for (int u = 0; u < unroll; ++u)
                d16[j + static_cast<size_t>(u) * L] = tmp[u];
        }
        for (; j < n16; j += L)
            d16[j] = s16[j];
        done = n16 << 4;
    }
    for (size_t b = done + static_cast<size_t>(lane); b < n; b += static_cast<size_t>(lanes)) {
        dst[b] = src[b];
    }
}

// Remote-push copy mode (DEEP_EP_LL_PUSH_MODE): value is the unroll factor for
// the coalesced push (how many 16B stores per lane are issued before consuming
// a result). 0 = legacy unstrided copy (`coop_copy_bytes_ipc`); -1 = write-through
// variant (see coop_push_bytes_wt); 1/2/4/8/16/32 = coalesced stores (16=default).
inline int ll_push_mode() {
    const char* env = std::getenv("DEEP_EP_LL_PUSH_MODE");
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v == -1 || v == 0 || v == 1 || v == 2 || v == 4 || v == 8 || v == 16 || v == 32)
            return v;
    }
    // Unroll = how many posted PCIe writes are kept outstanding per thread;
    // raising it converts the loop from latency- to bandwidth-bound. 16 is the
    // empirical best tradeoff vs register pressure.
    return 16;
}

// Write-through/streaming variant of coop_push_bytes_coalesced: same lane
// partitioning, but stores use a cache-write hint to avoid write-allocating
// in local L2. STRICTLY WORSE -- do not enable: the hint only works on 8B
// stores (half the cached path's 16B), a bigger loss than the saved write-allocate.
template <int unroll>
inline void coop_push_bytes_wt(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes) {
#ifdef __SYCL_DEVICE_ONLY__
    size_t done = 0;
    if ((reinterpret_cast<uintptr_t>(dst) & 0x7) == 0 && (reinterpret_cast<uintptr_t>(src) & 0x7) == 0) {
        auto* d8 = reinterpret_cast<uint64_t*>(dst);
        const auto* s8 = reinterpret_cast<const uint64_t*>(src);
        const size_t n8 = n >> 3;
        const size_t L = static_cast<size_t>(lanes);
        const size_t step = L * static_cast<size_t>(unroll);
        size_t j = static_cast<size_t>(lane);
        for (; j + (static_cast<size_t>(unroll) - 1) * L < n8; j += step) {
            uint64_t tmp[unroll];
#pragma unroll
            for (int u = 0; u < unroll; ++u)
                tmp[u] = s8[j + static_cast<size_t>(u) * L];
#pragma unroll
            for (int u = 0; u < unroll; ++u)
                uc_store(&d8[j + static_cast<size_t>(u) * L], tmp[u]);
        }
        for (; j < n8; j += L)
            uc_store(&d8[j], s8[j]);
        done = n8 << 3;
    }
    for (size_t b = done + static_cast<size_t>(lane); b < n; b += static_cast<size_t>(lanes))
        uc_store(&dst[b], src[b]);
#else
    coop_push_bytes_coalesced<unroll>(dst, src, n, lane, lanes);
#endif
}

inline void coop_push_bytes(uint8_t* dst, const uint8_t* src, size_t n, int lane, int lanes, int mode) {
    switch (mode) {
        case 0:
            coop_copy_bytes_ipc(dst, src, n, lane, lanes);
            break;
        case 1:
            coop_push_bytes_coalesced<1>(dst, src, n, lane, lanes);
            break;
        case 2:
            coop_push_bytes_coalesced<2>(dst, src, n, lane, lanes);
            break;
        case 4:
            coop_push_bytes_coalesced<4>(dst, src, n, lane, lanes);
            break;
        case 8:
            coop_push_bytes_coalesced<8>(dst, src, n, lane, lanes);
            break;
        case 32:
            coop_push_bytes_coalesced<32>(dst, src, n, lane, lanes);
            break;
        case -1:
            coop_push_bytes_wt<4>(dst, src, n, lane, lanes);
            break;
        default:
            coop_push_bytes_coalesced<16>(dst, src, n, lane, lanes);
            break;
    }
}

// CUDA calculate_fp8_scales parity (utils.cuh:484). Caller floors amax at
// kFP8Margin (1e-4). round_scale uses the bit-exact fast_log2_ceil/fast_pow2
// integer-exponent path (NOT ceil(log2)/exp2), so the scale is a power of two
// identical to the CUDA sender.
inline void ll_calc_fp8_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
    if (round_scale) {
        const float x = amax * (1.0f / 448.0f);  // kFinfoAmaxInvE4M3
        const uint32_t bx = sycl::bit_cast<uint32_t>(x);
        const int exp_x = static_cast<int>((bx >> 23) & 0xffu);
        const uint32_t man = bx & ((1u << 23) - 1u);
        const int e = exp_x - 127 + (man != 0u ? 1 : 0);                            // fast_log2_ceil
        scale = sycl::bit_cast<float>(static_cast<uint32_t>((-e + 127)) << 23);     // fast_pow2(-e)
        scale_inv = sycl::bit_cast<float>(static_cast<uint32_t>((e + 127)) << 23);  // fast_pow2(e)
    } else {
        scale_inv = amax * (1.0f / 448.0f);
        scale = 448.0f / amax;
    }
}

// Stack-call-free bf16 -> float. `bfloat16`'s conversion operators lower to
// devicelib stack calls, which collide with SPIR-V NamedBarrier's NBarrierCnt
// attribute on BMG ("IGC: internal compiler error"). Doing the widening by hand
// keeps the kernel stack-call-free; see csrc/xpu/named_barrier_usage.md.
inline __attribute__((always_inline)) float ll_bf16_to_float(uint16_t bits) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

// Multi-sub-group cooperative bf16->fp8 cast: each caster sub-group strides
// over 128-channel blocks so several sub-groups cast ONE token together. Plain
// cached stores; caller issues a release fence before the PCIe P2P store.
inline void cast_token_fp8_strided(uint8_t* dst_fp8,
                                   float* dst_scales,
                                   const uint16_t* src,
                                   int num_scales,
                                   bool round_scale,
                                   const sycl::sub_group& sg,
                                   int lane,
                                   int sg_size,
                                   int blk_start,
                                   int blk_stride) {
    const int per_lane = 128 / sg_size;  // 4 for the reqd sub-group size 32
    for (int blk = blk_start; blk < num_scales; blk += blk_stride) {
        const int base = blk * 128;
        float vals[8];
        float amax = 1.0e-4f;  // kFP8Margin
        for (int j = 0; j < per_lane; ++j) {
            const float fv = ll_bf16_to_float(src[base + lane * per_lane + j]);
            vals[j] = fv;
            amax = sycl::fmax(amax, sycl::fabs(fv));
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        float scale, scale_inv;
        ll_calc_fp8_scales(amax, scale, scale_inv, round_scale);
        if (lane == 0)
            dst_scales[blk] = scale_inv;
        for (int j = 0; j < per_lane; ++j) {
            const int idx = base + lane * per_lane + j;
            dst_fp8[idx] = c10::Float8_e4m3fn(vals[j] * scale).x;
        }
    }
}

// ---------------------------------------------------------------------------
// Cross-rank data/ordering primitives (generic uc_store/uc_load hints are
// insufficient here). `evict.sysrel` confirms posted stores left this rank;
// `invalidate.sysacq` makes cached reads see peers' writes, not stale lines.
inline void ill_store64(long* addr, long value) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_store.ugm.uc.uc (M1, 32) flat[%0]:a64 %1:d64" : : "rw"(addr), "rw"(value) : "memory");
#else
    *static_cast<volatile long*>(addr) = value;
#endif
}

inline long ill_load64(const long* addr) {
#ifdef __SYCL_DEVICE_ONLY__
    long result;
    asm volatile("lsc_load.ugm.uc.uc (M1, 32) %0:d64 flat[%1]:a64" : "=rw"(result) : "rw"(addr) : "memory");
    return result;
#else
    return *static_cast<const volatile long*>(addr);
#endif
}

// Producer-side flush: order + evict everything this rank has written (payload
// included) out to the system domain, i.e. CONFIRM the tokens have been sent.
inline void ill_fence_release() {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.evict.sysrel" ::: "memory");
#endif
}

// Consumer-side invalidate so the subsequent CACHED bulk payload reads observe
// the peers' PCIe writes rather than a stale line left over from a previous
// iteration (buffer addresses are reused every call).
inline void ill_fence_acquire() {
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#endif
}

// Translate a LOCAL address inside this rank's low-latency region into the
// equivalent address inside peer `pe`'s region -- replacement for iSHMEM's
// `ishmem_ptr()`: every rank's buffer is identically laid out and imported via
// Level-Zero IPC, so the offset is rank-invariant. Returns nullptr if unmapped.
inline uint8_t* ill_peer_ptr(void* const* peer_bases, const uint8_t* local_base, const void* local_addr, int pe) {
    auto* peer_base = static_cast<uint8_t*>(peer_bases[pe]);
    if (peer_base == nullptr)
        return nullptr;
    return peer_base + (static_cast<const uint8_t*>(local_addr) - local_base);
}

// ---------------------------------------------------------------------------
// ill_barrier -- single cross-rank rendezvous replacing all per-channel flags.
// Internode needs per-channel flags since a QP has no global completion event;
// over PCIe one flush confirms posted writes are out, so one rendezvous learns peers flushed.
template <int kNumRanks>
class ILLBarrierKernel;

template <int kNumRanks>
inline void ill_barrier_impl(int** barrier_signal_ptrs, int rank, sycl::queue& queue) {
    constexpr int kNumThreads = 64;  // >= NUM_MAX_PCIE_PEERS; one lane per rank signals
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ILLBarrierKernel<kNumRanks>>(sycl::nd_range<1>(sycl::range<1>(kNumThreads), sycl::range<1>(kNumThreads)),
                                                      [=](sycl::nd_item<1> item) {
                                                          // 1. FLUSH: evict this rank's posted PCIe payload stores to the system domain.
                                                          ill_fence_release();
                                                          item.barrier(sycl::access::fence_space::local_space);
                                                          // 2. RENDEZVOUS: bump this rank's epoch slot and wait for every peer's.
                                                          barrier_block_bypass<kNumRanks, true>(barrier_signal_ptrs, rank, item);
                                                          // 3. INVALIDATE: drop cached lines for addresses peers just overwrote.
                                                          ill_fence_acquire();
                                                      });
    });
}

inline void ill_barrier(int** barrier_signal_ptrs, int rank, int num_ranks, sycl::queue& queue) {
    if (barrier_signal_ptrs == nullptr || num_ranks <= 1) {
        // Single rank: still needs the local flush/invalidate pair (not
        // guaranteed by the kernel boundary alone for self-targeted traffic).
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<ILLBarrierKernel<1>>(sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)), [=](sycl::nd_item<1>) {
                ill_fence_release();
                ill_fence_acquire();
            });
        });
        return;
    }
    switch (num_ranks) {
        case 2:
            ill_barrier_impl<2>(barrier_signal_ptrs, rank, queue);
            break;
        case 4:
            ill_barrier_impl<4>(barrier_signal_ptrs, rank, queue);
            break;
        case 8:
            ill_barrier_impl<8>(barrier_signal_ptrs, rank, queue);
            break;
        default:
            EP_HOST_ASSERT(false && "intranode LL supports 1/2/4/8 ranks");
    }
}

}  // namespace

void clean_low_latency_buffer(int* clean_0,
                              int num_clean_int_0,
                              int* clean_1,
                              int num_clean_int_1,
                              int rank,
                              int num_ranks,
                              int** barrier_signal_ptrs,
                              int* mask_buffer_ptr,
                              int* sync_buffer_ptr,
                              sycl::queue& queue) {
    // Cross-rank rendezvous BEFORE zeroing: a peer may still be polling flags
    // from the previous epoch inside this rank's buffer.
    if (barrier_signal_ptrs != nullptr) {
        queue.wait();
        intranode::barrier(barrier_signal_ptrs, rank, num_ranks, queue);
    }
    const int total = num_clean_int_0 + num_clean_int_1;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ICleanLowLatencyBufferKernel>(sycl::range<1>(total), [=](sycl::id<1> id) {
            int i = static_cast<int>(id[0]);
            if (i < num_clean_int_0) {
                clean_0[i] = 0;
            } else if (clean_1 != nullptr) {
                clean_1[i - num_clean_int_0] = 0;
            }
        });
    });
    // ...and AFTER, so no rank starts posting fresh flags into a buffer whose
    // owner has not finished zeroing it.
    if (barrier_signal_ptrs != nullptr) {
        queue.wait();
        intranode::barrier(barrier_signal_ptrs, rank, num_ranks, queue);
    }
    (void)mask_buffer_ptr;
    (void)sync_buffer_ptr;
}

void update_mask_buffer(int* mask_buffer_ptr, int rank_to_mask, bool mask, sycl::queue& queue) {
    queue.submit(
        [&](sycl::handler& cgh) { cgh.single_task<IUpdateMaskBufferKernel>([=]() { mask_buffer_ptr[rank_to_mask] = mask ? 1 : 0; }); });
}

void query_mask_buffer(int* mask_buffer_ptr, int num_ranks, int* output_mask_tensor, sycl::queue& queue) {
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<IQueryMaskBufferKernel>(sycl::range<1>(num_ranks), [=](sycl::id<1> id) {
            int rank = static_cast<int>(id[0]);
            output_mask_tensor[rank] = mask_buffer_ptr[rank];
        });
    });
}

void clean_mask_buffer(int* mask_buffer_ptr, int num_ranks, sycl::queue& queue) {
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ICleanMaskBufferKernel>(sycl::range<1>(num_ranks),
                                                 [=](sycl::id<1> id) { mask_buffer_ptr[static_cast<int>(id[0])] = 0; });
    });
}

void dispatch(void* packed_recv_x,
              void* packed_recv_x_scales,
              int* packed_recv_src_info,
              int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* cumulative_local_expert_recv_stats,
              int64_t* dispatch_wait_recv_cost_stats,
              void* ll_buffer,
              void** peer_bases,
              int** barrier_signal_ptrs,
              int* mask_buffer_ptr,
              const void* x,
              const topk_idx_t* topk_idx,
              int num_tokens,
              int hidden,
              int num_max_dispatch_tokens_per_rank,
              int num_topk,
              int num_experts,
              int rank,
              int num_ranks,
              bool use_fp8,
              bool round_scale,
              bool use_ue8m0,
              int cur_parity,
              sycl::queue& queue) {
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    TORCH_CHECK(peer_bases != nullptr, "XPU intranode low-latency dispatch requires an IPC peer pointer table");
    TORCH_CHECK(num_ranks <= NUM_MAX_PCIE_PEERS,
                "XPU intranode low-latency mode supports at most ",
                NUM_MAX_PCIE_PEERS,
                " ranks (all peers must be PCIe/IPC reachable); got ",
                num_ranks);
    auto layout = make_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    const int num_local_experts = num_experts / num_ranks;
    const int num_scales = (hidden % 128 == 0) ? hidden / 128 : 0;
    const size_t msg_bytes = ll_num_bytes_per_msg(hidden);
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    // Wire message = [int4 header][payload (fp8 1B|bf16 2B)][fp8 scales]; `used_bytes`
    // is the transferred prefix, `msg_bytes` the fixed dtype-independent slot stride.
    const size_t payload_bytes = use_fp8 ? static_cast<size_t>(hidden) : hidden_bytes;
    const size_t scales_off = sizeof(int) * 4 + payload_bytes;
    const size_t used_bytes = sizeof(int) * 4 + payload_bytes + (use_fp8 ? static_cast<size_t>(num_scales) * sizeof(float) : 0);

    auto* base = static_cast<uint8_t*>(ll_buffer);
    // Alias used for peer-address translation inside the send kernel, where the
    // token loop shadows `base` with its own int induction variable.
    uint8_t* const ll_origin = base;
    auto* rdma_recv_x = base + layout.dispatch_data_offset;  // recv region: peers put messages here
    auto* rdma_x = base + layout.rdma_x_offset;              // send staging: one message per local token
    auto* rdma_recv_count = reinterpret_cast<long*>(base + layout.dispatch_count_offset);
    auto* slot_counter = reinterpret_cast<int*>(base + layout.slot_counter_offset);  // CUDA atomic_counter_per_expert
    // finish_counter/finish_ready/barrier_scratch (old fused-dispatch GridBarrier state)
    // are replaced by the kernel boundary and no longer touched here.

    const size_t recv_src_elems = static_cast<size_t>(num_local_experts) * num_ranks * num_max_dispatch_tokens_per_rank;
    const int flag_recv_acq = ll_flag_recv_acq();
    const bool recv_uncached = (flag_recv_acq == 0);
    // Counts are double-buffered by call parity so a peer that is still reading call
    // N's counts cannot have them clobbered by call N+1's send kernel.
    const int dispatch_parity = cur_parity & 1;
    const int num_recv_channels = num_local_experts * num_ranks;
    const int dst_scale_stride = use_ue8m0 ? ((num_scales + 3) / 4) : num_scales;
    auto* dst_scale_float = static_cast<float*>(packed_recv_x_scales);
    auto* dst_scale_int = static_cast<int32_t*>(packed_recv_x_scales);
    auto* dst_data = static_cast<uint8_t*>(packed_recv_x);

    // ---- CUDA launch geometry. With num_experts <= compute-units this yields
    // num_warp_groups=1, num_warps_per_group=32, grid=num_experts.
    // NAMING CAVEAT: `max_compute_units` is the EU count, not the Xe-core count.
    // DO NOT "correct" it -- a large over-subscribed grid hides PCIe store latency.
    const int num_device_sms = static_cast<int>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
    // Enable E > SMs: force num_warp_groups=1 and let the grid over-subscribe SMs.
    // (Correct but not tight; the lost phase-split kernel was the tighter version.)
    int num_warp_groups = 1;
    int num_warps_per_group = ll_num_warps(num_topk, num_experts, num_device_sms);
    const int num_warps = num_warp_groups * num_warps_per_group;  // sub-groups per WG
    const int num_sms = num_experts;                              // grid (work-groups)
    const int wg_size = num_warps * 32;
    TORCH_CHECK(num_topk + 1 <= num_warps, "LL dispatch requires num_warps > num_topk");
    TORCH_CHECK(num_warps_per_group > 1, "LL dispatch requires num_warps_per_group > 1 (recv overlap)");
    // IMPORTANT: this fused XPU kernel is correct ONLY for num_warp_groups == 1.
    TORCH_CHECK(num_warp_groups == 1, "XPU LL dispatch requires num_warp_groups == 1 (forced above); got ", num_warp_groups);

    // Zero caller outputs + workspace.
    queue.memset(packed_recv_count, 0, static_cast<size_t>(num_local_experts) * sizeof(int));
    queue.memset(packed_recv_src_info, 0xFF, recv_src_elems * sizeof(int));
    queue.memset(slot_counter, 0, static_cast<size_t>(num_experts) * sizeof(int));

    // ======================= PHASE-SPLIT DISPATCH (2 kernels + 1 barrier) ==========
    // Kernel 1 (send): cast each token (FP8/BF16), PCIe-P2P-push to top-k expert
    // slots, push per-expert token COUNT. ill_barrier: flush/rendezvous/invalidate.
    // Kernel 2 (recv): read counts locally, copy payload/scales -- no polling.
    int send_wgs = std::min(num_sms, num_device_sms);
    const int pack_channels = ll_pack_channels(num_experts, num_device_sms);
    if (const char* se = std::getenv("DEEP_EP_LL_SEND_WGS")) {
        const int v = std::atoi(se);
        if (v > 0)
            send_wgs = v;
    }

    // ---- Send-side TOKEN SPLIT (DEEP_EP_LL_SEND_TOK_SPLIT) ----------------------
    // Original loop cast one token per whole-WG iteration (only warp_id<num_topk
    // puts), leaving most warps idle. Splitting into `tok_split` casting teams
    // keeps every warp busy; barrier stays whole-WG (sub-group-SUBSET unsupported on BMG).
    const int tok_split_max = num_warps;
    // Auto default bounds: (a) don't split past tokens-per-team-per-iteration;
    // (b) never shrink a team below kMinTeamWarps (cast is load-bound, not
    // barrier-bound, below that width).
    constexpr int kMinTeamWarps = 4;
    const int tok_split_auto_max = std::max(1, std::min(tok_split_max, num_warps / kMinTeamWarps));
    int tok_split = std::max(1, std::min(num_tokens / std::max(send_wgs, 1), tok_split_auto_max));
    if (const char* ts = std::getenv("DEEP_EP_LL_SEND_TOK_SPLIT")) {
        const int v = std::atoi(ts);
        if (v > 0)
            tok_split = v;
    }
    tok_split = std::max(1, std::min(tok_split, tok_split_max));
    while (tok_split > 1 && (num_warps % tok_split) != 0)
        --tok_split;  // even teams
    const int team_warps = num_warps / tok_split;
    const int team_threads = team_warps * 32;
    const int topk_div = std::max(num_topk, 1);
    // The cast->put barrier below is whole-WG (not sub-group-SUBSET): the loop
    // bound depends only on WG-uniform `base`, so this is legal.
    {
        static int logged = -1;
        if (logged != tok_split) {
            logged = tok_split;
            std::fprintf(stderr,
                         "[DeepEP] LL dispatch send: tok_split=%d (max %d) team_warps=%d "
                         "live put warps/WG=%d of %d cast->put barrier=%s push_mode=%d\n",
                         tok_split,
                         tok_split_max,
                         team_warps,
                         tok_split * std::min(team_warps, topk_div),
                         num_warps,
                         team_warps == 1 ? "NONE (1-warp teams)" : "whole-WG",
                         ll_push_mode());
        }
    }

    // ---- Kernel 1: cast + put every token to its top-k experts (no counting). ----
    const int push_mode = ll_push_mode();
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ILLDispatchSendKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(send_wgs) * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                auto group = item.get_group();
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group_linear_id());
                const int warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sg_size = static_cast<int>(sg.get_local_range()[0]);
                // No counter warp in the split: ALL warps cast cooperatively.
                const int caster_tid = warp_id * 32 + lane;
                const int num_caster_threads = num_warps * 32;
                // Casting team this warp belongs to (see DEEP_EP_LL_SEND_TOK_SPLIT).
                // tok_split==1 collapses to team_id=0 / team_warp=warp_id / team_tid=caster_tid.
                const int team_id = warp_id / team_warps;
                const int team_warp = warp_id % team_warps;
                const int team_tid = team_warp * 32 + lane;
                (void)caster_tid;
                (void)num_caster_threads;
                (void)topk_div;

                // Token loop striped across the send grid. Each team casts its OWN token
                // and then issues that token's top-k puts, so a team never depends on
                // another team's cast (see `team_warps == 1` below).
                for (int base = sm_id * tok_split; base < num_tokens; base += send_wgs * tok_split) {
                    // ---- Cast phase: team `team_id` casts token `base + team_id`. ----
                    const int t = base + team_id;
                    uint8_t* msg = rdma_x + static_cast<size_t>(t) * msg_bytes;
                    if (t < num_tokens) {
                        int* hdr = reinterpret_cast<int*>(msg);
                        const auto* src_bf16 = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(static_cast<const uint8_t*>(x) +
                                                                                                    static_cast<size_t>(t) * hidden_bytes);
                        if (team_tid == 0)
                            hdr[0] = t;  // CUDA rdma_x_src_idx
                        if (use_fp8) {
                            cast_token_fp8_strided(msg + sizeof(int) * 4,
                                                   reinterpret_cast<float*>(msg + scales_off),
                                                   reinterpret_cast<const uint16_t*>(src_bf16),
                                                   num_scales,
                                                   round_scale,
                                                   sg,
                                                   lane,
                                                   sg_size,
                                                   team_warp,
                                                   team_warps);
                        } else {
                            coop_copy_bytes(
                                msg + sizeof(int) * 4, reinterpret_cast<const uint8_t*>(src_bf16), payload_bytes, team_tid, team_threads);
                        }
                    }
                    // Device-scope release: make the cast bytes visible to other EUs on this
                    // device (HBM/L2) before the PCIe P2P store. WG-scope group_barrier alone
                    // does not guarantee this across sub-groups.
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    // Cast->put rendezvous: `team_warps == 1` needs no barrier (lock-stepped
                    // sub-group); otherwise falls back to whole-WG barrier (BMG can't do sub-group-SUBSET here).
                    if (team_warps > 1) {
                        sycl::group_barrier(group);
                    }
                    // ---- Put phase: the casting team issues its own token's top-k puts,
                    // warp `team_warp` taking k = team_warp, team_warp+team_warps, ... ----
                    if (t < num_tokens) {
                        for (int k = team_warp; k < num_topk; k += team_warps) {
                            const int dst_expert = static_cast<int>(topk_idx[static_cast<size_t>(t) * num_topk + k]);
                            if (dst_expert < 0 || dst_expert >= num_experts)
                                continue;
                            const int dst_rank = dst_expert / num_local_experts;
                            const int le = dst_expert % num_local_experts;
                            if (ll_rank_masked(mask_buffer_ptr, dst_rank))
                                continue;
                            int slot = 0;
                            if (lane == 0) {
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    sc(slot_counter[dst_expert]);
                                slot = sc.fetch_add(1);
                            }
                            slot = sycl::group_broadcast(sg, slot, 0);
                            const size_t dst_slot = (static_cast<size_t>(le) * num_ranks + rank) * num_max_dispatch_tokens_per_rank + slot;
                            uint8_t* dst = rdma_recv_x + dst_slot * msg_bytes;
                            // PCIe P2P store into destination's receive slot (`ill_peer_ptr`
                            // replaces ishmem_ptr()). Self never crosses PCIe, so use a plain local copy.
                            if (dst_rank == rank) {
                                coop_copy_bytes(dst, msg, used_bytes, lane, sg_size);
                            } else {
                                uint8_t* peer_dst = ill_peer_ptr(peer_bases, ll_origin, dst, dst_rank);
                                if (peer_dst != nullptr)
                                    coop_push_bytes(peer_dst, msg, used_bytes, lane, sg_size, push_mode);
                            }
                        }
                    }
                }
                // ---- Count push. Each warp owns an expert (strided over the grid),
                // histograms topk_idx, and stores the count into the owning rank's slot.
                // Plain data, not a flag -- `ill_barrier` makes it readable, which is
                // what lets the recv kernel be poll-free.
                for (int e = sm_id * num_warps + warp_id; e < num_experts; e += send_wgs * num_warps) {
                    const int dst_rank = e / num_local_experts;
                    const int le = e % num_local_experts;
                    int cnt = 0;
                    for (int i = lane; i < num_tokens * num_topk; i += sg_size)
                        if (static_cast<int>(topk_idx[i]) == e)
                            ++cnt;
                    cnt = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
                    if (lane == 0 && !ll_rank_masked(mask_buffer_ptr, dst_rank)) {
                        // Destination-local index: (local_expert, src_rank) == (le, rank).
                        const int cslot = (le * num_ranks + rank) * 2 + dispatch_parity;
                        long* dst_cnt = &rdma_recv_count[cslot];
                        if (dst_rank != rank)
                            dst_cnt = reinterpret_cast<long*>(ill_peer_ptr(peer_bases, ll_origin, dst_cnt, dst_rank));
                        if (dst_cnt != nullptr)
                            ill_store64(dst_cnt, static_cast<long>(cnt));
                    }
                }
            });
    });

    // ---- Cross-rank rendezvous. Replaces the per-(local_expert, src_rank) count
    // flag + spin-poll: flush, wait for peers, invalidate. See `ill_barrier`.
    ill_barrier(barrier_signal_ptrs, rank, num_ranks, queue);
    // ---- Kernel 2: read counts (plain local reads) and copy messages. Channel
    // packing shrinks the grid to recv_wgs; with no flags this never waits, so
    // packing is unconditionally deadlock-free.
    const int recv_wgs = (num_experts + pack_channels - 1) / pack_channels;
    {
        static int logged_pc = -1;
        if (logged_pc != pack_channels) {
            logged_pc = pack_channels;
            std::fprintf(stderr, "[DeepEP] LL pack_channels=%d -> dispatch recv grid %d (was %d)\n", pack_channels, recv_wgs, num_experts);
        }
    }
    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> shared_recv_cnt(sycl::range<1>(std::max(num_warp_groups, 1)), cgh);
        sycl::local_accessor<int, 1> shared_recv_begin(sycl::range<1>(std::max(num_warp_groups, 1)), cgh);
        cgh.parallel_for<ILLDispatchRecvKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(recv_wgs) * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                auto group = item.get_group();
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group_linear_id());
                const int warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sg_size = static_cast<int>(sg.get_local_range()[0]);
                const int warp_group_id = warp_id / num_warps_per_group;
                const int sub_warp_id = warp_id % num_warps_per_group;
                // Channel `ch` of this work-group (sm_id/pack_channels/ch are WG-uniform).
                // No "pass A" any more: counts were pushed by the send kernel and
                // `ill_barrier` already guaranteed they (and payloads) landed.

                // Read the count + copy, for every channel this work-group owns.
                for (int ch = 0; ch < pack_channels; ++ch) {
                    const int responsible_expert_idx = sm_id * pack_channels + ch;

                    // ============================ RECV PHASE (Phase B) ============================
                    // Warp group `warp_group_id` handles this channel's (local_expert, src_rank);
                    // sub-warp 1 waits for the count (overlaps sub-warp 0).
                    if (responsible_expert_idx < num_experts) {
                        const int src_rank = responsible_expert_idx / num_local_experts;
                        const int local_expert = responsible_expert_idx % num_local_experts;
                        if (sub_warp_id == 1 && lane == 0) {
                            int count = 0;
                            if (!ll_rank_masked(mask_buffer_ptr, src_rank)) {
                                // Count already landed locally (`ill_barrier` flushed/invalidated
                                // it) -- plain read, no spin/cap/timeout.
                                const int cslot = (local_expert * num_ranks + src_rank) * 2 + dispatch_parity;
                                count = static_cast<int>(ill_load64(&rdma_recv_count[cslot]));
                            }
                            int begin;
                            {
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    rc(packed_recv_count[local_expert]);
                                begin = (count > 0) ? rc.fetch_add(count) : rc.load();
                            }
                            packed_recv_layout_range[local_expert * num_ranks + src_rank] = static_cast<int64_t>(pack_range(count, begin));
                            if (cumulative_local_expert_recv_stats != nullptr && count > 0) {
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    st(cumulative_local_expert_recv_stats[local_expert]);
                                st.fetch_add(count);
                            }
                            shared_recv_cnt[warp_group_id] = count;
                            shared_recv_begin[warp_group_id] = begin;
                        }
                        sycl::group_barrier(group);
                        const int count = shared_recv_cnt[warp_group_id];
                        const int begin = shared_recv_begin[warp_group_id];
                        if (count > 0) {
                            if (flag_recv_acq != 0 && lane == 0)
                                ll_recv_acquire(flag_recv_acq);
                            const size_t src_base =
                                (static_cast<size_t>(local_expert) * num_ranks + src_rank) * num_max_dispatch_tokens_per_rank;
                            const size_t dst_base =
                                static_cast<size_t>(local_expert) * num_ranks * num_max_dispatch_tokens_per_rank + begin;
                            // Sub-warps of this warp group copy tokens in parallel (== CUDA
                            // `for i = sub_warp_id; i < num_recv_tokens; i += num_warps_per_group`).
                            for (int i = sub_warp_id; i < count; i += num_warps_per_group) {
                                const uint8_t* rmsg = rdma_recv_x + (src_base + i) * msg_bytes;
                                const size_t dst_row = dst_base + i;
                                if (lane == 0) {
                                    const int src_idx =
                                        recv_uncached ? uc_load(reinterpret_cast<const int*>(rmsg)) : *reinterpret_cast<const int*>(rmsg);
                                    packed_recv_src_info[dst_row] = src_idx;
                                }
                                const uint8_t* rpayload = rmsg + sizeof(int) * 4;
                                if (recv_uncached)
                                    coop_copy_bytes_uc(dst_data + dst_row * payload_bytes, rpayload, payload_bytes, lane, sg_size);
                                else
                                    coop_copy_bytes(dst_data + dst_row * payload_bytes, rpayload, payload_bytes, lane, sg_size);
                                if (use_fp8) {
                                    const float* rscales = reinterpret_cast<const float*>(rmsg + scales_off);
                                    for (int s = lane; s < num_scales; s += sg_size) {
                                        const float scale_inv = recv_uncached ? uc_load(&rscales[s]) : rscales[s];
                                        if (use_ue8m0) {
                                            const int pack_idx = s / 4;
                                            const int pack_shift = (s % 4) * 8;
                                            const int32_t sb = static_cast<int32_t>(ue8m0_from_float(scale_inv)) << pack_shift;
                                            sycl::atomic_ref<int32_t,
                                                             sycl::memory_order::relaxed,
                                                             sycl::memory_scope::device,
                                                             sycl::access::address_space::global_space>
                                                sp(dst_scale_int[dst_row * dst_scale_stride + pack_idx]);
                                            sp.fetch_or(sb);
                                        } else {
                                            dst_scale_float[dst_row * num_scales + s] = scale_inv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Barrier before the next owned channel reuses shared_recv_cnt/_begin.
                    sycl::group_barrier(group);
                }  // end pass B channel loop
            });
    });
}

void combine(void* combined_x,
             void* ll_buffer,
             void** peer_bases,
             int** barrier_signal_ptrs,
             int* mask_buffer_ptr,
             const void* x,
             const topk_idx_t* topk_idx,
             const float* topk_weights,
             const int* src_info,
             const int64_t* layout_range,
             int64_t* combine_wait_recv_cost_stats,
             int num_combined_tokens,
             int hidden,
             int num_max_dispatch_tokens_per_rank,
             int num_topk,
             int num_experts,
             int rank,
             int num_ranks,
             int cur_parity,
             sycl::queue& queue,
             bool zero_copy) {
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    TORCH_CHECK(peer_bases != nullptr, "XPU intranode low-latency combine requires an IPC peer pointer table");
    TORCH_CHECK(num_ranks <= NUM_MAX_PCIE_PEERS,
                "XPU intranode low-latency mode supports at most ",
                NUM_MAX_PCIE_PEERS,
                " ranks (all peers must be PCIe/IPC reachable); got ",
                num_ranks);
    (void)zero_copy;
    auto layout = make_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    const int num_local_experts = num_experts / num_ranks;
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    auto* base = static_cast<uint8_t*>(ll_buffer);
    auto* combine_data = base + layout.combine_data_offset;
    // No arrival flags: combine publishes only the payload, and `ill_barrier`
    // below confirms peers' rows landed. send_data/send_count/combine_flag and
    // `cur_parity` are consequently unused (kept for buffer-size parity).
    (void)cur_parity;
    // Payload transport (DEEP_EP_LL_COMBINE_PUSH, default ON): push the row into
    // the destination with posted PCIe writes, or stage locally and let the
    // destination pull it. Push wins: writes sustain higher aggregate PCIe
    // bandwidth than reads under all-to-all contention, and pull pays a local copy.
    const bool combine_push = [] {
        const char* e = std::getenv("DEEP_EP_LL_COMBINE_PUSH");
        if (e != nullptr && e[0] != '\0')
            return e[0] != '0';
        return true;
    }();
    const int push_mode = ll_push_mode();

    const int flag_recv_acq = ll_flag_recv_acq();

    // --- PHASE-SPLIT combine (CUDA's reference is one fused kernel with grid sync).
    // Geometry mirrors dispatch: one warp group per responsible expert. Kernel 1
    // P2P-stores this expert's output to the token's ORIGINAL slot. No arrival
    // flags: `ill_barrier` syncs, then kernel 2 does the grid-strided weighted top-k reduce.
    {
        // CUDA launch geometry (internode_ll.cu::combine host code).
        const int num_device_sms = static_cast<int>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
        int num_warp_groups = 1;
        int num_warps_per_group = ll_num_warps(num_topk, num_experts, num_device_sms);
        const int num_warps = num_warp_groups * num_warps_per_group;
        const int num_sms = num_experts;
        const int pack_channels = ll_pack_channels(num_experts, num_device_sms);
        const int send_wgs_c = (num_experts + pack_channels - 1) / pack_channels;
        const int wg_size = num_warps * 32;
        (void)num_device_sms;
        TORCH_CHECK(num_warps_per_group > 1, "LL combine requires num_warps_per_group > 1");
        TORCH_CHECK(num_warp_groups == 1, "XPU LL combine requires num_warp_groups == 1 (forced above); got ", num_warp_groups);

        const size_t reduce_work = static_cast<size_t>(num_combined_tokens) * hidden;

        // ---- Kernel 1 pushes every expert row into destination's combine_data.
        // Kernel 2 (token-parallel grid) does the grid-strided reduce; one
        // `ill_barrier` between them replaces an extra kernel plus num_experts spin-polls.

        // Single send kernel: push the payload, nothing else.
        {
            queue.submit([&](sycl::handler& cgh) {
                cgh.parallel_for<ILLCombineSendKernel>(
                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(send_wgs_c) * wg_size), sycl::range<1>(wg_size)),
                    [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                        auto group = item.get_group();
                        auto sg = item.get_sub_group();
                        const int sm_id = static_cast<int>(item.get_group_linear_id());
                        const int warp_id = static_cast<int>(sg.get_group_linear_id());
                        const int lane = static_cast<int>(sg.get_local_linear_id());
                        const int sg_size = static_cast<int>(sg.get_local_range()[0]);
                        const int warp_group_id = warp_id / num_warps_per_group;
                        const int sub_warp_id = warp_id % num_warps_per_group;
                        (void)warp_group_id;

                        // ============================ SEND PHASE ============================
                        // For every owned channel, push this expert's rows into the destination's
                        // combine_data. No flags/awaits, so the channel loop can't deadlock.
                        for (int ch = 0; ch < pack_channels; ++ch) {
                            const int responsible_expert_idx = sm_id * pack_channels + ch;

                            // Each sub-warp owns a stride of this expert's tokens and stores the
                            // row into destination's combine_data at the token's ORIGINAL slot.
                            if (responsible_expert_idx < num_experts) {
                                const int dst_rank = responsible_expert_idx / num_local_experts;
                                const int le = responsible_expert_idx % num_local_experts;
                                const int global_expert = rank * num_local_experts + le;
                                int count = 0, begin = 0;
                                unpack_range(layout_range[le * num_ranks + dst_rank], count, begin);
                                const bool masked = ll_rank_masked(mask_buffer_ptr, dst_rank);
                                const size_t local_stride = static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank;
                                const auto* local_x =
                                    static_cast<const uint8_t*>(x) + static_cast<size_t>(le) * local_stride * hidden_bytes;
                                const int* local_src_info = src_info + static_cast<size_t>(le) * local_stride;

                                if (!masked) {
                                    for (int token_idx = begin + sub_warp_id; token_idx < begin + count; token_idx += num_warps_per_group) {
                                        int src_idx = (lane == 0) ? local_src_info[token_idx] : 0;
                                        src_idx = sycl::group_broadcast(sg, src_idx, 0);
                                        if (src_idx < 0 || src_idx >= num_max_dispatch_tokens_per_rank)
                                            continue;
                                        const uint8_t* srcrow = local_x + static_cast<size_t>(token_idx) * hidden_bytes;
                                        // Two protocols (`combine_push` selects): PUSH (default) stores
                                        // into destination keyed by global expert id (faster, coalesced
                                        // writes); PULL writes locally keyed by destination for the
                                        // consumer to read back across PCIe.
                                        if (combine_push) {
                                            const size_t peer_slot =
                                                static_cast<size_t>(global_expert) * num_max_dispatch_tokens_per_rank + src_idx;
                                            uint8_t* drow = combine_data + peer_slot * hidden_bytes;
                                            // Self never crosses PCIe -- use local copy, not the
                                            // deep-unroll posted-write push.
                                            if (dst_rank == rank) {
                                                coop_copy_bytes(drow, srcrow, hidden_bytes, lane, sg_size);
                                            } else {
                                                uint8_t* peer_row = ill_peer_ptr(peer_bases, base, drow, dst_rank);
                                                if (peer_row != nullptr)
                                                    coop_push_bytes(peer_row, srcrow, hidden_bytes, lane, sg_size, push_mode);
                                            }
                                        } else {
                                            const size_t local_slot =
                                                static_cast<size_t>(responsible_expert_idx) * num_max_dispatch_tokens_per_rank + src_idx;
                                            coop_copy_bytes(combine_data + local_slot * hidden_bytes, srcrow, hidden_bytes, lane, sg_size);
                                        }
                                    }
                                }
                            }

                            // Push this work-group's payload stores out to the system domain.
                            // The `ill_barrier` after this kernel also fences, but doing it
                            // here as well costs nothing and keeps the flush adjacent to the
                            // stores that need it.
                            ill_fence_release();
                            // Warp-group barrier (== CUDA bar.sync warp_group+1). With
                            // num_warp_groups==1 this is the whole-WG barrier; reached
                            // unconditionally by every warp so no divergent-barrier deadlock.
                            sycl::group_barrier(group);
                        }  // end channel loop
                    });
            });
        }

        // ---- Cross-rank rendezvous. Replaces the former per-expert arrival flags
        // and their remote spin-polls: flush, wait for peers, invalidate. After
        // this returns, all inbound combine_data rows are landed and readable.
        ill_barrier(barrier_signal_ptrs, rank, num_ranks, queue);

        // ============================ REDUCE KERNEL ============================
        // Grid-strided weighted top-k reduction into combined_x. Pure local reads
        // (no cross-rank commit gate), so this grid is oversubscribable/token-parallel.
        const int red_vec = ll_reduce_vec(hidden);
        const int red_acq = ll_reduce_acq();
        const size_t reduce_units = reduce_work / static_cast<size_t>(red_vec);
        const int reduce_wgs = ll_consume_wgs(queue, static_cast<int>(std::min<size_t>(reduce_units, 1u << 30)), 1);
        const int reduce_wg_size = kLLConsumeWGSize;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<ILLCombineReduceKernel>(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(reduce_wgs) * reduce_wg_size), sycl::range<1>(reduce_wg_size)),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                    const size_t global_id = item.get_global_id(0);
                    const size_t global_size = item.get_global_range(0);
                    auto* out = static_cast<sycl::ext::oneapi::bfloat16*>(combined_x);
                    // combine_data's REMOTE rows arrive via PCIe P2P store; GPU L2 isn't
                    // coherent with them (stale lines possible), so mirror dispatch recv: one acquire+cached read (default) or uncached
                    // (flag_recv_acq==0).
                    const bool recv_uncached = (flag_recv_acq == 0);
                    // Acquire granularity (DEEP_EP_LL_REDUCE_ACQ): it's a cache INVALIDATE,
                    // so issuing one per work-item trashes lines other work-groups stream.
                    if (!recv_uncached) {
                        if (red_acq == 1) {
                            ll_recv_acquire(flag_recv_acq);
                        } else if (red_acq == 2) {
                            auto sg = item.get_sub_group();
                            if (sg.get_local_linear_id() == 0)
                                ll_recv_acquire(flag_recv_acq);
                            sycl::group_barrier(sg);
                        } else if (red_acq >= 3) {
                            if (item.get_local_linear_id() == 0)
                                ll_recv_acquire(flag_recv_acq);
                            sycl::group_barrier(item.get_group());
                        }
                    }
                    if (!recv_uncached && red_vec > 1) {
                        // ---- Vectorized reduce (DEEP_EP_LL_REDUCE_VEC=8, default).
                        // One 16-byte load per top-k source per 8 output elements, and the
                        // topk_idx/topk_weight lookups amortized over those 8 elements.
                        // BF16->float is a raw 16-bit shift (no conversion instruction).
                        using v4u = sycl::vec<uint32_t, 4>;
                        constexpr int kV = kLLReduceVecElems;
                        const int vec_per_row = hidden / kV;
                        const size_t vunits = static_cast<size_t>(num_combined_tokens) * vec_per_row;
                        for (size_t u = global_id; u < vunits; u += global_size) {
                            const int token_idx = static_cast<int>(u / vec_per_row);
                            const int h0 = static_cast<int>(u % vec_per_row) * kV;
                            float acc[kV];
#pragma unroll
                            for (int i = 0; i < kV; ++i)
                                acc[i] = 0.0f;
                            for (int k = 0; k < num_topk; ++k) {
                                const int expert = static_cast<int>(topk_idx[token_idx * num_topk + k]);
                                if (expert < 0 || expert >= num_experts)
                                    continue;
                                const int src_rank = expert / num_local_experts;
                                if (ll_rank_masked(mask_buffer_ptr, src_rank))
                                    continue;
                                const float w = topk_weights[token_idx * num_topk + k];
                                // PUSH: row already stored in OUR combine_data (local read, made
                                // visible by kernel-entry acquire). PULL: read across PCIe from owner.
                                const int le_r = expert % num_local_experts;
                                auto* local_row = combine_data +
                                    (static_cast<size_t>(combine_push ? expert : (rank * num_local_experts + le_r)) *
                                         num_max_dispatch_tokens_per_rank +
                                     token_idx) *
                                        hidden_bytes;
                                auto* src_row =
                                    (combine_push || src_rank == rank) ? local_row : ill_peer_ptr(peer_bases, base, local_row, src_rank);
                                if (src_row == nullptr)
                                    continue;
                                const auto* row = reinterpret_cast<const uint32_t*>(src_row);
                                const v4u val = *reinterpret_cast<const v4u*>(row + (h0 >> 1));
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const uint32_t b = val[j];
                                    acc[j * 2 + 0] += w * sycl::bit_cast<float>(b << 16);
                                    acc[j * 2 + 1] += w * sycl::bit_cast<float>(b & 0xFFFF0000u);
                                }
                            }
                            v4u o;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t lo = sycl::bit_cast<uint16_t>(bf16_from_float(acc[j * 2 + 0]));
                                const uint32_t hi = sycl::bit_cast<uint16_t>(bf16_from_float(acc[j * 2 + 1]));
                                o[j] = lo | (hi << 16);
                            }
                            auto* orow = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(token_idx) * hidden);
                            *reinterpret_cast<v4u*>(orow + (h0 >> 1)) = o;
                        }
                        return;
                    }
                    for (size_t idx = global_id; idx < reduce_work; idx += global_size) {
                        const int token_idx = static_cast<int>(idx / hidden);
                        const int h = static_cast<int>(idx % hidden);
                        float acc = 0.0f;
                        for (int k = 0; k < num_topk; ++k) {
                            const int expert = static_cast<int>(topk_idx[token_idx * num_topk + k]);
                            if (expert < 0 || expert >= num_experts)
                                continue;
                            const int src_rank = expert / num_local_experts;
                            if (ll_rank_masked(mask_buffer_ptr, src_rank))
                                continue;
                            const int le_r = expert % num_local_experts;
                            auto* local_row = combine_data +
                                (static_cast<size_t>(combine_push ? expert : (rank * num_local_experts + le_r)) *
                                     num_max_dispatch_tokens_per_rank +
                                 token_idx) *
                                    hidden_bytes;
                            auto* src_row =
                                (combine_push || src_rank == rank) ? local_row : ill_peer_ptr(peer_bases, base, local_row, src_rank);
                            if (src_row == nullptr)
                                continue;
                            const auto* value = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(src_row);
                            const float fv = recv_uncached ? static_cast<float>(uc_load(value + h)) : static_cast<float>(value[h]);
                            acc += fv * topk_weights[token_idx * num_topk + k];
                        }
                        out[static_cast<size_t>(token_idx) * hidden + h] = bf16_from_float(acc);
                    }
                });
        });
        (void)combine_wait_recv_cost_stats;
    }
}

}  // namespace intranode_ll
}  // namespace deep_ep
