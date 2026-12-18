#include <c10/util/Float8_e4m3fn.h>

#include <cstdio>
#include <cstdlib>

#include "api.hpp"

#ifdef DEEP_EP_ENABLE_ISHMEM
#include <ishmem.h>
#include <ishmemx.h>
#endif

// ============================================================================
// Low-latency dispatch & combine: a PHASE-SPLIT design (two kernels per
// collective). There is no longer a runtime-selectable "barrier" vs "flag" path
// -- the earlier two-path split (env DEEP_EP_LL_FLAG_PROGRESS, selected by a
// now-removed ll_flag_progress()) is gone. The previous SINGLE fused kernel
// (put -> in-kernel GridBarrier -> recv) has also been replaced: the KERNEL
// BOUNDARY between the two launches provides the grid-wide ordering, so no
// device-side GridBarrier is used anywhere in the active path.
//
// Dispatch:
//   Kernel 1 (LLDispatchSendKernel) - cast + IBGDA-put every token to its top-k
//     expert slots. No counting, no finish-counter, no grid barrier.
//   Kernel 2 (LLDispatchRecvKernel) - Phase A histograms topk_idx and posts the
//     per-(local_expert, src_rank) count flag; Phase B polls that flag and copies
//     the received messages into the packed output. An intra-WG group_barrier
//     covers the self path (src_rank == rank) between Phase A and Phase B.
// Combine:
//   Kernel 1 (LLCombineSendKernel) - per-token IBGDA sends + post/poll of the
//     arrival flags.
//   Kernel 2 (LLCombineReduceKernel) - grid-strided weighted top-k reduce over
//     the received rows.
//
// Synchronization:
//   - The KERNEL BOUNDARY between kernel 1 and kernel 2 provides grid-wide
//     ordering: once kernel 1 exits, every put has been posted and every
//     count/arrival flag has been observed, so kernel 2 sees a globally
//     consistent view without any device-side grid barrier.
//   - ONE cross-PE host ishmem_barrier_all() issued right before the launch. It
//     (a) supplies a cross-PCIe acquire so peer RDMA writes are observed and
//     (b) forces global iteration alignment (the count flags are NOT epoch-tagged,
//     so a stale flag from a prior iteration must not race a fresh one).
//   - Payload-before-flag ordering INSIDE kernel 1 is enforced without a grid
//     barrier: payload put and flag AMO target the same QP, so RC strict
//     send-queue ordering plus an optional flag flush guarantee the payload lands
//     first; no finish counter is needed because the kernel boundary already
//     orders the two phases. The receiver
//     spin-polls the per-channel cross-PE arrival flag (bounded by
//     DEEP_EP_LL_POLL_CAP).
//
// Fine-grained memory-ordering of the RDMA flag/payload traffic is tunable inside
// the send kernels (these are knobs, NOT separate paths):
//   - DEEP_EP_LL_FLAG_SENDER_FENCE : flush uc_store-d flag bytes out to the domain
//     the NIC DMA-reads, so it never transmits a stale value (ll_flag_sender_fence).
//   - DEEP_EP_LL_FLAG_RECV_ACQ     : receiver acquire mode -- one system-scope
//     acquire + cached bulk reads vs per-byte uncached reads (ll_flag_recv_acq).
//   - DEEP_EP_LL_FLAG_LSC          : flag-read primitive, hint-based uc_load vs
//     explicit LSC uncached load (ll_flag_lsc_mode / ll_read_flag).
// uc_load is a genuine uncached load (equivalent to explicit LSC .uc.uc asm), the
// correct way to read a freshly RDMA-delivered flag without relying on the barrier.
// ============================================================================

namespace deep_ep {
namespace internode_ll {
namespace {

class CleanLowLatencyBufferKernel;
class UpdateMaskBufferKernel;
class QueryMaskBufferKernel;
class CleanMaskBufferKernel;

// Multi-work-group low-latency kernels: the only dispatch/combine kernels here.
template <typename in_t, bool kMXFP8>
class LLDispatchSendKernel;
template <typename in_t, bool kMXFP8>
class LLDispatchRecvKernel;
template <typename dtype_t>
class LLCombineSendKernel;
template <typename dtype_t>
class LLCombineReduceKernel;

// Unified per-token message: [int4 header (src_idx + 3 reserved)]
// [payload (fp8 | bf16)] [fp8 scale_inv floats]. num_bytes_per_msg is sized at the
// bf16 max (which is >= the fp8 size) so a single allocation serves both dtypes.
inline size_t ll_num_bytes_per_msg(int hidden) {
    const int num_scales = (hidden % 128 == 0) ? hidden / 128 : 0;
    const size_t bf16 = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    const size_t fp8 = static_cast<size_t>(hidden) + static_cast<size_t>(num_scales) * sizeof(float);
    return sizeof(int) * 4 + std::max(bf16, fp8);
}

struct LowLatencyLayout {
    size_t combine_data_bytes;
    size_t combine_flag_bytes;
    size_t mask_bytes;

    // Dispatch unified-message regions: rdma_recv_x / rdma_x / rdma_recv_count.
    size_t dispatch_data_offset;   // rdma_recv_x: num_dispatch_slots * num_bytes_per_msg
    size_t rdma_x_offset;          // rdma_x    : num_max_dispatch_tokens * num_bytes_per_msg (send staging)
    size_t dispatch_count_offset;  // rdma_recv_count: num_local_experts*num_ranks*2 longs (double-buffered flag)
    // Combine staging/regions (unchanged; still per-hidden-row arrays).
    size_t send_data_offset;
    size_t send_count_offset;
    size_t combine_data_offset;
    size_t combine_flag_offset;
    size_t mask_offset;
    size_t sync_offset;
    size_t slot_counter_offset;  // num_experts ints: per-expert atomic slot counter.
    size_t total_bytes;
};

// MUST match deep_ep.cpp::get_low_latency_buffer_layout exactly.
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
    // --- Dispatch unified-message regions (recv_x / send staging / count flag).
    l.dispatch_data_offset = add(num_dispatch_slots * msg_bytes);
    l.rdma_x_offset = add(static_cast<size_t>(num_max_dispatch_tokens_per_rank) * msg_bytes);
    // Double-buffered count flag: 2 parity slots per (local_expert, src_rank).
    l.dispatch_count_offset = add(static_cast<size_t>(num_local_experts) * num_ranks * 2 * sizeof(long));
    // --- Combine staging/regions.
    l.send_data_offset = add(num_send_slots * hidden_bytes);
    l.send_count_offset = add(static_cast<size_t>(num_ranks) * num_local_experts * sizeof(int));
    l.combine_data_offset = add(l.combine_data_bytes);
    l.combine_flag_offset = add(l.combine_flag_bytes);
    l.mask_offset = add(l.mask_bytes);
    l.sync_offset = add(static_cast<size_t>(num_ranks) * sizeof(int));
    // Per-expert global atomic slot counter, num_experts ints.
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

// Flag-read primitive for DEEP_EP_LL_FLAG_LSC: 0 (default) = hint-based uncached
// uc_load; 1 = explicit LSC uncached load; >=2 also issues an invalidate fence.
inline int ll_flag_lsc_mode() {
    const char* env = std::getenv("DEEP_EP_LL_FLAG_LSC");
    if (env != nullptr && env[0] != '\0') {
        int v = std::atoi(env);
        if (v > 0)
            return v;
    }
    return 0;
}

// Sender-side flush fence between the uc_store'd flag value and the flag put, so
// the NIC never DMA-reads a stale value. DEFAULT 1 = sycl release fence (required
// for 2-node correctness); 0 = none (reproduces the bug); 2 = explicit LSC evict.
inline int ll_flag_sender_fence() {
    const char* env = std::getenv("DEEP_EP_LL_FLAG_SENDER_FENCE");
    if (env != nullptr && env[0] != '\0') {
        int v = std::atoi(env);
        if (v >= 0)
            return v;
    }
    return 1;
}

// Work-group sizing for the LL dispatch/combine kernels: 32 warps per channel,
// dropped to 8 once num_experts over-subscribes the compute units
// (grid = num_experts WGs). DEEP_EP_LL_NUM_WARPS overrides; result > num_topk.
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

// DEEP_EP_LL_INTRANODE_PCIE: for same-node peers (IPC-mapped via iSHMEM), replace
// the ishmem RDMA-put + AMO flag with direct PCIe P2P stores (ishmem_ptr() returns
// a writable pointer for local peers, nullptr for cross-node). Default ON.
inline bool ll_intranode_pcie_enabled() {
    const char* env = std::getenv("DEEP_EP_LL_INTRANODE_PCIE");
    return env == nullptr || env[0] != '0';
}

// DEEP_EP_LL_FLAG_NBI_AMO: use the non-blocking atomic add for flag posts instead
// of the blocking one (which polls a CQE per flag and stalls at high expert
// counts). Same-QP RC ordering still guarantees the flag lands after the
// payload. Default ON; requires an iSHMEM archive with the NBI AMO API.
inline bool ll_flag_nbi_amo() {
    const char* env = std::getenv("DEEP_EP_LL_FLAG_NBI_AMO");
    return env == nullptr || env[0] != '0';
}

// Channel packing: dispatch-recv/combine-send kernels normally launch one WG per
// channel (grid = num_experts), wasting WG launch/occupancy overhead when per-
// channel work is small. DEEP_EP_LL_PACK_CHANNELS packs C channels per WG (auto =
// ceil(num_experts/num_device_sms), so C==1 when num_experts <= compute units).
inline int ll_pack_channels(int num_experts, int num_device_sms) {
    int c = 0;
    if (const char* env = std::getenv("DEEP_EP_LL_PACK_CHANNELS"))
        c = std::atoi(env);
    if (c <= 0)
        c = (num_experts + std::max(num_device_sms, 1) - 1) / std::max(num_device_sms, 1);
    return std::max(1, std::min(c, std::max(num_experts, 1)));
}

// DEEP_EP_LL_REDUCE_VEC: BF16 elements per work-item per grid-stride step in the
// combine reduce kernel. 1 = scalar (2-byte loads); 8 = vectorized (default, one
// 16-byte load per top-k source per 8 elements). Requires hidden % 8 == 0, else
// it silently falls back to scalar.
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

// DEEP_EP_LL_REDUCE_ACQ: granularity of the system-scope acquire that makes the
// NIC-written combine_data visible. 1 = per work-item (default); 2 = per sub-
// group; 3 = per work-group. All are correct; 2/3 can trigger a latency tail at
// low expert counts, so 1 is the default.
inline int ll_reduce_acq() {
    const char* e = std::getenv("DEEP_EP_LL_REDUCE_ACQ");
    if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 3)
            return v;
    }
    return 1;
}

// Work-group count for the token-parallel combine-reduce kernel. Pure local-
// memory reads (no IBGDA commit gate) let this grid oversubscribe, so default to
// a multiple of the compute units capped at kLLConsumeMaxWGs; override via env.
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

// Device-side flag read for the int64/long dispatch_count & combine_flag slots
// (posted with the native single-FADD ishmemx_long_atomic_add_qp). Each flag is a
// full 8-byte word, so no lsc_uc_load_i32 subword path -- a hint-based uncached
// uc_load<long> (optionally preceded by the sysacq invalidate fence) suffices.
inline long ll_read_flag64(const long* p, int lsc_mode) {
#ifdef __SYCL_DEVICE_ONLY__
    if (lsc_mode >= 2) {
        lsc_fence_sysacq();
    }
#endif
    return uc_load<long>(p);
}

// Device-side sender-side flush fence (see ll_flag_sender_fence). Forces freshly
// uc_store-d staging bytes out to the memory domain the NIC DMA-reads.
inline void ll_sender_flush(int mode) {
#ifdef __SYCL_DEVICE_ONLY__
    if (mode == 1) {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    } else if (mode >= 2) {
        lsc_fence_sysrel();
    }
#endif
    (void)mode;
}

// Receiver bulk-read acquire mode: 0 = per-byte uncached uc_load (slower
// fallback); 1 = one system-scope acquire then cached reads (default, correct
// and never slower).
inline int ll_flag_recv_acq() {
    const char* env = std::getenv("DEEP_EP_LL_FLAG_RECV_ACQ");
    if (env != nullptr && env[0] != '\0') {
        int v = std::atoi(env);
        if (v == 0 || v == 1)
            return v;
    }
    return 1;
}

// Device-side receiver acquire/invalidate (see ll_flag_recv_acq). Issued ONCE per
// work-item at the start of the payload-read kernel, before any cached load.
inline void ll_recv_acquire(int mode) {
#ifdef __SYCL_DEVICE_ONLY__
    if (mode == 1) {
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    }
#endif
    (void)mode;
}

// Spin-poll iteration cap for flag waits (bounded busy-spin; overridable via
// DEEP_EP_LL_POLL_CAP). On timeout the slot decodes as "0 tokens". Default 50M
// gives ample margin over observed cold-start sender->receiver skew.
inline uint64_t ll_poll_cap() {
    const char* env = std::getenv("DEEP_EP_LL_POLL_CAP");
    if (env != nullptr && env[0] != '\0') {
        long long v = std::atoll(env);
        if (v > 0)
            return static_cast<uint64_t>(v);
    }
    return static_cast<uint64_t>(50) * 1000 * 1000;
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

// Uncached variant of coop_copy_bytes: reads the source through uc_load since the
// GPU L2 is not coherent with external PCIe-P2P RDMA writes and symmetric-heap
// addresses are reused each iteration, so a cached load can return stale lines.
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

// IPC / PCIe-P2P payload copy: each lane copies its own contiguous chunk with
// cached 16-byte SIMD vector stores. Safe because every callsite issues a
// system-release fence before the flag write that publishes visibility.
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

// FP8 scale computation. Caller floors amax at kFP8Margin (1e-4). round_scale
// uses the bit-exact fast_log2_ceil/fast_pow2 integer-exponent path (NOT
// ceil(log2)/exp2), so the scale is an exact power of two.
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

// Stack-call-free bf16 -> float: `sycl::ext::oneapi::bfloat16`'s conversion
// operators lower to devicelib stack calls that collide with SPIR-V NamedBarrier
// (see csrc/xpu/named_barrier_usage.md). Doing the widening by hand avoids that.
inline __attribute__((always_inline)) float ll_bf16_to_float(uint16_t bits) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

// kStoreUC selects uc_store (self write-through into the symmetric recv region so a
// later uc_load reader observes it) vs a plain cached store (remote send staging,
// flushed by a system-release fence before the RDMA put).
template <bool kStoreUC>
inline void coop_cast_bf16_to_fp8(uint8_t* dst_fp8,
                                  float* dst_scales,
                                  const sycl::ext::oneapi::bfloat16* src,
                                  int num_scales,
                                  bool round_scale,
                                  const sycl::sub_group& sg,
                                  int lane,
                                  int sg_size) {
    const int per_lane = 128 / sg_size;  // 4 for the reqd sub-group size 32
    for (int blk = 0; blk < num_scales; ++blk) {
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
        if (lane == 0) {
            if constexpr (kStoreUC) {
                uc_store<float>(&dst_scales[blk], scale_inv);
            } else {
                dst_scales[blk] = scale_inv;
            }
        }
        for (int j = 0; j < per_lane; ++j) {
            const int idx = base + lane * per_lane + j;
            const uint8_t b = c10::Float8_e4m3fn(vals[j] * scale).x;
            if constexpr (kStoreUC) {
                uc_store<uint8_t>(&dst_fp8[idx], b);
            } else {
                dst_fp8[idx] = b;
            }
        }
    }
}

#ifdef DEEP_EP_ENABLE_ISHMEM
// Multi-sub-group cooperative bf16->fp8 cast: like coop_cast_bf16_to_fp8<false>
// but each caster sub-group owns a STRIDE of the 128-channel blocks (blk = warp_id;
// blk += num_caster_warps) so several sub-groups cast ONE token's message
// together. Plain (cached) stores; the caller issues a system-release fence
// before the RDMA put.
//
// kMXFP8: each 128-channel chunk is split into four 32-channel MX blocks with
// power-of-two scales; the four UE8M0 bytes land in the chunk's 4-byte scale
// slot, so `dst_scales` is then a byte array of hidden/32 entries.
template <typename dtype_t, bool kMXFP8>
inline void cast_token_fp8_strided(uint8_t* dst_fp8,
                                   void* dst_scales,
                                   const typename EpDtypeTraits<dtype_t>::raw_t* src,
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
            const float fv = EpDtypeTraits<dtype_t>::to_float(src[base + lane * per_lane + j]);
            vals[j] = fv;
            amax = sycl::fmax(amax, sycl::fabs(fv));
        }
        float scale, scale_inv;
        if constexpr (kMXFP8) {
            // Lanes [k*lanes_per_mx, (k+1)*lanes_per_mx) hold MX block k of this chunk.
            const int lanes_per_mx = 32 / per_lane;
            for (int off = lanes_per_mx / 2; off > 0; off /= 2)
                amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, off));
            ll_calc_fp8_scales(amax, scale, scale_inv, true);
            if (lane % lanes_per_mx == 0)
                static_cast<uint8_t*>(dst_scales)[blk * 4 + lane / lanes_per_mx] = ue8m0_from_float(scale_inv);
        } else {
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            ll_calc_fp8_scales(amax, scale, scale_inv, round_scale);
            if (lane == 0)
                static_cast<float*>(dst_scales)[blk] = scale_inv;
        }
        for (int j = 0; j < per_lane; ++j) {
            const int idx = base + lane * per_lane + j;
            dst_fp8[idx] = c10::Float8_e4m3fn(vals[j] * scale).x;
        }
    }
}

#endif

}  // namespace

void clean_low_latency_buffer(int* clean_0,
                              int num_clean_int_0,
                              int* clean_1,
                              int num_clean_int_1,
                              int rank,
                              int num_ranks,
                              int* mask_buffer_ptr,
                              int* sync_buffer_ptr,
                              sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    queue.wait();
    if (sync_buffer_ptr == nullptr) {
        internode::barrier();
    }
#endif
    const int total = num_clean_int_0 + num_clean_int_1;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<CleanLowLatencyBufferKernel>(sycl::range<1>(total), [=](sycl::id<1> id) {
            int i = static_cast<int>(id[0]);
            if (i < num_clean_int_0) {
                clean_0[i] = 0;
            } else if (clean_1 != nullptr) {
                clean_1[i - num_clean_int_0] = 0;
            }
        });
    });
#ifdef DEEP_EP_ENABLE_ISHMEM
    queue.wait();
    if (sync_buffer_ptr == nullptr) {
        internode::barrier();
    }
#else
    (void)rank;
    (void)num_ranks;
    (void)mask_buffer_ptr;
    (void)sync_buffer_ptr;
#endif
}

void update_mask_buffer(int* mask_buffer_ptr, int rank_to_mask, bool mask, sycl::queue& queue) {
    queue.submit(
        [&](sycl::handler& cgh) { cgh.single_task<UpdateMaskBufferKernel>([=]() { mask_buffer_ptr[rank_to_mask] = mask ? 1 : 0; }); });
}

void query_mask_buffer(int* mask_buffer_ptr, int num_ranks, int* output_mask_tensor, sycl::queue& queue) {
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<QueryMaskBufferKernel>(sycl::range<1>(num_ranks), [=](sycl::id<1> id) {
            int rank = static_cast<int>(id[0]);
            output_mask_tensor[rank] = mask_buffer_ptr[rank];
        });
    });
}

void clean_mask_buffer(int* mask_buffer_ptr, int num_ranks, sycl::queue& queue) {
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<CleanMaskBufferKernel>(sycl::range<1>(num_ranks),
                                                [=](sycl::id<1> id) { mask_buffer_ptr[static_cast<int>(id[0])] = 0; });
    });
}

// `in_t` is the input activation type: ep_bf16_t (optionally cast to fp8 on
// the fly when use_fp8) or c10::Float8_e4m3fn (pre-quantized; x_scales pass through).
// `kMXFP8` (bf16 input only) casts to e4m3 with one UE8M0 scale per 32 channels
// and returns float8_e8m0fnu scales [num_local_experts, slots, hidden / 32].
template <typename in_t, bool kMXFP8>
static void dispatch_impl(void* packed_recv_x,
                          void* packed_recv_x_scales,
                          int* packed_recv_src_info,
                          int64_t* packed_recv_layout_range,
                          int* packed_recv_count,
                          int* cumulative_local_expert_recv_stats,
                          int64_t* dispatch_wait_recv_cost_stats,
                          void* rdma_buffer,
                          int* mask_buffer_ptr,
                          const void* x,
                          const float* x_scales,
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
#ifndef DEEP_EP_ENABLE_ISHMEM
    TORCH_CHECK(false, "XPU low-latency dispatch requires iSHMEM support");
#else
    constexpr bool kFP8Input = std::is_same_v<in_t, c10::Float8_e4m3fn>;
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    TORCH_CHECK(!kFP8Input || (use_fp8 && x_scales != nullptr && !round_scale),
                "FP8 low-latency input requires x_scales and no round_scale");
    TORCH_CHECK(!kMXFP8 || (!kFP8Input && use_fp8 && !use_ue8m0), "MXFP8 low-latency dispatch requires BF16 input and no UE8M0 packing");
    auto layout = make_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    const int num_local_experts = num_experts / num_ranks;
    const int num_scales = (hidden % 128 == 0) ? hidden / 128 : 0;
    const size_t msg_bytes = ll_num_bytes_per_msg(hidden);
    // Input row stride (fp8 input: 1 byte per element).
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(in_t);
    // Wire message = [int4 header][payload][fp8 scales]; `used_bytes` is the
    // transferred prefix, `msg_bytes` the fixed dtype-independent slot stride.
    const size_t payload_bytes = use_fp8 ? static_cast<size_t>(hidden) : hidden_bytes;
    const size_t scales_off = sizeof(int) * 4 + payload_bytes;
    const size_t used_bytes = sizeof(int) * 4 + payload_bytes + (use_fp8 ? static_cast<size_t>(num_scales) * sizeof(float) : 0);

    auto* base = static_cast<uint8_t*>(rdma_buffer);
    auto* rdma_recv_x = base + layout.dispatch_data_offset;  // recv region: peers put messages here
    auto* rdma_x = base + layout.rdma_x_offset;              // send staging: one message per local token
    auto* rdma_recv_count = reinterpret_cast<long*>(base + layout.dispatch_count_offset);
    auto* slot_counter = reinterpret_cast<int*>(base + layout.slot_counter_offset);
    // No finish-counter/GridBarrier buffers: the kernel boundary replaces them.

    const size_t recv_src_elems = static_cast<size_t>(num_local_experts) * num_ranks * num_max_dispatch_tokens_per_rank;
    const uint64_t poll_cap = ll_poll_cap();
    const int flag_lsc_mode = ll_flag_lsc_mode();
    const int flag_sender_fence = ll_flag_sender_fence();
    const int flag_recv_acq = ll_flag_recv_acq();
    const bool recv_uncached = (flag_recv_acq == 0);
    const bool intranode_pcie = ll_intranode_pcie_enabled();
    const int dispatch_parity = cur_parity & 1;
    const int num_recv_channels = num_local_experts * num_ranks;
    const int dst_scale_stride = use_ue8m0 ? ((num_scales + 3) / 4) : num_scales;
    auto* dst_scale_float = static_cast<float*>(packed_recv_x_scales);
    auto* dst_scale_int = static_cast<int32_t*>(packed_recv_x_scales);
    auto* dst_data = static_cast<uint8_t*>(packed_recv_x);

    // Grid = num_experts work-groups; num_warps_per_group=32 when num_experts <=
    // compute units.
    const int num_device_sms = static_cast<int>(queue.get_device().get_info<sycl::info::device::max_compute_units>());
    // Force num_warp_groups=1 so E > SMs over-subscribes the grid instead of failing.
    int num_warp_groups = 1;
    int num_warps_per_group = ll_num_warps(num_topk, num_experts, num_device_sms);
    const int num_warps = num_warp_groups * num_warps_per_group;  // sub-groups per WG
    const int num_sms = num_experts;                              // grid (work-groups)
    const int wg_size = num_warps * 32;
    TORCH_CHECK(num_topk + 1 <= num_warps, "LL dispatch requires num_warps > num_topk");
    TORCH_CHECK(num_warps_per_group > 1, "LL dispatch requires num_warps_per_group > 1 (recv overlap)");
    // This fused XPU kernel is correct only for num_warp_groups == 1 (forced above).
    TORCH_CHECK(num_warp_groups == 1, "XPU LL dispatch requires num_warp_groups == 1 (forced above); got ", num_warp_groups);

    // Zero caller outputs + workspace.
    queue.memset(packed_recv_count, 0, static_cast<size_t>(num_local_experts) * sizeof(int));
    queue.memset(packed_recv_src_info, 0xFF, recv_src_elems * sizeof(int));
    queue.memset(slot_counter, 0, static_cast<size_t>(num_experts) * sizeof(int));

    // Kernel 1 (LLDispatchSendKernel): cast + IBGDA-warp-put every token to its
    // top-k expert slots. Kernel 2 (LLDispatchRecvKernel): Phase A histograms
    // topk_idx and posts the count flag; Phase B polls it and copies messages.
    // Send grid is capped at num_device_sms (IBGDA commit gate makes extra
    // non-co-resident WGs pure overhead); DEEP_EP_LL_SEND_WGS overrides.
    int send_wgs = std::min(num_sms, num_device_sms);
    const int pack_channels = ll_pack_channels(num_experts, num_device_sms);
    if (const char* se = std::getenv("DEEP_EP_LL_SEND_WGS")) {
        const int v = std::atoi(se);
        if (v > 0)
            send_wgs = v;
    }

    // ---- Send-side token split (DEEP_EP_LL_SEND_TOK_SPLIT) ----
    // Splits the WG into `tok_split` casting teams, each casting and putting its
    // own token so every warp stays busy. Safe because dispatch slots are
    // unordered and the receiver recovers token identity from the message header.
    const int tok_split_max = num_warps;
    // Auto default: never split finer than tokens-per-WG feed, and never shrink
    // a team below kMinTeamWarps (too few warps starves a token's cast).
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
    // A per-team sub-group-SUBSET barrier was tried and does not work on BMG (see
    // csrc/xpu/named_barrier_usage.md), so the whole-WG barrier below is used
    // instead; it is legal since every warp executes the same iteration count.
    {
        static int logged = -1;
        if (logged != tok_split) {
            logged = tok_split;
            std::fprintf(stderr,
                         "[DeepEP] LL dispatch send: tok_split=%d (max %d) team_warps=%d "
                         "live put warps/WG=%d of %d cast->put barrier=%s\n",
                         tok_split,
                         tok_split_max,
                         team_warps,
                         tok_split * std::min(team_warps, topk_div),
                         num_warps,
                         team_warps == 1 ? "NONE (1-warp teams)" : "whole-WG");
        }
    }

    // ---- Kernel 1: cast + put every token to its top-k experts (no counting). ----
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<LLDispatchSendKernel<in_t, kMXFP8> >(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(send_wgs) * wg_size), sycl::range<1>(wg_size)),
            [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                auto group = item.get_group();
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group_linear_id());
                const int warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sg_size = static_cast<int>(sg.get_local_range()[0]);
                // No counter warp: all warps cast cooperatively.
                const int caster_tid = warp_id * 32 + lane;
                const int num_caster_threads = num_warps * 32;
                // Casting team this warp belongs to (see DEEP_EP_LL_SEND_TOK_SPLIT).
                const int team_id = warp_id / team_warps;
                const int team_warp = warp_id % team_warps;
                const int team_tid = team_warp * 32 + lane;
                (void)caster_tid;
                (void)num_caster_threads;
                (void)topk_div;

                // Block 0 cleans the opposite-parity rdma_recv_count.
                if (sm_id == 0 && warp_id == 0) {
                    const int clean_parity = 1 - dispatch_parity;
                    for (int i = lane; i < num_recv_channels; i += sg_size)
                        uc_store<long>(&rdma_recv_count[i * 2 + clean_parity], 0L);
                }

                // Token loop striped across the send grid. Each team casts its OWN token
                // and then issues that token's top-k puts, so a team never depends on
                // another team's cast (see `team_warps == 1` below).
                for (int base = sm_id * tok_split; base < num_tokens; base += send_wgs * tok_split) {
                    // ---- Cast phase: team `team_id` casts token `base + team_id`. ----
                    const int t = base + team_id;
                    uint8_t* msg = rdma_x + static_cast<size_t>(t) * msg_bytes;
                    if (t < num_tokens) {
                        int* hdr = reinterpret_cast<int*>(msg);
                        const uint8_t* src_row = static_cast<const uint8_t*>(x) + static_cast<size_t>(t) * hidden_bytes;
                        if (team_tid == 0)
                            hdr[0] = t;  // source token index
                        if constexpr (kFP8Input) {
                            // Pre-quantized: copy the fp8 row and its scales verbatim.
                            coop_copy_bytes(msg + sizeof(int) * 4, src_row, payload_bytes, team_tid, team_threads);
                            auto* msg_scales = reinterpret_cast<float*>(msg + scales_off);
                            for (int s = team_tid; s < num_scales; s += team_threads)
                                msg_scales[s] = x_scales[static_cast<size_t>(t) * num_scales + s];
                        } else {
                            if (use_fp8) {
                                cast_token_fp8_strided<in_t, kMXFP8>(msg + sizeof(int) * 4,
                                                                     msg + scales_off,
                                                                     reinterpret_cast<const typename EpDtypeTraits<in_t>::raw_t*>(src_row),
                                                                     num_scales,
                                                                     round_scale,
                                                                     sg,
                                                                     lane,
                                                                     sg_size,
                                                                     team_warp,
                                                                     team_warps);
                            } else {
                                coop_copy_bytes(msg + sizeof(int) * 4, src_row, payload_bytes, team_tid, team_threads);
                            }
                        }
                    }
                    // Device-scope release: make the cast bytes NIC-visible before the
                    // doorbell (a WG-scope group_barrier alone does not).
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    // Cast->put rendezvous: team_warps==1 needs no barrier (same
                    // sub-group); otherwise fall back to the whole-WG barrier (a
                    // sub-group-SUBSET barrier is not usable in this kernel, see
                    // named_barrier_usage.md).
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
                            // Same-node peer (or self): write directly over PCIe P2P if
                            // IPC-mapped; otherwise fall back to the ishmem RDMA-put.
                            uint8_t* peer_dst = nullptr;
                            if (dst_rank == rank) {
                                peer_dst = dst;
                            } else if (intranode_pcie) {
                                peer_dst = static_cast<uint8_t*>(ishmem_ptr(dst, dst_rank));
                            }
                            if (peer_dst != nullptr)
                                coop_copy_bytes_ipc(peer_dst, msg, used_bytes, lane, sg_size);
                            else
                                ishmemx_putmem_nbi_subgroup(dst, msg, used_bytes, dst_rank, static_cast<unsigned int>(le), true, sg, false);
                        }
                    }
                }
            });
    });

    // ---- Kernel 2: post count flags (phase A) then poll + copy messages (phase B). ----
    // Channel packing lets each work-group own `pack_channels` channels, shrinking
    // the grid from num_experts to recv_wgs. Phase A runs for all owned channels
    // before any Phase B poll, so packing cannot deadlock against a lagging peer.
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
        cgh.parallel_for<LLDispatchRecvKernel<in_t, kMXFP8> >(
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
                // sm_id/pack_channels/ch are all WG-uniform, so every barrier below is
                // reached by every warp. Pass A posts the count flag for every owned
                // channel before Pass B polls any of them.
                for (int ch = 0; ch < pack_channels; ++ch) {
                    const int responsible_expert_idx = sm_id * pack_channels + ch;

                    // Phase A: count tokens sent to responsible_expert_idx and post the
                    // count flag (-count-1); only warp 0 counts.
                    if (responsible_expert_idx < num_experts && warp_id == 0) {
                        const int dst_rank = responsible_expert_idx / num_local_experts;
                        const int le = responsible_expert_idx % num_local_experts;
                        int cnt = 0;
                        for (int i = lane; i < num_tokens * num_topk; i += sg_size)
                            if (static_cast<int>(topk_idx[i]) == responsible_expert_idx)
                                ++cnt;
                        cnt = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
                        if (lane == 0) {
                            const int slot = (le * num_ranks + rank) * 2 + dispatch_parity;
                            if (!ll_rank_masked(mask_buffer_ptr, dst_rank)) {
                                long* flag_addr = &rdma_recv_count[slot];
                                long* peer_flag = nullptr;
                                if (dst_rank == rank) {
                                    peer_flag = flag_addr;
                                } else if (intranode_pcie) {
                                    peer_flag = static_cast<long*>(ishmem_ptr(flag_addr, dst_rank));
                                }
                                if (peer_flag != nullptr) {
                                    // Same-node (or self): order the peer-written payload
                                    // before the flag with a system-scope release.
                                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                    uc_store<long>(peer_flag, static_cast<long>(-cnt - 1));
                                } else {
                                    ll_sender_flush(flag_sender_fence);
                                    ishmemx_long_atomic_add_qp(
                                        flag_addr, static_cast<long>(-cnt - 1), dst_rank, static_cast<unsigned int>(le));
                                }
                            }
                        }
                    }
                }  // end pass A channel loop
                // Makes the self-channel counts (written above by this WG) visible to
                // Phase B's poll; cross-rank channels land via AMO and need no barrier.
                sycl::group_barrier(group);

                // Pass B: poll + copy for every channel this work-group owns.
                for (int ch = 0; ch < pack_channels; ++ch) {
                    const int responsible_expert_idx = sm_id * pack_channels + ch;

                    // Warp group `warp_group_id` handles this channel; sub-warp 1 waits
                    // for the count flag, overlapping with sub-warp 0.
                    if (responsible_expert_idx < num_experts) {
                        const int src_rank = responsible_expert_idx / num_local_experts;
                        const int local_expert = responsible_expert_idx % num_local_experts;
                        if (sub_warp_id == 1 && lane == 0) {
                            int count = 0;
                            if (!ll_rank_masked(mask_buffer_ptr, src_rank)) {
                                const int cslot = (local_expert * num_ranks + src_rank) * 2 + dispatch_parity;
                                uint64_t spins = 0;
                                long raw = 0;
                                while (true) {
                                    raw = ll_read_flag64(&rdma_recv_count[cslot], flag_lsc_mode);
                                    if (raw != 0)
                                        break;
                                    if (++spins >= poll_cap)
                                        break;
                                    visa_spin_hint();
                                }
                                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                                count = (raw == 0) ? 0 : static_cast<int>(-raw - 1);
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
                            // Sub-warps of this warp group copy tokens in parallel,
                            // strided by num_warps_per_group.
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
                                if constexpr (kMXFP8) {
                                    // Four UE8M0 bytes per word, copied bit-exact.
                                    const uint32_t* rscales = reinterpret_cast<const uint32_t*>(rmsg + scales_off);
                                    auto* dst_mx = static_cast<uint32_t*>(packed_recv_x_scales);
                                    for (int s = lane; s < num_scales; s += sg_size)
                                        dst_mx[dst_row * num_scales + s] = recv_uncached ? uc_load(&rscales[s]) : rscales[s];
                                } else if (use_fp8) {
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
    (void)dispatch_wait_recv_cost_stats;
#endif
}

// `dtype_t` is the expert-output / combined-output type (ep_bf16_t).
template <typename dtype_t>
static void combine_impl(void* combined_x,
                         void* rdma_buffer,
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
#ifndef DEEP_EP_ENABLE_ISHMEM
    TORCH_CHECK(false, "XPU low-latency combine requires iSHMEM support");
#else
    using Traits = EpDtypeTraits<dtype_t>;
    using raw_t = typename Traits::raw_t;
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    (void)zero_copy;
    auto layout = make_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
    const int num_local_experts = num_experts / num_ranks;
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(dtype_t);
    auto* base = static_cast<uint8_t*>(rdma_buffer);
    auto* send_data = base + layout.send_data_offset;
    auto* combine_data = base + layout.combine_data_offset;
    auto* combine_flag_i = reinterpret_cast<long*>(base + layout.combine_flag_offset);
    const int combine_parity = cur_parity & 1;

    const uint64_t poll_cap = ll_poll_cap();
    const int flag_lsc_mode = ll_flag_lsc_mode();
    const int flag_sender_fence = ll_flag_sender_fence();
    const int flag_recv_acq = ll_flag_recv_acq();
    const bool intranode_pcie = ll_intranode_pcie_enabled();

    // Grid = num_sms work-groups, one warp group per responsible expert. Sub-warps
    // send the combined output back to its origin token slot; sub-warp 1 posts the
    // arrival flag. Kernel 1 (LLCombineSendKernel) sends + posts/polls flags; the
    // kernel boundary hands off to kernel 2 (LLCombineReduceKernel)'s reduce.
    {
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
        // atomic_clean_flag: reuses the dispatch-only slot_counter region as free scratch.
        auto* clean_flag = reinterpret_cast<int*>(base + layout.slot_counter_offset);

        // Kernel 1 does the commit-gated per-token sends + flag post/poll; kernel 2
        // does the grid-strided weighted top-k reduce. The kernel boundary between
        // them replaces cg::this_grid().sync(): once kernel 1 exits, every flag has
        // been observed and combine_data is globally visible for kernel 2 to reduce.
        queue.memset(clean_flag, 0, sizeof(int));

        // Non-blocking flag post (default ON); see ll_flag_nbi_amo() for why same-QP
        // RC ordering makes this safe without any flush.
        const bool flag_nbi_amo = ll_flag_nbi_amo();

        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<LLCombineSendKernel<dtype_t> >(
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

                    // Clean opposite-parity combine_flag slots, then release
                    // atomic_clean_flag so flag posts wait for it.
                    if (sm_id == 0 && warp_group_id == 0 && sub_warp_id == 0) {
                        const int clean_parity = combine_parity ^ 1;
                        for (int i = lane; i < num_experts; i += sg_size)
                            uc_store<long>(&combine_flag_i[i * 2 + clean_parity], 0L);
                        sycl::group_barrier(sg);
                        if (lane == 0) {
                            // Order the zeroed slots before the counter bump.
                            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                            sycl::atomic_ref<int,
                                             sycl::memory_order::acq_rel,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>
                                cf(clean_flag[0]);
                            cf.fetch_add(num_experts);
                        }
                    }

                    // Pass A: for every owned channel, send tokens + post the arrival
                    // flag before any Pass B flag wait, so packing cannot deadlock.
                    for (int ch = 0; ch < pack_channels; ++ch) {
                        const int responsible_expert_idx = sm_id * pack_channels + ch;

                        // Each sub-warp strides this expert's tokens, copying each token's
                        // hidden row into staging then warp-putting it to its origin slot.
                        if (responsible_expert_idx < num_experts) {
                            const int dst_rank = responsible_expert_idx / num_local_experts;
                            const int le = responsible_expert_idx % num_local_experts;
                            const int global_expert = rank * num_local_experts + le;
                            int count = 0, begin = 0;
                            unpack_range(layout_range[le * num_ranks + dst_rank], count, begin);
                            const bool masked = ll_rank_masked(mask_buffer_ptr, dst_rank);
                            const size_t local_stride = static_cast<size_t>(num_ranks) * num_max_dispatch_tokens_per_rank;
                            const auto* local_x = static_cast<const uint8_t*>(x) + static_cast<size_t>(le) * local_stride * hidden_bytes;
                            const int* local_src_info = src_info + static_cast<size_t>(le) * local_stride;

                            if (!masked) {
                                for (int token_idx = begin + sub_warp_id; token_idx < begin + count; token_idx += num_warps_per_group) {
                                    int src_idx = (lane == 0) ? local_src_info[token_idx] : 0;
                                    src_idx = sycl::group_broadcast(sg, src_idx, 0);
                                    if (src_idx < 0 || src_idx >= num_max_dispatch_tokens_per_rank)
                                        continue;
                                    const size_t dst_slot = static_cast<size_t>(global_expert) * num_max_dispatch_tokens_per_rank + src_idx;
                                    uint8_t* dst = combine_data + dst_slot * hidden_bytes;
                                    const uint8_t* srcrow = local_x + static_cast<size_t>(token_idx) * hidden_bytes;
                                    // Same-node peer (or self): write directly via PCIe P2P;
                                    // cross-node peers fall through to the NIC put below.
                                    uint8_t* peer_dst = nullptr;
                                    if (dst_rank == rank) {
                                        peer_dst = dst;
                                    } else if (intranode_pcie) {
                                        peer_dst = static_cast<uint8_t*>(ishmem_ptr(dst, dst_rank));
                                    }
                                    if (peer_dst != nullptr) {
                                        coop_copy_bytes_ipc(peer_dst, srcrow, hidden_bytes, lane, sg_size);
                                    } else {
                                        // Remote: stage into symmetric send_data, flush, warp-put.
                                        uint8_t* stage = send_data + static_cast<size_t>(le * local_stride + token_idx) * hidden_bytes;
                                        coop_copy_bytes(stage, srcrow, hidden_bytes, lane, sg_size);
                                        sycl::group_barrier(sg);
                                        // Device-scope release suffices since the NIC DMAs GPU HBM.
                                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                                        ishmemx_putmem_nbi_subgroup(
                                            dst, stage, hidden_bytes, dst_rank, static_cast<unsigned int>(le), true, sg, false);
                                    }
                                }
                            }
                        }

                        // Warp-group barrier; with num_warp_groups==1 this is the
                        // whole-WG barrier, reached unconditionally by every warp.
                        sycl::group_barrier(group);

                        // Flag post (sub-warp 1, lane 0): wait for atomic_clean_flag, then
                        // post the arrival flag on the payload's own QP (self => uc_store).
                        {
                            if (responsible_expert_idx < num_experts && sub_warp_id == 1 && lane == 0) {
                                const int dst_rank = responsible_expert_idx / num_local_experts;
                                const int le = responsible_expert_idx % num_local_experts;
                                const int global_expert = rank * num_local_experts + le;
                                {
                                    uint64_t spins = 0;
                                    sycl::atomic_ref<int,
                                                     sycl::memory_order::relaxed,
                                                     sycl::memory_scope::device,
                                                     sycl::access::address_space::global_space>
                                        cf(clean_flag[0]);
                                    while (cf.load() == 0) {
                                        if (++spins >= poll_cap)
                                            break;
                                        visa_spin_hint();
                                    }
                                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                                }
                                if (!ll_rank_masked(mask_buffer_ptr, dst_rank)) {
                                    const int slot = global_expert * 2 + combine_parity;
                                    long* flag_addr = &combine_flag_i[slot];
                                    long* peer_flag = nullptr;
                                    if (dst_rank == rank) {
                                        peer_flag = flag_addr;
                                    } else if (intranode_pcie) {
                                        peer_flag = static_cast<long*>(ishmem_ptr(flag_addr, dst_rank));
                                    }
                                    if (peer_flag != nullptr) {
                                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                        uc_store<long>(peer_flag, 1L);
                                    } else {
                                        ll_sender_flush(flag_sender_fence);
                                        if (flag_nbi_amo) {
                                            // NBI AMO: non-blocking, no CQE poll; same-QP RC
                                            // ordering guarantees it lands after the payload.
                                            ishmemx_long_atomic_add_nbi_qp(flag_addr, 1L, dst_rank, static_cast<unsigned int>(le));
                                        } else {
                                            // Blocking atomic: polls CQE, stalls at high expert counts.
                                            ishmemx_long_atomic_add_qp(flag_addr, 1L, dst_rank, static_cast<unsigned int>(le));
                                        }
                                    }
                                }
                                sycl::atomic_ref<int,
                                                 sycl::memory_order::acq_rel,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    cf(clean_flag[0]);
                                cf.fetch_add(-1);
                            }
                        }
                    }  // end pass A channel loop

                    // Pass B: now that every owned channel's payload + flag has been posted,
                    // wait for the inbound flags.
                    for (int ch = 0; ch < pack_channels; ++ch) {
                        const int responsible_expert_idx = sm_id * pack_channels + ch;
                        if (responsible_expert_idx < num_experts && sub_warp_id == 0 && lane == 0) {
                            const int src_rank = responsible_expert_idx / num_local_experts;
                            if (src_rank != rank && !ll_rank_masked(mask_buffer_ptr, src_rank)) {
                                const int slot = responsible_expert_idx * 2 + combine_parity;
                                uint64_t spins = 0;
                                while (ll_read_flag64(&combine_flag_i[slot], flag_lsc_mode) == 0) {
                                    if (++spins >= poll_cap)
                                        break;
                                    visa_spin_hint();
                                }
                                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                            }
                        }
                    }

                    // Kernel boundary below: once this send/flag kernel exits, every
                    // expert flag has been observed and combine_data is visible to
                    // the reduce kernel.
                });
        });

        // ---- REDUCE KERNEL ----
        // Grid-strided weighted top-k reduction into combined_x. Pure local reads
        // (no IBGDA/commit gate), so the grid is oversubscribable and token-parallel.
        constexpr int kV = Traits::kElemsPerInt4;  // one 16-byte load per top-k source
        const int red_vec = (ll_reduce_vec(hidden) > 1 && hidden % kV == 0) ? kV : 1;
        const int red_acq = ll_reduce_acq();
        const size_t reduce_units = reduce_work / static_cast<size_t>(red_vec);
        const int reduce_wgs = ll_consume_wgs(queue, static_cast<int>(std::min<size_t>(reduce_units, 1u << 30)), 1);
        const int reduce_wg_size = kLLConsumeWGSize;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<LLCombineReduceKernel<dtype_t> >(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(reduce_wgs) * reduce_wg_size), sycl::range<1>(reduce_wg_size)),
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(32)]] {
                    const size_t global_id = item.get_global_id(0);
                    const size_t global_size = item.get_global_range(0);
                    auto* out = static_cast<raw_t*>(combined_x);
                    // Remote expert rows are written by the peer NIC; the GPU L2 is not
                    // coherent with those external writes, so each work-item issues one
                    // system-scope acquire before reading (or reads fully uncached if
                    // flag_recv_acq==0).
                    const bool recv_uncached = (flag_recv_acq == 0);
                    // Granularity matters: a system-scope acquire is a cache invalidate,
                    // so per-work-item (mode 1) trades more invalidates for simplicity.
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
                        // Vectorized reduce: one 16-byte load per top-k source per kV
                        // elements; conversions are inline bit casts (EpDtypeTraits).
                        const int vec_per_row = hidden / kV;
                        const size_t vunits = static_cast<size_t>(num_combined_tokens) * vec_per_row;
                        for (size_t u = global_id; u < vunits; u += global_size) {
                            const int token_idx = static_cast<int>(u / vec_per_row);
                            const int v = static_cast<int>(u % vec_per_row);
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
                                const auto* row = reinterpret_cast<const int4_t*>(
                                    combine_data +
                                    (static_cast<size_t>(expert) * num_max_dispatch_tokens_per_rank + token_idx) * hidden_bytes);
                                ep_accumulate_int4<dtype_t>(acc, row[v], w);
                            }
                            reinterpret_cast<int4_t*>(out + static_cast<size_t>(token_idx) * hidden)[v] = ep_pack_int4<dtype_t>(acc);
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
                            const auto* value = reinterpret_cast<const raw_t*>(
                                combine_data + (static_cast<size_t>(expert) * num_max_dispatch_tokens_per_rank + token_idx) * hidden_bytes);
                            const float fv = Traits::to_float(recv_uncached ? uc_load(value + h) : value[h]);
                            acc += fv * topk_weights[token_idx * num_topk + k];
                        }
                        out[static_cast<size_t>(token_idx) * hidden + h] = Traits::from_float(acc);
                    }
                });
        });
        (void)combine_wait_recv_cost_stats;
    }
#endif
}

void dispatch(void* packed_recv_x,
              void* packed_recv_x_scales,
              int* packed_recv_src_info,
              int64_t* packed_recv_layout_range,
              int* packed_recv_count,
              int* cumulative_local_expert_recv_stats,
              int64_t* dispatch_wait_recv_cost_stats,
              void* rdma_buffer,
              int* mask_buffer_ptr,
              DataType x_type,
              const void* x,
              const float* x_scales,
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
              bool use_mxfp8,
              int cur_parity,
              sycl::queue& queue) {
    auto run = [&]<typename in_t, bool kMXFP8>() {
        dispatch_impl<in_t, kMXFP8>(packed_recv_x,
                                    packed_recv_x_scales,
                                    packed_recv_src_info,
                                    packed_recv_layout_range,
                                    packed_recv_count,
                                    cumulative_local_expert_recv_stats,
                                    dispatch_wait_recv_cost_stats,
                                    rdma_buffer,
                                    mask_buffer_ptr,
                                    x,
                                    x_scales,
                                    topk_idx,
                                    num_tokens,
                                    hidden,
                                    num_max_dispatch_tokens_per_rank,
                                    num_topk,
                                    num_experts,
                                    rank,
                                    num_ranks,
                                    use_fp8,
                                    round_scale,
                                    use_ue8m0,
                                    cur_parity,
                                    queue);
    };
    switch (x_type) {
        case DataType::kBFloat16:
            if (use_mxfp8)
                run.template operator()<ep_bf16_t, true>();
            else
                run.template operator()<ep_bf16_t, false>();
            break;
        case DataType::kFloat8E4M3:
            TORCH_CHECK(!use_mxfp8, "MXFP8 low-latency dispatch requires BF16 input");
            run.template operator()<c10::Float8_e4m3fn, false>();
            break;
        default:
            TORCH_CHECK(false, "XPU internode low-latency dispatch supports BF16 and FP8 (e4m3) inputs");
    }
}

void combine(void* combined_x,
             void* rdma_buffer,
             int* mask_buffer_ptr,
             DataType x_type,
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
    ep_dispatch_combine_dtype(
        x_type,
        [&]<typename dtype_t>() {
            combine_impl<dtype_t>(combined_x,
                                  rdma_buffer,
                                  mask_buffer_ptr,
                                  x,
                                  topk_idx,
                                  topk_weights,
                                  src_info,
                                  layout_range,
                                  combine_wait_recv_cost_stats,
                                  num_combined_tokens,
                                  hidden,
                                  num_max_dispatch_tokens_per_rank,
                                  num_topk,
                                  num_experts,
                                  rank,
                                  num_ranks,
                                  cur_parity,
                                  queue,
                                  zero_copy);
        },
        "XPU internode low-latency combine");
}

}  // namespace internode_ll
}  // namespace deep_ep
