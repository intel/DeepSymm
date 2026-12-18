// Two-rank in-place all-reduce of small bf16 tensors through a P2P mailbox.
//
// Each rank writes its raw bf16 values into the peer's mailbox with uncached stores and polls its own
// mailbox until the peer's values of the same call are there, so a call is one kernel with no signal
// round trip and no fence.
//
// Arrival without tags: a mailbox slot (one bf16) holds the sentinel 0xffff while it is empty. A rank
// never needs to send the sentinel as data: a value equal to it is left as it is in the data slot and
// announced in the escape area instead (escape unit of the 32-bit data unit: bit 0 / bit 1 = the low /
// high bf16 is 0xffff). So a slot is full when it differs from the sentinel or its escape bit is set.
// The receiver puts the sentinel back into every data slot (and zero into every escape unit it found
// set) after it read them, so between two calls of a bank every data slot is empty and every escape
// unit is zero: a word left by an older call can never be taken for a new one, whatever the number of
// calls (nothing wraps). The payload over PCIe is the raw values (1x), plus an escape unit for the
// rare 32-bit unit that holds a 0xffff value (a NaN pattern).
//
// What correctness rests on (see docs/Collectives.md):
// - an aligned 2-byte bf16 of a peer store lands whole (no byte-torn bf16);
// - the receiver's reset stores (L1-uncached, L3 write-back) are coherent with the peer's later
//   posted writes to the same address (the uc.ca polls of this kernel and of wait_eq_sys rely on the
//   same L3 coherence with inbound PCIe writes);
// - forward progress across work-groups: a work-group waits for the units the peer's work-group of the
//   same index sends (same geometry on both ranks), and the large / small kernels launch up to 2048 / 1280
//   sub-groups, more than a GPU may hold at once (e.g. with another stream's kernel running, or on a
//   smaller GPU). That is safe while work-groups are dispatched in index order on both ranks: the lowest
//   unfinished index is then resident on both and completes. Where the two ranks pick different kernels
//   (alignment differs), the other one is the looping kernel (at most 32 work-groups), which sends all
//   its units before it waits. (CRI: 256 XVEs x 8 threads = 2048 SIMD16 sub-groups; [64, 2560] uses 1280.)
//
// Mailbox: data [2 banks][max_rows][hidden / 2] uint32, then escape [2 banks][max_rows][hidden / 2]
// uint32. Call c uses bank c % 2: a rank writes call c into the peer's bank only after it finished
// call c - 1, which needs the peer's call c - 1 values, which the peer sends after it finished (and
// reset) call c - 2, the last user of that bank.
//
// Call counters: one per sub-group (state words kCounters..), read at the start of a call by that
// sub-group only and advanced at its end, so no work-group needs an atomic, a fence or a barrier. A
// launch of G sub-groups also advances the counters G, 2G, ... above each sub-group's own, so the
// geometry can follow the row count and every counter still holds the call count.
//
// Small messages (<= kSmallUnits units, MailboxSmallKernel) are latency-bound: a call is the graph node
// gap, then x load -> put -> peer's arrival -> poll -> sum/store, all in series. That kernel keeps
// everything else off this chain: the x load is issued before the counter load (they overlap), the row
// comes from a multiply by a reciprocal instead of a division, x moves as one 32-bit word when 4-byte
// aligned, the counters are advanced right after the put instead of at the end (the next kernel of the
// queue is their only reader), index math is 32-bit, and the wait keeps two poll pairs in flight half a
// poll latency apart (wait_staggered). hidden == 2 takes the general kernel (its reciprocal would be 2^32).

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <sycl/sycl.hpp>

#if defined(__SYCL_DEVICE_ONLY__)
extern "C" SYCL_EXTERNAL unsigned long __builtin_IB_read_cycle_counter(void);
#endif

namespace {

constexpr uint32_t kEmpty = 0xffffffffu;  // a data unit with both bf16 slots empty
constexpr uint32_t kSentinel = 0xffffu;   // an empty bf16 slot

constexpr int kSubgroup = 16;
constexpr int kMaxSubgroups = 2048;

// State words (int32, caller tensor, zero-initialized).
enum State : int {
    kFailed = 0,     // set by a wait that gave up
    kFailTag,        // call index of the first failed wait
    kTimeouts,       // waits that gave up
    kCounters = 16,  // [kMaxSubgroups] calls completed, one counter per sub-group
    kStateWords = kCounters + kMaxSubgroups
};

// A wait that gives up spins on the device until its deadline, so the deadline is bounded.
constexpr double kMaxDeadlineS = 4.0;
constexpr int kMaxRows = 64;
// About half the latency of a poll (an L2 hit, ~300 cycles at 2.5 GHz): the stagger of the second poll pair.
constexpr uint64_t kPollHalf = 150;

using state_ref =
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

inline uint64_t cycles() {
#if defined(__SYCL_DEVICE_ONLY__)
    return __builtin_IB_read_cycle_counter();
#else
    return 0;
#endif
}

// Poll of own data / escape units: L1-uncached, L3-cached loads (the load wait_eq_sys polls with).
inline u32x4 poll4(const uint32_t* p) {
#if defined(__SYCL_DEVICE_ONLY__)
    u32x4 v;
    asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32x4 flat[%1]:a64" : "=rw"(v) : "rw"(p) : "memory");
    return v;
#else
    return u32x4{p[0], p[1], p[2], p[3]};
#endif
}
inline uint32_t poll1(const uint32_t* p) {
#if defined(__SYCL_DEVICE_ONLY__)
    uint32_t v;
    asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(v) : "rw"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

// Send to the peer: uncached stores (posted PCIe writes that reach the peer's memory without a flush).
inline void put4(uint32_t* p, u32x4 v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.ugm.uc.uc.uc (M1, 16) flat[%0]:a64 %1:d32x4" : : "rw"(p), "rw"(v) : "memory");
#else
    p[0] = v.x, p[1] = v.y, p[2] = v.z, p[3] = v.w;
#endif
}
inline void put1(uint32_t* p, uint32_t v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.ugm.uc.uc.uc (M1, 16) flat[%0]:a64 %1:d32" : : "rw"(p), "rw"(v) : "memory");
#else
    *p = v;
#endif
}
// Reset of own units: L1-uncached stores with L3 write-back (store_signal_sys's store), so the polls of
// this GPU see them.
inline void reset4(uint32_t* p, u32x4 v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32x4" : : "rw"(p), "rw"(v) : "memory");
#else
    p[0] = v.x, p[1] = v.y, p[2] = v.z, p[3] = v.w;
#endif
}
inline void reset1(uint32_t* p, uint32_t v) {
#if defined(__SYCL_DEVICE_ONLY__)
    asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32" : : "rw"(p), "rw"(v) : "memory");
#else
    *p = v;
#endif
}
// Raises the host-memory failure flag: one uncached 32-bit store.
inline void raise_host(int32_t* flag) {
#if defined(__SYCL_DEVICE_ONLY__)
    const int32_t one = 1;
    asm volatile("lsc_store.ugm.uc.uc (M1, 16) flat[%0]:a64 %1:d32" : : "rw"(flag), "rw"(one) : "memory");
#else
    *flag = 1;
#endif
}

// Escape bits of a data unit: bit 0 / 1 = its low / high bf16 is the sentinel.
inline uint32_t escapes(uint32_t u) {
    return static_cast<uint32_t>((u & 0xffffu) == kSentinel) | (static_cast<uint32_t>((u >> 16) == kSentinel) << 1);
}
// A unit is full when each slot is not the sentinel or has its escape bit set.
inline bool full(uint32_t u, uint32_t e) {
    return (escapes(u) & ~e) == 0;
}

template <int V>
struct Vec;
template <>
struct Vec<4> {
    using T = u32x4;
    static T poll(const uint32_t* p) { return poll4(p); }
    static void put(uint32_t* p, T v) { put4(p, v); }
    static void reset(uint32_t* p, T v) { reset4(p, v); }
    static uint32_t get(const T& v, int j) { return v[j]; }
    static void set(T& v, int j, uint32_t u) { v[j] = u; }
    static T splat(uint32_t u) { return T{u, u, u, u}; }
};
template <>
struct Vec<1> {
    using T = uint32_t;
    static T poll(const uint32_t* p) { return poll1(p); }
    static void put(uint32_t* p, T v) { put1(p, v); }
    static void reset(uint32_t* p, T v) { reset1(p, v); }
    static uint32_t get(const T& v, int) { return v; }
    static void set(T& v, int, uint32_t u) { v = u; }
    static T splat(uint32_t u) { return u; }
};

inline float bf16_to_float(uint32_t v) {
    return static_cast<float>(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(static_cast<uint16_t>(v)));
}
inline uint32_t float_to_bf16(float v) {
    return sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(v));
}
inline uint32_t sum2(uint32_t a, uint32_t b) {
    return float_to_bf16(bf16_to_float(a & 0xffffu) + bf16_to_float(b & 0xffffu)) |
        (float_to_bf16(bf16_to_float(a >> 16) + bf16_to_float(b >> 16)) << 16);
}

// Waits until the V units at `off` of the own mailbox are full; returns them in w and their escape
// units in e. Gives up after `deadline` cycles or when an earlier wait of this rank already failed:
// returns all ones (NaN values), e = 0, and records the failure.
template <int V>
inline void wait_unit(const uint32_t* mine,
                      int64_t esc_offset,
                      int64_t off,
                      int32_t* state,
                      int32_t* failed_host,
                      uint64_t deadline,
                      uint32_t call,
                      typename Vec<V>::T& w,
                      typename Vec<V>::T& e) {
    using W = Vec<V>;
    using T = typename W::T;
    w = W::poll(mine + off);
    e = W::splat(0);
    bool any = false;
#pragma unroll
    for (int j = 0; j < V; ++j)
        any |= escapes(W::get(w, j)) != 0;
    if (!any)
        return;
    const uint64_t t0 = cycles();
    for (uint32_t n = 1;; ++n) {
        // Both loads in flight at once. An escape bit set means its slot holds a real 0xffff for the
        // rest of the call, so it may be combined with the data read before it.
        e = W::poll(mine + esc_offset + off);
        const T w2 = W::poll(mine + off);
        bool ok = true;
#pragma unroll
        for (int j = 0; j < V; ++j)
            ok &= full(W::get(w, j), W::get(e, j));
        if (ok)
            return;
        w = w2;
        ok = true;
#pragma unroll
        for (int j = 0; j < V; ++j)
            ok &= escapes(W::get(w, j)) == 0;
        if (ok)
            return;
        if ((n & 255u) != 0)
            continue;
        const bool failed = state_ref(state[kFailed]).load() != 0;
        if (failed || cycles() - t0 > deadline) {
            state_ref(state[kTimeouts]).fetch_add(1);
            if (state_ref(state[kFailed]).exchange(1) == 0) {
                state_ref(state[kFailTag]).store(static_cast<int32_t>(call));
                if (failed_host != nullptr)
                    raise_host(failed_host);
            }
            w = W::splat(kEmpty);
            e = W::splat(0);
            return;
        }
    }
}

// V: 32-bit units (bf16 pairs) a work-item moves at once: 4 (16-byte vectors: x 16-byte aligned rows,
// hidden % 8 == 0) or 1 (any even hidden, x 2-byte aligned).
template <int V>
struct MailboxAllReduceKernel {
    using W = Vec<V>;
    using T = typename W::T;
    uint16_t* x;
    uint32_t* mine;  // own data area; own escape area at mine + esc_offset
    uint32_t* peer;  // peer's data area; its escape area at peer + esc_offset
    int32_t* state;
    int32_t* failed_host;
    int64_t esc_offset;  // units
    int64_t row_stride;  // elements
    int max_rows;
    int units;  // units a row (hidden / 2)
    int rows;
    int subgroups;  // sub-groups of the launch
    uint64_t deadline;

    T load_x(int r, int k) const {
        const uint16_t* p = x + r * row_stride + 2 * static_cast<int64_t>(k);
        if constexpr (V == 4) {
            return *reinterpret_cast<const u32x4*>(p);
        } else {
            return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
        }
    }
    void store_x(int r, int k, T v) const {
        uint16_t* p = x + r * row_stride + 2 * static_cast<int64_t>(k);
        if constexpr (V == 4) {
            *reinterpret_cast<u32x4*>(p) = v;
        } else {
            p[0] = static_cast<uint16_t>(v);
            p[1] = static_cast<uint16_t>(v >> 16);
        }
    }

    void wait(int64_t off, uint32_t call, T& w, T& e) const {
        wait_unit<V>(mine, esc_offset, off, state, failed_host, deadline, call, w, e);
    }

    [[sycl::reqd_sub_group_size(kSubgroup)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s =
            static_cast<int>(it.get_group(0)) * static_cast<int>(sg.get_group_linear_range()) + static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        // Written by this sub-group (or the one that ran its id last) at the end of the previous call.
        const uint32_t call = static_cast<uint32_t>(state[kCounters + s]);
        const int64_t bank = static_cast<int64_t>(call & 1u) * max_rows * units;
        const int vecs = units / V;
        const int n = rows * vecs;
        const int g = static_cast<int>(it.get_global_linear_id());
        const int ng = static_cast<int>(it.get_global_range(0));
        for (int i = g; i < n; i += ng) {
            const int r = i / vecs, k = (i - r * vecs) * V;
            const T v = load_x(r, k);
            const int64_t off = bank + static_cast<int64_t>(r) * units + k;
            W::put(peer + off, v);
            // A 0xffff value stays empty in the data slot (already the sentinel) and is announced in the
            // escape area.
#pragma unroll
            for (int j = 0; j < V; ++j) {
                const uint32_t m = escapes(W::get(v, j));
                if (m != 0)
                    put1(peer + esc_offset + off + j, m);
            }
        }
        for (int i = g; i < n; i += ng) {
            const int r = i / vecs, k = (i - r * vecs) * V;
            const int64_t off = bank + static_cast<int64_t>(r) * units + k;
            const T v = load_x(r, k);
            T w, e;
            wait(off, call, w, e);
            T out;
            bool esc = false;
#pragma unroll
            for (int j = 0; j < V; ++j) {
                W::set(out, j, sum2(W::get(v, j), W::get(w, j)));
                esc |= W::get(e, j) != 0;
            }
            store_x(r, k, out);
            W::reset(mine + off, W::splat(kEmpty));
            if (esc)
                W::reset(mine + esc_offset + off, W::splat(0));
        }
        for (int t = s + lane * subgroups; t < kMaxSubgroups; t += kSubgroup * subgroups)
            state[kCounters + t] = static_cast<int32_t>(call + 1);
    }
};

// Small messages (at most kSmallUnits units, so at most one unit a work-item): one 32-bit unit per
// work-item, no loop. The x load is issued before the call counter is read so the two latencies
// overlap; the row of a unit comes from a multiply by a host-computed reciprocal (exact for g x units <
// 2^32, which kSmallUnits guarantees); the call counters are advanced right after the send (only the
// next kernel of the queue reads them). A4: x 4-byte aligned with an even row stride (one 32-bit load and
// store of x per unit), else two 16-bit ones.
// Wait of the small path for one unit: two (escape, data) poll pairs in flight, the second issued about
// half a poll latency after the first, so the mailbox is sampled twice per load latency. Any data / escape
// values read during the call may be combined: a data slot never goes back to the sentinel within a
// call, and an escape bit, once set, stays set until this rank resets it after the call.
inline void wait_staggered(const uint32_t* mine,
                           uint32_t esc_offset,
                           uint32_t off,
                           int32_t* state,
                           int32_t* failed_host,
                           uint64_t deadline,
                           uint32_t call,
                           uint32_t& w,
                           uint32_t& e) {
    w = poll1(mine + off);
    e = 0;
    if (escapes(w) == 0)
        return;
    const uint64_t t0 = cycles();
    uint32_t ae = poll1(mine + esc_offset + off);
    uint32_t aw = poll1(mine + off);
    while (cycles() - t0 < kPollHalf) {
    }
    uint32_t be = poll1(mine + esc_offset + off);
    uint32_t bw = poll1(mine + off);
    for (uint32_t n = 1;; ++n) {
        w = aw;
        e |= ae;
        if (full(w, e))
            return;
        ae = poll1(mine + esc_offset + off);
        aw = poll1(mine + off);
        w = bw;
        e |= be;
        if (full(w, e))
            return;
        be = poll1(mine + esc_offset + off);
        bw = poll1(mine + off);
        if ((n & 127u) != 0)
            continue;
        const bool failed = state_ref(state[kFailed]).load() != 0;
        if (failed || cycles() - t0 > deadline) {
            state_ref(state[kTimeouts]).fetch_add(1);
            if (state_ref(state[kFailed]).exchange(1) == 0) {
                state_ref(state[kFailTag]).store(static_cast<int32_t>(call));
                if (failed_host != nullptr)
                    raise_host(failed_host);
            }
            w = kEmpty;
            e = 0;
            return;
        }
    }
}

template <bool A4, bool S32>
struct MailboxSmallKernel {
    uint16_t* x;
    uint32_t* mine;
    uint32_t* peer;
    int32_t* state;
    int32_t* failed_host;
    uint32_t esc_offset;  // units (< 2^22 on this path)
    uint32_t bank_units;  // max_rows * units
    int64_t row_stride;   // elements; S32: rows x row_stride fits in int32
    uint32_t units;
    uint32_t n;  // rows * units
    int subgroups;
    uint32_t magic;  // ceil(2^32 / units)
    uint64_t deadline;

    [[sycl::reqd_sub_group_size(kSubgroup)]] void operator()(sycl::nd_item<1> it) const {
        // 32-bit index math: g < n <= kSmallUnits and every unit offset < 2^22 here.
        const uint32_t g = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(it.get_local_range(0)) +
            static_cast<uint32_t>(it.get_local_id(0));
        const bool act = g < n;
        const uint32_t r = sycl::mul_hi(g, magic);
        const uint32_t k = g - r * units;
        uint16_t* xp;
        if constexpr (S32)
            xp = x + static_cast<int32_t>(static_cast<int32_t>(r) * static_cast<int32_t>(row_stride) + static_cast<int32_t>(2 * k));
        else
            xp = x + static_cast<int64_t>(r) * row_stride + 2 * static_cast<int64_t>(k);
        uint32_t v = 0;
        if (act) {
            if constexpr (A4)
                v = *reinterpret_cast<const uint32_t*>(xp);
            else
                v = static_cast<uint32_t>(xp[0]) | (static_cast<uint32_t>(xp[1]) << 16);
        }
        const auto sg = it.get_sub_group();
        const int s =
            static_cast<int>(it.get_group(0)) * static_cast<int>(sg.get_group_linear_range()) + static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t call = static_cast<uint32_t>(state[kCounters + s]);
        const uint32_t off = (call & 1u) * bank_units + r * units + k;
        if (act) {
            put1(peer + off, v);
            const uint32_t m = escapes(v);
            if (m != 0)
                put1(peer + esc_offset + off, m);
        }
        for (int t = s + lane * subgroups; t < kMaxSubgroups; t += kSubgroup * subgroups)
            state[kCounters + t] = static_cast<int32_t>(call + 1);
        if (!act)
            return;
        uint32_t w, e;
        wait_staggered(mine, esc_offset, off, state, failed_host, deadline, call, w, e);
        const uint32_t out = sum2(v, w);
        if constexpr (A4) {
            *reinterpret_cast<uint32_t*>(xp) = out;
        } else {
            xp[0] = static_cast<uint16_t>(out);
            xp[1] = static_cast<uint16_t>(out >> 16);
        }
        reset1(mine + off, kEmpty);
        if (e != 0)
            reset1(mine + esc_offset + off, 0);
    }
};

// Large messages with 16-byte vectors (x 16-byte aligned rows, hidden % 8 == 0), up to kLargeItems
// vectors: one vector per work-item, no loop, work-groups of 256 (measured on CRI at [16-64, 2560]: one
// vector a work-item beat 1.25-2.5 vectors over 8192 work-items by 0.25 us at 32 rows and 0.1 at 64; wider
// work-groups were slower at 16 rows). The send is bound by the P2P write rate (~42 GB/s): the x load
// is issued before the counter load and the counters are advanced right after the put, as in
// MailboxSmallKernel; the row comes from a multiply by a host reciprocal (exact for g x vecs < 2^32,
// which kLargeItems guarantees).
struct MailboxLargeKernel {
    uint16_t* x;
    uint32_t* mine;
    uint32_t* peer;
    int32_t* state;
    int32_t* failed_host;
    int64_t esc_offset;  // units
    int64_t bank_units;  // max_rows * units
    int64_t row_stride;  // elements
    int units;
    int vecs;  // vectors a row (units / 4)
    int n;     // rows * vecs
    int subgroups;
    uint32_t magic;  // ceil(2^32 / vecs)
    uint64_t deadline;

    [[sycl::reqd_sub_group_size(kSubgroup)]] void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_global_linear_id());
        const bool act = g < n;
        const int r = static_cast<int>(sycl::mul_hi(static_cast<uint32_t>(g), magic));
        const int k = (g - r * vecs) * 4;
        uint16_t* xp = x + r * row_stride + 2 * k;
        u32x4 v = u32x4{0, 0, 0, 0};
        if (act)
            v = *reinterpret_cast<const u32x4*>(xp);
        const auto sg = it.get_sub_group();
        const int s =
            static_cast<int>(it.get_group(0)) * static_cast<int>(sg.get_group_linear_range()) + static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t call = static_cast<uint32_t>(state[kCounters + s]);
        const int64_t off = static_cast<int64_t>(call & 1u) * bank_units + static_cast<int64_t>(r) * units + k;
        if (act) {
            put4(peer + off, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t m = escapes(v[j]);
                if (m != 0)
                    put1(peer + esc_offset + off + j, m);
            }
        }
        for (int t = s + lane * subgroups; t < kMaxSubgroups; t += kSubgroup * subgroups)
            state[kCounters + t] = static_cast<int32_t>(call + 1);
        if (!act)
            return;
        u32x4 w, e;
        wait_unit<4>(mine, esc_offset, off, state, failed_host, deadline, call, w, e);
        u32x4 out;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = sum2(v[j], w[j]);
        *reinterpret_cast<u32x4*>(xp) = out;
        reset4(mine + off, u32x4{kEmpty, kEmpty, kEmpty, kEmpty});
        if ((e[0] | e[1] | e[2] | e[3]) != 0)
            reset4(mine + esc_offset + off, u32x4{0, 0, 0, 0});
    }
};

int64_t mailbox_words(int64_t max_rows, int64_t hidden) {
    TORCH_CHECK(max_rows > 0 && max_rows <= kMaxRows, "mailbox_words: max_rows must be in [1, ", kMaxRows, "]");
    TORCH_CHECK(hidden > 0 && hidden % 2 == 0, "mailbox_words: an even hidden size > 0 required");
    // data and escape areas: 2 x [2 banks][max_rows][hidden / 2] uint32
    return max_rows * hidden;
}

// Index of the state word a wait that gave up sets.
int64_t mailbox_state_failed() {
    return kFailed;
}

int64_t mailbox_state_words() {
    return kStateWords;
}

// Fill of the int64 mailbox words before the first call: words [0, mailbox_words / 2) (the data area)
// are mailbox_never() (every bf16 slot empty), the rest (the escape area) zero.
int64_t mailbox_never() {
    return -1;
}

// Geometry (measured on CRI, [rows, 2560] bf16): up to kSmallUnits units (80 KiB) one
// 32-bit unit a work-item (MailboxSmallKernel); above, with 16-byte aligned rows, one 16-byte vector a
// work-item in work-groups of 256 up to kLargeItems vectors (MailboxLargeKernel). Beyond that, or
// unaligned, the looping kernel over at most 32 work-groups of 256. Work-items past the message only
// advance their call counter.
constexpr int64_t kSmallUnits = 20480;
constexpr int kMaxWgs = 32;
constexpr int kLargeWg = 256;
constexpr int64_t kLargeItems = static_cast<int64_t>(kMaxSubgroups) * kSubgroup;  // 32768 vectors (512 KiB)

template <int V>
void launch(sycl::queue& queue, MailboxAllReduceKernel<V> kernel, int64_t items, int wg_size) {
    int nwg = static_cast<int>(std::clamp<int64_t>((items + wg_size - 1) / wg_size, 1, kMaxWgs));
    nwg = std::min(nwg, kMaxSubgroups / (wg_size / kSubgroup));
    kernel.subgroups = nwg * (wg_size / kSubgroup);
    queue.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nwg) * wg_size), sycl::range<1>(wg_size)), kernel);
}

// In-place sum of x over the two ranks of a pair.
// x: [rows, hidden] bf16, unit inner stride, hidden even, rows <= max_rows.
// mailbox: this rank's int64 [mailbox_words(max_rows, hidden)], filled as mailbox_never() says before
// the first call; peer_mailbox: the peer's mailbox of the same site (a P2P-mapped view, e.g. symmetric
// memory); state: int32 [mailbox_state_words()], zero before the first call. Both ranks must make the
// same sequence of calls on a site with the same rows. cycle_hz, the rate of the device cycle counter
// (it counts at the GPU clock), converts the deadline into cycles. A wait gives up after deadline_s
// seconds: the call's values become NaN and state records the failure (later calls give up at once
// until state is reset), as does failed_host (optional pinned host int32 [1]) for a host-side watchdog.
at::Tensor& mailbox_all_reduce_(at::Tensor& x,
                                const at::Tensor& mailbox,
                                const at::Tensor& peer_mailbox,
                                at::Tensor& state,
                                int64_t max_rows,
                                double deadline_s,
                                double cycle_hz,
                                const std::optional<at::Tensor>& failed_host) {
    TORCH_CHECK(x.is_xpu(), "mailbox_all_reduce_: x must be an XPU tensor");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "mailbox_all_reduce_: x must be bf16");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "mailbox_all_reduce_: x must be 2-D with unit inner stride");
    const int64_t rows = x.size(0), hidden = x.size(1);
    TORCH_CHECK(hidden % 2 == 0, "mailbox_all_reduce_: hidden size must be even");
    TORCH_CHECK(max_rows > 0 && max_rows <= kMaxRows, "mailbox_all_reduce_: max_rows must be in [1, ", kMaxRows, "]");
    TORCH_CHECK(rows <= max_rows, "mailbox_all_reduce_: rows ", rows, " > max_rows ", max_rows);
    TORCH_CHECK(deadline_s > 0.0 && deadline_s <= kMaxDeadlineS, "mailbox_all_reduce_: deadline_s must be in (0, ", kMaxDeadlineS, "]");
    TORCH_CHECK(
        cycle_hz > 1e6 && cycle_hz < 1e11, "mailbox_all_reduce_: cycle_hz must be a counter rate in (1e6, 1e11) Hz, got ", cycle_hz);
    for (const at::Tensor* t : {&mailbox, &peer_mailbox}) {
        TORCH_CHECK(t->scalar_type() == at::kLong && t->is_contiguous(), "mailbox_all_reduce_: mailboxes must be contiguous int64");
        TORCH_CHECK(t->numel() == mailbox_words(max_rows, hidden),
                    "mailbox_all_reduce_: mailbox size must be mailbox_words(max_rows, hidden)");
    }
    TORCH_CHECK(mailbox.device() == x.device(), "mailbox_all_reduce_: mailbox must be on x's device");
    TORCH_CHECK(state.device() == x.device() && state.scalar_type() == at::kInt && state.is_contiguous() && state.numel() == kStateWords,
                "mailbox_all_reduce_: state must be int32 [mailbox_state_words()] on x's device");
    if (failed_host.has_value())
        TORCH_CHECK(
            failed_host->is_cpu() && failed_host->is_pinned() && failed_host->scalar_type() == at::kInt && failed_host->numel() == 1,
            "mailbox_all_reduce_: failed_host must be a pinned int32 [1] host tensor");
    if (rows == 0)
        return x;

    const int units = static_cast<int>(hidden / 2);
    const int64_t esc_offset = 2 * max_rows * units;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(x.data_ptr());
    const int64_t total = rows * units;
    const bool vec4 = total > kSmallUnits && hidden % 8 == 0 && xa % 16 == 0 && (x.stride(0) * 2) % 16 == 0;
    const c10::DeviceGuard device_guard(x.device());
    auto& queue = c10::xpu::getCurrentXPUStream().queue();
    auto make = [&](auto tag) {
        constexpr int V = decltype(tag)::value;
        return MailboxAllReduceKernel<V>{reinterpret_cast<uint16_t*>(x.data_ptr()),
                                         reinterpret_cast<uint32_t*>(mailbox.data_ptr()),
                                         reinterpret_cast<uint32_t*>(peer_mailbox.data_ptr()),
                                         state.data_ptr<int32_t>(),
                                         failed_host.has_value() ? failed_host->data_ptr<int32_t>() : nullptr,
                                         esc_offset,
                                         x.stride(0),
                                         static_cast<int>(max_rows),
                                         units,
                                         static_cast<int>(rows),
                                         0,
                                         static_cast<uint64_t>(deadline_s * cycle_hz)};
    };
    // units == 1 (hidden 2) would need the reciprocal 2^32: the general kernel takes it.
    if (total <= kSmallUnits && units >= 2) {
        // 128-wide work-groups: ~0.05 us a call faster than 512 at 1-8 rows, and at most
        // kSmallUnits / 16 <= kMaxSubgroups sub-groups.
        const int wg = 128;
        const int nwg = static_cast<int>((total + wg - 1) / wg);
        const bool a4 = xa % 4 == 0 && x.stride(0) % 2 == 0;
        // x offsets fit in int32 when the last element of x is < 2^31 elements from its start.
        const bool s32 = (rows - 1) * x.stride(0) + hidden < (int64_t{1} << 31);
        auto small = [&](auto a4_tag, auto s32_tag) {
            constexpr bool A4 = decltype(a4_tag)::value;
            constexpr bool S32 = decltype(s32_tag)::value;
            MailboxSmallKernel<A4, S32> k{reinterpret_cast<uint16_t*>(x.data_ptr()),
                                          reinterpret_cast<uint32_t*>(mailbox.data_ptr()),
                                          reinterpret_cast<uint32_t*>(peer_mailbox.data_ptr()),
                                          state.data_ptr<int32_t>(),
                                          failed_host.has_value() ? failed_host->data_ptr<int32_t>() : nullptr,
                                          static_cast<uint32_t>(esc_offset),
                                          static_cast<uint32_t>(max_rows * units),
                                          x.stride(0),
                                          static_cast<uint32_t>(units),
                                          static_cast<uint32_t>(total),
                                          nwg * (wg / kSubgroup),
                                          static_cast<uint32_t>(((uint64_t{1} << 32) + units - 1) / units),
                                          static_cast<uint64_t>(deadline_s * cycle_hz)};
            queue.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nwg) * wg), sycl::range<1>(wg)), k);
        };
        if (a4 && s32)
            small(std::true_type{}, std::true_type{});
        else if (a4)
            small(std::true_type{}, std::false_type{});
        else if (s32)
            small(std::false_type{}, std::true_type{});
        else
            small(std::false_type{}, std::false_type{});
    } else if (vec4 && total / 4 <= kLargeItems && units >= 8) {  // units >= 8: ceil(2^32 / vecs) fits 32 bits
        const int vecs = units / 4;
        const int n = static_cast<int>(total / 4);
        const int nwg = (n + kLargeWg - 1) / kLargeWg;
        MailboxLargeKernel k{reinterpret_cast<uint16_t*>(x.data_ptr()),
                             reinterpret_cast<uint32_t*>(mailbox.data_ptr()),
                             reinterpret_cast<uint32_t*>(peer_mailbox.data_ptr()),
                             state.data_ptr<int32_t>(),
                             failed_host.has_value() ? failed_host->data_ptr<int32_t>() : nullptr,
                             esc_offset,
                             max_rows * units,
                             x.stride(0),
                             units,
                             vecs,
                             n,
                             nwg * (kLargeWg / kSubgroup),
                             static_cast<uint32_t>(((uint64_t{1} << 32) + vecs - 1) / vecs),
                             static_cast<uint64_t>(deadline_s * cycle_hz)};
        queue.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(nwg) * kLargeWg), sycl::range<1>(kLargeWg)), k);
    } else if (vec4)
        launch<4>(queue, make(std::integral_constant<int, 4>{}), total / 4, 256);
    else
        launch<1>(queue, make(std::integral_constant<int, 1>{}), total, total <= kSmallUnits ? 512 : 256);
    return x;
}

}  // namespace

// The ops are overloads of one op, deep_symm::experimental (an op namespace cannot contain a dot), so
// Python reaches them as torch.ops.deep_symm.experimental.<name>, e.g.
// torch.ops.deep_symm.experimental.mailbox_all_reduce_ is deep_symm::experimental.mailbox_all_reduce_.
TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def(
        "experimental.mailbox_all_reduce_(Tensor(a!) x, Tensor mailbox, Tensor peer_mailbox, Tensor(b!) state, "
        "int max_rows, float deadline_s, float cycle_hz, Tensor(c!)? failed_host=None) -> Tensor(a!)");
    m.def("experimental.mailbox_words(int max_rows, int hidden) -> int", &mailbox_words);
    m.def("experimental.mailbox_state_words() -> int", &mailbox_state_words);
    m.def("experimental.mailbox_state_failed() -> int", &mailbox_state_failed);
    m.def("experimental.mailbox_never() -> int", &mailbox_never);
}

TORCH_LIBRARY_IMPL(deep_symm, XPU, m) {
    m.impl("experimental.mailbox_all_reduce_", mailbox_all_reduce_);
}
