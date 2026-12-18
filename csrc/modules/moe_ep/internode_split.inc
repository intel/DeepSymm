// ============================================================================
// SPLIT internode NORMAL path (default; DEEP_EP_SPLIT=0 selects the fused kernels): no co-residency requirement.
//
// The fused kernels (internode_dispatch_fused.inc / internode_combine_fused.inc)
// run every role of a channel in one grid whose work-groups spin on each other's
// head/tail credits, so the whole grid must be co-resident.  `notify_dispatch`
// already tells every rank exactly how many tokens it sends to / receives from
// every peer, so the split path sizes every receive region up front (one slot per
// token, no ring) and drops the head/tail credit protocol entirely.  Every grid-
// wide dependency becomes a KERNEL BOUNDARY (as in internode_ll.cpp), and a
// cross-rank dependency is ONE monotonic RDMA counter per (sender rank, receiver)
// or P2P epoch flag per (sender work-group, receiver), per op -- never a per-chunk credit.
//
// Forwarder pipeline, rank = (r, p) = (rdma_rank, pcie_rank):
//   dispatch  L  layout   : per-token RDMA slot (per dst node) and per-dst-rank index
//             S  send     : pack each token once per dst node into the symmetric
//                           staging (or straight into the local recv region for the
//                           own node), put contiguous slot runs, one AMO per WG/peer
//             F  forward  : (r,p) forwards every token it received from (rs,p) to its
//                           local dst ranks (r,pd) over PCIe P2P, at the final index
//             R  receive  : (r,pd) copies its PCIe region into recv_x / topk / meta
//   combine   P  push     : every received row goes back over P2P to its forwarder
//             F  forward  : the forwarder reduces its local contributions, puts the
//                           partial sums back to the source node
//             R  reduce   : the source sums the per-node partials (+ bias)
//
// Direct pipeline (no forwarder hop):
//   dispatch  L  layout, S  send (P2P to same-node dsts, RDMA put to remote dsts), R  receive
//   combine   P  push (every received row straight back to its source rank), R  reduce
//
// Only the kernels that issue RDMA puts (forwarder S and combine F, direct S and P)
// use the send grid of one WG per Xe core (the iSHMEM per-QP commit gate makes extra
// WGs pure overhead); every other kernel oversubscribes the device (4 WGs per Xe core).
// No kernel waits on another work-group of its own grid, so no kernel needs co-residency.
//
// Cross-op safety: the regions are reused by the next op, so every op starts with
// a device-side all-PE barrier kernel (`split_op_barrier`; non-cached dispatch
// inherits notify's host barriers; DEEP_EP_SPLIT_HOST_BARRIER=1 uses a host barrier instead).
// After a one-time zeroing, flags are never cleaned: an RDMA counter receives exactly
// kSplitCntUnit per (sender, op) via `split_cnt_add`, and a P2P flag stores the op
// epoch, so a receiver waits for `>= epoch * kSplitCntUnit` / `>= epoch`.
// ============================================================================

constexpr int kSplitWGSize = 512;
constexpr int kSplitNumSG = kSplitWGSize / 32;
constexpr size_t kSplitCtrlBytes = 1 << 20;  // reserved at the END of both buffers
constexpr int kSplitMaxFlagWGs = 2048;       // per-peer P2P flag slots
constexpr int kSplitMaxCnt = 4096;           // RDMA counters per direction
constexpr long kSplitCntUnit = 1L << 20;     // per (sender, op) counter contribution
constexpr int kSplitMetaInts = 4 + NUM_MAX_PCIE_PEERS;  // [slot, token, pad, pad, idx[8]]
constexpr int kSplitMaxFanout = 16;  // contributions one combine row may reduce

// RDMA control block (longs): [disp_cnt[kSplitMaxCnt]][comb_cnt[kSplitMaxCnt]]
// PCIe control block (ints) : [disp_flag[8][kSplitMaxFlagWGs]][comb_flag[8][kSplitMaxFlagWGs]]
constexpr int kSplitDispCnt = 0;
constexpr int kSplitCombCnt = kSplitMaxCnt;
constexpr int kSplitDispFlag = 0;
constexpr int kSplitCombFlag = NUM_MAX_PCIE_PEERS * kSplitMaxFlagWGs;
constexpr int kSplitBarCnt = 2 * kSplitMaxCnt;                         // RDMA long: remote barrier arrivals
constexpr int kSplitBarFlag = 2 * NUM_MAX_PCIE_PEERS * kSplitMaxFlagWGs;  // PCIe int[8]: same-node arrival epochs

// Default path; DEEP_EP_SPLIT=0 falls back to the fused (co-resident) kernels.
inline bool split_mode_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("DEEP_EP_SPLIT");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

inline int split_env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    const int v = std::atoi(e);
    return v > 0 ? v : def;
}

// Xe cores of the device (B70: 32). `max_compute_units` reports EUs on Xe2, so
// prefer the slice/sub-slice query and fall back to EUs / 8.
inline int split_num_xe_cores(sycl::queue& queue) {
    static int cached = -1;
    if (cached > 0) return cached;
    int n = split_env_int("DEEP_EP_SPLIT_XE_CORES", 0);
    const auto dev = queue.get_device();
    if (n <= 0 && dev.has(sycl::aspect::ext_intel_gpu_slices) && dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice)) {
        n = static_cast<int>(dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                             dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
    }
    if (n <= 0) n = std::max(1, static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>()) / 8);
    cached = n;
    return n;
}

struct SplitGrids {
    int send;   // RDMA-put kernels (resident capacity)
    int copy;   // oversubscribed copy / forward / reduce kernels
};

inline SplitGrids split_grids(sycl::queue& queue) {
    const int xe = split_num_xe_cores(queue);
    SplitGrids g;
    g.send = std::min(split_env_int("DEEP_EP_SPLIT_SEND_WGS", xe), kSplitMaxFlagWGs);
    g.copy = std::min(split_env_int("DEEP_EP_SPLIT_COPY_WGS", xe * 4), kSplitMaxFlagWGs);
    return g;
}

// Per-buffer op epochs. Every PE runs the same sequence of collective ops, so the
// epochs agree across PEs without any exchange.
struct SplitState {
    long disp_epoch = 0;
    long comb_epoch = 0;
    long bar_epoch = 0;
    bool inited = false;
    // Layout-kernel scratch, used only on this buffer's comm queue (never touched by peers).
    int* scratch = nullptr;
    size_t scratch_cap = 0;
    int* err = nullptr;  // sticky wait-timeout flag (host USM), see split_wait_ge
    std::optional<sycl::context> ctx;
};

// Buffers may dispatch concurrently from different threads (the GIL is released), so
// guard the registry; std::map keeps element references stable across inserts.
inline std::mutex& split_states_mutex() {
    static std::mutex m;
    return m;
}

inline std::map<void*, SplitState>& split_states() {
    static std::map<void*, SplitState> states;
    return states;
}

inline SplitState& split_state(void* rdma_buffer_ptr) {
    std::lock_guard<std::mutex> lock(split_states_mutex());
    return split_states()[rdma_buffer_ptr];
}

// One-time zeroing of both control blocks, fenced across PEs.
inline void split_init_once(SplitState& st, void* rdma_buffer_ptr, size_t num_rdma_bytes, void* pcie_local_ptr,
                            size_t num_pcie_bytes, sycl::queue& queue) {
    if (st.inited) {
        TORCH_CHECK(*static_cast<volatile int*>(st.err) == 0,
                    "split internode: a previous op on this buffer timed out waiting for a peer; its outputs are invalid "
                    "and the buffer cannot be reused");
        return;
    }
    st.ctx = queue.get_context();
    st.err = sycl::malloc_host<int>(1, queue);
    TORCH_CHECK(st.err != nullptr, "split internode: error-flag allocation failed");
    *st.err = 0;
    queue.memset(static_cast<uint8_t*>(rdma_buffer_ptr) + num_rdma_bytes - kSplitCtrlBytes, 0, kSplitCtrlBytes);
    queue.memset(static_cast<uint8_t*>(pcie_local_ptr) + num_pcie_bytes - kSplitCtrlBytes, 0, kSplitCtrlBytes);
    queue.wait();
    ishmem_barrier_all();
    st.inited = true;
}

// Grow the buffer's scratch; `queue` is the buffer's comm queue, so waiting on it
// retires every earlier use before the old allocation is freed.
inline int* split_scratch(SplitState& st, size_t num_ints, sycl::queue& queue) {
    if (num_ints > st.scratch_cap) {
        const size_t cap = std::max<size_t>(num_ints, 1 << 16);
        queue.wait();
        int* ptr = sycl::malloc_device<int>(cap, queue);
        TORCH_CHECK(ptr != nullptr, "split internode: scratch allocation failed");
        if (st.scratch != nullptr) sycl::free(st.scratch, *st.ctx);
        st.scratch = ptr;
        st.scratch_cap = cap;
    }
    return st.scratch;
}

// Dispatch packet: [x][scales: f32 (FP8) or u8 (MXFP8), padded to 4B][topk_idx i32][topk_w f32][meta i32 x kSplitMetaInts], 16B aligned.
struct SplitDispLayout {
    int hidden_bytes, off_scales, off_topk, off_w, off_meta, bpt;
};

inline SplitDispLayout split_disp_layout(int hidden_int4, int scale_bytes, int num_topk) {
    SplitDispLayout l;
    l.hidden_bytes = hidden_int4 * static_cast<int>(sizeof(int4_t));
    l.off_scales = l.hidden_bytes;
    l.off_topk = l.off_scales + scale_bytes;
    l.off_w = l.off_topk + num_topk * 4;
    l.off_meta = static_cast<int>(align_offset(static_cast<size_t>(l.off_w + num_topk * 4), 16));
    l.bpt = static_cast<int>(align_offset(static_cast<size_t>(l.off_meta + kSplitMetaInts * 4), 16));
    return l;
}

// Combine packet: [x bf16][topk_w f32], 16B aligned.
inline int split_comb_bpt(int hidden_int4, int num_topk) {
    return static_cast<int>(align_offset(static_cast<size_t>(hidden_int4) * sizeof(int4_t) + num_topk * 4, 16));
}

// P2P flags hold the op epoch truncated to 32 bits: compare in serial-number order so the
// wait stays correct across the wrap (a flag never lags its target by 2^31 epochs).
inline bool split_reached(int v, int target) {
    return static_cast<int>(static_cast<unsigned>(v) - static_cast<unsigned>(target)) >= 0;
}
inline bool split_reached(long v, long target) {
    return v >= target;
}

// Bounded spin until *p >= target. A timeout sets the buffer's sticky `err` flag (host USM),
// which makes the next split op on that buffer raise instead of reusing its regions.
template <typename T>
inline __attribute__((always_inline)) void split_wait_ge(const T* p, T target, int* err) {
    uint64_t spins = 0;
    while (!split_reached(std::is_same_v<T, int> ? uc_load(p) : poll_load(p), target)) {
        if (++spins > kFusedSpinCap) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::system> e(*err);
            e.store(1);
            break;
        }
    }
}

// Post this work-group's share of one op's kSplitCntUnit to `cnt` on `pe`, RC-ordered
// behind every put this WG issued on `qp`.  Work-group 0 adds the remainder so the
// per-op total is exactly kSplitCntUnit regardless of the grid size.
inline void split_cnt_add(long* cnt, int pe, unsigned qp, int wg, int num_wgs) {
    const long v = (wg == 0) ? (kSplitCntUnit - (num_wgs - 1)) : 1L;
    ishmemx_fence_qp(pe, qp);
    ishmemx_long_atomic_add_qp(cnt, v, pe, qp);
}

// Device op-start barrier: each PE adds 1 to every remote PE's arrival counter (RDMA AMO), stores
// the epoch in its own slot of every same-node PE (P2P), and waits for all N arrivals. The queue
// is in order, so no peer still touches the regions the next op overwrites; this replaces the
// host queue.wait() + ishmem_barrier_all() per op.
class SplitBarrierKernel;

inline void launch_split_barrier(void* rdma_buffer_ptr,
                                 size_t rdma_ctrl_off,
                                 void** buffer_ptrs_gpu,
                                 size_t pcie_ctrl_off,
                                 long epoch,
                                 int rank,
                                 int num_ranks,
                                 int num_pcie_ranks,
                                 int* err,
                                 sycl::queue& queue) {
    const int P = num_pcie_ranks, node_lo = (rank / P) * P;
    const int pcie_rank = rank % P;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitBarrierKernel>(
            sycl::nd_range<1>(sycl::range<1>(32), sycl::range<1>(32)), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = item.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                long* rcnt = reinterpret_cast<long*>(static_cast<uint8_t*>(rdma_buffer_ptr) + rdma_ctrl_off) + kSplitBarCnt;
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                // Same-node arrivals: one epoch slot per source PCIe rank (P2P atomics over
                // PCIe are not guaranteed atomic between GPUs, so never share a word).
                for (int pe = lane; pe < num_ranks; pe += 32) {
                    if (pe >= node_lo && pe < node_lo + P) {
                        int* slot = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[pe - node_lo]) + pcie_ctrl_off) +
                                    kSplitBarFlag + pcie_rank;
                        uc_store(slot, static_cast<int>(epoch));
                    } else {
                        ishmemx_long_atomic_add_qp(rcnt, 1L, pe, 0u);
                    }
                }
                const int* my_slots = reinterpret_cast<const int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[pcie_rank]) + pcie_ctrl_off) + kSplitBarFlag;
                if (lane < P) split_wait_ge(my_slots + lane, static_cast<int>(epoch), err);
                if (lane == 31 && num_ranks > P) split_wait_ge(static_cast<const long*>(rcnt), epoch * (num_ranks - P), err);
                sycl::group_barrier(sg);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                lsc_fence_sysacq();
            });
    });
}

// Orders this op after every PE's previous op (see launch_split_barrier).
inline void split_op_barrier(SplitState& st, void* rdma_buffer_ptr, size_t rdma_ctrl_off, void** buffer_ptrs_gpu,
                             size_t pcie_ctrl_off, int rank, int num_ranks, int num_pcie_ranks, sycl::queue& queue) {
    static const bool host = [] {
        const char* e = std::getenv("DEEP_EP_SPLIT_HOST_BARRIER");
        return e != nullptr && e[0] == '1';
    }();
    if (host) {
        queue.wait();
        ishmem_barrier_all();
        return;
    }
    launch_split_barrier(rdma_buffer_ptr, rdma_ctrl_off, buffer_ptrs_gpu, pcie_ctrl_off, ++st.bar_epoch, rank, num_ranks,
                         num_pcie_ranks, st.err, queue);
}

// Layout: one work-group per column. Columns [0, N) give each token's per-dst-rank index
// (exclusive prefix of is_token_in_rank[:, d]); columns [N, N + R) its per-dst-node RDMA slot.
// Optionally fills the handles `send_rank_head` ([T][N]) and `send_node_head` ([T][R]).
class SplitLayoutKernel;

inline void launch_split_layout(const bool* is_token_in_rank,
                                int num_tokens,
                                int num_ranks,
                                int num_pcie_ranks,
                                int* rank_idx,
                                int* node_slot,
                                int* send_rank_head,
                                int* send_node_head,
                                sycl::queue& queue) {
    const int R = num_ranks / num_pcie_ranks;
    const int cols = num_ranks + R;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitLayoutKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(cols) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                const int c = static_cast<int>(item.get_group_linear_id());
                const int lid = static_cast<int>(item.get_local_linear_id());
                int base = 0;
                for (int t0 = 0; t0 < num_tokens; t0 += kSplitWGSize) {
                    const int t = t0 + lid;
                    int f = 0;
                    if (t < num_tokens) {
                        const bool* row = is_token_in_rank + static_cast<int64_t>(t) * num_ranks;
                        if (c < num_ranks) {
                            f = row[c] ? 1 : 0;
                        } else {
                            const int rd = c - num_ranks;
                            for (int pd = 0; pd < num_pcie_ranks; ++pd) f |= row[rd * num_pcie_ranks + pd] ? 1 : 0;
                        }
                    }
                    const int ex = sycl::exclusive_scan_over_group(g, f, sycl::plus<int>());
                    const int tot = sycl::reduce_over_group(g, f, sycl::plus<int>());
                    if (t < num_tokens) {
                        const int v = f ? base + ex : -1;
                        if (c < num_ranks) {
                            rank_idx[static_cast<int64_t>(t) * num_ranks + c] = v;
                            if (send_rank_head != nullptr) send_rank_head[static_cast<int64_t>(t) * num_ranks + c] = v;
                        } else {
                            const int rd = c - num_ranks;
                            node_slot[static_cast<int64_t>(t) * R + rd] = v;
                            if (send_node_head != nullptr) send_node_head[static_cast<int64_t>(t) * R + rd] = v;
                        }
                    }
                    base += tot;
                }
            });
    });
}

// ---------------------------------------------------------------------------
// Forwarder dispatch, kernel S: pack + put + one counter AMO per (WG, dst node).
// RDMA region layout (both planes): staging [R][cap][bpt] | recv [R][cap][bpt].
// ---------------------------------------------------------------------------
template <typename scale_t>
class SplitFwdSendKernel;

template <typename scale_t>
inline void launch_split_fwd_send(const void* x,
                                  const scale_t* x_scales,
                                  const topk_idx_t* topk_idx,
                                  const float* topk_weights,
                                  const int* rank_idx,
                                  const int* node_slot,
                                  int num_tokens,
                                  int hidden_int4,
                                  int num_scales,
                                  int num_topk,
                                  SplitDispLayout lay,
                                  void* rdma_buffer_ptr,
                                  size_t staging_off,
                                  size_t recv_off,
                                  long* disp_cnt,
                                  int cap,
                                  int rdma_rank,
                                  int pcie_rank,
                                  int num_rdma_ranks,
                                  int num_pcie_ranks,
                                  int grid,
                                  sycl::queue& queue) {
    const unsigned qps = fused_qps_per_pe();
    const int put_tokens = split_env_int("DEEP_EP_SPLIT_PUT_TOKENS", 4);
    const int R = num_rdma_ranks, P = num_pcie_ranks, N = R * P;
    const int chunk = (num_tokens + grid - 1) / std::max(grid, 1);
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitFwdSendKernel<scale_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
                const int t0 = sycl::min(w * chunk, num_tokens);
                const int t1 = sycl::min(t0 + chunk, num_tokens);
                const unsigned qp = static_cast<unsigned>(w) % qps;

                // ---- pack: one sub-group per token, x read once and stored once per dst node ----
                for (int t = t0 + sg_id; t < t1; t += kSplitNumSG) {
                    uint8_t* dsts[NUM_MAX_PCIE_PEERS];
                    int nd = 0;
                    for (int rd = 0; rd < R; ++rd) {
                        const int s = node_slot[static_cast<int64_t>(t) * R + rd];
                        if (s < 0) continue;
                        const size_t region = (rd == rdma_rank) ? recv_off + (static_cast<size_t>(rdma_rank) * cap + s) * lay.bpt
                                                                : staging_off + (static_cast<size_t>(rd) * cap + s) * lay.bpt;
                        dsts[nd++] = base + region;
                    }
                    if (nd == 0) continue;
                    const int4_t* src4 = static_cast<const int4_t*>(x) + static_cast<int64_t>(t) * hidden_int4;
                    for (int k = lane; k < hidden_int4; k += 32) {
                        const int4_t v = ld_nc_global_v(src4 + k);
                        for (int j = 0; j < nd; ++j) st_na_global_v(reinterpret_cast<int4_t*>(dsts[j]) + k, v);
                    }
                    for (int k = lane; k < num_scales; k += 32) {
                        const scale_t v = x_scales[static_cast<int64_t>(t) * num_scales + k];
                        for (int j = 0; j < nd; ++j) reinterpret_cast<scale_t*>(dsts[j] + lay.off_scales)[k] = v;
                    }
                    if (topk_idx != nullptr)
                        for (int k = lane; k < num_topk; k += 32) {
                            const int iv = static_cast<int>(topk_idx[static_cast<int64_t>(t) * num_topk + k]);
                            const float wv = topk_weights[static_cast<int64_t>(t) * num_topk + k];
                            for (int j = 0; j < nd; ++j) {
                                reinterpret_cast<int*>(dsts[j] + lay.off_topk)[k] = iv;
                                reinterpret_cast<float*>(dsts[j] + lay.off_w)[k] = wv;
                            }
                        }
                    // meta: [slot, token, 0, 0, idx[pd] for the dst node's PCIe ranks]
                    if (lane < kSplitMetaInts) {
                        int j = 0;
                        for (int rd = 0; rd < R; ++rd) {
                            const int s = node_slot[static_cast<int64_t>(t) * R + rd];
                            if (s < 0) continue;
                            int v = 0;
                            if (lane == 0)
                                v = s;
                            else if (lane == 1)
                                v = t;
                            else if (lane >= 4) {
                                const int pd = lane - 4;
                                v = pd < P ? rank_idx[static_cast<int64_t>(t) * N + rd * P + pd] : -1;
                            }
                            reinterpret_cast<int*>(dsts[j] + lay.off_meta)[lane] = v;
                            ++j;
                        }
                    }
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);

                // ---- put: the WG's tokens occupy a contiguous slot run per dst node ----
                for (int rd = 0; rd < R; ++rd) {
                    if (rd == rdma_rank) continue;
                    int lo = 0x7fffffff, hi = -1;
                    for (int t = t0 + static_cast<int>(item.get_local_linear_id()); t < t1; t += kSplitWGSize) {
                        const int s = node_slot[static_cast<int64_t>(t) * R + rd];
                        if (s >= 0) {
                            lo = sycl::min(lo, s);
                            hi = sycl::max(hi, s);
                        }
                    }
                    lo = sycl::reduce_over_group(g, lo, sycl::minimum<int>());
                    hi = sycl::reduce_over_group(g, hi, sycl::maximum<int>());
                    if (hi < lo) continue;
                    const int n = hi - lo + 1;
                    const int pe = rd * P + pcie_rank;
                    const int pieces = (n + put_tokens - 1) / put_tokens;
                    for (int pc = sg_id; pc < pieces; pc += kSplitNumSG) {
                        const int s0 = lo + pc * put_tokens;
                        const int cnt = sycl::min(put_tokens, lo + n - s0);
                        uint8_t* dst = base + recv_off + (static_cast<size_t>(rdma_rank) * cap + s0) * lay.bpt;
                        uint8_t* src = base + staging_off + (static_cast<size_t>(rd) * cap + s0) * lay.bpt;
                        ishmemx_putmem_nbi_subgroup(dst, src, static_cast<size_t>(cnt) * lay.bpt, pe, qp, true, sg, true);
                    }
                }
                sycl::group_barrier(g);
                if (sg_id == 0 && lane == 0) {
                    for (int rd = 0; rd < R; ++rd) {
                        if (rd == rdma_rank) continue;
                        split_cnt_add(disp_cnt + rdma_rank, rd * P + pcie_rank, qp, w, grid);
                    }
                }
            });
    });
}

// Forwarder dispatch, kernel F: (r, p) forwards every token received from (rs, p) to its local
// dst ranks over PCIe P2P, into [N src][cap][bpt] at the token's final per-(src, dst) index.
class SplitFwdForwardKernel;

inline void launch_split_fwd_forward(void* rdma_buffer_ptr,
                                     size_t recv_off,
                                     const long* disp_cnt,
                                     long cnt_target,
                                     void** buffer_ptrs_gpu,
                                     size_t pcie_ctrl_off,
                                     int epoch,
                                     const int* recv_rdma_rank_prefix_sum,
                                     int* send_pcie_head,
                                     SplitDispLayout lay,
                                     int cap,
                                     int rdma_rank,
                                     int pcie_rank,
                                     int num_rdma_ranks,
                                     int num_pcie_ranks,
                                     int grid,
                                     int* err,
                                     sycl::queue& queue) {
    const int R = num_rdma_ranks, P = num_pcie_ranks;
    const int bpt_int4 = lay.bpt / 16;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitFwdForwardKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);

                // Every remote source node's payload has landed once its counter reaches the target.
                if (sg_id == 0 && lane < R && lane != rdma_rank) split_wait_ge(disp_cnt + lane, cnt_target, err);
                sycl::group_barrier(g);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                lsc_fence_sysacq();

                int excl[NUM_MAX_PCIE_PEERS + 1];
                excl[0] = 0;
                for (int i = 0; i < R; ++i) excl[i + 1] = recv_rdma_rank_prefix_sum[i];
                const int total = excl[R];
                for (int j = w * kSplitNumSG + sg_id; j < total; j += grid * kSplitNumSG) {
                    int rs = 0;
                    while (rs + 1 < R && j >= excl[rs + 1]) ++rs;
                    const int slot = j - excl[rs];
                    const uint8_t* src = base + recv_off + (static_cast<size_t>(rs) * cap + slot) * lay.bpt;
                    const int my_idx = lane < P ? reinterpret_cast<const int*>(src + lay.off_meta)[4 + lane] : -1;
                    if (send_pcie_head != nullptr && lane < P)
                        send_pcie_head[static_cast<int64_t>(j) * NUM_MAX_PCIE_PEERS + lane] = my_idx;
                    const int src_rank = rs * P + pcie_rank;
                    int4_t* dsts[NUM_MAX_PCIE_PEERS];
                    int nd = 0;
                    for (int pd = 0; pd < P; ++pd) {
                        const int idx = sycl::select_from_group(sg, my_idx, pd);
                        if (idx < 0) continue;
                        dsts[nd++] = reinterpret_cast<int4_t*>(static_cast<uint8_t*>(buffer_ptrs_gpu[pd]) +
                                                               (static_cast<size_t>(src_rank) * cap + idx) * lay.bpt);
                    }
                    const int4_t* src4 = reinterpret_cast<const int4_t*>(src);
                    for (int k = lane; k < bpt_int4; k += 32) {
                        const int4_t v = ld_nc_global_v(src4 + k);
                        for (int d = 0; d < nd; ++d) st_na_global_v(dsts[d] + k, v);
                    }
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);
                if (sg_id == 0 && lane < P) {
                    int* flag = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[lane]) + pcie_ctrl_off) +
                                kSplitDispFlag + pcie_rank * kSplitMaxFlagWGs + w;
                    uc_store(flag, epoch);
                }
            });
    });
}

// Dispatch, kernel R: copy every received row into the output tensors. Sources in
// [local_lo, local_hi) are read from my PCIe region [src][idx] behind P2P epoch flags; other
// sources (direct path only) from the RDMA recv region [src][idx] behind counter cnt[src].
template <typename scale_t>
class SplitRecvKernel;

template <typename scale_t>
inline void launch_split_recv(void* recv_x,
                              scale_t* recv_x_scales,
                              topk_idx_t* recv_topk_idx,
                              float* recv_topk_weights,
                              SourceMeta* recv_src_meta,
                              const int* recv_gbl_rank_prefix_sum,
                              void** buffer_ptrs_gpu,
                              size_t pcie_ctrl_off,
                              int flag_peers,
                              int flag_wgs,
                              int epoch,
                              const uint8_t* rdma_region,
                              const long* cnt,
                              long cnt_target,
                              int local_lo,
                              int local_hi,
                              bool direct,
                              SplitDispLayout lay,
                              int hidden_int4,
                              int num_scales,
                              int num_topk,
                              int num_experts,
                              int cap,
                              int rank,
                              int pcie_rank,
                              int num_ranks,
                              int num_pcie_ranks,
                              int grid,
                              int* err,
                              sycl::queue& queue) {
    const int local_expert_begin = num_experts > 0 ? rank * (num_experts / num_ranks) : 0;
    const int local_expert_end = num_experts > 0 ? local_expert_begin + num_experts / num_ranks : 0;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitRecvKernel<scale_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const uint8_t* my_pcie = static_cast<const uint8_t*>(buffer_ptrs_gpu[pcie_rank]);
                const int* fl = reinterpret_cast<const int*>(my_pcie + pcie_ctrl_off) + kSplitDispFlag;

                if (sg_id == 0) {
                    for (int i = lane; i < flag_peers * flag_wgs; i += 32)
                        split_wait_ge(fl + (i / flag_wgs) * kSplitMaxFlagWGs + i % flag_wgs, epoch, err);
                } else if (sg_id == 1 && cnt != nullptr) {
                    for (int c = lane; c < num_ranks; c += 32)
                        if (c < local_lo || c >= local_hi) split_wait_ge(cnt + c, cnt_target, err);
                }
                sycl::group_barrier(g);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                lsc_fence_sysacq();

                const int total = recv_gbl_rank_prefix_sum[num_ranks - 1];
                for (int i = w * kSplitNumSG + sg_id; i < total; i += grid * kSplitNumSG) {
                    int s = 0;
                    while (s + 1 < num_ranks && i >= recv_gbl_rank_prefix_sum[s]) ++s;
                    const int idx = i - (s == 0 ? 0 : recv_gbl_rank_prefix_sum[s - 1]);
                    const uint8_t* reg = (s >= local_lo && s < local_hi) ? my_pcie : rdma_region;
                    const uint8_t* src = reg + (static_cast<size_t>(s) * cap + idx) * lay.bpt;
                    const int4_t* src4 = reinterpret_cast<const int4_t*>(src);
                    int4_t* dst4 = static_cast<int4_t*>(recv_x) + static_cast<int64_t>(i) * hidden_int4;
                    for (int k = lane; k < hidden_int4; k += 32) st_na_global_v(dst4 + k, ld_nc_global_v(src4 + k));
                    if (recv_x_scales != nullptr)
                        for (int k = lane; k < num_scales; k += 32)
                            recv_x_scales[static_cast<int64_t>(i) * num_scales + k] =
                                reinterpret_cast<const scale_t*>(src + lay.off_scales)[k];
                    if (recv_topk_idx != nullptr)
                        for (int k = lane; k < num_topk; k += 32) {
                            topk_idx_t iv = static_cast<topk_idx_t>(reinterpret_cast<const int*>(src + lay.off_topk)[k]);
                            float wv = reinterpret_cast<const float*>(src + lay.off_w)[k];
                            if (num_experts > 0) {
                                iv = (iv >= local_expert_begin && iv < local_expert_end) ? iv - local_expert_begin : -1;
                                wv = iv >= 0 ? wv : 0.0f;
                            }
                            recv_topk_idx[static_cast<int64_t>(i) * num_topk + k] = iv;
                            recv_topk_weights[static_cast<int64_t>(i) * num_topk + k] = wv;
                        }
                    if (recv_src_meta != nullptr && lane == 0) {
                        // Forwarder: the token's RDMA slot at the forwarder; direct: its index at me.
                        SourceMeta m;
                        m.src_rdma_rank = s / num_pcie_ranks;
                        m.is_token_in_pcie_rank_bits = direct ? idx : reinterpret_cast<const int*>(src + lay.off_meta)[0];
                        m.src_pcie_rank = s % num_pcie_ranks;
                        recv_src_meta[i] = m;
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// Forwarder combine, kernel P: every received row goes back to its forwarder
// (r, src_pcie_rank) at PCIe region [my pcie][rs][slot].
// ---------------------------------------------------------------------------
class SplitFwdCombPushKernel;

inline void launch_split_fwd_comb_push(const void* x,
                                       const float* topk_weights,
                                       const SourceMeta* src_meta,
                                       const int* gbl_rank_prefix_sum,
                                       void** buffer_ptrs_gpu,
                                       size_t pcie_ctrl_off,
                                       int epoch,
                                       int hidden_int4,
                                       int num_topk,
                                       int bpt,
                                       int cap,
                                       int pcie_rank,
                                       int num_ranks,
                                       int num_rdma_ranks,
                                       int num_pcie_ranks,
                                       int grid,
                                       sycl::queue& queue) {
    const int R = num_rdma_ranks, P = num_pcie_ranks;
    const int hidden_bytes = hidden_int4 * 16;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitFwdCombPushKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int total = gbl_rank_prefix_sum[num_ranks - 1];
                for (int i = w * kSplitNumSG + sg_id; i < total; i += grid * kSplitNumSG) {
                    const SourceMeta m = src_meta[i];
                    const int rs = m.src_rdma_rank, slot = m.is_token_in_pcie_rank_bits, pf = m.src_pcie_rank;
                    uint8_t* dst = static_cast<uint8_t*>(buffer_ptrs_gpu[pf]) +
                                   ((static_cast<size_t>(pcie_rank) * R + rs) * cap + slot) * bpt;
                    const int4_t* src4 = static_cast<const int4_t*>(x) + static_cast<int64_t>(i) * hidden_int4;
                    for (int k = lane; k < hidden_int4; k += 32) st_na_global_v(reinterpret_cast<int4_t*>(dst) + k, ld_nc_global_v(src4 + k));
                    if (topk_weights != nullptr)
                        for (int k = lane; k < num_topk; k += 32)
                            reinterpret_cast<float*>(dst + hidden_bytes)[k] = topk_weights[static_cast<int64_t>(i) * num_topk + k];
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);
                if (sg_id == 0 && lane < P) {
                    int* flag = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[lane]) + pcie_ctrl_off) +
                                kSplitCombFlag + pcie_rank * kSplitMaxFlagWGs + w;
                    uc_store(flag, epoch);
                }
            });
    });
}

// Sum `n` dtype_t rows (plus optional biases) in float and store one dtype_t row; one sub-group.
template <typename dtype_t>
inline __attribute__((always_inline)) void split_reduce_row(int4_t* dst,
                                                            const int4_t* const* srcs,
                                                            int n,
                                                            const int4_t* bias_0,
                                                            const int4_t* bias_1,
                                                            int hidden_int4,
                                                            int lane) {
    constexpr int kElems = EpDtypeTraits<dtype_t>::kElemsPerInt4;
    for (int k = lane; k < hidden_int4; k += 32) {
        float acc[kElems] = {};
        if (bias_0 != nullptr) ep_accumulate_int4<dtype_t>(acc, ld_nc_global_v(bias_0 + k));
        if (bias_1 != nullptr) ep_accumulate_int4<dtype_t>(acc, ld_nc_global_v(bias_1 + k));
        for (int j = 0; j < n; ++j) ep_accumulate_int4<dtype_t>(acc, ld_nc_global_v(srcs[j] + k));
        st_na_global_v(dst + k, ep_pack_int4<dtype_t>(acc));
    }
}

// ---------------------------------------------------------------------------
// Forwarder combine, kernel F: reduce the local contributions of every token
// this rank forwarded, then put the partial sums back to the source node.
// ---------------------------------------------------------------------------
template <typename dtype_t>
class SplitFwdCombForwardKernel;

template <typename dtype_t>
inline void launch_split_fwd_comb_forward(void** buffer_ptrs_gpu,
                                          size_t pcie_ctrl_off,
                                          int epoch,
                                          int flag_wgs,
                                          const int* rdma_rank_prefix_sum,
                                          const int* send_pcie_head,
                                          void* rdma_buffer_ptr,
                                          size_t staging_off,
                                          size_t recv_off,
                                          long* comb_cnt,
                                          int hidden_int4,
                                          int num_topk,
                                          int bpt,
                                          int cap,
                                          int rdma_rank,
                                          int pcie_rank,
                                          int num_rdma_ranks,
                                          int num_pcie_ranks,
                                          int grid,
                                          int* err,
                                          sycl::queue& queue) {
    const unsigned qps = fused_qps_per_pe();
    const int put_tokens = split_env_int("DEEP_EP_SPLIT_PUT_TOKENS", 4);
    const int R = num_rdma_ranks, P = num_pcie_ranks;
    const int hidden_bytes = hidden_int4 * 16;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitFwdCombForwardKernel<dtype_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
                auto* my_pcie = static_cast<uint8_t*>(buffer_ptrs_gpu[pcie_rank]);
                const int* fl = reinterpret_cast<const int*>(my_pcie + pcie_ctrl_off) + kSplitCombFlag;
                const unsigned qp = static_cast<unsigned>(w) % qps;

                if (sg_id == 0) {
                    for (int i = lane; i < P * flag_wgs; i += 32) split_wait_ge(fl + (i / flag_wgs) * kSplitMaxFlagWGs + i % flag_wgs, epoch, err);
                }
                sycl::group_barrier(g);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                lsc_fence_sysacq();

                int excl[NUM_MAX_PCIE_PEERS + 1];
                excl[0] = 0;
                for (int i = 0; i < R; ++i) excl[i + 1] = rdma_rank_prefix_sum[i];
                const int total = excl[R];
                const int chunk = (total + grid - 1) / grid;
                const int j0 = sycl::min(w * chunk, total), j1 = sycl::min(j0 + chunk, total);

                for (int j = j0 + sg_id; j < j1; j += kSplitNumSG) {
                    int rs = 0;
                    while (rs + 1 < R && j >= excl[rs + 1]) ++rs;
                    const int slot = j - excl[rs];
                    const int4_t* srcs[NUM_MAX_PCIE_PEERS];
                    int n = 0;
                    for (int pd = 0; pd < P; ++pd) {
                        if (send_pcie_head[static_cast<int64_t>(j) * NUM_MAX_PCIE_PEERS + pd] < 0) continue;
                        srcs[n++] = reinterpret_cast<const int4_t*>(my_pcie + ((static_cast<size_t>(pd) * R + rs) * cap + slot) * bpt);
                    }
                    uint8_t* dst = base + ((rs == rdma_rank) ? recv_off + (static_cast<size_t>(rdma_rank) * cap + slot) * bpt
                                                             : staging_off + (static_cast<size_t>(rs) * cap + slot) * bpt);
                    split_reduce_row<dtype_t>(reinterpret_cast<int4_t*>(dst), srcs, n, nullptr, nullptr, hidden_int4, lane);
                    for (int k = lane; k < num_topk; k += 32) {
                        float v = 0.f;
                        for (int q = 0; q < n; ++q) v += reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(srcs[q]) + hidden_bytes)[k];
                        reinterpret_cast<float*>(dst + hidden_bytes)[k] = v;
                    }
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);

                for (int rs = 0; rs < R; ++rs) {
                    if (rs == rdma_rank) continue;
                    const int lo = sycl::max(j0, excl[rs]) - excl[rs];
                    const int hi = sycl::min(j1, excl[rs + 1]) - excl[rs];
                    if (hi <= lo) continue;
                    const int pe = rs * P + pcie_rank;
                    const int pieces = (hi - lo + put_tokens - 1) / put_tokens;
                    for (int pc = sg_id; pc < pieces; pc += kSplitNumSG) {
                        const int s0 = lo + pc * put_tokens;
                        const int cnt = sycl::min(put_tokens, hi - s0);
                        uint8_t* dst = base + recv_off + (static_cast<size_t>(rdma_rank) * cap + s0) * bpt;
                        uint8_t* src = base + staging_off + (static_cast<size_t>(rs) * cap + s0) * bpt;
                        ishmemx_putmem_nbi_subgroup(dst, src, static_cast<size_t>(cnt) * bpt, pe, qp, true, sg, true);
                    }
                }
                sycl::group_barrier(g);
                if (sg_id == 0 && lane == 0) {
                    for (int rs = 0; rs < R; ++rs) {
                        if (rs == rdma_rank) continue;
                        split_cnt_add(comb_cnt + rdma_rank, rs * P + pcie_rank, qp, w, grid);
                    }
                }
            });
    });
}

// Combine, kernel R: sum the per-peer partials of every local token (+ bias). `head` is [T][cols]
// (slot in peer c's region, or -1). Peers in [local_lo, local_hi) wait on P2P epoch flags and read
// `local_region` (if non-null); others wait on cnt[c] and read `region` ([c][cap][bpt]).
// Forwarder: cols = R, own node read from `region`. Direct: cols = N, my node from my PCIe buffer.
template <typename dtype_t>
class SplitCombRecvKernel;

template <typename dtype_t>
inline void launch_split_comb_recv(void* combined_x,
                                   float* combined_topk_weights,
                                   const void* bias_0,
                                   const void* bias_1,
                                   const int* head,
                                   int cols,
                                   int local_lo,
                                   int local_hi,
                                   const uint8_t* region,
                                   const uint8_t* local_region,
                                   const long* cnt,
                                   long cnt_target,
                                   const int* flags,
                                   int flag_peers,
                                   int flag_wgs,
                                   int epoch,
                                   int num_combined_tokens,
                                   int hidden_int4,
                                   int num_topk,
                                   int bpt,
                                   int cap,
                                   int grid,
                                   int* err,
                                   sycl::queue& queue) {
    const int hidden_bytes = hidden_int4 * 16;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitCombRecvKernel<dtype_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                if (sg_id == 0) {
                    for (int c = lane; c < cols; c += 32)
                        if (c < local_lo || c >= local_hi) split_wait_ge(cnt + c, cnt_target, err);
                } else if (sg_id == 1 && flags != nullptr) {
                    for (int i = lane; i < flag_peers * flag_wgs; i += 32)
                        split_wait_ge(flags + (i / flag_wgs) * kSplitMaxFlagWGs + i % flag_wgs, epoch, err);
                }
                sycl::group_barrier(g);
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                lsc_fence_sysacq();

                for (int t = w * kSplitNumSG + sg_id; t < num_combined_tokens; t += grid * kSplitNumSG) {
                    const int4_t* srcs[kSplitMaxFanout];
                    int n = 0;
                    for (int c0 = 0; c0 < cols; c0 += 32) {
                        const int c = c0 + lane;
                        const int s = c < cols ? head[static_cast<int64_t>(t) * cols + c] : -1;
                        const int ok = s >= 0 ? 1 : 0;
                        const int nb = static_cast<int>(sycl::reduce_over_group(sg, ok, sycl::plus<int>()));
                        if (nb == 0) continue;
                        for (int l = 0; l < 32 && c0 + l < cols; ++l) {
                            const int sl = sycl::select_from_group(sg, s, l);
                            if (sl >= 0 && n < kSplitMaxFanout)
                            {
                                const int cc = c0 + l;
                                const uint8_t* reg = (local_region != nullptr && cc >= local_lo && cc < local_hi) ? local_region : region;
                                srcs[n++] = reinterpret_cast<const int4_t*>(reg + (static_cast<size_t>(cc) * cap + sl) * bpt);
                            }
                        }
                    }
                    const int4_t* b0 = bias_0 != nullptr ? static_cast<const int4_t*>(bias_0) + static_cast<int64_t>(t) * hidden_int4 : nullptr;
                    const int4_t* b1 = bias_1 != nullptr ? static_cast<const int4_t*>(bias_1) + static_cast<int64_t>(t) * hidden_int4 : nullptr;
                    split_reduce_row<dtype_t>(static_cast<int4_t*>(combined_x) + static_cast<int64_t>(t) * hidden_int4, srcs, n, b0, b1, hidden_int4, lane);
                    if (combined_topk_weights != nullptr)
                        for (int k = lane; k < num_topk; k += 32) {
                            float v = 0.f;
                            for (int q = 0; q < n; ++q) v += reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(srcs[q]) + hidden_bytes)[k];
                            combined_topk_weights[static_cast<int64_t>(t) * num_topk + k] = v;
                        }
                }
            });
    });
}

// Direct dispatch, kernel S: same-node dsts get a P2P write into their PCIe region [me][idx];
// remote dsts are packed into RDMA staging [d][idx], put as contiguous runs to recv [me][idx]
// on d and signalled by one counter AMO per (WG, d). Each WG then raises its P2P epoch flags.
template <typename scale_t>
class SplitDirectSendKernel;

template <typename scale_t>
inline void launch_split_direct_send(const void* x,
                                     const scale_t* x_scales,
                                     const topk_idx_t* topk_idx,
                                     const float* topk_weights,
                                     const int* rank_idx,
                                     int num_tokens,
                                     int hidden_int4,
                                     int num_scales,
                                     int num_topk,
                                     SplitDispLayout lay,
                                     void* rdma_buffer_ptr,
                                     size_t staging_off,
                                     size_t recv_off,
                                     long* disp_cnt,
                                     void** buffer_ptrs_gpu,
                                     size_t pcie_ctrl_off,
                                     int epoch,
                                     int cap,
                                     int rank,
                                     int num_ranks,
                                     int num_pcie_ranks,
                                     int grid,
                                     sycl::queue& queue) {
    const unsigned qps = fused_qps_per_pe();
    const int put_tokens = split_env_int("DEEP_EP_SPLIT_PUT_TOKENS", 4);
    const int N = num_ranks, P = num_pcie_ranks;
    const int node_lo = (rank / P) * P, pcie_rank = rank % P;
    const int chunk = (num_tokens + grid - 1) / std::max(grid, 1);
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitDirectSendKernel<scale_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
                const int t0 = sycl::min(w * chunk, num_tokens);
                const int t1 = sycl::min(t0 + chunk, num_tokens);
                const unsigned qp = static_cast<unsigned>(w) % qps;

                for (int t = t0 + sg_id; t < t1; t += kSplitNumSG) {
                    const int* row = rank_idx + static_cast<int64_t>(t) * N;
                    int d = 0;
                    while (d < N) {
                        uint8_t* dsts[NUM_MAX_PCIE_PEERS];
                        int nd = 0;
                        for (; d < N && nd < NUM_MAX_PCIE_PEERS; ++d) {
                            const int idx = row[d];
                            if (idx < 0) continue;
                            dsts[nd++] = (d >= node_lo && d < node_lo + P)
                                ? static_cast<uint8_t*>(buffer_ptrs_gpu[d - node_lo]) + (static_cast<size_t>(rank) * cap + idx) * lay.bpt
                                : base + staging_off + (static_cast<size_t>(d) * cap + idx) * lay.bpt;
                        }
                        if (nd == 0) continue;
                        const int4_t* src4 = static_cast<const int4_t*>(x) + static_cast<int64_t>(t) * hidden_int4;
                        for (int k = lane; k < hidden_int4; k += 32) {
                            const int4_t v = ld_nc_global_v(src4 + k);
                            for (int j = 0; j < nd; ++j) st_na_global_v(reinterpret_cast<int4_t*>(dsts[j]) + k, v);
                        }
                        for (int k = lane; k < num_scales; k += 32) {
                            const scale_t v = x_scales[static_cast<int64_t>(t) * num_scales + k];
                            for (int j = 0; j < nd; ++j) reinterpret_cast<scale_t*>(dsts[j] + lay.off_scales)[k] = v;
                        }
                        if (topk_idx != nullptr)
                            for (int k = lane; k < num_topk; k += 32) {
                                const int iv = static_cast<int>(topk_idx[static_cast<int64_t>(t) * num_topk + k]);
                                const float wv = topk_weights[static_cast<int64_t>(t) * num_topk + k];
                                for (int j = 0; j < nd; ++j) {
                                    reinterpret_cast<int*>(dsts[j] + lay.off_topk)[k] = iv;
                                    reinterpret_cast<float*>(dsts[j] + lay.off_w)[k] = wv;
                                }
                            }
                    }
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);

                for (int d = 0; d < N; ++d) {
                    if (d >= node_lo && d < node_lo + P) continue;
                    int lo = 0x7fffffff, hi = -1;
                    for (int t = t0 + static_cast<int>(item.get_local_linear_id()); t < t1; t += kSplitWGSize) {
                        const int idx = rank_idx[static_cast<int64_t>(t) * N + d];
                        if (idx >= 0) {
                            lo = sycl::min(lo, idx);
                            hi = sycl::max(hi, idx);
                        }
                    }
                    lo = sycl::reduce_over_group(g, lo, sycl::minimum<int>());
                    hi = sycl::reduce_over_group(g, hi, sycl::maximum<int>());
                    if (hi < lo) continue;
                    const int n = hi - lo + 1;
                    const int pieces = (n + put_tokens - 1) / put_tokens;
                    for (int pc = sg_id; pc < pieces; pc += kSplitNumSG) {
                        const int s0 = lo + pc * put_tokens;
                        const int cnt = sycl::min(put_tokens, lo + n - s0);
                        uint8_t* dst = base + recv_off + (static_cast<size_t>(rank) * cap + s0) * lay.bpt;
                        uint8_t* src = base + staging_off + (static_cast<size_t>(d) * cap + s0) * lay.bpt;
                        ishmemx_putmem_nbi_subgroup(dst, src, static_cast<size_t>(cnt) * lay.bpt, d, qp, true, sg, true);
                    }
                }
                sycl::group_barrier(g);
                if (sg_id == 0) {
                    for (int d = lane; d < N; d += 32)
                        if (d < node_lo || d >= node_lo + P) split_cnt_add(disp_cnt + rank, d, qp, w, grid);
                } else if (sg_id == 1 && lane < P) {
                    int* flag = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[lane]) + pcie_ctrl_off) +
                                kSplitDispFlag + pcie_rank * kSplitMaxFlagWGs + w;
                    uc_store(flag, epoch);
                }
            });
    });
}

// Direct combine, kernel P: return every received row to its source s at [me][idx]:
// P2P for same-node sources, RDMA put of contiguous runs from staging [s][idx] otherwise,
// then one counter AMO per (WG, remote s) and one P2P epoch flag per (WG, same-node rank).
class SplitDirectCombPushKernel;

inline void launch_split_direct_comb_push(const void* x,
                                          const float* topk_weights,
                                          const int* gbl_rank_prefix_sum,
                                          void* rdma_buffer_ptr,
                                          size_t staging_off,
                                          size_t recv_off,
                                          long* comb_cnt,
                                          void** buffer_ptrs_gpu,
                                          size_t pcie_ctrl_off,
                                          int epoch,
                                          int hidden_int4,
                                          int num_topk,
                                          int bpt,
                                          int cap,
                                          int rank,
                                          int num_ranks,
                                          int num_pcie_ranks,
                                          int grid,
                                          sycl::queue& queue) {
    const unsigned qps = fused_qps_per_pe();
    const int put_tokens = split_env_int("DEEP_EP_SPLIT_PUT_TOKENS", 4);
    const int N = num_ranks, P = num_pcie_ranks;
    const int node_lo = (rank / P) * P, pcie_rank = rank % P;
    const int hidden_bytes = hidden_int4 * 16;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<SplitDirectCombPushKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(grid) * kSplitWGSize), sycl::range<1>(kSplitWGSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto g = item.get_group();
                auto sg = item.get_sub_group();
                const int w = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
                const unsigned qp = static_cast<unsigned>(w) % qps;
                const int total = gbl_rank_prefix_sum[N - 1];
                const int chunk = (total + grid - 1) / grid;
                const int i0 = sycl::min(w * chunk, total), i1 = sycl::min(i0 + chunk, total);

                for (int i = i0 + sg_id; i < i1; i += kSplitNumSG) {
                    int s = 0;
                    while (s + 1 < N && i >= gbl_rank_prefix_sum[s]) ++s;
                    const int idx = i - (s == 0 ? 0 : gbl_rank_prefix_sum[s - 1]);
                    uint8_t* dst = (s >= node_lo && s < node_lo + P)
                        ? static_cast<uint8_t*>(buffer_ptrs_gpu[s - node_lo]) + (static_cast<size_t>(rank) * cap + idx) * bpt
                        : base + staging_off + (static_cast<size_t>(s) * cap + idx) * bpt;
                    const int4_t* src4 = static_cast<const int4_t*>(x) + static_cast<int64_t>(i) * hidden_int4;
                    for (int k = lane; k < hidden_int4; k += 32) st_na_global_v(reinterpret_cast<int4_t*>(dst) + k, ld_nc_global_v(src4 + k));
                    if (topk_weights != nullptr)
                        for (int k = lane; k < num_topk; k += 32)
                            reinterpret_cast<float*>(dst + hidden_bytes)[k] = topk_weights[static_cast<int64_t>(i) * num_topk + k];
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                lsc_fence_sysrel();
                sycl::group_barrier(g);

                for (int s = 0; s < N; ++s) {
                    if (s >= node_lo && s < node_lo + P) continue;
                    const int ex0 = s == 0 ? 0 : gbl_rank_prefix_sum[s - 1];
                    const int lo = sycl::max(i0, ex0) - ex0;
                    const int hi = sycl::min(i1, gbl_rank_prefix_sum[s]) - ex0;
                    if (hi <= lo) continue;
                    const int pieces = (hi - lo + put_tokens - 1) / put_tokens;
                    for (int pc = sg_id; pc < pieces; pc += kSplitNumSG) {
                        const int s0 = lo + pc * put_tokens;
                        const int cnt = sycl::min(put_tokens, hi - s0);
                        uint8_t* dst = base + recv_off + (static_cast<size_t>(rank) * cap + s0) * bpt;
                        uint8_t* src = base + staging_off + (static_cast<size_t>(s) * cap + s0) * bpt;
                        ishmemx_putmem_nbi_subgroup(dst, src, static_cast<size_t>(cnt) * bpt, s, qp, true, sg, true);
                    }
                }
                sycl::group_barrier(g);
                if (sg_id == 0) {
                    for (int s = lane; s < N; s += 32)
                        if (s < node_lo || s >= node_lo + P) split_cnt_add(comb_cnt + rank, s, qp, w, grid);
                } else if (sg_id == 1 && lane < P) {
                    int* flag = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs_gpu[lane]) + pcie_ctrl_off) +
                                kSplitCombFlag + pcie_rank * kSplitMaxFlagWGs + w;
                    uc_store(flag, epoch);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// Host entry points.
// ---------------------------------------------------------------------------
struct SplitCaps {
    int cap;
    size_t staging_off, recv_off, pcie_ctrl_off, rdma_ctrl_off;
};

// RDMA = staging [peers][cap] + recv [peers][cap] (peers = R on the forwarder,
// N on the direct path); PCIe = N * cap slots ([N][cap] dispatch, [P][R][cap] or
// [N][cap] combine). Control blocks sit in the last kSplitCtrlBytes of each buffer.
inline SplitCaps split_caps(int bpt, int rdma_peers, int num_ranks, size_t num_rdma_bytes, size_t num_pcie_bytes) {
    TORCH_CHECK(num_rdma_bytes > kSplitCtrlBytes && num_pcie_bytes > kSplitCtrlBytes,
                "split internode: buffers too small; size them with Config::get_{rdma,pcie}_buffer_size_hint()");
    const size_t rdma_data = num_rdma_bytes - kSplitCtrlBytes;
    const size_t pcie_data = num_pcie_bytes - kSplitCtrlBytes;
    const size_t cap_rdma = rdma_data / (2ull * rdma_peers * bpt);
    const size_t cap_pcie = pcie_data / (static_cast<size_t>(num_ranks) * bpt);
    SplitCaps c;
    c.cap = static_cast<int>(std::min<size_t>(std::min(cap_rdma, cap_pcie), 1u << 30));
    c.staging_off = 0;
    c.recv_off = static_cast<size_t>(rdma_peers) * c.cap * bpt;
    c.rdma_ctrl_off = rdma_data;
    c.pcie_ctrl_off = pcie_data;
    return c;
}

// Exact inverse of split_caps: bytes needed so that `max_tokens` rows per source fit
// for both dispatch (bpt from split_disp_layout) and combine (split_comb_bpt).
inline size_t split_bpt_max(int hidden_int4, int scale_bytes, int num_topk) {
    return static_cast<size_t>(
        std::max(split_disp_layout(hidden_int4, scale_bytes, num_topk).bpt, split_comb_bpt(hidden_int4, num_topk)));
}

inline size_t split_rdma_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_pcie_ranks,
                                        int max_tokens, bool direct) {
    const size_t peers = direct ? num_ranks : num_ranks / num_pcie_ranks;
    return kSplitCtrlBytes + 2ull * peers * static_cast<size_t>(max_tokens) * split_bpt_max(hidden_int4, scale_bytes, num_topk);
}

inline size_t split_pcie_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int max_tokens) {
    return kSplitCtrlBytes +
           static_cast<size_t>(num_ranks) * static_cast<size_t>(max_tokens) * split_bpt_max(hidden_int4, scale_bytes, num_topk);
}

void split_dispatch(void* recv_x,
                    void* recv_x_scales,
                    topk_idx_t* recv_topk_idx,
                    float* recv_topk_weights,
                    void* recv_src_meta,
                    const void* x,
                    const void* x_scales,
                    const topk_idx_t* topk_idx,
                    const float* topk_weights,
                    int* send_rdma_head,
                    int* send_pcie_head,
                    const int* recv_rdma_rank_prefix_sum,
                    const int* recv_gbl_rank_prefix_sum,
                    const bool* is_token_in_rank,
                    int num_tokens,
                    int hidden_int4,
                    int num_scales,
                    DispatchFormat format,
                    int num_topk,
                    int num_experts,
                    void* rdma_buffer_ptr,
                    size_t num_rdma_bytes,
                    void* pcie_local_ptr,
                    size_t num_pcie_bytes,
                    void** buffer_ptrs_gpu,
                    int rank,
                    int num_ranks,
                    int num_pcie_ranks,
                    bool cached_mode,
                    bool direct,
                    sycl::queue& queue) {
    const int P = num_pcie_ranks, R = num_ranks / P;
    const int rdma_rank = rank / P, pcie_rank = rank % P;
    TORCH_CHECK((R == 2 || R == 4 || R == 8) && P <= NUM_MAX_PCIE_PEERS, "split internode dispatch supports 2, 4 or 8 nodes of <= 8 ranks");
    TORCH_CHECK(num_ranks <= kSplitMaxCnt, "split internode dispatch: too many ranks");
    const auto lay = split_disp_layout(hidden_int4, dispatch_scale_bytes(num_scales, format), num_topk);
    const auto caps = split_caps(lay.bpt, direct ? num_ranks : R, num_ranks, num_rdma_bytes, num_pcie_bytes);
    TORCH_CHECK(num_tokens <= caps.cap, "split internode dispatch: num_tokens=", num_tokens, " exceeds the per-source capacity ",
                caps.cap, " of the RDMA/PCIe buffers (num_rdma_bytes=", num_rdma_bytes, ", num_pcie_bytes=", num_pcie_bytes,
                "); size them with Config::get_{rdma,pcie}_buffer_size_hint(..., num_max_tokens_per_rank>=", num_tokens, ")");
    const auto grids = split_grids(queue);
    auto& st = split_state(rdma_buffer_ptr);
    split_init_once(st, rdma_buffer_ptr, num_rdma_bytes, pcie_local_ptr, num_pcie_bytes, queue);
    // Non-cached mode just ran notify_dispatch, whose queue.wait() + barrier pairs
    // already order this op after every PE's previous op; cached mode needs its own.
    if (cached_mode)
        split_op_barrier(st, rdma_buffer_ptr, caps.rdma_ctrl_off, buffer_ptrs_gpu, caps.pcie_ctrl_off, rank, num_ranks, P, queue);
    const long epoch = ++st.disp_epoch;
    auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
    long* disp_cnt = reinterpret_cast<long*>(base + caps.rdma_ctrl_off) + kSplitDispCnt;

    const size_t T = static_cast<size_t>(std::max(num_tokens, 1));
    int* scratch = split_scratch(st, T * (num_ranks + R), queue);
    int* rank_idx = scratch;
    int* node_slot = scratch + T * num_ranks;
    if (num_tokens > 0)
        launch_split_layout(is_token_in_rank, num_tokens, num_ranks, P, rank_idx, node_slot, direct ? send_rdma_head : nullptr,
                            direct ? nullptr : send_rdma_head, queue);
    // The scale element type picks the template instance (float: BF16/FP8, uint8_t: MXFP8).
    auto run = [&](auto* recv_scales, const auto* send_scales) {
        if (direct) {
            launch_split_direct_send(x, send_scales, topk_idx, topk_weights, rank_idx, num_tokens, hidden_int4, num_scales, num_topk, lay,
                                     rdma_buffer_ptr, caps.staging_off, caps.recv_off, disp_cnt, buffer_ptrs_gpu, caps.pcie_ctrl_off,
                                     static_cast<int>(epoch), caps.cap, rank, num_ranks, P, grids.send, queue);
            launch_split_recv(recv_x, recv_scales, recv_topk_idx, recv_topk_weights, static_cast<SourceMeta*>(recv_src_meta),
                              recv_gbl_rank_prefix_sum, buffer_ptrs_gpu, caps.pcie_ctrl_off, P, grids.send, static_cast<int>(epoch),
                              base + caps.recv_off, disp_cnt, epoch * kSplitCntUnit, rdma_rank * P, rdma_rank * P + P, true, lay,
                              hidden_int4, num_scales, num_topk, num_experts, caps.cap, rank, pcie_rank, num_ranks, P, grids.copy, st.err, queue);
            return;
        }
        launch_split_fwd_send(x, send_scales, topk_idx, topk_weights, rank_idx, node_slot, num_tokens, hidden_int4, num_scales, num_topk, lay,
                              rdma_buffer_ptr, caps.staging_off, caps.recv_off, disp_cnt, caps.cap, rdma_rank, pcie_rank, R, P, grids.send,
                              queue);
        launch_split_fwd_forward(rdma_buffer_ptr, caps.recv_off, disp_cnt, epoch * kSplitCntUnit, buffer_ptrs_gpu, caps.pcie_ctrl_off,
                                 static_cast<int>(epoch), recv_rdma_rank_prefix_sum, cached_mode ? nullptr : send_pcie_head, lay, caps.cap,
                                 rdma_rank, pcie_rank, R, P, grids.copy, st.err, queue);
        launch_split_recv(recv_x, recv_scales, recv_topk_idx, recv_topk_weights, static_cast<SourceMeta*>(recv_src_meta),
                          recv_gbl_rank_prefix_sum, buffer_ptrs_gpu, caps.pcie_ctrl_off, P, grids.copy, static_cast<int>(epoch), nullptr,
                          nullptr, 0, 0, num_ranks, false, lay, hidden_int4, num_scales, num_topk, num_experts, caps.cap, rank, pcie_rank,
                          num_ranks, P, grids.copy, st.err, queue);
    };
    if (format == DispatchFormat::kMXFP8)
        run(static_cast<uint8_t*>(recv_x_scales), static_cast<const uint8_t*>(x_scales));
    else
        run(static_cast<float*>(recv_x_scales), static_cast<const float*>(x_scales));
}

template <typename dtype_t>
static void split_combine_impl(void* combined_x,
                   float* combined_topk_weights,
                   const void* x,
                   const float* topk_weights,
                   const void* bias_0,
                   const void* bias_1,
                   const int* send_rdma_head,
                   const int* send_pcie_head,
                   const void* src_meta,
                   const int* rdma_rank_prefix_sum,
                   const int* gbl_rank_prefix_sum,
                   int num_combined_tokens,
                   int hidden_int4,
                   int num_topk,
                   void* rdma_buffer_ptr,
                   size_t num_rdma_bytes,
                   void* pcie_local_ptr,
                   size_t num_pcie_bytes,
                   void** buffer_ptrs_gpu,
                   int rank,
                   int num_ranks,
                   int num_pcie_ranks,
                   bool direct,
                   sycl::queue& queue) {
    const int P = num_pcie_ranks, R = num_ranks / P;
    const int rdma_rank = rank / P, pcie_rank = rank % P;
    TORCH_CHECK((R == 2 || R == 4 || R == 8) && P <= NUM_MAX_PCIE_PEERS, "split internode combine supports 2, 4 or 8 nodes of <= 8 ranks");
    const int bpt = split_comb_bpt(hidden_int4, num_topk);
    const auto caps = split_caps(bpt, direct ? num_ranks : R, num_ranks, num_rdma_bytes, num_pcie_bytes);
    TORCH_CHECK(num_combined_tokens <= caps.cap, "split internode combine: num_tokens=", num_combined_tokens,
                " exceeds the per-source capacity ", caps.cap, " of the RDMA/PCIe buffers (num_rdma_bytes=", num_rdma_bytes,
                ", num_pcie_bytes=", num_pcie_bytes, "); size them with Config::get_{rdma,pcie}_buffer_size_hint(..., num_max_tokens_per_rank>=",
                num_combined_tokens, ")");
    const auto grids = split_grids(queue);
    auto& st = split_state(rdma_buffer_ptr);
    split_init_once(st, rdma_buffer_ptr, num_rdma_bytes, pcie_local_ptr, num_pcie_bytes, queue);
    split_op_barrier(st, rdma_buffer_ptr, caps.rdma_ctrl_off, buffer_ptrs_gpu, caps.pcie_ctrl_off, rank, num_ranks, P, queue);
    const long epoch = ++st.comb_epoch;
    auto* base = static_cast<uint8_t*>(rdma_buffer_ptr);
    long* comb_cnt = reinterpret_cast<long*>(base + caps.rdma_ctrl_off) + kSplitCombCnt;

    if (direct) {
        launch_split_direct_comb_push(x, topk_weights, gbl_rank_prefix_sum, rdma_buffer_ptr, caps.staging_off, caps.recv_off, comb_cnt,
                                      buffer_ptrs_gpu, caps.pcie_ctrl_off, static_cast<int>(epoch), hidden_int4, num_topk, bpt, caps.cap,
                                      rank, num_ranks, P, grids.send, queue);
        if (num_combined_tokens > 0) {
            auto* my_pcie = static_cast<const uint8_t*>(pcie_local_ptr);
            launch_split_comb_recv<dtype_t>(combined_x, combined_topk_weights, bias_0, bias_1, send_rdma_head, num_ranks, rdma_rank * P,
                                   rdma_rank * P + P, base + caps.recv_off, my_pcie, comb_cnt, epoch * kSplitCntUnit,
                                   reinterpret_cast<const int*>(my_pcie + caps.pcie_ctrl_off) + kSplitCombFlag, P, grids.send,
                                   static_cast<int>(epoch), num_combined_tokens, hidden_int4, num_topk, bpt, caps.cap, grids.copy, st.err, queue);
        }
        return;
    }
    launch_split_fwd_comb_push(x, topk_weights, static_cast<const SourceMeta*>(src_meta), gbl_rank_prefix_sum, buffer_ptrs_gpu,
                               caps.pcie_ctrl_off, static_cast<int>(epoch), hidden_int4, num_topk, bpt, caps.cap, pcie_rank, num_ranks, R,
                               P, grids.copy, queue);
    launch_split_fwd_comb_forward<dtype_t>(buffer_ptrs_gpu, caps.pcie_ctrl_off, static_cast<int>(epoch), grids.copy, rdma_rank_prefix_sum,
                                  send_pcie_head, rdma_buffer_ptr, caps.staging_off, caps.recv_off, comb_cnt, hidden_int4, num_topk, bpt,
                                  caps.cap, rdma_rank, pcie_rank, R, P, grids.send, st.err, queue);
    if (num_combined_tokens > 0)
        launch_split_comb_recv<dtype_t>(combined_x, combined_topk_weights, bias_0, bias_1, send_rdma_head, R, rdma_rank, rdma_rank + 1,
                               base + caps.recv_off, nullptr, comb_cnt, epoch * kSplitCntUnit, nullptr, 0, 0, 0, num_combined_tokens,
                               hidden_int4, num_topk, bpt, caps.cap, grids.copy, st.err, queue);
}

void split_combine(DataType type,
                   void* combined_x,
                   float* combined_topk_weights,
                   const void* x,
                   const float* topk_weights,
                   const void* bias_0,
                   const void* bias_1,
                   const int* send_rdma_head,
                   const int* send_pcie_head,
                   const void* src_meta,
                   const int* rdma_rank_prefix_sum,
                   const int* gbl_rank_prefix_sum,
                   int num_combined_tokens,
                   int hidden_int4,
                   int num_topk,
                   void* rdma_buffer_ptr,
                   size_t num_rdma_bytes,
                   void* pcie_local_ptr,
                   size_t num_pcie_bytes,
                   void** buffer_ptrs_gpu,
                   int rank,
                   int num_ranks,
                   int num_pcie_ranks,
                   bool direct,
                   sycl::queue& queue) {
    ep_dispatch_combine_dtype(
        type,
        [&]<typename dtype_t>() {
            split_combine_impl<dtype_t>(combined_x, combined_topk_weights, x, topk_weights, bias_0, bias_1, send_rdma_head,
                                        send_pcie_head, src_meta, rdma_rank_prefix_sum, gbl_rank_prefix_sum, num_combined_tokens,
                                        hidden_int4, num_topk, rdma_buffer_ptr, num_rdma_bytes, pcie_local_ptr, num_pcie_bytes,
                                        buffer_ptrs_gpu, rank, num_ranks, num_pcie_ranks, direct, queue);
        },
        "split internode combine");
}
