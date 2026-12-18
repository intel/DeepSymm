// ============================================================================
// FORWARDER-FREE ("DIRECT") INTERNODE NORMAL DISPATCH / COMBINE
// ----------------------------------------------------------------------------
// Every token is RDMA-put directly into its final destination rank, with no node-local
// forwarding stage and no PCIe ring:
//
//     dispatch : x -> send ring[dst_rank] -> [NIC] -> recv ring[src_rank] -> recv_x
//     combine  : x -> send ring[dst_rank] -> [NIC] -> recv ring[src_rank] -> combined_x
//
// All rings live on the iSHMEM symmetric heap, are dimensioned by `num_ranks`, and
// `FusedSymBuffer` places each (channel, rank) send/recv region at the SAME symmetric
// offset on every PE: a sender stages into `data.send_buffer(dst)` and puts it into the
// destination's `data.recv_buffer(me)`; the tail flag is `tail.buffer(me)` on PE dst and
// the head credit `head.buffer(me)` on PE src, i.e. head is indexed by the CONSUMER's rank.
// `dst_pe == dst_rank`; `dst_rank == rank` is local (staging region IS the recv region and
// the flag is a system-scope atomic).
//
// Slot mapping is positional: the k-th token this channel sends to `dst` lands in ring slot
// `k % cap`, and `send_head[token][dst] = k` recorded by dispatch is the slot combine uses
// on the way back, so combine exchanges no metadata of its own.
//
// Grid = num_channels * wgs_per_channel work-groups, block = 16 sub-groups; the rank axis
// is split across work-groups (see the rank-blocking note below) and each kernel uses at
// most ONE named barrier.
//
// Memory semantics: uc_load/uc_store for queue counters, ld_nc_global_v/st_na_global_v plus
// lsc_fence_sysacq/lsc_fence_sysrel around payload, tail AMO on the SAME QP as the payload
// put (RC in-order), head credit on a different QP, never ishmem_quiet(), bounded spins.
// ============================================================================

#define DEEP_EP_DIRECT_SENDER_WARPS 7
#define DEEP_EP_DIRECT_NUM_WARPS 16
#define DEEP_EP_DIRECT_NUM_THREADS (DEEP_EP_DIRECT_NUM_WARPS * 32)

// How many GLOBAL ranks one work-group is responsible for. See the
// "rank blocking" note below. Must be <= min(DEEP_EP_DIRECT_NUM_WARPS, 32).
#define DEEP_EP_DIRECT_RANK_BLOCK DEEP_EP_DIRECT_NUM_WARPS

// Lanes per sub-group; the combine receiver folds the rank axis onto lanes in
// strips of this width.
#define DEEP_EP_DIRECT_LANE_BLOCK 32

// `scale_t`: float (BF16 without scales / FP8) or uint8_t (MXFP8 UE8M0 scales).
template <typename scale_t = float>
class DirectDispatchKernel;
template <typename dtype_t>
class DirectCombineKernel;
class DirectCleanKernel;
class DirectCachedNotifyHeadKernel;

// ---------------------------------------------------------------------------
// RANK BLOCKING
//
// The direct kernels index every ring by GLOBAL rank and split the rank axis across
// work-groups: nb = ceil(num_ranks / DEEP_EP_DIRECT_RANK_BLOCK) per channel, where
// work-group `b` owns global ranks [b*16, min(num_ranks, (b+1)*16)) with every rank index
// rebased by `rank_base`. The last block may be short (`blk = min(16, num_ranks -
// rank_base)`) and every rank rotation is a `% blk` rotation inside the block.
//
// The combine RECEIVER is not rank-split: it reduces contributions from every rank into one
// output row, so it keeps one work-group per channel and folds the rank axis onto lanes in
// strips of 32 (`DEEP_EP_DIRECT_LANE_BLOCK`).
//
// Dispatch launches `num_channels * 2 * nb` work-groups and combine `num_channels *
// (nb + 1)`. All of them spin on each other and must be CO-RESIDENT --
// `fused_num_channels()` divides the device co-residency budget by that factor (see
// deep_ep.cpp).
// ---------------------------------------------------------------------------

// Runtime block sizes, defaulting to the compile-time maxima. Lowering them with
// DEEP_EP_DIRECT_RANK_BLOCK / DEEP_EP_DIRECT_LANE_BLOCK forces the multi-block code paths
// on a small world size.
inline int direct_env_block(const char* name, int dflt, int maxv) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return dflt;
    const int v = std::atoi(e);
    if (v < 1) return dflt;
    return v < maxv ? v : maxv;
}

inline int direct_rank_block() {
    static const int v = direct_env_block("DEEP_EP_DIRECT_RANK_BLOCK", DEEP_EP_DIRECT_RANK_BLOCK, DEEP_EP_DIRECT_RANK_BLOCK);
    return v;
}

inline int direct_lane_block() {
    static const int v = direct_env_block("DEEP_EP_DIRECT_LANE_BLOCK", DEEP_EP_DIRECT_LANE_BLOCK, DEEP_EP_DIRECT_LANE_BLOCK);
    return v;
}

inline int direct_rank_blocks(int num_ranks) {
    const int rb = direct_rank_block();
    return (num_ranks + rb - 1) / rb;
}

// Work-groups per channel for each direct kernel (see the note above).
inline int direct_dispatch_wgs_per_channel(int num_ranks) { return 2 * direct_rank_blocks(num_ranks); }
inline int direct_combine_wgs_per_channel(int num_ranks) { return direct_rank_blocks(num_ranks) + 1; }

// The direct kernels handle any world size with at least two ranks. End-to-end support
// is narrower: non-cached dispatch still runs `notify_dispatch()` (2/4/8 RDMA ranks only)
// and the host entry points require 2..NUM_MAX_PCIE_PEERS PCIe ranks per node.
inline bool direct_supports_ranks(int num_ranks) { return num_ranks >= 2; }

// DEEP_EP_DIRECT: select the forwarder-free internode NORMAL kernels.
// Default ON; set DEEP_EP_DIRECT=0 to fall back to the forwarder kernels.
inline bool direct_mode_enabled(int num_ranks) {
    static const int v = [] {
        const char* e = std::getenv("DEEP_EP_DIRECT");
        if (e == nullptr || e[0] == '\0') return 1;
        return (e[0] == '0') ? 0 : 1;
    }();
    return v != 0 && direct_supports_ranks(num_ranks);
}

// How many sub-warps cooperate on one (rank, channel) queue. 16 warps are available per
// work-group and a work-group serves at most `blk` ranks, so the cap is `16 / blk` each.
// Default 1; `name` names the env var that raises it up to the cap.
inline int direct_split(const char* name, int num_ranks) {
    const int rb = direct_rank_block();
    const int blk = num_ranks < rb ? num_ranks : rb;
    int cap = DEEP_EP_DIRECT_NUM_WARPS / blk;
    if (cap < 1) cap = 1;
    int v = 1;
    const char* e = std::getenv(name);
    if (e != nullptr && e[0] != '\0') {
        const int u = std::atoi(e);
        if (u >= 1) v = (u <= cap) ? u : cap;
    }
    return v;
}

// Symmetric control-plane extents for the inter-epoch clean. Layout:
// [payload send | payload recv] [meta send | meta recv] [head] [tail], with cap * nbpt
// payload bytes and 2 meta ints per (rank, channel) in decoupled send/recv halves, plus one
// u64 head and one u64 tail per (rank, channel).
inline std::pair<int, int> direct_dispatch_clean_meta(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int cap, int num_channels) {
    const int64_t nbpt = fused_num_bytes_per_token(hidden_int4, scale_bytes, num_topk);
    return {static_cast<int>(nbpt * cap * num_ranks * 2 * num_channels / sizeof(int)), 8 * num_ranks * num_channels};
}

inline std::pair<int, int> direct_combine_clean_meta(int hidden_int4, int num_topk, int num_ranks, int cap, int num_channels) {
    const int64_t nbpt = fused_combine_num_bytes_per_token(hidden_int4, num_topk);
    return {static_cast<int>(nbpt * cap * num_ranks * 2 * num_channels / sizeof(int)), 4 * num_ranks * num_channels};
}

// Total symmetric bytes the direct path needs (dispatch and combine overlay the
// same base, so the requirement is the max of the two).
inline size_t direct_rdma_bytes_required(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int cap, int num_channels) {
    const auto d = direct_dispatch_clean_meta(hidden_int4, scale_bytes, num_topk, num_ranks, cap, num_channels);
    const auto c = direct_combine_clean_meta(hidden_int4, num_topk, num_ranks, cap, num_channels);
    const size_t db = (static_cast<size_t>(d.first) + d.second) * sizeof(int);
    const size_t cb = (static_cast<size_t>(c.first) + c.second) * sizeof(int);
    return align_offset(db > cb ? db : cb, NUM_BUFFER_ALIGNMENT_BYTES);
}

// Symmetric bytes the direct COMBINE plane alone needs at its own (adapted) ring capacity.
inline size_t direct_combine_rdma_bytes_required(int hidden_int4, int num_topk, int num_ranks, int cap, int num_channels) {
    const auto c = direct_combine_clean_meta(hidden_int4, num_topk, num_ranks, cap, num_channels);
    return align_offset((static_cast<size_t>(c.first) + c.second) * sizeof(int), NUM_BUFFER_ALIGNMENT_BYTES);
}

// Shrink the ring capacity until `num_channels * num_ranks * cap * nbpt * 2` bytes fit the
// symmetric-heap budget; the floor is `2 * chunk` and is returned even when it does not fit
// (callers must validate the footprint). The result is a multiple of `chunk`: senders put
// whole chunks at chunk-aligned positions without handling ring wrap.
// All inputs are symmetric across ranks, so every PE derives an IDENTICAL cap. Dispatch and
// combine size their own rings from their own `nbpt`.
inline int direct_adaptive_cap(int64_t nbpt, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes) {
    const int floor_cap = chunk > 0 ? 2 * chunk : 1;
    if (cap_cfg <= floor_cap) return cap_cfg;
    // Control plane (meta/head/tail) is cap-independent; charge it first.
    const size_t fixed = static_cast<size_t>(8) * num_ranks * num_channels * sizeof(int);
    if (budget_bytes <= fixed + NUM_BUFFER_ALIGNMENT_BYTES) return floor_cap;
    const size_t per_slot = static_cast<size_t>(nbpt) * num_ranks * 2 * static_cast<size_t>(num_channels);
    if (per_slot == 0) return cap_cfg;
    // Leave the alignment pad out of the budget so the result survives
    // `align_offset()` inside `direct_rdma_bytes_required()`.
    const size_t usable = budget_bytes - fixed - NUM_BUFFER_ALIGNMENT_BYTES;
    size_t fit = usable / per_slot;
    if (fit > static_cast<size_t>(cap_cfg)) return cap_cfg;
    if (chunk > 0) fit -= fit % static_cast<size_t>(chunk);
    if (fit < static_cast<size_t>(floor_cap)) return floor_cap;
    return static_cast<int>(fit);
}

inline int direct_dispatch_cap(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes) {
    return direct_adaptive_cap(
        fused_num_bytes_per_token(hidden_int4, scale_bytes, num_topk), num_ranks, num_channels, cap_cfg, chunk, budget_bytes);
}

inline int direct_combine_cap(
    int hidden_int4, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes) {
    return direct_adaptive_cap(
        fused_combine_num_bytes_per_token(hidden_int4, num_topk), num_ranks, num_channels, cap_cfg, chunk, budget_bytes);
}

// Zero the direct control plane (meta/head/tail). Must be fenced by a cross-PE
// barrier on both sides, exactly like `launch_fused_clean_planes`.
void launch_direct_clean(void* rdma_buffer_ptr, int clean_offset, int num_int_clean, sycl::queue& queue) {
    if (num_int_clean <= 0) return;
    const size_t kWG = 256;
    const size_t global = ((static_cast<size_t>(num_int_clean) + kWG - 1) / kWG) * kWG;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<DirectCleanKernel>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWG)),
                                                       [=](sycl::nd_item<1> item) {
                                                           const int i = static_cast<int>(item.get_global_linear_id());
                                                           if (i < num_int_clean)
                                                               uc_store(static_cast<int*>(rdma_buffer_ptr) + clean_offset + i, 0);
                                                       });
    });
}

// `cached_notify` head transform: rewrite every negative entry of `combined_head` (shape
// {num_combined_tokens, num_ranks}), scanning each channel's token range in REVERSE, to
// -(next_valid_head)-1. Purely local; the rank axis is folded onto lanes in strips of 32
// with `last_head` carried per (strip, lane).
void launch_direct_cached_notify_heads(
    int* combined_head, int num_combined_tokens, int num_ranks, int num_channels, sycl::queue& queue) {
    const int lane_block = direct_lane_block();
    const size_t wg = DEEP_EP_DIRECT_LANE_BLOCK;
    const size_t global = static_cast<size_t>(num_channels) * wg;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<DirectCachedNotifyHeadKernel>(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const int channel = static_cast<int>(item.get_group(0));
                const int lane = static_cast<int>(item.get_local_id(0));
                int token_start_idx = 0, token_end_idx = 0;
                get_channel_task_range(num_combined_tokens, num_channels, channel, token_start_idx, token_end_idx);
                for (int rank_base = 0; rank_base < num_ranks; rank_base += lane_block) {
                    const int r = rank_base + lane;
                    if (lane >= lane_block || r >= num_ranks) continue;
                    int last_head = 1 << 25;
                    for (int t = token_end_idx - 1; t >= token_start_idx; --t) {
                        const int cur = combined_head[static_cast<int64_t>(t) * num_ranks + r];
                        if (cur < 0)
                            combined_head[static_cast<int64_t>(t) * num_ranks + r] = -last_head - 1;
                        else
                            last_head = cur;
                    }
                }
            });
    });
}

// ===========================================================================
// DIRECT DISPATCH
// ===========================================================================
template <typename scale_t>
void launch_direct_dispatch(void* recv_x,
                            scale_t* recv_x_scales,
                            topk_idx_t* recv_topk_idx,
                            float* recv_topk_weights,
                            SourceMeta* recv_src_meta,
                            const void* x,
                            const scale_t* x_scales,
                            const topk_idx_t* topk_idx,
                            const float* topk_weights,
                            int* send_head,
                            int* recv_gbl_channel_prefix_matrix,
                            const int* gbl_channel_prefix_matrix,
                            const int* recv_gbl_rank_prefix_sum,
                            const bool* is_token_in_rank,
                            int num_tokens,
                            int hidden_int4,
                            int num_scales,
                            int num_topk,
                            int num_experts,
                            void* rdma_buffer_ptr,
                            int num_max_rdma_chunked_send_tokens,
                            int num_max_rdma_chunked_recv_tokens,
                            int rank,
                            int num_ranks,
                            int num_pcie_ranks,
                            int num_channels,
                            bool kCachedMode,
                            sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    const int scale_bytes = align_up<int>(num_scales * static_cast<int>(sizeof(scale_t)), 4);
    const int num_bytes_per_token = fused_num_bytes_per_token(hidden_int4, scale_bytes, num_topk);
    const int hidden_bytes = hidden_int4 * static_cast<int>(sizeof(int4_t));
    const unsigned qps_per_pe = fused_qps_per_pe();
    const int rank_block = direct_rank_block();
    const int num_rank_blocks = direct_rank_blocks(num_ranks);
    const int wgs_per_channel = direct_dispatch_wgs_per_channel(num_ranks);
    const int num_eus = num_channels * wgs_per_channel;
    const int rcv_split = direct_split("DEEP_EP_DIRECT_RCV_SPLIT", num_ranks);
    (void)num_rank_blocks;

    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> smem_lock(sycl::range<1>{static_cast<size_t>(DEEP_EP_DIRECT_RANK_BLOCK)}, cgh);
        sycl::local_accessor<int, 1> smem_tail(sycl::range<1>{static_cast<size_t>(DEEP_EP_DIRECT_RANK_BLOCK)}, cgh);
        sycl::local_accessor<unsigned int, 1> smem_window(sycl::range<1>{static_cast<size_t>(DEEP_EP_DIRECT_RANK_BLOCK)}, cgh);
        // Receiver progress board: next unprocessed queue position per (src, sub).
        sycl::local_accessor<int, 1> smem_rcv_pos(sycl::range<1>{static_cast<size_t>(DEEP_EP_DIRECT_NUM_WARPS)}, cgh);

        cgh.parallel_for<DirectDispatchKernel<scale_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_eus) * DEEP_EP_DIRECT_NUM_THREADS),
                              sycl::range<1>(DEEP_EP_DIRECT_NUM_THREADS)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group(0));
                const int warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane_id = static_cast<int>(sg.get_local_linear_id());
                // Work-group decode: `wgs_per_channel` = 2 * nb consecutive work-groups
                // serve one channel; within a channel they alternate sender/receiver and
                // step through the rank blocks.
                const int channel_id = sm_id / wgs_per_channel;
                const int wg_in_channel = sm_id % wgs_per_channel;
                const int block_id = wg_in_channel / 2;
                const bool is_sender_sm = (wg_in_channel % 2 == 0);
                // Global ranks [rank_base, rank_base + blk) owned by this work-group.
                const int rank_base = block_id * rank_block;
                const int blk = sycl::min(rank_block, num_ranks - rank_base);
                const int rdma_rank = rank / num_pcie_ranks;
                const int pcie_rank = rank % num_pcie_ranks;

                // IGC: the named-barrier handle must be a plain SSA local of this
                // function, materialized before any control flow.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                auto* nb_sender = ::named_barrier_init(DEEP_EP_DIRECT_SENDER_WARPS + 1);
#endif

                // Zero the receiver progress board before any role divergence.
                {
                    const int lid = static_cast<int>(item.get_local_linear_id());
                    if (lid < DEEP_EP_DIRECT_NUM_WARPS) smem_rcv_pos[lid] = 0;
                    item.barrier(sycl::access::fence_space::local_space);
                }

                // ---- Symmetric ring layout (dimension = num_ranks) ----
                void* rdma_cursor = rdma_buffer_ptr;
                FusedSymBuffer<uint8_t> ch_data(
                    rdma_cursor, num_max_rdma_chunked_recv_tokens * num_bytes_per_token, num_ranks, channel_id, num_channels);
                FusedSymBuffer<int> ch_meta(rdma_cursor, 2, num_ranks, channel_id, num_channels);
                FusedSymBuffer<uint64_t, false> ch_head(rdma_cursor, 1, num_ranks, channel_id, num_channels);
                FusedSymBuffer<uint64_t, false> ch_tail(rdma_cursor, 1, num_ranks, channel_id, num_channels);

                // =========================================================
                // Sender work-group
                // =========================================================
                if (is_sender_sm) {
                    if (warp_id > DEEP_EP_DIRECT_SENDER_WARPS) return;  // no barrier participation

                    if (warp_id < DEEP_EP_DIRECT_SENDER_WARPS) {
                        // ---------------- kSender ----------------
                        int token_start_idx, token_end_idx;
                        get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

                        // Publish this channel's [start, end) token range per destination
                        // rank as `-value - 1` so the receiver can tell "written" from
                        // "cleared".
                        for (int i = warp_id; i < blk; i += DEEP_EP_DIRECT_SENDER_WARPS) {
                            const int dst_rank = rank_base + i;
                            int* dst_ptr = dst_rank == rank ? ch_meta.recv_buffer(dst_rank) : ch_meta.send_buffer(dst_rank);
                            if (lane_id == 0) {
                                const int v = (channel_id == 0) ? 0 : gbl_channel_prefix_matrix[dst_rank * num_channels + channel_id - 1];
                                uc_store(dst_ptr + 0, -v - 1);
                            } else if (lane_id == 1) {
                                const int v = gbl_channel_prefix_matrix[dst_rank * num_channels + channel_id];
                                uc_store(dst_ptr + 1, -v - 1);
                            }
                            sycl::group_barrier(sg);

                            if (dst_rank != rank) {
                                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                lsc_fence_sysrel();
                                const unsigned qp = static_cast<unsigned>(channel_id) % qps_per_pe;
                                ishmemx_putmem_nbi_subgroup(ch_meta.recv_buffer(rank),
                                                            ch_meta.send_buffer(dst_rank),
                                                            sizeof(int) * 2,
                                                            dst_rank,
                                                            qp,
                                                            true,
                                                            sg,
                                                            true);
                                sycl::group_barrier(sg);
                            }
                        }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                        ::work_group_named_barrier(nb_sender, 0x3);
#else
                        item.barrier(sycl::access::fence_space::global_and_local);
#endif

                        int cached_head = 0, global_tail_idx = 0;
                        // Lane `l` owns global rank `rank_base + l` (l < blk).
                        const int my_lane = lane_id < blk ? lane_id : 0;
                        const int my_rank = rank_base + my_lane;
                        uint8_t* send_buffer_lane =
                            my_rank == rank ? ch_data.recv_buffer(my_rank) : ch_data.send_buffer(my_rank);
                        for (int token_idx = token_start_idx; token_idx < token_end_idx; ++token_idx) {
                            bool in_rank = false;
                            if (lane_id < blk) {
                                in_rank = is_token_in_rank[static_cast<int64_t>(token_idx) * num_ranks + rank_base + lane_id];
                                global_tail_idx += in_rank ? 1 : 0;
                            }
                            sycl::group_barrier(sg);

                            if ((token_idx - token_start_idx) % DEEP_EP_DIRECT_SENDER_WARPS != warp_id) continue;
                            const int tail_idx = in_rank ? global_tail_idx - 1 : -1;

                            uint64_t spins = 0;
                            while (in_rank && tail_idx - cached_head >= num_max_rdma_chunked_recv_tokens) {
                                cached_head = static_cast<int>(poll_load(ch_head.buffer(rank_base + lane_id)));
                                if (++spins > kFusedSpinCap) break;
                            }
                            sycl::group_barrier(sg);

                            if (lane_id < blk && !kCachedMode && send_head != nullptr)
                                send_head[static_cast<int64_t>(token_idx) * num_ranks + rank_base + lane_id] = tail_idx;

                            SourceMeta src_meta{};
                            int num_topk_ranks = 0;
                            uint8_t* dst_send_buffers[DEEP_EP_DIRECT_RANK_BLOCK];
                            for (int i = 0; i < blk; ++i) {
                                int slot_idx = sycl::select_from_group(sg, tail_idx, i);
                                if (slot_idx < 0) continue;
                                slot_idx = slot_idx % num_max_rdma_chunked_recv_tokens;
                                if (lane_id == num_topk_ranks) {
                                    src_meta.src_rdma_rank = rdma_rank;
                                    src_meta.is_token_in_pcie_rank_bits = 0;
                                    src_meta.src_pcie_rank = pcie_rank;
                                }
                                const uint64_t base = sycl::select_from_group(sg, reinterpret_cast<uint64_t>(send_buffer_lane), i);
                                dst_send_buffers[num_topk_ranks++] =
                                    reinterpret_cast<uint8_t*>(base) + static_cast<size_t>(slot_idx) * num_bytes_per_token;
                            }

                            {
                                const int4_t* src4 =
                                    reinterpret_cast<const int4_t*>(x) + static_cast<int64_t>(token_idx) * hidden_int4;
                                for (int i = lane_id; i < hidden_int4; i += 32) {
                                    const int4_t v = ld_nc_global_v(src4 + i);
                                    for (int j = 0; j < num_topk_ranks; ++j)
                                        st_na_global_v(reinterpret_cast<int4_t*>(dst_send_buffers[j]) + i, v);
                                }
                            }
                            for (int i = 0; i < num_topk_ranks; ++i) dst_send_buffers[i] += hidden_bytes;

                            if (x_scales != nullptr) {
                                for (int i = lane_id; i < num_scales; i += 32) {
                                    const scale_t v = x_scales[static_cast<int64_t>(token_idx) * num_scales + i];
                                    for (int j = 0; j < num_topk_ranks; ++j) reinterpret_cast<scale_t*>(dst_send_buffers[j])[i] = v;
                                }
                            }
                            for (int i = 0; i < num_topk_ranks; ++i) dst_send_buffers[i] += scale_bytes;

                            if (lane_id < num_topk_ranks) *reinterpret_cast<SourceMeta*>(dst_send_buffers[lane_id]) = src_meta;
                            for (int i = 0; i < num_topk_ranks; ++i) dst_send_buffers[i] += sizeof(SourceMeta);

                            if (topk_idx != nullptr) {
                                for (int i = lane_id; i < num_topk * num_topk_ranks; i += 32) {
                                    const int rank_idx = i / num_topk, copy_idx = i % num_topk;
                                    const int idx_value =
                                        static_cast<int>(topk_idx[static_cast<int64_t>(token_idx) * num_topk + copy_idx]);
                                    const float w_value = topk_weights[static_cast<int64_t>(token_idx) * num_topk + copy_idx];
                                    reinterpret_cast<int*>(dst_send_buffers[rank_idx])[copy_idx] = idx_value;
                                    reinterpret_cast<float*>(dst_send_buffers[rank_idx] + sizeof(int) * num_topk)[copy_idx] =
                                        w_value;
                                }
                            }
                            sycl::group_barrier(sg);
                            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                            lsc_fence_sysrel();

                            // Release the transaction in the per-destination window,
                            // serialized over dst_rank so a sub-group never holds more
                            // than one SLM lock at a time.
                            for (int r = 0; r < blk; ++r) {
                                const int r_in = sycl::select_from_group(sg, in_rank ? 1 : 0, r);
                                if (!r_in) continue;
                                if (lane_id == r) {
                                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>
                                        lock_ref(smem_lock[r]);
                                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>
                                        tail_ref(smem_tail[r]);
                                    int latest_tail, offset;
                                    uint64_t guard = 0;
                                    while (true) {
                                        while (lock_ref.exchange(1) == 1) {
                                            if (++guard > kFusedSpinCap) break;
                                        }
                                        latest_tail = tail_ref.load();
                                        offset = tail_idx - latest_tail;
                                        if (offset < 32) break;
                                        lock_ref.store(0);
                                        if (++guard > kFusedSpinCap) break;
                                    }
                                    unsigned int window = smem_window[r] | (1u << offset);
                                    if (offset == 0) {
                                        const unsigned int inv = ~window;
                                        const int num_empty_slots = (inv == 0) ? 32 : static_cast<int>(sycl::ctz(inv));
                                        tail_ref.store(latest_tail + num_empty_slots);
                                        window = (num_empty_slots >= 32) ? 0u : (window >> num_empty_slots);
                                    }
                                    smem_window[r] = window;
                                    lock_ref.store(0);
                                }
                                sycl::group_barrier(sg);
                            }
                        }
                        return;
                    }

                    // ------------- kSenderCoordinator -------------
                    if (lane_id < blk) {
                        smem_lock[lane_id] = 0;
                        smem_tail[lane_id] = 0;
                        smem_window[lane_id] = 0;
                    }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                    ::work_group_named_barrier(nb_sender, 0x3);
#else
                    item.barrier(sycl::access::fence_space::global_and_local);
#endif

                    int num_tokens_to_send = 0;
                    if (lane_id < blk) {
                        const int my_rank = rank_base + lane_id;
                        num_tokens_to_send = gbl_channel_prefix_matrix[my_rank * num_channels + channel_id];
                        if (channel_id > 0) num_tokens_to_send -= gbl_channel_prefix_matrix[my_rank * num_channels + channel_id - 1];
                    }

                    int last_issued_tail = 0;
                    uint64_t spins = 0;
                    while (sycl::any_of_group(sg, num_tokens_to_send > 0)) {
                        if (++spins > kFusedSpinCap) break;
                        for (int i = 0; i < blk; ++i) {
                            // Rotate WITHIN the rank block so concurrent channels/ranks do
                            // not all hammer the same destination first.
                            const int dst_lane = (i + channel_id + rank) % blk;
                            const int dst_rank = rank_base + dst_lane;
                            const int synced_num_tokens_to_send = sycl::select_from_group(sg, num_tokens_to_send, dst_lane);
                            if (synced_num_tokens_to_send == 0) continue;

                            int processed_tail;
                            {
                                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    tail_ref(smem_tail[dst_lane]);
                                processed_tail = sycl::select_from_group(sg, tail_ref.load(), 0);
                            }
                            const int synced_last_issued_tail = sycl::select_from_group(sg, last_issued_tail, dst_lane);
                            const int num_tokens_processed = processed_tail - synced_last_issued_tail;
                            if (num_tokens_processed != synced_num_tokens_to_send &&
                                num_tokens_processed < num_max_rdma_chunked_send_tokens)
                                continue;

                            const int num_tokens_to_issue = sycl::min(num_tokens_processed, num_max_rdma_chunked_send_tokens);
                            const unsigned qp = static_cast<unsigned>(channel_id) % qps_per_pe;
                            if (dst_rank != rank) {
                                const int dst_slot_idx = synced_last_issued_tail % num_max_rdma_chunked_recv_tokens;
                                const size_t num_bytes_per_msg = static_cast<size_t>(num_bytes_per_token) * num_tokens_to_issue;
                                uint8_t* dst_ptr =
                                    ch_data.recv_buffer(rank) + static_cast<size_t>(dst_slot_idx) * num_bytes_per_token;
                                uint8_t* src_ptr =
                                    ch_data.send_buffer(dst_rank) + static_cast<size_t>(dst_slot_idx) * num_bytes_per_token;
                                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                lsc_fence_sysrel();
                                ishmemx_putmem_nbi_subgroup(dst_ptr, src_ptr, num_bytes_per_msg, dst_rank, qp, true, sg, true);
                                sycl::group_barrier(sg);
                            } else {
                                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                lsc_fence_sysrel();
                            }
                            sycl::group_barrier(sg);

                            if (lane_id == dst_lane) {
                                last_issued_tail += num_tokens_to_issue;
                                num_tokens_to_send -= num_tokens_to_issue;
                                if (dst_rank == rank) {
                                    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                                     sycl::access::address_space::global_space>
                                        t(*ch_tail.buffer(rank));
                                    t.fetch_add(static_cast<uint64_t>(num_tokens_to_issue));
                                } else {
                                    ishmemx_fence_qp(dst_rank, qp);
                                    ishmemx_long_atomic_add_qp(reinterpret_cast<long*>(ch_tail.buffer(rank)),
                                                               static_cast<long>(num_tokens_to_issue), dst_rank, qp);
                                }
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                    return;
                }

                // =========================================================
                // Receiver work-group: warp w owns (src_rank, sub).
                // =========================================================
                {
                    const int num_live = blk * rcv_split;
                    if (warp_id >= num_live) return;
                    const int slot = warp_id % blk;
                    const int src_rank = rank_base + (slot + channel_id) % blk;
                    const int sub = warp_id / blk;
                    const int prog_slot = slot * rcv_split + sub;

                    const int local_expert_begin = (num_experts > 0) ? rank * (num_experts / num_ranks) : 0;
                    const int local_expert_end = (num_experts > 0) ? local_expert_begin + (num_experts / num_ranks) : 0;

                    int base_offset = (src_rank > 0) ? recv_gbl_rank_prefix_sum[src_rank - 1] : 0;

                    // Wait for the source's channel metadata.
                    int start_offset = 0, end_offset = 0;
                    {
                        uint64_t spins = 0;
                        while (true) {
                            start_offset = poll_load(ch_meta.recv_buffer(src_rank) + 0);
                            end_offset = poll_load(ch_meta.recv_buffer(src_rank) + 1);
                            if (start_offset < 0 && end_offset < 0) {
                                start_offset = -start_offset - 1;
                                end_offset = -end_offset - 1;
                                break;
                            }
                            if (++spins > kFusedSpinCap) break;
                        }
                    }
                    base_offset += start_offset;
                    const int num_tokens_to_recv = end_offset - start_offset;

                    if (sub == 0 && lane_id == 0 && !kCachedMode && recv_gbl_channel_prefix_matrix != nullptr)
                        recv_gbl_channel_prefix_matrix[src_rank * num_channels + channel_id] = base_offset;

                    int cached_tail = 0;
                    int last_credit = 0;

                    // Head credit = the CONTIGUOUS CONSUMED PREFIX over the sub-warps of
                    // this source; sub-warp 0 is the only publisher. Entries are clamped
                    // to `num_tokens_to_recv` so a drained sub-warp never holds the prefix
                    // back.
                    const unsigned head_qp = static_cast<unsigned>(channel_id + num_channels) % qps_per_pe;
                    auto publish_credit = [&](bool force) {
                        int min_pos = kFusedIntMax;
                        for (int t = 0; t < rcv_split; ++t) {
                            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                p(smem_rcv_pos[slot * rcv_split + t]);
                            int v = p.load();
                            if (v > num_tokens_to_recv) v = num_tokens_to_recv;
                            if (v < min_pos) min_pos = v;
                        }
                        if (min_pos == kFusedIntMax || min_pos <= last_credit) return;
                        const int delta = min_pos - last_credit;
                        if (!force && delta < num_max_rdma_chunked_send_tokens) return;
                        if (src_rank == rank) {
                            sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                             sycl::access::address_space::global_space>
                                h(*ch_head.buffer(rank));
                            h.fetch_add(static_cast<uint64_t>(delta));
                        } else {
                            ishmemx_long_atomic_add_qp(reinterpret_cast<long*>(ch_head.buffer(rank)),
                                                       static_cast<long>(delta), src_rank, head_qp);
                        }
                        last_credit = min_pos;
                    };
                    // Each entry holds the sub-warp's NEXT OWNED position (initially
                    // `sub`), so the minimum is always the contiguous consumed prefix.
                    if (lane_id == 0) {
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            p(smem_rcv_pos[prog_slot]);
                        p.store(sycl::min(sub, num_tokens_to_recv));
                    }
                    for (int pos = sub; pos < num_tokens_to_recv; pos += rcv_split) {
                        uint64_t spins = 0;
                        while (cached_tail <= pos) {
                            // Sub-warp 0 is the only credit publisher: keep returning the
                            // prefix the other sub-warps consumed while it waits, or the
                            // producer may never get the credit it needs to send `pos`.
                            if (rcv_split > 1 && sub == 0 && lane_id == 0) publish_credit(true);
                            cached_tail = static_cast<int>(poll_load(ch_tail.buffer(src_rank)));
                            if (++spins > kFusedSpinCap) break;
                        }
                        if (cached_tail <= pos) break;  // spin cap hit
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                        lsc_fence_sysacq();

                        const int slot = pos % num_max_rdma_chunked_recv_tokens;
                        uint8_t* shifted = ch_data.recv_buffer(src_rank) + static_cast<size_t>(slot) * num_bytes_per_token;
                        const int64_t recv_token_idx = base_offset + pos;

                        {
                            int4_t* dst4 = reinterpret_cast<int4_t*>(recv_x) + recv_token_idx * hidden_int4;
                            const int4_t* src4 = reinterpret_cast<const int4_t*>(shifted);
                            for (int k = lane_id; k < hidden_int4; k += 32) st_na_global_v(dst4 + k, ld_nc_global_v(src4 + k));
                        }
                        shifted += hidden_bytes;

                        if (recv_x_scales != nullptr) {
                            const scale_t* src_s = reinterpret_cast<const scale_t*>(shifted);
                            scale_t* dst_s = recv_x_scales + recv_token_idx * num_scales;
                            for (int k = lane_id; k < num_scales; k += 32) dst_s[k] = src_s[k];
                        }
                        shifted += scale_bytes;

                        if (!kCachedMode && recv_src_meta != nullptr && lane_id == 0)
                            recv_src_meta[recv_token_idx] = *reinterpret_cast<const SourceMeta*>(shifted);
                        shifted += sizeof(SourceMeta);

                        if (recv_topk_idx != nullptr && lane_id < num_topk) {
                            topk_idx_t idx_value = static_cast<topk_idx_t>(reinterpret_cast<const int*>(shifted)[lane_id]);
                            float weight_value = reinterpret_cast<const float*>(shifted + sizeof(int) * num_topk)[lane_id];
                            const int64_t recv_idx = recv_token_idx * num_topk + lane_id;
                            if (num_experts > 0) {
                                idx_value = (idx_value >= local_expert_begin && idx_value < local_expert_end)
                                                ? idx_value - local_expert_begin
                                                : -1;
                                weight_value = idx_value >= 0 ? weight_value : 0.0f;
                            }
                            recv_topk_idx[recv_idx] = idx_value;
                            recv_topk_weights[recv_idx] = weight_value;
                        }
                        sycl::group_barrier(sg);

                        // Publish "my next unprocessed position" and let sub-warp 0 return
                        // the contiguous-prefix credit.
                        if (lane_id == 0) {
                            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                p(smem_rcv_pos[prog_slot]);
                            p.store(pos + rcv_split);
                        }
                        if (sub == 0 && lane_id == 0) publish_credit(false);
                    }

                    // This sub-warp has drained its share: expose "past the end" so the
                    // contiguous prefix is not pinned by an idle sub-warp.
                    if (lane_id == 0) {
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            p(smem_rcv_pos[prog_slot]);
                        if (p.load() < num_tokens_to_recv) p.store(num_tokens_to_recv);
                    }

                    // Sub-warp 0 returns the remaining credit so the peer sender can retire.
                    if (sub == 0 && lane_id == 0) {
                        uint64_t spins = 0;
                        while (last_credit < num_tokens_to_recv) {
                            publish_credit(true);
                            if (++spins > kFusedSpinCap) break;
                        }
                    }
                }
            });
    });
#endif
}

// ===========================================================================
// DIRECT COMBINE: each rank returns the tokens it received straight to their senders.
// The first nb work-groups of a channel send, owning (dst_rank, sub) with sub-warp 0
// publishing the tail; the last work-group reduces every rank's contribution and returns
// head credit.
// ===========================================================================
template <typename dtype_t>
void launch_direct_combine(void* combined_x,
                           float* combined_topk_weights,
                           const void* x,
                           const float* topk_weights,
                           const void* bias_0,
                           const void* bias_1,
                           const int* combined_head,
                           const int* gbl_channel_prefix_matrix,
                           const int* gbl_rank_prefix_sum,
                           int num_tokens,
                           int num_combined_tokens,
                           int hidden,
                           int num_topk,
                           void* rdma_buffer_ptr,
                           int num_max_rdma_chunked_send_tokens,
                           int num_max_rdma_chunked_recv_tokens,
                           int rank,
                           int num_ranks,
                           int num_pcie_ranks,
                           int num_channels,
                           sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    constexpr int kRecvWarps = DEEP_EP_DIRECT_NUM_WARPS - 1;

    const int hidden_int4 = hidden / EpDtypeTraits<dtype_t>::kElemsPerInt4;
    const int hidden_bytes = hidden_int4 * static_cast<int>(sizeof(int4_t));
    const int num_bytes_per_token = fused_combine_num_bytes_per_token(hidden_int4, num_topk);
    const unsigned qps_per_pe = fused_qps_per_pe();
    const int rank_block = direct_rank_block();
    const int lane_block = direct_lane_block();
    const int num_rank_blocks = direct_rank_blocks(num_ranks);
    const int wgs_per_channel = direct_combine_wgs_per_channel(num_ranks);
    const int num_eus = num_channels * wgs_per_channel;
    const int snd_split = direct_split("DEEP_EP_DIRECT_SND_SPLIT", num_ranks);
    const int num_lane_blocks = (num_ranks + lane_block - 1) / lane_block;
    (void)num_tokens;
    (void)num_pcie_ranks;

    queue.submit([&](sycl::handler& cgh) {
        // Sender progress board: next unsent queue position per (dst, sub).
        sycl::local_accessor<int, 1> smem_snd_pos(sycl::range<1>{static_cast<size_t>(DEEP_EP_DIRECT_NUM_WARPS)}, cgh);
        sycl::local_accessor<int, 1> smem_rcv_head(sycl::range<1>{static_cast<size_t>(kRecvWarps * num_ranks)}, cgh);
        sycl::local_accessor<int, 1> smem_rcv_retired(sycl::range<1>{static_cast<size_t>(kRecvWarps)}, cgh);
        // Per-rank head watermark already returned by the receiver coordinator, held in SLM
        // because the coordinator walks the rank axis in lane strips.
        sycl::local_accessor<int, 1> smem_rcv_last_head(sycl::range<1>{static_cast<size_t>(num_ranks)}, cgh);

        cgh.parallel_for<DirectCombineKernel<dtype_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_eus) * DEEP_EP_DIRECT_NUM_THREADS),
                              sycl::range<1>(DEEP_EP_DIRECT_NUM_THREADS)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group(0));
                const int warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane_id = static_cast<int>(sg.get_local_linear_id());
                // Work-group decode: `nb` sender work-groups (one per rank block)
                // followed by ONE receiver work-group, per channel.
                const int channel_id = sm_id / wgs_per_channel;
                const int wg_in_channel = sm_id % wgs_per_channel;
                const bool is_sender_sm = (wg_in_channel < num_rank_blocks);
                const int rank_base = wg_in_channel * rank_block;
                const int blk = is_sender_sm ? sycl::min(rank_block, num_ranks - rank_base) : 0;

                // IGC: plain SSA named-barrier handle, materialized before any branch.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                auto* nb_rcv = ::named_barrier_init(kRecvWarps + 1);
#endif

                {
                    const int lid = static_cast<int>(item.get_local_linear_id());
                    if (lid < DEEP_EP_DIRECT_NUM_WARPS) smem_snd_pos[lid] = 0;
                    item.barrier(sycl::access::fence_space::local_space);
                }

                // ---- Symmetric ring layout (dimension = num_ranks) ----
                void* rdma_cursor = rdma_buffer_ptr;
                FusedSymBuffer<uint8_t> ch_data(
                    rdma_cursor, num_max_rdma_chunked_recv_tokens * num_bytes_per_token, num_ranks, channel_id, num_channels);
                FusedSymBuffer<uint64_t, false> ch_head(rdma_cursor, 1, num_ranks, channel_id, num_channels);
                FusedSymBuffer<uint64_t, false> ch_tail(rdma_cursor, 1, num_ranks, channel_id, num_channels);

                // =========================================================
                // Sender work-group: warp w owns (dst_rank, sub).
                // =========================================================
                if (is_sender_sm) {
                    const int num_live = blk * snd_split;
                    if (warp_id >= num_live) return;
                    const int lane_slot = warp_id % blk;
                    const int sub = warp_id / blk;
                    const int prog_slot = lane_slot * snd_split + sub;
                    const int dst_rank = rank_base + (lane_slot + channel_id + rank) % blk;

                    const int prefix_idx = dst_rank * num_channels + channel_id;
                    const int token_base = gbl_channel_prefix_matrix[prefix_idx];
                    const int token_end = (prefix_idx + 1 == num_channels * num_ranks)
                                              ? gbl_rank_prefix_sum[num_ranks - 1]
                                              : gbl_channel_prefix_matrix[prefix_idx + 1];
                    const int num_tokens_to_send = token_end - token_base;

                    const int chunk = num_max_rdma_chunked_send_tokens;
                    const unsigned qp = static_cast<unsigned>(channel_id) % qps_per_pe;
                    int cached_head = 0;
                    int last_tail = 0;

                    // Publish the CONTIGUOUS COMPLETED PREFIX as the queue tail. Only
                    // sub-warp 0 ever writes the tail; entries are clamped to
                    // `num_tokens_to_send` so an idle sub-warp cannot pin the prefix.
                    auto publish_tail = [&]() {
                        int min_pos = kFusedIntMax;
                        for (int t = 0; t < snd_split; ++t) {
                            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                p(smem_snd_pos[lane_slot * snd_split + t]);
                            int v = p.load();
                            if (v > num_tokens_to_send) v = num_tokens_to_send;
                            if (v < min_pos) min_pos = v;
                        }
                        if (min_pos == kFusedIntMax || min_pos <= last_tail) return;
                        const int delta = min_pos - last_tail;
                        if (dst_rank == rank) {
                            sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                             sycl::access::address_space::global_space>
                                t(*ch_tail.buffer(rank));
                            t.fetch_add(static_cast<uint64_t>(delta));
                        } else {
                            ishmemx_fence_qp(dst_rank, qp);
                            ishmemx_long_atomic_add_qp(reinterpret_cast<long*>(ch_tail.buffer(rank)),
                                                       static_cast<long>(delta), dst_rank, qp);
                        }
                        last_tail = min_pos;
                    };

                    // Sub-warp `sub` owns the chunks c with c % snd_split == sub. Its board
                    // entry is the start of its NEXT OWNED chunk (clamped to the queue
                    // length), so the minimum over sub-warps is exactly the contiguous
                    // completed prefix; a sub-warp still waiting for its first credit does
                    // not pin the tail at zero.
                    auto set_snd_pos = [&](int v) {
                        if (lane_id != 0) return;
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            p(smem_snd_pos[prog_slot]);
                        p.store(sycl::min(v, num_tokens_to_send));
                    };
                    set_snd_pos(sub * chunk);
                    for (int c = sub; c * chunk < num_tokens_to_send; c += snd_split) {
                        const int pos = c * chunk;
                        const int n = sycl::min(chunk, num_tokens_to_send - pos);
                        const int slot0 = pos % num_max_rdma_chunked_recv_tokens;

                        // Flow control. Sub-warp 0 must keep draining the tail while it
                        // waits: it is the only publisher, and the credit it waits for is
                        // produced only by a consumer that sees the tail move.
                        uint64_t spins = 0;
                        while (pos + n - cached_head > num_max_rdma_chunked_recv_tokens) {
                            if (sub == 0 && lane_id == 0) publish_tail();
                            cached_head = static_cast<int>(poll_load(ch_head.buffer(dst_rank)));
                            if (++spins > kFusedSpinCap) break;
                        }

                        uint8_t* stage = (dst_rank == rank ? ch_data.recv_buffer(rank) : ch_data.send_buffer(dst_rank)) +
                                         static_cast<size_t>(slot0) * num_bytes_per_token;
                        for (int i = 0; i < n; ++i) {
                            const int4_t* src4 = static_cast<const int4_t*>(x) +
                                                 static_cast<int64_t>(token_base + pos + i) * hidden_int4;
                            int4_t* dst4 = reinterpret_cast<int4_t*>(stage + static_cast<size_t>(i) * num_bytes_per_token);
                            for (int k = lane_id; k < hidden_int4; k += 32) st_na_global_v(dst4 + k, ld_nc_global_v(src4 + k));
                            if (topk_weights != nullptr && lane_id < num_topk) {
                                float* dst_w = reinterpret_cast<float*>(stage + static_cast<size_t>(i) * num_bytes_per_token +
                                                                        hidden_bytes + sizeof(SourceMeta));
                                dst_w[lane_id] = topk_weights[static_cast<int64_t>(token_base + pos + i) * num_topk + lane_id];
                            }
                        }
                        sycl::group_barrier(sg);
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                        lsc_fence_sysrel();

                        if (dst_rank != rank) {
                            uint8_t* dst_ptr = ch_data.recv_buffer(rank) + static_cast<size_t>(slot0) * num_bytes_per_token;
                            uint8_t* src_ptr = ch_data.send_buffer(dst_rank) + static_cast<size_t>(slot0) * num_bytes_per_token;
                            ishmemx_putmem_nbi_subgroup(dst_ptr, src_ptr, static_cast<size_t>(num_bytes_per_token) * n, dst_rank,
                                                        qp, true, sg, true);
                            sycl::group_barrier(sg);
                        }

                        set_snd_pos((c + snd_split) * chunk);
                        if (sub == 0 && lane_id == 0) publish_tail();
                    }

                    // Drained my share: expose "past the end".
                    set_snd_pos(num_tokens_to_send);

                    // Sub-warp 0 drains the remaining contiguous prefix.
                    if (sub == 0 && lane_id == 0) {
                        uint64_t spins = 0;
                        while (last_tail < num_tokens_to_send) {
                            publish_tail();
                            if (++spins > kFusedSpinCap) break;
                        }
                    }
                    return;
                }

                // =========================================================
                // Receiver work-group: warps 0..kRecvWarps-1 reduce, warp
                // kRecvWarps returns head credit.
                // =========================================================
                if (warp_id < kRecvWarps) {
                    for (int rb = 0; rb < num_ranks; rb += lane_block)
                        if (lane_id < lane_block && rb + lane_id < num_ranks)
                            smem_rcv_head[warp_id * num_ranks + rb + lane_id] = 0;
                    if (lane_id == 0) smem_rcv_retired[warp_id] = 0;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                    ::work_group_named_barrier(nb_rcv, 0x3);
#else
                    item.barrier(sycl::access::fence_space::global_and_local);
#endif

                    int token_start_idx = 0, token_end_idx = 0;
                    get_channel_task_range(num_combined_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

                    int cached_tail = 0;
                    for (int64_t token_idx = token_start_idx + warp_id; token_idx < token_end_idx; token_idx += kRecvWarps) {
                        // The rank axis is walked in lane strips. With more than one
                        // strip, publish EVERY strip's expected head before blocking on
                        // any of them, so the coordinator never reads a stale entry.
                        if (num_lane_blocks > 1) {
                            for (int rb = 0; rb < num_ranks; rb += lane_block) {
                                const int r = rb + lane_id;
                                if (lane_id >= lane_block || r >= num_ranks) continue;
                                const int eh = combined_head[token_idx * num_ranks + r];
                                slm_store(smem_rcv_head, warp_id * num_ranks + r, eh < 0 ? (-eh - 1) : eh);
                            }
                        }

                        // Collect (src_rank, slot) for every rank that holds a copy of
                        // this token. The host (`internode_combine`) rejects any routing
                        // with more than 32 destination ranks per token, so 32 entries
                        // always fit; the `break` below is only a memory-safety guard.
                        int num_src_ranks = 0;
                        int src_ranks[DEEP_EP_DIRECT_LANE_BLOCK];
                        int src_slots[DEEP_EP_DIRECT_LANE_BLOCK];
                        for (int rb = 0; rb < num_ranks; rb += lane_block) {
                            const int strip = sycl::min(lane_block, num_ranks - rb);
                            const int r = rb + lane_id;
                            const bool lane_active = lane_id < strip;
                            int expected_head = -1;
                            if (lane_active) {
                                expected_head = combined_head[token_idx * num_ranks + r];
                                if (num_lane_blocks == 1)
                                    slm_store(smem_rcv_head, warp_id * num_ranks + r,
                                              expected_head < 0 ? (-expected_head - 1) : expected_head);
                            }

                            // Each strip polls its own rank's tail, so the cached value
                            // may not be carried across strips.
                            if (num_lane_blocks > 1) cached_tail = 0;
                            uint64_t spins = 0;
                            while (cached_tail <= expected_head) {
                                cached_tail = static_cast<int>(poll_load(ch_tail.buffer(lane_active ? r : 0)));
                                if (++spins > kFusedSpinCap) break;
                            }
                            sycl::group_barrier(sg);
                            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                            lsc_fence_sysacq();

                            for (int i = 0; i < strip; ++i) {
                                if (!sycl::select_from_group(sg, expected_head >= 0 ? 1 : 0, i)) continue;
                                if (num_src_ranks >= DEEP_EP_DIRECT_LANE_BLOCK) break;
                                src_slots[num_src_ranks] =
                                    sycl::select_from_group(sg, expected_head, i) % num_max_rdma_chunked_recv_tokens;
                                src_ranks[num_src_ranks++] = rb + i;
                            }
                        }

                        auto get_addr_fn = [&](int src_rank, int slot_idx, int hidden_int4_idx) -> const int4_t* {
                            return reinterpret_cast<const int4_t*>(ch_data.recv_buffer(src_rank) +
                                                                   static_cast<size_t>(slot_idx) * num_bytes_per_token) +
                                   hidden_int4_idx;
                        };
                        auto recv_tw_fn = [&](int src_rank, int slot_idx, int k) -> float {
                            return uc_load(reinterpret_cast<const float*>(ch_data.recv_buffer(src_rank) +
                                                                          static_cast<size_t>(slot_idx) * num_bytes_per_token +
                                                                          hidden_bytes + sizeof(SourceMeta)) +
                                           k);
                        };
                        fused_combine_token_list<dtype_t, true>(
                            num_src_ranks, src_ranks, src_slots, lane_id, hidden_int4, num_topk,
                            static_cast<int4_t*>(combined_x) + token_idx * hidden_int4,
                            combined_topk_weights == nullptr ? nullptr : combined_topk_weights + token_idx * num_topk,
                            bias_0 == nullptr ? nullptr : static_cast<const int4_t*>(bias_0) + token_idx * hidden_int4,
                            bias_1 == nullptr ? nullptr : static_cast<const int4_t*>(bias_1) + token_idx * hidden_int4,
                            num_max_rdma_chunked_recv_tokens, get_addr_fn, recv_tw_fn, sg);
                    }

                    sycl::group_barrier(sg);
                    if (lane_id == 0) {
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            r(smem_rcv_retired[warp_id]);
                        r.store(1);
                    }
                    return;
                }

                // ---------------- Receiver coordinator ----------------
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                ::work_group_named_barrier(nb_rcv, 0x3);
#else
                item.barrier(sycl::access::fence_space::global_and_local);
#endif
                {
                    // One watermark per GLOBAL rank, kept in SLM because the rank axis is
                    // walked in lane strips.
                    for (int rb = 0; rb < num_ranks; rb += lane_block)
                        if (lane_id < lane_block && rb + lane_id < num_ranks) smem_rcv_last_head[rb + lane_id] = 0;
                    sycl::group_barrier(sg);

                    uint64_t spins = 0;
                    while (true) {
                        bool all_done = true;
                        for (int i = 0; i < kRecvWarps; ++i) {
                            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                r(smem_rcv_retired[i]);
                            if (r.load() == 0) all_done = false;
                        }
                        if (all_done) break;

                        for (int rb = 0; rb < num_ranks; rb += lane_block) {
                            const int src_rank = rb + lane_id;
                            const bool lane_active = lane_id < lane_block && src_rank < num_ranks;
                            int min_head = kFusedIntMax;
                            for (int i = 0; i < kRecvWarps; ++i) {
                                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    r(smem_rcv_retired[i]);
                                if (r.load() == 0) {
                                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>
                                        h(smem_rcv_head[i * num_ranks + (lane_active ? src_rank : 0)]);
                                    min_head = sycl::min(min_head, h.load());
                                }
                            }
                            if (!lane_active) continue;
                            const int last_head = smem_rcv_last_head[src_rank];
                            if (min_head == kFusedIntMax || min_head < last_head + num_max_rdma_chunked_send_tokens) continue;

                            const unsigned qp = static_cast<unsigned>(channel_id + num_channels) % qps_per_pe;
                            if (src_rank != rank) {
                                ishmemx_long_atomic_add_qp(reinterpret_cast<long*>(ch_head.buffer(rank)),
                                                          static_cast<long>(min_head - last_head), src_rank, qp);
                            } else {
                                sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                                 sycl::access::address_space::global_space>
                                    h(*ch_head.buffer(rank));
                                h.fetch_add(static_cast<uint64_t>(min_head - last_head));
                            }
                            smem_rcv_last_head[src_rank] = min_head;
                        }
                        if (++spins > kFusedSpinCap) break;
                    }
                }
            });
    });
#endif
}
