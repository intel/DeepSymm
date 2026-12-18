// ============================================================================
// Fused, warp-specialized internode combine, plus the head-transform half of
// `cached_notify`.
//
// Structure:
//   * grid  = num_channels * 2 work-groups; odd sm_id = forwarder SM,
//             even sm_id = PCIE-sender / RDMA-receiver SM
//   * block = (Shape::kForwarders + 1) * 32
//   * roles = kPCIESender / kPCIEAndRDMAForwarder / kRDMAReceiver / kCoordinator
//
// Warp-subset synchronization uses SPIR-V named barriers counted in sub-groups: one of
// Shape::kForwarders + 1 (forwarder SM warps + coordinator), one of Shape::kRDMAReceivers + 1
// (receiver SM warps + coordinator), and one of Shape::kWarpsPerForwarder per destination RDMA
// rank selected by a literal if/else chain. Shape::kWarpsPerForwarder == 1 degenerates to
// sycl::group_barrier(sub_group).
//
// Mechanics:
//   C1. Payload moves in lane-strided 16B (int4) LSC copies in both forwarder and
//       receiver.
//   C2. NUM_MAX_PCIE_PEERS is the PCIE-sender warp count; peer-count strides use
//       the runtime num_pcie_ranks.
//   C3. All cross-rank PCIE traffic is a push: the sender writes x/tail into the
//       destination buffer and reads head from its own; the coordinator writes
//       head into the peer buffer.
//   C4. RDMA payload goes out with ishmemx_putmem_nbi_subgroup and is released by
//       ishmemx_fence_qp + ishmemx_long_atomic_add_qp on the same qp, or by a
//       local atomic for self.
//   C5. Queue counters use uc_load/uc_store plus a system-scope fence; payload
//       reads go through ld_nc_global_v.
//   C6. Spin loops are bounded by kFusedSpinCap.
// ============================================================================

#ifndef DEEP_EP_COMBINE_FWD_WARPS
#define DEEP_EP_COMBINE_FWD_WARPS 24
#endif

// Shape constants for the fused combine kernel; kept as static members so they
// are never captured as kernel-lambda locals.
template <int R>
struct FusedCombineShape {
    static constexpr int kWarpsPerForwarder = (DEEP_EP_COMBINE_FWD_WARPS / R > 0) ? DEEP_EP_COMBINE_FWD_WARPS / R : 1;
    static constexpr int kForwarders = R * kWarpsPerForwarder;
    static constexpr int kRDMAReceivers = kForwarders - NUM_MAX_PCIE_PEERS;
};

template <int kNumRDMARanks, typename dtype_t>
class FusedCombineKernel;
template <int kNumRDMARanks>
class CachedNotifyRdmaHeadKernel;
template <int kNumRDMARanks>
class CachedNotifyPcieHeadKernel;

// Bytes per token in the queues: hidden payload + SourceMeta + topk weights,
// aligned up to int4.
inline int fused_combine_num_bytes_per_token(int hidden_int4, int num_topk) {
    const size_t raw = static_cast<size_t>(hidden_int4) * sizeof(int4_t) + sizeof(SourceMeta) +
                       static_cast<size_t>(num_topk) * sizeof(float);
    return static_cast<int>(align_offset(raw, sizeof(int4_t)));
}

// ---------------------------------------------------------------------------
// `cached_notify` head transform. Rewrites every negative entry of
// combined_rdma_head / combined_pcie_head, scanning each channel's token range
// in reverse, to -(next_valid_head)-1. Purely local.
// ---------------------------------------------------------------------------
template <int kNumRDMARanks>
void launch_fused_cached_notify_heads(int* combined_rdma_head,
                                      int* combined_pcie_head,
                                      int num_combined_tokens,
                                      int num_channels,
                                      const int* rdma_channel_prefix_matrix,
                                      const int* rdma_rank_prefix_sum,
                                      int num_pcie_ranks,
                                      sycl::queue& queue) {
    (void)num_pcie_ranks;
    // combined_rdma_head: one lane per RDMA rank, one sub-group per channel.
    {
        const size_t wg = 32;
        const size_t global = static_cast<size_t>(num_channels) * wg;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<CachedNotifyRdmaHeadKernel<kNumRDMARanks>>(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                    const int channel = static_cast<int>(item.get_group(0));
                    const int lane = static_cast<int>(item.get_local_id(0));
                    if (lane >= kNumRDMARanks) return;
                    int token_start_idx = 0, token_end_idx = 0;
                    get_channel_task_range(num_combined_tokens, num_channels, channel, token_start_idx, token_end_idx);
                    int last_head = 1 << 25;
                    for (int t = token_end_idx - 1; t >= token_start_idx; --t) {
                        const int cur = combined_rdma_head[static_cast<int64_t>(t) * kNumRDMARanks + lane];
                        if (cur < 0)
                            combined_rdma_head[static_cast<int64_t>(t) * kNumRDMARanks + lane] = -last_head - 1;
                        else
                            last_head = cur;
                    }
                });
        });
    }
    // combined_pcie_head: one lane per PCIE peer, one sub-group per (rdma rank, channel).
    {
        const size_t wg = 32;
        const size_t global = static_cast<size_t>(kNumRDMARanks) * num_channels * wg;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<CachedNotifyPcieHeadKernel<kNumRDMARanks>>(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                    const int g = static_cast<int>(item.get_group(0));
                    const int dst_rdma_rank = g / num_channels;
                    const int channel = g % num_channels;
                    const int lane = static_cast<int>(item.get_local_id(0));
                    if (lane >= NUM_MAX_PCIE_PEERS) return;
                    int token_start_idx =
                        channel == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel - 1];
                    int token_end_idx = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel];
                    const int shift = dst_rdma_rank == 0 ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
                    token_start_idx += shift;
                    token_end_idx += shift;
                    int last_head = 1 << 25;
                    for (int t = token_end_idx - 1; t >= token_start_idx; --t) {
                        const int cur = combined_pcie_head[static_cast<int64_t>(t) * NUM_MAX_PCIE_PEERS + lane];
                        if (cur < 0)
                            combined_pcie_head[static_cast<int64_t>(t) * NUM_MAX_PCIE_PEERS + lane] = -last_head - 1;
                        else
                            last_head = cur;
                    }
                });
        });
    }
}

// Relaxed SLM publish/observe helpers; the coordinator polls this state with no
// intervening barrier.
template <typename Acc>
inline __attribute__((always_inline)) void slm_store(const Acc& acc, int idx, int value) {
    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        r(acc[idx]);
    r.store(value);
}

template <typename Acc>
inline __attribute__((always_inline)) int slm_load(const Acc& acc, int idx) {
    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        r(acc[idx]);
    return r.load();
}

// ---------------------------------------------------------------------------
// Reduction over an already gathered list of (src_rank, slot) pairs. A token
// reaches at most num_topk <= 32 ranks, so a 32-entry list always suffices.
// ---------------------------------------------------------------------------
template <typename dtype_t, bool kMaybeWithBias, typename GetAddrFn, typename RecvTWFn>
inline __attribute__((always_inline)) void fused_combine_token_list(int num_topk_ranks,
                                const int* topk_ranks,
                                const int* slot_indices,
                                int lane_id,
                                int hidden_int4,
                                int num_topk,
                                int4_t* combined_row,
                                float* combined_topk_weights,
                                const int4_t* bias_0_int4,
                                const int4_t* bias_1_int4,
                                int num_max_recv_tokens,
                                const GetAddrFn& get_addr_fn,
                                const RecvTWFn& recv_tw_fn,
                                const sycl::sub_group& sg) {
    (void)num_max_recv_tokens;
    (void)sg;
    // Conversions stay inline (EpDtypeTraits): bfloat16 operator conversions lower to
    // devicelib stack calls, which IGC cannot combine with SPIR-V NamedBarrier.
    constexpr int kDtypePerInt4 = EpDtypeTraits<dtype_t>::kElemsPerInt4;

    for (int i = lane_id; i < hidden_int4; i += 32) {
        float values[kDtypePerInt4] = {};
        if constexpr (kMaybeWithBias) {
            if (bias_0_int4 != nullptr) ep_accumulate_int4<dtype_t>(values, ld_nc_global_v(bias_0_int4 + i));
            if (bias_1_int4 != nullptr) ep_accumulate_int4<dtype_t>(values, ld_nc_global_v(bias_1_int4 + i));
        }
        for (int j = 0; j < num_topk_ranks; ++j) {
            // Payload read is L1-bypass / L3-cacheable. The producer publishes the payload
            // before bumping the queue tail and the consumer only gets here after
            // poll_load(tail) + acquire fence + lsc_fence_sysacq().
            ep_accumulate_int4<dtype_t>(values, ld_nc_global_v(get_addr_fn(topk_ranks[j], slot_indices[j], i)));
        }
        const int4_t out = ep_pack_int4<dtype_t>(values);
        // Cached write-back store; the forwarder's RDMA staging buffer is flushed by the
        // release fence + lsc_fence_sysrel() issued before ishmemx_putmem_nbi_subgroup.
        st_na_global_v(combined_row + i, out);
    }

    if (lane_id < num_topk && combined_topk_weights != nullptr) {
        float value = 0.f;
        for (int i = 0; i < num_topk_ranks; ++i) value += recv_tw_fn(topk_ranks[i], slot_indices[i], lane_id);
        uc_store(combined_topk_weights + lane_id, value);
    }
}

// Gathers one lane per rank into a list, then reduces. Used by the forwarder
// and receiver combine paths.
template <typename dtype_t, int kNumRanks, bool kMaybeWithBias, int kMaxNumRanks, typename GetAddrFn, typename RecvTWFn>
inline __attribute__((always_inline)) void fused_combine_token(bool is_token_in_rank,
                                int head_idx,
                                int lane_id,
                                int hidden_int4,
                                int num_topk,
                                int4_t* combined_row,
                                float* combined_topk_weights,
                                const int4_t* bias_0_int4,
                                const int4_t* bias_1_int4,
                                int num_max_recv_tokens,
                                const GetAddrFn& get_addr_fn,
                                const RecvTWFn& recv_tw_fn,
                                const sycl::sub_group& sg) {
    int num_topk_ranks = 0;
    int topk_ranks[kMaxNumRanks];
    int slot_indices[kMaxNumRanks];
    for (int i = 0; i < kNumRanks; ++i) {
        if (sycl::select_from_group(sg, is_token_in_rank ? 1 : 0, i)) {
            slot_indices[num_topk_ranks] = sycl::select_from_group(sg, head_idx, i) % num_max_recv_tokens;
            topk_ranks[num_topk_ranks++] = i;
        }
    }
    fused_combine_token_list<dtype_t, kMaybeWithBias>(num_topk_ranks, topk_ranks, slot_indices, lane_id, hidden_int4, num_topk,
                                             combined_row, combined_topk_weights, bias_0_int4, bias_1_int4,
                                             num_max_recv_tokens, get_addr_fn, recv_tw_fn, sg);
}

// ---------------------------------------------------------------------------
// The fused combine kernel.
// ---------------------------------------------------------------------------
template <int kNumRDMARanks, typename dtype_t>
void launch_fused_combine(void* combined_x,
                          float* combined_topk_weights,
                          const void* x,
                          const float* topk_weights,
                          const void* bias_0,
                          const void* bias_1,
                          const int* combined_rdma_head,
                          const int* combined_pcie_head,
                          const SourceMeta* src_meta,
                          const int* rdma_channel_prefix_matrix,
                          const int* rdma_rank_prefix_sum,
                          const int* gbl_channel_prefix_matrix,
                          const int* gbl_rank_prefix_sum,
                          int num_tokens,
                          int num_combined_tokens,
                          int hidden,
                          int num_topk,
                          void* rdma_buffer_ptr,
                          int num_max_rdma_chunked_send_tokens,
                          int num_max_rdma_chunked_recv_tokens,
                          void** buffer_ptrs,
                          int num_max_pcie_chunked_send_tokens,
                          int num_max_pcie_chunked_recv_tokens,
                          int rank,
                          int num_ranks,
                          int num_pcie_ranks,
                          int num_channels,
                          sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    using Shape = FusedCombineShape<kNumRDMARanks>;
    static_assert(Shape::kRDMAReceivers > 0, "not enough forwarder warps");

    const int hidden_int4 = hidden / EpDtypeTraits<dtype_t>::kElemsPerInt4;
    const int hidden_bytes = hidden_int4 * static_cast<int>(sizeof(int4_t));
    const int num_bytes_per_token = fused_combine_num_bytes_per_token(hidden_int4, num_topk);
    const int num_max_pcie_chunked_recv_tokens_per_rdma = num_max_pcie_chunked_recv_tokens / kNumRDMARanks;
    // Extra PCIE-sender warps per destination, each owning a disjoint subset of the
    // RDMA lanes. Bounded by the RDMA-rank count and the sender warp slots.
    int snd_split = NUM_MAX_PCIE_PEERS / num_pcie_ranks;
    if (snd_split > kNumRDMARanks) snd_split = kNumRDMARanks;
    if (snd_split < 1) snd_split = 1;
    if (const char* e = std::getenv("DEEP_EP_COMBINE_SND_SPLIT")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= snd_split) snd_split = v;
    }
    // Token-range split: sub-warp t of a (dst_pcie_rank, rdma_lane) queue handles the
    // chunks c with c % tok_split == t at their fixed slots (position % cap), publishes its
    // next-chunk position in SLM, and only sub-warp 0 writes ch_tail with the min over
    // sub-warps so the tail only ever exposes the contiguous completed prefix.
    int tok_split_max = NUM_MAX_PCIE_PEERS / (num_pcie_ranks * snd_split);
    if (tok_split_max < 1) tok_split_max = 1;
    // Set DEEP_EP_COMBINE_TOK_SPLIT=1 to disable.
    int tok_split = tok_split_max;
    if (const char* e = std::getenv("DEEP_EP_COMBINE_TOK_SPLIT")) {
        const int v = std::atoi(e);
        if (v >= 1) tok_split = (v < tok_split_max) ? v : tok_split_max;
    }
    {
        static int logged = 0;
        if (!logged) {
            logged = 1;
            std::fprintf(stderr, "[DeepEP] combine PCIE sender: snd_split=%d tok_split=%d (max %d) live warps/ch=%d\n",
                         snd_split, tok_split, tok_split_max, num_pcie_ranks * snd_split * tok_split);
            std::fflush(stderr);
        }
    }
    const unsigned qps_per_pe = fused_qps_per_pe();
    const int num_eus = num_channels * 2;

    // ---- PCIE buffer offsets (all cross-rank ops are pushes) ----
    const size_t pcie_x_region = static_cast<size_t>(num_max_pcie_chunked_recv_tokens) * num_bytes_per_token *
                                num_pcie_ranks * num_channels;
    const size_t pcie_hd_region = static_cast<size_t>(kNumRDMARanks) * sizeof(int) * num_pcie_ranks * num_channels;
    const size_t pcie_head_off = pcie_x_region;
    const size_t pcie_tail_off = pcie_x_region + pcie_hd_region;

    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> smem_fwd_pcie_head(
            sycl::range<1>{static_cast<size_t>(Shape::kForwarders) * NUM_MAX_PCIE_PEERS}, cgh);
        sycl::local_accessor<int, 1> smem_fwd_retired(sycl::range<1>{static_cast<size_t>(Shape::kForwarders)}, cgh);
        sycl::local_accessor<int, 1> smem_rcv_rdma_head(
            sycl::range<1>{static_cast<size_t>(Shape::kRDMAReceivers) * kNumRDMARanks}, cgh);
        sycl::local_accessor<int, 1> smem_rcv_retired(sycl::range<1>{static_cast<size_t>(Shape::kRDMAReceivers)}, cgh);
        // Per (dst_pcie_rank, tok_sub, rdma_lane) "start of my next unprocessed chunk".
        sycl::local_accessor<int, 1> smem_snd_progress(
            sycl::range<1>{static_cast<size_t>(NUM_MAX_PCIE_PEERS) * kNumRDMARanks}, cgh);

        cgh.parallel_for<FusedCombineKernel<kNumRDMARanks, dtype_t>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_eus) * ((Shape::kForwarders + 1) * 32)),
                              sycl::range<1>((Shape::kForwarders + 1) * 32)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = item.get_sub_group();
                const int sm_id = static_cast<int>(item.get_group(0));
                const int phys_warp_id = static_cast<int>(sg.get_group_linear_id());
                const int lane_id = static_cast<int>(sg.get_local_linear_id());
                const int channel_id = sm_id / 2;
                const bool is_forwarder_sm = (sm_id % 2 == 1);
                const int rdma_rank = rank / num_pcie_ranks;
                const int pcie_rank = rank % num_pcie_ranks;

                // Named-barrier handles must stay plain SSA locals materialized before any
                // control flow and used through literal if/else branches.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                auto* nb_fwd = ::named_barrier_init(Shape::kForwarders + 1);        // forwarder SM + coord
                auto* nb_rcv = ::named_barrier_init(Shape::kRDMAReceivers + 1);     // receiver SM + coord
                auto* nb_d0 = ::named_barrier_init(Shape::kWarpsPerForwarder);      // dst_rdma_rank 0
                auto* nb_d1 = ::named_barrier_init(Shape::kWarpsPerForwarder);      // dst_rdma_rank 1
                auto* nb_d2 = ::named_barrier_init(Shape::kWarpsPerForwarder);      // dst_rdma_rank 2
                auto* nb_d3 = ::named_barrier_init(Shape::kWarpsPerForwarder);      // dst_rdma_rank 3
                // At most 8 named barriers may exist in this kernel, so kNumRDMARanks <= 4 is
                // supported and the handles above dst_rdma_rank 3 are aliased (unreachable).
                auto* nb_d4 = nb_d0;
                auto* nb_d5 = nb_d0;
                auto* nb_d6 = nb_d0;
                auto* nb_d7 = nb_d0;
#endif

                // Zero the PCIE-sender progress board. This is the only unconditional
                // whole-work-group barrier and must stay before any role divergence.
                {
                    const int lid = static_cast<int>(item.get_local_linear_id());
                    if (lid < NUM_MAX_PCIE_PEERS * kNumRDMARanks) smem_snd_progress[lid] = 0;
                    item.barrier(sycl::access::fence_space::local_space);
                }

                // ---- Warp roles ----
                enum Role { kPCIESender, kPCIEAndRDMAForwarder, kRDMAReceiver, kCoordinator };
                Role warp_role;
                int warp_id;
                if (!is_forwarder_sm) {
                    if (phys_warp_id < NUM_MAX_PCIE_PEERS) {
                        warp_role = kPCIESender;
                        warp_id = (phys_warp_id + channel_id) % NUM_MAX_PCIE_PEERS;
                    } else if (phys_warp_id < Shape::kForwarders) {
                        warp_role = kRDMAReceiver;
                        warp_id = phys_warp_id - NUM_MAX_PCIE_PEERS;
                    } else {
                        warp_role = kCoordinator;
                        warp_id = 0;
                    }
                } else {
                    if (phys_warp_id < Shape::kForwarders) {
                        warp_role = kPCIEAndRDMAForwarder;
                        warp_id = (phys_warp_id + channel_id) % Shape::kForwarders;
                    } else {
                        warp_role = kCoordinator;
                        warp_id = 0;
                    }
                }

                // ---- RDMA symmetric layout ----
                void* rdma_cursor = rdma_buffer_ptr;
                FusedSymBuffer<uint8_t> rdma_channel_data(
                    rdma_cursor, num_max_rdma_chunked_recv_tokens * num_bytes_per_token, kNumRDMARanks, channel_id,
                    num_channels);
                FusedSymBuffer<uint64_t, false> rdma_channel_head(rdma_cursor, 1, kNumRDMARanks, channel_id, num_channels);
                FusedSymBuffer<uint64_t, false> rdma_channel_tail(rdma_cursor, 1, kNumRDMARanks, channel_id, num_channels);

                auto pcie_x = [=](void* base, int peer_slot) {
                    return static_cast<uint8_t*>(base) +
                           static_cast<size_t>(num_max_pcie_chunked_recv_tokens) * num_bytes_per_token *
                               (static_cast<size_t>(num_pcie_ranks) * channel_id + peer_slot);
                };
                auto pcie_head = [=](void* base, int peer_slot) {
                    return reinterpret_cast<int*>(static_cast<uint8_t*>(base) + pcie_head_off) +
                           static_cast<size_t>(kNumRDMARanks) * (static_cast<size_t>(num_pcie_ranks) * channel_id + peer_slot);
                };
                auto pcie_tail = [=](void* base, int peer_slot) {
                    return reinterpret_cast<int*>(static_cast<uint8_t*>(base) + pcie_tail_off) +
                           static_cast<size_t>(kNumRDMARanks) * (static_cast<size_t>(num_pcie_ranks) * channel_id + peer_slot);
                };

                // =====================================================================
                if (warp_role == kPCIESender) {
                    // Each destination is served by snd_split sub-warps, each owning a disjoint
                    // subset of the RDMA lanes (lane i <=> RDMA rank i). Every queue resource is
                    // per-RDMA-lane, so the split needs no extra synchronisation.
                    const int dst_pcie_rank = warp_id % num_pcie_ranks;
                    const int snd_w = warp_id / num_pcie_ranks;
                    const int snd_sub = snd_w % snd_split;   // which RDMA-lane subset
                    const int tok_sub = snd_w / snd_split;   // which chunk subset
                    if (warp_id >= num_pcie_ranks * snd_split * tok_split) return;
                    const int prog_base = (dst_pcie_rank * tok_split + tok_sub) * kNumRDMARanks;

                    void* dst_buffer_ptr = buffer_ptrs[dst_pcie_rank];
                    void* local_buffer_ptr = buffer_ptrs[pcie_rank];
                    uint8_t* ch_x = pcie_x(dst_buffer_ptr, pcie_rank);     // push into peer
                    int* ch_head = pcie_head(local_buffer_ptr, dst_pcie_rank);  // read locally
                    int* ch_tail = pcie_tail(dst_buffer_ptr, pcie_rank);   // push into peer

                    int token_start_idx = 0, token_end_idx = 0;
                    const bool lane_owned = (lane_id < kNumRDMARanks) && ((lane_id % snd_split) == snd_sub);
                    if (lane_owned) {
                        const int prefix_idx = (lane_id * num_pcie_ranks + dst_pcie_rank) * num_channels + channel_id;
                        // Clamp to the exact received-token count: `num_tokens` may include pad
                        // rows from a padded dispatch, and sending those would push tokens the
                        // receiver never expects.
                        const int total_recv_tokens =
                            (gbl_rank_prefix_sum != nullptr) ? gbl_rank_prefix_sum[num_ranks - 1] : num_tokens;
                        token_start_idx = sycl::min(gbl_channel_prefix_matrix[prefix_idx], total_recv_tokens);
                        token_end_idx = (prefix_idx == num_channels * num_ranks - 1)
                                            ? total_recv_tokens
                                            : sycl::min(gbl_channel_prefix_matrix[prefix_idx + 1], total_recv_tokens);
                    }
                    // Token base of this lane's queue and the sub-warp's chunk offset.
                    const int token_base = token_start_idx;
                    const int lane_num_tokens = token_end_idx - token_start_idx;
                    token_start_idx += tok_sub * num_max_pcie_chunked_send_tokens;
                    sycl::group_barrier(sg);

                    int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
                    // This lane's queue position (token_start_idx - token_base); with
                    // tok_split > 1 it jumps by tok_split chunks at a time.
                    cached_channel_tail_idx = token_start_idx - token_base;
                    int last_published_tail = 0;
                    int current_rdma_idx = channel_id % kNumRDMARanks;
                    if (tok_split > 1 && lane_owned)
                        slm_store(smem_snd_progress, prog_base + lane_id,
                                  sycl::min(cached_channel_tail_idx, lane_num_tokens));
                    while (true) {
                        if (sycl::all_of_group(sg, token_start_idx >= token_end_idx)) break;

                        // Wait for a ready RDMA lane.
                        bool is_lane_ready = false;
                        uint64_t spins = 0;
                        while (true) {
                            const int num_used_slots = cached_channel_tail_idx - cached_channel_head_idx;
                            is_lane_ready = lane_owned && token_start_idx < token_end_idx &&
                                            num_max_pcie_chunked_recv_tokens_per_rdma - num_used_slots >=
                                                num_max_pcie_chunked_send_tokens;
                            if (sycl::any_of_group(sg, is_lane_ready)) break;
                            if (lane_owned && token_start_idx < token_end_idx)
                                cached_channel_head_idx = poll_load(ch_head + lane_id);
                            if (++spins > kFusedSpinCap) break;
                        }

                        for (int i = 0; i < kNumRDMARanks; ++i) {
                            current_rdma_idx = (current_rdma_idx + 1) % kNumRDMARanks;
                            if ((current_rdma_idx % snd_split) != snd_sub) continue;
                            const int skip = sycl::select_from_group(
                                sg, ((token_start_idx >= token_end_idx) || (!is_lane_ready)) ? 1 : 0, current_rdma_idx);
                            if (skip) continue;

                            int64_t token_idx = sycl::select_from_group(sg, token_start_idx, current_rdma_idx);
                            const int num_tokens_in_chunk = sycl::select_from_group(
                                sg, sycl::min(num_max_pcie_chunked_send_tokens, token_end_idx - token_start_idx),
                                current_rdma_idx);

                            for (int chunk_idx = 0; chunk_idx < num_tokens_in_chunk; ++chunk_idx, ++token_idx) {
                                int dst_slot_idx = 0;
                                if (lane_id == current_rdma_idx) {
                                    dst_slot_idx = (cached_channel_tail_idx++) % num_max_pcie_chunked_recv_tokens_per_rdma;
                                    dst_slot_idx = current_rdma_idx * num_max_pcie_chunked_recv_tokens_per_rdma + dst_slot_idx;
                                }
                                dst_slot_idx = sycl::select_from_group(sg, dst_slot_idx, current_rdma_idx);

                                uint8_t* dst = ch_x + static_cast<size_t>(dst_slot_idx) * num_bytes_per_token;
                                const auto* src = static_cast<const int4_t*>(x) + token_idx * hidden_int4;
                                // Lane-strided cached write-back push into the peer's IPC buffer,
                                // unrolled x2; visibility comes from the release fence +
                                // lsc_fence_sysrel() preceding the ch_tail publish below.
                                UNROLLED_GROUP_COPY(2, lane_id, 32, hidden_int4,
                                                    reinterpret_cast<int4_t*>(dst), src,
                                                    ld_nc_global_v, st_na_global_v);
                                if (lane_id == num_topk)
                                    *reinterpret_cast<SourceMeta*>(dst + hidden_bytes) = src_meta[token_idx];
                                if (lane_id < num_topk)
                                    uc_store(reinterpret_cast<float*>(dst + hidden_bytes + sizeof(SourceMeta)) + lane_id,
                                             topk_weights[token_idx * num_topk + lane_id]);
                                sycl::group_barrier(sg);
                            }
                            if (lane_id == current_rdma_idx) {
                                // Skip the chunks owned by the other token sub-warps; the slot
                                // mapping (position % capacity) is unchanged.
                                token_start_idx = static_cast<int>(token_idx) +
                                                  (tok_split - 1) * num_max_pcie_chunked_send_tokens;
                                cached_channel_tail_idx = token_start_idx - token_base;
                            }
                        }

                        // Move the queue tail (release).
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                        lsc_fence_sysrel();
                        if (tok_split == 1) {
                            if (is_lane_ready) uc_store(ch_tail + lane_id, cached_channel_tail_idx);
                        } else {
                            // Publish this sub-warp's next-chunk start, then (sub-warp 0 only)
                            // expose the contiguous completed prefix = min over token sub-warps.
                            if (lane_owned)
                                slm_store(smem_snd_progress, prog_base + lane_id,
                                          sycl::min(cached_channel_tail_idx, lane_num_tokens));
                            if (tok_sub == 0 && lane_owned) {
                                int m = lane_num_tokens;
                                for (int t = 0; t < tok_split; ++t)
                                    m = sycl::min(m, slm_load(smem_snd_progress,
                                                              (dst_pcie_rank * tok_split + t) * kNumRDMARanks + lane_id));
                                if (m > last_published_tail) {
                                    last_published_tail = m;
                                    uc_store(ch_tail + lane_id, m);
                                }
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                    if (tok_split > 1) {
                        // Final publish: the loop exits past the end, reporting all chunks retired.
                        if (lane_owned)
                            slm_store(smem_snd_progress, prog_base + lane_id,
                                      sycl::min(cached_channel_tail_idx, lane_num_tokens));
                    }
                    if (tok_split > 1 && tok_sub == 0) {
                        // The only tail publisher, so it keeps draining the progress board until
                        // every token sub-warp of this (dst, lane) queue has retired.
                        uint64_t spins = 0;
                        while (true) {
                            bool done = true;
                            if (lane_owned) {
                                int m = lane_num_tokens;
                                for (int t = 0; t < tok_split; ++t)
                                    m = sycl::min(m, slm_load(smem_snd_progress,
                                                              (dst_pcie_rank * tok_split + t) * kNumRDMARanks + lane_id));
                                if (m > last_published_tail) {
                                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                    lsc_fence_sysrel();
                                    last_published_tail = m;
                                    uc_store(ch_tail + lane_id, m);
                                }
                                done = (last_published_tail >= lane_num_tokens);
                            }
                            if (sycl::all_of_group(sg, done)) break;
                            if (++spins > kFusedSpinCap) break;
                        }
                    }
                    return;
                }

                // =====================================================================
                if (warp_role == kPCIEAndRDMAForwarder) {
                    const int dst_rdma_rank = warp_id / Shape::kWarpsPerForwarder;
                    const int sub_warp_id = warp_id % Shape::kWarpsPerForwarder;
                    uint8_t* send_buffer = (dst_rdma_rank == rdma_rank) ? rdma_channel_data.recv_buffer(dst_rdma_rank)
                                                                        : rdma_channel_data.send_buffer(dst_rdma_rank);

                    void* local_buffer_ptr = buffer_ptrs[pcie_rank];
                    // pcie_channel_x/tail are local reads, advanced by dst_rdma_rank.
                    const size_t rdma_x_shift =
                        static_cast<size_t>(dst_rdma_rank) * num_max_pcie_chunked_recv_tokens_per_rdma * num_bytes_per_token;

                    // Clean SLM and sync.
                    if (lane_id < NUM_MAX_PCIE_PEERS) smem_fwd_pcie_head[warp_id * NUM_MAX_PCIE_PEERS + lane_id] = 0;
                    if (lane_id == 0) smem_fwd_retired[warp_id] = 0;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                    ::work_group_named_barrier(nb_fwd, 0x3);
#else
                    item.barrier(sycl::access::fence_space::global_and_local);
#endif

                    int cached_pcie_channel_tail_idx = 0;
                    int num_tokens_to_combine = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id];
                    int num_tokens_prefix =
                        channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1];
                    num_tokens_to_combine -= num_tokens_prefix;
                    num_tokens_prefix += (dst_rdma_rank == 0) ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
                    const int* my_combined_pcie_head =
                        combined_pcie_head + static_cast<int64_t>(num_tokens_prefix) * NUM_MAX_PCIE_PEERS;

                    for (int token_start_idx = 0; token_start_idx < num_tokens_to_combine;
                         token_start_idx += num_max_rdma_chunked_send_tokens) {
                        const int token_end_idx =
                            sycl::min(token_start_idx + num_max_rdma_chunked_send_tokens, num_tokens_to_combine);
                        const int num_chunked_tokens = token_end_idx - token_start_idx;

                        // Wait for RDMA queue space.
                        if (sub_warp_id == 0 && lane_id == 0) {
                            uint64_t spins = 0;
                            while (true) {
                                const int num_used_slots =
                                    token_start_idx - static_cast<int>(poll_load(rdma_channel_head.buffer(dst_rdma_rank)));
                                if (num_max_rdma_chunked_recv_tokens - num_used_slots >= num_chunked_tokens) break;
                                if (++spins > kFusedSpinCap) break;
                            }
                        }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                        if (Shape::kWarpsPerForwarder == 1) {
                            sycl::group_barrier(sg);
                        } else if (dst_rdma_rank == 0) {
                            ::work_group_named_barrier(nb_d0, 0x3);
                        } else if (dst_rdma_rank == 1) {
                            ::work_group_named_barrier(nb_d1, 0x3);
                        } else if (dst_rdma_rank == 2) {
                            ::work_group_named_barrier(nb_d2, 0x3);
                        } else if (dst_rdma_rank == 3) {
                            ::work_group_named_barrier(nb_d3, 0x3);
                        } else if (dst_rdma_rank == 4) {
                            ::work_group_named_barrier(nb_d4, 0x3);
                        } else if (dst_rdma_rank == 5) {
                            ::work_group_named_barrier(nb_d5, 0x3);
                        } else if (dst_rdma_rank == 6) {
                            ::work_group_named_barrier(nb_d6, 0x3);
                        } else {
                            ::work_group_named_barrier(nb_d7, 0x3);
                        }
#else
                        sycl::group_barrier(sg);
#endif

                        // Combine and write into the RDMA send buffer.
                        for (int token_idx = token_start_idx + sub_warp_id; token_idx < token_end_idx;
                             token_idx += Shape::kWarpsPerForwarder) {
                            int expected_head = -1;
                            if (lane_id < num_pcie_ranks) {
                                expected_head =
                                    my_combined_pcie_head[static_cast<int64_t>(token_idx) * NUM_MAX_PCIE_PEERS + lane_id];
                                slm_store(smem_fwd_pcie_head, warp_id * NUM_MAX_PCIE_PEERS + lane_id,
                                          expected_head < 0 ? (-expected_head - 1) : expected_head);
                            }

                            uint64_t spins = 0;
                            while (cached_pcie_channel_tail_idx <= expected_head) {
                                cached_pcie_channel_tail_idx = poll_load(pcie_tail(local_buffer_ptr, lane_id) + dst_rdma_rank);
                                if (++spins > kFusedSpinCap) break;
                            }
                            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                            lsc_fence_sysacq();

                            const int rdma_slot_idx = token_idx % num_max_rdma_chunked_recv_tokens;
                            uint8_t* shifted = send_buffer + static_cast<size_t>(rdma_slot_idx) * num_bytes_per_token;
                            auto get_addr_fn = [&](int src_pcie_rank, int slot_idx, int hidden_int4_idx) -> const int4_t* {
                                return reinterpret_cast<const int4_t*>(
                                           pcie_x(local_buffer_ptr, src_pcie_rank) + rdma_x_shift +
                                           static_cast<size_t>(slot_idx) * num_bytes_per_token) +
                                       hidden_int4_idx;
                            };
                            auto recv_tw_fn = [&](int src_pcie_rank, int slot_idx, int k) -> float {
                                return uc_load(reinterpret_cast<const float*>(
                                                   pcie_x(local_buffer_ptr, src_pcie_rank) + rdma_x_shift +
                                                   static_cast<size_t>(slot_idx) * num_bytes_per_token + hidden_bytes +
                                                   sizeof(SourceMeta)) +
                                               k);
                            };
                            fused_combine_token<dtype_t, NUM_MAX_PCIE_PEERS, false, NUM_MAX_PCIE_PEERS>(
                                expected_head >= 0, expected_head, lane_id, hidden_int4, num_topk,
                                reinterpret_cast<int4_t*>(shifted),
                                reinterpret_cast<float*>(shifted + hidden_bytes + sizeof(SourceMeta)), nullptr, nullptr,
                                num_max_pcie_chunked_recv_tokens_per_rdma, get_addr_fn, recv_tw_fn, sg);

                            if (lane_id < num_pcie_ranks)
                                slm_store(smem_fwd_pcie_head, warp_id * NUM_MAX_PCIE_PEERS + lane_id,
                                          expected_head < 0 ? (-expected_head - 1) : (expected_head + 1));
                        }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                        if (Shape::kWarpsPerForwarder == 1) {
                            sycl::group_barrier(sg);
                        } else if (dst_rdma_rank == 0) {
                            ::work_group_named_barrier(nb_d0, 0x3);
                        } else if (dst_rdma_rank == 1) {
                            ::work_group_named_barrier(nb_d1, 0x3);
                        } else if (dst_rdma_rank == 2) {
                            ::work_group_named_barrier(nb_d2, 0x3);
                        } else if (dst_rdma_rank == 3) {
                            ::work_group_named_barrier(nb_d3, 0x3);
                        } else if (dst_rdma_rank == 4) {
                            ::work_group_named_barrier(nb_d4, 0x3);
                        } else if (dst_rdma_rank == 5) {
                            ::work_group_named_barrier(nb_d5, 0x3);
                        } else if (dst_rdma_rank == 6) {
                            ::work_group_named_barrier(nb_d6, 0x3);
                        } else {
                            ::work_group_named_barrier(nb_d7, 0x3);
                        }
#else
                        sycl::group_barrier(sg);
#endif

                        // Issue the RDMA send, then the tail AMO on the same QP so RC ordering
                        // puts the flag behind the payload.
                        if (sub_warp_id == Shape::kWarpsPerForwarder - 1) {
                            const unsigned qp = static_cast<unsigned>(channel_id) % qps_per_pe;
                            const int dst_pe = dst_rdma_rank * num_pcie_ranks + pcie_rank;
                            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                            lsc_fence_sysrel();
                            if (dst_rdma_rank != rdma_rank) {
                                const int rdma_slot_idx = token_start_idx % num_max_rdma_chunked_recv_tokens;
                                const size_t num_bytes_per_msg =
                                    static_cast<size_t>(num_chunked_tokens) * num_bytes_per_token;
                                uint8_t* dst_ptr = rdma_channel_data.recv_buffer(rdma_rank) +
                                                   static_cast<size_t>(rdma_slot_idx) * num_bytes_per_token;
                                uint8_t* src_ptr = rdma_channel_data.send_buffer(dst_rdma_rank) +
                                                   static_cast<size_t>(rdma_slot_idx) * num_bytes_per_token;
                                ishmemx_putmem_nbi_subgroup(dst_ptr, src_ptr, num_bytes_per_msg, dst_pe, qp, true, sg, true);
                                sycl::group_barrier(sg);
                                if (lane_id == 0) {
                                    ishmemx_fence_qp(dst_pe, qp);
                                    ishmemx_long_atomic_add_qp(
                                        reinterpret_cast<long*>(rdma_channel_tail.buffer(rdma_rank)),
                                        static_cast<long>(num_chunked_tokens), dst_pe, qp);
                                }
                            } else {
                                sycl::group_barrier(sg);
                                if (lane_id == 0) {
                                    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                                     sycl::access::address_space::global_space>
                                        t(*rdma_channel_tail.buffer(rdma_rank));
                                    t.fetch_add(static_cast<uint64_t>(num_chunked_tokens));
                                }
                            }
                            sycl::group_barrier(sg);
                        }
                    }

                    sycl::group_barrier(sg);
                    if (lane_id == 0) {
                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>
                            r(smem_fwd_retired[warp_id]);
                        r.store(1);
                    }
                    return;
                }

                // =====================================================================
                if (warp_role == kRDMAReceiver) {
                    if (lane_id < kNumRDMARanks) smem_rcv_rdma_head[warp_id * kNumRDMARanks + lane_id] = 0;
                    if (lane_id == 0) smem_rcv_retired[warp_id] = 0;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                    ::work_group_named_barrier(nb_rcv, 0x3);
#else
                    item.barrier(sycl::access::fence_space::global_and_local);
#endif

                    int token_start_idx = 0, token_end_idx = 0;
                    get_channel_task_range(num_combined_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

                    int cached_channel_tail_idx = 0;
                    for (int64_t token_idx = token_start_idx + warp_id; token_idx < token_end_idx;
                         token_idx += Shape::kRDMAReceivers) {
                        int expected_head = -1;
                        if (lane_id < kNumRDMARanks) {
                            expected_head = combined_rdma_head[token_idx * kNumRDMARanks + lane_id];
                            slm_store(smem_rcv_rdma_head, warp_id * kNumRDMARanks + lane_id,
                                      expected_head < 0 ? (-expected_head - 1) : expected_head);
                        }

                        uint64_t spins = 0;
                        while (cached_channel_tail_idx <= expected_head) {
                            cached_channel_tail_idx = static_cast<int>(poll_load(rdma_channel_tail.buffer(lane_id)));
                            if (++spins > kFusedSpinCap) break;
                        }
                        sycl::group_barrier(sg);
                        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                        lsc_fence_sysacq();

                        auto get_addr_fn = [&](int src_rdma_rank, int slot_idx, int hidden_int4_idx) -> const int4_t* {
                            return reinterpret_cast<const int4_t*>(rdma_channel_data.recv_buffer(src_rdma_rank) +
                                                                   static_cast<size_t>(slot_idx) * num_bytes_per_token) +
                                   hidden_int4_idx;
                        };
                        auto recv_tw_fn = [&](int src_rdma_rank, int slot_idx, int k) -> float {
                            return uc_load(reinterpret_cast<const float*>(
                                               rdma_channel_data.recv_buffer(src_rdma_rank) +
                                               static_cast<size_t>(slot_idx) * num_bytes_per_token + hidden_bytes +
                                               sizeof(SourceMeta)) +
                                           k);
                        };
                        fused_combine_token<dtype_t, kNumRDMARanks, true, kNumRDMARanks>(
                            expected_head >= 0, expected_head, lane_id, hidden_int4, num_topk,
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

                // =====================================================================
                // Coordinator
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                if (is_forwarder_sm) {
                    ::work_group_named_barrier(nb_fwd, 0x3);
                } else {
                    ::work_group_named_barrier(nb_rcv, 0x3);
                }
#else
                item.barrier(sycl::access::fence_space::global_and_local);
#endif
                {
                    const int num_warps_per_rdma_rank = Shape::kForwarders / kNumRDMARanks;
                    int last_rdma_head = 0;
                    int last_pcie_head[kNumRDMARanks] = {0};
                    const int dst_rdma_rank = lane_id < kNumRDMARanks ? lane_id : 0;
                    const int dst_pcie_rank = lane_id < num_pcie_ranks ? lane_id : 0;
                    uint64_t spins = 0;
                    while (true) {
                        if (!is_forwarder_sm) {
                            bool all_done = true;
                            for (int i = 0; i < Shape::kRDMAReceivers; ++i) {
                                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    r(smem_rcv_retired[i]);
                                if (r.load() == 0) all_done = false;
                            }
                            if (all_done) break;
                        } else {
                            bool all_done = true;
                            for (int i = 0; i < Shape::kForwarders; ++i) {
                                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    r(smem_fwd_retired[i]);
                                if (r.load() == 0) all_done = false;
                            }
                            if (all_done) break;
                        }

                        if (!is_forwarder_sm) {
                            int min_head = kFusedIntMax;
                            for (int i = 0; i < Shape::kRDMAReceivers; ++i) {
                                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    r(smem_rcv_retired[i]);
                                if (r.load() == 0) {
                                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>
                                        h(smem_rcv_rdma_head[i * kNumRDMARanks + dst_rdma_rank]);
                                    min_head = sycl::min(min_head, h.load());
                                }
                            }
                            if (min_head != kFusedIntMax &&
                                min_head >= last_rdma_head + num_max_rdma_chunked_send_tokens && lane_id < kNumRDMARanks) {
                                const int dst_pe = dst_rdma_rank * num_pcie_ranks + pcie_rank;
                                const unsigned qp =
                                    static_cast<unsigned>(channel_id + num_channels) % qps_per_pe;
                                if (dst_rdma_rank != rdma_rank) {
                                    ishmemx_long_atomic_add_qp(reinterpret_cast<long*>(rdma_channel_head.buffer(rdma_rank)),
                                                              static_cast<long>(min_head - last_rdma_head), dst_pe, qp);
                                } else {
                                    sycl::atomic_ref<uint64_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                                     sycl::access::address_space::global_space>
                                        h(*rdma_channel_head.buffer(rdma_rank));
                                    h.fetch_add(static_cast<uint64_t>(min_head - last_rdma_head));
                                }
                                last_rdma_head = min_head;
                            }
                        } else {
                            for (int i = 0; i < kNumRDMARanks; ++i) {
                                int min_head = kFusedIntMax;
                                for (int j = 0; j < num_warps_per_rdma_rank; ++j) {
                                    const int w = i * num_warps_per_rdma_rank + j;
                                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>
                                        r(smem_fwd_retired[w]);
                                    if (r.load() == 0) {
                                        sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group,
                                                         sycl::access::address_space::local_space>
                                            h(smem_fwd_pcie_head[w * NUM_MAX_PCIE_PEERS + dst_pcie_rank]);
                                        min_head = sycl::min(min_head, h.load());
                                    }
                                }
                                if (min_head != kFusedIntMax && min_head > last_pcie_head[i] && lane_id < num_pcie_ranks) {
                                    last_pcie_head[i] = min_head;
                                    uc_store(pcie_head(buffer_ptrs[dst_pcie_rank], pcie_rank) + i, min_head);
                                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                                    lsc_fence_sysrel();
                                }
                            }
                        }
                        if (++spins > kFusedSpinCap) break;
                    }
                }
            });
    });
#endif
}
