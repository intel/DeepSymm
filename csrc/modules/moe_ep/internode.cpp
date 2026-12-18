#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>

#include "api.hpp"

#ifdef DEEP_EP_ENABLE_ISHMEM
#include <ishmem.h>
#include <ishmemx.h>
#endif

namespace deep_ep {
namespace internode {

size_t align_offset(size_t offset, size_t alignment) {
    return (offset + alignment - 1) / alignment * alignment;
}

// IPC / PCIE-P2P payload copy for the token forwarder, unstrided variant: each
// lane writes a contiguous run of int4_t (16B) elements through `st_na_global_v`.
// Both pointers must be 16B-aligned.
inline void coop_copy_int4_ipc(int4_t* dst, const int4_t* src, int n, int lane, int lanes) {
    const int min_per = n / lanes;
    const int carry = n % lanes;
    const int my_n = min_per + (lane < carry ? 1 : 0);
    const int my_off = lane * min_per + (lane < carry ? lane : carry);
    _Pragma("unroll 2") for (int k = 0; k < my_n; ++k) st_na_global_v(dst + my_off + k, ld_nc_global_v(src + my_off + k));
}

// ============================================================================
// Fused, warp-specialized PCIE + RDMA dispatch/combine -- the only internode
// NORMAL implementation. The kernels live in the .inc files included below.
//
// Topology: num_ranks = num_rdma_ranks * num_pcie_ranks, with
// rdma_rank = rank / num_pcie_ranks and pcie_rank = rank % num_pcie_ranks.
// A token bound for another node is packed into the source PCIE buffer, picked
// up by the source RDMA peer, sent to that peer's counterpart on the
// destination node and forwarded to the local PCIE peers, which read it from
// the forwarding buffer. Same-node tokens go through PCIE IPC directly.
// Requires num_pcie_bytes > 0 and num_rdma_ranks > 1, both asserted in
// Buffer::internode_dispatch / internode_combine.
//
// The transport is fully per-QP: the payload goes out via
// ishmemx_putmem_nbi_subgroup(..., qp_id, ...) and is released by
// ishmemx_fence_qp + ishmemx_long_atomic_add_qp on the same QP, so RC in-order
// delivery orders flag[c] behind chunk c. The global ishmem_quiet() is never
// used. Tail flags ride QP channel_id % qps_per_pe, head credits ride
// (channel_id + num_channels) % qps_per_pe, and both always use the blocking
// AMO.
// ============================================================================

// clang-format off
// Include order matters: `internode_combine_fused.inc` depends on declarations
// from `internode_dispatch_fused.inc`.
#include "internode_dispatch_fused.inc"
#include "internode_combine_fused.inc"
#include "internode_notify_fused.inc"
#include "internode_direct_fused.inc"
#include "internode_split.inc"
// clang-format on

// ============================================================================
// Direct (forwarder-free) path: launch-shape queries exported to deep_ep.cpp.
// ============================================================================

// True when this world size runs the forwarder-free (direct) internode path.
bool internode_direct_enabled(int num_ranks) {
    return direct_mode_enabled(num_ranks);
}

// True unless DEEP_EP_SPLIT=0: selects the split (co-residency-free) internode path.
bool internode_split_enabled() {
    return split_mode_enabled();
}

size_t internode_split_ctrl_bytes() {
    return kSplitCtrlBytes;
}

// Forget a freed buffer's epochs and scratch (the caller has drained its comm queue):
// a later buffer at the same address starts from zeroed counters.
void internode_split_release(void* rdma_buffer_ptr) {
    std::lock_guard<std::mutex> lock(split_states_mutex());
    auto it = split_states().find(rdma_buffer_ptr);
    if (it == split_states().end())
        return;
    if (it->second.scratch != nullptr)
        sycl::free(it->second.scratch, *it->second.ctx);
    if (it->second.err != nullptr)
        sycl::free(it->second.err, *it->second.ctx);
    split_states().erase(it);
}

size_t internode_split_rdma_bytes_required(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_pcie_ranks, int max_tokens) {
    return split_rdma_bytes_required(
        hidden_int4, scale_bytes, num_topk, num_ranks, num_pcie_ranks, max_tokens, direct_mode_enabled(num_ranks));
}

size_t internode_split_pcie_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int max_tokens) {
    return split_pcie_bytes_required(hidden_int4, scale_bytes, num_topk, num_ranks, max_tokens);
}

// End (bytes) of the regions notify_dispatch writes/zeroes in the RDMA and PCIe buffers.
std::pair<size_t, size_t> internode_notify_footprint(int hidden_int4,
                                                     int scale_bytes,
                                                     int num_topk,
                                                     int num_ranks,
                                                     int num_pcie_ranks,
                                                     int rdma_recv_cap,
                                                     int pcie_recv_cap,
                                                     int num_channels,
                                                     int num_experts) {
    const int R = num_ranks / num_pcie_ranks;
    const auto r = fused_get_rdma_clean_meta(hidden_int4, scale_bytes, num_topk, R, num_pcie_ranks, rdma_recv_cap, num_channels);
    const auto p = fused_get_pcie_clean_meta(hidden_int4, scale_bytes, num_topk, R, num_pcie_ranks, pcie_recv_cap, num_channels);
    // Count-exchange scratch (launch_fused_notify_dispatch): RDMA send+recv slots of
    // `P + E/R + 1` ints per node; PCIe reduced-expert | per-rank | per-expert ints.
    const size_t rdma_scratch = static_cast<size_t>(2) * R * (num_pcie_ranks + num_experts / R + 1);
    const size_t pcie_scratch = static_cast<size_t>(2) * (num_experts / R) + static_cast<size_t>(R) * num_pcie_ranks;
    return {std::max(static_cast<size_t>(r.first) + r.second, rdma_scratch) * sizeof(int),
            std::max(static_cast<size_t>(p.first) + p.second, pcie_scratch) * sizeof(int)};
}

// Every knob that must agree across ranks (a mismatch deadlocks the internode kernels).
std::string internode_path_signature(int num_ranks, sycl::queue& queue) {
    const bool split = split_mode_enabled();
    std::string s = "split=" + std::to_string(split) + " direct=" + std::to_string(direct_mode_enabled(num_ranks));
    if (split) {
        const auto g = split_grids(queue);
        const char* hb = std::getenv("DEEP_EP_SPLIT_HOST_BARRIER");
        s += " send_wgs=" + std::to_string(g.send) + " copy_wgs=" + std::to_string(g.copy) +
            " host_barrier=" + std::to_string(hb != nullptr && hb[0] == '1');
    }
    return s;
}

// Work-groups per channel: the larger of dispatch (2*nb) and combine (nb+1).
int internode_direct_wgs_per_channel(int num_ranks) {
    const int d = direct_dispatch_wgs_per_channel(num_ranks);
    const int c = direct_combine_wgs_per_channel(num_ranks);
    return d > c ? d : c;
}

// Symmetric RDMA bytes the direct rings consume for a given launch shape.
// `deep_ep.cpp` rejects an under-sized `num_rdma_bytes` with this.
size_t internode_direct_rdma_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int cap, int num_channels) {
    return direct_rdma_bytes_required(hidden_int4, scale_bytes, num_topk, num_ranks, cap, num_channels);
}

size_t internode_direct_combine_rdma_bytes_required(int hidden_int4, int num_topk, int num_ranks, int cap, int num_channels) {
    return direct_combine_rdma_bytes_required(hidden_int4, num_topk, num_ranks, cap, num_channels);
}

int internode_direct_max_token_fanout() {
    return split_mode_enabled() ? kSplitMaxFanout : DEEP_EP_DIRECT_LANE_BLOCK;
}

// Adaptive ring capacity that keeps the symmetric footprint bounded as the world
// size grows. Dispatch and combine size their rings independently.
int internode_direct_dispatch_cap(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes) {
    return direct_dispatch_cap(hidden_int4, scale_bytes, num_topk, num_ranks, num_channels, cap_cfg, chunk, budget_bytes);
}

int internode_direct_combine_cap(
    int hidden_int4, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes) {
    return direct_combine_cap(hidden_int4, num_topk, num_ranks, num_channels, cap_cfg, chunk, budget_bytes);
}

// ============================================================================
// Exported `notify_dispatch` (see internode_notify_fused.inc).
// ============================================================================
void notify_dispatch(const int* num_tokens_per_rank,
                     int* moe_recv_counter_mapped,
                     const int* num_tokens_per_rdma_rank,
                     int* moe_recv_rdma_counter_mapped,
                     const int* num_tokens_per_expert,
                     int* moe_recv_expert_counter_mapped,
                     int num_experts,
                     const bool* is_token_in_rank,
                     int num_tokens,
                     int num_worst_tokens,
                     int num_channels,
                     int hidden_int4,
                     int scale_bytes,
                     int num_topk,
                     int expert_alignment,
                     int* rdma_channel_prefix_matrix,
                     int* recv_rdma_rank_prefix_sum,
                     int* gbl_channel_prefix_matrix,
                     int* recv_gbl_rank_prefix_sum,
                     void* rdma_buffer_ptr,
                     int num_max_rdma_chunked_recv_tokens,
                     void** buffer_ptrs,
                     int num_max_pcie_chunked_recv_tokens,
                     int rank,
                     int num_ranks,
                     int num_pcie_ranks,
                     sycl::queue& queue) {
    const int num_rdma_ranks = num_ranks / num_pcie_ranks;
#define DEEP_EP_NOTIFY_CASE(R)                                            \
    case R:                                                               \
        launch_fused_notify_dispatch<R>(num_tokens_per_rank,              \
                                        moe_recv_counter_mapped,          \
                                        num_tokens_per_rdma_rank,         \
                                        moe_recv_rdma_counter_mapped,     \
                                        num_tokens_per_expert,            \
                                        moe_recv_expert_counter_mapped,   \
                                        num_experts,                      \
                                        is_token_in_rank,                 \
                                        num_tokens,                       \
                                        num_worst_tokens,                 \
                                        num_channels,                     \
                                        expert_alignment,                 \
                                        hidden_int4,                      \
                                        scale_bytes,                      \
                                        num_topk,                         \
                                        num_max_rdma_chunked_recv_tokens, \
                                        num_max_pcie_chunked_recv_tokens, \
                                        rdma_channel_prefix_matrix,       \
                                        recv_rdma_rank_prefix_sum,        \
                                        gbl_channel_prefix_matrix,        \
                                        recv_gbl_rank_prefix_sum,         \
                                        rdma_buffer_ptr,                  \
                                        buffer_ptrs,                      \
                                        rank,                             \
                                        num_ranks,                        \
                                        num_pcie_ranks,                   \
                                        queue);                           \
        break
    switch (num_rdma_ranks) {
        DEEP_EP_NOTIFY_CASE(2);
        DEEP_EP_NOTIFY_CASE(4);
        DEEP_EP_NOTIFY_CASE(8);
        default:
            TORCH_CHECK(false, "internode notify_dispatch supports 2/4/8 RDMA ranks, got ", num_rdma_ranks);
    }
#undef DEEP_EP_NOTIFY_CASE
}

// ============================================================================
// Dispatch PCIE + RDMA dispatch (forwarder and direct paths).
// ============================================================================
void dispatch_pcie_rdma(void* recv_x,
                        void* recv_x_scales,
                        topk_idx_t* recv_topk_idx,
                        float* recv_topk_weights,
                        void* recv_src_meta,
                        void* rdma_buffer_ptr,
                        const void* x,
                        const void* x_scales,
                        const topk_idx_t* topk_idx,
                        const float* topk_weights,
                        int* send_rdma_head,
                        int* send_pcie_head,
                        int* recv_rdma_channel_prefix_matrix,
                        int* recv_gbl_channel_prefix_matrix,
                        int* rdma_channel_prefix_matrix,
                        int* recv_rdma_rank_prefix_sum,
                        int* gbl_channel_prefix_matrix,
                        int* recv_gbl_rank_prefix_sum,
                        const bool* is_token_in_rank,
                        int num_tokens,
                        int hidden,
                        int element_size,
                        int num_topk,
                        int num_scales,
                        DispatchFormat format,
                        int num_channels,
                        int num_max_rdma_chunked_send_tokens,
                        int num_max_rdma_chunked_recv_tokens,
                        void** buffer_ptrs_gpu,
                        int** barrier_signal_ptrs_gpu,
                        int pcie_rank,
                        int num_pcie_ranks,
                        int rank,
                        int num_ranks,
                        int num_experts,
                        int num_max_pcie_chunked_send_tokens,
                        int num_max_pcie_chunked_recv_tokens,
                        sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    TORCH_CHECK(recv_x != nullptr && x != nullptr, "dispatch_pcie_rdma requires input and output tensors");
    TORCH_CHECK(rdma_buffer_ptr != nullptr, "dispatch_pcie_rdma requires a symmetric iSHMEM RDMA buffer");
    TORCH_CHECK(is_token_in_rank != nullptr, "dispatch_pcie_rdma requires is_token_in_rank");

    // The RDMA-only path (num_pcie_ranks == 1) is not supported.
    TORCH_CHECK(num_pcie_ranks > 1,
                "dispatch_pcie_rdma requires num_pcie_ranks > 1; the RDMA-only internode path "
                "(e.g. DEEP_EP_PCIE_RANKS=1) is no longer supported");

    TORCH_CHECK(buffer_ptrs_gpu != nullptr, "dispatch_pcie_rdma requires PCIE buffer pointers");
    TORCH_CHECK(barrier_signal_ptrs_gpu != nullptr, "dispatch_pcie_rdma requires barrier signal pointers");
    TORCH_CHECK(num_pcie_ranks > 1 && num_pcie_ranks <= NUM_MAX_PCIE_PEERS, "dispatch_pcie_rdma PCIE peer count out of range");
    TORCH_CHECK(num_ranks % num_pcie_ranks == 0, "dispatch_pcie_rdma requires num_ranks divisible by num_pcie_ranks");

    const int num_rdma_ranks = num_ranks / num_pcie_ranks;
    // The forwarder kernels index their PCIE plane by RDMA rank, so they are capped
    // at NUM_MAX_PCIE_PEERS; the direct kernels have no such cap.
    TORCH_CHECK(direct_mode_enabled(num_ranks) || num_rdma_ranks <= NUM_MAX_PCIE_PEERS,
                "dispatch_pcie_rdma currently supports up to ",
                NUM_MAX_PCIE_PEERS,
                " RDMA ranks");

    {
        const int hidden_int4 = static_cast<int>((static_cast<size_t>(hidden) * element_size) / sizeof(int4_t));
        TORCH_CHECK(static_cast<size_t>(hidden) * element_size % sizeof(int4_t) == 0,
                    "fused internode dispatch requires the token row to be 16B-aligned");
        const bool cached_mode = (send_rdma_head == nullptr);
        const int scale_bytes = dispatch_scale_bytes(num_scales, format);
        const bool mxfp8 = (format == DispatchFormat::kMXFP8);
        // In non-cached mode `notify_dispatch` already cleaned both control planes.
        // In cached mode the clean happens here, fenced by a cross-PE barrier on
        // both sides.
        if (direct_mode_enabled(num_ranks)) {
            // The direct control plane has its own layout and is always zeroed here.
            const auto dc =
                direct_dispatch_clean_meta(hidden_int4, scale_bytes, num_topk, num_ranks, num_max_rdma_chunked_recv_tokens, num_channels);
            queue.wait();
            ishmem_barrier_all();
            launch_direct_clean(rdma_buffer_ptr, dc.first, dc.second, queue);
            queue.wait();
            ishmem_barrier_all();
            // The scale element type picks the template instance (float: BF16/FP8, uint8_t: MXFP8).
            auto run_direct = [&](auto* recv_scales, const auto* send_scales) {
                launch_direct_dispatch(recv_x,
                                       recv_scales,
                                       recv_topk_idx,
                                       recv_topk_weights,
                                       static_cast<SourceMeta*>(recv_src_meta),
                                       x,
                                       send_scales,
                                       topk_idx,
                                       topk_weights,
                                       send_rdma_head,
                                       recv_gbl_channel_prefix_matrix,
                                       gbl_channel_prefix_matrix,
                                       recv_gbl_rank_prefix_sum,
                                       is_token_in_rank,
                                       num_tokens,
                                       hidden_int4,
                                       num_scales,
                                       num_topk,
                                       num_experts,
                                       rdma_buffer_ptr,
                                       num_max_rdma_chunked_send_tokens,
                                       num_max_rdma_chunked_recv_tokens,
                                       rank,
                                       num_ranks,
                                       num_pcie_ranks,
                                       num_channels,
                                       cached_mode,
                                       queue);
            };
            if (mxfp8)
                run_direct(static_cast<uint8_t*>(recv_x_scales), static_cast<const uint8_t*>(x_scales));
            else
                run_direct(static_cast<float*>(recv_x_scales), static_cast<const float*>(x_scales));
            queue.wait();
            return;
        }
#define DEEP_EP_FUSED_DISPATCH_CASE(R)                                                                                                  \
    case R:                                                                                                                             \
        if (cached_mode) {                                                                                                              \
            const auto rc = fused_get_rdma_clean_meta(                                                                                  \
                hidden_int4, scale_bytes, num_topk, R, num_pcie_ranks, num_max_rdma_chunked_recv_tokens, num_channels);                 \
            const auto nc = fused_get_pcie_clean_meta(                                                                                  \
                hidden_int4, scale_bytes, num_topk, R, num_pcie_ranks, num_max_pcie_chunked_recv_tokens, num_channels);                 \
            queue.wait();                                                                                                               \
            ishmem_barrier_all();                                                                                                       \
            launch_fused_clean_planes<R>(rdma_buffer_ptr, buffer_ptrs_gpu, pcie_rank, rc.first, rc.second, nc.first, nc.second, queue); \
            queue.wait();                                                                                                               \
            ishmem_barrier_all();                                                                                                       \
        }                                                                                                                               \
        launch_fused_dispatch<R>(recv_x,                                                                                                \
                                 recv_scales,                                                                                           \
                                 recv_topk_idx,                                                                                         \
                                 recv_topk_weights,                                                                                     \
                                 static_cast<SourceMeta*>(recv_src_meta),                                                               \
                                 x,                                                                                                     \
                                 send_scales,                                                                                           \
                                 topk_idx,                                                                                              \
                                 topk_weights,                                                                                          \
                                 send_rdma_head,                                                                                        \
                                 send_pcie_head,                                                                                        \
                                 recv_rdma_channel_prefix_matrix,                                                                       \
                                 recv_gbl_channel_prefix_matrix,                                                                        \
                                 rdma_channel_prefix_matrix,                                                                            \
                                 recv_rdma_rank_prefix_sum,                                                                             \
                                 gbl_channel_prefix_matrix,                                                                             \
                                 recv_gbl_rank_prefix_sum,                                                                              \
                                 is_token_in_rank,                                                                                      \
                                 num_tokens,                                                                                            \
                                 hidden_int4,                                                                                           \
                                 num_scales,                                                                                            \
                                 num_topk,                                                                                              \
                                 num_experts,                                                                                           \
                                 rdma_buffer_ptr,                                                                                       \
                                 num_max_rdma_chunked_send_tokens,                                                                      \
                                 num_max_rdma_chunked_recv_tokens,                                                                      \
                                 buffer_ptrs_gpu,                                                                                       \
                                 num_max_pcie_chunked_send_tokens,                                                                      \
                                 num_max_pcie_chunked_recv_tokens,                                                                      \
                                 rank,                                                                                                  \
                                 num_ranks,                                                                                             \
                                 num_pcie_ranks,                                                                                        \
                                 num_channels,                                                                                          \
                                 cached_mode,                                                                                           \
                                 queue);                                                                                                \
        break
        auto run_fused = [&](auto* recv_scales, const auto* send_scales) {
            switch (num_rdma_ranks) {
                DEEP_EP_FUSED_DISPATCH_CASE(2);
                DEEP_EP_FUSED_DISPATCH_CASE(4);
                DEEP_EP_FUSED_DISPATCH_CASE(8);
                default:
                    TORCH_CHECK(false, "fused internode dispatch supports 2/4/8 RDMA ranks, got ", num_rdma_ranks);
            }
        };
        if (mxfp8)
            run_fused(static_cast<uint8_t*>(recv_x_scales), static_cast<const uint8_t*>(x_scales));
        else
            run_fused(static_cast<float*>(recv_x_scales), static_cast<const float*>(x_scales));
#undef DEEP_EP_FUSED_DISPATCH_CASE
        queue.wait();
    }
#else
    TORCH_CHECK(false, "dispatch_pcie_rdma requires DEEP_EP_ENABLE_ISHMEM");
#endif
}

// ============================================================================
// Combined PCIE + RDMA combine (forwarder and direct paths).
// ============================================================================
template <typename dtype_t>
static void combine_pcie_rdma_impl(void* combined_x,
                                   float* combined_topk_weights,
                                   void* rdma_buffer_ptr,
                                   const void* x,
                                   const float* topk_weights,
                                   const void* bias_0,
                                   const void* bias_1,
                                   int* combined_rdma_head,
                                   int* combined_pcie_head,
                                   const void* src_meta,
                                   const int* rdma_channel_prefix_matrix,
                                   const int* rdma_rank_prefix_sum,
                                   const int* gbl_channel_prefix_matrix,
                                   const int* gbl_rank_prefix_sum,
                                   int num_tokens,
                                   int num_combined_tokens,
                                   int hidden,
                                   int num_topk,
                                   int num_max_rdma_chunked_send_tokens,
                                   int num_max_rdma_chunked_recv_tokens,
                                   void** buffer_ptrs_gpu,
                                   int** barrier_signal_ptrs_gpu,
                                   int pcie_rank,
                                   int num_pcie_ranks,
                                   int rank,
                                   int num_ranks,
                                   int num_channels_arg,
                                   int num_max_pcie_chunked_send_tokens,
                                   int num_max_pcie_chunked_recv_tokens,
                                   sycl::queue& queue) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    // The RDMA-only path (num_pcie_ranks == 1) is not supported.
    TORCH_CHECK(num_pcie_ranks > 1,
                "combine_pcie_rdma requires num_pcie_ranks > 1; the RDMA-only internode path "
                "(e.g. DEEP_EP_PCIE_RANKS=1) is no longer supported");

    TORCH_CHECK(buffer_ptrs_gpu != nullptr, "combine_pcie_rdma requires PCIE buffer pointers");
    TORCH_CHECK(barrier_signal_ptrs_gpu != nullptr, "combine_pcie_rdma requires barrier signal pointers");
    TORCH_CHECK(rdma_buffer_ptr != nullptr, "combine_pcie_rdma requires a symmetric iSHMEM RDMA buffer");
    TORCH_CHECK(num_pcie_ranks > 1 && num_pcie_ranks <= NUM_MAX_PCIE_PEERS, "combine_pcie_rdma PCIE peer count out of range");
    TORCH_CHECK(num_ranks % num_pcie_ranks == 0, "combine_pcie_rdma requires num_ranks divisible by num_pcie_ranks");

    const int num_rdma_ranks = num_ranks / num_pcie_ranks;
    // The forwarder kernels index their PCIE plane by RDMA rank, so they are capped
    // at NUM_MAX_PCIE_PEERS; the direct kernels have no such cap.
    TORCH_CHECK(direct_mode_enabled(num_ranks) || num_rdma_ranks <= NUM_MAX_PCIE_PEERS,
                "combine_pcie_rdma currently supports up to ",
                NUM_MAX_PCIE_PEERS,
                " RDMA ranks");

    {
        const int hidden_int4 = hidden / static_cast<int>(sizeof(int4_t) / sizeof(dtype_t));
        TORCH_CHECK(hidden % static_cast<int>(sizeof(int4_t) / sizeof(dtype_t)) == 0,
                    "fused internode combine requires the token row to be 16B-aligned");
        const int num_channels = num_channels_arg;
        const int nbpt = fused_combine_num_bytes_per_token(hidden_int4, num_topk);
        if (direct_mode_enabled(num_ranks)) {
            const auto cc = direct_combine_clean_meta(hidden_int4, num_topk, num_ranks, num_max_rdma_chunked_recv_tokens, num_channels);
            queue.wait();
            ishmem_barrier_all();
            launch_direct_clean(rdma_buffer_ptr, cc.first, cc.second, queue);
            launch_direct_cached_notify_heads(combined_rdma_head, num_combined_tokens, num_ranks, num_channels, queue);
            queue.wait();
            ishmem_barrier_all();
            launch_direct_combine<dtype_t>(combined_x,
                                           combined_topk_weights,
                                           x,
                                           topk_weights,
                                           bias_0,
                                           bias_1,
                                           combined_rdma_head,
                                           gbl_channel_prefix_matrix,
                                           gbl_rank_prefix_sum,
                                           num_tokens,
                                           num_combined_tokens,
                                           hidden,
                                           num_topk,
                                           rdma_buffer_ptr,
                                           num_max_rdma_chunked_send_tokens,
                                           num_max_rdma_chunked_recv_tokens,
                                           rank,
                                           num_ranks,
                                           num_pcie_ranks,
                                           num_channels,
                                           queue);
            queue.wait();
            return;
        }
#define DEEP_EP_FUSED_COMBINE_CASE(R)                                                                                                      \
    case R: {                                                                                                                              \
        const int rdma_clean_off =                                                                                                         \
            static_cast<int>(static_cast<int64_t>(nbpt) * num_max_rdma_chunked_recv_tokens * R * 2 * num_channels / sizeof(int));          \
        const int rdma_clean_n = (num_pcie_ranks * 2 + 4) * R * 2 * num_channels;                                                          \
        const int pcie_clean_off =                                                                                                         \
            static_cast<int>(static_cast<int64_t>(num_max_pcie_chunked_recv_tokens) * nbpt * num_pcie_ranks * num_channels / sizeof(int)); \
        const int pcie_clean_n = num_pcie_ranks * (2 * R + 2) * num_channels;                                                              \
        queue.wait();                                                                                                                      \
        ishmem_barrier_all();                                                                                                              \
        launch_fused_clean_planes<R>(                                                                                                      \
            rdma_buffer_ptr, buffer_ptrs_gpu, pcie_rank, rdma_clean_off, rdma_clean_n, pcie_clean_off, pcie_clean_n, queue);               \
        launch_fused_cached_notify_heads<R>(combined_rdma_head,                                                                            \
                                            combined_pcie_head,                                                                            \
                                            num_combined_tokens,                                                                           \
                                            num_channels,                                                                                  \
                                            rdma_channel_prefix_matrix,                                                                    \
                                            rdma_rank_prefix_sum,                                                                          \
                                            num_pcie_ranks,                                                                                \
                                            queue);                                                                                        \
        queue.wait();                                                                                                                      \
        ishmem_barrier_all();                                                                                                              \
        launch_fused_combine<R, dtype_t>(combined_x,                                                                                       \
                                         combined_topk_weights,                                                                            \
                                         x,                                                                                                \
                                         topk_weights,                                                                                     \
                                         bias_0,                                                                                           \
                                         bias_1,                                                                                           \
                                         combined_rdma_head,                                                                               \
                                         combined_pcie_head,                                                                               \
                                         static_cast<const SourceMeta*>(src_meta),                                                         \
                                         rdma_channel_prefix_matrix,                                                                       \
                                         rdma_rank_prefix_sum,                                                                             \
                                         gbl_channel_prefix_matrix,                                                                        \
                                         gbl_rank_prefix_sum,                                                                              \
                                         num_tokens,                                                                                       \
                                         num_combined_tokens,                                                                              \
                                         hidden,                                                                                           \
                                         num_topk,                                                                                         \
                                         rdma_buffer_ptr,                                                                                  \
                                         num_max_rdma_chunked_send_tokens,                                                                 \
                                         num_max_rdma_chunked_recv_tokens,                                                                 \
                                         buffer_ptrs_gpu,                                                                                  \
                                         num_max_pcie_chunked_send_tokens,                                                                 \
                                         num_max_pcie_chunked_recv_tokens,                                                                 \
                                         rank,                                                                                             \
                                         num_ranks,                                                                                        \
                                         num_pcie_ranks,                                                                                   \
                                         num_channels,                                                                                     \
                                         queue);                                                                                           \
        break;                                                                                                                             \
    }
        // The fused combine kernel declares 2 + kNumRDMARanks SPIR-V named barriers and
        // BMG allows at most 8, so kNumRDMARanks is capped at 4.
        TORCH_CHECK(num_rdma_ranks == 2 || num_rdma_ranks == 4,
                    "fused internode combine supports 2 or 4 RDMA ranks (BMG named-barrier limit), got ",
                    num_rdma_ranks);
        switch (num_rdma_ranks) {
            DEEP_EP_FUSED_COMBINE_CASE(2)
            DEEP_EP_FUSED_COMBINE_CASE(4)
            default:
                TORCH_CHECK(false, "fused internode combine supports 2/4 RDMA ranks, got ", num_rdma_ranks);
        }
#undef DEEP_EP_FUSED_COMBINE_CASE
        queue.wait();
    }
#else
    TORCH_CHECK(false, "combine_pcie_rdma requires DEEP_EP_ENABLE_ISHMEM");
#endif
}

void combine_pcie_rdma(DataType type,
                       void* combined_x,
                       float* combined_topk_weights,
                       void* rdma_buffer_ptr,
                       const void* x,
                       const float* topk_weights,
                       const void* bias_0,
                       const void* bias_1,
                       int* combined_rdma_head,
                       int* combined_pcie_head,
                       const void* src_meta,
                       const int* rdma_channel_prefix_matrix,
                       const int* rdma_rank_prefix_sum,
                       const int* gbl_channel_prefix_matrix,
                       const int* gbl_rank_prefix_sum,
                       int num_tokens,
                       int num_combined_tokens,
                       int hidden,
                       int num_topk,
                       int num_max_rdma_chunked_send_tokens,
                       int num_max_rdma_chunked_recv_tokens,
                       void** buffer_ptrs_gpu,
                       int** barrier_signal_ptrs_gpu,
                       int pcie_rank,
                       int num_pcie_ranks,
                       int rank,
                       int num_ranks,
                       int num_channels_arg,
                       int num_max_pcie_chunked_send_tokens,
                       int num_max_pcie_chunked_recv_tokens,
                       sycl::queue& queue) {
    ep_dispatch_combine_dtype(
        type,
        [&]<typename dtype_t>() {
            combine_pcie_rdma_impl<dtype_t>(combined_x,
                                            combined_topk_weights,
                                            rdma_buffer_ptr,
                                            x,
                                            topk_weights,
                                            bias_0,
                                            bias_1,
                                            combined_rdma_head,
                                            combined_pcie_head,
                                            src_meta,
                                            rdma_channel_prefix_matrix,
                                            rdma_rank_prefix_sum,
                                            gbl_channel_prefix_matrix,
                                            gbl_rank_prefix_sum,
                                            num_tokens,
                                            num_combined_tokens,
                                            hidden,
                                            num_topk,
                                            num_max_rdma_chunked_send_tokens,
                                            num_max_rdma_chunked_recv_tokens,
                                            buffer_ptrs_gpu,
                                            barrier_signal_ptrs_gpu,
                                            pcie_rank,
                                            num_pcie_ranks,
                                            rank,
                                            num_ranks,
                                            num_channels_arg,
                                            num_max_pcie_chunked_send_tokens,
                                            num_max_pcie_chunked_recv_tokens,
                                            queue);
        },
        "combined PCIE+RDMA combine");
}

// ============================================================================
// Co-residency clamp for the fused internode grid.
//
// Both fused kernels split every channel across two work-groups
// (`channel_id = sm_id / 2`, `is_forwarder = sm_id % 2`) that spin on each
// other's queue counters, so every work-group of the grid must be resident at
// the same time. The budget comes from
// `kernel_queue_specific::max_num_work_groups`, the driver's per-kernel
// occupancy answer. `num_channels` is baked into the shared RDMA/PCIE buffer
// layout, so dispatch and combine share one grid size: the smaller of the two.
// ============================================================================

namespace {

template <typename KernelName>
int query_max_coresident_wgs(sycl::queue& queue, int wg_size) {
    namespace syclex = sycl::ext::oneapi::experimental;
    try {
        auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            queue.get_context(), {queue.get_device()}, {sycl::get_kernel_id<KernelName>()});
        auto kernel = bundle.get_kernel(sycl::get_kernel_id<KernelName>());
        const size_t n = kernel.template ext_oneapi_get_info<syclex::info::kernel_queue_specific::max_num_work_groups>(
            queue, sycl::range<3>(1, 1, static_cast<size_t>(wg_size)), 0);
        return static_cast<int>(n);
    } catch (const std::exception&) {
        // Fallback: a work-group of `wg_size` at sub-group 32 needs `wg_size / 32`
        // hardware threads, all on one Xe-core.
        auto dev = queue.get_device();
        int eu_count = 0, eu_per_ss = 0, threads_per_eu = 0;
        try {
            eu_count = static_cast<int>(dev.get_info<sycl::ext::intel::info::device::gpu_eu_count>());
            eu_per_ss = static_cast<int>(dev.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>());
            threads_per_eu = static_cast<int>(dev.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>());
        } catch (...) {
        }
        if (eu_count <= 0 || eu_per_ss <= 0 || threads_per_eu <= 0)
            return static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>());
        const int xe_cores = std::max(eu_count / eu_per_ss, 1);
        const int threads_per_core = eu_per_ss * threads_per_eu;
        const int threads_per_wg = std::max(wg_size / 32, 1);
        return std::max(xe_cores * (threads_per_core / threads_per_wg), 1);
    }
}

// ISHMEM_IBGDA_QPS_PER_PE as iSHMEM interprets it: rounded up to a power of two
// and clamped to [1, 16]. `deep_ep/buffer.py` sets it before the Buffer exists.
inline int fused_qps_per_pe_env() {
    const char* e = std::getenv("ISHMEM_IBGDA_QPS_PER_PE");
    int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 1;
    if (v < 1)
        v = 1;
    if (v > 16)
        v = 16;
    int p = 1;
    while (p < v)
        p <<= 1;
    return p;
}
}  // namespace

int fused_max_coresident_sms(int num_rdma_ranks, sycl::queue& queue, bool* qp_bound_out, bool direct_mode) {
#ifdef DEEP_EP_ENABLE_ISHMEM
    static std::mutex mtx;
    static std::map<int, int> cache;
    static std::map<int, bool> qp_bound_cache;
    // Direct and forwarder kernels have separate budgets and cache entries.
    const int cache_key = direct_mode ? (-num_rdma_ranks - 1) : num_rdma_ranks;
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = cache.find(cache_key);
        if (it != cache.end()) {
            if (qp_bound_out != nullptr)
                *qp_bound_out = qp_bound_cache[cache_key];
            return it->second;
        }
    }

    const int dispatch_wg = DEEP_EP_FUSED_NUM_THREADS;
    int dispatch_cap = 0, combine_cap = 0, combine_wg = 0;
    if (direct_mode) {
        // The direct kernels are not templated on the rank count (the rank axis is
        // split across work-groups), so one query answers for every world size.
        combine_wg = DEEP_EP_DIRECT_NUM_THREADS;
        dispatch_cap = query_max_coresident_wgs<DirectDispatchKernel<>>(queue, DEEP_EP_DIRECT_NUM_THREADS);
        combine_cap = query_max_coresident_wgs<DirectCombineKernel<ep_bf16_t>>(queue, combine_wg);
    } else
        switch (num_rdma_ranks) {
            case 2:
                combine_wg = (FusedCombineShape<2>::kForwarders + 1) * 32;
                dispatch_cap = query_max_coresident_wgs<FusedDispatchKernel<2>>(queue, dispatch_wg);
                combine_cap = query_max_coresident_wgs<FusedCombineKernel<2, ep_bf16_t>>(queue, combine_wg);
                break;
            case 4:
                combine_wg = (FusedCombineShape<4>::kForwarders + 1) * 32;
                dispatch_cap = query_max_coresident_wgs<FusedDispatchKernel<4>>(queue, dispatch_wg);
                combine_cap = query_max_coresident_wgs<FusedCombineKernel<4, ep_bf16_t>>(queue, combine_wg);
                break;
            case 8:
                // Combine is capped at 4 RDMA ranks, so only dispatch exists at R=8.
                dispatch_cap = query_max_coresident_wgs<FusedDispatchKernel<8>>(queue, dispatch_wg);
                combine_cap = dispatch_cap;
                break;
            default:
                return 2;
        }

    int sms = std::min(dispatch_cap, combine_cap);

    std::fprintf(stderr,
                 "[DeepEP] fused co-residency query: dispatch_wg=%d cap=%d | combine_wg=%d cap=%d\n",
                 dispatch_wg,
                 dispatch_cap,
                 combine_wg,
                 combine_cap);
    std::fflush(stderr);

    // Second cap on top of the driver bound: channels that share a QP contend
    // inside iSHMEM, so the grid is also limited by the QP count.
    constexpr int kEmpiricalSafeSms = 8;   // floor when many channels share one QP
    constexpr int kSafeChannelsPerQp = 2;  // channels allowed to share one QP
    const int qps_per_pe = fused_qps_per_pe_env();
    const int qp_safe_sms = 2 * kSafeChannelsPerQp * qps_per_pe;  // grid = 2 WGs per channel
    const int safe_sms = std::max(kEmpiricalSafeSms, qp_safe_sms);
    // Record which bound is binding so the caller's warning can attribute the clamp.
    const bool qp_bound = (sms > safe_sms);
    if (qp_bound)
        sms = safe_sms;

    if (sms < 2)
        sms = 2;
    sms -= (sms % 2);  // the grid is 2 work-groups per channel

    const char* env = std::getenv("DEEP_EP_FUSED_MAX_SMS");
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v >= 2) {
            const int forced = v - (v % 2);
            std::fprintf(stderr,
                         "[DeepEP] internode fused co-residency limit overridden by DEEP_EP_FUSED_MAX_SMS: "
                         "%d (device-derived value was %d; dispatch=%d combine=%d)\n",
                         forced,
                         sms,
                         dispatch_cap,
                         combine_cap);
            if (forced > sms) {
                std::fprintf(stderr,
                             "[DeepEP] WARNING: DEEP_EP_FUSED_MAX_SMS=%d EXCEEDS the device co-residency "
                             "bound of %d. The fused path runs 2 mutually-spinning work-groups per channel, "
                             "so an oversubscribed grid is a large SLOWDOWN, not a speedup. "
                             "Expect a regression.\n",
                             forced,
                             sms);
            }
            std::fflush(stderr);
            sms = forced;
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtx);
        cache[cache_key] = sms;
        qp_bound_cache[cache_key] = qp_bound;
    }
    if (qp_bound_out != nullptr)
        *qp_bound_out = qp_bound;
    return sms;
#else
    (void)num_rdma_ranks;
    (void)queue;
    (void)direct_mode;
    if (qp_bound_out != nullptr)
        *qp_bound_out = false;
    return 2;
#endif
}

}  // namespace internode
}  // namespace deep_ep
