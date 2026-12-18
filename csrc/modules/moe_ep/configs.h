#pragma once

#include <c10/xpu/XPUEvent.h>
#include <c10/xpu/XPUStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <sycl/sycl.hpp>
#include <tuple>
#include <utility>
#include <vector>

#define EP_HOST_ASSERT(condition) TORCH_CHECK((condition), "DeepEP XPU assertion failed: " #condition)
#define EP_STATIC_ASSERT(condition, message) static_assert(condition, message)

template <typename dtype_t>
constexpr dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

namespace deep_ep {

#ifndef TOPK_IDX_BITS
#define TOPK_IDX_BITS 64
#endif

#define INT_BITS_T2(bits) int##bits##_t
#define INT_BITS_T(bits) INT_BITS_T2(bits)
using topk_idx_t = INT_BITS_T(TOPK_IDX_BITS);
#undef INT_BITS_T
#undef INT_BITS_T2

constexpr int NUM_MAX_PCIE_PEERS = 8;
constexpr int NUM_BUFFER_ALIGNMENT_BYTES = 128;
constexpr int NUM_MAX_LOCAL_EXPERTS = 1024;
constexpr int NUM_CPU_TIMEOUT_SECS = 100;

struct int4 {
    int x;
    int y;
    int z;
    int w;
};

enum class DataType {
    kBFloat16,
    kInt32,
    kFloat8E4M3,
};

inline int data_type_size(DataType type) {
    switch (type) {
        case DataType::kBFloat16:
            return 2;
        case DataType::kFloat8E4M3:
            return 1;
        default:
            return 4;
    }
}

template <typename dtype_t>
dtype_t align_up(dtype_t a, dtype_t b) {
    return ceil_div<dtype_t>(a, b) * b;
}

// Diagnostic-only override for the chunk sizes baked into a `Config`.
//
// The high-throughput internode path issues one RDMA tail-publish AMO per RDMA
// chunk and one PCIE flag update per PCIE chunk, so the chunk sizes set the
// *per-chunk overhead count* independently of the byte volume. Being able to
// vary them without editing a caller is what lets us separate "bandwidth" from
// "fixed per-chunk cost" when profiling (design doc SS6.3). Unset by default, so
// shipped behaviour is exactly whatever the caller passed in.
inline int config_env_override(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0')
        return fallback;
    const int parsed = std::atoi(raw);
    return parsed > 0 ? parsed : fallback;
}

struct Config {
    int num_eus;
    int num_max_pcie_chunked_send_tokens;
    int num_max_pcie_chunked_recv_tokens;
    int num_max_rdma_chunked_send_tokens;
    int num_max_rdma_chunked_recv_tokens;

    Config(int num_eus,
           int num_max_pcie_chunked_send_tokens,
           int num_max_pcie_chunked_recv_tokens,
           int num_max_rdma_chunked_send_tokens,
           int num_max_rdma_chunked_recv_tokens)
        : num_eus(num_eus),
          num_max_pcie_chunked_send_tokens(num_max_pcie_chunked_send_tokens),
          num_max_pcie_chunked_recv_tokens(num_max_pcie_chunked_recv_tokens),
          num_max_rdma_chunked_send_tokens(num_max_rdma_chunked_send_tokens),
          num_max_rdma_chunked_recv_tokens(num_max_rdma_chunked_recv_tokens) {
        // Apply the diagnostic overrides before validation so that an override
        // can never smuggle an illegal chunk size past the checks below.
        const int pcie_send = config_env_override("DEEP_EP_PCIE_CHUNK", num_max_pcie_chunked_send_tokens);
        const int rdma_send = config_env_override("DEEP_EP_RDMA_CHUNK", num_max_rdma_chunked_send_tokens);
        this->num_max_pcie_chunked_send_tokens = pcie_send;
        this->num_max_rdma_chunked_send_tokens = rdma_send;

        TORCH_CHECK(num_eus >= 0, "num_eus must be non-negative");
        TORCH_CHECK(pcie_send > 0, "num_max_pcie_chunked_send_tokens must be positive");
        TORCH_CHECK(num_max_pcie_chunked_recv_tokens > 0, "num_max_pcie_chunked_recv_tokens must be positive");
        TORCH_CHECK(pcie_send < num_max_pcie_chunked_recv_tokens,
                    "num_max_pcie_chunked_send_tokens must be smaller than num_max_pcie_chunked_recv_tokens");
        TORCH_CHECK(rdma_send > 0, "num_max_rdma_chunked_send_tokens must be positive");
        TORCH_CHECK(num_max_rdma_chunked_recv_tokens > 0, "num_max_rdma_chunked_recv_tokens must be positive");
        this->num_max_rdma_chunked_recv_tokens = align_up<int>(num_max_rdma_chunked_recv_tokens, rdma_send);
        TORCH_CHECK(rdma_send < this->num_max_rdma_chunked_recv_tokens,
                    "num_max_rdma_chunked_send_tokens must be smaller than aligned RDMA recv tokens");
        TORCH_CHECK(rdma_send <= this->num_max_rdma_chunked_recv_tokens / 2,
                    "num_max_rdma_chunked_send_tokens must be at most half of RDMA recv tokens");
    }

    // `num_pcie_ranks` is ranks per node (0 = DEEP_EP_PCIE_RANKS, else min(num_ranks, NUM_MAX_PCIE_PEERS),
    // as `Buffer` resolves it); num_ranks > num_pcie_ranks selects the internode layout.
    // `num_max_tokens_per_rank` only matters for the split path (default internode NORMAL path).
    size_t get_pcie_buffer_size_hint(size_t hidden_bytes, int num_ranks, int num_max_tokens_per_rank = 4096, int num_pcie_ranks = 0) const;
    size_t get_rdma_buffer_size_hint(int64_t hidden_bytes, int num_ranks, int num_max_tokens_per_rank = 4096, int num_pcie_ranks = 0) const;
};

struct EventHandle {
    std::shared_ptr<c10::xpu::XPUEvent> event;

    EventHandle();
    explicit EventHandle(const c10::xpu::XPUStream& stream);
    void current_stream_wait() const;
};

void stream_wait(const c10::xpu::XPUStream& dst, const c10::xpu::XPUStream& src);
void stream_wait(const c10::xpu::XPUStream& dst, const EventHandle& event);

void launch_get_dispatch_layout(const topk_idx_t* topk_idx,
                                int* num_tokens_per_rank,
                                int* num_tokens_per_rdma_rank,
                                int* num_tokens_per_expert,
                                bool* is_token_in_rank,
                                int num_tokens,
                                int num_topk,
                                int num_ranks,
                                int num_experts,
                                int num_rdma_ranks,
                                sycl::queue& queue);

size_t get_low_latency_rdma_size_hint(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts);

// Exact byte requirement of the single-node low-latency layout, to be passed as
// `num_pcie_bytes` when constructing an intranode low-latency `Buffer`.
size_t get_low_latency_pcie_size_hint(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts);

namespace internode {

// Payload formats of the internode HT dispatch. The kernels move the token row as
// opaque 16B chunks, so only the per-token scale element type selects a template
// instance: BF16 (no scales) and FP8 (float32 scale per 128 channels) share the
// `float` instance, MXFP8 (UE8M0 byte scale per 32 channels) uses `uint8_t`.
enum class DispatchFormat {
    kBFloat16,
    kFP8,
    kMXFP8,
};

inline int dispatch_scale_elem_size(DispatchFormat format) {
    return format == DispatchFormat::kMXFP8 ? 1 : 4;
}

// Bytes one token's scales occupy in an internode dispatch packet, padded to 4B so
// the SourceMeta / top-k fields after them stay aligned. The packet-sizing helpers
// below all take this byte count, not the number of scale elements.
inline int dispatch_scale_bytes(int num_scales, DispatchFormat format) {
    return (num_scales * dispatch_scale_elem_size(format) + 3) & ~3;
}

struct SourceMeta {
    int src_rdma_rank;
    int is_token_in_pcie_rank_bits;
    int src_pcie_rank;
};

std::vector<uint8_t> get_unique_id();

// Largest `num_eus` (work-group count) for which BOTH fused internode kernels are
// guaranteed CO-RESIDENT on this device.  The fused kernels split every channel
// across two work-groups that spin on each other's queue counters, so a grid the
// device cannot co-schedule starves a producer and either hangs or silently drops
// tokens.  Derived from the driver's per-kernel occupancy query; see the
// definition in internode.cpp.  Always even and >= 2.
int fused_max_coresident_sms(int num_rdma_ranks, sycl::queue& queue, bool* qp_bound_out = nullptr, bool direct_mode = false);

int init(const std::vector<uint8_t>& root_unique_id_val, int rank, int num_ranks, bool low_latency_mode);

void* alloc(size_t size, size_t alignment);

void free(void* ptr);

void barrier();

void quiet();

void finalize();

int get_source_meta_bytes();

// True when DEEP_EP_DIRECT=1 selects the forwarder-free internode NORMAL kernels.
bool internode_direct_enabled(int num_ranks);

// Work-groups one channel costs in the direct path (the rank axis is split
// across work-groups, so this grows with the world size).  Used to divide the
// device co-residency budget.
int internode_direct_wgs_per_channel(int num_ranks);

// Symmetric RDMA bytes the direct rings consume for a given launch shape.
size_t internode_direct_rdma_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int cap, int num_channels);

// Symmetric RDMA bytes the direct COMBINE plane alone consumes at its adapted capacity.
size_t internode_direct_combine_rdma_bytes_required(int hidden_int4, int num_topk, int num_ranks, int cap, int num_channels);

// Maximum number of ranks one token may be routed to on the direct path (the combine
// receiver reduces at most this many contributions per token; 16 split, 32 fused).
int internode_direct_max_token_fanout();

// Ring capacity the direct path should actually use, shrunk from the `Config`
// value so the symmetric footprint (which grows linearly in `num_ranks`) stays
// inside `budget_bytes`.  Deterministic in symmetric inputs, so every PE agrees.
int internode_direct_dispatch_cap(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes);
int internode_direct_combine_cap(
    int hidden_int4, int num_topk, int num_ranks, int num_channels, int cap_cfg, int chunk, size_t budget_bytes);

// `notify_dispatch`. Produces the routing metadata that the fused dispatch
// consumes read-only, and performs the control-plane cleaning between two
// cross-PE barriers.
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
                     sycl::queue& queue);

// Combined PCIE+RDMA internode dispatch (multi-node with PCIE within node, RDMA across nodes)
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
                        sycl::queue& queue);

// True unless DEEP_EP_SPLIT=0: selects the split (co-residency-free) internode NORMAL kernels.
bool internode_split_enabled();

// Bytes of the split control block reserved at the end of both buffers.
size_t internode_split_ctrl_bytes();
// Drop the split epochs and scratch of a buffer being freed (its comm queue must be drained).
void internode_split_release(void* rdma_buffer_ptr);
// Buffer bytes the split path needs for `max_tokens` tokens per rank (dispatch and combine).
size_t internode_split_rdma_bytes_required(
    int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int num_pcie_ranks, int max_tokens);
size_t internode_split_pcie_bytes_required(int hidden_int4, int scale_bytes, int num_topk, int num_ranks, int max_tokens);
// {RDMA, PCIe} end offsets (bytes) of what notify_dispatch writes or zeroes; num_experts > 0
// also covers its count-exchange scratch at the buffer start.
std::pair<size_t, size_t> internode_notify_footprint(int hidden_int4,
                                                     int scale_bytes,
                                                     int num_topk,
                                                     int num_ranks,
                                                     int num_pcie_ranks,
                                                     int rdma_recv_cap,
                                                     int pcie_recv_cap,
                                                     int num_channels,
                                                     int num_experts = 0);
// Path/launch knobs that must be identical on every rank.
std::string internode_path_signature(int num_ranks, sycl::queue& queue);

// Split path (internode_split.inc), forwarder or direct. Handle tensors keep their
// shapes: forwarder send_rdma_head = per-node RDMA slot, send_pcie_head = per-local-rank
// index; direct send_rdma_head = per-rank index.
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
                    sycl::queue& queue);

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
                   sycl::queue& queue);

// Combined PCIE+RDMA internode combine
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
                       sycl::queue& queue);

}  // namespace internode

namespace internode_ll {

void clean_low_latency_buffer(int* clean_0,
                              int num_clean_int_0,
                              int* clean_1,
                              int num_clean_int_1,
                              int rank,
                              int num_ranks,
                              int* mask_buffer_ptr,
                              int* sync_buffer_ptr,
                              sycl::queue& queue);

void update_mask_buffer(int* mask_buffer_ptr, int rank_to_mask, bool mask, sycl::queue& queue);

void query_mask_buffer(int* mask_buffer_ptr, int num_ranks, int* output_mask_tensor, sycl::queue& queue);

void clean_mask_buffer(int* mask_buffer_ptr, int num_ranks, sycl::queue& queue);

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
              sycl::queue& queue);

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
             bool zero_copy);

}  // namespace internode_ll

namespace intranode_ll {

// Single-node low-latency dispatch/combine. Same design as `internode_ll` (same
// work-group geometry, same four-sub-kernel phase split, same two-parity flag
// protocol), but every transfer is a direct PCIe P2P store into the peer's
// Level-Zero-IPC-mapped buffer -- no RDMA ranks and no iSHMEM dependency, so this
// path is always compiled.
//
// `ll_buffer` is this rank's low-latency region (the base of its PCIe buffer) and
// `peer_bases` is the device-resident `Buffer::buffer_ptrs_gpu` table, indexed by
// rank; a peer address is `peer_bases[pe] + (local_addr - ll_buffer)`.

void clean_low_latency_buffer(int* clean_0,
                              int num_clean_int_0,
                              int* clean_1,
                              int num_clean_int_1,
                              int rank,
                              int num_ranks,
                              int** barrier_signal_ptrs,
                              int* mask_buffer_ptr,
                              int* sync_buffer_ptr,
                              sycl::queue& queue);

void update_mask_buffer(int* mask_buffer_ptr, int rank_to_mask, bool mask, sycl::queue& queue);

void query_mask_buffer(int* mask_buffer_ptr, int num_ranks, int* output_mask_tensor, sycl::queue& queue);

void clean_mask_buffer(int* mask_buffer_ptr, int num_ranks, sycl::queue& queue);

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
              sycl::queue& queue);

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
             bool zero_copy);

}  // namespace intranode_ll

namespace intranode {

void notify_dispatch(const int* num_tokens_per_rank,
                     int* moe_recv_counter_mapped,
                     int num_ranks,
                     const int* num_tokens_per_expert,
                     int* moe_recv_expert_counter_mapped,
                     int num_experts,
                     int num_tokens,
                     const bool* is_token_in_rank,
                     int* channel_prefix_matrix,
                     int* rank_prefix_matrix_copy,
                     int num_memset_int,
                     int expert_alignment,
                     void** buffer_ptrs,
                     int** barrier_signal_ptrs,
                     int rank,
                     sycl::queue& queue,
                     int num_channels);

void cached_notify_dispatch(const int* rank_prefix_matrix,
                            int num_memset_int,
                            void** buffer_ptrs,
                            int** barrier_signal_ptrs,
                            int rank,
                            int num_ranks,
                            sycl::queue& queue);

void dispatch(void* recv_x,
              float* recv_x_scales,
              int* recv_src_idx,
              topk_idx_t* recv_topk_idx,
              float* recv_topk_weights,
              int* recv_channel_offset,
              int* send_head,
              const void* x,
              const float* x_scales,
              const topk_idx_t* topk_idx,
              const float* topk_weights,
              const bool* is_token_in_rank,
              const int* channel_prefix_matrix,
              int num_tokens,
              int num_worst_tokens,
              int hidden_int4,
              int num_topk,
              int num_experts,
              int num_scales,
              int scale_token_stride,
              int scale_hidden_stride,
              void** buffer_ptrs,
              int rank,
              int num_ranks,
              sycl::queue& queue,
              int num_eus,
              int num_max_send_tokens,
              int num_recv_buffer_tokens);

void cached_notify_combine(void** buffer_ptrs,
                           int* send_head,
                           int num_channels,
                           int num_recv_tokens,
                           int num_memset_int,
                           int** barrier_signal_ptrs,
                           int rank,
                           int num_ranks,
                           sycl::queue& queue);

void combine(DataType type,
             void* recv_x,
             float* recv_topk_weights,
             const void* x,
             const float* topk_weights,
             const void* bias_0,
             const void* bias_1,
             const int* src_idx,
             const int* rank_prefix_matrix,
             const int* channel_prefix_matrix,
             int* send_head,
             int num_tokens,
             int num_recv_tokens,
             int hidden,
             int num_topk,
             void** buffer_ptrs,
             int rank,
             int num_ranks,
             sycl::queue& queue,
             int num_eus,
             int num_max_send_tokens,
             int num_recv_buffer_tokens);

void barrier(int** barrier_signal_ptrs, int rank, int num_ranks, sycl::queue& queue);

}  // namespace intranode

}  // namespace deep_ep
