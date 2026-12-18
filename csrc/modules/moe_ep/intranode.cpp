#include <sycl/sycl.hpp>

#include "buffer.hpp"
#include "configs.h"
#include "utils.hpp"

#ifndef DEEPEP_COMBINE_4RANK_LAUNCH_THREADS
#define DEEPEP_COMBINE_4RANK_LAUNCH_THREADS 768
#endif

namespace deep_ep {
namespace intranode {

template <int kNumRanks>
class BarrierKernel {
public:
    BarrierKernel(int** barrier_signal_ptrs, int rank) : barrier_signal_ptrs_(barrier_signal_ptrs), rank_(rank) {}

    void operator()(sycl::nd_item<1> item) const {
        // Use block-bypass barrier
        barrier_block_bypass<kNumRanks, true>(barrier_signal_ptrs_, rank_, item);
    }

private:
    int** barrier_signal_ptrs_;
    int rank_;
};

void barrier(int** barrier_signal_ptrs, int rank, int num_ranks, sycl::queue& stream) {
    constexpr int kNumThreads = 128;

    sycl::range<1> global_range(kNumThreads);
    sycl::range<1> local_range(kNumThreads);

#define BARRIER_LAUNCH_CASE(ranks)                                                                          \
    case ranks: {                                                                                           \
        try {                                                                                               \
            stream.submit([&](sycl::handler& cgh) {                                                         \
                cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) { \
                    BarrierKernel<ranks> kernel(barrier_signal_ptrs, rank);                                 \
                    kernel(item);                                                                           \
                });                                                                                         \
            });                                                                                             \
        } catch (sycl::exception const& e) {                                                                \
            throw;                                                                                          \
        }                                                                                                   \
        break;                                                                                              \
    }

    switch (num_ranks) {
        BARRIER_LAUNCH_CASE(1);
        BARRIER_LAUNCH_CASE(2);
        BARRIER_LAUNCH_CASE(4);
        BARRIER_LAUNCH_CASE(8);
        default:
            EP_HOST_ASSERT(false && "Unsupported number of ranks");
    }

#undef BARRIER_LAUNCH_CASE

    stream.wait();
}

template <int kNumRanks>
class NotifyDispatchKernel {
public:
    NotifyDispatchKernel(const int* num_tokens_per_rank,
                         int* moe_recv_counter_mapped,
                         const int* num_tokens_per_expert,
                         int* moe_recv_expert_counter_mapped,
                         int num_experts,
                         int num_tokens,
                         int num_channels,
                         const bool* is_token_in_rank,
                         int* channel_prefix_matrix,
                         int* rank_prefix_matrix_copy,
                         int num_memset_int,
                         int expert_alignment,
                         void** buffer_ptrs,
                         int** barrier_signal_ptrs,
                         int rank)
        : num_tokens_per_rank_(num_tokens_per_rank),
          moe_recv_counter_mapped_(moe_recv_counter_mapped),
          num_tokens_per_expert_(num_tokens_per_expert),
          moe_recv_expert_counter_mapped_(moe_recv_expert_counter_mapped),
          num_experts_(num_experts),
          num_tokens_(num_tokens),
          num_channels_(num_channels),
          is_token_in_rank_(is_token_in_rank),
          channel_prefix_matrix_(channel_prefix_matrix),
          rank_prefix_matrix_copy_(rank_prefix_matrix_copy),
          num_memset_int_(num_memset_int),
          expert_alignment_(expert_alignment),
          buffer_ptrs_(buffer_ptrs),
          barrier_signal_ptrs_(barrier_signal_ptrs),
          rank_(rank) {}

    void operator()(sycl::nd_item<1> item) const {
        auto eu_id = static_cast<int>(item.get_group(0));
        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto num_threads = static_cast<int>(item.get_local_range(0));
        auto lane_id = thread_id % 32;
        auto warp_id = thread_id / 32;
        auto num_warps = num_threads / 32;

        if (eu_id == 0) {
            barrier_block_bypass<kNumRanks, true>(barrier_signal_ptrs_, rank_, item);

            int *per_rank_buffer, *per_expert_buffer;
            // Each thread handles one rank
            if (thread_id < kNumRanks) {
                // Write into the rank-to-rank count matrix
                per_rank_buffer = static_cast<int*>(buffer_ptrs_[thread_id]);
                // Per-rank-to-local-expert token counts
                per_expert_buffer = per_rank_buffer + kNumRanks * kNumRanks;
            }

            // After this loop:
            //  - `per_rank_buffer[rank][i, j]` means the number of tokens from rank i to rank j
            //  - `per_expert_buffer[rank][i, j]` means the number of tokens from rank i to local expert j
            int num_experts_per_rank = num_experts_ / kNumRanks;
            if (thread_id < kNumRanks) {
                per_rank_buffer[rank_ * kNumRanks + thread_id] = num_tokens_per_rank_[thread_id];
#pragma unroll
                for (int i = 0; i < num_experts_per_rank; ++i)
                    per_expert_buffer[rank_ * num_experts_per_rank + i] = num_tokens_per_expert_[thread_id * num_experts_per_rank + i];
            }

            // Wait for all ranks to finish writing counts
            barrier_block_bypass<kNumRanks>(barrier_signal_ptrs_, rank_, item);

            auto local_per_rank_buffer = static_cast<int*>(buffer_ptrs_[rank_]);
            if (thread_id < kNumRanks) {
#pragma unroll
                for (int i = 1; i < kNumRanks; ++i)
                    local_per_rank_buffer[i * kNumRanks + thread_id] += local_per_rank_buffer[(i - 1) * kNumRanks + thread_id];

                if (thread_id == rank_)
                    *moe_recv_counter_mapped_ = local_per_rank_buffer[(kNumRanks - 1) * kNumRanks + rank_];
            }

            auto local_per_expert_buffer = local_per_rank_buffer + kNumRanks * kNumRanks;
            if (thread_id < num_experts_per_rank) {
                int sum = 0;
#pragma unroll
                for (int i = 0; i < kNumRanks; ++i)
                    sum += local_per_expert_buffer[i * num_experts_per_rank + thread_id];
                sum = (sum + expert_alignment_ - 1) / expert_alignment_ * expert_alignment_;
                moe_recv_expert_counter_mapped_[thread_id] = sum;
            }

            // Intra-block synchronization
            item.barrier(sycl::access::fence_space::local_space);

// Copy rank prefix matrix to output tensor
#pragma unroll
            for (int i = thread_id; i < kNumRanks * kNumRanks; i += num_threads)
                rank_prefix_matrix_copy_[i] = local_per_rank_buffer[i];

// Zero out the buffer for subsequent communication
#pragma unroll
            for (int i = thread_id; i < num_memset_int_; i += num_threads)
                local_per_expert_buffer[i] = 0;

            item.barrier(sycl::access::fence_space::local_space);

            // Final barrier synchronization
            barrier_block_bypass<kNumRanks>(barrier_signal_ptrs_, rank_, item);

        } else {
            // ===== Blocks 1..kNumRanks: channel prefix sum computation =====

            int dst_rank = eu_id - 1;

            // Each warp handles one channel
            for (int channel_id = warp_id; channel_id < num_channels_; channel_id += num_warps) {
                // Compute the token range for this channel
                int token_start_idx, token_end_idx;
                get_channel_task_range(num_tokens_, num_channels_, channel_id, token_start_idx, token_end_idx);

                // Count tokens in this channel destined for dst_rank
                // is_token_in_rank shape: [num_tokens, num_ranks]
                int count = 0;
                for (int64_t i = token_start_idx + lane_id; i < token_end_idx; i += 32)
                    count += is_token_in_rank_[i * kNumRanks + dst_rank] ? 1 : 0;

                // Subgroup reduction sum
                count = warp_reduce_sum(count, item);

                // First thread in subgroup writes the result
                if (elect_one_sync(item))
                    channel_prefix_matrix_[dst_rank * num_channels_ + channel_id] = count;
            }

            // Intra-block synchronization
            item.barrier(sycl::access::fence_space::local_space);

            // Compute channel prefix sum
            if (thread_id == 0) {
#pragma unroll
                for (int i = 1; i < num_channels_; ++i)
                    channel_prefix_matrix_[dst_rank * num_channels_ + i] += channel_prefix_matrix_[dst_rank * num_channels_ + i - 1];
            }
        }
    }

private:
    const int* num_tokens_per_rank_;
    int* moe_recv_counter_mapped_;
    const int* num_tokens_per_expert_;
    int* moe_recv_expert_counter_mapped_;
    int num_experts_;
    int num_tokens_;
    int num_channels_;
    const bool* is_token_in_rank_;
    int* channel_prefix_matrix_;
    int* rank_prefix_matrix_copy_;
    int num_memset_int_;
    int expert_alignment_;
    void** buffer_ptrs_;
    int** barrier_signal_ptrs_;
    int rank_;
};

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
                     sycl::queue& stream,
                     int num_channels) {
    constexpr int kNumThreads = 128;

    // Validate parameters
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    EP_HOST_ASSERT(num_experts / num_ranks <= kNumThreads && num_ranks <= kNumThreads);

    // Compute grid and block dimensions
    int num_blocks = 1 + num_ranks;
    sycl::range<1> global_range(num_blocks * kNumThreads);
    sycl::range<1> local_range(kNumThreads);

// Select template instantiation by num_ranks
#define NOTIFY_DISPATCH_LAUNCH_CASE(ranks)                                                              \
    case ranks: {                                                                                       \
        stream.submit([&](sycl::handler& cgh) {                                                         \
            cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) { \
                NotifyDispatchKernel<ranks> kernel(num_tokens_per_rank,                                 \
                                                   moe_recv_counter_mapped,                             \
                                                   num_tokens_per_expert,                               \
                                                   moe_recv_expert_counter_mapped,                      \
                                                   num_experts,                                         \
                                                   num_tokens,                                          \
                                                   num_channels,                                        \
                                                   is_token_in_rank,                                    \
                                                   channel_prefix_matrix,                               \
                                                   rank_prefix_matrix_copy,                             \
                                                   num_memset_int,                                      \
                                                   expert_alignment,                                    \
                                                   buffer_ptrs,                                         \
                                                   barrier_signal_ptrs,                                 \
                                                   rank);                                               \
                kernel(item);                                                                           \
            });                                                                                         \
        });                                                                                             \
        break;                                                                                          \
    }

    switch (num_ranks) {
        NOTIFY_DISPATCH_LAUNCH_CASE(2);
        NOTIFY_DISPATCH_LAUNCH_CASE(4);
        NOTIFY_DISPATCH_LAUNCH_CASE(8);
        default:
            EP_HOST_ASSERT(false && "Unsupported number of ranks");
    }

#undef NOTIFY_DISPATCH_LAUNCH_CASE
}

// ============================================================================
// CachedNotifyDispatchKernel - copies cached rank_prefix_matrix and clears buffer
// ============================================================================

template <int kNumRanks>
class CachedNotifyDispatchKernel {
public:
    CachedNotifyDispatchKernel(const int* rank_prefix_matrix, int num_memset_int, void** buffer_ptrs, int** barrier_signal_ptrs, int rank)
        : rank_prefix_matrix_(rank_prefix_matrix),
          num_memset_int_(num_memset_int),
          buffer_ptrs_(buffer_ptrs),
          barrier_signal_ptrs_(barrier_signal_ptrs),
          rank_(rank) {}

    void operator()(sycl::nd_item<1> item) const {
        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto num_threads = static_cast<int>(item.get_local_range(0));

        // Wait until every peer is done with the previous op before touching our buffer
        barrier_block_bypass<kNumRanks, true>(barrier_signal_ptrs_, rank_, item);

        // Copy cached rank_prefix_matrix into the PCIe buffer
        auto ptr = static_cast<int*>(buffer_ptrs_[rank_]);
#pragma unroll
        for (int i = thread_id; i < kNumRanks * kNumRanks; i += num_threads)
            ptr[i] = rank_prefix_matrix_[i];

// Zero out subsequent communication buffer area
#pragma unroll
        for (int i = thread_id; i < num_memset_int_; i += num_threads)
            ptr[kNumRanks * kNumRanks + i] = 0;

        // Peers must not start writing into our buffer until it is cleared
        barrier_block_bypass<kNumRanks>(barrier_signal_ptrs_, rank_, item);
    }

private:
    const int* rank_prefix_matrix_;
    int num_memset_int_;
    void** buffer_ptrs_;
    int** barrier_signal_ptrs_;
    int rank_;
};

// ============================================================================
// cached_notify_dispatch host launch function
// ============================================================================

void cached_notify_dispatch(const int* rank_prefix_matrix,
                            int num_memset_int,
                            void** buffer_ptrs,
                            int** barrier_signal_ptrs,
                            int rank,
                            int num_ranks,
                            sycl::queue& stream) {
    constexpr int kNumThreads = 128;

    sycl::range<1> global_range(kNumThreads);
    sycl::range<1> local_range(kNumThreads);

#define CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(ranks)                                                                                     \
    case ranks:                                                                                                                       \
        stream.submit([&](sycl::handler& cgh) {                                                                                       \
            cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) {                               \
                CachedNotifyDispatchKernel<ranks> kernel(rank_prefix_matrix, num_memset_int, buffer_ptrs, barrier_signal_ptrs, rank); \
                kernel(item);                                                                                                         \
            });                                                                                                                       \
        });                                                                                                                           \
        break

    switch (num_ranks) {
        CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(2);
        CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(4);
        CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(8);
        default:
            EP_HOST_ASSERT(false && "Unsupported number of ranks");
    }

#undef CACHED_NOTIFY_DISPATCH_LAUNCH_CASE
}

template <int kNumRanks, int kNumThreads>
class DispatchKernel {
public:
    DispatchKernel(int4* recv_x,
                   float* recv_x_scales,
                   int* recv_src_idx,
                   topk_idx_t* recv_topk_idx,
                   float* recv_topk_weights,
                   int* recv_channel_offset,
                   int* send_head,
                   const int4* x,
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
                   int num_max_send_tokens,
                   int num_recv_buffer_tokens,
                   int* shared_channel_tail_idx_ptr,
                   int* barrier_counters_ptr)
        : recv_x_(recv_x),
          recv_x_scales_(recv_x_scales),
          recv_src_idx_(recv_src_idx),
          recv_topk_idx_(recv_topk_idx),
          recv_topk_weights_(recv_topk_weights),
          recv_channel_offset_(recv_channel_offset),
          send_head_(send_head),
          x_(x),
          x_scales_(x_scales),
          topk_idx_(topk_idx),
          topk_weights_(topk_weights),
          is_token_in_rank_(is_token_in_rank),
          channel_prefix_matrix_(channel_prefix_matrix),
          num_tokens_(num_tokens),
          num_worst_tokens_(num_worst_tokens),
          hidden_int4_(hidden_int4),
          num_topk_(num_topk),
          num_experts_(num_experts),
          num_scales_(num_scales),
          scale_token_stride_(scale_token_stride),
          scale_hidden_stride_(scale_hidden_stride),
          buffer_ptrs_(buffer_ptrs),
          rank_(rank),
          num_max_send_tokens_(num_max_send_tokens),
          num_recv_buffer_tokens_(num_recv_buffer_tokens),
          shared_channel_tail_idx_(shared_channel_tail_idx_ptr),
          barrier_counters_(barrier_counters_ptr) {}

    static constexpr bool kPackedRanks = kNumThreads == 1024;
    static constexpr int kThreadsPerRank = kNumThreads / kNumRanks;
    static constexpr int kWarpsPerRank = kThreadsPerRank / 32;
    static constexpr int kCopiesPerRank = kWarpsPerRank;
    static_assert(kPackedRanks && (kNumRanks == 2 || kNumRanks == 4 || kNumRanks == 8),
                  "Classic dispatch packs all ranks into one 1024-thread work-group");

    void operator()(sycl::nd_item<1> item,
                    int* shared_polled,         // SLM[kNumRanks] - polled tail (sender free-space / receiver tail)
                    int* shared_total_offset,   // SLM[kNumRanks] - receiver only
                    int* shared_num_to_recv,    // SLM[kNumRanks] - receiver only
                    int* shared_pair_token,     // SLM[kCopiesPerRank] - sender token assigned to each copy unit
                    int* shared_pair_slot,      // SLM[kCopiesPerRank] - sender destination slot assigned to each copy unit
                    int* shared_barrier_count,  // SLM[kNumRanks] - packed EP8 subgroup barriers
                    int* shared_barrier_sense   // SLM[kNumRanks] - packed EP8 subgroup barriers
    ) const {
        const auto num_eus = static_cast<int>(item.get_group_range(0));
        const auto eu_id = static_cast<int>(item.get_group(0));
        const auto thread_id = static_cast<int>(item.get_local_id(0));
        const auto responsible_rank = thread_id / kThreadsPerRank;
        const auto thread_in_rank = thread_id % kThreadsPerRank;
        const auto lane_id = get_lane_id(item);

        // Even SMs handle sending, odd SMs handle receiving; each pair of SMs handles one channel
        const bool is_sender = eu_id % 2 == 0;

        // Every warp independently copies one token.
        const auto num_channels = num_eus / 2;
        const auto warp_in_rank = thread_in_rank / 32;
        const auto responsible_channel = eu_id / 2;
        const bool is_rank_leader = (thread_in_rank == 0);

        if constexpr (kPackedRanks && kNumRanks == 8) {
            if (thread_id < kNumRanks) {
                shared_barrier_count[thread_id] = 0;
                shared_barrier_sense[thread_id] = 0;
            }
            item.barrier(sycl::access::fence_space::local_space);
        }

        int num_experts_per_rank = num_experts_ / kNumRanks;

        // Calculate pointers by the specific layout
        // `rank_prefix_matrix`: kNumRanks * kNumRanks * sizeof(int)
        auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(buffer_ptrs_[is_sender ? responsible_rank : rank_]) +
                                           kNumRanks * kNumRanks * sizeof(int));
        int target_rank = is_sender ? rank_ : responsible_rank;
        auto num_channels_total = num_channels * kNumRanks;
        auto channel_rank_offset = responsible_channel * kNumRanks + target_rank;

        // Channel buffer metadata
        auto channel_start_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_end_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);

        // Channel data buffers
        auto channel_x_buffers = Buffer<int4>(ptr,
                                              static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * hidden_int4_,
                                              static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * hidden_int4_);
        auto channel_src_idx_buffers = Buffer<int>(ptr,
                                                   static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_,
                                                   static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_);
        auto channel_topk_idx_buffers = Buffer<topk_idx_t>(ptr,
                                                           static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * num_topk_,
                                                           static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * num_topk_);
        auto channel_topk_weights_buffers = Buffer<float>(ptr,
                                                          static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * num_topk_,
                                                          static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * num_topk_);
        auto channel_x_scales_buffers = Buffer<float>(ptr,
                                                      static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * num_scales_,
                                                      static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * num_scales_);

        if (is_sender) {
            dispatch_sender(item,
                            warp_in_rank,
                            lane_id,
                            is_rank_leader,
                            shared_polled,
                            shared_pair_token,
                            shared_pair_slot,
                            shared_barrier_count,
                            shared_barrier_sense,
                            responsible_rank,
                            eu_id,
                            num_channels,
                            responsible_channel,
                            num_experts_per_rank,
                            channel_start_offset,
                            channel_end_offset,
                            channel_head_idx,
                            channel_tail_idx,
                            channel_x_buffers,
                            channel_src_idx_buffers,
                            channel_topk_idx_buffers,
                            channel_topk_weights_buffers,
                            channel_x_scales_buffers);
        } else {
            dispatch_receiver(item,
                              warp_in_rank,
                              lane_id,
                              is_rank_leader,
                              shared_polled,
                              shared_total_offset,
                              shared_num_to_recv,
                              shared_barrier_count,
                              shared_barrier_sense,
                              responsible_rank,
                              eu_id,
                              num_channels,
                              responsible_channel,
                              channel_start_offset,
                              channel_end_offset,
                              channel_head_idx,
                              channel_tail_idx,
                              channel_x_buffers,
                              channel_src_idx_buffers,
                              channel_topk_idx_buffers,
                              channel_topk_weights_buffers,
                              channel_x_scales_buffers);
        }
    }

private:
    static inline void packed_ep8_rank_sync(
        sycl::nd_item<1> item, int* shared_barrier_count, int* shared_barrier_sense, int responsible_rank, int& local_sense) {
        auto subgroup = item.get_sub_group();
        sycl::group_barrier(subgroup);
        local_sense ^= 1;

        if (get_lane_id(item) == 0) {
            using local_atomic = sycl::
                atomic_ref<int, sycl::memory_order::seq_cst, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
            local_atomic count(shared_barrier_count[responsible_rank]);
            local_atomic sense(shared_barrier_sense[responsible_rank]);
            const int previous = count.fetch_add(1);
            if (previous == kWarpsPerRank - 1) {
                count.store(0);
                sense.store(local_sense);
            } else {
                while (sense.load() != local_sense) {
                }
            }
        }
        sycl::group_barrier(subgroup);
    }

    void dispatch_sender(sycl::nd_item<1> item,
                         int warp_in_rank,
                         int lane_id,
                         bool is_rank_leader,
                         int* shared_polled,  // SLM[kNumRanks] - unused on sender path beyond signaling, but kept for sync
                         int* shared_pair_token,
                         int* shared_pair_slot,
                         int* shared_barrier_count,
                         int* shared_barrier_sense,
                         int responsible_rank,
                         int eu_id,
                         int num_channels,
                         int responsible_channel,
                         int num_experts_per_rank,
                         Buffer<int>& channel_start_offset,
                         Buffer<int>& channel_end_offset,
                         Buffer<int>& channel_head_idx,
                         Buffer<int>& channel_tail_idx,
                         Buffer<int4>& channel_x_buffers,
                         Buffer<int>& channel_src_idx_buffers,
                         Buffer<topk_idx_t>& channel_topk_idx_buffers,
                         Buffer<float>& channel_topk_weights_buffers,
                         Buffer<float>& channel_x_scales_buffers) const {
        const auto lane_in_warp = get_lane_id(item);  // 0..31 within sub-group
#if defined(DEEPEP_HAVE_NBARRIER)
        // Packed mode needs one barrier ID per responsible rank. Keep each
        // handle as a direct SSA value for IGC NamedBarriersResolution.
        auto* nb0 = named_barrier_init(kWarpsPerRank);
        auto* nb1 = named_barrier_init(kWarpsPerRank);
        auto* nb2 = named_barrier_init(kWarpsPerRank);
        auto* nb3 = named_barrier_init(kWarpsPerRank);
        int rank_barrier_sense = 0;
#define DISPATCH_RANK_SYNC(flags)                                                                                         \
    do {                                                                                                                  \
        if constexpr (kPackedRanks && kNumRanks == 8) {                                                                   \
            packed_ep8_rank_sync(item, shared_barrier_count, shared_barrier_sense, responsible_rank, rank_barrier_sense); \
        } else if constexpr (kPackedRanks) {                                                                              \
            if (responsible_rank == 0)                                                                                    \
                work_group_named_barrier(nb0, flags);                                                                     \
            else if (responsible_rank == 1)                                                                               \
                work_group_named_barrier(nb1, flags);                                                                     \
            else if (responsible_rank == 2)                                                                               \
                work_group_named_barrier(nb2, flags);                                                                     \
            else if (responsible_rank == 3)                                                                               \
                work_group_named_barrier(nb3, flags);                                                                     \
        } else {                                                                                                          \
            work_group_named_barrier(nb0, flags);                                                                         \
        }                                                                                                                 \
    } while (0)
#else
#define DISPATCH_RANK_SYNC(flags) item.barrier(sycl::access::fence_space::global_and_local)
#endif

        const int rank_slm_base = responsible_rank * kCopiesPerRank;

        // Send offset by `-value - 1`, e.g. 0 -> -1, 1 -> -2
        // NOTES: this is for distinguishing zero tokens. Only the rank leader writes.
        if (is_rank_leader) {
            int value = responsible_channel > 0 ? channel_prefix_matrix_[responsible_rank * num_channels + responsible_channel - 1] : 0;
            st_volatile_global(channel_start_offset.buffer(), -value - 1);

            value = channel_prefix_matrix_[responsible_rank * num_channels + responsible_channel];
            st_volatile_global(channel_end_offset.buffer(), -value - 1);
        }

        int token_start_idx, token_end_idx;
        get_channel_task_range(num_tokens_, num_channels, responsible_channel, token_start_idx, token_end_idx);

        int cached_channel_tail_idx = 0;
        for (int64_t token_idx = token_start_idx; token_idx < token_end_idx;) {
            // Check destination queue emptiness - only rank leader polls
            if (is_rank_leader) {
                int loop_count = 0;
                while (true) {
                    int head_idx_value = ld_volatile_global(channel_head_idx.buffer());
                    int num_used_slots = cached_channel_tail_idx - head_idx_value;
                    if (num_recv_buffer_tokens_ - num_used_slots >= num_max_send_tokens_) {
                        break;
                    }
                    loop_count++;
                    if (loop_count > 1000000) {
                        break;
                    }
                }
            }
            // All sub-groups for this rank rendezvous after the leader polls.
            DISPATCH_RANK_SYNC(0x1);

            int chunk_token_idx = 0;
            while (chunk_token_idx < num_max_send_tokens_ && token_idx < token_end_idx) {
                // Scan uniformly and assign one selected token to each
                // independent one-warp copy unit.
                int filled = 0;
                while (filled < kCopiesPerRank && chunk_token_idx + filled < num_max_send_tokens_ && token_idx < token_end_idx) {
                    const auto selected = is_token_in_rank_[token_idx * kNumRanks + responsible_rank];
                    if (is_rank_leader) {
                        send_head_[token_idx * kNumRanks + responsible_rank] = selected ? cached_channel_tail_idx : -1;
                    }
                    if (selected) {
                        if (is_rank_leader) {
                            shared_pair_token[rank_slm_base + filled] = static_cast<int>(token_idx);
                            shared_pair_slot[rank_slm_base + filled] = cached_channel_tail_idx % num_recv_buffer_tokens_;
                        }
                        cached_channel_tail_idx++;
                        filled++;
                    }
                    token_idx++;
                }
                DISPATCH_RANK_SYNC(0x1);

                if (filled == 0) {
                    break;
                }
                chunk_token_idx += filled;

                if (warp_in_rank < filled) {
                    const int token_to_copy = shared_pair_token[rank_slm_base + warp_in_rank];
                    const int dst_slot_idx = shared_pair_slot[rank_slm_base + warp_in_rank];

                    // One 32-lane warp copies one token row.
                    auto shifted_channel_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4_;
                    auto shifted_x = x_ + static_cast<int64_t>(token_to_copy) * hidden_int4_;
                    if constexpr (kPackedRanks) {
                        UNROLLED_WARP_COPY(2, lane_id, hidden_int4_, shifted_channel_x_buffers, shifted_x, ld_nc_global_v, st_na_global_v);
                    } else {
                        UNROLLED_WARP_COPY(5, lane_id, hidden_int4_, shifted_channel_x_buffers, shifted_x, ld_nc_global_v, st_na_global_v);
                    }

                    // The responsible warp also handles that token's metadata.
                    if (lane_in_warp == 0) {
                        st_na_global(channel_src_idx_buffers.buffer() + dst_slot_idx, token_to_copy);
                    }

                    if (topk_idx_ != nullptr && lane_in_warp < num_topk_) {
                        int recv_expert_begin = responsible_rank * num_experts_per_rank;
                        int recv_expert_end = (responsible_rank + 1) * num_experts_per_rank;
                        auto idx_value = topk_idx_[token_to_copy * num_topk_ + lane_in_warp];
                        idx_value = (idx_value >= recv_expert_begin && idx_value < recv_expert_end) ? idx_value - recv_expert_begin : -1;
                        st_na_global(channel_topk_idx_buffers.buffer() + dst_slot_idx * num_topk_ + lane_in_warp, idx_value);

                        auto weight_value = topk_weights_[token_to_copy * num_topk_ + lane_in_warp];
                        weight_value = (idx_value >= 0) ? weight_value : 0.0f;
                        st_na_global(channel_topk_weights_buffers.buffer() + dst_slot_idx * num_topk_ + lane_in_warp, weight_value);
                    }

                    if (x_scales_ != nullptr) {
                        for (int i = lane_in_warp; i < num_scales_; i += 32) {
                            auto offset = token_to_copy * scale_token_stride_ + i * scale_hidden_stride_;
                            st_na_global(channel_x_scales_buffers.buffer() + dst_slot_idx * num_scales_ + i, x_scales_[offset]);
                        }
                    }
                }
            }

            // All threads fence so their cross-GPU writes (data + metadata) are
            // PCIe-visible before the leader publishes the tail. nb.sync() then
            // provides execution-order rendezvous so the leader only writes the
            // tail after every participating warp has retired its fence.
            memory_fence_system();
            DISPATCH_RANK_SYNC(0x3);

            if (is_rank_leader) {
                st_volatile_global(channel_tail_idx.buffer(), cached_channel_tail_idx);
                if constexpr (!kPackedRanks) {
                    memory_fence_system();
                }
            }
        }
#undef DISPATCH_RANK_SYNC
    }

    void dispatch_receiver(sycl::nd_item<1> item,
                           int warp_in_rank,
                           int lane_id,
                           bool is_rank_leader,
                           int* shared_polled,        // SLM[kNumRanks] - shared tail_idx between the 2 warps
                           int* shared_total_offset,  // SLM[kNumRanks]
                           int* shared_num_to_recv,   // SLM[kNumRanks]
                           int* shared_barrier_count,
                           int* shared_barrier_sense,
                           int responsible_rank,
                           int eu_id,
                           int num_channels,
                           int responsible_channel,
                           Buffer<int>& channel_start_offset,
                           Buffer<int>& channel_end_offset,
                           Buffer<int>& channel_head_idx,
                           Buffer<int>& channel_tail_idx,
                           Buffer<int4>& channel_x_buffers,
                           Buffer<int>& channel_src_idx_buffers,
                           Buffer<topk_idx_t>& channel_topk_idx_buffers,
                           Buffer<float>& channel_topk_weights_buffers,
                           Buffer<float>& channel_x_scales_buffers) const {
        const auto lane_in_warp = get_lane_id(item);  // 0..31 within sub-group
#if defined(DEEPEP_HAVE_NBARRIER)
        auto* nb0 = named_barrier_init(kWarpsPerRank);
        auto* nb1 = named_barrier_init(kWarpsPerRank);
        auto* nb2 = named_barrier_init(kWarpsPerRank);
        auto* nb3 = named_barrier_init(kWarpsPerRank);
        int rank_barrier_sense = 0;
#define DISPATCH_RANK_SYNC(flags)                                                                                         \
    do {                                                                                                                  \
        if constexpr (kPackedRanks && kNumRanks == 8) {                                                                   \
            packed_ep8_rank_sync(item, shared_barrier_count, shared_barrier_sense, responsible_rank, rank_barrier_sense); \
        } else if constexpr (kPackedRanks) {                                                                              \
            if (responsible_rank == 0)                                                                                    \
                work_group_named_barrier(nb0, flags);                                                                     \
            else if (responsible_rank == 1)                                                                               \
                work_group_named_barrier(nb1, flags);                                                                     \
            else if (responsible_rank == 2)                                                                               \
                work_group_named_barrier(nb2, flags);                                                                     \
            else if (responsible_rank == 3)                                                                               \
                work_group_named_barrier(nb3, flags);                                                                     \
        } else {                                                                                                          \
            work_group_named_barrier(nb0, flags);                                                                         \
        }                                                                                                                 \
    } while (0)
#else
#define DISPATCH_RANK_SYNC(flags) item.barrier(sycl::access::fence_space::global_and_local)
#endif

        auto rank_prefix_matrix = static_cast<int*>(buffer_ptrs_[rank_]);
        int rank_offset = responsible_rank > 0 ? rank_prefix_matrix[(responsible_rank - 1) * kNumRanks + rank_] : 0;

        int total_offset = 0, num_tokens_to_recv = 0;
        if (is_rank_leader) {
            int loop_count = 0;
            while ((total_offset = ld_volatile_global(channel_start_offset.buffer())) == 0) {
                loop_count++;
                if (loop_count > 1000000) {
                    break;
                }
            }

            loop_count = 0;
            while ((num_tokens_to_recv = ld_volatile_global(channel_end_offset.buffer())) == 0) {
                loop_count++;
                if (loop_count > 1000000) {
                    break;
                }
            }
            total_offset = -total_offset - 1;
            num_tokens_to_recv = -num_tokens_to_recv - 1;

            recv_channel_offset_[responsible_rank * num_channels + responsible_channel] = total_offset;
            num_tokens_to_recv -= total_offset;

            // Publish to SLM so the other warps can pick up the values.
            shared_total_offset[responsible_rank] = total_offset + rank_offset;
            shared_num_to_recv[responsible_rank] = num_tokens_to_recv;
        }
        // All warps of this rank rendezvous, then read shared values from SLM.
        DISPATCH_RANK_SYNC(0x1);
        total_offset = shared_total_offset[responsible_rank];
        num_tokens_to_recv = shared_num_to_recv[responsible_rank];

        // ==================== Data receive loop ====================
        int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;

        while (num_tokens_to_recv > 0) {
            // Wait for new data - rank leader polls
            if (is_rank_leader) {
                int loop_count = 0;
                while (true) {
                    cached_channel_tail_idx = ld_volatile_global(channel_tail_idx.buffer());
                    if (cached_channel_head_idx != cached_channel_tail_idx) {
                        break;
                    }
                    loop_count++;
                    if (loop_count > 1000000) {
                        break;
                    }
                }
                shared_polled[responsible_rank] = cached_channel_tail_idx;
            }
            // All warps wait for the leader's polled value (lives in SLM).
            DISPATCH_RANK_SYNC(0x1);
            cached_channel_tail_idx = shared_polled[responsible_rank];

            int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;

            // If no tokens (timeout case), exit loop
            if (num_recv_tokens <= 0) {
                break;
            }

            // Each warp copies a different token row.
            for (int chunk_base = 0; chunk_base < num_recv_tokens; chunk_base += kCopiesPerRank) {
                const int chunk_idx = chunk_base + warp_in_rank;
                if (chunk_idx >= num_recv_tokens) {
                    continue;
                }
                const int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens_;
                auto shifted_buffer_x_int4 = channel_x_buffers.buffer() + token_idx_in_buffer * hidden_int4_;
                auto shifted_recv_x_int4 = recv_x_ + static_cast<int64_t>(total_offset + chunk_idx) * hidden_int4_;
                if constexpr (kPackedRanks) {
                    UNROLLED_WARP_COPY(
                        2, lane_id, hidden_int4_, shifted_recv_x_int4, shifted_buffer_x_int4, ld_nc_global_v, st_na_global_v);
                } else {
                    UNROLLED_WARP_COPY(
                        5, lane_id, hidden_int4_, shifted_recv_x_int4, shifted_buffer_x_int4, ld_nc_global_v, st_na_global_v);
                }
            }

            // Rank-local warp 0 handles src_idx / topk / x_scales.
            if (warp_in_rank == 0) {
                // Copy src_idx
                for (int chunk_idx = cached_channel_head_idx + lane_in_warp; chunk_idx < cached_channel_tail_idx; chunk_idx += 32) {
                    recv_src_idx_[total_offset + chunk_idx - cached_channel_head_idx] =
                        ld_nc_global(channel_src_idx_buffers.buffer() + chunk_idx % num_recv_buffer_tokens_);
                }

                // Copy topk_idx and topk_weights
                if (recv_topk_idx_ != nullptr) {
                    for (int idx = lane_in_warp; idx < num_recv_tokens * num_topk_; idx += 32) {
                        int chunk_idx = idx / num_topk_, token_topk_idx = idx % num_topk_;
                        int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens_;
                        auto recv_idx = static_cast<int64_t>(total_offset + chunk_idx) * num_topk_ + token_topk_idx;
                        auto buffer_idx = token_idx_in_buffer * num_topk_ + token_topk_idx;
                        recv_topk_idx_[recv_idx] = ld_nc_global(channel_topk_idx_buffers.buffer() + buffer_idx);
                        recv_topk_weights_[recv_idx] = ld_nc_global(channel_topk_weights_buffers.buffer() + buffer_idx);
                    }
                }

                // Copy x_scales
                if (recv_x_scales_ != nullptr) {
                    for (int i = lane_in_warp; i < num_recv_tokens * num_scales_; i += 32) {
                        int chunk_idx = i / num_scales_, scales_idx = i % num_scales_;
                        int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens_;
                        recv_x_scales_[static_cast<int64_t>(total_offset + chunk_idx) * num_scales_ + scales_idx] =
                            ld_nc_global(channel_x_scales_buffers.buffer() + token_idx_in_buffer * num_scales_ + scales_idx);
                    }
                }
            }

            // Move the queue uniformly across all rank-local warps.
            cached_channel_head_idx += num_recv_tokens;
            total_offset += num_recv_tokens;

            // Ensure all warps finished consuming the slots BEFORE the leader
            // publishes the new head (otherwise the sender could overwrite slots
            // that another pair is still reading from). Execution-order rendezvous
            // is sufficient: each warp's loads have already retired into registers
            // by the time it reaches this barrier.
            DISPATCH_RANK_SYNC(0x3);

            if (is_rank_leader) {
                st_volatile_global(channel_head_idx.buffer(), cached_channel_head_idx);
                if constexpr (!kPackedRanks) {
                    memory_fence_system();
                }
            }

            num_tokens_to_recv -= num_recv_tokens;
        }
#undef DISPATCH_RANK_SYNC
    }

    // Member variables
    int4* recv_x_;
    float* recv_x_scales_;
    int* recv_src_idx_;
    topk_idx_t* recv_topk_idx_;
    float* recv_topk_weights_;
    int* recv_channel_offset_;
    int* send_head_;
    const int4* x_;
    const float* x_scales_;
    const topk_idx_t* topk_idx_;
    const float* topk_weights_;
    const bool* is_token_in_rank_;
    const int* channel_prefix_matrix_;
    int num_tokens_;
    int num_worst_tokens_;
    int hidden_int4_;
    int num_topk_;
    int num_experts_;
    int num_scales_;
    int scale_token_stride_;
    int scale_hidden_stride_;
    void** buffer_ptrs_;
    int rank_;
    int num_max_send_tokens_;
    int num_recv_buffer_tokens_;
    int* shared_channel_tail_idx_;
    int* barrier_counters_;
};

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
              sycl::queue& stream,
              int num_eus,
              int num_max_send_tokens,
              int num_recv_buffer_tokens) {
    // EP2, EP4, and EP8 all pack ranks into one 1024-thread work-group. Warp
    // ranges are assigned by destination rank: 16, 8, and 4 warps/rank.

    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_eus % 2 == 0);

#define DISPATCH_LAUNCH_CASE(ranks)                                                                       \
    case ranks: {                                                                                         \
        constexpr int kLaunchThreads = 1024;                                                              \
        sycl::range<1> global_range(num_eus* kLaunchThreads);                                             \
        sycl::range<1> local_range(kLaunchThreads);                                                       \
        stream.submit([&](sycl::handler& cgh) {                                                           \
            sycl::local_accessor<int, 1> shared_polled_acc(sycl::range<1>(ranks), cgh);                   \
            sycl::local_accessor<int, 1> shared_total_offset_acc(sycl::range<1>(ranks), cgh);             \
            sycl::local_accessor<int, 1> shared_num_to_recv_acc(sycl::range<1>(ranks), cgh);              \
            sycl::local_accessor<int, 1> shared_pair_token_acc(sycl::range<1>(kLaunchThreads / 32), cgh); \
            sycl::local_accessor<int, 1> shared_pair_slot_acc(sycl::range<1>(kLaunchThreads / 32), cgh);  \
            sycl::local_accessor<int, 1> shared_barrier_count_acc(sycl::range<1>(ranks), cgh);            \
            sycl::local_accessor<int, 1> shared_barrier_sense_acc(sycl::range<1>(ranks), cgh);            \
            cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) {   \
                DispatchKernel<ranks, kLaunchThreads> kernel(reinterpret_cast<int4*>(recv_x),             \
                                                             recv_x_scales,                               \
                                                             recv_src_idx,                                \
                                                             recv_topk_idx,                               \
                                                             recv_topk_weights,                           \
                                                             recv_channel_offset,                         \
                                                             send_head,                                   \
                                                             reinterpret_cast<const int4*>(x),            \
                                                             x_scales,                                    \
                                                             topk_idx,                                    \
                                                             topk_weights,                                \
                                                             is_token_in_rank,                            \
                                                             channel_prefix_matrix,                       \
                                                             num_tokens,                                  \
                                                             num_worst_tokens,                            \
                                                             hidden_int4,                                 \
                                                             num_topk,                                    \
                                                             num_experts,                                 \
                                                             num_scales,                                  \
                                                             scale_token_stride,                          \
                                                             scale_hidden_stride,                         \
                                                             buffer_ptrs,                                 \
                                                             rank,                                        \
                                                             num_max_send_tokens,                         \
                                                             num_recv_buffer_tokens,                      \
                                                             nullptr,                                     \
                                                             nullptr);                                    \
                kernel(item,                                                                              \
                       shared_polled_acc.get_pointer(),                                                   \
                       shared_total_offset_acc.get_pointer(),                                             \
                       shared_num_to_recv_acc.get_pointer(),                                              \
                       shared_pair_token_acc.get_pointer(),                                               \
                       shared_pair_slot_acc.get_pointer(),                                                \
                       shared_barrier_count_acc.get_pointer(),                                            \
                       shared_barrier_sense_acc.get_pointer());                                           \
            });                                                                                           \
        });                                                                                               \
        break;                                                                                            \
    }

    switch (num_ranks) {
        DISPATCH_LAUNCH_CASE(2);
        DISPATCH_LAUNCH_CASE(4);
        DISPATCH_LAUNCH_CASE(8);
        default:
            EP_HOST_ASSERT(false && "Unsupported number of ranks");
    }

#undef DISPATCH_LAUNCH_CASE
}

template <typename dtype_t, int kNumRanks, int kNumThreads>
class CombineKernel {
public:
    CombineKernel(dtype_t* recv_x,
                  float* recv_topk_weights,
                  const dtype_t* x,
                  const float* topk_weights,
                  const dtype_t* bias_0,
                  const dtype_t* bias_1,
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
                  int num_eus,
                  int num_max_send_tokens,
                  int num_recv_buffer_tokens)
        : recv_x_(recv_x),
          recv_topk_weights_(recv_topk_weights),
          x_(x),
          topk_weights_(topk_weights),
          bias_0_(bias_0),
          bias_1_(bias_1),
          src_idx_(src_idx),
          rank_prefix_matrix_(rank_prefix_matrix),
          channel_prefix_matrix_(channel_prefix_matrix),
          send_head_(send_head),
          num_tokens_(num_tokens),
          num_recv_tokens_(num_recv_tokens),
          hidden_(hidden),
          num_topk_(num_topk),
          buffer_ptrs_(buffer_ptrs),
          rank_(rank),
          num_eus_(num_eus),
          num_max_send_tokens_(num_max_send_tokens),
          num_recv_buffer_tokens_(num_recv_buffer_tokens) {}

    void operator()(sycl::nd_item<1> item,
                    volatile int* warp_channel_head_idx,    // [num_recv_warps][kNumRanks]
                    volatile int* channel_tail_idx_shared,  // [kNumRanks]
                    volatile int* warp_retired,             // [num_recv_warps], cast to int for atomic
                    int* sender_sync_counter                // [kNumRanks] - per-rank monotonic counter for cross-warp sender sync
    ) const {
        constexpr int num_recv_warps = kNumThreads / 32;

        auto sm_id = static_cast<int>(item.get_group(0));
        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto lane_id = thread_id % 32;
        auto warp_id = thread_id / 32;

        const int num_channels = num_eus_ / 2;
        const bool is_sender = (sm_id % 2 == 0);
        const int responsible_channel = sm_id / 2;

        constexpr int kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
        int hidden_int4 = hidden_ * sizeof(dtype_t) / sizeof(int4);
        auto x_int4 = reinterpret_cast<const int4*>(x_);
        auto bias_0_int4 = reinterpret_cast<const int4*>(bias_0_);
        auto bias_1_int4 = reinterpret_cast<const int4*>(bias_1_);
        auto recv_int4 = reinterpret_cast<int4*>(recv_x_);

        if (is_sender) {
            combine_sender(item, num_channels, responsible_channel, hidden_int4, x_int4, sender_sync_counter);
        } else {
            combine_receiver(item,
                             num_channels,
                             responsible_channel,
                             hidden_int4,
                             kDtypePerInt4,
                             x_int4,
                             bias_0_int4,
                             bias_1_int4,
                             recv_int4,
                             warp_channel_head_idx,
                             channel_tail_idx_shared,
                             warp_retired);
        }
    }

private:
    // Sender: send local expert output to each rank's combine buffer
    void combine_sender(sycl::nd_item<1> item,
                        int num_channels,
                        int responsible_channel,
                        int hidden_int4,
                        const int4* x_int4,
                        int* sender_sync_counter) const {
        constexpr int num_send_warps_per_rank = (kNumThreads / 32) / kNumRanks;
        constexpr int num_send_warps = num_send_warps_per_rank * kNumRanks;
        const int num_threads_per_rank = num_send_warps_per_rank * 32;

        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto lane_id = thread_id % 32;
        const int send_warp_id = thread_id / 32;
        // Target rank to send to
        const int send_rank_id = (responsible_channel + send_warp_id) % kNumRanks;
        const int send_warp_id_in_rank = send_warp_id / kNumRanks;
        constexpr int kCopyWarpsPerToken = 3;
        constexpr int num_sender_groups_per_rank = num_send_warps_per_rank / kCopyWarpsPerToken;
        const int sender_group_id = send_warp_id_in_rank / kCopyWarpsPerToken;
        const int copy_warp_id_in_group = send_warp_id_in_rank % kCopyWarpsPerToken;
        const int thread_in_sender_group = copy_warp_id_in_group * 32 + lane_id;

        // Initialize per-rank monotonic sync counter in SLM.
        // Used to rendezvous the `num_send_warps_per_rank` warps targeting the
        // same rank at each chunk boundary (so the leader's tail update happens
        // only after every paired warp has finished its writes).
        if (thread_id < kNumRanks) {
            sender_sync_counter[thread_id] = 0;
        }
        item.barrier(sycl::access::fence_space::local_space);

        // Compute buffer pointer layout
        // In combine phase, sender writes to target rank's buffer
        auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(buffer_ptrs_[send_rank_id]));
        auto num_channels_total = num_channels * kNumRanks;
        auto channel_rank_offset = responsible_channel * kNumRanks + rank_;  // Use own rank to identify source

        // Buffer layout:
        // head_idx: [num_channels * num_ranks]
        // tail_idx: [num_channels * num_ranks]
        // x_buffers: [num_channels * num_ranks * num_recv_buffer_tokens * hidden_int4]
        // src_idx_buffers: [num_channels * num_ranks * num_recv_buffer_tokens]
        // topk_weights_buffers: [num_channels * num_ranks * num_recv_buffer_tokens * num_topk]
        auto channel_head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
        auto channel_x_buffers = Buffer<int4>(ptr,
                                              static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * hidden_int4,
                                              static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * hidden_int4);
        auto channel_src_idx_buffers = Buffer<int>(ptr,
                                                   static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_,
                                                   static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_);
        auto channel_topk_weights_buffers = Buffer<float>(ptr,
                                                          static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * num_topk_,
                                                          static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * num_topk_);

        // Get task range
        // rank_prefix_matrix[send_rank_id * kNumRanks + rank_] is the cumulative token count sent from each rank to send_rank_id
        int rank_offset = send_rank_id > 0 ? rank_prefix_matrix_[(send_rank_id - 1) * kNumRanks + rank_] : 0;
        int num_rank_tokens = rank_prefix_matrix_[send_rank_id * kNumRanks + rank_] - rank_offset;
        int channel_offset = channel_prefix_matrix_[send_rank_id * num_channels + responsible_channel];
        int num_channel_tokens =
            (responsible_channel == num_channels - 1 ? num_rank_tokens
                                                     : channel_prefix_matrix_[send_rank_id * num_channels + responsible_channel + 1]) -
            channel_offset;
        int token_start_idx = rank_offset + channel_offset;
        int token_end_idx = rank_offset + channel_offset + num_channel_tokens;

        // Iterate to send all tokens.
        // `local_round` counts chunks finished by THIS warp; it advances in
        // lockstep with the other warps of the same rank (same start/end/chunk
        // size), and is used as the target value for the per-rank SLM counter.
        int current_channel_tail_idx = 0;
        int local_round = 0;
        for (int64_t token_idx = token_start_idx; token_idx < token_end_idx;) {
            // Check if target queue has enough space
            int num_round_tokens = sycl::min(num_max_send_tokens_, token_end_idx - static_cast<int>(token_idx));

            if (elect_one_sync(item)) {
                while (true) {
                    int num_used_slots = current_channel_tail_idx - ld_volatile_global(channel_head_idx.buffer());
                    if (num_recv_buffer_tokens_ - num_used_slots >= num_round_tokens)
                        break;
                    // Busy-wait until enough space is available
                }
            }
            item.get_sub_group().barrier();

            if constexpr (kNumRanks == 4 && num_send_warps_per_rank % kCopyWarpsPerToken == 0) {
                // Send in chunks. In the 4-rank/24-warp path, each target rank
                // owns 6 sender warps split into 2 three-warp groups. Each group
                // cooperates on one token's hidden copy with a 96-lane copy width.
                for (int i = sender_group_id; i < num_round_tokens; i += num_sender_groups_per_rank) {
                    int dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens_;

                    auto shifted_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
                    auto shifted_x = x_int4 + (token_idx + i) * hidden_int4;
                    UNROLLED_THREEWARP_COPY(
                        5, thread_in_sender_group, hidden_int4, shifted_x_buffers, shifted_x, ld_nc_global_v, st_na_global_v);

                    if (copy_warp_id_in_group == 0 && elect_one_sync(item)) {
                        channel_src_idx_buffers[dst_slot_idx] = src_idx_[token_idx + i];
                    }

                    if (copy_warp_id_in_group == 0 && num_topk_ > 0 && lane_id < num_topk_) {
                        channel_topk_weights_buffers[dst_slot_idx * num_topk_ + lane_id] =
                            topk_weights_[(token_idx + i) * num_topk_ + lane_id];
                    }
                }
            } else {
                for (int i = send_warp_id_in_rank; i < num_round_tokens; i += num_send_warps_per_rank) {
                    int dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens_;

                    auto shifted_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
                    auto shifted_x = x_int4 + (token_idx + i) * hidden_int4;
                    UNROLLED_WARP_COPY(5, lane_id, hidden_int4, shifted_x_buffers, shifted_x, ld_nc_global_v, st_na_global_v);

                    if (elect_one_sync(item)) {
                        channel_src_idx_buffers[dst_slot_idx] = src_idx_[token_idx + i];
                    }

                    if (num_topk_ > 0 && lane_id < num_topk_) {
                        channel_topk_weights_buffers[dst_slot_idx * num_topk_ + lane_id] =
                            topk_weights_[(token_idx + i) * num_topk_ + lane_id];
                    }
                }
            }

            token_idx += num_round_tokens;
            current_channel_tail_idx += num_round_tokens;
            ++local_round;

            // Cross-warp rendezvous within the same send_rank_id group.
            // Each warp's leader contributes +1 to the per-rank monotonic
            // counter, then spins until the counter has accumulated all
            // `num_send_warps_per_rank` contributions for this round. This
            // guarantees every paired warp has retired its writes before the
            // fence + tail update below.
            //
            // Per-rank scope means different ranks never wait on each other,
            // so unequal token counts per rank do not cause deadlock.
            item.get_sub_group().barrier();
            if (elect_one_sync(item)) {
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::work_group, sycl::access::address_space::local_space>
                    counter(sender_sync_counter[send_rank_id]);
                counter.fetch_add(1);
                const int target = local_round * num_send_warps_per_rank;
                while (counter.load(sycl::memory_order::acquire) < target) {
                    // Busy-wait until the other paired warp(s) have arrived.
                }
            }
            item.get_sub_group().barrier();

            // Fence: ensure all st_na_global data is visible to other ranks before writing tail
            memory_fence_system();

            // Update tail index (only the first warp's leader executes)
            if (send_warp_id_in_rank == 0 && elect_one_sync(item)) {
                st_volatile_global(channel_tail_idx.buffer(), current_channel_tail_idx);
            }
        }
    }

    // Receiver: read data from buffer and perform reduction
    void combine_receiver(sycl::nd_item<1> item,
                          int num_channels,
                          int responsible_channel,
                          int hidden_int4,
                          int kDtypePerInt4,
                          const int4* x_int4,
                          const int4* bias_0_int4,
                          const int4* bias_1_int4,
                          int4* recv_int4,
                          volatile int* warp_channel_head_idx,    // [num_recv_warps][kNumRanks]
                          volatile int* channel_tail_idx_shared,  // [kNumRanks]
                          volatile int* warp_retired              // [num_recv_warps]
    ) const {
        constexpr int num_recv_warps = kNumThreads / 32;

        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto lane_id = thread_id % 32;
        auto recv_warp_id = thread_id / 32;

        // Initialize shared memory
        if (thread_id < num_recv_warps) {
            warp_retired[thread_id] = 0;  // false
        }
        if (lane_id < kNumRanks) {
            warp_channel_head_idx[recv_warp_id * kNumRanks + lane_id] = 0;
        }
        if (thread_id < kNumRanks) {
            channel_tail_idx_shared[thread_id] = 0;
        }
        item.barrier(sycl::access::fence_space::local_space);

        // Warp 0 acts as queue head updater
        if (thread_id < 32) {
            // head_idx pointer in this rank's buffer
            int* channel_head_idx_ptr = static_cast<int*>(buffer_ptrs_[rank_]) + responsible_channel * kNumRanks + lane_id;
            // tail_idx follows head_idx
            int* channel_tail_idx_ptr = channel_head_idx_ptr + num_channels * kNumRanks;

            int last_head = 0;
            while (lane_id < kNumRanks) {
                // Check if all reducer warps have finished
                bool retired = true;
                for (int i = 1; i < num_recv_warps; ++i) {
                    if (warp_retired[i] == 0) {
                        retired = false;
                        break;
                    }
                }
                if (retired)
                    break;

                // Update queue tail (read sender-written value from global memory)
                channel_tail_idx_shared[lane_id] = ld_volatile_global(channel_tail_idx_ptr);

                // Compute minimum head across all unfinished warps
                int min_head = std::numeric_limits<int>::max();
                for (int i = 1; i < num_recv_warps; ++i) {
                    if (warp_retired[i] == 0) {
                        int warp_head = warp_channel_head_idx[i * kNumRanks + lane_id];
                        if (warp_head < min_head) {
                            min_head = warp_head;
                        }
                    }
                }

                // Update global head
                if (min_head != std::numeric_limits<int>::max() && min_head > last_head) {
                    st_volatile_global(channel_head_idx_ptr, min_head);
                    last_head = min_head;
                }
            }
        } else {
            // Reducer warps (warp 1 to num_recv_warps-1)
            // Set up buffer pointers for each rank
            Buffer<int4> channel_x_buffers[kNumRanks];
            Buffer<float> channel_topk_weights_buffers[kNumRanks];

            for (int i = 0; i < kNumRanks; ++i) {
                auto channel_rank_offset = responsible_channel * kNumRanks + i;
                auto num_channels_total = num_channels * kNumRanks;
                // Skip head_idx and tail_idx
                auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(buffer_ptrs_[rank_]) + 2 * num_channels * kNumRanks * sizeof(int));

                channel_x_buffers[i] = Buffer<int4>(ptr,
                                                    static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * hidden_int4,
                                                    static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * hidden_int4);

                // Skip x_buffers and src_idx_buffers
                ptr = reinterpret_cast<void*>(static_cast<int8_t*>(ptr) +
                                              static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * sizeof(int));

                channel_topk_weights_buffers[i] =
                    Buffer<float>(ptr,
                                  static_cast<int64_t>(num_channels_total) * num_recv_buffer_tokens_ * num_topk_,
                                  static_cast<int64_t>(channel_rank_offset) * num_recv_buffer_tokens_ * num_topk_);
            }

            // Get channel's token range
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_recv_tokens_, num_channels, responsible_channel, token_start_idx, token_end_idx);

            // Iterate over all tokens (stride by num_recv_warps - 1, since warp 0 is head updater)
            for (int64_t token_idx = token_start_idx + recv_warp_id - 1; token_idx < token_end_idx; token_idx += num_recv_warps - 1) {
                // Read expected position recorded in send_head
                int expected_head = -1;
                if (lane_id < kNumRanks) {
                    expected_head = ld_nc_global(send_head_ + token_idx * kNumRanks + lane_id);
                }

                // Wait for all needed data to arrive
                // When expected_head >= 0, need to wait for corresponding rank's tail to exceed expected_head
                bool any_waiting = true;
                while (any_waiting) {
                    any_waiting = false;
                    // Check if any lane is still waiting
                    if (lane_id < kNumRanks && expected_head >= 0) {
                        if (channel_tail_idx_shared[lane_id] <= expected_head) {
                            any_waiting = true;
                        }
                    }
                    // Sub-group level any_sync
                    any_waiting = sycl::any_of_group(item.get_sub_group(), any_waiting);
                    if (any_waiting) {
                        // Keep waiting
                    }
                }
                item.get_sub_group().barrier();

                // Collect valid ranks and slot indices
                int num_topk_ranks = 0;
                int topk_ranks[kNumRanks];
                int slot_indices[kNumRanks];

                for (int i = 0; i < kNumRanks; ++i) {
                    int expected_head_i = warp_broadcast(expected_head, i, item);
                    if (expected_head_i >= 0) {
                        slot_indices[num_topk_ranks] = expected_head_i % num_recv_buffer_tokens_;
                        topk_ranks[num_topk_ranks++] = i;
                    }
                }

                // Reduce data
                for (int i = lane_id; i < hidden_int4; i += 32) {
                    // Read bias
                    int4 bias_0_value_int4 = (bias_0_int4 != nullptr) ? bias_0_int4[token_idx * hidden_int4 + i] : int4{0, 0, 0, 0};
                    int4 bias_1_value_int4 = (bias_1_int4 != nullptr) ? bias_1_int4[token_idx * hidden_int4 + i] : int4{0, 0, 0, 0};

                    int4 recv_value_int4[kNumRanks];
                    for (int j = 0; j < num_topk_ranks; ++j) {
                        recv_value_int4[j] = ld_nc_global(channel_x_buffers[topk_ranks[j]].buffer() + slot_indices[j] * hidden_int4 + i);
                    }

                    // Reduce bias
                    float values[sizeof(int4) / sizeof(dtype_t)];
                    auto bias_0_values = reinterpret_cast<const dtype_t*>(&bias_0_value_int4);
                    auto bias_1_values = reinterpret_cast<const dtype_t*>(&bias_1_value_int4);
                    constexpr int kDtypePerInt4_local = sizeof(int4) / sizeof(dtype_t);
                    for (int j = 0; j < kDtypePerInt4_local; ++j) {
                        values[j] = static_cast<float>(bias_0_values[j]) + static_cast<float>(bias_1_values[j]);
                    }

                    // Reduce all-to-all results
                    for (int j = 0; j < num_topk_ranks; ++j) {
                        auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4[j]);
                        for (int k = 0; k < kDtypePerInt4_local; ++k) {
                            values[k] += static_cast<float>(recv_value_dtypes[k]);
                        }
                    }

                    // Convert back to dtype_t, use memcpy to avoid strict aliasing violation
                    dtype_t out_bf16[kDtypePerInt4_local];
                    for (int j = 0; j < kDtypePerInt4_local; ++j) {
                        out_bf16[j] = static_cast<dtype_t>(values[j]);
                    }
                    int4 out_int4;
                    __builtin_memcpy(&out_int4, out_bf16, sizeof(int4));

                    recv_int4[token_idx * hidden_int4 + i] = out_int4;
                }

                // Reduce topk_weights
                if (lane_id < num_topk_) {
                    float value = 0;
                    for (int i = 0; i < num_topk_ranks; ++i) {
                        value += ld_nc_global(channel_topk_weights_buffers[topk_ranks[i]].buffer() + slot_indices[i] * num_topk_ + lane_id);
                    }
                    recv_topk_weights_[token_idx * num_topk_ + lane_id] = value;
                }

                if (lane_id < kNumRanks) {
                    warp_channel_head_idx[recv_warp_id * kNumRanks + lane_id] =
                        (expected_head < 0) ? -expected_head - 1 : expected_head + 1;
                }
            }

            // Mark this warp as finished
            item.get_sub_group().barrier();
            if (elect_one_sync(item)) {
                warp_retired[recv_warp_id] = 1;  // true
            }
        }
    }

    // Member variables
    dtype_t* recv_x_;
    float* recv_topk_weights_;
    const dtype_t* x_;
    const float* topk_weights_;
    const dtype_t* bias_0_;
    const dtype_t* bias_1_;
    const int* src_idx_;
    const int* rank_prefix_matrix_;
    const int* channel_prefix_matrix_;
    int* send_head_;
    int num_tokens_;
    int num_recv_tokens_;
    int hidden_;
    int num_topk_;
    void** buffer_ptrs_;
    int rank_;
    int num_eus_;
    int num_max_send_tokens_;
    int num_recv_buffer_tokens_;
};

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
             sycl::queue& stream,
             int num_eus,
             int num_max_send_tokens,
             int num_recv_buffer_tokens) {
    // Validate parameters
    EP_HOST_ASSERT(num_eus % 2 == 0);

// kNumThreads = 24 warps for the default 4-rank tuning path. Each target
// rank gets 6 sender warps (3 two-warp copy pairs), while the receiver side
// keeps one head-updater warp plus 23 reducer warps. Non-4-rank paths keep
// the previous ranks*96 launch shape.
#define COMBINE_LAUNCH_CASE(dtype_t, ranks)                                                                        \
    {                                                                                                              \
        constexpr int kLaunchThreads = (ranks == 4 ? DEEPEP_COMBINE_4RANK_LAUNCH_THREADS : ranks * 96);            \
        constexpr int kLaunchRecvWarps = kLaunchThreads / 32;                                                      \
        sycl::range<1> global_range(num_eus* kLaunchThreads);                                                      \
        sycl::range<1> local_range(kLaunchThreads);                                                                \
        stream.submit([&](sycl::handler& cgh) {                                                                    \
            sycl::local_accessor<int, 1> warp_channel_head_idx_acc(sycl::range<1>(kLaunchRecvWarps * ranks), cgh); \
            sycl::local_accessor<int, 1> channel_tail_idx_acc(sycl::range<1>(ranks), cgh);                         \
            sycl::local_accessor<int, 1> warp_retired_acc(sycl::range<1>(kLaunchRecvWarps), cgh);                  \
            sycl::local_accessor<int, 1> sender_sync_counter_acc(sycl::range<1>(ranks), cgh);                      \
                                                                                                                   \
            cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) {            \
                CombineKernel<dtype_t, ranks, kLaunchThreads> kernel(reinterpret_cast<dtype_t*>(recv_x),           \
                                                                     recv_topk_weights,                            \
                                                                     reinterpret_cast<const dtype_t*>(x),          \
                                                                     topk_weights,                                 \
                                                                     reinterpret_cast<const dtype_t*>(bias_0),     \
                                                                     reinterpret_cast<const dtype_t*>(bias_1),     \
                                                                     src_idx,                                      \
                                                                     rank_prefix_matrix,                           \
                                                                     channel_prefix_matrix,                        \
                                                                     send_head,                                    \
                                                                     num_tokens,                                   \
                                                                     num_recv_tokens,                              \
                                                                     hidden,                                       \
                                                                     num_topk,                                     \
                                                                     buffer_ptrs,                                  \
                                                                     rank,                                         \
                                                                     num_eus,                                      \
                                                                     num_max_send_tokens,                          \
                                                                     num_recv_buffer_tokens);                      \
                kernel(item,                                                                                       \
                       warp_channel_head_idx_acc.get_pointer(),                                                    \
                       channel_tail_idx_acc.get_pointer(),                                                         \
                       warp_retired_acc.get_pointer(),                                                             \
                       sender_sync_counter_acc.get_pointer());                                                     \
            });                                                                                                    \
        });                                                                                                        \
        break;                                                                                                     \
    }

#define COMBINE_RANKS_CASE(dtype_t)                                 \
    switch (num_ranks) {                                            \
        case 2:                                                     \
            COMBINE_LAUNCH_CASE(dtype_t, 2);                        \
        case 4:                                                     \
            COMBINE_LAUNCH_CASE(dtype_t, 4);                        \
        case 8:                                                     \
            COMBINE_LAUNCH_CASE(dtype_t, 8);                        \
        default:                                                    \
            EP_HOST_ASSERT(false && "Unsupported number of ranks"); \
    }

    switch (type) {
        case DataType::kBFloat16:
            COMBINE_RANKS_CASE(sycl::ext::oneapi::bfloat16);
            break;
        case DataType::kInt32:
            COMBINE_RANKS_CASE(int);
            break;
        default:
            EP_HOST_ASSERT(false && "Unsupported data type for combine");
    }

#undef COMBINE_RANKS_CASE
#undef COMBINE_LAUNCH_CASE
}

}  // namespace intranode
}  // namespace deep_ep
