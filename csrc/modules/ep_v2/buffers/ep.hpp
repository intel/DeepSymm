#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include <c10/xpu/XPUStream.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sycl/sycl.hpp>
#include <torch/python.h>

#include "../device/common/compiled.hpp"
#include "../device/common/math.hpp"
#include "../device/layout/ep/direct_ll.hpp"
#include "../device/layout/ep/token.hpp"
#include "../device/layout/ep/workspace.hpp"

#include "base.hpp"
#include "../comm/api.hpp"
#include "../kernels/ep/combine.hpp"
#include "../kernels/ep/direct_ll.hpp"
#include "../kernels/ep/dispatch.hpp"
#include "../runtime/device.hpp"
#include "../utils/event.hpp"
#include "../utils/system.hpp"
#include "../utils/tensor.hpp"

namespace deep_symm::ep_v2::ep {

// EP buffer: one Level Zero allocation `[workspace, buffer]` per rank
class EPBuffer : public BufferBase {
    // Memory layout: [Workspace, buffer]
    // todo: maybe in the future support expert balancing
    int64_t num_buffer_bytes;

    // Host workspace for the CPU-synced receive counts (USM host memory is directly device-accessible)
    void* host_workspace;

    // Tiny shared-memory page (mmap'd fd exchanged in `sync_host_page`) so all intranode ranks agree on the global max
    // token bucket per call without extra distributed collectives, even when per-rank `num_tokens` is ragged
    int host_sync_fd = -1;
    int* host_sync_page = nullptr;
    mutable uint64_t host_sched_seq = 0;

    // Monotonic epoch counter and cached zero-copy double-buffer tensor views for DW-LL
    mutable int direct_ll_epoch = 0;
    // Tracks whether the previous op used the legacy `context->buffer` path (e.g., `dispatch(do_expand=False)` or
    // `combine`). DW-LL kernels have 0 prologue barrier and share `context->buffer`, so on a legacy -> DW-LL transition
    // we issue a one-time cross-rank barrier to guarantee all peers finished reading the legacy staging buffer.
    mutable bool last_op_used_legacy_buffer = false;

    // only used for ll dispatch rank major layout
    struct DirectLLViewCache {
        bool valid = false;
        void* buffer_base = nullptr;
        int num_max_tokens_per_rank = 0;
        int x_cols = 0;
        c10::ScalarType x_dtype = c10::ScalarType::Undefined;
        int num_sf_packs = 0;
        c10::ScalarType sf_dtype = c10::ScalarType::Undefined;
        int num_topk = 0;
        bool has_topk_weights = false;

        torch::Tensor recv_x[2];
        std::optional<torch::Tensor> recv_sf[2];
        torch::Tensor recv_topk_idx[2];
        std::optional<torch::Tensor> recv_topk_weights[2];

        void reset() {
            valid = false;
            for (int b = 0; b < 2; ++b) {
                recv_x[b] = torch::Tensor();
                recv_sf[b].reset();
                recv_topk_idx[b] = torch::Tensor();
                recv_topk_weights[b].reset();
            }
        }
    };
    mutable DirectLLViewCache direct_ll_view_cache;

    bool allow_hybrid_mode;

    bool allow_multiple_reduction;

    bool prefer_overlap_with_compute;

public:
    std::shared_ptr<comm::Context> context;

    // Cross-NUMA forwarding on EP8: dispatch uses direct P2P for `< kNumNumaForwardMinTokens` tokens per rank and partner
    // relay (`r ^ 4`) for `>= kNumNumaForwardMinTokens` tokens per rank; combine always uses partner relay on EP8
    static constexpr int kNumNumaForwardMinTokens = 16;

    // Pure-P2P Direct-Write Low-Latency (DW-LL) auto-routing limits for standard `dispatch(do_expand=True)` / `combine`:
    //   - EP2: enabled whenever `num_max_tokens_per_rank <= 256`.
    //   - EP4: enabled whenever `num_max_tokens_per_rank <= 256` (at >= 384, SLM-pipelined combine saturates PCIe at 39-50 GB/s).
    //   - EP8: enabled whenever `num_max_tokens_per_rank <= 64` (above 64, standard forwarded combine takes over).
    static constexpr int kDirectLLMaxTokens = 64;
    static constexpr int kDirectLLExpMaxTokens = layout::EPSignals::kDirectLLExpMaxTokens;
    static constexpr int kDirectLLEP2MaxTokens = 256;
    static constexpr int kDirectLLEP4MaxTokens = 256;
    static constexpr int kDirectLLEP8MaxTokens = 64;

    static constexpr int next_pow2_tokens(const int& n) {
        int v = 1;
        while (v < n)
            v <<= 1;
        return v;
    }

    static constexpr bool should_use_direct_ll_p2p(const int& num_ranks, const int& num_max_tokens_per_rank) {
        if (num_max_tokens_per_rank <= 0 or num_max_tokens_per_rank > kDirectLLExpMaxTokens)
            return false;
        if (num_ranks == 2)
            return num_max_tokens_per_rank <= kDirectLLEP2MaxTokens;
        if (num_ranks == 4)
            return num_max_tokens_per_rank <= kDirectLLEP4MaxTokens;
        if (num_ranks == 8)
            return num_max_tokens_per_rank <= kDirectLLEP8MaxTokens;
        return false;
    }

    static constexpr bool supports_numa_forward(const int& num_ranks, const int& num_max_tokens_per_rank) {
        return num_ranks == 8 and num_max_tokens_per_rank >= kNumNumaForwardMinTokens;
    }

    static constexpr bool supports_combine_numa_forward(const int& num_ranks) { return num_ranks == 8; }

    static constexpr bool should_numa_forward(const int& num_ranks, const int& num_tokens) {
        return num_ranks == 8 and num_tokens >= kNumNumaForwardMinTokens;
    }

    EPBuffer(const int& rank_idx,
             const int& num_ranks,
             const int64_t& num_buffer_bytes,
             const int64_t& num_lb_buffer_bytes,
             const bool& allow_hybrid_mode,
             const bool& allow_multiple_reduction,
             const bool& prefer_overlap_with_compute,
             const int& num_cpu_timeout_secs,
             const int& num_gpu_timeout_secs,
             const bool& explicitly_destroy)
        : BufferBase(explicitly_destroy),
          num_buffer_bytes(num_buffer_bytes),
          allow_hybrid_mode(allow_hybrid_mode),
          allow_multiple_reduction(allow_multiple_reduction),
          prefer_overlap_with_compute(prefer_overlap_with_compute) {
        EP_HOST_ASSERT(num_buffer_bytes > 0 and num_buffer_bytes % kNumAllocationAlignmentBytes == 0);
        EP_HOST_ASSERT(num_lb_buffer_bytes == 0 and "Load balance is not supported yet");
        EP_HOST_ASSERT(not allow_hybrid_mode and "Hybrid mode is not supported yet");

        // Workspace is aligned to 2 MB so that it sits cleanly at the front of the GPU segment
        const auto num_workspace_bytes = math::align<int64_t>(layout::EPWorkspaceLayout::get_num_bytes(), kNumAllocationAlignmentBytes);

        context = std::make_shared<comm::Context>(num_ranks,
                                                  rank_idx,
                                                  num_workspace_bytes,
                                                  num_buffer_bytes + num_lb_buffer_bytes,
                                                  allow_hybrid_mode,
                                                  num_cpu_timeout_secs,
                                                  num_gpu_timeout_secs);
        main_context = context;
        auto& workspace = *static_cast<layout::EPSignals*>(context->workspace);
        context->set_barrier_signals(&workspace.barrier_signals);

        // Allocate the host workspace
        host_workspace = sycl::malloc_host(layout::EPWorkspaceLayout::get_num_bytes(), c10::xpu::getCurrentXPUStream().queue());
        EP_HOST_ASSERT(host_workspace != nullptr);
        std::memset(host_workspace, 0, layout::EPWorkspaceLayout::get_num_bytes());

        // Rank 0 creates a 4 KB memfd page for zero-overhead intranode collective token-bucket agreement
        if (rank_idx == 0) {
            host_sync_fd = ::memfd_create("deep_ep_v2_sched", MFD_CLOEXEC);
            EP_HOST_ASSERT(host_sync_fd >= 0);
            EP_HOST_ASSERT(::ftruncate(host_sync_fd, 4096) == 0);
            host_sync_page = static_cast<int*>(::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, host_sync_fd, 0));
            EP_HOST_ASSERT(host_sync_page != MAP_FAILED);
            std::memset(host_sync_page, 0, 4096);
        }

        // Peers are opened later by `sync`, after Python exchanges the IPC handles
    }

    ~EPBuffer() noexcept(false) override {
        if (host_sync_page != nullptr and host_sync_page != MAP_FAILED) {
            ::munmap(host_sync_page, 4096);
            host_sync_page = nullptr;
        }
        if (host_sync_fd >= 0) {
            ::close(host_sync_fd);
            host_sync_fd = -1;
        }
        destroy_on_destruction("EP");
    }

    int get_host_sync_fd() const { return host_sync_fd; }

    void sync_host_page(const int& fd) {
        if (context->rank_idx != 0) {
            EP_HOST_ASSERT(fd >= 0);
            host_sync_page = static_cast<int*>(::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
            EP_HOST_ASSERT(host_sync_page != MAP_FAILED);
        }
    }

    // Exchange each rank's local token count through the shared host page and return the global maximum across ranks
    int agree_max_tokens(const int& local_tokens) const {
        if (context->num_ranks <= 1 or host_sync_page == nullptr)
            return local_tokens;
        const uint64_t seq = ++host_sched_seq;
        auto* slots = reinterpret_cast<std::atomic<uint64_t>*>(host_sync_page) + (seq & 1u) * 32;
        const uint64_t packed = (seq << 32) | static_cast<uint32_t>(local_tokens);
        slots[context->rank_idx * 2].store(packed, std::memory_order_release);
        int max_tokens = local_tokens;
        const auto start_time = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < context->num_ranks; ++r) {
            if (r == context->rank_idx)
                continue;
            while (true) {
                const uint64_t peer_val = slots[r * 2].load(std::memory_order_acquire);
                if ((peer_val >> 32) >= seq) {
                    if ((peer_val >> 32) == seq)
                        max_tokens = std::max(max_tokens, static_cast<int>(static_cast<uint32_t>(peer_val)));
                    break;
                }
                const auto now = std::chrono::high_resolution_clock::now();
                if (std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count() > context->num_cpu_timeout_secs)
                    throw EPExceptionWithLineInfo("Host token-bucket sync wait", "timeout");
            }
        }
        return max_tokens;
    }

    std::tuple<pybind11::bytes, int> get_local_ipc_handle() const {
        EP_HOST_ASSERT(not destroyed);
        return context->get_local_ipc_handle();
    }

    void sync(const std::vector<pybind11::bytes>& ipc_handles, const std::vector<int>& ipc_fds) {
        EP_HOST_ASSERT(not destroyed);
        context->open_peer_ipc_handles(ipc_handles, ipc_fds);
    }

    void destroy() override {
        EP_HOST_ASSERT(not destroyed);

        comm::barrier(*context, context->barrier_signals, c10::xpu::getCurrentXPUStream(), context->num_gpu_timeout_cycles, true, true);

        sycl::free(host_workspace, c10::xpu::getCurrentXPUStream().queue());
        if (host_sync_page != nullptr and host_sync_page != MAP_FAILED) {
            ::munmap(host_sync_page, 4096);
            host_sync_page = nullptr;
        }
        if (host_sync_fd >= 0) {
            ::close(host_sync_fd);
            host_sync_fd = -1;
        }

        direct_ll_view_cache.reset();
        context->finalize();

        destroyed = true;
    }

    // fully from upstream ep, should better consideration for our gemm/ep overlapping
    static c10::xpu::XPUStream stream_control_prologue(const std::optional<EventHandle>& previous_event,
                                                       const bool& allocate_on_comm_stream) {
        // `previous_event` means the overlapping compute kernels are launched first, so the memory must not be allocated
        // on the compute stream: allocate on the communication stream
        if (previous_event.has_value())
            EP_HOST_ASSERT(allocate_on_comm_stream);

        // Wait for the previous tasks
        const auto compute_stream = c10::xpu::getCurrentXPUStream();
        const auto comm_stream = comm::get_comm_stream();
        if (previous_event.has_value()) {
            comm::stream_wait(comm_stream, previous_event.value());
        } else {
            comm::stream_wait(comm_stream, compute_stream);
        }

        // Allocate all tensors on the communication stream if set
        // NOTES: do not allocate tensors upfront!
        if (allocate_on_comm_stream)
            c10::xpu::setCurrentXPUStream(comm_stream);
        return compute_stream;
    }

    static std::optional<EventHandle> stream_control_epilogue(const tensor_list_t& tensors,
                                                              const c10::xpu::XPUStream& compute_stream,
                                                              const bool& allocate_on_comm_stream,
                                                              const bool& async_with_compute_stream) {
        // Ensure memory access safety between the two streams
        const auto comm_stream = comm::get_comm_stream();
        std::optional<EventHandle> event;
        if (async_with_compute_stream) {
            event = EventHandle(comm_stream);

            // NOTES: this environment only applies to V2 APIs
            if (get_env<int>("EP_AVOID_RECORD_STREAM", 0)) {
                event->tensors_to_record = tensors;
            } else {
                for (auto& t : tensors)
                    if (t.has_value())
                        t->record_stream(comm_stream);
            }
        } else {
            comm::stream_wait(compute_stream, comm_stream);
        }

        // Switch back to the compute stream
        if (allocate_on_comm_stream)
            c10::xpu::setCurrentXPUStream(compute_stream);
        return event;
    }

    static int64_t get_dispatch_buffer_size(const int& num_max_tokens_per_rank,
                                            const int& num_hidden_bytes,
                                            const int& num_sf_packs,
                                            const int& num_topk,
                                            const int& num_scaleout_ranks,
                                            const int& num_scaleup_ranks,
                                            const bool& is_scaleup_pcie,
                                            const bool& numa_forward) {
        const auto num_ranks = num_scaleup_ranks * num_scaleout_ranks;
        const auto token_layout = layout::get_dispatch_token_layout(num_hidden_bytes, num_sf_packs, num_topk);

        EP_HOST_ASSERT(num_scaleout_ranks == 1 and "Hybrid dispatch is not supported yet");

        // Direct dispatch, plus a staging area (two regions, sliced per channel) for the partner's cross-NUMA tokens
        const auto send_buffer_layout = layout::BufferLayout(token_layout, is_scaleup_pcie ? 0 : 1, num_max_tokens_per_rank);
        const auto recv_buffer_layout = layout::BufferLayout(token_layout, num_ranks + (numa_forward ? 2 : 0), num_max_tokens_per_rank);
        return send_buffer_layout.get_num_bytes() + recv_buffer_layout.get_num_bytes();
    }

    static int64_t get_combine_buffer_size(const int& num_max_tokens_per_rank,
                                           const int& hidden,
                                           const int& num_topk,
                                           const int& num_scaleout_ranks,
                                           const int& num_scaleup_ranks,
                                           const bool& is_scaleup_pcie,
                                           const bool& allow_multiple_reduction,
                                           const bool& numa_forward) {
        const auto num_ranks = num_scaleup_ranks * num_scaleout_ranks;
        const auto token_layout = layout::get_combine_token_layout(hidden, c10::elementSize(torch::kBFloat16), num_topk);

        EP_HOST_ASSERT(num_scaleout_ranks == 1 and "Hybrid combine is not supported yet");

        // Direct combine
        const auto num_tokens_in_layout = allow_multiple_reduction ? std::min(num_ranks, num_topk) : num_topk;
        const auto send_buffer_layout =
            layout::BufferLayout(token_layout,
                                 is_scaleup_pcie ? 0 : num_ranks,
                                 // For single reduction cases, the maximum number of received tokens is
                                 // `num_ranks * num_topk * num_max_tokens_per_rank` (we assume the bad case of `do_expand=True`)
                                 num_max_tokens_per_rank * (allow_multiple_reduction ? 1 : num_topk));
        const auto recv_buffer_layout = layout::BufferLayout(token_layout, num_tokens_in_layout, num_max_tokens_per_rank);
        // Staging area where the partner's cross-NUMA tokens are reduced over this NUMA domain
        const auto staging_buffer_layout = layout::BufferLayout(token_layout, numa_forward ? num_ranks / 2 : 0, num_max_tokens_per_rank);
        return send_buffer_layout.get_num_bytes() + recv_buffer_layout.get_num_bytes() + staging_buffer_layout.get_num_bytes();
    }

    static int64_t calculate_buffer_size(const int& num_ranks,
                                         const int& num_max_tokens_per_rank,
                                         const int& hidden,
                                         int num_topk,
                                         const bool& use_fp8_dispatch,
                                         const bool& allow_hybrid_mode,
                                         const bool& allow_multiple_reduction,
                                         const bool& use_mxfp4_dispatch = false) {
        EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and hidden > 0);
        EP_HOST_ASSERT(not(use_fp8_dispatch and use_mxfp4_dispatch) and "FP8 and MXFP4 dispatch are mutually exclusive");
        EP_HOST_ASSERT(not allow_hybrid_mode and "Hybrid mode is not supported yet");

        // The worst case SF bytes must be less than the main part
        EP_HOST_ASSERT(math::ceil_div(hidden, 32) * sizeof(float) <= hidden);

        // NOTES: there are lots of `kNumTopk <= 32` restrictions, so we use 32 to calculate token size
        num_topk = num_topk == 0 ? 32 : num_topk;

        // Topology: intranode only, every rank is a PCIe peer
        EP_HOST_ASSERT(num_ranks > 0 and num_ranks <= kNumMaxPCIeRanks);
        const auto num_scaleout_ranks = 1, num_scaleup_ranks = num_ranks;
        const auto is_scaleup_pcie = true;

        // Dispatch size
        EP_HOST_ASSERT(not use_mxfp4_dispatch or hidden % 2 == 0);
        const auto num_hidden_bytes = use_mxfp4_dispatch ? (hidden / 2)
            : use_fp8_dispatch                           ? hidden
                                                         : hidden * static_cast<int>(c10::elementSize(torch::kBFloat16));
        // An approximation for number of SF packs:
        // - FP8 keeps upstream's conservative upper bound `ceil_div(hidden, 32)` (block-wise FP8 is 1 FP32/128 ch,
        //   MXFP8 is 1 UE8M0/32 ch = 1 UE8M0x4 pack/128 ch)
        // - MXFP4 is 1 UE8M0/32 ch, packed 4 per `sf_pack_t` (`ue8m0x4`), i.e. `ceil_div(hidden, 128)` packs
        const auto num_sf_packs = use_mxfp4_dispatch ? math::ceil_div(hidden, 128) : use_fp8_dispatch ? math::ceil_div(hidden, 32) : 0;
        const auto num_dispatch_bytes = get_dispatch_buffer_size(num_max_tokens_per_rank,
                                                                 num_hidden_bytes,
                                                                 num_sf_packs,
                                                                 num_topk,
                                                                 num_scaleout_ranks,
                                                                 num_scaleup_ranks,
                                                                 is_scaleup_pcie,
                                                                 supports_numa_forward(num_ranks, num_max_tokens_per_rank));

        // Combine layout
        const auto num_combine_bytes = get_combine_buffer_size(num_max_tokens_per_rank,
                                                               hidden,
                                                               num_topk,
                                                               num_scaleout_ranks,
                                                               num_scaleup_ranks,
                                                               is_scaleup_pcie,
                                                               allow_multiple_reduction,
                                                               supports_combine_numa_forward(num_ranks));

        int64_t required_bytes = std::max(num_dispatch_bytes, num_combine_bytes);
        if (should_use_direct_ll_p2p(num_ranks, num_max_tokens_per_rank)) {
            const auto direct_ll_dispatch_bytes =
                layout::DirectLLExpandedCommLayout(
                    num_ranks, num_max_tokens_per_rank, num_hidden_bytes, num_sf_packs, num_topk, num_ranks, nullptr)
                    .get_total_bytes();
            const auto direct_ll_combine_bytes =
                layout::DirectLLCombineLayout(
                    num_ranks, num_max_tokens_per_rank, hidden * static_cast<int>(sizeof(uint16_t)), nullptr, num_topk)
                    .get_total_bytes();
            required_bytes = std::max({required_bytes, direct_ll_dispatch_bytes, direct_ll_combine_bytes});
        }

        // Return the maximum of those layouts, aligned to 2 MB
        return math::align<int64_t>(required_bytes, kNumAllocationAlignmentBytes);
    }

    pybind11::tuple dispatch(const torch::Tensor& x,
                             const std::optional<torch::Tensor>& sf,
                             const torch::Tensor& topk_idx,
                             const std::optional<torch::Tensor>& topk_weights,
                             const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                             const int& num_max_tokens_per_rank,
                             const int& num_experts,
                             const int& expert_alignment,
                             const int& num_sms,
                             const int& num_qps,
                             const std::optional<EventHandle>& previous_event,
                             const bool& async_with_compute_stream,
                             const bool& allocate_on_comm_stream,
                             const bool& do_cpu_sync,
                             const bool& do_expand,
                             const bool& do_zero_padding,
                             const bool& defer_epilogue) const {
        EP_HOST_ASSERT(not destroyed);
        // TODO: hybrid dispatch (channels, forward metadata) and cached dispatch (reused slot indices)
        EP_HOST_ASSERT(context->num_scaleout_ranks == 1 and "Hybrid dispatch is not supported yet");
        EP_HOST_ASSERT(not do_zero_padding or do_expand);
        EP_HOST_ASSERT(not defer_epilogue or async_with_compute_stream);

        // Check data tensor
        const auto [num_tokens, x_cols] = get_shape<2>(x);
        const auto elem_size = static_cast<int>(x.element_size());
        const bool is_mxfp4 = x.scalar_type() == torch::kFloat4_e2m1fn_x2;
        const int num_hidden_bytes = x_cols * elem_size;
        const int logical_hidden = is_mxfp4 ? (x_cols * 2) : x_cols;
        const auto num_local_experts = num_experts / context->num_ranks;
        EP_HOST_ASSERT(x.is_xpu() and x.is_contiguous());
        EP_HOST_ASSERT(num_hidden_bytes % sizeof(int4_t) == 0);
        EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
        EP_HOST_ASSERT(num_experts % context->num_ranks == 0);

        const int agreed_tokens = context->num_ranks > 1 ? agree_max_tokens(num_tokens) : num_tokens;
        const int ll_bucket = std::min(num_max_tokens_per_rank, next_pow2_tokens(std::max(1, agreed_tokens)));
        if (do_expand and should_use_direct_ll_p2p(context->num_ranks, ll_bucket)) {
            const auto [num_tokens_k, num_topk_k] = get_shape<2>(topk_idx);
            const int sf_packs_k = sf.has_value() ? static_cast<int>(sf->size(1)) : 0;
            const auto comm_layout = layout::DirectLLExpandedCommLayout(
                context->num_ranks, ll_bucket, num_hidden_bytes, sf_packs_k, num_topk_k, num_experts, nullptr);
            if (num_tokens_k == num_tokens and comm_layout.get_total_bytes() <= num_buffer_bytes) {
                const bool use_current_stream = (not previous_event.has_value()) and (not async_with_compute_stream) and
                    (not allocate_on_comm_stream) and (not defer_epilogue);
                if (use_current_stream) {
                    auto ll_res = direct_ll_dispatch_expanded(x,
                                                              sf,
                                                              topk_idx,
                                                              topk_weights,
                                                              cumulative_local_expert_recv_stats,
                                                              ll_bucket,
                                                              num_experts,
                                                              expert_alignment,
                                                              do_cpu_sync,
                                                              do_zero_padding,
                                                              num_sms,
                                                              0,
                                                              num_max_tokens_per_rank);
                    auto packed = pybind11::make_tuple(ll_res[0],
                                                       ll_res[1],
                                                       pybind11::none(),
                                                       ll_res[2],
                                                       ll_res[3],
                                                       ll_res[4],
                                                       ll_res[5],
                                                       ll_res[6],
                                                       ll_res[7],
                                                       ll_res[8],
                                                       ll_res[9],
                                                       ll_res[10],
                                                       ll_res[11],
                                                       ll_res[12]);
                    return pybind11::make_tuple(packed, std::optional<EventHandle>{}, pybind11::none());
                }
                const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);
                const auto comm_stream = comm::get_comm_stream();
                // Scope `StreamGuard` to the DW-LL call so it destructs before `stream_control_epilogue` restores
                // `compute_stream` (otherwise `allocate_on_comm_stream=true` leaks `comm_stream` on return).
                auto ll_res = [&]() {
                    c10::StreamGuard guard(comm_stream);
                    // Let DW-LL pick its own optimal launch geometry when `num_sms == 0`
                    return direct_ll_dispatch_expanded(x,
                                                       sf,
                                                       topk_idx,
                                                       topk_weights,
                                                       cumulative_local_expert_recv_stats,
                                                       ll_bucket,
                                                       num_experts,
                                                       expert_alignment,
                                                       do_cpu_sync,
                                                       do_zero_padding,
                                                       num_sms,
                                                       0,
                                                       num_max_tokens_per_rank);
                }();
                // Re-pack 13-element `direct_ll_dispatch_expanded` tuple into 14-element `dispatch` tuple
                // (inserting `recv_topk_idx = None` at index 2)
                auto packed = pybind11::make_tuple(ll_res[0],
                                                   ll_res[1],
                                                   pybind11::none(),
                                                   ll_res[2],
                                                   ll_res[3],
                                                   ll_res[4],
                                                   ll_res[5],
                                                   ll_res[6],
                                                   ll_res[7],
                                                   ll_res[8],
                                                   ll_res[9],
                                                   ll_res[10],
                                                   ll_res[11],
                                                   ll_res[12]);
                tensor_list_t tensors_to_record = {x,
                                                   sf,
                                                   topk_idx,
                                                   topk_weights,
                                                   cumulative_local_expert_recv_stats,
                                                   ll_res[0].cast<torch::Tensor>(),
                                                   ll_res[1].cast<std::optional<torch::Tensor>>(),
                                                   ll_res[2].cast<std::optional<torch::Tensor>>(),
                                                   ll_res[6].cast<torch::Tensor>(),
                                                   ll_res[7].cast<torch::Tensor>(),
                                                   ll_res[8].cast<torch::Tensor>(),
                                                   ll_res[9].cast<torch::Tensor>(),
                                                   ll_res[10].cast<torch::Tensor>(),
                                                   ll_res[11].cast<torch::Tensor>()};
                if (defer_epilogue) {
                    const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, true);
                    std::function<pybind11::object()> epilogue_hook = [packed = std::move(packed)]() { return packed; };
                    return pybind11::make_tuple(pybind11::none(), event, epilogue_hook);
                }
                const auto event =
                    stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, async_with_compute_stream);
                return pybind11::make_tuple(packed, event, pybind11::none());
            }
        }

        // Check SF: FP32 (or packed UE8M0x4) with FP8 E4M3 or packed MXFP4 data, any strides
        int num_sf_packs = 0, sf_token_stride = 0, sf_hidden_stride = 0;
        void* sf_ptr = nullptr;
        if (sf.has_value()) {
            const auto [num_tokens_, num_sf_packs_] = get_shape<2>(sf.value());
            EP_HOST_ASSERT(num_tokens == num_tokens_ and sf->is_xpu() and sf->element_size() == sizeof(sf_pack_t));
            EP_HOST_ASSERT(x.scalar_type() == torch::kFloat8_e4m3fn or is_mxfp4);
            num_sf_packs = num_sf_packs_;
            sf_ptr = sf->data_ptr();
            sf_token_stride = static_cast<int>(sf->stride(0));
            sf_hidden_stride = static_cast<int>(sf->stride(1));
        } else {
            EP_HOST_ASSERT(x.scalar_type() == torch::kBFloat16);
        }

        // Check top-k indices and the optional weights (optional for training backward)
        const auto [num_tokens_, num_topk] = get_shape<2>(topk_idx);
        EP_HOST_ASSERT(num_tokens == num_tokens_);

        last_op_used_legacy_buffer = true;

        // Collective token bucket across ranks (reuse `agreed_tokens` when `do_cpu_sync`, else `num_max_tokens_per_rank`)
        const int legacy_agreed_tokens = do_cpu_sync ? agreed_tokens : num_max_tokens_per_rank;
        const bool dispatch_forward = should_numa_forward(context->num_ranks, legacy_agreed_tokens);
        const bool emit_forward_metadata = supports_combine_numa_forward(context->num_ranks);
        const int resolved_dispatch_sms = num_sms > 0 ? num_sms : [&]() {
            int sms = -1;
            if (dispatch_forward) {
                if (const int fwd_idx = config::find_forward_config(context->num_scaleup_ranks, logical_hidden, num_experts, num_topk);
                    fwd_idx >= 0)
                    sms = config::get_forward_launch_config(fwd_idx, false, legacy_agreed_tokens).num_sms;
                else if (legacy_agreed_tokens >= 1024)
                    sms = 16;
            }
            if (sms <= 0) {
                const auto kernel = num_sf_packs > 0 ? config::Kernel::DispatchFP8 : config::Kernel::DispatchBF16;
                const int cfg_idx = config::find_config(context->num_scaleup_ranks, logical_hidden, num_experts, num_topk);
                sms = cfg_idx >= 0 ? config::get_tuned_num_sms(cfg_idx, kernel, legacy_agreed_tokens)
                                   : config::get_fallback_num_sms(context->num_scaleup_ranks, kernel, legacy_agreed_tokens);
                EP_HOST_ASSERT(sms > 0 and "Unsupported EP size in csrc/modules/ep_v2/config/ep.hpp");
            }
            return sms;
        }();
        EP_HOST_ASSERT(resolved_dispatch_sms > 0 and resolved_dispatch_sms <= runtime::get_num_xe_cores());
        EP_HOST_ASSERT(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        EP_HOST_ASSERT(topk_idx.is_xpu() and topk_idx.is_contiguous());
        float* topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->sizes() == topk_idx.sizes());
            EP_HOST_ASSERT(topk_weights->is_xpu() and topk_weights->is_contiguous() and topk_weights->scalar_type() == torch::kFloat);
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        // Expert receiving counter, useful for online EP load balance monitoring
        int* cumulative_local_expert_recv_stats_ptr = nullptr;
        if (cumulative_local_expert_recv_stats.has_value()) {
            const auto [num_local_experts_] = get_shape<1>(cumulative_local_expert_recv_stats.value());
            EP_HOST_ASSERT(num_local_experts == num_local_experts_);
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->is_xpu() and cumulative_local_expert_recv_stats->is_contiguous());
            EP_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
            cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
        }

        EP_HOST_ASSERT(get_dispatch_buffer_size(num_max_tokens_per_rank,
                                                num_hidden_bytes,
                                                num_sf_packs,
                                                num_topk,
                                                context->num_scaleout_ranks,
                                                context->num_scaleup_ranks,
                                                context->is_scaleup_pcie,
                                                dispatch_forward) <= num_buffer_bytes);

        // Stream control: all new tensor allocations happen after this
        const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);
        const auto comm_stream = comm::get_comm_stream();
        const auto int_options = torch::TensorOptions().device(x.device()).dtype(torch::kInt);

        // Prefix sum of received tokens per local expert (exclusive for expand mode, inclusive otherwise, see the
        // epilogue), the unaligned per-expert counts (for zero padding), the per-rank prefix sum (the combine handle) and
        // the destination buffer slots
        auto psum_num_recv_tokens_per_expert = torch::empty({num_local_experts + 1}, int_options);
        auto num_unaligned_recv_tokens_per_expert = torch::empty({num_local_experts}, int_options);
        auto psum_num_recv_tokens_per_scaleup_rank = torch::empty({context->num_scaleup_ranks}, int_options);
        auto dst_buffer_slot_idx = torch::empty({num_tokens, num_topk}, int_options);
        // Forwarded tokens for the combine: row 0 holds the count, then `[src token, NUMA domain rank mask, owner lane]`
        auto forward_metadata = torch::empty({emit_forward_metadata ? num_max_tokens_per_rank + 1 : 1, 3}, int_options);

        // Ready and clean the host workspace for this round
        const auto host_workspace_layout =
            layout::EPWorkspaceLayout(host_workspace, context->num_scaleout_ranks, context->num_scaleup_ranks, num_experts);
        std::fill_n(host_workspace_layout.get_scaleup_rank_count_ptr<false>(), context->num_scaleup_ranks, 0);
        std::fill_n(host_workspace_layout.get_scaleup_expert_count_ptr<false>(), num_local_experts, 0);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        launch_dispatch(x.data_ptr(),
                        sf_ptr,
                        topk_idx.data_ptr<topk_idx_t>(),
                        topk_weights_ptr,
                        cumulative_local_expert_recv_stats_ptr,
                        psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                        psum_num_recv_tokens_per_expert.data_ptr<int>(),
                        num_unaligned_recv_tokens_per_expert.data_ptr<int>(),
                        dst_buffer_slot_idx.data_ptr<int>(),
                        emit_forward_metadata ? forward_metadata.data_ptr<int>() : nullptr,
                        num_tokens,
                        num_max_tokens_per_rank,
                        logical_hidden,
                        num_hidden_bytes,
                        num_sf_packs,
                        sf_token_stride,
                        sf_hidden_stride,
                        num_experts,
                        num_topk,
                        expert_alignment,
                        context->get_symm_handle(),
                        context->buffer,
                        context->workspace,
                        host_workspace,
                        context->scaleout_rank_idx,
                        context->scaleup_rank_idx,
                        context->num_scaleout_ranks,
                        context->num_scaleup_ranks,
                        context->is_scaleup_pcie,
                        resolved_dispatch_sms,
                        1,
                        num_qps,
                        context->num_gpu_timeout_cycles,
                        false,
                        do_cpu_sync,
                        comm_stream,
                        agreed_tokens,
                        dispatch_forward);

        tensor_list_t tensors_to_record = {x,
                                           sf,
                                           topk_idx,
                                           topk_weights,
                                           cumulative_local_expert_recv_stats,
                                           psum_num_recv_tokens_per_scaleup_rank,
                                           psum_num_recv_tokens_per_expert,
                                           num_unaligned_recv_tokens_per_expert,
                                           dst_buffer_slot_idx,
                                           forward_metadata};

        // The epilogue (CPU wait, output allocation, copy kernel) can be deferred, so it is a lambda
        auto epilogue = [=, this](const c10::xpu::XPUStream& stream,
                                  const std::optional<std::reference_wrapper<tensor_list_t>>& tensors_to_record_opt) mutable {
            int num_recv_tokens = 0, num_expanded_tokens = 0;
            std::vector<int> num_recv_tokens_per_expert_list;
            if (do_cpu_sync) {
                // Release the GIL: the busy wait for the peers' counts can be long, other Python threads must not stall
                pybind11::gil_scoped_release release;

                // NOTES: the host workspace is written by the GPU, so read it as volatile
                const auto host_rank_counts = static_cast<volatile int64_t*>(host_workspace_layout.get_scaleup_rank_count_ptr<false>());
                const auto host_expert_counts = static_cast<volatile int64_t*>(host_workspace_layout.get_scaleup_expert_count_ptr<false>());
                int rank_idx = 0, expert_idx = 0;
                const auto get_buffer_info = [&]() {
                    std::stringstream ss;
                    ss << "CPU side received count (scaleup: " << context->scaleup_rank_idx << "): ";
                    for (int i = 0; i < context->num_scaleup_ranks; ++i)
                        ss << host_rank_counts[i] << " ";
                    ss << "#";
                    for (int i = 0; i < num_local_experts; ++i)
                        ss << " " << host_expert_counts[i];
                    return ss.str();
                };
                const auto start_cpu_time = std::chrono::high_resolution_clock::now();
                while (true) {
                    bool ready = true;
                    while (rank_idx < context->num_scaleup_ranks and ready) {
                        const auto count = math::encode_decode_positive(static_cast<int>(host_rank_counts[rank_idx]));
                        if ((ready = math::is_decoded_positive_ready(count)))
                            num_recv_tokens += count, ++rank_idx;
                    }
                    while (expert_idx < num_local_experts and ready) {
                        const auto count = math::encode_decode_positive(static_cast<int>(host_expert_counts[expert_idx]));
                        if ((ready = math::is_decoded_positive_ready(count)))
                            num_recv_tokens_per_expert_list.push_back(count), num_expanded_tokens += count, ++expert_idx;
                    }
                    if (ready) {
                        if (get_env<int>("EP_BUFFER_DEBUG"))
                            printf("%s\n", get_buffer_info().c_str());
                        break;
                    }

                    const auto now = std::chrono::high_resolution_clock::now();
                    if (std::chrono::duration_cast<std::chrono::seconds>(now - start_cpu_time).count() > context->num_cpu_timeout_secs)
                        throw EPExceptionWithLineInfo("Dispatch CPU wait", get_buffer_info());
                }
            } else {
                // Without CPU sync, allocate for the worst case
                num_recv_tokens = num_max_tokens_per_rank * context->num_ranks;
                num_expanded_tokens = context->num_ranks * num_max_tokens_per_rank * std::min(num_topk, num_local_experts);
                num_expanded_tokens = math::align(num_expanded_tokens + (expert_alignment - 1) * num_local_experts, expert_alignment);
            }

            // Allocate the received tensors; `recv_src_metadata` holds the source token index, the source rank / top-k
            // slot and the expanded positions (the combine handle)
            const auto num_allocated_tokens = do_expand ? num_expanded_tokens : num_recv_tokens;
            auto recv_x = torch::empty({num_allocated_tokens, x_cols}, x.options());
            auto recv_src_metadata = torch::empty({num_recv_tokens, num_topk + 2}, int_options);
            std::optional<torch::Tensor> recv_sf, recv_topk_idx, recv_topk_weights;
            void* recv_sf_ptr = nullptr;
            topk_idx_t* recv_topk_idx_ptr = nullptr;
            float* recv_topk_weights_ptr = nullptr;
            if (sf.has_value()) {
                recv_sf = torch::empty({num_allocated_tokens, num_sf_packs}, sf->options());
                recv_sf_ptr = recv_sf->data_ptr();
            }
            if (not do_expand) {
                recv_topk_idx = torch::empty({num_allocated_tokens, num_topk}, topk_idx.options());
                recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
            }
            if (topk_weights.has_value()) {
                recv_topk_weights = do_expand ? torch::empty({num_allocated_tokens}, topk_weights->options())
                                              : torch::empty({num_allocated_tokens, num_topk}, topk_weights->options());
                recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
            }

            // Expand mode uses the exclusive part as atomic counters (made inclusive by the epilogue), non-expand mode
            // keeps the inclusive part
            psum_num_recv_tokens_per_expert = do_expand ? psum_num_recv_tokens_per_expert.slice(0, 0, num_local_experts)
                                                        : psum_num_recv_tokens_per_expert.slice(0, 1, num_local_experts + 1);

            const auto epilogue_config = [&]() {
                if (get_env<int>("EP_DISPATCH_EPILOGUE_ROOFLINE", 1)) {
                    // Use local `num_tokens` when `do_cpu_sync=false` (`agreed_tokens` falls back to max buffer capacity).
                    const int est_recv_tokens = do_cpu_sync
                        ? num_recv_tokens
                        : std::min(num_tokens * context->num_scaleup_ranks, num_max_tokens_per_rank * context->num_ranks);
                    const int est_expanded_tokens = do_cpu_sync ? num_expanded_tokens : 0;
                    return config::get_roofline_dispatch_epilogue_config(runtime::get_num_xe_cores(),
                                                                         est_recv_tokens,
                                                                         est_expanded_tokens,
                                                                         num_local_experts,
                                                                         num_topk,
                                                                         context->num_ranks,
                                                                         expert_alignment,
                                                                         num_hidden_bytes,
                                                                         do_expand,
                                                                         do_zero_padding);
                }
                return config::get_tuned_epilogue_config(
                    do_expand ? config::find_config(context->num_scaleup_ranks, logical_hidden, num_experts, num_topk) : -1,
                    num_sf_packs > 0 ? config::Kernel::DispatchFP8 : config::Kernel::DispatchBF16,
                    agreed_tokens,
                    resolved_dispatch_sms,
                    runtime::kNumDispatchEpilogueWarps,
                    do_zero_padding);
            }();
            launch_dispatch_copy_epilogue(context->buffer,
                                          context->workspace,
                                          psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                          psum_num_recv_tokens_per_expert.data_ptr<int>(),
                                          recv_x.data_ptr(),
                                          recv_sf_ptr,
                                          recv_topk_idx_ptr,
                                          recv_topk_weights_ptr,
                                          recv_src_metadata.data_ptr<int>(),
                                          nullptr,
                                          num_unaligned_recv_tokens_per_expert.data_ptr<int>(),
                                          num_recv_tokens,
                                          num_max_tokens_per_rank,
                                          num_hidden_bytes,
                                          num_sf_packs,
                                          num_experts,
                                          num_topk,
                                          expert_alignment,
                                          context->scaleout_rank_idx,
                                          context->scaleup_rank_idx,
                                          context->num_scaleout_ranks,
                                          context->num_scaleup_ranks,
                                          get_env<int>("EP_EPILOGUE_NUM_SMS", epilogue_config.num_sms),
                                          1,
                                          do_expand,
                                          false,
                                          do_zero_padding,
                                          dispatch_forward,
                                          stream,
                                          epilogue_config.num_warps,
                                          x.data_ptr(),
                                          sf_ptr,
                                          topk_idx.data_ptr<topk_idx_t>(),
                                          topk_weights_ptr,
                                          sf_token_stride,
                                          sf_hidden_stride,
                                          epilogue_config.bypass_l2_store);

            if (tensors_to_record_opt.has_value()) {
                auto& tensors = tensors_to_record_opt->get();
                for (const auto& t : {std::optional<torch::Tensor>(recv_x),
                                      recv_sf,
                                      recv_topk_idx,
                                      recv_topk_weights,
                                      std::optional<torch::Tensor>(recv_src_metadata)})
                    tensors.push_back(t);
            }
            return pybind11::make_tuple(recv_x,
                                        recv_sf,
                                        recv_topk_idx,
                                        recv_topk_weights,
                                        num_recv_tokens,
                                        num_expanded_tokens,
                                        num_recv_tokens_per_expert_list,
                                        psum_num_recv_tokens_per_scaleup_rank,
                                        psum_num_recv_tokens_per_expert,
                                        num_unaligned_recv_tokens_per_expert,
                                        recv_src_metadata,
                                        dst_buffer_slot_idx,
                                        forward_metadata,
                                        resolved_dispatch_sms);
        };

        // Deferred epilogue: record the created tensors only and return; the CPU sync is deferred, too
        if (defer_epilogue) {
            const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, true);
            std::function<pybind11::object()> epilogue_hook = [epilogue = std::move(epilogue)]() mutable {
                return epilogue(c10::xpu::getCurrentXPUStream(), std::nullopt);
            };
            return pybind11::make_tuple(pybind11::none(), event, epilogue_hook);
        }

        // Run the epilogue immediately and record all tensors
        auto result = epilogue(comm_stream, std::ref(tensors_to_record));
        const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, async_with_compute_stream);
        return pybind11::make_tuple(result, event, pybind11::none());
    }

    pybind11::tuple combine(const torch::Tensor& x,
                            const std::optional<torch::Tensor>& topk_weights,
                            const std::optional<torch::Tensor>& bias_0,
                            const std::optional<torch::Tensor>& bias_1,
                            const torch::Tensor& src_metadata,
                            const torch::Tensor& combined_topk_idx,
                            const torch::Tensor& psum_num_recv_tokens_per_scaleup_rank,
                            const torch::Tensor& forward_metadata,
                            const int& num_experts,
                            const int& num_max_tokens_per_rank,
                            const int& num_sms,
                            const int& num_qps,
                            const std::optional<EventHandle>& previous_event,
                            const bool& async_with_compute_stream,
                            const bool& allocate_on_comm_stream,
                            const bool& use_expanded_layout,
                            const bool& defer_epilogue,
                            const bool& apply_weights = false) const {
        EP_HOST_ASSERT(not destroyed);
        // TODO: hybrid combine
        EP_HOST_ASSERT(context->num_scaleout_ranks == 1 and "Hybrid combine is not supported yet");
        const bool has_forward_metadata = forward_metadata.size(0) > 1;
        const bool combine_forward = has_forward_metadata and (not use_expanded_layout or allow_multiple_reduction);
        EP_HOST_ASSERT(num_sms >= 0 and num_sms <= runtime::get_num_xe_cores());
        EP_HOST_ASSERT(not defer_epilogue or async_with_compute_stream);
        EP_HOST_ASSERT(not apply_weights or (use_expanded_layout and topk_weights.has_value()));

        // Check data: the expert outputs (expanded rows or compact per-received-token rows) and their optional weights
        const auto [num_tokens, hidden] = get_shape<2>(x);
        EP_HOST_ASSERT(x.is_xpu() and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
        EP_HOST_ASSERT((hidden * x.element_size()) % sizeof(int4_t) == 0);

        // Check the dispatch handle & compute collective token bucket across ranks once
        const auto [num_combined_tokens, num_topk] = get_shape<2>(combined_topk_idx);
        const int agreed_combined_tokens = context->num_ranks > 1 ? agree_max_tokens(num_combined_tokens) : num_combined_tokens;
        const int ll_bucket = std::min(num_max_tokens_per_rank, next_pow2_tokens(std::max(1, agreed_combined_tokens)));

        // Auto-route expanded combine to pure-P2P DW-LL when eligible
        if (use_expanded_layout and allow_multiple_reduction and should_use_direct_ll_p2p(context->num_ranks, ll_bucket)) {
            const int num_hidden_bytes = hidden * static_cast<int>(sizeof(uint16_t));
            const auto combine_layout = layout::DirectLLCombineLayout(
                context->num_ranks, ll_bucket, num_hidden_bytes, nullptr, topk_weights.has_value() ? num_topk : 0);
            if (combine_layout.get_total_bytes() <= num_buffer_bytes) {
                const bool use_current_stream = (not previous_event.has_value()) and (not async_with_compute_stream) and
                    (not allocate_on_comm_stream) and (not defer_epilogue);
                if (use_current_stream) {
                    auto result = direct_ll_combine_expanded(x,
                                                             topk_weights,
                                                             bias_0,
                                                             bias_1,
                                                             src_metadata,
                                                             combined_topk_idx,
                                                             psum_num_recv_tokens_per_scaleup_rank,
                                                             num_experts,
                                                             ll_bucket,
                                                             num_sms,
                                                             0,
                                                             std::nullopt,
                                                             std::nullopt,
                                                             num_max_tokens_per_rank,
                                                             apply_weights);
                    return pybind11::make_tuple(result, std::optional<EventHandle>{}, pybind11::none());
                }
                const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);
                const auto comm_stream = comm::get_comm_stream();
                // Scope `StreamGuard` to the DW-LL call so it destructs before `stream_control_epilogue` restores
                // `compute_stream` (otherwise `allocate_on_comm_stream=true` leaks `comm_stream` on return).
                auto result = [&]() {
                    c10::StreamGuard guard(comm_stream);
                    return direct_ll_combine_expanded(x,
                                                      topk_weights,
                                                      bias_0,
                                                      bias_1,
                                                      src_metadata,
                                                      combined_topk_idx,
                                                      psum_num_recv_tokens_per_scaleup_rank,
                                                      num_experts,
                                                      ll_bucket,
                                                      num_sms,
                                                      0,
                                                      std::nullopt,
                                                      std::nullopt,
                                                      num_max_tokens_per_rank,
                                                      apply_weights);
                }();
                tensor_list_t tensors_to_record = {x,
                                                   topk_weights,
                                                   bias_0,
                                                   bias_1,
                                                   src_metadata,
                                                   combined_topk_idx,
                                                   psum_num_recv_tokens_per_scaleup_rank,
                                                   forward_metadata,
                                                   result[0].cast<torch::Tensor>(),
                                                   result[1].cast<std::optional<torch::Tensor>>()};
                if (defer_epilogue) {
                    const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, true);
                    std::function<pybind11::object()> epilogue_hook = [result = std::move(result)]() { return result; };
                    return pybind11::make_tuple(pybind11::none(), event, epilogue_hook);
                }
                const auto event =
                    stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, async_with_compute_stream);
                return pybind11::make_tuple(result, event, pybind11::none());
            }
        }

        const int resolved_combine_sms = num_sms > 0 ? num_sms : [&]() {
            int sms = -1;
            if (combine_forward) {
                if (const int fwd_idx = config::find_forward_config(context->num_scaleup_ranks, hidden, num_experts, num_topk);
                    fwd_idx >= 0)
                    sms = config::get_forward_launch_config(fwd_idx, true, agreed_combined_tokens).num_sms;
                else if (agreed_combined_tokens >= 1024)
                    sms = 16;
            }
            if (sms <= 0) {
                const int cfg_idx = config::find_config(context->num_scaleup_ranks, hidden, num_experts, num_topk);
                sms = cfg_idx >= 0
                    ? config::get_tuned_num_sms(cfg_idx, config::Kernel::Combine, agreed_combined_tokens)
                    : config::get_fallback_num_sms(context->num_scaleup_ranks, config::Kernel::Combine, agreed_combined_tokens);
                EP_HOST_ASSERT(sms > 0 and "Unsupported EP size in csrc/modules/ep_v2/config/ep.hpp");
            }
            return sms;
        }();
        EP_HOST_ASSERT(resolved_combine_sms > 0 and resolved_combine_sms <= runtime::get_num_xe_cores());
        const auto [num_scaleup_ranks] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
        const auto [num_reduced_tokens, num_topk_p2] = get_shape<2>(src_metadata);
        EP_HOST_ASSERT(use_expanded_layout or num_tokens >= num_reduced_tokens);
        if (topk_weights.has_value()) {
            EP_HOST_ASSERT(topk_weights->is_xpu() and topk_weights->is_contiguous() and topk_weights->scalar_type() == torch::kFloat);
            if (use_expanded_layout) {
                const auto [num_tokens_] = get_shape<1>(topk_weights.value());
                EP_HOST_ASSERT(num_tokens == num_tokens_);
            } else {
                const auto [num_tokens_, num_topk_] = get_shape<2>(topk_weights.value());
                EP_HOST_ASSERT(num_tokens_ >= num_reduced_tokens and num_topk_ == num_topk);
            }
        }
        EP_HOST_ASSERT(combined_topk_idx.is_xpu() and combined_topk_idx.is_contiguous());
        EP_HOST_ASSERT(combined_topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value);
        EP_HOST_ASSERT(num_combined_tokens <= num_max_tokens_per_rank);
        EP_HOST_ASSERT(num_scaleup_ranks == context->num_scaleup_ranks);
        EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.is_xpu() and psum_num_recv_tokens_per_scaleup_rank.is_contiguous());
        EP_HOST_ASSERT(psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(num_topk_p2 == num_topk + 2);
        EP_HOST_ASSERT(src_metadata.is_xpu() and src_metadata.is_contiguous() and src_metadata.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(forward_metadata.is_xpu() and forward_metadata.is_contiguous() and forward_metadata.scalar_type() == torch::kInt);
        EP_HOST_ASSERT(not combine_forward or forward_metadata.size(0) == num_max_tokens_per_rank + 1);

        // Optional final biases, added by the reduce epilogue
        const std::optional<torch::Tensor> biases[2] = {bias_0, bias_1};
        for (const auto& bias : biases) {
            if (bias.has_value()) {
                EP_HOST_ASSERT(bias->dim() == 2 and bias->is_xpu() and bias->is_contiguous() and bias->scalar_type() == x.scalar_type());
                EP_HOST_ASSERT(bias->size(0) == num_combined_tokens and bias->size(1) == hidden);
            }
        }

        // Check buffer size
        EP_HOST_ASSERT(get_combine_buffer_size(num_max_tokens_per_rank,
                                               hidden,
                                               num_topk,
                                               context->num_scaleout_ranks,
                                               context->num_scaleup_ranks,
                                               context->is_scaleup_pcie,
                                               not use_expanded_layout or allow_multiple_reduction,
                                               combine_forward) <= num_buffer_bytes);

        // Stream control: all new tensor allocations happen after this
        const auto compute_stream = stream_control_prologue(previous_event, allocate_on_comm_stream);
        const auto comm_stream = comm::get_comm_stream();

        last_op_used_legacy_buffer = true;

        // Reduce every received token over its local experts and push it into its source rank's receive buffer
        const auto reduce_buffer = launch_combine(x.data_ptr(),
                                                  topk_weights.has_value() ? topk_weights->data_ptr() : nullptr,
                                                  src_metadata.data_ptr<int>(),
                                                  psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                                  combine_forward ? forward_metadata.data_ptr<int>() : nullptr,
                                                  nullptr,
                                                  context->get_symm_handle(),
                                                  context->buffer,
                                                  context->workspace,
                                                  num_reduced_tokens,
                                                  agreed_combined_tokens,
                                                  num_max_tokens_per_rank,
                                                  hidden,
                                                  num_experts,
                                                  num_topk,
                                                  num_qps,
                                                  context->num_gpu_timeout_cycles,
                                                  context->num_scaleout_ranks,
                                                  context->num_scaleup_ranks,
                                                  context->scaleout_rank_idx,
                                                  context->scaleup_rank_idx,
                                                  context->is_scaleup_pcie,
                                                  resolved_combine_sms,
                                                  1,
                                                  use_expanded_layout,
                                                  allow_multiple_reduction,
                                                  apply_weights,
                                                  comm_stream);

        tensor_list_t tensors_to_record = {
            x, topk_weights, bias_0, bias_1, src_metadata, combined_topk_idx, psum_num_recv_tokens_per_scaleup_rank, forward_metadata};

        // The epilogue (output allocation, reduce kernel) can be deferred, so it is a lambda
        auto epilogue = [=, this](const c10::xpu::XPUStream& stream,
                                  const std::optional<std::reference_wrapper<tensor_list_t>>& tensors_to_record_opt) {
            auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
            std::optional<torch::Tensor> combined_topk_weights;
            if (topk_weights.has_value())
                combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());

            const auto epilogue_config = [&]() {
                if (get_env<int>("EP_COMBINE_EPILOGUE_ROOFLINE", 1)) {
                    return config::get_roofline_combine_epilogue_config(runtime::get_num_xe_cores(),
                                                                        num_combined_tokens,
                                                                        hidden,
                                                                        context->num_scaleup_ranks,
                                                                        num_topk,
                                                                        use_expanded_layout,
                                                                        allow_multiple_reduction,
                                                                        combine_forward);
                }
                return config::get_tuned_epilogue_config(config::find_config(context->num_scaleup_ranks, hidden, num_experts, num_topk),
                                                         config::Kernel::Combine,
                                                         num_combined_tokens,
                                                         resolved_combine_sms,
                                                         runtime::kNumCombineEpilogueWarps);
            }();
            launch_combine_reduce_epilogue(
                combined_x.data_ptr(),
                combined_topk_weights.has_value() ? combined_topk_weights->data_ptr<float>() : nullptr,
                combined_topk_idx.data_ptr<topk_idx_t>(),
                num_combined_tokens,
                num_max_tokens_per_rank,
                hidden,
                num_experts,
                num_topk,
                reduce_buffer,
                biases[0].has_value() ? biases[0]->data_ptr() : nullptr,
                biases[1].has_value() ? biases[1]->data_ptr() : nullptr,
                context->num_scaleout_ranks,
                context->num_scaleup_ranks,
                context->scaleout_rank_idx,
                context->scaleup_rank_idx,
                get_env<int>("EP_COMBINE_EPILOGUE_NUM_SMS", get_env<int>("EP_EPILOGUE_NUM_SMS", epilogue_config.num_sms)),
                use_expanded_layout,
                allow_multiple_reduction,
                combine_forward,
                stream,
                epilogue_config.num_warps,
                epilogue_config.bypass_l2_store,
                epilogue_config.split_h);

            if (tensors_to_record_opt.has_value()) {
                tensors_to_record_opt->get().push_back(combined_x);
                tensors_to_record_opt->get().push_back(combined_topk_weights);
            }
            return pybind11::make_tuple(combined_x, combined_topk_weights);
        };

        // Deferred epilogue: record the input tensors only and return
        last_op_used_legacy_buffer = true;
        if (defer_epilogue) {
            const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, true);
            std::function<pybind11::object()> epilogue_hook = [epilogue = std::move(epilogue)]() {
                return epilogue(c10::xpu::getCurrentXPUStream(), std::nullopt);
            };
            return pybind11::make_tuple(pybind11::none(), event, epilogue_hook);
        }

        // Run the epilogue immediately and record all tensors
        auto result = epilogue(comm_stream, std::ref(tensors_to_record));
        const auto event = stream_control_epilogue(tensors_to_record, compute_stream, allocate_on_comm_stream, async_with_compute_stream);
        return pybind11::make_tuple(result, event, pybind11::none());
    }

    // Fused Single-Kernel Expanded Direct-Write Low-Latency (DW-LL) Dispatch:
    //   - aligned with EP v2's `dispatch(do_expand=True)` output layout & `EPHandle` contract
    //   - Single non-cooperative kernel: P2P send + sync + expert count/psum + expanded scatter (+ optional zero padding)
    //   - Supports both `do_cpu_sync=false` (0 CPU sync, worst-case capacity) and `do_cpu_sync=true` (exact sliced views)
    pybind11::tuple direct_ll_dispatch_expanded(const torch::Tensor& x,
                                                const std::optional<torch::Tensor>& sf,
                                                const torch::Tensor& topk_idx,
                                                const std::optional<torch::Tensor>& topk_weights,
                                                const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                                                const int& num_max_tokens_per_rank,
                                                const int& num_experts,
                                                const int& expert_alignment,
                                                const bool& do_cpu_sync,
                                                const bool& do_zero_padding,
                                                const int& num_sms,
                                                const int& num_warps,
                                                const int& meta_token_stride = 0) const {
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= kDirectLLExpMaxTokens);
        EP_HOST_ASSERT(expert_alignment > 0);

        const auto [num_tokens, x_cols] = get_shape<2>(x);
        const auto elem_size = static_cast<int>(x.element_size());
        const bool is_mxfp4 = x.scalar_type() == torch::kFloat4_e2m1fn_x2;
        const int num_hidden_bytes = x_cols * elem_size;
        const int logical_hidden = is_mxfp4 ? (x_cols * 2) : x_cols;
        const int num_local_experts = num_experts / context->num_ranks;

        int num_sf_packs = 0, sf_token_stride = 0, sf_hidden_stride = 0;
        void* sf_ptr = nullptr;
        if (sf.has_value()) {
            num_sf_packs = static_cast<int>(sf->size(1));
            sf_ptr = sf->data_ptr();
            sf_token_stride = static_cast<int>(sf->stride(0));
            sf_hidden_stride = static_cast<int>(sf->stride(1));
        }

        const int num_topk = static_cast<int>(topk_idx.size(1));
        const float* topk_weights_ptr = topk_weights.has_value() ? topk_weights->data_ptr<float>() : nullptr;
        int* cumulative_stats_ptr =
            cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr;

        // Verify symmetric buffer capacity for the AoS double-buffered P2P staging area
        const auto comm_layout = layout::DirectLLExpandedCommLayout(
            context->num_ranks, num_max_tokens_per_rank, num_hidden_bytes, num_sf_packs, num_topk, num_experts, context->buffer);
        EP_HOST_ASSERT(comm_layout.get_total_bytes() <= num_buffer_bytes);

        // Tight worst-case output capacities (allows single-kernel launch without mid-flight CPU sync)
        const int max_recv_tokens = context->num_ranks * num_max_tokens_per_rank;
        const int max_hits = max_recv_tokens * std::min(num_topk, num_local_experts);
        const int max_expanded_tokens =
            math::align(max_hits + std::min(num_local_experts, max_hits) * (expert_alignment - 1), expert_alignment);

        const auto int_options = torch::TensorOptions().device(x.device()).dtype(torch::kInt);
        auto psum_num_recv_tokens_per_scaleup_rank = torch::empty({context->num_scaleup_ranks}, int_options);
        auto psum_num_recv_tokens_per_expert = torch::empty({num_local_experts}, int_options);
        auto num_unaligned_recv_tokens_per_expert = torch::empty({num_local_experts}, int_options);
        auto recv_src_metadata = torch::empty({max_recv_tokens, num_topk + 2}, int_options);
        auto dst_buffer_slot_idx = torch::empty({0}, int_options);
        auto forward_metadata = torch::empty({1, 3}, int_options);

        auto recv_x = torch::empty({max_expanded_tokens, x_cols}, x.options());
        std::optional<torch::Tensor> recv_sf = std::nullopt;
        void* recv_sf_ptr = nullptr;
        if (sf.has_value()) {
            recv_sf = torch::empty({max_expanded_tokens, num_sf_packs}, sf->options());
            recv_sf_ptr = recv_sf->data_ptr();
        }
        std::optional<torch::Tensor> recv_topk_weights = std::nullopt;
        float* recv_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            recv_topk_weights = torch::empty({max_expanded_tokens}, topk_weights->options());
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }

        // Launch geometry defaults:
        //   - When `num_ranks * T <= 32` and `T <= 8`, run on 1 Xe core to hit the zero-global-atomic SLM fast path
        //     (saves ~1-4 us across EP2/EP4/EP8 for small tokens).
        //   - For EP2/EP4 `T >= 16`, pack ~16 warps/SM (8-16 SMs) to cut the two cross-SM rendezvous & L1 evictions.
        //   - For EP8 `T >= 8`, spread across SMs (`2x` SMs for `T in {8, 16}` when `num_hidden_bytes <= 5120`, else `T` SMs).
        const int num_xe_cores = runtime::get_num_xe_cores();
        const int default_tokens_hint = std::max(1, num_max_tokens_per_rank);
        const int total_recv_warps = context->num_ranks * default_tokens_hint;
        int default_sms = 1;
        int default_warps = 1;
        const bool use_single_sm = (total_recv_warps <= runtime::kNumMaxWarpsPerWorkGroup) and
            ((context->num_ranks <= 4 and default_tokens_hint <= 4) or (context->num_ranks <= 2 and default_tokens_hint <= 8) or
             (context->num_ranks == 8 and default_tokens_hint <= 2));
        if (use_single_sm) {
            default_sms = 1;
            const int hidden_blocks = math::ceil_div(num_hidden_bytes / static_cast<int>(sizeof(int4_t)), 32);
            if (context->num_ranks >= 2 and context->num_ranks <= 4 and default_tokens_hint == 1) {
                const int expert_waves = math::ceil_div(num_local_experts, 32);
                default_warps = std::min(runtime::kNumMaxWarpsPerWorkGroup, std::max(4, hidden_blocks + expert_waves));
            } else {
                const int target_sub_warps =
                    std::max(1, std::min(hidden_blocks, runtime::kNumMaxWarpsPerWorkGroup / std::max(1, total_recv_warps)));
                default_warps =
                    std::min(runtime::kNumMaxWarpsPerWorkGroup, std::max(total_recv_warps * target_sub_warps, default_tokens_hint * 4));
            }
        } else if (context->num_ranks <= 4 and default_tokens_hint > 64) {
            // Large token counts (`T > 64` on EP2/EP4):
            //   - EP2 `T <= 256`: 16 SMs x 32 warps/SM (best at T=256)
            //   - EP4 `T <= 512`: all Xe cores (32 SMs) x 32 warps/SM (best at T=256/512)
            //   - `T >= 2048`: 24 SMs x 32 warps/SM (avoids XeLink/L3 contention)
            if (context->num_ranks == 2 and default_tokens_hint <= 256) {
                default_sms = std::min(16, num_xe_cores);
            } else if (default_tokens_hint >= 2048) {
                default_sms = std::min(24, num_xe_cores);
            } else {
                default_sms = num_xe_cores;
            }
            default_warps = std::min(32, runtime::kNumMaxWarpsPerWorkGroup);
        } else if (context->num_ranks == 4 and default_tokens_hint == 8) {
            default_sms = std::min(4, num_xe_cores);
            default_warps = std::min(16, runtime::kNumMaxWarpsPerWorkGroup);
        } else if (context->num_ranks == 4 and default_tokens_hint >= 16 and default_tokens_hint <= 32) {
            default_sms = num_xe_cores;
            default_warps = std::min(default_tokens_hint <= 16 ? 4 : 8, runtime::kNumMaxWarpsPerWorkGroup);
        } else if (context->num_ranks <= 4 and default_tokens_hint >= 16) {
            if (context->num_ranks == 2 and default_tokens_hint == 32) {
                default_sms = num_xe_cores;
                default_warps = std::min(4, runtime::kNumMaxWarpsPerWorkGroup);
            } else if (context->num_ranks == 2 and default_tokens_hint == 16) {
                default_sms = std::min(8, num_xe_cores);
                default_warps = std::min(8, runtime::kNumMaxWarpsPerWorkGroup);
            } else {
                default_sms =
                    std::clamp(math::ceil_div(total_recv_warps, 16), std::min(default_tokens_hint, 8), std::min(num_xe_cores, 16));
                default_warps = std::min(math::ceil_div(total_recv_warps, default_sms), runtime::kNumMaxWarpsPerWorkGroup);
            }
        } else if (context->num_ranks == 8 and default_tokens_hint >= 4 and default_tokens_hint <= 32) {
            default_sms = num_xe_cores;
            int target_w = 8;
            if (default_tokens_hint == 8)
                target_w = 4;
            else if (default_tokens_hint == 32)
                target_w = 16;
            default_warps = std::min(target_w, runtime::kNumMaxWarpsPerWorkGroup);
        } else {
            const bool ep8_split =
                (context->num_ranks >= 8 and (default_tokens_hint == 8 or default_tokens_hint == 16) and num_hidden_bytes <= 5120);
            default_sms = std::min(ep8_split ? (default_tokens_hint * 2) : default_tokens_hint, num_xe_cores);
            default_warps = std::min(math::ceil_div(total_recv_warps, default_sms), runtime::kNumMaxWarpsPerWorkGroup);
        }
        int resolved_sms = num_sms > 0 ? num_sms : default_sms;
        int resolved_warps = num_warps > 0 ? num_warps : default_warps;
        if (const char* env_sms = std::getenv("EP_DIRECT_LL_DISPATCH_SMS"); env_sms != nullptr and env_sms[0] != '\0')
            resolved_sms = std::min(std::atoi(env_sms), num_xe_cores);
        if (const char* env_warps = std::getenv("EP_DIRECT_LL_DISPATCH_WARPS"); env_warps != nullptr and env_warps[0] != '\0')
            resolved_warps = std::min(std::atoi(env_warps), runtime::kNumMaxWarpsPerWorkGroup);
        EP_HOST_ASSERT(resolved_sms > 0 and resolved_sms <= num_xe_cores);
        EP_HOST_ASSERT(resolved_warps > 0 and resolved_warps <= runtime::kNumMaxWarpsPerWorkGroup);

        // Ready and clean packed uint16_t host counts before launching if CPU sync is requested
        const auto host_workspace_layout = layout::EPWorkspaceLayout(host_workspace, 1, context->num_ranks, num_experts);
        if (do_cpu_sync) {
            EP_HOST_ASSERT(max_recv_tokens + 1 <= 65535 and "Packed uint16_t host rank counts overflow");
            EP_HOST_ASSERT(math::align(max_recv_tokens, expert_alignment) + 1 <= 65535 and "Packed uint16_t host expert counts overflow");
            std::fill_n(host_workspace_layout.get_direct_ll_exp_host_rank_counts_ptr(), context->num_ranks, uint16_t{0});
            std::fill_n(host_workspace_layout.get_direct_ll_exp_host_expert_counts_ptr(), num_local_experts, uint16_t{0});
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }

        // Epoch is maintained device-side in `EPSignals::direct_ll_exp_epoch` (graph-replay safe)
        const auto stream = c10::xpu::getCurrentXPUStream();
        if (last_op_used_legacy_buffer) {
            if (context->num_ranks > 1)
                comm::barrier(*context, context->barrier_signals, stream, context->num_gpu_timeout_cycles, true, true);
            last_op_used_legacy_buffer = false;
        }
        launch_direct_ll_dispatch_expanded(x.data_ptr(),
                                           sf_ptr,
                                           static_cast<const topk_idx_t*>(topk_idx.data_ptr()),
                                           topk_weights_ptr,
                                           cumulative_stats_ptr,
                                           psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                           psum_num_recv_tokens_per_expert.data_ptr<int>(),
                                           num_unaligned_recv_tokens_per_expert.data_ptr<int>(),
                                           recv_x.data_ptr(),
                                           recv_sf_ptr,
                                           recv_topk_weights_ptr,
                                           recv_src_metadata.data_ptr<int>(),
                                           num_tokens,
                                           num_max_tokens_per_rank,
                                           meta_token_stride > 0 ? meta_token_stride : num_max_tokens_per_rank,
                                           logical_hidden,
                                           num_hidden_bytes,
                                           num_sf_packs,
                                           sf_token_stride,
                                           sf_hidden_stride,
                                           num_experts,
                                           num_topk,
                                           expert_alignment,
                                           do_zero_padding,
                                           do_cpu_sync,
                                           context->get_symm_handle(),
                                           context->buffer,
                                           context->workspace,
                                           host_workspace,
                                           context->rank_idx,
                                           context->num_ranks,
                                           resolved_sms,
                                           resolved_warps,
                                           context->num_gpu_timeout_cycles,
                                           stream);

        int num_recv_tokens = max_recv_tokens;
        int num_expanded_tokens = max_expanded_tokens;
        std::vector<int> num_recv_tokens_per_expert_list;
        if (do_cpu_sync) {
            num_recv_tokens = 0;
            num_expanded_tokens = 0;
            num_recv_tokens_per_expert_list.reserve(num_local_experts);
            {
                pybind11::gil_scoped_release release;
                const auto* host_rank_counts =
                    static_cast<volatile uint16_t*>(host_workspace_layout.get_direct_ll_exp_host_rank_counts_ptr());
                const auto* host_expert_counts =
                    static_cast<volatile uint16_t*>(host_workspace_layout.get_direct_ll_exp_host_expert_counts_ptr());
                int r_idx = 0, e_idx = 0;
                const auto start_cpu_time = std::chrono::high_resolution_clock::now();
                while (true) {
                    bool ready = true;
                    while (r_idx < context->num_ranks and ready) {
                        const uint16_t v = host_rank_counts[r_idx];
                        if ((ready = (v != 0)))
                            num_recv_tokens += static_cast<int>(v - 1), ++r_idx;
                    }
                    while (e_idx < num_local_experts and ready) {
                        const uint16_t v = host_expert_counts[e_idx];
                        if ((ready = (v != 0))) {
                            const int c = static_cast<int>(v - 1);
                            num_recv_tokens_per_expert_list.push_back(c);
                            num_expanded_tokens += c;
                            ++e_idx;
                        }
                    }
                    if (ready)
                        break;
                    const auto now = std::chrono::high_resolution_clock::now();
                    if (std::chrono::duration_cast<std::chrono::seconds>(now - start_cpu_time).count() > context->num_cpu_timeout_secs)
                        throw EPExceptionWithLineInfo("Expanded DW-LL Dispatch CPU wait", "Timeout");
                }
            }
            recv_x = recv_x.slice(0, 0, num_expanded_tokens);
            if (recv_sf.has_value())
                recv_sf = recv_sf->slice(0, 0, num_expanded_tokens);
            if (recv_topk_weights.has_value())
                recv_topk_weights = recv_topk_weights->slice(0, 0, num_expanded_tokens);
            recv_src_metadata = recv_src_metadata.slice(0, 0, num_recv_tokens);
        }

        return pybind11::make_tuple(recv_x,
                                    recv_sf,
                                    recv_topk_weights,
                                    num_recv_tokens,
                                    num_expanded_tokens,
                                    num_recv_tokens_per_expert_list,
                                    psum_num_recv_tokens_per_scaleup_rank,
                                    psum_num_recv_tokens_per_expert,
                                    num_unaligned_recv_tokens_per_expert,
                                    recv_src_metadata,
                                    dst_buffer_slot_idx,
                                    forward_metadata,
                                    resolved_sms);
    }

    // Fused Single-Kernel Expanded Direct-Write Low-Latency (DW-LL) Combine:
    //   - 100% aligned with EP v2's `combine(..., handle=expanded_handle, topk_weights=expanded_weights, bias=bias)`
    //   - Single non-cooperative kernel: local multi-expert reduction + P2P send + sync + bit-exact source reduction
    pybind11::tuple direct_ll_combine_expanded(const torch::Tensor& x,
                                               const std::optional<torch::Tensor>& topk_weights,
                                               const std::optional<torch::Tensor>& bias_0,
                                               const std::optional<torch::Tensor>& bias_1,
                                               const torch::Tensor& src_metadata,
                                               const torch::Tensor& combined_topk_idx,
                                               const torch::Tensor& psum_num_recv_tokens_per_scaleup_rank,
                                               const int& num_experts,
                                               const int& num_max_tokens_per_rank,
                                               const int& num_sms,
                                               const int& num_warps,
                                               const std::optional<torch::Tensor>& out_opt,
                                               const std::optional<torch::Tensor>& out_topk_weights_opt,
                                               const int& meta_token_stride = 0,
                                               const bool& apply_weights = false) const {
        EP_HOST_ASSERT(not destroyed);
        EP_HOST_ASSERT(context->num_scaleout_ranks == 1 and "Expanded DW-LL combine is intranode PCIe only");
        EP_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_max_tokens_per_rank <= kDirectLLExpMaxTokens and
                       "Expanded DW-LL combine supports num_max_tokens_per_rank <= 1024");
        EP_HOST_ASSERT(not apply_weights or topk_weights.has_value());

        const auto [num_expanded_tokens, hidden] = get_shape<2>(x);
        EP_HOST_ASSERT(x.is_xpu() and x.is_contiguous() and x.scalar_type() == torch::kBFloat16);
        const int num_hidden_bytes = hidden * static_cast<int>(sizeof(uint16_t));
        EP_HOST_ASSERT(num_hidden_bytes % sizeof(int4_t) == 0);
        EP_HOST_ASSERT(num_experts % context->num_ranks == 0);

        const auto [num_tokens, num_topk] = get_shape<2>(combined_topk_idx);
        EP_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
        EP_HOST_ASSERT(combined_topk_idx.is_xpu() and combined_topk_idx.is_contiguous() and
                       combined_topk_idx.element_size() == sizeof(topk_idx_t));

        const auto [num_scaleup_ranks] = get_shape<1>(psum_num_recv_tokens_per_scaleup_rank);
        EP_HOST_ASSERT(num_scaleup_ranks == context->num_scaleup_ranks and psum_num_recv_tokens_per_scaleup_rank.is_xpu() and
                       psum_num_recv_tokens_per_scaleup_rank.is_contiguous() and
                       psum_num_recv_tokens_per_scaleup_rank.scalar_type() == torch::kInt);

        const auto [num_meta_rows, num_topk_p2] = get_shape<2>(src_metadata);
        EP_HOST_ASSERT(num_topk_p2 == num_topk + 2 and src_metadata.is_xpu() and src_metadata.is_contiguous() and
                       src_metadata.scalar_type() == torch::kInt);
        (void)num_meta_rows;

        const float* topk_weights_ptr = nullptr;
        const bool has_topk_weights = topk_weights.has_value();
        if (has_topk_weights) {
            const auto [wt_tokens] = get_shape<1>(topk_weights.value());
            EP_HOST_ASSERT(wt_tokens == num_expanded_tokens and topk_weights->is_xpu() and topk_weights->is_contiguous() and
                           topk_weights->scalar_type() == torch::kFloat32);
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        const void* bias_0_ptr = nullptr;
        if (bias_0.has_value()) {
            EP_HOST_ASSERT(bias_0->dim() == 2 and bias_0->is_xpu() and bias_0->is_contiguous() and
                           bias_0->scalar_type() == torch::kBFloat16 and bias_0->size(0) == num_tokens and bias_0->size(1) == hidden);
            bias_0_ptr = bias_0->data_ptr();
        }
        const void* bias_1_ptr = nullptr;
        if (bias_1.has_value()) {
            EP_HOST_ASSERT(bias_1->dim() == 2 and bias_1->is_xpu() and bias_1->is_contiguous() and
                           bias_1->scalar_type() == torch::kBFloat16 and bias_1->size(0) == num_tokens and bias_1->size(1) == hidden);
            bias_1_ptr = bias_1->data_ptr();
        }

        // Place combine double buffer at the tail of the symmetric buffer (non-overlapping with dispatch at offset 0)
        const auto combine_layout = layout::DirectLLCombineLayout(
            context->num_ranks, num_max_tokens_per_rank, num_hidden_bytes, nullptr, has_topk_weights ? num_topk : 0);
        const int64_t combine_total_bytes = combine_layout.get_total_bytes();
        EP_HOST_ASSERT(combine_total_bytes <= num_buffer_bytes and
                       "EPBuffer is too small for Expanded DW-LL combine double-buffered layout");
        void* combine_buffer_base = static_cast<uint8_t*>(context->buffer) + (num_buffer_bytes - combine_total_bytes);

        // Launch geometry defaults for Expanded DW-LL combine:
        //   - For large hidden (`hidden_blocks > 16`, i.e. H > 4096): prefer `32` warps/token when `32 * T <= num_xe_cores * 16`
        //     (`kMyRedBlocks == 1`, zero GRF spill, 4-warp/item send burst); drop to `8` warps/token above `T = 16`
        //     (avoids the `16 * T` strided `kSendWarpsPerItem == 2` slowdown).
        //   - For smaller hidden (`hidden_blocks <= 16`): `next_pow2(ceil(hidden_blocks / 3))` (`4` for H<=3072, `8` for H<=4096).
        const int num_xe_cores = runtime::get_num_xe_cores();
        const int hidden_blocks = math::ceil_div(num_hidden_bytes / static_cast<int>(sizeof(int4_t)), 32);
        int target_warps_per_token = 1;
        if (hidden_blocks > 16) {
            target_warps_per_token = (32 * num_max_tokens_per_rank <= num_xe_cores * 16) ? 32 : 8;
        } else {
            const int min_warps_per_token = std::max(1, math::ceil_div(hidden_blocks, 3));
            while (target_warps_per_token < min_warps_per_token and target_warps_per_token < 16)
                target_warps_per_token <<= 1;
        }
        const int target_total_warps = target_warps_per_token * num_max_tokens_per_rank;
        int default_sms = std::min(target_total_warps, num_xe_cores);
        int default_warps = std::min(math::ceil_div(target_total_warps, default_sms), 16);
        // Multi-Xe-Core Role-Specialized launch geometry for small remote fan-out (`(R - 1) * T <= 4`):
        // Splits Xe-Cores into `kSendSMs` (Phase A + peer sync) and `kRedSMs` (`t=0` concurrent pre-acc + Phase C).
        // Keeping `1W/SM` whenever reducer (`<= 3` blocks) & sender (`<= 4` blocks) stay register-light avoids GRF spill.
        const int max_remote_items = (context->num_ranks - 1) * num_max_tokens_per_rank;
        if (context->num_ranks >= 2 and context->num_ranks <= 4 and num_max_tokens_per_rank == 1 and
            hidden_blocks <= runtime::kNumMaxWarpsPerWorkGroup) {
            // Single-SM zero-atomic fast path (`kUseEP2T1SingleSM` / `kUseEP4T1SingleSM`): 1 SM x `hidden_blocks` warps
            // eliminates cross-SM `done_sms` atomic, `ready_epoch` poll, and `fence_acquire_tg`.
            default_sms = 1;
            default_warps = std::max(4, hidden_blocks);
        } else if (context->num_ranks == 8 and num_max_tokens_per_rank == 1 and hidden_blocks <= runtime::kNumMaxWarpsPerWorkGroup) {
            default_sms = std::min(8, num_xe_cores);
            default_warps = std::max(4, hidden_blocks);
        } else if (context->num_ranks == 8 and num_max_tokens_per_rank >= 2 and num_max_tokens_per_rank <= 4 and hidden_blocks > 16) {
            default_sms = num_xe_cores;
            default_warps = std::min(32, runtime::kNumMaxWarpsPerWorkGroup);
        } else if ((context->num_ranks == 2 and num_max_tokens_per_rank >= 2 and num_max_tokens_per_rank <= 64) or
                   (context->num_ranks == 4 and num_max_tokens_per_rank >= 2 and
                    ((hidden_blocks > 16 and num_max_tokens_per_rank <= 64) or num_max_tokens_per_rank <= 16))) {
        } else if (context->num_ranks > 1 and max_remote_items <= 4 and num_xe_cores >= 2 * num_max_tokens_per_rank and num_xe_cores >= 4) {
            const int red_sms_per_tok_max = (num_xe_cores / 2) / num_max_tokens_per_rank;
            const int send_sms_avail = num_xe_cores - red_sms_per_tok_max * num_max_tokens_per_rank;
            const bool red_fits_1w = (math::ceil_div(hidden_blocks, red_sms_per_tok_max) <= 3);
            const int send_w_per_item_1w = std::max(1, send_sms_avail / max_remote_items);
            const bool send_fits_1w = (math::ceil_div(hidden_blocks, send_w_per_item_1w) <= 4);
            const int role_warps = (red_fits_1w and send_fits_1w) ? 1 : 2;
            if (math::ceil_div(hidden_blocks, red_sms_per_tok_max * role_warps) <= 3) {
                const int min_red_sms_per_tok = math::ceil_div(hidden_blocks, role_warps);
                const int red_sms_per_tok = std::min(red_sms_per_tok_max, min_red_sms_per_tok);
                const int needed_send_sms = max_remote_items * math::ceil_div(hidden_blocks, role_warps);
                const int send_sms = std::min(num_xe_cores - red_sms_per_tok * num_max_tokens_per_rank, needed_send_sms);
                default_sms = std::max(4, std::min(num_xe_cores, red_sms_per_tok * num_max_tokens_per_rank + send_sms));
                if ((default_sms / 2) / num_max_tokens_per_rank < red_sms_per_tok)
                    default_sms = std::min(num_xe_cores, 2 * red_sms_per_tok * num_max_tokens_per_rank);
                default_warps = role_warps;
            }
        }
        if (context->num_ranks == 4 and num_max_tokens_per_rank >= 256 and num_max_tokens_per_rank <= 512) {
            default_sms = num_xe_cores;
            default_warps = std::min(32, runtime::kNumMaxWarpsPerWorkGroup);
        } else if (context->num_ranks == 2 and num_max_tokens_per_rank == 256) {
            default_sms = num_xe_cores;
            default_warps = std::min(32, runtime::kNumMaxWarpsPerWorkGroup);
        } else if (context->num_ranks == 2 and num_max_tokens_per_rank > 256) {
            default_sms = num_xe_cores;
            default_warps = std::min(8, runtime::kNumMaxWarpsPerWorkGroup);
        }
        int resolved_sms = num_sms > 0 ? num_sms : default_sms;
        int resolved_warps = num_warps > 0 ? num_warps : default_warps;
        if (const char* env_sms = std::getenv("EP_DIRECT_LL_COMBINE_SMS"); env_sms != nullptr and env_sms[0] != '\0')
            resolved_sms = std::min(std::atoi(env_sms), num_xe_cores);
        if (const char* env_warps = std::getenv("EP_DIRECT_LL_COMBINE_WARPS"); env_warps != nullptr and env_warps[0] != '\0')
            resolved_warps = std::min(std::atoi(env_warps), runtime::kNumMaxWarpsPerWorkGroup);
        EP_HOST_ASSERT(resolved_sms > 0 and resolved_sms <= num_xe_cores);
        EP_HOST_ASSERT(resolved_warps > 0 and resolved_warps <= runtime::kNumMaxWarpsPerWorkGroup);

        // Epoch is maintained device-side in `EPSignals::direct_ll_combine_epoch` (graph-replay safe)
        torch::Tensor combined_x;
        if (out_opt.has_value()) {
            combined_x = out_opt.value();
            EP_HOST_ASSERT(combined_x.dim() == 2 and combined_x.is_xpu() and combined_x.is_contiguous() and
                           combined_x.scalar_type() == torch::kBFloat16 and combined_x.size(0) == num_tokens and
                           combined_x.size(1) == hidden);
        } else {
            combined_x = torch::empty({num_tokens, hidden}, x.options());
        }

        std::optional<torch::Tensor> combined_topk_weights = std::nullopt;
        float* combined_topk_weights_ptr = nullptr;
        if (has_topk_weights) {
            if (out_topk_weights_opt.has_value()) {
                combined_topk_weights = out_topk_weights_opt.value();
                EP_HOST_ASSERT(combined_topk_weights->dim() == 2 and combined_topk_weights->is_xpu() and
                               combined_topk_weights->is_contiguous() and combined_topk_weights->scalar_type() == torch::kFloat32 and
                               combined_topk_weights->size(0) == num_tokens and combined_topk_weights->size(1) == num_topk);
            } else {
                combined_topk_weights = torch::empty({num_tokens, num_topk}, topk_weights->options());
            }
            combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
        }

        const auto stream = c10::xpu::getCurrentXPUStream();
        if (last_op_used_legacy_buffer) {
            if (context->num_ranks > 1)
                comm::barrier(*context, context->barrier_signals, stream, context->num_gpu_timeout_cycles, true, true);
            last_op_used_legacy_buffer = false;
        }
        launch_direct_ll_combine_expanded(x.data_ptr(),
                                          topk_weights_ptr,
                                          src_metadata.data_ptr<int>(),
                                          psum_num_recv_tokens_per_scaleup_rank.data_ptr<int>(),
                                          static_cast<const topk_idx_t*>(combined_topk_idx.data_ptr()),
                                          bias_0_ptr,
                                          bias_1_ptr,
                                          combined_x.data_ptr(),
                                          combined_topk_weights_ptr,
                                          num_tokens,
                                          num_max_tokens_per_rank,
                                          meta_token_stride > 0 ? meta_token_stride : num_max_tokens_per_rank,
                                          hidden,
                                          num_experts,
                                          num_topk,
                                          has_topk_weights,
                                          apply_weights,
                                          context->get_symm_handle(),
                                          combine_buffer_base,
                                          context->workspace,
                                          context->rank_idx,
                                          context->num_ranks,
                                          resolved_sms,
                                          resolved_warps,
                                          context->num_gpu_timeout_cycles,
                                          stream);

        return pybind11::make_tuple(combined_x, combined_topk_weights);
    }
};

static void register_apis(pybind11::module_& m) {
    pybind11::class_<EPBuffer, BufferBase>(m, "EPBuffer")
        .def(pybind11::init<int, int, int64_t, int64_t, bool, bool, bool, int, int, bool>())
        .def_readonly("context", &EPBuffer::context)
        .def_static("should_use_direct_ll_p2p",
                    &EPBuffer::should_use_direct_ll_p2p,
                    pybind11::arg("num_ranks"),
                    pybind11::arg("num_max_tokens_per_rank"))
        .def("get_local_ipc_handle", &EPBuffer::get_local_ipc_handle)
        .def("get_host_sync_fd", &EPBuffer::get_host_sync_fd)
        .def("sync", &EPBuffer::sync)
        .def("sync_host_page", &EPBuffer::sync_host_page)
        .def("dispatch", &EPBuffer::dispatch)
        .def("combine", &EPBuffer::combine)
        .def("direct_ll_dispatch_expanded",
             &EPBuffer::direct_ll_dispatch_expanded,
             pybind11::arg("x"),
             pybind11::arg("sf") = pybind11::none(),
             pybind11::arg("topk_idx"),
             pybind11::arg("topk_weights") = pybind11::none(),
             pybind11::arg("cumulative_local_expert_recv_stats") = pybind11::none(),
             pybind11::arg("num_max_tokens_per_rank"),
             pybind11::arg("num_experts"),
             pybind11::arg("expert_alignment") = 1,
             pybind11::arg("do_cpu_sync") = false,
             pybind11::arg("do_zero_padding") = false,
             pybind11::arg("num_sms") = 0,
             pybind11::arg("num_warps") = 0,
             pybind11::arg("meta_token_stride") = 0)
        .def("direct_ll_combine_expanded",
             &EPBuffer::direct_ll_combine_expanded,
             pybind11::arg("x"),
             pybind11::arg("topk_weights") = pybind11::none(),
             pybind11::arg("bias_0") = pybind11::none(),
             pybind11::arg("bias_1") = pybind11::none(),
             pybind11::arg("src_metadata"),
             pybind11::arg("combined_topk_idx"),
             pybind11::arg("psum_num_recv_tokens_per_scaleup_rank"),
             pybind11::arg("num_experts"),
             pybind11::arg("num_max_tokens_per_rank"),
             pybind11::arg("num_sms") = 0,
             pybind11::arg("num_warps") = 0,
             pybind11::arg("out") = pybind11::none(),
             pybind11::arg("out_topk_weights") = pybind11::none(),
             pybind11::arg("meta_token_stride") = 0,
             pybind11::arg("apply_weights") = false);
    m.def("calculate_ep_buffer_size",
          &EPBuffer::calculate_buffer_size,
          pybind11::arg("num_ranks"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("hidden"),
          pybind11::arg("num_topk"),
          pybind11::arg("use_fp8_dispatch"),
          pybind11::arg("allow_hybrid_mode"),
          pybind11::arg("allow_multiple_reduction"),
          pybind11::arg("use_mxfp4_dispatch") = false);
    m.def("get_ep_buffer_alignment", [=]() { return kNumAllocationAlignmentBytes; });
}

}  // namespace deep_symm::ep_v2::ep
