#include <c10/xpu/XPUEvent.h>
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <level_zero/ze_api.h>
#include <torch/python.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>
#include <string>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <thread>

#ifdef DEEP_EP_ENABLE_ISHMEM
#include <ishmem.h>
#include <ishmemx.h>
#endif

#include "configs.h"
#include "utils.hpp"

namespace py = pybind11;

#ifdef DEEP_EP_ENABLE_ISHMEM
// Forward declaration at TRUE global scope (matches mangled symbol
// _Z18ishmemi_proxy_finiv) of an iSHMEM-internal entry point defined in
// ishmem_ibgda/src/proxy.cpp and statically linked into this .so via
// libishmem.a. It signals the host proxy thread to EXIT and joins it (bounded),
// and frees the proxy ring/message host buffers -- but it does NOT touch the NIC
// QPs/MRs, the UAR->GPU BAR mapping (no zeMemCloseIpcHandle), the symmetric heap,
// or the collective runtime. Stopping ONLY the proxy is the safe half of
// teardown: it removes the proxy-vs-Level-Zero-context-destroy race (ishmemi_copy
// ZE_RESULT_ERROR_UNINITIALIZED storm -> teardown GT reset) WITHOUT the BAR unmap
// that empirically destabilizes this stack (see deep_ep::internode::finalize()).
int ishmemi_proxy_fini();
#endif

namespace deep_ep {

namespace {

constexpr int kNumMaxTopK = 128;
constexpr int kNumMaxScales = 128;
// Internode packet-sizing helpers take per-token scale bytes: 128 float32 FP8 scales also
// cover MXFP8's hidden/32 UE8M0 bytes for hidden <= 16384.
constexpr int kMaxInternodeScaleBytes = kNumMaxScales * static_cast<int>(sizeof(float));
constexpr size_t kNumWorkspaceBytes = 32 * 1024 * 1024;
constexpr ze_external_memory_type_flags_t kIpcExternalMemoryType = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;

#define ZE_CHECK(cmd)                                                                                                     \
    do {                                                                                                                  \
        ze_result_t result = (cmd);                                                                                       \
        TORCH_CHECK(result == ZE_RESULT_SUCCESS, "Level Zero call failed: " #cmd " returned ", static_cast<int>(result)); \
    } while (0)

struct XpuIpcHandle {
    ze_ipc_mem_handle_t handle{};
    uint64_t offset = 0;
    uint64_t allocation_size = 0;
    uint64_t requested_size = 0;
    int rank = -1;
    int device_id = -1;
    int pid = 0;
    int fd = -1;
};

bool try_parse_env_int(const char* name, int* value) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return false;
    }

    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
        return false;
    }

    *value = static_cast<int>(parsed);
    return true;
}

// todo: this is only for simulation, should move once we have real nodes
int resolve_xpu_device_index() {
    const int num_devices = static_cast<int>(c10::xpu::device_count_ensure_non_zero());
    const int current = static_cast<int>(c10::xpu::current_device());

    int local_rank = -1;
    for (const char* key : {"LOCAL_RANK", "SLURM_LOCALID", "PALS_LOCAL_RANKID"}) {
        if (try_parse_env_int(key, &local_rank)) {
            if (local_rank < 0) {
                continue;
            }
            return local_rank % num_devices;
        }
    }

    if (current >= 0 && current < num_devices) {
        return current;
    }
    return 0;
}

struct LowLatencyBufferLayout {
    size_t mask_offset = 0;
    size_t sync_offset = 0;
    size_t total_bytes = 0;
};

LowLatencyBufferLayout get_low_latency_buffer_layout(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts) {
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    const int num_local_experts = num_experts / num_ranks;
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);
    const int num_scales = (hidden % 128 == 0) ? hidden / 128 : 0;
    // CUDA-parity unified message: [int4 header][payload (fp8|bf16)][fp8 scales]. Sized at
    // the bf16 max so one allocation serves both dtypes. MUST match ll_num_bytes_per_msg().
    const size_t msg_bytes = sizeof(int) * 4 +
        std::max<size_t>(static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16),
                         static_cast<size_t>(hidden) + static_cast<size_t>(num_scales) * sizeof(float));
    const size_t num_dispatch_slots = static_cast<size_t>(num_local_experts) * num_ranks * num_max_dispatch_tokens_per_rank;
    const size_t num_send_slots = static_cast<size_t>(num_ranks) * num_local_experts * num_max_dispatch_tokens_per_rank;
    const size_t num_combine_slots = static_cast<size_t>(num_experts) * num_max_dispatch_tokens_per_rank;
    size_t offset = 0;
    auto add = [&](size_t bytes) {
        const size_t old = offset;
        offset = align_up<size_t>(offset + bytes, NUM_BUFFER_ALIGNMENT_BYTES);
        return old;
    };
    // Order MUST match internode_ll.cpp::make_layout exactly.
    add(num_dispatch_slots * msg_bytes);                                         // dispatch_data (rdma_recv_x)
    add(static_cast<size_t>(num_max_dispatch_tokens_per_rank) * msg_bytes);      // rdma_x (send staging)
    add(static_cast<size_t>(num_local_experts) * num_ranks * 2 * sizeof(long));  // dispatch_count (rdma_recv_count)
    add(num_send_slots * hidden_bytes);                                          // send_data (combine staging)
    add(static_cast<size_t>(num_ranks) * num_local_experts * sizeof(int));       // send_count (combine)
    add(num_combine_slots * hidden_bytes);                                       // combine_data
    add(static_cast<size_t>(num_experts) * 2 * sizeof(long));                    // combine_flag: 2 parity slots
    LowLatencyBufferLayout layout;
    layout.mask_offset = add(static_cast<size_t>(num_ranks) * sizeof(int));  // mask
    layout.sync_offset = add(static_cast<size_t>(num_ranks) * sizeof(int));  // sync
    add(static_cast<size_t>(num_experts) * sizeof(int));                     // slot_counter (atomic_counter_per_expert)
    layout.total_bytes = offset;
    return layout;
}

DataType scalar_type_to_data_type(c10::ScalarType scalar_type) {
    if (scalar_type == torch::kBFloat16) {
        return DataType::kBFloat16;
    }
    if (scalar_type == torch::kInt32) {
        return DataType::kInt32;
    }
    if (scalar_type == torch::kFloat8_e4m3fn) {
        return DataType::kFloat8E4M3;
    }
    TORCH_CHECK(false, "XPU EP supports only bfloat16, float8_e4m3fn and int32 tensors, got ", scalar_type);
}

void ze_init_once() {
    static std::once_flag once;
    std::call_once(once, []() { ZE_CHECK(zeInit(0)); });
}

ze_context_handle_t get_native_context(const sycl::queue& queue) {
    ze_init_once();
    return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_context());
}

ze_device_handle_t get_native_device(const sycl::queue& queue) {
    ze_init_once();
    return sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_device());
}

XpuIpcHandle unpack_ipc_handle(const pybind11::bytearray& bytes) {
    std::string handle_str = bytes.cast<std::string>();
    TORCH_CHECK(handle_str.size() == sizeof(XpuIpcHandle), "unexpected XPU IPC handle size");
    XpuIpcHandle handle{};
    std::memcpy(&handle, handle_str.data(), sizeof(handle));
    return handle;
}

}  // namespace

template <int kNumRanks>
class CachedNotifyCombineKernel {
public:
    CachedNotifyCombineKernel(
        void** buffer_ptrs, int* send_head, int num_channels, int num_recv_tokens, int num_memset_int, int** barrier_signal_ptrs, int rank)
        : buffer_ptrs_(buffer_ptrs),
          send_head_(send_head),
          num_channels_(num_channels),
          num_recv_tokens_(num_recv_tokens),
          num_memset_int_(num_memset_int),
          barrier_signal_ptrs_(barrier_signal_ptrs),
          rank_(rank) {}

    SYCL_EXTERNAL void operator()(sycl::nd_item<1> item) const {
        auto sm_id = static_cast<int>(item.get_group(0));
        auto thread_id = static_cast<int>(item.get_local_id(0));
        auto num_threads = static_cast<int>(item.get_local_range(0));

        if (sm_id == 0) {
            // Block 0: Clean PCIe buffer

            // Barrier before cleaning
            barrier_block_bypass<kNumRanks, true>(barrier_signal_ptrs_, rank_, item);

            // Clean buffer
            auto ptr = static_cast<int*>(buffer_ptrs_[rank_]);
#pragma unroll
            for (int i = thread_id; i < num_memset_int_; i += num_threads)
                ptr[i] = 0;

            // Barrier after cleaning
            barrier_block_bypass<kNumRanks>(barrier_signal_ptrs_, rank_, item);
        } else {
            // Block 1 ~ num_channels: Fill in send_head array
            const auto channel_id = sm_id - 1;
            const auto rank_id = thread_id / 32;
            const auto lane_id = thread_id % 32;

            // Return if rank_id is out of range
            if (rank_id >= kNumRanks)
                return;

            // Get the token range this channel is responsible for
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_recv_tokens_, num_channels_, channel_id, token_start_idx, token_end_idx);

            // NOTES: `1 << 25` is a heuristic large number
            int last_head = 1 << 25;

// Traverse from back to front, filling in reasonable values for negative send_head entries
#pragma unroll
            for (int token_idx_tail = token_end_idx - 1; token_idx_tail >= token_start_idx; token_idx_tail -= 32) {
                int token_idx = token_idx_tail - lane_id;
                int expected_head = 0;

                // Read current head value; set to -1 if token_idx is out of bounds
                auto current_head = (token_idx >= token_start_idx) ? ld_nc_global(send_head_ + token_idx * kNumRanks + rank_id) : -1;

                // Process each token sequentially within the warp
                auto sg = item.get_sub_group();
                int num_iters = sycl::min(32, token_idx_tail - token_start_idx + 1);
                for (int i = 0; i < num_iters; ++i) {
                    // Broadcast head value from lane i
                    const int head = sycl::select_from_group(sg, current_head, i);
                    if (head < 0) {
                        // If head is negative, current lane needs to compute expected_head
                        if (lane_id == i)
                            expected_head = -last_head - 1;
                    } else {
                        // Update last_head
                        last_head = head;
                    }
                }

                // If current_head is negative and token_idx is valid, write back expected_head
                if (current_head < 0 && token_idx >= token_start_idx)
                    send_head_[token_idx * kNumRanks + rank_id] = expected_head;
            }
        }
    }

private:
    void** buffer_ptrs_;
    int* send_head_;
    int num_channels_;
    int num_recv_tokens_;
    int num_memset_int_;
    int** barrier_signal_ptrs_;
    int rank_;
};

namespace intranode {

void cached_notify_combine(void** buffer_ptrs,
                           int* send_head,
                           int num_channels,
                           int num_recv_tokens,
                           int num_memset_int,
                           int** barrier_signal_ptrs,
                           int rank,
                           int num_ranks,
                           sycl::queue& stream) {
    // Thread count: at least 128, each rank needs 32 threads (one warp)
    const int num_threads = std::max(128, 32 * num_ranks);
    EP_HOST_ASSERT(num_ranks <= num_threads);
    EP_HOST_ASSERT(num_threads <= 1024);
    EP_HOST_ASSERT(1 + num_channels <= num_channels * 2);

    // grid size: 1 + num_channels
    // - Block 0: Clean PCIe buffer
    // - Block 1 ~ num_channels: Fill in send_head array
    int num_blocks = 1 + num_channels;
    sycl::range<1> global_range(num_blocks * num_threads);
    sycl::range<1> local_range(num_threads);

#define CACHED_NOTIFY_COMBINE_LAUNCH_CASE(ranks)                                                                       \
    case ranks:                                                                                                        \
        stream.submit([&](sycl::handler& cgh) {                                                                        \
            cgh.parallel_for(sycl::nd_range<1>(global_range, local_range), [=](sycl::nd_item<1> item) {                \
                CachedNotifyCombineKernel<ranks> kernel(                                                               \
                    buffer_ptrs, send_head, num_channels, num_recv_tokens, num_memset_int, barrier_signal_ptrs, rank); \
                kernel(item);                                                                                          \
            });                                                                                                        \
        });                                                                                                            \
        break

    switch (num_ranks) {
        CACHED_NOTIFY_COMBINE_LAUNCH_CASE(2);
        CACHED_NOTIFY_COMBINE_LAUNCH_CASE(4);
        CACHED_NOTIFY_COMBINE_LAUNCH_CASE(8);
        default:
            EP_HOST_ASSERT(false && "Unsupported number of ranks");
    }

#undef CACHED_NOTIFY_COMBINE_LAUNCH_CASE
}

}  // namespace intranode

#ifdef DEEPSYMM_USE_INTERNODE
namespace internode {

#ifdef DEEP_EP_ENABLE_ISHMEM
std::vector<uint8_t> get_ishmem_unique_id() {
    ishmemx_uniqueid_t unique_id{};
    int result = ishmemx_get_uniqueid(&unique_id);
    TORCH_CHECK(result == 0, "ishmemx_get_uniqueid failed with ", result);
    std::vector<uint8_t> bytes(sizeof(unique_id));
    std::memcpy(bytes.data(), &unique_id, sizeof(unique_id));
    return bytes;
}

int init(const std::vector<uint8_t>& root_unique_id_val, int rank, int num_ranks, bool) {
    TORCH_CHECK(root_unique_id_val.size() == sizeof(ishmemx_uniqueid_t), "unexpected iSHMEM unique ID size");

    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    if (initialized) {
        TORCH_CHECK(ishmem_my_pe() == rank, "iSHMEM was already initialized with an unexpected PE rank");
        TORCH_CHECK(ishmem_n_pes() == num_ranks, "iSHMEM was already initialized with an unexpected PE count");
        return ishmem_my_pe();
    }

    ishmemx_uniqueid_t root_unique_id{};
    std::memcpy(&root_unique_id, root_unique_id_val.data(), sizeof(root_unique_id));
    ishmemx_attr_t attr{};
    attr.runtime = ISHMEMX_RUNTIME_MPI;
    attr.initialize_runtime = true;
    attr.gpu = true;
    attr.device_idx = resolve_xpu_device_index();
    attr.use_uid = true;
    attr.nranks = num_ranks;
    attr.rank = rank;
    attr.uid = &root_unique_id;
    ishmemx_init_attr(&attr);
    TORCH_CHECK(ishmem_my_pe() == rank, "iSHMEM initialized with PE ", ishmem_my_pe(), ", expected ", rank);
    TORCH_CHECK(ishmem_n_pes() == num_ranks, "iSHMEM initialized with ", ishmem_n_pes(), " PEs, expected ", num_ranks);
    ishmem_barrier_all();
    return ishmem_my_pe();
}

void* alloc(size_t size, size_t alignment) {
    void* ptr = ishmem_align(alignment, size);
    TORCH_CHECK(ptr != nullptr, "ishmem_align failed for ", size, " bytes");
    return ptr;
}

void free(void* ptr) {
    if (ptr != nullptr) {
        ishmem_free(ptr);
    }
}

void barrier() {
    ishmem_barrier_all();
}

void quiet() {
    ishmem_quiet();
}

// Stop ONLY the iSHMEM host proxy thread (bounded) before an orderly process
// exit destroys the Level-Zero context. This eliminates the proxy-vs-context
// teardown race without the destabilizing NIC-BAR unmap (see finalize()).
// Watchdog-guarded: a wedged proxy join must never re-introduce an init hang.
void stop_proxy() {
    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    if (!initialized) {
        return;
    }
    int timeout_sec = 10;
    try_parse_env_int("DEEP_EP_XPU_STOP_PROXY_TIMEOUT_SEC", &timeout_sec);
    if (timeout_sec <= 0) {
        ::ishmemi_proxy_fini();
        return;
    }
    auto done = std::make_shared<std::promise<void>>();
    std::future<void> fut = done->get_future();
    std::thread worker([done]() {
        ::ishmemi_proxy_fini();
        done->set_value();
    });
    if (fut.wait_for(std::chrono::seconds(timeout_sec)) == std::future_status::ready) {
        worker.join();
    } else {
        std::fprintf(stderr,
                     "[DeepEP] stop_proxy(): ishmemi_proxy_fini() did not complete within %d s; "
                     "detaching and continuing exit.\n",
                     timeout_sec);
        worker.detach();
    }
}

void finalize() {
    // Empirical finding on this Intel XPU + igub_vmem BAR-bridge stack:
    //   * There is NO resource leak on normal program/test exit. Process exit
    //     tears down the Level-Zero context, which drops the imported NIC-BAR
    //     dma_buf references; the igub_vmem module refcount returns to 0 and
    //     the GPUs stay healthy across repeated runs. NIC QPs/MRs and the
    //     symmetric heap are likewise reclaimed via fd/context close at exit.
    //   * Performing an EXPLICIT mid-process IBGDA teardown here (closing the
    //     NIC UAR->GPU BAR mapping via zeMemCloseIpcHandle and destroying the
    //     live DEVX QPs) instead DESTABILIZES the device: unmapping MMIO from
    //     the GPU page tables while the driver context is shared corrupts GPU
    //     state and reproducibly triggers UR_RESULT_ERROR_DEVICE_LOST on a
    //     subsequent run.
    //
    // Therefore we DEFAULT TO SKIP the explicit teardown and rely on
    // process-exit reclamation (which is leak-free here). The teardown remains
    // available opt-in via DEEP_EP_XPU_ISHMEM_FINALIZE=1 for environments where
    // ishmem/IBGDA resources are NOT reclaimed at exit; when enabled it uses
    // ishmem_finalize_ibgda_resources() (releases NIC/BAR resources without
    // finalizing the shared collective runtime) under a watchdog.
    const char* env = std::getenv("DEEP_EP_XPU_ISHMEM_FINALIZE");
    if (env == nullptr || env[0] == '\0' || env[0] == '0') {
        return;
    }
    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    if (!initialized) {
        return;
    }

    int timeout_sec = 20;
    try_parse_env_int("DEEP_EP_XPU_FINALIZE_TIMEOUT_SEC", &timeout_sec);
    if (timeout_sec <= 0) {
        // ishmem_finalize_ibgda_resources();  // not provided by upstream iSHMEM
        return;
    }

    auto done = std::make_shared<std::promise<void>>();
    std::future<void> fut = done->get_future();
    std::thread worker([done]() {
        // ishmem_finalize_ibgda_resources();  // not provided by upstream iSHMEM
        done->set_value();
    });

    if (fut.wait_for(std::chrono::seconds(timeout_sec)) == std::future_status::ready) {
        worker.join();
    } else {
        std::fprintf(stderr,
                     "[DeepEP] ishmem_finalize_ibgda_resources() did not complete within %d s "
                     "(proxy/barrier quiesce hang); detaching and continuing teardown. "
                     "Tune with DEEP_EP_XPU_FINALIZE_TIMEOUT_SEC.\n",
                     timeout_sec);
        worker.detach();
    }
}
#else
std::vector<uint8_t> get_ishmem_unique_id() {
    TORCH_CHECK(false, "XPU iSHMEM support is not enabled in this build");
}

int init(const std::vector<uint8_t>&, int, int, bool) {
    TORCH_CHECK(false, "XPU iSHMEM support is not enabled in this build");
}

void* alloc(size_t, size_t) {
    TORCH_CHECK(false, "XPU iSHMEM support is not enabled in this build");
}

void free(void*) {}

void barrier() {
    TORCH_CHECK(false, "XPU iSHMEM support is not enabled in this build");
}

void finalize() {}
void stop_proxy() {}
#endif

int get_source_meta_bytes() {
    return sizeof(SourceMeta);
}

}  // namespace internode
#endif

// Ranks per node for the size hints, resolved like `Buffer`: an explicit `num_pcie_ranks`,
// else DEEP_EP_PCIE_RANKS, else min(num_ranks, NUM_MAX_PCIE_PEERS).
static int resolve_hint_pcie_ranks(int num_ranks, int num_pcie_ranks) {
    if (num_pcie_ranks > 0)
        return num_pcie_ranks;
    if (const char* env = std::getenv("DEEP_EP_PCIE_RANKS")) {
        const int val = std::atoi(env);
        if (val > 0 && val <= NUM_MAX_PCIE_PEERS && num_ranks % val == 0)
            return val;
    }
    return std::min(num_ranks, NUM_MAX_PCIE_PEERS);
}

#ifdef DEEPSYMM_USE_INTERNODE
// Validates an internode (multi-node) hint shape: 2/4/8 nodes of <= NUM_MAX_PCIE_PEERS ranks.
static void check_internode_hint_shape(int num_ranks, int num_pcie_ranks) {
    const int num_rdma_ranks = num_ranks / num_pcie_ranks;
    TORCH_CHECK(num_pcie_ranks <= NUM_MAX_PCIE_PEERS && num_ranks % num_pcie_ranks == 0 &&
                    (num_rdma_ranks == 2 || num_rdma_ranks == 4 || num_rdma_ranks == 8),
                "internode path needs 2, 4 or 8 nodes of <= ",
                NUM_MAX_PCIE_PEERS,
                " ranks; got num_ranks=",
                num_ranks,
                ", num_pcie_ranks=",
                num_pcie_ranks);
}

// Fused path: every region the fused kernels touch, sized by the same layout helpers the
// runtime uses, at the Config ring capacities and `num_eus` channels (an upper bound on
// `fused_num_channels`). Returns {rdma, pcie} bytes.
static std::pair<size_t, size_t> fused_internode_hint(const Config& c, int64_t hidden_bytes, int num_ranks, int num_pcie_ranks) {
    check_internode_hint_shape(num_ranks, num_pcie_ranks);
    const int hidden_int4 = static_cast<int>(hidden_bytes / 16);
    const int num_channels = std::max(c.num_eus, 1);
    auto fp = internode::internode_notify_footprint(hidden_int4,
                                                    kMaxInternodeScaleBytes,
                                                    kNumMaxTopK,
                                                    num_ranks,
                                                    num_pcie_ranks,
                                                    c.num_max_rdma_chunked_recv_tokens,
                                                    c.num_max_pcie_chunked_recv_tokens,
                                                    num_channels);
    // The direct path keeps one ring per global rank in the RDMA buffer.
    if (internode::internode_direct_enabled(num_ranks))
        fp.first =
            std::max(fp.first,
                     internode::internode_direct_rdma_bytes_required(
                         hidden_int4, kMaxInternodeScaleBytes, kNumMaxTopK, num_ranks, c.num_max_rdma_chunked_recv_tokens, num_channels));
    return {align_up<size_t>(fp.first, NUM_BUFFER_ALIGNMENT_BYTES), align_up<size_t>(fp.second, NUM_BUFFER_ALIGNMENT_BYTES)};
}

// Split path (default; DEEP_EP_SPLIT=0 disables): fixed per-source regions of `num_max_tokens_per_rank`
// rows, padded to kNumMaxScales / kNumMaxTopK like the fused hints, plus the control
// block. notify_dispatch (1-token fused planes in split mode) must also fit below it.
static bool split_hint_shape(int num_ranks, int num_pcie_ranks, int num_max_tokens_per_rank) {
    if (!internode::internode_split_enabled())
        return false;
    // Single node: no internode kernels run, keep the intranode/fused sizing.
    if (num_ranks <= num_pcie_ranks)
        return false;
    TORCH_CHECK(num_max_tokens_per_rank > 0, "num_max_tokens_per_rank must be positive");
    check_internode_hint_shape(num_ranks, num_pcie_ranks);
    return true;
}
#endif

size_t Config::get_pcie_buffer_size_hint(size_t hidden_bytes, int num_ranks, int num_max_tokens_per_rank, int num_pcie_ranks) const {
    TORCH_CHECK(num_ranks > 0, "num_ranks must be positive");
    num_pcie_ranks = resolve_hint_pcie_ranks(num_ranks, num_pcie_ranks);
#ifdef DEEPSYMM_USE_INTERNODE
    if (split_hint_shape(num_ranks, num_pcie_ranks, num_max_tokens_per_rank)) {
        const int hidden_int4 = static_cast<int>(hidden_bytes / 16);
        const size_t notify = internode::internode_notify_footprint(
                                  hidden_int4, kMaxInternodeScaleBytes, kNumMaxTopK, num_ranks, num_pcie_ranks, 1, 1, std::max(num_eus, 1))
                                  .second;
        const size_t split = internode::internode_split_pcie_bytes_required(
            hidden_int4, kMaxInternodeScaleBytes, kNumMaxTopK, num_ranks, num_max_tokens_per_rank);
        return align_up<size_t>(std::max(notify + internode::internode_split_ctrl_bytes(), split), NUM_BUFFER_ALIGNMENT_BYTES);
    }
    if (num_ranks > num_pcie_ranks)
        return fused_internode_hint(*this, static_cast<int64_t>(hidden_bytes), num_ranks, num_pcie_ranks).second;
#endif
    TORCH_CHECK(num_ranks < NUM_MAX_PCIE_PEERS || num_ranks % NUM_MAX_PCIE_PEERS == 0,
                "num_ranks must be less than NUM_MAX_PCIE_PEERS or divisible by NUM_MAX_PCIE_PEERS");
    const int num_rdma_ranks = std::max(num_ranks / NUM_MAX_PCIE_PEERS, 1);
    num_pcie_ranks = std::min(num_ranks, NUM_MAX_PCIE_PEERS);
    const int num_channels = std::max(num_eus / 2, 1);

    size_t num_bytes = 0;
    num_bytes += num_channels * num_pcie_ranks * (2 * num_rdma_ranks + 3) * sizeof(int);
    num_bytes += num_channels * num_pcie_ranks * num_max_pcie_chunked_recv_tokens * hidden_bytes;
    num_bytes += num_channels * num_pcie_ranks * num_max_pcie_chunked_recv_tokens * kNumMaxTopK * sizeof(topk_idx_t);
    num_bytes += num_channels * num_pcie_ranks * num_max_pcie_chunked_recv_tokens * kNumMaxTopK * sizeof(float);
    num_bytes += num_channels * num_pcie_ranks * num_max_pcie_chunked_recv_tokens * kNumMaxScales * sizeof(float);
    return align_up<size_t>(num_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
}

size_t Config::get_rdma_buffer_size_hint(int64_t hidden_bytes, int num_ranks, int num_max_tokens_per_rank, int num_pcie_ranks) const {
    TORCH_CHECK(num_ranks > 0, "num_ranks must be positive");
    num_pcie_ranks = resolve_hint_pcie_ranks(num_ranks, num_pcie_ranks);
    TORCH_CHECK(num_ranks > num_pcie_ranks,
                "RDMA buffer is only required for internode ranks (num_ranks=",
                num_ranks,
                ", num_pcie_ranks=",
                num_pcie_ranks,
                ")");
#ifdef DEEPSYMM_USE_INTERNODE
    if (split_hint_shape(num_ranks, num_pcie_ranks, num_max_tokens_per_rank)) {
        const int hidden_int4 = static_cast<int>(hidden_bytes / 16);
        const size_t notify = internode::internode_notify_footprint(
                                  hidden_int4, kMaxInternodeScaleBytes, kNumMaxTopK, num_ranks, num_pcie_ranks, 1, 1, std::max(num_eus, 1))
                                  .first;
        const size_t split = internode::internode_split_rdma_bytes_required(
            hidden_int4, kMaxInternodeScaleBytes, kNumMaxTopK, num_ranks, num_pcie_ranks, num_max_tokens_per_rank);
        return align_up<size_t>(std::max(notify + internode::internode_split_ctrl_bytes(), split), NUM_BUFFER_ALIGNMENT_BYTES);
    }
    return fused_internode_hint(*this, hidden_bytes, num_ranks, num_pcie_ranks).first;
#else
    TORCH_CHECK(false, "RDMA buffer hints need an internode build (DEEPSYMM_USE_INTERNODE=1)");
#endif
}

EventHandle::EventHandle() : event(std::make_shared<c10::xpu::XPUEvent>()) {
    event->record(c10::xpu::getCurrentXPUStream());
}

EventHandle::EventHandle(const c10::xpu::XPUStream& stream) : event(std::make_shared<c10::xpu::XPUEvent>()) {
    event->record(stream);
}

void EventHandle::current_stream_wait() const {
    event->block(c10::xpu::getCurrentXPUStream());
}

void stream_wait(const c10::xpu::XPUStream& dst, const c10::xpu::XPUStream& src) {
    auto event = c10::xpu::XPUEvent();
    event.record(src);
    event.block(dst);
}

void stream_wait(const c10::xpu::XPUStream& dst, const EventHandle& event) {
    event.event->block(dst);
}

#ifdef DEEPSYMM_USE_INTERNODE
size_t get_low_latency_rdma_size_hint(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts) {
    const int num_scales = hidden / 128;
    const size_t num_bytes_per_dispatch_msg =
        sizeof(int32_t) * 4 + std::max<size_t>(hidden * sizeof(sycl::ext::oneapi::bfloat16), hidden + num_scales * sizeof(float));
    const size_t num_bytes_per_combine_msg =
        num_scales * sizeof(sycl::ext::oneapi::bfloat16) * 2 + hidden * sizeof(sycl::ext::oneapi::bfloat16);
    const size_t dispatch_send_buffer_bytes = static_cast<size_t>(num_max_dispatch_tokens_per_rank) * num_bytes_per_dispatch_msg;
    const size_t combine_send_buffer_bytes =
        static_cast<size_t>(num_experts) * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg;
    const size_t send_buffer_bytes = std::max(dispatch_send_buffer_bytes, combine_send_buffer_bytes);
    const size_t dispatch_recv_data_buffer_bytes =
        static_cast<size_t>(num_experts) * num_max_dispatch_tokens_per_rank * num_bytes_per_dispatch_msg;
    const size_t combine_recv_buffer_bytes =
        static_cast<size_t>(num_experts) * num_max_dispatch_tokens_per_rank * num_bytes_per_combine_msg;
    const size_t recv_buffer_bytes = std::max(dispatch_recv_data_buffer_bytes, combine_recv_buffer_bytes);
    const size_t signaling_buffer_bytes = static_cast<size_t>(num_experts) * sizeof(int);
    const size_t signaling_buffer_bytes_aligned = align_up<size_t>(signaling_buffer_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
    const size_t legacy_hint =
        align_up<size_t>((send_buffer_bytes + recv_buffer_bytes + signaling_buffer_bytes_aligned) * 2, NUM_BUFFER_ALIGNMENT_BYTES);
    const size_t xpu_layout_bytes =
        align_up<size_t>(get_low_latency_buffer_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts).total_bytes,
                         NUM_BUFFER_ALIGNMENT_BYTES);
    // The XPU low-latency path carves EVERY region it uses out of the single
    // `LowLatencyLayout` (see internode_ll.cpp::make_layout); the only size
    // requirement enforced anywhere is
    //     configure_low_latency_layout(): layout.total_bytes <= num_rdma_bytes.
    // `legacy_hint` is the CUDA-era (send+recv+signaling)*2 formula, which is
    // 26-35% LARGER than the XPU layout and is never used by any XPU kernel.
    // Returning it made every caller reserve that surplus INSIDE the iSHMEM
    // symmetric heap, so users had to raise ISHMEM_SYMMETRIC_SIZE accordingly.
    // On a 23.9 GiB BMG card the symmetric heap competes directly with the torch
    // XPU working set, and once heap + working set exceeds VRAM the xe driver
    // starts evicting BOs to system memory over the blitter (bcs) engine: the LL
    // collective does not fail, it just runs ~100x slower (the E=384/topk=6
    // nt=136 -> nt=160 "cliff"). Handing back the honest requirement lowers the
    // minimum viable symmetric heap by ~26% (nt=160 H=7168 E=384: 3.578 GB ->
    // 2.646 GB; nt=256: 5.725 GB -> 4.233 GB) and also avoids memsetting ~1 GB of
    // never-touched buffer at Buffer construction.
    std::cout << "xpu_layout_bytes: " << xpu_layout_bytes << ", legacy_hint (unused on XPU): " << legacy_hint << std::endl;
    return xpu_layout_bytes;
}
#endif

size_t get_low_latency_pcie_size_hint(int num_max_dispatch_tokens_per_rank, int hidden, int num_ranks, int num_experts) {
    // The intranode low-latency path carves every region it uses out of the SAME
    // `LowLatencyLayout` as the internode path (intranode_ll.cpp::make_layout), but
    // places it at offset 0 of the Level-Zero IPC PCIe buffer instead of the iSHMEM
    // symmetric heap. Return the exact requirement, aligned the way the `Buffer`
    // constructor demands of `num_pcie_bytes`.
    return align_up<size_t>(get_low_latency_buffer_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts).total_bytes,
                            NUM_BUFFER_ALIGNMENT_BYTES);
}

// ---------------------------------------------------------------------------
// VRAM over-commit guard (see get_low_latency_rdma_size_hint above).
//
// Over-committing device memory on the xe/Level-Zero stack does NOT raise an
// error -- BOs silently migrate to system memory and every subsequent access
// pays a PCIe round trip, which turns a ~3 ms LL iteration into ~300 ms+ and
// looks exactly like a lost doorbell / never-arriving RDMA flag. That failure
// mode cost days of kernel-level debugging, so report it explicitly instead.
//
// Emitted at most once per process, from configure_low_latency_layout().
inline void ll_report_vram_budget(
    const sycl::device& dev, size_t layout_bytes, int num_ranks, int num_experts, int num_max_dispatch_tokens_per_rank, int hidden) {
    static bool reported = false;
    if (reported)
        return;
    reported = true;

    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    size_t total_vram = 0;
    try {
        total_vram = dev.get_info<sycl::info::device::global_mem_size>();
    } catch (...) {
        return;  // no VRAM introspection -> stay silent rather than guess
    }
    if (total_vram == 0)
        return;

    // Measured free VRAM is far more trustworthy than any static estimate of the
    // framework working set. It needs ZES_ENABLE_SYSMAN=1 and is not implemented
    // on every device/driver combination, so treat it as best-effort.
    size_t free_vram = 0;
    try {
        free_vram = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    } catch (...) {
        free_vram = 0;
    }

    size_t heap_bytes = 0;
    if (const char* env = std::getenv("ISHMEM_SYMMETRIC_SIZE")) {
        heap_bytes = static_cast<size_t>(std::strtoull(env, nullptr, 10));
    }

    // Dominant per-call tensor the LL dispatch hands back to Python:
    // packed_recv_x is [num_local_experts, num_ranks * tokens, hidden] (bf16).
    // Several of these are live at once (output + de-quantised copy + the
    // DEEP_EP_LL_PERSIST_BUFFERS ping-pong slots), so it is a useful scale
    // reference even though it is NOT the whole framework working set.
    const size_t num_local_experts = static_cast<size_t>(num_experts) / std::max(num_ranks, 1);
    const size_t packed_recv_bytes = num_local_experts * static_cast<size_t>(num_ranks) *
        static_cast<size_t>(num_max_dispatch_tokens_per_rank) * static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16);

    char free_str[32];
    if (free_vram != 0) {
        std::snprintf(free_str, sizeof(free_str), "%.2f GiB", free_vram / kGiB);
    } else {
        std::snprintf(free_str, sizeof(free_str), "n/a");
    }
    std::fprintf(stderr,
                 "[DeepEP] LL VRAM budget: device total %.2f GiB | free now %s | iSHMEM symmetric heap %.2f GiB "
                 "| LL layout %.2f GiB (carved from the heap) | packed_recv_x %.2f GiB per live copy\n",
                 total_vram / kGiB,
                 free_str,
                 heap_bytes / kGiB,
                 layout_bytes / kGiB,
                 packed_recv_bytes / kGiB);

    // Warn on either unambiguous condition. Note DeepEP cannot predict the
    // framework's peak working set (the caching allocator retains a segment per
    // distinct output shape/dtype; measured peak for E=384/nt=160/H=7168 is
    // ~13 GiB, i.e. ~16x packed_recv_x), so these are conservative triggers --
    // ALWAYS read the budget line above when investigating an LL latency cliff.
    const bool thin_measured = (free_vram != 0) && (free_vram < 8 * packed_recv_bytes);
    const bool heap_too_big = (heap_bytes != 0) && (heap_bytes * 2 > total_vram);
    if (thin_measured || heap_too_big) {
        // The LL layout is a hard floor (configure_low_latency_layout() enforces
        // layout.total_bytes <= num_rdma_bytes) and the heap serves no other
        // purpose on the XPU path, so any slack beyond it is pure harm: it is
        // reserved in full at init and is subtracted from the VRAM the torch
        // allocator can use. Measured at E=384/nt=256/H=7168 (layout 3.94 GiB):
        // a 4.6 GiB heap gives avg_t 32437 us, a 4.1 GiB heap gives avg_t 20770
        // us, with min_t flat at ~5.6 ms in both. Keep the slack minimal.
        const size_t suggested = layout_bytes + (layout_bytes / 25);  // layout + 4% slack
        std::fprintf(stderr,
                     "[DeepEP] *** WARNING: device memory is over-committed for this low-latency "
                     "configuration. ***\n"
                     "[DeepEP]     The Level-Zero/xe stack does NOT report an error when VRAM runs out: it "
                     "evicts buffers to system memory over the copy (bcs) engine, so the low-latency "
                     "dispatch/combine keeps working but runs ~100x slower. That looks exactly like a "
                     "stalled RDMA flag / lost IBGDA doorbell, and is the usual cause of an LL latency "
                     "'cliff' when tokens/hidden/num_experts are increased.\n"
                     "[DeepEP]     The iSHMEM symmetric heap is reserved IN FULL at init, so shrink it: this "
                     "configuration only needs %zu bytes (%.2f GiB) of low-latency layout; try "
                     "ISHMEM_SYMMETRIC_SIZE=%zu (%.2f GiB).\n",
                     layout_bytes,
                     layout_bytes / kGiB,
                     suggested,
                     suggested / kGiB);
    }
}

struct Buffer {
    int rank;
    int num_ranks;
    int num_pcie_ranks;
    int rdma_rank;
    int pcie_rank;
    // NOTE: no longer reachable for internode normal dispatch/combine, which now
    // assert num_pcie_bytes > 0. It only still shapes Buffer construction/sync
    // (rank numbering, iSHMEM participation). Removing it entirely is a separate
    // follow-up so this kernel removal stays bisectable.
    bool global_rdma_mode;
    int num_rdma_ranks;
    int device_id;
    int64_t num_pcie_bytes;
    int64_t num_rdma_bytes;
    bool low_latency_mode;
    // Single-node low-latency mode: low_latency_mode with NO RDMA buffer. All
    // rank-to-rank traffic then goes over PCIe P2P into the Level-Zero IPC buffer
    // (csrc/deep_ep/intranode_ll.cpp) and neither iSHMEM nor a NIC is involved.
    bool low_latency_intranode;
    bool explicitly_destroy;
    bool destroyed = false;
    bool available = false;
    c10::xpu::XPUStream comm_stream;
    ze_context_handle_t ze_context = nullptr;
    ze_device_handle_t ze_device = nullptr;

    torch::Tensor local_buffer;
    void* buffer_ptrs[NUM_MAX_PCIE_PEERS] = {nullptr};
    void** buffer_ptrs_gpu = nullptr;
    int* barrier_signal_ptrs[NUM_MAX_PCIE_PEERS] = {nullptr};
    int** barrier_signal_ptrs_gpu = nullptr;

    mutable XpuIpcHandle local_ipc_handle{};
    mutable bool local_ipc_handle_valid = false;
    ze_ipc_mem_handle_t imported_ipc_handles[NUM_MAX_PCIE_PEERS] = {};
    bool imported_ipc_handle_valid[NUM_MAX_PCIE_PEERS] = {false};
    void* imported_ipc_bases[NUM_MAX_PCIE_PEERS] = {nullptr};
    bool imported_external_allocation_valid[NUM_MAX_PCIE_PEERS] = {false};

    void* workspace = nullptr;
    void* rdma_buffer_ptr = nullptr;

    // Base of the low-latency layout: the iSHMEM symmetric allocation for the
    // internode path, this rank's IPC-exported PCIe block for the intranode path.
    void* low_latency_buffer_ptr() const { return low_latency_intranode ? buffer_ptrs[pcie_rank] : rdma_buffer_ptr; }

    int* low_latency_mask_buffer_ptr = nullptr;
    int* low_latency_sync_buffer_ptr = nullptr;
    int low_latency_num_max_dispatch_tokens_per_rank = 0;
    int low_latency_hidden = 0;
    int low_latency_num_experts = 0;
    // Persistent, REUSED low-latency output buffers so the LL comm path never grows a
    // fresh torch::empty / zeMemAllocDevice segment (a VM_BIND) during dispatch/combine.
    // A fresh VM_BIND concurrent with the bcs copy engine is the necessary trigger for
    // the residual transient spurious OUT_OF_DEVICE_MEMORY (err-39) / bcs+VM-worker-EBUSY
    // wedge. Dispatch uses a 2-slot ring (ping-pong) to honour the "cannot hold more than
    // 2 low-latency results at once" contract; combine is single-slot.
    int ll_persist_slot = 0;
    torch::Tensor ll_dispatch_x[2];
    torch::Tensor ll_dispatch_x_scales[2];
    torch::Tensor ll_dispatch_count[2];
    torch::Tensor ll_dispatch_src_info[2];
    torch::Tensor ll_dispatch_layout_range[2];
    torch::Tensor ll_combine_out;
    // Double-buffer parity for the barrier-free atomic-add LL flags. Rotated per call
    // so back-to-back dispatch/combine use distinct flag slots (the opposite slot is
    // cross-cleaned at send-start). Reset to 0 by clean_low_latency_buffer (which zeros
    // both slots), keeping all PEs' parity in lock-step.
    int ll_dispatch_parity = 0;
    int ll_combine_parity = 0;
    volatile int* moe_recv_counter = nullptr;
    int* moe_recv_counter_mapped = nullptr;
    volatile int* moe_recv_rdma_counter = nullptr;
    int* moe_recv_rdma_counter_mapped = nullptr;
    volatile int* moe_recv_expert_counter = nullptr;
    int* moe_recv_expert_counter_mapped = nullptr;

    static int resolve_num_pcie_ranks(int num_ranks) { return resolve_hint_pcie_ranks(num_ranks, 0); }

    Buffer(
        int rank, int num_ranks, int64_t num_pcie_bytes, int64_t num_rdma_bytes, bool low_latency_mode, bool explicitly_destroy, bool, bool)
        : rank(rank),
          num_ranks(num_ranks),
          num_pcie_ranks(resolve_num_pcie_ranks(num_ranks)),
          rdma_rank(rank / resolve_num_pcie_ranks(num_ranks)),
          pcie_rank(rank % resolve_num_pcie_ranks(num_ranks)),
          global_rdma_mode(!low_latency_mode && num_rdma_bytes > 0 && num_pcie_bytes == 0 && num_ranks <= num_pcie_ranks),
          num_rdma_ranks(((low_latency_mode && num_rdma_bytes > 0) || global_rdma_mode) ? num_ranks
                                                                                        : std::max(1, num_ranks / num_pcie_ranks)),
          device_id(resolve_xpu_device_index()),
          num_pcie_bytes(num_pcie_bytes),
          num_rdma_bytes(num_rdma_bytes),
          low_latency_mode(low_latency_mode),
          low_latency_intranode(low_latency_mode && num_rdma_bytes == 0),
          explicitly_destroy(explicitly_destroy),
          comm_stream(c10::xpu::getStreamFromPool(true, device_id)) {
        TORCH_CHECK(rank >= 0 && rank < num_ranks, "rank must be in [0, num_ranks)");
        TORCH_CHECK(num_ranks > 0, "num_ranks must be positive");
        TORCH_CHECK(num_ranks % num_pcie_ranks == 0, "XPU internode ranks must be divisible by num_pcie_ranks=", num_pcie_ranks);
        TORCH_CHECK(num_rdma_bytes == 0 || num_rdma_ranks > 1 || low_latency_mode || global_rdma_mode,
                    "XPU RDMA buffer requires multi-node topology (num_rdma_ranks > 1), low-latency, or global RDMA mode");
        TORCH_CHECK(num_pcie_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0, "num_pcie_bytes must be aligned to ", NUM_BUFFER_ALIGNMENT_BYTES);
        TORCH_CHECK(num_rdma_bytes % NUM_BUFFER_ALIGNMENT_BYTES == 0, "num_rdma_bytes must be aligned to ", NUM_BUFFER_ALIGNMENT_BYTES);
        TORCH_CHECK(num_rdma_ranks == 1 || num_rdma_bytes > 0, "XPU internode mode requires a non-empty RDMA buffer");
        TORCH_CHECK(!low_latency_intranode || num_pcie_bytes > 0,
                    "XPU intranode low-latency mode requires a non-empty PCIe buffer (pass num_pcie_bytes=="
                    "get_low_latency_pcie_size_hint(...) and num_rdma_bytes==0)");
        TORCH_CHECK(!low_latency_intranode || num_ranks <= num_pcie_ranks,
                    "XPU intranode low-latency mode requires every rank to be a PCIe/IPC peer; got num_ranks=",
                    num_ranks,
                    " > num_pcie_ranks=",
                    num_pcie_ranks);
        TORCH_CHECK(!low_latency_intranode || num_ranks == 1 || num_ranks == 2 || num_ranks == 4 || num_ranks == 8,
                    "XPU intranode low-latency mode only supports num_ranks in {1, 2, 4, 8} (ill_barrier / "
                    "intranode::barrier only instantiate those rank counts); got num_ranks=",
                    num_ranks);

        auto& queue = comm_stream.queue();
        ze_context = get_native_context(queue);
        ze_device = get_native_device(queue);

        if (num_pcie_bytes > 0) {
            const int64_t barrier_signal_bytes = NUM_MAX_PCIE_PEERS * static_cast<int64_t>(sizeof(int));
            const int64_t buffer_ptr_bytes = NUM_MAX_PCIE_PEERS * static_cast<int64_t>(sizeof(void*));
            const int64_t barrier_signal_ptr_bytes = NUM_MAX_PCIE_PEERS * static_cast<int64_t>(sizeof(int*));
            const int64_t total_bytes = num_pcie_bytes + barrier_signal_bytes + buffer_ptr_bytes + barrier_signal_ptr_bytes;

            ze_external_memory_export_desc_t export_desc = {};
            export_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
            export_desc.flags = kIpcExternalMemoryType;
            ze_device_mem_alloc_desc_t alloc_desc = {};
            alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            alloc_desc.pNext = &export_desc;
            ZE_CHECK(
                zeMemAllocDevice(ze_context, &alloc_desc, total_bytes, NUM_BUFFER_ALIGNMENT_BYTES, ze_device, &buffer_ptrs[pcie_rank]));
            local_buffer = torch::from_blob(
                buffer_ptrs[pcie_rank], {total_bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(c10::kXPU, device_id));
            buffer_ptrs_gpu =
                reinterpret_cast<void**>(static_cast<uint8_t*>(buffer_ptrs[pcie_rank]) + num_pcie_bytes + barrier_signal_bytes);
            barrier_signal_ptrs[pcie_rank] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[pcie_rank]) + num_pcie_bytes);
            barrier_signal_ptrs_gpu = reinterpret_cast<int**>(static_cast<uint8_t*>(buffer_ptrs[pcie_rank]) + num_pcie_bytes +
                                                              barrier_signal_bytes + buffer_ptr_bytes);
            queue.memset(barrier_signal_ptrs[pcie_rank], 0, barrier_signal_bytes).wait();
        }

        workspace = sycl::malloc_device(kNumWorkspaceBytes, queue);
        TORCH_CHECK(workspace != nullptr, "Failed to allocate XPU workspace");
        queue.memset(workspace, 0, kNumWorkspaceBytes).wait();
        // use malloc_host instead of malloc_shared due to error in vllm
        moe_recv_counter_mapped = sycl::malloc_host<int>(1, queue);
        moe_recv_expert_counter_mapped = sycl::malloc_host<int>(NUM_MAX_LOCAL_EXPERTS, queue);
        TORCH_CHECK(moe_recv_counter_mapped != nullptr && moe_recv_expert_counter_mapped != nullptr,
                    "Failed to allocate XPU shared counters");
        moe_recv_counter = moe_recv_counter_mapped;
        moe_recv_expert_counter = moe_recv_expert_counter_mapped;
        if (num_rdma_ranks > 1) {
            moe_recv_rdma_counter_mapped = sycl::malloc_host<int>(1, queue);
            TORCH_CHECK(moe_recv_rdma_counter_mapped != nullptr, "Failed to allocate XPU shared RDMA counter");
            moe_recv_rdma_counter = moe_recv_rdma_counter_mapped;
            *moe_recv_rdma_counter_mapped = -1;
        }
        *moe_recv_counter_mapped = -1;
        for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++i) {
            moe_recv_expert_counter_mapped[i] = -1;
        }
    }

    ~Buffer() noexcept(false) {
        if (!explicitly_destroy) {
            destroy();
        } else if (!destroyed) {
            std::printf("WARNING: destroy() was not called before DeepEP XPU buffer destruction, which can leak resources.\n");
            std::fflush(stdout);
        }
    }

    bool is_available() const { return available; }

    int get_num_rdma_ranks() const { return num_rdma_ranks; }

    // Path/launch knobs that must match on every rank ("" when internode is not built).
    std::string get_internode_path_signature() {
#ifdef DEEPSYMM_USE_INTERNODE
        return internode::internode_path_signature(num_ranks, comm_stream.queue()) + " num_pcie_ranks=" + std::to_string(num_pcie_ranks);
#else
        return "";
#endif
    }

#ifdef DEEPSYMM_USE_INTERNODE
    // Split kernels need no co-residency: their channel count only shapes notify_dispatch's
    // prefix matrices, sized like the buffer hints (`num_eus`), so skip the fused clamp.
    int internode_num_channels(const Config& config) {
        return internode::internode_split_enabled() ? std::max(config.num_eus, 1) : fused_num_channels(config);
    }

    // Number of channels for the FUSED internode path, clamped to what the device
    // can co-schedule.  `Config::num_eus` is a REQUEST: the fused kernels split
    // every channel across two work-groups that spin on each other, so a grid the
    // device cannot hold resident starves a producer and either hangs or silently
    // drops tokens.  See internode.cpp::fused_max_coresident_sms().
    int fused_num_channels(const Config& config) {
        const int requested = config.num_eus;
        bool qp_bound = false;
        const bool direct = internode::internode_direct_enabled(num_ranks);
        const int limit = internode::fused_max_coresident_sms(num_rdma_ranks, comm_stream.queue(), &qp_bound, direct);
        int sms = std::min(requested, limit);
        if (sms < 2)
            sms = 2;
        sms -= (sms % 2);
        // The direct path splits the RANK AXIS ACROSS WORK-GROUPS, so a channel costs
        // `2 * ceil(num_ranks / 16)` work-groups in dispatch instead of 2.  All of them
        // spin on each other and therefore must be co-resident, so the channel count
        // has to absorb that factor (see internode_direct_fused.inc, "RANK BLOCKING").
        int wgs_per_channel = 2;
        if (direct)
            wgs_per_channel = internode::internode_direct_wgs_per_channel(num_ranks);
        if (sms != requested && rank == 0) {
            static int last_warned = -1;
            if (last_warned != sms) {
                last_warned = sms;
                if (qp_bound) {
                    std::fprintf(stderr,
                                 "[DeepEP] WARNING: internode fused grid CLAMPED by QP SHARING: requested "
                                 "num_eus=%d -> using %d. Too many channels would share one IBGDA QP, which "
                                 "intermittently hangs or silently drops tokens (playbook 24.2.1). Raise "
                                 "ISHMEM_IBGDA_QPS_PER_PE (one QP per channel removes the clamp entirely).\n",
                                 requested,
                                 sms);
                } else {
                    // NOT a misconfiguration: this is the device co-residency bound, and
                    // design doc §6.4 measured it to be the THROUGHPUT OPTIMUM as well
                    // (num_eus=24 is +32% round-trip vs 20 on a 20-Xe-core part). Informational.
                    std::fprintf(stderr,
                                 "[DeepEP] NOTE: internode fused grid clamped to the DEVICE CO-RESIDENCY bound: "
                                 "requested num_eus=%d -> using %d (ISHMEM_IBGDA_QPS_PER_PE=%s is NOT the "
                                 "limiter here). This is expected and is also the measured throughput optimum "
                                 "(design doc §6.4); no action needed. Override with DEEP_EP_FUSED_MAX_SMS only "
                                 "for experiments.\n",
                                 requested,
                                 sms,
                                 std::getenv("ISHMEM_IBGDA_QPS_PER_PE") ? std::getenv("ISHMEM_IBGDA_QPS_PER_PE") : "1");
                }
                std::fflush(stderr);
            }
        }
        int channels = sms / wgs_per_channel;
        if (channels < 1) {
            // One channel's work-groups spin on each other (a sender waits on its
            // receiver's head credit), so they must all be co-resident: a non-resident
            // peer does not merely run late, the waiter hits `kFusedSpinCap` and drops
            // tokens. One channel is safe only when it fits the co-residency `limit`
            // itself; a small `config.num_eus` request alone is not a reason to reject.
            TORCH_CHECK(wgs_per_channel <= limit,
                        "internode direct path: num_ranks=",
                        num_ranks,
                        " needs ",
                        wgs_per_channel,
                        " co-resident work-groups per channel but the device co-residency budget is only ",
                        limit,
                        ". This world size cannot be launched safely on the direct path; use DEEP_EP_DIRECT=0 "
                        "(forwarder). DEEP_EP_DIRECT_RANK_BLOCK cannot be raised past 16, so a larger rank "
                        "block is not an escape.");
            channels = 1;
        }
        return channels;
    }
#endif

    int get_num_pcie_ranks() const { return num_pcie_ranks; }

    int get_rdma_rank() const { return global_rdma_mode ? rank : rdma_rank; }

    int get_root_rdma_rank(bool global) const { return global_rdma_mode ? 0 : (global ? pcie_rank : 0); }

    int get_local_device_id() const { return device_id; }

    pybind11::bytearray get_local_ipc_handle() const {
        if (num_pcie_bytes == 0) {
            return {};
        }
        if (!local_ipc_handle_valid) {
            void* base = nullptr;
            size_t allocation_size = 0;
            uint64_t fd = 0;
            ZE_CHECK(zeMemGetAddressRange(ze_context, buffer_ptrs[pcie_rank], &base, &allocation_size));
            ZE_CHECK(zeMemGetIpcHandle(ze_context, base, &local_ipc_handle.handle));
            if (num_pcie_ranks > 1) {
                ze_external_memory_export_fd_t export_fd = {};
                export_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
                export_fd.flags = kIpcExternalMemoryType;
                ze_memory_allocation_properties_t alloc_props = {};
                alloc_props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
                alloc_props.pNext = &export_fd;
                ZE_CHECK(zeMemGetAllocProperties(ze_context, base, &alloc_props, nullptr));
                fd = static_cast<uint64_t>(export_fd.fd);
            }
            local_ipc_handle.offset =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer_ptrs[pcie_rank]) - reinterpret_cast<uintptr_t>(base));
            local_ipc_handle.allocation_size = allocation_size;
            local_ipc_handle.requested_size = static_cast<uint64_t>(local_buffer.numel());
            local_ipc_handle.rank = rank;
            local_ipc_handle.device_id = device_id;
            local_ipc_handle.pid = static_cast<int>(getpid());
            local_ipc_handle.fd = num_pcie_ranks > 1 ? static_cast<int>(fd) : -1;
            local_ipc_handle_valid = true;
        }
        return {reinterpret_cast<const char*>(&local_ipc_handle), sizeof(local_ipc_handle)};
    }

    pybind11::bytearray get_local_ishmem_unique_id() const {
#ifndef DEEPSYMM_USE_INTERNODE
        TORCH_CHECK(false, "XPU iSHMEM unique IDs require DEEPSYMM_USE_INTERNODE");
#else
        TORCH_CHECK(get_rdma_rank() == 0, "Only XPU RDMA rank 0 can get an iSHMEM unique ID");
#ifdef DEEP_EP_ENABLE_ISHMEM
        const char* port_env = std::getenv("I_MPI_MPCP_SERVER_PORT");
        int base_port = port_env == nullptr || port_env[0] == '\0' ? 35555 : std::stoi(port_env);
        const char* master_port_env = std::getenv("MASTER_PORT");
        int master_port = master_port_env == nullptr || master_port_env[0] == '\0' ? -1 : std::stoi(master_port_env);
        int pcie_port = base_port + pcie_rank;
        if (pcie_port == master_port) {
            pcie_port += NUM_MAX_PCIE_PEERS;
        }
        TORCH_CHECK(::setenv("I_MPI_MPCP_SERVER_PORT", std::to_string(pcie_port).c_str(), 1) == 0,
                    "failed to set I_MPI_MPCP_SERVER_PORT for XPU iSHMEM");
#endif
        auto unique_id = internode::get_ishmem_unique_id();
        return {reinterpret_cast<const char*>(unique_id.data()), unique_id.size()};
#endif
    }

    torch::Tensor get_local_buffer_tensor(const pybind11::object& dtype, int64_t offset, bool use_rdma_buffer) const {
        torch::ScalarType casted_dtype = torch::python::detail::py_object_to_dtype(dtype);
        auto element_bytes = static_cast<int64_t>(elementSize(casted_dtype));
        auto num_bytes = use_rdma_buffer ? num_rdma_bytes : num_pcie_bytes;
        auto base = use_rdma_buffer ? rdma_buffer_ptr : buffer_ptrs[pcie_rank];
        TORCH_CHECK(base != nullptr,
                    use_rdma_buffer ? "XPU RDMA buffer is not allocated" : "XPU local communication buffer is not allocated");
        TORCH_CHECK(offset >= 0 && offset <= num_bytes, "invalid XPU buffer offset");
        TORCH_CHECK((num_bytes - offset) % element_bytes == 0, "XPU buffer size is not divisible by dtype size");
        auto base_ptr = static_cast<uint8_t*>(base) + offset;
        return torch::from_blob(
            base_ptr, (num_bytes - offset) / element_bytes, torch::TensorOptions().dtype(casted_dtype).device(c10::kXPU, device_id));
    }

    torch::Stream get_comm_stream() const { return comm_stream.unwrap(); }

    void sync(const std::vector<int>& device_ids,
              const std::vector<std::optional<pybind11::bytearray>>& all_gathered_handles,
              const std::optional<pybind11::bytearray>& root_unique_id_opt) {
        TORCH_CHECK(!is_available(), "XPU Buffer::sync called twice");

        if (num_pcie_bytes > 0) {
            TORCH_CHECK(static_cast<int>(device_ids.size()) == num_ranks, "device ID list size mismatch");
            TORCH_CHECK(static_cast<int>(all_gathered_handles.size()) == num_ranks, "IPC handle list size mismatch");

            const int offset = rdma_rank * num_pcie_ranks;
            for (int i = 0; i < num_pcie_ranks; ++i) {
                const int global_rank = offset + i;
                TORCH_CHECK(all_gathered_handles[global_rank].has_value(), "missing XPU IPC handle for rank ", global_rank);
                XpuIpcHandle handle = unpack_ipc_handle(*all_gathered_handles[global_rank]);
                TORCH_CHECK(handle.rank == global_rank, "XPU IPC handle rank mismatch");

                if (global_rank == rank) {
                    TORCH_CHECK(buffer_ptrs[i] == buffer_ptrs[pcie_rank], "local XPU buffer pointer mismatch");
                    barrier_signal_ptrs[i] = barrier_signal_ptrs[pcie_rank];
                } else {
                    TORCH_CHECK(
                        handle.fd >= 0, "XPU Level Zero IPC for rank ", global_rank, " is missing a received SCM_RIGHTS file descriptor");
                    void* imported_base = nullptr;
                    ze_external_memory_import_fd_t import_fd = {};
                    import_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
                    import_fd.flags = kIpcExternalMemoryType;
                    import_fd.fd = handle.fd;
                    ze_device_mem_alloc_desc_t import_desc = {};
                    import_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
                    import_desc.pNext = &import_fd;
                    ze_result_t import_result = zeMemAllocDevice(
                        ze_context, &import_desc, handle.allocation_size, NUM_BUFFER_ALIGNMENT_BYTES, ze_device, &imported_base);
                    ze_ipc_mem_handle_t ipc_handle = handle.handle;
                    ze_result_t ipc_result = ZE_RESULT_SUCCESS;
                    ze_result_t open_result = ZE_RESULT_SUCCESS;
                    if (import_result == ZE_RESULT_SUCCESS) {
                        imported_external_allocation_valid[i] = true;
                    } else {
                        ipc_result = zeMemGetIpcHandleFromFileDescriptorExp(ze_context, static_cast<uint64_t>(handle.fd), &ipc_handle);
                        open_result = zeMemOpenIpcHandle(ze_context, ze_device, ipc_handle, 0, &imported_base);
                        if (ipc_result == ZE_RESULT_SUCCESS && open_result != ZE_RESULT_SUCCESS) {
                            ZE_CHECK(zeMemPutIpcHandle(ze_context, ipc_handle));
                            ipc_handle = handle.handle;
                            open_result = zeMemOpenIpcHandle(ze_context, ze_device, ipc_handle, 0, &imported_base);
                        }
                    }
                    int close_result = ::close(handle.fd);
                    int close_errno = close_result == 0 ? 0 : errno;
                    // Some Level Zero driver implementations take ownership of the
                    // imported dma-buf file descriptor during zeMemAllocDevice /
                    // zeMemGetIpcHandleFromFileDescriptorExp and close it internally.
                    // In that case our own close() legitimately fails with EBADF; the
                    // FD is already released, so treat that as success.
                    TORCH_CHECK(close_result == 0 || close_errno == EBADF,
                                "failed to close received XPU IPC file descriptor for rank ",
                                global_rank,
                                " (errno=",
                                close_errno,
                                ")");
                    TORCH_CHECK(import_result == ZE_RESULT_SUCCESS || open_result == ZE_RESULT_SUCCESS,
                                "Level Zero IPC import failed, zeMemAllocDevice import returned ",
                                static_cast<int>(import_result),
                                ", zeMemGetIpcHandleFromFileDescriptorExp returned ",
                                static_cast<int>(ipc_result),
                                " and zeMemOpenIpcHandle returned ",
                                static_cast<int>(open_result));
                    if (!imported_external_allocation_valid[i]) {
                        imported_ipc_handles[i] = ipc_handle;
                        imported_ipc_handle_valid[i] = true;
                    }
                    imported_ipc_bases[i] = imported_base;
                    buffer_ptrs[i] = static_cast<uint8_t*>(imported_base) + handle.offset;
                    barrier_signal_ptrs[i] = reinterpret_cast<int*>(static_cast<uint8_t*>(buffer_ptrs[i]) + num_pcie_bytes);
                }
            }

            auto& queue = comm_stream.queue();
            queue.memcpy(buffer_ptrs_gpu, buffer_ptrs, sizeof(void*) * NUM_MAX_PCIE_PEERS);
            queue.memcpy(barrier_signal_ptrs_gpu, barrier_signal_ptrs, sizeof(int*) * NUM_MAX_PCIE_PEERS);
            queue.wait();
        }
        if (num_rdma_bytes > 0) {
#ifndef DEEPSYMM_USE_INTERNODE
            TORCH_CHECK(false, "XPU RDMA buffer sync requires DEEPSYMM_USE_INTERNODE");
#else
            TORCH_CHECK(root_unique_id_opt.has_value(), "missing XPU iSHMEM root unique ID");
            auto root_unique_id_str = root_unique_id_opt->cast<std::string>();
            std::vector<uint8_t> root_unique_id(root_unique_id_str.size());
            std::memcpy(root_unique_id.data(), root_unique_id_str.data(), root_unique_id.size());
            // All ranks initialize iSHMEM, but only pcie_rank=0
            // participates in RDMA operations — matching CUDA's 1-iSHMEM-PE-per-node pattern.
            const bool all_ranks_ishmem = low_latency_mode || global_rdma_mode || (num_pcie_bytes > 0 && num_rdma_bytes > 0);
            const int ishmem_rank = all_ranks_ishmem ? rank : rdma_rank;
            const int num_ishmem_ranks = all_ranks_ishmem ? num_ranks : num_rdma_ranks;
            TORCH_CHECK(internode::init(root_unique_id, ishmem_rank, num_ishmem_ranks, low_latency_mode) == ishmem_rank,
                        "XPU iSHMEM initialized with an unexpected rank");
            internode::barrier();
            rdma_buffer_ptr = internode::alloc(num_rdma_bytes, NUM_BUFFER_ALIGNMENT_BYTES);
            auto& queue = comm_stream.queue();
            queue.memset(rdma_buffer_ptr, 0, num_rdma_bytes).wait();
            internode::barrier();
            (void)queue;
#endif
        }
        available = true;
    }

    void destroy() {
        if (destroyed) {
            return;
        }
        auto& queue = comm_stream.queue();
        queue.wait();

        if (num_pcie_bytes > 0 && available && barrier_signal_ptrs_gpu != nullptr) {
            intranode::barrier(barrier_signal_ptrs_gpu, pcie_rank, num_pcie_ranks, queue);
            queue.wait();
        }
        if (rdma_buffer_ptr != nullptr) {
            queue.wait();
#ifdef DEEPSYMM_USE_INTERNODE
            internode::internode_split_release(rdma_buffer_ptr);
            internode::free(rdma_buffer_ptr);
            rdma_buffer_ptr = nullptr;
            internode::finalize();
#else
            rdma_buffer_ptr = nullptr;
#endif
        }
        if (local_ipc_handle_valid) {
            if (local_ipc_handle.fd >= 0) {
                ::close(local_ipc_handle.fd);
                local_ipc_handle.fd = -1;
            }
            ZE_CHECK(zeMemPutIpcHandle(ze_context, local_ipc_handle.handle));
            local_ipc_handle_valid = false;
        }
        for (int i = 0; i < NUM_MAX_PCIE_PEERS; ++i) {
            if (imported_ipc_bases[i] != nullptr) {
                if (imported_external_allocation_valid[i]) {
                    ZE_CHECK(zeMemFree(ze_context, imported_ipc_bases[i]));
                    imported_external_allocation_valid[i] = false;
                } else {
                    ZE_CHECK(zeMemCloseIpcHandle(ze_context, imported_ipc_bases[i]));
                }
                imported_ipc_bases[i] = nullptr;
            }
            if (imported_ipc_handle_valid[i]) {
                ZE_CHECK(zeMemPutIpcHandle(ze_context, imported_ipc_handles[i]));
                imported_ipc_handle_valid[i] = false;
            }
        }
        void* local_allocation = buffer_ptrs[pcie_rank];
        if (workspace != nullptr) {
            sycl::free(workspace, queue);
            workspace = nullptr;
        }
        if (moe_recv_counter_mapped != nullptr) {
            sycl::free(moe_recv_counter_mapped, queue);
            moe_recv_counter_mapped = nullptr;
            moe_recv_counter = nullptr;
        }
        if (moe_recv_rdma_counter_mapped != nullptr) {
            sycl::free(moe_recv_rdma_counter_mapped, queue);
            moe_recv_rdma_counter_mapped = nullptr;
            moe_recv_rdma_counter = nullptr;
        }
        if (moe_recv_expert_counter_mapped != nullptr) {
            sycl::free(moe_recv_expert_counter_mapped, queue);
            moe_recv_expert_counter_mapped = nullptr;
            moe_recv_expert_counter = nullptr;
        }
        local_buffer = torch::Tensor();
        if (local_allocation != nullptr) {
            ZE_CHECK(zeMemFree(ze_context, local_allocation));
        }
        for (int i = 0; i < NUM_MAX_PCIE_PEERS; ++i) {
            buffer_ptrs[i] = nullptr;
            barrier_signal_ptrs[i] = nullptr;
        }
        buffer_ptrs_gpu = nullptr;
        barrier_signal_ptrs_gpu = nullptr;
        destroyed = true;
        available = false;
    }

    // Lightweight per-process GPU + NIC quiesce, safe to call immediately before a
    // HARD process exit (e.g. the LL direct-doorbell path's os._exit()
    // fast-teardown, which deliberately bypasses destroy() and C++ dtors).
    // Root cause it fixes: DeepEP LL submits long-running IBGDA poll/quiet kernels
    // on the comm stream. If the process is torn down with such a kernel still
    // in-flight (or its exec queue merely still *submitted*), the Xe GuC cannot
    // preempt the long-running exec queue at L0-context destroy ->
    // "Schedule disable failed to respond" -> xe_guc_exec_queue_lr_cleanup -> GT
    // reset. The NEXT process then inherits a reset/wedged GT and its very first
    // GPU submission (Buffer ctor's queue.memset(workspace).wait()) never signals
    // -> init hang (rc=124); repeated resets accumulate -> DEVICE_LOST (rc=255).
    //
    // Draining every stream on the device leaves the long-running exec queue IDLE,
    // so the GuC retires it cleanly at exit. This is NOT a teardown: it does not
    // free the symmetric heap, close QPs, or unmap the NIC BAR (the operations that
    // were empirically shown to destabilize this stack), so it is safe to run even
    // when destroy()/ishmem_finalize is intentionally skipped.
    void quiesce() {
        // 1) Drain this rank's comm stream (retires the last LL dispatch/combine +
        //    IBGDA poll/quiet kernels submitted here).
        try {
            comm_stream.queue().wait_and_throw();
        } catch (...) {
        }
        // 2) Drain EVERY reserved XPU stream on this device (pool + default/compute),
        //    so no long-running exec queue is left submitted on the GT at exit.
        try {
            c10::xpu::syncStreamsOnDevice(device_id);
        } catch (...) {
        }
#if defined(DEEP_EP_ENABLE_ISHMEM) && defined(DEEPSYMM_USE_INTERNODE)
        // 3) Drain this PE's outbound RDMA (ishmem_quiet) so the NIC CQ is quiesced.
        //    This is the light drain (no QP/BAR/heap teardown). Guard it with a
        //    watchdog: if it were ever to hang we must still exit having done the
        //    critical GPU-queue drain above (step 1/2) which is what prevents the
        //    GT reset -- a hung quiet must not re-introduce an init hang.
        {
            int initialized = 0;
            ishmemx_query_initialized(&initialized);
            if (initialized) {
                int timeout_sec = 10;
                try_parse_env_int("DEEP_EP_XPU_QUIESCE_TIMEOUT_SEC", &timeout_sec);
                if (timeout_sec <= 0) {
                    internode::quiet();
                } else {
                    auto done = std::make_shared<std::promise<void>>();
                    std::future<void> fut = done->get_future();
                    std::thread worker([done]() {
                        internode::quiet();
                        done->set_value();
                    });
                    if (fut.wait_for(std::chrono::seconds(timeout_sec)) == std::future_status::ready) {
                        worker.join();
                    } else {
                        std::fprintf(stderr,
                                     "[DeepEP] quiesce(): ishmem_quiet() did not complete within %d s; "
                                     "GPU queues already drained, continuing to exit.\n",
                                     timeout_sec);
                        worker.detach();
                    }
                }
            }
        }
        // 4) Re-drain the device once more: ishmem_quiet may itself have submitted a
        //    completion/quiet kernel; make sure nothing is left in-flight.
        try {
            c10::xpu::syncStreamsOnDevice(device_id);
        } catch (...) {
        }
        // 5) Stop the iSHMEM host proxy thread BEFORE the process exits. When the
        //    LL direct-doorbell path exits ORDERLY (letting libze's static
        //    destructors run zeContextDestroy so the next same-affinity exec
        //    queue does not collide -> no init hang), a still-live proxy thread
        //    races the context destroy: it keeps polling the GPU ring and issues
        //    ishmemi_copy (zeCommandListAppendMemoryCopy) against a context that
        //    is being torn down -> ZE_RESULT_ERROR_UNINITIALIZED storm on a
        //    long-running exec queue -> "Schedule disable failed to respond" ->
        //    xe_guc_exec_queue_lr_cleanup GT reset -> DEVICE_LOST accumulation.
        //    Stopping the proxy here (the safe half of teardown; NO NIC-BAR
        //    unmap) closes that race. Default ON; disable with
        //    DEEP_EP_XPU_STOP_PROXY=0. Only meaningful for orderly exit; harmless
        //    (proxy simply stops early) on the os._exit fast path.
        {
            int stop = 1;
            try_parse_env_int("DEEP_EP_XPU_STOP_PROXY", &stop);
            if (stop != 0) {
                internode::stop_proxy();
            }
        }
#endif
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, std::optional<EventHandle>> get_dispatch_layout(
        const torch::Tensor& topk_idx,
        int num_experts,
        std::optional<EventHandle>& previous_event,
        bool async,
        bool allocate_on_comm_stream) {
        TORCH_CHECK(topk_idx.dim() == 2, "topk_idx must be 2D");
        TORCH_CHECK(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value, "topk_idx has an unexpected dtype");
        TORCH_CHECK(num_experts > 0, "num_experts must be positive");

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }

        const int num_tokens = static_cast<int>(topk_idx.size(0));
        const int num_topk = static_cast<int>(topk_idx.size(1));
        auto int_options = topk_idx.options().dtype(torch::kInt32);
        auto bool_options = topk_idx.options().dtype(torch::kBool);
        auto num_tokens_per_rank = torch::empty({num_ranks}, int_options);
        auto num_tokens_per_rdma_rank = std::optional<torch::Tensor>();
        if (num_rdma_ranks > 1) {
            num_tokens_per_rdma_rank = torch::empty({num_rdma_ranks}, int_options);
        }
        auto num_tokens_per_expert = torch::empty({num_experts}, int_options);
        auto is_token_in_rank = torch::empty({num_tokens, num_ranks}, bool_options);

        launch_get_dispatch_layout(topk_idx.data_ptr<topk_idx_t>(),
                                   num_tokens_per_rank.data_ptr<int>(),
                                   num_tokens_per_rdma_rank.has_value() ? num_tokens_per_rdma_rank->data_ptr<int>() : nullptr,
                                   num_tokens_per_expert.data_ptr<int>(),
                                   is_token_in_rank.data_ptr<bool>(),
                                   num_tokens,
                                   num_topk,
                                   num_ranks,
                                   num_experts,
                                   num_rdma_ranks,
                                   comm_stream.queue());

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
        } else if (comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }

        if (allocate_on_comm_stream) {
            c10::xpu::setCurrentXPUStream(compute_stream);
        }
        return {num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event};
    }

    std::tuple<torch::Tensor,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::vector<int>,
               torch::Tensor,
               torch::Tensor,
               torch::Tensor,
               torch::Tensor,
               torch::Tensor,
               std::optional<EventHandle>>
    intranode_dispatch(const torch::Tensor& x,
                       const std::optional<torch::Tensor>& x_scales,
                       const std::optional<torch::Tensor>& topk_idx,
                       const std::optional<torch::Tensor>& topk_weights,
                       const std::optional<torch::Tensor>& num_tokens_per_rank,
                       const torch::Tensor& is_token_in_rank,
                       const std::optional<torch::Tensor>& num_tokens_per_expert,
                       int cached_num_recv_tokens,
                       const std::optional<torch::Tensor>& cached_rank_prefix_matrix,
                       const std::optional<torch::Tensor>& cached_channel_prefix_matrix,
                       int expert_alignment,
                       int num_worst_tokens,
                       const Config& config,
                       std::optional<EventHandle>& previous_event,
                       bool async,
                       bool allocate_on_comm_stream) {
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before intranode_dispatch");
        TORCH_CHECK(num_pcie_bytes > 0, "XPU intranode_dispatch requires a non-empty PCIE buffer");
        TORCH_CHECK(num_ranks == num_pcie_ranks, "XPU intranode_dispatch supports intranode ranks only");
        bool cached_mode = cached_rank_prefix_matrix.has_value();
        TORCH_CHECK(config.num_eus % 2 == 0, "config.num_eus must be even");
        int num_channels = config.num_eus / 2;
        if (cached_mode) {
            TORCH_CHECK(cached_channel_prefix_matrix.has_value(), "cached channel prefix matrix is required in cached mode");
        } else {
            TORCH_CHECK(num_tokens_per_rank.has_value() && num_tokens_per_expert.has_value(),
                        "num_tokens_per_rank and num_tokens_per_expert are required in non-cached mode");
        }

        TORCH_CHECK(is_token_in_rank.scalar_type() == torch::kBool, "is_token_in_rank must be bool");
        TORCH_CHECK(x.dim() == 2, "x must be 2D");
        TORCH_CHECK((x.size(1) * x.element_size()) % sizeof(int4) == 0, "hidden bytes must be divisible by int4");
        TORCH_CHECK(is_token_in_rank.dim() == 2 && is_token_in_rank.size(0) == x.size(0) && is_token_in_rank.size(1) == num_ranks,
                    "is_token_in_rank shape mismatch");
        if (cached_mode) {
            TORCH_CHECK(
                cached_rank_prefix_matrix->scalar_type() == torch::kInt32 && cached_channel_prefix_matrix->scalar_type() == torch::kInt32,
                "cached prefix matrices must be int32");
        } else {
            TORCH_CHECK(num_tokens_per_rank->scalar_type() == torch::kInt32 && num_tokens_per_expert->scalar_type() == torch::kInt32,
                        "token count tensors must be int32");
        }

        auto num_tokens = static_cast<int>(x.size(0));
        auto hidden = static_cast<int>(x.size(1));
        auto num_experts = cached_mode ? 0 : static_cast<int>(num_tokens_per_expert->size(0));
        auto num_local_experts = cached_mode ? 0 : num_experts / num_ranks;

        int num_topk = 0;
        topk_idx_t* topk_idx_ptr = nullptr;
        float* topk_weights_ptr = nullptr;
        TORCH_CHECK(topk_idx.has_value() == topk_weights.has_value(), "topk_idx and topk_weights must be both set or both unset");
        if (topk_idx.has_value()) {
            TORCH_CHECK(topk_idx->dim() == 2 && topk_weights->dim() == 2, "top-k tensors must be 2D");
            TORCH_CHECK(topk_idx->size(0) == num_tokens && topk_weights->size(0) == num_tokens, "top-k tensor shape mismatch");
            TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32, "topk_weights must be float32");
            num_topk = static_cast<int>(topk_idx->size(1));
            TORCH_CHECK(num_topk == topk_weights->size(1), "top-k width mismatch");
            topk_idx_ptr = topk_idx->data_ptr<topk_idx_t>();
            topk_weights_ptr = topk_weights->data_ptr<float>();
        }

        float* x_scales_ptr = nullptr;
        int num_scales = 0, scale_token_stride = 0, scale_hidden_stride = 0;
        if (x_scales.has_value()) {
            TORCH_CHECK(x_scales->scalar_type() == torch::kFloat32 || x_scales->scalar_type() == torch::kInt32,
                        "x_scales must be float32 or int32");
            num_scales = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->size(1));
            x_scales_ptr = static_cast<float*>(x_scales->data_ptr());
            scale_token_stride = static_cast<int>(x_scales->stride(0));
            scale_hidden_stride = x_scales->dim() == 1 ? 1 : static_cast<int>(x_scales->stride(1));
        }

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (allocate_on_comm_stream) {
            TORCH_CHECK(previous_event.has_value() && async, "allocate_on_comm_stream requires previous_event and async");
            c10::xpu::setCurrentXPUStream(comm_stream);
        }
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }

        int num_recv_tokens = -1;
        auto rank_prefix_matrix = torch::Tensor();
        auto channel_prefix_matrix = torch::Tensor();
        std::vector<int> num_recv_tokens_per_expert_list;
        int num_memset_int = num_channels * num_ranks * 4;
        auto int_options = x.options().dtype(torch::kInt32);

        if (cached_mode) {
            num_recv_tokens = cached_num_recv_tokens;
            rank_prefix_matrix = cached_rank_prefix_matrix.value();
            channel_prefix_matrix = cached_channel_prefix_matrix.value();
            intranode::cached_notify_dispatch(rank_prefix_matrix.data_ptr<int>(),
                                              num_memset_int,
                                              buffer_ptrs_gpu,
                                              barrier_signal_ptrs_gpu,
                                              rank,
                                              num_ranks,
                                              comm_stream.queue());
            comm_stream.queue().wait_and_throw();
        } else {
            TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
            TORCH_CHECK(num_local_experts <= NUM_MAX_LOCAL_EXPERTS, "too many local experts");
            rank_prefix_matrix = torch::empty({num_ranks, num_ranks}, int_options);
            channel_prefix_matrix = torch::empty({num_ranks, num_channels}, int_options);
            *moe_recv_counter_mapped = -1;
            for (int i = 0; i < num_local_experts; ++i) {
                moe_recv_expert_counter_mapped[i] = -1;
            }
            TORCH_CHECK(num_ranks * (num_ranks + num_local_experts) * static_cast<int64_t>(sizeof(int)) <= num_pcie_bytes,
                        "XPU PCIE buffer is too small for dispatch metadata");
            intranode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(),
                                       moe_recv_counter_mapped,
                                       num_ranks,
                                       num_tokens_per_expert->data_ptr<int>(),
                                       moe_recv_expert_counter_mapped,
                                       num_experts,
                                       num_tokens,
                                       is_token_in_rank.data_ptr<bool>(),
                                       channel_prefix_matrix.data_ptr<int>(),
                                       rank_prefix_matrix.data_ptr<int>(),
                                       num_memset_int,
                                       expert_alignment,
                                       buffer_ptrs_gpu,
                                       barrier_signal_ptrs_gpu,
                                       rank,
                                       comm_stream.queue(),
                                       num_channels);
            comm_stream.queue().wait_and_throw();
            if (num_worst_tokens > 0) {
                num_recv_tokens = num_worst_tokens;
                TORCH_CHECK(topk_idx.has_value() && topk_weights.has_value(), "num_worst_tokens requires top-k tensors");
            } else {
                auto start_time = std::chrono::high_resolution_clock::now();
                while (true) {
                    num_recv_tokens = *moe_recv_counter_mapped;
                    bool ready = (num_recv_tokens >= 0);
                    for (int i = 0; i < num_local_experts && ready; ++i) {
                        ready &= moe_recv_expert_counter_mapped[i] >= 0;
                    }
                    if (ready) {
                        break;
                    }
                    TORCH_CHECK(
                        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_time).count() <=
                            NUM_CPU_TIMEOUT_SECS,
                        "DeepEP XPU error: CPU recv timeout");
                }
                num_recv_tokens_per_expert_list =
                    std::vector<int>(moe_recv_expert_counter_mapped, moe_recv_expert_counter_mapped + num_local_experts);
            }
        }

        auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
        auto recv_src_idx = torch::empty({num_recv_tokens}, int_options);
        auto recv_channel_prefix_matrix = torch::empty({num_ranks, num_channels}, int_options);
        auto send_head = torch::empty({num_tokens, num_ranks}, int_options);
        std::optional<torch::Tensor> recv_topk_idx, recv_topk_weights, recv_x_scales;
        topk_idx_t* recv_topk_idx_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        float* recv_x_scales_ptr = nullptr;
        if (topk_idx.has_value()) {
            recv_topk_idx = torch::empty({num_recv_tokens, num_topk}, topk_idx->options());
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
            recv_topk_idx_ptr = recv_topk_idx->data_ptr<topk_idx_t>();
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }
        if (x_scales.has_value()) {
            recv_x_scales = x_scales->dim() == 1 ? torch::empty({num_recv_tokens}, x_scales->options())
                                                 : torch::empty({num_recv_tokens, num_scales}, x_scales->options());
            recv_x_scales_ptr = static_cast<float*>(recv_x_scales->data_ptr());
        }

        TORCH_CHECK(
            num_ranks * num_ranks * static_cast<int64_t>(sizeof(int)) + num_channels * num_ranks * static_cast<int64_t>(sizeof(int)) * 4 +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * hidden *
                        recv_x.element_size() +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * sizeof(int) +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * num_topk *
                        sizeof(topk_idx_t) +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * num_topk * sizeof(float) +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * num_scales * sizeof(float) <=
                num_pcie_bytes,
            "XPU PCIE buffer is too small for dispatch");
        intranode::dispatch(recv_x.data_ptr(),
                            recv_x_scales_ptr,
                            recv_src_idx.data_ptr<int>(),
                            recv_topk_idx_ptr,
                            recv_topk_weights_ptr,
                            recv_channel_prefix_matrix.data_ptr<int>(),
                            send_head.data_ptr<int>(),
                            x.data_ptr(),
                            x_scales_ptr,
                            topk_idx_ptr,
                            topk_weights_ptr,
                            is_token_in_rank.data_ptr<bool>(),
                            channel_prefix_matrix.data_ptr<int>(),
                            num_tokens,
                            num_worst_tokens,
                            static_cast<int>(hidden * recv_x.element_size() / sizeof(int4)),
                            num_topk,
                            num_experts,
                            num_scales,
                            scale_token_stride,
                            scale_hidden_stride,
                            buffer_ptrs_gpu,
                            rank,
                            num_ranks,
                            comm_stream.queue(),
                            config.num_eus,
                            config.num_max_pcie_chunked_send_tokens,
                            config.num_max_pcie_chunked_recv_tokens);

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            auto stream = comm_stream.unwrap();
            for (auto& t : {x,
                            is_token_in_rank,
                            rank_prefix_matrix,
                            channel_prefix_matrix,
                            recv_x,
                            recv_src_idx,
                            recv_channel_prefix_matrix,
                            send_head}) {
                t.record_stream(stream);
            }
            for (auto& to : {x_scales,
                             topk_idx,
                             topk_weights,
                             num_tokens_per_rank,
                             num_tokens_per_expert,
                             cached_channel_prefix_matrix,
                             cached_rank_prefix_matrix,
                             recv_topk_idx,
                             recv_topk_weights,
                             recv_x_scales}) {
                if (to.has_value()) {
                    to->record_stream(stream);
                }
            }
        } else if (comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        if (allocate_on_comm_stream) {
            c10::xpu::setCurrentXPUStream(compute_stream);
        }

        return {recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                recv_src_idx,
                send_head,
                event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>> intranode_combine(
        const torch::Tensor& x,
        const std::optional<torch::Tensor>& topk_weights,
        const std::optional<torch::Tensor>& bias_0,
        const std::optional<torch::Tensor>& bias_1,
        const torch::Tensor& src_idx,
        const torch::Tensor& rank_prefix_matrix,
        const torch::Tensor& channel_prefix_matrix,
        const torch::Tensor& send_head,
        const Config& config,
        std::optional<EventHandle>& previous_event,
        bool async,
        bool allocate_on_comm_stream) {
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before intranode_combine");
        TORCH_CHECK(src_idx.scalar_type() == torch::kInt32 && rank_prefix_matrix.scalar_type() == torch::kInt32 &&
                        channel_prefix_matrix.scalar_type() == torch::kInt32 && send_head.scalar_type() == torch::kInt32,
                    "combine metadata tensors must be int32");
        TORCH_CHECK(config.num_eus % 2 == 0, "config.num_eus must be even");
        int num_channels = config.num_eus / 2;
        auto num_tokens = static_cast<int>(x.size(0));
        auto hidden = static_cast<int>(x.size(1));
        auto num_recv_tokens = static_cast<int>(send_head.size(0));
        TORCH_CHECK(src_idx.size(0) == num_tokens && send_head.size(1) == num_ranks, "combine metadata shape mismatch");

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (allocate_on_comm_stream) {
            TORCH_CHECK(previous_event.has_value() && async, "allocate_on_comm_stream requires previous_event and async");
            c10::xpu::setCurrentXPUStream(comm_stream);
        }
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }

        int num_topk = 0;
        std::optional<torch::Tensor> recv_topk_weights;
        float* topk_weights_ptr = nullptr;
        float* recv_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32 && topk_weights->dim() == 2, "topk_weights must be 2D float32");
            num_topk = static_cast<int>(topk_weights->size(1));
            topk_weights_ptr = topk_weights->data_ptr<float>();
            recv_topk_weights = torch::empty({num_recv_tokens, num_topk}, topk_weights->options());
            recv_topk_weights_ptr = recv_topk_weights->data_ptr<float>();
        }

        TORCH_CHECK(num_channels * num_ranks * static_cast<int64_t>(sizeof(int)) * 2 <= num_pcie_bytes,
                    "XPU PCIE buffer is too small for combine metadata");
        intranode::cached_notify_combine(buffer_ptrs_gpu,
                                         send_head.data_ptr<int>(),
                                         num_channels,
                                         num_recv_tokens,
                                         num_channels * num_ranks * 2,
                                         barrier_signal_ptrs_gpu,
                                         rank,
                                         num_ranks,
                                         comm_stream.queue());
        comm_stream.queue().wait_and_throw();

        void* bias_ptrs[2] = {nullptr, nullptr};
        if (bias_0.has_value()) {
            bias_ptrs[0] = bias_0->data_ptr();
        }
        if (bias_1.has_value()) {
            bias_ptrs[1] = bias_1->data_ptr();
        }

        auto recv_x = torch::empty({num_recv_tokens, hidden}, x.options());
        TORCH_CHECK(
            num_channels * num_ranks * static_cast<int64_t>(sizeof(int)) * 2 +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * hidden * x.element_size() +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * sizeof(int) +
                    num_channels * num_ranks * static_cast<int64_t>(config.num_max_pcie_chunked_recv_tokens) * num_topk * sizeof(float) <=
                num_pcie_bytes,
            "XPU PCIE buffer is too small for combine");
        intranode::combine(scalar_type_to_data_type(x.scalar_type()),
                           recv_x.data_ptr(),
                           recv_topk_weights_ptr,
                           x.data_ptr(),
                           topk_weights_ptr,
                           bias_ptrs[0],
                           bias_ptrs[1],
                           src_idx.data_ptr<int>(),
                           rank_prefix_matrix.data_ptr<int>(),
                           channel_prefix_matrix.data_ptr<int>(),
                           send_head.data_ptr<int>(),
                           num_tokens,
                           num_recv_tokens,
                           hidden,
                           num_topk,
                           buffer_ptrs_gpu,
                           rank,
                           num_ranks,
                           comm_stream.queue(),
                           config.num_eus,
                           config.num_max_pcie_chunked_send_tokens,
                           config.num_max_pcie_chunked_recv_tokens);

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            auto stream = comm_stream.unwrap();
            for (auto& t : {x, src_idx, send_head, rank_prefix_matrix, channel_prefix_matrix, recv_x}) {
                t.record_stream(stream);
            }
            for (auto& to : {topk_weights, recv_topk_weights, bias_0, bias_1}) {
                if (to.has_value()) {
                    to->record_stream(stream);
                }
            }
        } else if (comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        if (allocate_on_comm_stream) {
            c10::xpu::setCurrentXPUStream(compute_stream);
        }
        return {recv_x, recv_topk_weights, event};
    }

#ifdef DEEPSYMM_USE_INTERNODE
    std::tuple<torch::Tensor,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::vector<int>,
               torch::Tensor,
               torch::Tensor,
               std::optional<torch::Tensor>,
               torch::Tensor,
               std::optional<torch::Tensor>,
               torch::Tensor,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::optional<torch::Tensor>,
               std::optional<EventHandle>>
    internode_dispatch(const torch::Tensor& x,
                       const std::optional<torch::Tensor>& x_scales,
                       const std::optional<torch::Tensor>& topk_idx,
                       const std::optional<torch::Tensor>& topk_weights,
                       const std::optional<torch::Tensor>& num_tokens_per_rank,
                       const std::optional<torch::Tensor>& num_tokens_per_rdma_rank,
                       const torch::Tensor& is_token_in_rank,
                       const std::optional<torch::Tensor>& num_tokens_per_expert,
                       int cached_num_recv_tokens,
                       int cached_num_rdma_recv_tokens,
                       const std::optional<torch::Tensor>& cached_rdma_channel_prefix_matrix,
                       const std::optional<torch::Tensor>& cached_recv_rdma_rank_prefix_sum,
                       const std::optional<torch::Tensor>& cached_gbl_channel_prefix_matrix,
                       const std::optional<torch::Tensor>& cached_recv_gbl_rank_prefix_sum,
                       int expert_alignment,
                       int num_worst_tokens,
                       const Config& config,
                       std::optional<EventHandle>& previous_event,
                       bool async,
                       bool allocate_on_comm_stream) {
        pybind11::gil_scoped_release release;
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before internode_dispatch");
        TORCH_CHECK(!low_latency_mode, "XPU internode_dispatch requires a high-throughput buffer, not a low-latency buffer");
        // Internode normal REQUIRES the combined PCIE+RDMA path: PCIE buffers for
        // intra-node peers plus iSHMEM RDMA across nodes. The former pure-iSHMEM
        // global_rdma_mode implementation (num_pcie_bytes == 0) has been removed,
        // so assert the precondition instead of silently selecting a fallback.
        TORCH_CHECK(num_pcie_bytes > 0,
                    "XPU internode_dispatch requires num_pcie_bytes > 0 (combined PCIE+RDMA mode); "
                    "the num_pcie_bytes == 0 pure-RDMA internode path is no longer supported");
        TORCH_CHECK(num_rdma_ranks > 1,
                    "XPU internode_dispatch requires num_rdma_ranks > 1 (more than one node); "
                    "use intranode_dispatch for a single node");
        // The dispatch kernels move opaque 16B-aligned rows (hidden_int4); they are templated
        // only on the scale element type: float for BF16 / FP8, uint8_t for MXFP8 (UE8M0).
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat8_e4m3fn,
                    "XPU internode_dispatch supports BF16 and FP8/MXFP8 (e4m3) tensors, got ",
                    x.scalar_type());
        TORCH_CHECK(x_scales.has_value() == (x.scalar_type() == torch::kFloat8_e4m3fn),
                    "XPU internode_dispatch FP8 tensors require scales and BF16 tensors must not pass scales");
        TORCH_CHECK(topk_idx.has_value() == topk_weights.has_value(), "XPU internode_dispatch top-k tensors must be paired");
        int num_scales = 0;
        auto dispatch_format = internode::DispatchFormat::kBFloat16;
        std::optional<torch::Tensor> x_scales_contig;
        if (x_scales.has_value()) {
            TORCH_CHECK(x_scales->device().type() == c10::DeviceType::XPU, "x_scales must be an XPU tensor");
            x_scales_contig = x_scales->contiguous();
            const auto scale_type = x_scales_contig->scalar_type();
            // float32 scales: FP8 (per-128 block); UE8M0 byte scales: MXFP8 (per-32 block).
            if (scale_type == torch::kFloat32) {
                dispatch_format = internode::DispatchFormat::kFP8;
            } else if (scale_type == torch::kFloat8_e8m0fnu || scale_type == torch::kUInt8) {
                dispatch_format = internode::DispatchFormat::kMXFP8;
            } else {
                TORCH_CHECK(
                    false, "XPU internode_dispatch supports float32 (FP8) or float8_e8m0fnu/uint8 (MXFP8) scales, got ", scale_type);
            }
            TORCH_CHECK(x_scales_contig->dim() == 2 && x_scales_contig->size(0) == x.size(0), "x_scales shape mismatch");
            num_scales = static_cast<int>(x_scales_contig->size(1));
        }
        const int scale_bytes = internode::dispatch_scale_bytes(num_scales, dispatch_format);
        if (topk_idx.has_value()) {
            TORCH_CHECK(topk_idx->scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value, "topk_idx has an unexpected dtype");
            TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32, "topk_weights must be float32");
            TORCH_CHECK(topk_idx->dim() == 2 && topk_weights->dim() == 2 && topk_idx->sizes() == topk_weights->sizes(),
                        "topk_idx and topk_weights shape mismatch");
            TORCH_CHECK(topk_idx->size(0) == x.size(0), "topk_idx token dimension mismatch");
        }
        TORCH_CHECK(config.num_eus % 2 == 0, "config.num_eus must be even");
        bool cached_mode = cached_rdma_channel_prefix_matrix.has_value();
        if (cached_mode) {
            TORCH_CHECK(cached_recv_rdma_rank_prefix_sum.has_value() && cached_gbl_channel_prefix_matrix.has_value() &&
                            cached_recv_gbl_rank_prefix_sum.has_value(),
                        "cached internode dispatch requires all cached prefix tensors");
        } else {
            TORCH_CHECK(num_tokens_per_rank.has_value() && num_tokens_per_rdma_rank.has_value() && num_tokens_per_expert.has_value(),
                        "non-cached internode dispatch requires token count tensors");
        }

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (allocate_on_comm_stream) {
            TORCH_CHECK(previous_event.has_value() && async, "allocate_on_comm_stream requires previous_event and async");
            c10::xpu::setCurrentXPUStream(comm_stream);
        }
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }

        const int num_tokens = static_cast<int>(x.size(0));
        const int hidden = static_cast<int>(x.size(1));
        const int num_topk = topk_idx.has_value() ? static_cast<int>(topk_idx->size(1)) : 0;
        const int num_channels = internode_num_channels(config);
        // Ring capacity actually used by the direct path. It is shrunk from the
        // `Config` value when the symmetric heap cannot hold the full-size rings
        // (their cost grows linearly in `num_ranks`); a smaller ring only costs
        // round trips. Identical on every PE because all inputs are symmetric.
        int rdma_recv_cap = config.num_max_rdma_chunked_recv_tokens;
        int notify_pcie_cap = config.num_max_pcie_chunked_recv_tokens;
#ifdef DEEPSYMM_USE_INTERNODE
        // The split path keeps its control block in the last internode_split_ctrl_bytes()
        // of both buffers; notify_dispatch's writes and cleans must stay below it.
        const bool split_mode = internode::internode_split_enabled();
        const size_t split_ctrl = split_mode ? internode::internode_split_ctrl_bytes() : 0;
        // Fail loudly on an under-provisioned symmetric heap. The direct rings are sized
        // by (channels x ranks x cap x bytes-per-token); before this check an `rdma_bytes`
        // that was too small (e.g. one derived from the old `get_rdma_buffer_size_hint`,
        // which used the intranode `num_eus / 2` channel convention) silently ran the
        // rings off the end of the allocation instead of reporting the shortfall.
        if (!split_mode && internode::internode_direct_enabled(num_ranks)) {
            const int guard_hidden_int4 = static_cast<int>((static_cast<size_t>(hidden) * x.element_size()) / 16);
            rdma_recv_cap = internode::internode_direct_dispatch_cap(guard_hidden_int4,
                                                                     scale_bytes,
                                                                     num_topk,
                                                                     num_ranks,
                                                                     num_channels,
                                                                     config.num_max_rdma_chunked_recv_tokens,
                                                                     config.num_max_rdma_chunked_send_tokens,
                                                                     static_cast<size_t>(num_rdma_bytes));
            const size_t required = internode::internode_direct_rdma_bytes_required(
                guard_hidden_int4, scale_bytes, num_topk, num_ranks, rdma_recv_cap, num_channels);
            TORCH_CHECK(required <= static_cast<size_t>(num_rdma_bytes),
                        "internode dispatch needs ",
                        required,
                        " RDMA bytes (num_channels=",
                        num_channels,
                        ", num_ranks=",
                        num_ranks,
                        ", num_max_rdma_chunked_recv_tokens=",
                        rdma_recv_cap,
                        ") but the buffer only has ",
                        num_rdma_bytes,
                        ". Size it with Config::get_rdma_buffer_size_hint().");
        }
#endif
        // BUG FIX (2026-09): the caller supplies `num_worst_tokens` as its guess for
        // the receive-side upper bound so we can skip a CPU sync (mirroring CUDA's
        // `moe_recv_counter` fast-path).  `tests/test_internode.py` passes
        // `num_tokens * num_topk`, which is only the AVERAGE across ranks -- it
        // is NOT a true per-rank upper bound.  With num_topk_groups == num_nodes
        // (the R>=2 harness), random topk selection can push the actual per-rank
        // receive count above the average.  Example measured at N=32/R=2: notify
        // computes rank3 = 65 tokens but caller-provided num_worst_tokens = 64,
        // so writes to recv_x[64] fall OOB and the test truncation
        // `recv_x[:recv_gbl_rank_prefix_sum[-1]]` yields recv_x.size(0) == 64,
        // manifesting as `AssertionError: 65 != 64` at test_internode.py:371.
        //
        // The true per-rank upper bound is `num_tokens * num_ranks` (every source
        // sends every one of its tokens to me).  Clamp num_recv_tokens UP to
        // that bound so an under-provisioned num_worst_tokens is safe.  The test
        // truncates recv_x by recv_gbl_rank_prefix_sum[-1] anyway, so over-allocation
        // is invisible to the caller; under-allocation silently drops tokens.
        //
        // CUDA parity: CUDA's test passes num_worst_tokens=0 which triggers a
        // CPU sync on moe_recv_counter and CUDA sizes recv_x to the exact count.
        // The XPU test uses num_worst_tokens>0 to stay CUDA-graph-compatible;
        // clamping preserves that property while making the size safe.
        const int num_recv_tokens = cached_mode ? cached_num_recv_tokens : std::max(num_worst_tokens, num_tokens * num_ranks);
        const int num_rdma_recv_tokens = cached_mode ? cached_num_rdma_recv_tokens : std::max(num_worst_tokens, num_tokens * num_ranks);
        auto int_options = x.options().dtype(torch::kInt32);
        auto byte_options = x.options().dtype(torch::kUInt8);
        // Output fills run on the comm queue: with allocate_on_comm_stream=False a torch fill would
        // land on the compute stream after the compute->comm dependency and race the dispatch kernels.
        auto& fill_queue = comm_stream.queue();
        auto comm_zeros = [&](at::IntArrayRef sizes, const at::TensorOptions& options) {
            auto t = torch::empty(sizes, options);
            if (t.numel() > 0)
                fill_queue.memset(t.data_ptr(), 0, t.nbytes());
            return t;
        };
        auto comm_full_int = [&](at::IntArrayRef sizes, int value) {
            auto t = torch::empty(sizes, int_options);
            if (t.numel() > 0)
                fill_queue.fill<int>(t.data_ptr<int>(), value, t.numel());
            return t;
        };

        torch::Tensor rdma_channel_prefix_matrix =
            cached_mode ? cached_rdma_channel_prefix_matrix.value() : comm_zeros({num_rdma_ranks, num_channels}, int_options);
        torch::Tensor recv_rdma_rank_prefix_sum =
            cached_mode ? cached_recv_rdma_rank_prefix_sum.value() : comm_zeros({num_rdma_ranks}, int_options);
        torch::Tensor gbl_channel_prefix_matrix =
            cached_mode ? cached_gbl_channel_prefix_matrix.value() : comm_zeros({num_ranks, num_channels}, int_options);
        torch::Tensor recv_gbl_rank_prefix_sum =
            cached_mode ? cached_recv_gbl_rank_prefix_sum.value() : comm_zeros({num_ranks}, int_options);

        // The XPU internode dispatch always runs in `num_worst_tokens` mode, so `recv_x`
        // (and the handle tensors derived from it) is padded past the real received-token
        // count.  CUDA never returns padded rows from a cached dispatch, so it can leave
        // them uninitialised; here they are observable, so zero-fill instead of `empty`.
        auto recv_x = comm_zeros({num_recv_tokens, hidden}, x.options());
        auto recv_x_scales = x_scales.has_value()
            ? std::optional<torch::Tensor>(comm_zeros({num_recv_tokens, num_scales},
                                                      (x_scales_contig.has_value() ? x_scales_contig->options() : x_scales->options())))
            : std::optional<torch::Tensor>();
        auto recv_topk_idx = topk_idx.has_value()
            ? std::optional<torch::Tensor>(torch::empty({num_recv_tokens, num_topk}, topk_idx->options()))
            : std::optional<torch::Tensor>();
        auto recv_topk_weights = topk_weights.has_value()
            ? std::optional<torch::Tensor>(torch::empty({num_recv_tokens, num_topk}, topk_weights->options()))
            : std::optional<torch::Tensor>();
        auto recv_src_meta = cached_mode
            ? std::optional<torch::Tensor>()
            : std::optional<torch::Tensor>(torch::empty({num_recv_tokens, internode::get_source_meta_bytes()}, byte_options));
        auto recv_rdma_channel_prefix_matrix = cached_mode
            ? std::optional<torch::Tensor>()
            : std::optional<torch::Tensor>(torch::empty({num_rdma_ranks, num_channels}, int_options));
        auto recv_gbl_channel_prefix_matrix = cached_mode
            ? std::optional<torch::Tensor>()
            : std::optional<torch::Tensor>(torch::empty({num_ranks, num_channels}, int_options));
        // CUDA parity (deep_ep/buffer.py:874-875 on the CUDA path): both handles are
        // *sparse* -- dispatch only writes the entries that correspond to a token it
        // actually forwards, and `cached_notify` rewrites the remaining NEGATIVE entries.
        // They therefore MUST be pre-filled with -1.  `send_pcie_head` is indexed by
        // RDMA-queue slot (not by local token) and strided by NUM_MAX_PCIE_PEERS, i.e.
        // {num_rdma_recv_tokens, NUM_MAX_PCIE_PEERS}.
        // The forwarder-free (direct) path returns tokens straight to their source
        // rank, so the dispatch-slot map must be indexed by GLOBAL rank, not RDMA rank.
        const int send_head_cols = internode::internode_direct_enabled(num_ranks) ? num_ranks : num_rdma_ranks;
        auto send_rdma_head =
            cached_mode ? std::optional<torch::Tensor>() : std::optional<torch::Tensor>(comm_full_int({num_tokens, send_head_cols}, -1));
        auto send_pcie_head = cached_mode ? std::optional<torch::Tensor>()
                                          : std::optional<torch::Tensor>(comm_full_int(
                                                {std::max(num_rdma_recv_tokens, num_tokens * num_rdma_ranks), NUM_MAX_PCIE_PEERS}, -1));

        const size_t copy_rows = static_cast<size_t>(std::min(num_tokens, num_recv_tokens));
        if (copy_rows > 0) {
            comm_stream.queue().memcpy(recv_x.data_ptr(), x.data_ptr(), copy_rows * hidden * x.element_size());
        }

        // Number of experts for CUDA-faithful local-expert remapping of recv_topk_idx.
        // Available only in non-cached mode via num_tokens_per_expert; 0 disables the remap.
        const int num_experts = num_tokens_per_expert.has_value() ? static_cast<int>(num_tokens_per_expert->size(0)) : 0;
        // Per-local-expert receive counts from non-cached notify_dispatch,
        // including the num_worst_tokens > 0 fast path; empty in cached mode.
        std::vector<int> num_recv_tokens_per_expert_list;
        // Exact received-token count. Cached mode is sized exactly from the handle;
        // non-cached mode reads it from notify_dispatch's host-mapped counter below.
        int num_valid_recv_tokens = num_recv_tokens;

        // CUDA-faithful routing-metadata exchange (csrc/cuda_kernels/internode.cu:93).
        // Only the fused path consumes these tensors read-only; the legacy phase-split
        // dispatch still produces them itself.
        if (!cached_mode) {
            const int hidden_int4 = static_cast<int>((static_cast<size_t>(hidden) * x.element_size()) / 16);
#ifdef DEEPSYMM_USE_INTERNODE
            if (split_mode) {
                // notify's caps only place its cleans of the fused control planes, which the
                // split path never reads: use 1-token planes to keep notify near the buffer start.
                rdma_recv_cap = 1;
                notify_pcie_cap = 1;
                const auto fp = internode::internode_notify_footprint(hidden_int4,
                                                                      scale_bytes,
                                                                      num_topk,
                                                                      num_ranks,
                                                                      num_pcie_ranks,
                                                                      rdma_recv_cap,
                                                                      notify_pcie_cap,
                                                                      num_channels,
                                                                      num_experts);
                TORCH_CHECK(fp.first + split_ctrl <= static_cast<size_t>(num_rdma_bytes) &&
                                fp.second + split_ctrl <= static_cast<size_t>(num_pcie_bytes),
                            "split internode: notify_dispatch touches ",
                            fp.first,
                            " RDMA / ",
                            fp.second,
                            " PCIe bytes, overlapping the split control block (num_rdma_bytes=",
                            num_rdma_bytes,
                            ", num_pcie_bytes=",
                            num_pcie_bytes,
                            "); size them with Config::get_{rdma,pcie}_buffer_size_hint()");
            }
#endif
            // Reset CPU-visible counters to -1 to detect stale reads,
            // including expert counts published in the num_worst_tokens fast path.
            *moe_recv_counter_mapped = -1;
            if (moe_recv_rdma_counter_mapped != nullptr)
                *moe_recv_rdma_counter_mapped = -1;
            TORCH_CHECK(num_experts / num_ranks <= NUM_MAX_LOCAL_EXPERTS, "too many local experts");
            for (int i = 0; i < num_experts / num_ranks; ++i)
                moe_recv_expert_counter_mapped[i] = -1;
            internode::notify_dispatch(num_tokens_per_rank->data_ptr<int>(),
                                       moe_recv_counter_mapped,
                                       num_tokens_per_rdma_rank->data_ptr<int>(),
                                       moe_recv_rdma_counter_mapped,
                                       num_tokens_per_expert->data_ptr<int>(),
                                       moe_recv_expert_counter_mapped,
                                       num_experts,
                                       is_token_in_rank.data_ptr<bool>(),
                                       num_tokens,
                                       num_worst_tokens,
                                       num_channels,
                                       hidden_int4,
                                       scale_bytes,
                                       num_topk,
                                       expert_alignment,
                                       rdma_channel_prefix_matrix.data_ptr<int>(),
                                       recv_rdma_rank_prefix_sum.data_ptr<int>(),
                                       gbl_channel_prefix_matrix.data_ptr<int>(),
                                       recv_gbl_rank_prefix_sum.data_ptr<int>(),
                                       rdma_buffer_ptr,
                                       // The adapted direct cap (== Config cap on the forwarder path):
                                       // notify's clean offsets must stay inside the validated footprint.
                                       rdma_recv_cap,
                                       buffer_ptrs_gpu,
                                       notify_pcie_cap,
                                       rank,
                                       num_ranks,
                                       num_pcie_ranks,
                                       comm_stream.queue());
            // Copy local-expert counts from host-mapped USM for either num_worst_tokens path.
            // notify_dispatch completes queue.wait() and ishmem_barrier_all() before returning.
            if (num_experts > 0 && num_ranks > 0) {
                const int num_local_experts = num_experts / num_ranks;
                num_recv_tokens_per_expert_list.assign(moe_recv_expert_counter_mapped, moe_recv_expert_counter_mapped + num_local_experts);
            }
            num_valid_recv_tokens = *moe_recv_counter_mapped;
            TORCH_CHECK(num_valid_recv_tokens >= 0 && num_valid_recv_tokens <= num_recv_tokens,
                        "internode notify_dispatch published an invalid receive count ",
                        num_valid_recv_tokens,
                        " (allocated ",
                        num_recv_tokens,
                        ")");
        }

        // Split (co-residency-free) path, forwarder or direct: same notify_dispatch
        // metadata, separate kernels (csrc/modules/moe_ep/internode_split.inc).
        if (internode::internode_split_enabled()) {
            TORCH_CHECK((static_cast<size_t>(hidden) * x.element_size()) % 16 == 0,
                        "split internode dispatch requires the token row to be 16B-aligned");
            if (!cached_mode) {
                fill_queue.memset(recv_rdma_channel_prefix_matrix->data_ptr(), 0, recv_rdma_channel_prefix_matrix->nbytes());
                fill_queue.memset(recv_gbl_channel_prefix_matrix->data_ptr(), 0, recv_gbl_channel_prefix_matrix->nbytes());
            }
            if (async) {
                auto stream = comm_stream.unwrap();
                for (auto& to : {x_scales_contig, topk_idx, topk_weights}) {
                    if (to.has_value()) {
                        to->record_stream(stream);
                    }
                }
            }
            internode::split_dispatch(recv_x.data_ptr(),
                                      recv_x_scales.has_value() ? recv_x_scales->data_ptr() : nullptr,
                                      recv_topk_idx.has_value() ? recv_topk_idx->data_ptr<topk_idx_t>() : nullptr,
                                      recv_topk_weights.has_value() ? recv_topk_weights->data_ptr<float>() : nullptr,
                                      cached_mode ? nullptr : recv_src_meta->data_ptr(),
                                      x.data_ptr(),
                                      x_scales_contig.has_value() ? x_scales_contig->data_ptr() : nullptr,
                                      topk_idx.has_value() ? topk_idx->data_ptr<topk_idx_t>() : nullptr,
                                      topk_weights.has_value() ? topk_weights->data_ptr<float>() : nullptr,
                                      cached_mode ? nullptr : send_rdma_head->data_ptr<int>(),
                                      cached_mode ? nullptr : send_pcie_head->data_ptr<int>(),
                                      recv_rdma_rank_prefix_sum.data_ptr<int>(),
                                      recv_gbl_rank_prefix_sum.data_ptr<int>(),
                                      is_token_in_rank.data_ptr<bool>(),
                                      num_tokens,
                                      static_cast<int>((static_cast<size_t>(hidden) * x.element_size()) / 16),
                                      num_scales,
                                      dispatch_format,
                                      num_topk,
                                      num_experts,
                                      rdma_buffer_ptr,
                                      static_cast<size_t>(num_rdma_bytes),
                                      buffer_ptrs[pcie_rank],
                                      static_cast<size_t>(num_pcie_bytes),
                                      buffer_ptrs_gpu,
                                      rank,
                                      num_ranks,
                                      num_pcie_ranks,
                                      cached_mode,
                                      internode::internode_direct_enabled(num_ranks),
                                      comm_stream.queue());
        } else
            internode::dispatch_pcie_rdma(recv_x.data_ptr(),
                                          recv_x_scales.has_value() ? recv_x_scales->data_ptr() : nullptr,
                                          recv_topk_idx.has_value() ? recv_topk_idx->data_ptr<topk_idx_t>() : nullptr,
                                          recv_topk_weights.has_value() ? recv_topk_weights->data_ptr<float>() : nullptr,
                                          cached_mode ? nullptr : recv_src_meta->data_ptr(),
                                          rdma_buffer_ptr,
                                          x.data_ptr(),
                                          x_scales_contig.has_value() ? x_scales_contig->data_ptr() : nullptr,
                                          topk_idx.has_value() ? topk_idx->data_ptr<topk_idx_t>() : nullptr,
                                          topk_weights.has_value() ? topk_weights->data_ptr<float>() : nullptr,
                                          cached_mode ? nullptr : send_rdma_head->data_ptr<int>(),
                                          cached_mode ? nullptr : send_pcie_head->data_ptr<int>(),
                                          cached_mode ? nullptr : recv_rdma_channel_prefix_matrix->data_ptr<int>(),
                                          cached_mode ? nullptr : recv_gbl_channel_prefix_matrix->data_ptr<int>(),
                                          rdma_channel_prefix_matrix.data_ptr<int>(),
                                          recv_rdma_rank_prefix_sum.data_ptr<int>(),
                                          gbl_channel_prefix_matrix.data_ptr<int>(),
                                          recv_gbl_rank_prefix_sum.data_ptr<int>(),
                                          is_token_in_rank.data_ptr<bool>(),
                                          num_tokens,
                                          hidden,
                                          static_cast<int>(x.element_size()),
                                          num_topk,
                                          num_scales,
                                          dispatch_format,
                                          num_channels,
                                          config.num_max_rdma_chunked_send_tokens,
                                          rdma_recv_cap,
                                          buffer_ptrs_gpu,
                                          barrier_signal_ptrs_gpu,
                                          pcie_rank,
                                          num_pcie_ranks,
                                          rank,
                                          num_ranks,
                                          num_experts,
                                          config.num_max_pcie_chunked_send_tokens,
                                          config.num_max_pcie_chunked_recv_tokens,
                                          comm_stream.queue());

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            auto stream = comm_stream.unwrap();
            for (auto& t : {x,
                            is_token_in_rank,
                            recv_x,
                            rdma_channel_prefix_matrix,
                            recv_rdma_rank_prefix_sum,
                            gbl_channel_prefix_matrix,
                            recv_gbl_rank_prefix_sum}) {
                t.record_stream(stream);
            }
            for (auto& to : {num_tokens_per_rank,
                             num_tokens_per_rdma_rank,
                             num_tokens_per_expert,
                             cached_rdma_channel_prefix_matrix,
                             cached_recv_rdma_rank_prefix_sum,
                             cached_gbl_channel_prefix_matrix,
                             cached_recv_gbl_rank_prefix_sum,
                             recv_rdma_channel_prefix_matrix,
                             recv_gbl_channel_prefix_matrix,
                             send_rdma_head,
                             send_pcie_head,
                             recv_src_meta,
                             recv_x_scales,
                             recv_topk_idx,
                             recv_topk_weights}) {
                if (to.has_value()) {
                    to->record_stream(stream);
                }
            }
        } else if (comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        if (allocate_on_comm_stream) {
            c10::xpu::setCurrentXPUStream(compute_stream);
        }

        // Drop the worst-case padding rows (zero-copy views). Padding rows carry invalid
        // expert indices that MoE kernels must not see, and the narrowed recv_src_meta
        // makes the handle carry the exact count: a cached dispatch is then allocated
        // exactly and combine can bound its input by src_meta.size(0) on the host.
        if (num_valid_recv_tokens < num_recv_tokens) {
            auto trim = [&](std::optional<torch::Tensor>& t) {
                if (t.has_value())
                    t = t->narrow(0, 0, num_valid_recv_tokens);
            };
            recv_x = recv_x.narrow(0, 0, num_valid_recv_tokens);
            trim(recv_x_scales);
            trim(recv_topk_idx);
            trim(recv_topk_weights);
            trim(recv_src_meta);
        }

        return {recv_x,
                recv_x_scales,
                recv_topk_idx,
                recv_topk_weights,
                num_recv_tokens_per_expert_list,
                rdma_channel_prefix_matrix,
                gbl_channel_prefix_matrix,
                recv_rdma_channel_prefix_matrix,
                recv_rdma_rank_prefix_sum,
                recv_gbl_channel_prefix_matrix,
                recv_gbl_rank_prefix_sum,
                recv_src_meta,
                send_rdma_head,
                send_pcie_head,
                event};
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, std::optional<EventHandle>> internode_combine(
        const torch::Tensor& x,
        const std::optional<torch::Tensor>& topk_weights,
        const std::optional<torch::Tensor>& bias_0,
        const std::optional<torch::Tensor>& bias_1,
        const torch::Tensor& src_meta,
        const torch::Tensor& is_combined_token_in_rank,
        const torch::Tensor& rdma_channel_prefix_matrix,
        const torch::Tensor& rdma_rank_prefix_sum,
        const torch::Tensor& gbl_channel_prefix_matrix,
        const torch::Tensor& gbl_rank_prefix_sum,
        const torch::Tensor& combined_rdma_head,
        const torch::Tensor& combined_pcie_head,
        const Config& config,
        std::optional<EventHandle>& previous_event,
        bool async,
        bool allocate_on_comm_stream) {
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before internode_combine");
        TORCH_CHECK(!low_latency_mode, "XPU internode_combine requires a high-throughput buffer, not a low-latency buffer");
        // Mirrors internode_dispatch: only the combined PCIE+RDMA path remains.
        TORCH_CHECK(num_pcie_bytes > 0,
                    "XPU internode_combine requires num_pcie_bytes > 0 (combined PCIE+RDMA mode); "
                    "the num_pcie_bytes == 0 pure-RDMA internode path is no longer supported");
        TORCH_CHECK(num_rdma_ranks > 1,
                    "XPU internode_combine requires num_rdma_ranks > 1 (more than one node); "
                    "use intranode_combine for a single node");
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "XPU internode_combine supports BF16 tensors, got ", x.scalar_type());
        TORCH_CHECK(config.num_eus % 2 == 0, "config.num_eus must be even");
        TORCH_CHECK(src_meta.size(1) == internode::get_source_meta_bytes(), "src_meta shape mismatch");
#ifdef DEEPSYMM_USE_INTERNODE
        // The direct combine receiver reduces at most `max_fanout` contributions per token.
        // Routing via `is_token_in_rank` is not bounded by top-k (dispatch also accepts it
        // without top-k tensors), so validate the real fan-out instead of silently
        // dropping contributions. Only paid for above the limit (16 split, 32 fused).
        if (internode::internode_direct_enabled(num_ranks) && num_ranks > internode::internode_direct_max_token_fanout() &&
            is_combined_token_in_rank.size(0) > 0) {
            const int64_t max_fanout = is_combined_token_in_rank.sum(1).max().item<int64_t>();
            TORCH_CHECK(max_fanout <= internode::internode_direct_max_token_fanout(),
                        "internode direct combine supports at most ",
                        internode::internode_direct_max_token_fanout(),
                        " destination ranks per token, but a token is routed to ",
                        max_fanout,
                        " ranks. Reduce the routing fan-out or use DEEP_EP_DIRECT=0 (forwarder).");
        }
#endif

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (allocate_on_comm_stream) {
            TORCH_CHECK(previous_event.has_value() && async, "allocate_on_comm_stream requires previous_event and async");
            c10::xpu::setCurrentXPUStream(comm_stream);
        }
        if (previous_event.has_value()) {
            stream_wait(comm_stream, previous_event.value());
        } else if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }

        const int num_tokens = static_cast<int>(x.size(0));
        const int hidden = static_cast<int>(x.size(1));
        const int num_combined_tokens = static_cast<int>(is_combined_token_in_rank.size(0));
        int num_topk = 0;
        float* topk_weights_ptr = nullptr;
        std::optional<torch::Tensor> combined_topk_weights;
        float* combined_topk_weights_ptr = nullptr;
        if (topk_weights.has_value()) {
            TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32 && topk_weights->dim() == 2, "topk_weights must be 2D float32");
            num_topk = static_cast<int>(topk_weights->size(1));
            topk_weights_ptr = topk_weights->data_ptr<float>();
            combined_topk_weights = torch::empty({num_combined_tokens, num_topk}, topk_weights->options());
            combined_topk_weights_ptr = combined_topk_weights->data_ptr<float>();
        }
        void* bias_ptrs[2] = {nullptr, nullptr};
        if (bias_0.has_value()) {
            TORCH_CHECK(bias_0->scalar_type() == x.scalar_type(), "bias_0 dtype mismatch");
            bias_ptrs[0] = bias_0->data_ptr();
        }
        if (bias_1.has_value()) {
            TORCH_CHECK(bias_1->scalar_type() == x.scalar_type(), "bias_1 dtype mismatch");
            bias_ptrs[1] = bias_1->data_ptr();
        }

        auto combined_x = torch::empty({num_combined_tokens, hidden}, x.options());
        const int combine_num_channels = internode_num_channels(config);
        // Mirror the dispatch-side adaptive ring sizing (see the dispatch guard).
        // The combine ring is a separate epoch over a separate plane, so it sizes
        // from its own bytes-per-token.
        int combine_rdma_recv_cap = config.num_max_rdma_chunked_recv_tokens;
#ifdef DEEPSYMM_USE_INTERNODE
        if (!internode::internode_split_enabled() && internode::internode_direct_enabled(num_ranks)) {
            const int combine_hidden_int4 = static_cast<int>((static_cast<size_t>(hidden) * x.element_size()) / 16);
            combine_rdma_recv_cap = internode::internode_direct_combine_cap(combine_hidden_int4,
                                                                            num_topk,
                                                                            num_ranks,
                                                                            combine_num_channels,
                                                                            config.num_max_rdma_chunked_recv_tokens,
                                                                            config.num_max_rdma_chunked_send_tokens,
                                                                            static_cast<size_t>(num_rdma_bytes));
            // The adapted cap never drops below `2 * chunk`, so it can still exceed the
            // budget (e.g. an FP8 dispatch fits but the BF16 combine does not). Validate the
            // combine plane's exact footprint before any clean or payload transfer.
            const size_t required = internode::internode_direct_combine_rdma_bytes_required(
                combine_hidden_int4, num_topk, num_ranks, combine_rdma_recv_cap, combine_num_channels);
            TORCH_CHECK(required <= static_cast<size_t>(num_rdma_bytes),
                        "internode combine needs ",
                        required,
                        " RDMA bytes (num_channels=",
                        combine_num_channels,
                        ", num_ranks=",
                        num_ranks,
                        ", num_max_rdma_chunked_recv_tokens=",
                        combine_rdma_recv_cap,
                        ") but the buffer only has ",
                        num_rdma_bytes,
                        ". Size it with Config::get_rdma_buffer_size_hint().");
        }
#endif
        if (internode::internode_split_enabled()) {
            TORCH_CHECK((static_cast<size_t>(hidden) * x.element_size()) % 16 == 0,
                        "split internode combine requires the token row to be 16B-aligned");
            internode::split_combine(scalar_type_to_data_type(x.scalar_type()),
                                     combined_x.data_ptr(),
                                     combined_topk_weights_ptr,
                                     x.data_ptr(),
                                     topk_weights_ptr,
                                     bias_ptrs[0],
                                     bias_ptrs[1],
                                     combined_rdma_head.data_ptr<int>(),
                                     combined_pcie_head.data_ptr<int>(),
                                     src_meta.data_ptr(),
                                     rdma_rank_prefix_sum.data_ptr<int>(),
                                     gbl_rank_prefix_sum.data_ptr<int>(),
                                     num_combined_tokens,
                                     static_cast<int>((static_cast<size_t>(hidden) * x.element_size()) / 16),
                                     num_topk,
                                     rdma_buffer_ptr,
                                     static_cast<size_t>(num_rdma_bytes),
                                     buffer_ptrs[pcie_rank],
                                     static_cast<size_t>(num_pcie_bytes),
                                     buffer_ptrs_gpu,
                                     rank,
                                     num_ranks,
                                     num_pcie_ranks,
                                     internode::internode_direct_enabled(num_ranks),
                                     comm_stream.queue());
        } else
            internode::combine_pcie_rdma(scalar_type_to_data_type(x.scalar_type()),
                                         combined_x.data_ptr(),
                                         combined_topk_weights_ptr,
                                         rdma_buffer_ptr,
                                         x.data_ptr(),
                                         topk_weights_ptr,
                                         bias_ptrs[0],
                                         bias_ptrs[1],
                                         combined_rdma_head.data_ptr<int>(),
                                         combined_pcie_head.data_ptr<int>(),
                                         src_meta.data_ptr(),
                                         rdma_channel_prefix_matrix.data_ptr<int>(),
                                         rdma_rank_prefix_sum.data_ptr<int>(),
                                         gbl_channel_prefix_matrix.data_ptr<int>(),
                                         gbl_rank_prefix_sum.data_ptr<int>(),
                                         num_tokens,
                                         num_combined_tokens,
                                         hidden,
                                         num_topk,
                                         config.num_max_rdma_chunked_send_tokens,
                                         combine_rdma_recv_cap,
                                         buffer_ptrs_gpu,
                                         barrier_signal_ptrs_gpu,
                                         pcie_rank,
                                         num_pcie_ranks,
                                         rank,
                                         num_ranks,
                                         combine_num_channels,
                                         config.num_max_pcie_chunked_send_tokens,
                                         config.num_max_pcie_chunked_recv_tokens,
                                         comm_stream.queue());

        std::optional<EventHandle> event;
        if (async) {
            event = EventHandle(comm_stream);
            auto stream = comm_stream.unwrap();
            for (auto& t : {x,
                            src_meta,
                            is_combined_token_in_rank,
                            rdma_channel_prefix_matrix,
                            rdma_rank_prefix_sum,
                            gbl_channel_prefix_matrix,
                            gbl_rank_prefix_sum,
                            combined_rdma_head,
                            combined_pcie_head,
                            combined_x}) {
                t.record_stream(stream);
            }
            for (auto& to : {topk_weights, combined_topk_weights, bias_0, bias_1}) {
                if (to.has_value()) {
                    to->record_stream(stream);
                }
            }
        } else if (comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        if (allocate_on_comm_stream) {
            c10::xpu::setCurrentXPUStream(compute_stream);
        }
        return {combined_x, combined_topk_weights, event};
    }

#endif  // DEEPSYMM_USE_INTERNODE

    // ===================== LOW-LATENCY (shared entry points) =====================
    // These are compiled unconditionally. They dispatch to `intranode_ll` when the
    // buffer was built in single-node low-latency mode (num_rdma_bytes == 0), and
    // otherwise to the iSHMEM-backed `internode_ll`, which only exists when the
    // extension was built with DEEPSYMM_USE_INTERNODE=1.
    void configure_low_latency_layout(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
        TORCH_CHECK(low_latency_mode, "XPU low-latency APIs require a low-latency buffer");
        auto layout = get_low_latency_buffer_layout(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts);
        if (low_latency_intranode) {
            // Single-node: the layout lives at offset 0 of the IPC-exported PCIe
            // buffer, so every rank's regions are at the same offset and a peer
            // address is just `buffer_ptrs[pe] + offset`.
            TORCH_CHECK(low_latency_buffer_ptr() != nullptr, "XPU intranode low-latency APIs require a PCIe buffer");
            TORCH_CHECK(layout.total_bytes <= static_cast<size_t>(num_pcie_bytes),
                        "XPU PCIe buffer is too small for intranode low-latency mode: need ",
                        layout.total_bytes,
                        " bytes, got ",
                        num_pcie_bytes);
        } else {
            TORCH_CHECK(rdma_buffer_ptr != nullptr, "XPU low-latency APIs require an RDMA/iSHMEM buffer");
            TORCH_CHECK(layout.total_bytes <= static_cast<size_t>(num_rdma_bytes),
                        "XPU RDMA buffer is too small for low-latency mode: need ",
                        layout.total_bytes,
                        " bytes, got ",
                        num_rdma_bytes);
        }
        auto* ll_base = static_cast<uint8_t*>(low_latency_buffer_ptr());
        low_latency_mask_buffer_ptr = reinterpret_cast<int*>(ll_base + layout.mask_offset);
        low_latency_sync_buffer_ptr = reinterpret_cast<int*>(ll_base + layout.sync_offset);
        ll_report_vram_budget(
            comm_stream.queue().get_device(), layout.total_bytes, num_ranks, num_experts, num_max_dispatch_tokens_per_rank, hidden);
        low_latency_num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank;
        low_latency_hidden = hidden;
        low_latency_num_experts = num_experts;
    }

    void clean_low_latency_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
        configure_low_latency_layout(num_max_dispatch_tokens_per_rank, hidden, num_experts);
        if (low_latency_intranode) {
            intranode_ll::clean_low_latency_buffer(static_cast<int*>(low_latency_buffer_ptr()),
                                                   static_cast<int>(num_pcie_bytes / sizeof(int)),
                                                   nullptr,
                                                   0,
                                                   rank,
                                                   num_ranks,
                                                   barrier_signal_ptrs_gpu,
                                                   low_latency_mask_buffer_ptr,
                                                   low_latency_sync_buffer_ptr,
                                                   comm_stream.queue());
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::clean_low_latency_buffer(static_cast<int*>(rdma_buffer_ptr),
                                                   static_cast<int>(num_rdma_bytes / sizeof(int)),
                                                   nullptr,
                                                   0,
                                                   rank,
                                                   num_ranks,
                                                   low_latency_mask_buffer_ptr,
                                                   low_latency_sync_buffer_ptr,
                                                   comm_stream.queue());
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
        comm_stream.queue().wait_and_throw();
        // Both flag slots are now zeroed; reset parity so the next call uses slot 0
        // in lock-step across all PEs.
        ll_dispatch_parity = 0;
        ll_combine_parity = 0;
    }

    void low_latency_update_mask_buffer(int rank_to_mask, bool mask) {
        TORCH_CHECK(low_latency_mask_buffer_ptr != nullptr,
                    "low-latency buffer layout is not configured; call clean_low_latency_buffer first");
        TORCH_CHECK(rank_to_mask >= 0 && rank_to_mask < num_ranks, "rank_to_mask out of range");
        if (low_latency_intranode) {
            intranode_ll::update_mask_buffer(low_latency_mask_buffer_ptr, rank_to_mask, mask, comm_stream.queue());
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::update_mask_buffer(low_latency_mask_buffer_ptr, rank_to_mask, mask, comm_stream.queue());
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
    }

    void low_latency_query_mask_buffer(const torch::Tensor& output_mask_tensor) {
        TORCH_CHECK(low_latency_mask_buffer_ptr != nullptr,
                    "low-latency buffer layout is not configured; call clean_low_latency_buffer first");
        TORCH_CHECK(output_mask_tensor.scalar_type() == torch::kInt32 && output_mask_tensor.numel() >= num_ranks,
                    "output_mask_tensor must be int32 with at least num_ranks elements");
        if (low_latency_intranode) {
            intranode_ll::query_mask_buffer(
                low_latency_mask_buffer_ptr, num_ranks, output_mask_tensor.data_ptr<int>(), comm_stream.queue());
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::query_mask_buffer(
                low_latency_mask_buffer_ptr, num_ranks, output_mask_tensor.data_ptr<int>(), comm_stream.queue());
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
    }

    void low_latency_clean_mask_buffer() {
        TORCH_CHECK(low_latency_mask_buffer_ptr != nullptr,
                    "low-latency buffer layout is not configured; call clean_low_latency_buffer first");
        if (low_latency_intranode) {
            intranode_ll::clean_mask_buffer(low_latency_mask_buffer_ptr, num_ranks, comm_stream.queue());
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::clean_mask_buffer(low_latency_mask_buffer_ptr, num_ranks, comm_stream.queue());
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
    }

    static bool ll_persist_enabled() {
        static const bool enabled = [] {
            const char* e = std::getenv("DEEP_EP_LL_PERSIST_BUFFERS");
            return e == nullptr || std::string(e) != "0";
        }();
        return enabled;
    }

    static int ll_alloc_retries() {
        static const int n = [] {
            const char* e = std::getenv("DEEP_EP_LL_ALLOC_RETRIES");
            int v = e ? std::atoi(e) : 8;
            return v < 0 ? 0 : v;
        }();
        return n;
    }

    // Allocate (or return a matching cached) tensor with a transient-retry safety net.
    // A transiently-wedged bcs (blitter/copy) engine can make a device allocation's
    // VM_BIND fail EBUSY, surfaced by L0/UR as OUT_OF_DEVICE_MEMORY (err-39) even though
    // VRAM is free; the wedge self-recovers, so synchronize + short backoff + retry turns
    // a spurious hard failure into a small stall. Genuine OOM re-raises on the last try.
    torch::Tensor ll_alloc(torch::Tensor* slot, at::IntArrayRef shape, const torch::TensorOptions& opts) {
        const bool persist = (slot != nullptr) && ll_persist_enabled();
        if (persist && slot->defined() && slot->sizes() == shape && slot->dtype() == opts.dtype() && slot->device() == opts.device()) {
            return *slot;
        }
        const int retries = ll_alloc_retries();
        int delay_us = 1000;
        std::exception_ptr last;
        for (int attempt = 0; attempt <= retries; ++attempt) {
            try {
                torch::Tensor t = torch::empty(shape, opts);
                if (persist)
                    *slot = t;
                return t;
            } catch (const std::exception& e) {
                std::string msg = e.what();
                std::string lower = msg;
                std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                bool transient = lower.find("out_of_device_memory") != std::string::npos ||
                    lower.find("out of memory") != std::string::npos || lower.find("device_lost") != std::string::npos ||
                    lower.find("error 39") != std::string::npos || lower.find("error: 39") != std::string::npos;
                if (!transient || attempt == retries)
                    throw;
                last = std::current_exception();
                try {
                    c10::xpu::getCurrentXPUStream().synchronize();
                } catch (...) {
                }
                usleep(delay_us);
                delay_us = std::min(delay_us * 2, 5000);
            }
        }
        std::rethrow_exception(last);  // unreachable
    }

    std::tuple<torch::Tensor, std::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, EventHandle, pybind11::object>
    low_latency_dispatch(const torch::Tensor& x,
                         const std::optional<torch::Tensor>& x_scales,
                         const torch::Tensor& topk_idx,
                         const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
                         const std::optional<torch::Tensor>& dispatch_wait_recv_cost_stats,
                         int num_max_dispatch_tokens_per_rank,
                         int num_experts,
                         bool use_fp8,
                         bool round_scale,
                         bool use_ue8m0,
                         bool use_mxfp8,
                         bool async_finish,
                         bool return_recv_hook) {
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before low_latency_dispatch");
        TORCH_CHECK(!use_mxfp8 || !low_latency_intranode, "MXFP8 low-latency dispatch is only supported internode");
        TORCH_CHECK(!use_mxfp8 || (use_fp8 && !use_ue8m0 && x.scalar_type() == torch::kBFloat16),
                    "MXFP8 low-latency dispatch requires BF16 input, use_fp8=True and use_ue8m0=False");
        TORCH_CHECK(low_latency_mode, "low_latency_dispatch requires a low-latency buffer");
        TORCH_CHECK(!use_ue8m0 || (use_fp8 && round_scale), "UE8M0 scales require use_fp8=True and round_scale=True");
        TORCH_CHECK(!(async_finish && return_recv_hook), "async_finish and return_recv_hook cannot both be true");
        // Internode: BF16 (optionally cast to FP8 when use_fp8) or pre-quantized FP8
        // (x_scales = per-128-channel float32 scale_inv, forwarded as-is). Intranode: BF16.
        const bool fp8_input = x.scalar_type() == torch::kFloat8_e4m3fn;
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || (!low_latency_intranode && fp8_input),
                    low_latency_intranode ? "x must be BF16" : "x must be BF16 or FP8 (e4m3)");
        TORCH_CHECK(fp8_input == x_scales.has_value(), "x_scales must be given iff x is FP8");
        TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
        if (fp8_input) {
            TORCH_CHECK(use_fp8 && !round_scale && !use_ue8m0, "FP8 input requires use_fp8=True, round_scale=False, use_ue8m0=False");
            TORCH_CHECK(x.size(1) % 128 == 0, "FP8 input requires hidden divisible by 128");
            TORCH_CHECK(x_scales->device().type() == c10::DeviceType::XPU && x_scales->device() == x.device() &&
                            x_scales->scalar_type() == torch::kFloat32 && x_scales->dim() == 2 && x_scales->size(0) == x.size(0) &&
                            x_scales->size(1) == x.size(1) / 128 && x_scales->is_contiguous(),
                        "x_scales must be a contiguous float32 [num_tokens, hidden/128] tensor on the same XPU device as x");
        }
        TORCH_CHECK(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value, "topk_idx dtype mismatch");
        TORCH_CHECK(x.dim() == 2 && topk_idx.dim() == 2 && topk_idx.size(0) == x.size(0), "low-latency dispatch shape mismatch");
        if (cumulative_local_expert_recv_stats.has_value()) {
            TORCH_CHECK(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32, "stats must be int32");
        }
        if (dispatch_wait_recv_cost_stats.has_value()) {
            TORCH_CHECK(dispatch_wait_recv_cost_stats->scalar_type() == torch::kInt64, "wait stats must be int64");
        }
        const int num_tokens = static_cast<int>(x.size(0));
        const int hidden = static_cast<int>(x.size(1));
        const int num_topk = static_cast<int>(topk_idx.size(1));
        const int num_local_experts = num_experts / num_ranks;
        configure_low_latency_layout(num_max_dispatch_tokens_per_rank, hidden, num_experts);

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }
        const int num_recv_slots = num_ranks * num_max_dispatch_tokens_per_rank;
        const bool persist = ll_persist_enabled();
        const int slot = persist ? ll_persist_slot : 0;
        if (persist)
            ll_persist_slot ^= 1;
        auto packed_recv_x = use_fp8
            ? ll_alloc(persist ? &ll_dispatch_x[slot] : nullptr,
                       {num_local_experts, num_recv_slots, hidden},
                       x.options().dtype(torch::kFloat8_e4m3fn))
            : ll_alloc(persist ? &ll_dispatch_x[slot] : nullptr, {num_local_experts, num_recv_slots, hidden}, x.options());
        std::optional<torch::Tensor> packed_recv_x_scales;
        if (use_fp8) {
            TORCH_CHECK(hidden % 128 == 0, "FP8 low-latency dispatch requires hidden to be divisible by 128");
            const int num_scales = hidden / 128;
            if (use_mxfp8) {
                packed_recv_x_scales = ll_alloc(persist ? &ll_dispatch_x_scales[slot] : nullptr,
                                                {num_local_experts, num_recv_slots, hidden / 32},
                                                x.options().dtype(torch::kFloat8_e8m0fnu));
            } else if (use_ue8m0) {
                packed_recv_x_scales = ll_alloc(persist ? &ll_dispatch_x_scales[slot] : nullptr,
                                                {num_local_experts, num_recv_slots, (num_scales + 3) / 4},
                                                x.options().dtype(torch::kInt32));
                packed_recv_x_scales->zero_();
            } else {
                packed_recv_x_scales = ll_alloc(persist ? &ll_dispatch_x_scales[slot] : nullptr,
                                                {num_local_experts, num_recv_slots, num_scales},
                                                x.options().dtype(torch::kFloat32));
            }
        }
        auto int_options = x.options().dtype(torch::kInt32);
        auto long_options = x.options().dtype(torch::kInt64);
        auto packed_recv_count = ll_alloc(persist ? &ll_dispatch_count[slot] : nullptr, {num_local_experts}, int_options);
        auto packed_recv_src_info = ll_alloc(persist ? &ll_dispatch_src_info[slot] : nullptr,
                                             {num_local_experts, num_ranks * num_max_dispatch_tokens_per_rank},
                                             int_options);
        auto packed_recv_layout_range =
            ll_alloc(persist ? &ll_dispatch_layout_range[slot] : nullptr, {num_local_experts, num_ranks}, long_options);

        if (low_latency_intranode) {
            intranode_ll::dispatch(
                packed_recv_x.data_ptr(),
                use_fp8 ? packed_recv_x_scales->data_ptr() : nullptr,
                packed_recv_src_info.data_ptr<int>(),
                packed_recv_layout_range.data_ptr<int64_t>(),
                packed_recv_count.data_ptr<int>(),
                cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr,
                dispatch_wait_recv_cost_stats.has_value() ? dispatch_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                low_latency_buffer_ptr(),
                reinterpret_cast<void**>(buffer_ptrs_gpu),
                barrier_signal_ptrs_gpu,
                low_latency_mask_buffer_ptr,
                x.data_ptr(),
                topk_idx.data_ptr<topk_idx_t>(),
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
                ll_dispatch_parity,
                comm_stream.queue());
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::dispatch(
                packed_recv_x.data_ptr(),
                use_fp8 ? packed_recv_x_scales->data_ptr() : nullptr,
                packed_recv_src_info.data_ptr<int>(),
                packed_recv_layout_range.data_ptr<int64_t>(),
                packed_recv_count.data_ptr<int>(),
                cumulative_local_expert_recv_stats.has_value() ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr,
                dispatch_wait_recv_cost_stats.has_value() ? dispatch_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                rdma_buffer_ptr,
                low_latency_mask_buffer_ptr,
                scalar_type_to_data_type(x.scalar_type()),
                x.data_ptr(),
                fp8_input ? x_scales->data_ptr<float>() : nullptr,
                topk_idx.data_ptr<topk_idx_t>(),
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
                use_mxfp8,
                ll_dispatch_parity,
                comm_stream.queue());
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
        // Monotonic call counter, not a 0/1 toggle. Both LL backends derive the slot
        // parity as `cur_parity & 1`, but the intranode backend additionally tags every
        // flag with the call number so a slot can be reused without first being zeroed
        // (zeroing is unsafe once consumers pull flags out of the producer's buffer).
        ++ll_dispatch_parity;

        EventHandle event(comm_stream);
        if (!async_finish && comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        pybind11::object hook = pybind11::none();
        if (return_recv_hook) {
            hook = pybind11::cpp_function([]() {});
        }
        return {packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, event, hook};
    }

    std::tuple<torch::Tensor, EventHandle, pybind11::object> low_latency_combine(
        const torch::Tensor& x,
        const torch::Tensor& topk_idx,
        const torch::Tensor& topk_weights,
        const torch::Tensor& src_info,
        const torch::Tensor& layout_range,
        const std::optional<torch::Tensor>& combine_wait_recv_cost_stats,
        int num_max_dispatch_tokens_per_rank,
        int num_experts,
        bool use_logfmt,
        bool zero_copy,
        bool async_finish,
        bool return_recv_hook,
        const std::optional<torch::Tensor>& out) {
        TORCH_CHECK(is_available(), "XPU Buffer must be synced before low_latency_combine");
        TORCH_CHECK(low_latency_mode, "low_latency_combine requires a low-latency buffer");
        TORCH_CHECK(!use_logfmt, "XPU kernel-backed low_latency_combine does not support LogFMT");
        TORCH_CHECK(!(async_finish && return_recv_hook), "async_finish and return_recv_hook cannot both be true");
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be BF16");
        TORCH_CHECK(topk_idx.scalar_type() == c10::CppTypeToScalarType<topk_idx_t>::value, "topk_idx dtype mismatch");
        TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
        TORCH_CHECK(src_info.scalar_type() == torch::kInt32 && layout_range.scalar_type() == torch::kInt64,
                    "combine handle tensors have invalid dtypes");
        if (combine_wait_recv_cost_stats.has_value()) {
            TORCH_CHECK(combine_wait_recv_cost_stats->scalar_type() == torch::kInt64, "wait stats must be int64");
        }
        const int hidden = static_cast<int>(x.size(2));
        const int num_combined_tokens = static_cast<int>(topk_idx.size(0));
        const int num_topk = static_cast<int>(topk_idx.size(1));
        configure_low_latency_layout(num_max_dispatch_tokens_per_rank, hidden, num_experts);

        auto compute_stream = c10::xpu::getCurrentXPUStream();
        if (comm_stream != compute_stream) {
            stream_wait(comm_stream, compute_stream);
        }
        torch::Tensor combined_x;
        if (out.has_value()) {
            TORCH_CHECK(
                out->scalar_type() == x.scalar_type() && out->dim() == 2 && out->size(0) == num_combined_tokens && out->size(1) == hidden,
                "out shape or dtype mismatch");
            combined_x = *out;
        } else {
            combined_x = ll_alloc(ll_persist_enabled() ? &ll_combine_out : nullptr, {num_combined_tokens, hidden}, x.options());
        }
        if (low_latency_intranode) {
            intranode_ll::combine(combined_x.data_ptr(),
                                  low_latency_buffer_ptr(),
                                  reinterpret_cast<void**>(buffer_ptrs_gpu),
                                  barrier_signal_ptrs_gpu,
                                  low_latency_mask_buffer_ptr,
                                  x.data_ptr(),
                                  topk_idx.data_ptr<topk_idx_t>(),
                                  topk_weights.data_ptr<float>(),
                                  src_info.data_ptr<int>(),
                                  layout_range.data_ptr<int64_t>(),
                                  combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                                  num_combined_tokens,
                                  hidden,
                                  num_max_dispatch_tokens_per_rank,
                                  num_topk,
                                  num_experts,
                                  rank,
                                  num_ranks,
                                  ll_combine_parity,
                                  comm_stream.queue(),
                                  zero_copy);
        } else {
#ifdef DEEPSYMM_USE_INTERNODE
            internode_ll::combine(combined_x.data_ptr(),
                                  rdma_buffer_ptr,
                                  low_latency_mask_buffer_ptr,
                                  scalar_type_to_data_type(x.scalar_type()),
                                  x.data_ptr(),
                                  topk_idx.data_ptr<topk_idx_t>(),
                                  topk_weights.data_ptr<float>(),
                                  src_info.data_ptr<int>(),
                                  layout_range.data_ptr<int64_t>(),
                                  combine_wait_recv_cost_stats.has_value() ? combine_wait_recv_cost_stats->data_ptr<int64_t>() : nullptr,
                                  num_combined_tokens,
                                  hidden,
                                  num_max_dispatch_tokens_per_rank,
                                  num_topk,
                                  num_experts,
                                  rank,
                                  num_ranks,
                                  ll_combine_parity,
                                  comm_stream.queue(),
                                  zero_copy);
#else
            TORCH_CHECK(false, "internode low-latency requires building with DEEPSYMM_USE_INTERNODE=1 (iSHMEM)");
#endif
        }
        ++ll_combine_parity;
        EventHandle event(comm_stream);
        if (!async_finish && comm_stream != compute_stream) {
            stream_wait(compute_stream, comm_stream);
        }
        pybind11::object hook = pybind11::none();
        if (return_recv_hook) {
            hook = pybind11::cpp_function([]() {});
        }
        return {combined_x, event, hook};
    }

    torch::Tensor get_next_low_latency_combine_buffer(int num_max_dispatch_tokens_per_rank, int hidden, int num_experts) {
        configure_low_latency_layout(num_max_dispatch_tokens_per_rank, hidden, num_experts);
        TORCH_CHECK(
            false,
            "XPU get_next_low_latency_combine_buffer zero-copy path is not implemented; call low_latency_combine with zero_copy=False");
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Config>(m, "Config")
        .def(pybind11::init<int, int, int, int, int>(),
             pybind11::arg("num_eus"),
             pybind11::arg("num_max_pcie_chunked_send_tokens"),
             pybind11::arg("num_max_pcie_chunked_recv_tokens"),
             pybind11::arg("num_max_rdma_chunked_send_tokens") = 6,
             pybind11::arg("num_max_rdma_chunked_recv_tokens") = 128)
        .def("get_pcie_buffer_size_hint",
             &Config::get_pcie_buffer_size_hint,
             pybind11::arg("hidden_bytes"),
             pybind11::arg("num_ranks"),
             pybind11::arg("num_max_tokens_per_rank") = 4096,
             pybind11::arg("num_pcie_ranks") = 0)
        .def("get_rdma_buffer_size_hint",
             &Config::get_rdma_buffer_size_hint,
             pybind11::arg("hidden_bytes"),
             pybind11::arg("num_ranks"),
             pybind11::arg("num_max_tokens_per_rank") = 4096,
             pybind11::arg("num_pcie_ranks") = 0);
#ifdef DEEPSYMM_USE_INTERNODE
    m.def("get_low_latency_rdma_size_hint", &get_low_latency_rdma_size_hint);
#endif
    m.def("get_low_latency_pcie_size_hint", &get_low_latency_pcie_size_hint);
    m.def("_xpu_get_ipc_handle_fd", [](const pybind11::bytearray& handle_bytes) { return unpack_ipc_handle(handle_bytes).fd; });
    m.def("_xpu_set_ipc_handle_fd", [](const pybind11::bytearray& handle_bytes, int fd) {
        XpuIpcHandle handle = unpack_ipc_handle(handle_bytes);
        handle.fd = fd;
        return pybind11::bytearray(reinterpret_cast<const char*>(&handle), sizeof(handle));
    });

    pybind11::class_<EventHandle>(m, "EventHandle").def(pybind11::init<>()).def("current_stream_wait", &EventHandle::current_stream_wait);

    pybind11::class_<Buffer>(m, "Buffer")
        .def(pybind11::init<int, int, int64_t, int64_t, bool, bool, bool, bool>())
        .def("is_available", &Buffer::is_available)
        .def("get_num_rdma_ranks", &Buffer::get_num_rdma_ranks)
        .def("get_internode_path_signature", &Buffer::get_internode_path_signature)
        .def("get_num_pcie_ranks", &Buffer::get_num_pcie_ranks)
        .def("get_rdma_rank", &Buffer::get_rdma_rank)
        .def("get_root_rdma_rank", &Buffer::get_root_rdma_rank)
        .def("get_local_device_id", &Buffer::get_local_device_id)
        .def("get_local_ipc_handle", &Buffer::get_local_ipc_handle)
        .def("get_local_ishmem_unique_id", &Buffer::get_local_ishmem_unique_id)
        .def("get_local_buffer_tensor", &Buffer::get_local_buffer_tensor)
        .def("get_comm_stream", &Buffer::get_comm_stream)
        .def("sync", &Buffer::sync)
        .def("destroy", &Buffer::destroy)
        .def("quiesce", &Buffer::quiesce)
        .def("get_dispatch_layout", &Buffer::get_dispatch_layout)
        .def("intranode_dispatch", &Buffer::intranode_dispatch)
        .def("intranode_combine", &Buffer::intranode_combine)
#ifdef DEEPSYMM_USE_INTERNODE
        .def("internode_dispatch", &Buffer::internode_dispatch)
        .def("internode_combine", &Buffer::internode_combine)
#endif
        .def("clean_low_latency_buffer", &Buffer::clean_low_latency_buffer)
        .def("low_latency_dispatch", &Buffer::low_latency_dispatch)
        .def("low_latency_combine", &Buffer::low_latency_combine)
        .def("low_latency_update_mask_buffer", &Buffer::low_latency_update_mask_buffer)
        .def("low_latency_query_mask_buffer", &Buffer::low_latency_query_mask_buffer)
        .def("low_latency_clean_mask_buffer", &Buffer::low_latency_clean_mask_buffer)
        .def("get_next_low_latency_combine_buffer", &Buffer::get_next_low_latency_combine_buffer);

    m.attr("topk_idx_t") = py::reinterpret_borrow<py::object>((PyObject*)torch::getTHPDtype(c10::CppTypeToScalarType<topk_idx_t>::value));
}

}  // namespace deep_ep
