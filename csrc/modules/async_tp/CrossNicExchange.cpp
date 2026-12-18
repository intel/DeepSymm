// CrossNicExchange.cpp

// Each rank pushes its `send` shard DIRECTLY into the peer's caller-provided
// symmetric `recv` buffer with a work-group-collective ISHMEM put, a work-group
// quiet guarantees the data has landed remotely, and only then the leader writes
// a SEPARATE flag into the peer's signal pad. Symmetrically, the peer pushes its
// shard into our `recv` buffer, so after each side waits on its own pad the
// exchange is complete -- there is no internal staging buffer and no copy-out;
// `recv` MUST be an ISHMEM symmetric allocation (same virtual address on every
// PE), typically a slot of the ring all-gather workspace. The
// shard is split into `num_wg` contiguous byte-slices, one per work-group, and
// each work-group runs a fully independent push/quiet/signal/wait pipeline over
// its own slice (it only signals the SAME wg index on the peer and only waits
// on its OWN wg index), so work-groups never wait on each other.
//
// Only ISHMEM APIs are used for communication:
//   - ishmemx_putmem_nbi_work_group (work-group-collective RDMA write)
//   - ishmemx_fence_work_group      (order the payload before its flag)
//   - ishmemx_signal_set_nbi        (post the remote completion flag)
//   - ishmem_uint64_wait_until       (device-side wait on our own pad)
//   - ishmemx_quiet_work_group       (drain all outgoing operations once, at
//                                      the end of the complete ring)
//   - ishmem_malloc / ishmem_free / ishmem_barrier_all (signal pad only)
//
// Registered ops:
//   symm_mem::cross_nic_ring_step
//   symm_mem::cross_nic_ring_get_ipc_buffer
//   symm_mem::cross_nic_ring_signal

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef DEEP_SYMM_USE_ISHMEM
#include <ishmem.h>
#include <ishmemx.h>
#endif

namespace {

constexpr int32_t RING_MAX_CHANNELS = 256;

#ifdef DEEP_SYMM_USE_ISHMEM

// Upper bound on work-groups. The signal pad is sized 2 * this so odd/even
// calls use different halves and no host barrier is needed between calls; the
// runtime (shard-dependent) num_wg must never exceed this value.
constexpr int32_t EXCHANGE_MAX_WG = 16;

struct ExchangeState {
    std::mutex mutex;
    bool initialized = false;
    uint64_t* pad = nullptr;
    int pad_slots = 0;
    std::vector<void*> allocations;
    std::unordered_map<int32_t, uint64_t*> peer_pad_ptrs;
    std::array<uint64_t, RING_MAX_CHANNELS> channel_iterations{};
};

ExchangeState& get_state() {
    static ExchangeState state;
    return state;
}

void ensure_ishmem_initialized(int device_index) {
    (void)device_index;
    auto& state = get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.initialized) {
        return;
    }
    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    TORCH_CHECK(initialized,
                "iSHMEM must be initialized with the process-group unique ID "
                "before using CrossNicExchange");
    state.initialized = true;
}

// Ensure the symmetric signal pad holds `slots` uint64 entries, zero-init.
uint64_t* ensure_pad(int slots, sycl::queue& queue) {
    auto& state = get_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.pad != nullptr && state.pad_slots >= slots) {
        return state.pad;
    }
    if (state.pad != nullptr) {
        ishmem_barrier_all();
        ishmem_free(state.pad);
        ishmem_barrier_all();
        state.pad = nullptr;
        state.pad_slots = 0;
        state.peer_pad_ptrs.clear();
    }
    const size_t bytes = static_cast<size_t>(slots) * sizeof(uint64_t);
    state.pad = static_cast<uint64_t*>(ishmem_malloc(bytes));
    TORCH_CHECK(state.pad != nullptr, "cross_nic_ring_step: ishmem_malloc failed for signal pad (", bytes, " bytes)");
    state.pad_slots = slots;
    // Zero the pad once; the strictly-increasing tag means it never needs
    // clearing again between calls.
    queue.memset(state.pad, 0, bytes).wait_and_throw();
    ishmem_barrier_all();
    return state.pad;
}

// Deterministic (rank-independent) work-group count / byte-slice for a shard.
// Must be identical on both PEs of the pair because the pad slot layout (one
// slot per wg) depends on it; shard_bytes is identical across PEs (same input
// shape), so this is safe.
inline int64_t env_int(const char* name, int64_t default_value, int64_t min_value, int64_t max_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    TORCH_CHECK(end != value && *end == '\0', "cross_nic_ring_step: ", name, " must be an integer, got ", value);
    TORCH_CHECK(parsed >= min_value && parsed <= max_value,
                "cross_nic_ring_step: ",
                name,
                " must be in [",
                min_value,
                ", ",
                max_value,
                "], got ",
                parsed);
    return static_cast<int64_t>(parsed);
}

inline bool env_flag(const char* name, bool default_value) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }
    return value[0] != '0';
}

inline void compute_launch(int64_t shard_bytes, int64_t threads, int32_t max_num_wg, int32_t& num_wg, int64_t& slice_bytes) {
    constexpr int64_t kAlign = 16;  // keep every slice offset 16B-aligned
    const int64_t per_wg = threads * kAlign;
    int64_t nwg = (shard_bytes + per_wg - 1) / per_wg;
    if (nwg < 1)
        nwg = 1;
    if (nwg > max_num_wg)
        nwg = max_num_wg;
    int64_t sb = (shard_bytes + nwg - 1) / nwg;
    sb = ((sb + kAlign - 1) / kAlign) * kAlign;  // round up to alignment
    nwg = (shard_bytes + sb - 1) / sb;
    if (nwg < 1)
        nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    slice_bytes = sb;
}

// A single topology-aware NIC ring step. The outgoing put and incoming wait are
// independently optional because a rank's two adjacent ring edges may use
// different transports.
struct CrossNicRingStepKernel {
    uint8_t* remote_dst_symm;
    const uint8_t* send_base;  // local send source
    uint64_t* pad;
    int64_t shard_bytes;
    int64_t slice_bytes;
    int32_t next_rank;
    uint64_t tag;
    bool do_put;
    bool do_wait;
    bool combined_put_signal;
    bool defer_quiet;

    void operator()(sycl::nd_item<1> item) const {
        auto grp = item.get_group();
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));

        // This work-group's byte-slice of the shard.
        const int64_t base = static_cast<int64_t>(wg) * slice_bytes;
        int64_t cnt = shard_bytes - base;
        if (cnt > slice_bytes)
            cnt = slice_bytes;

        // Push our slice into the peer's recv slot at the SAME symmetric offset
        // (data put), quiet so it has landed, then the leader flags the peer.
        // Keeping the data put and the flag put separate makes the "data before
        // flag" ordering explicit via the intervening quiet.
        if (do_put) {
            if (combined_put_signal) {
                if (defer_quiet) {
                    ishmemx_putmem_signal_nbi_work_group(static_cast<void*>(remote_dst_symm + base),
                                                         static_cast<const void*>(send_base + base),
                                                         static_cast<size_t>(cnt),
                                                         pad + wg,
                                                         tag,
                                                         ISHMEM_SIGNAL_SET,
                                                         next_rank,
                                                         grp);
                } else {
                    ishmemx_putmem_signal_work_group(static_cast<void*>(remote_dst_symm + base),
                                                     static_cast<const void*>(send_base + base),
                                                     static_cast<size_t>(cnt),
                                                     pad + wg,
                                                     tag,
                                                     ISHMEM_SIGNAL_SET,
                                                     next_rank,
                                                     grp);
                }
            } else {
                ishmemx_putmem_nbi_work_group(static_cast<void*>(remote_dst_symm + base),
                                              static_cast<const void*>(send_base + base),
                                              static_cast<size_t>(cnt),
                                              next_rank,
                                              grp);
                if (defer_quiet) {
                    ishmemx_fence_work_group(grp);
                    if (lid == 0) {
                        ishmemx_signal_set_nbi(pad + wg, tag, next_rank);
                    }
                } else {
                    ishmemx_quiet_work_group(grp);
                    if (lid == 0) {
                        ishmem_uint64_atomic_set(pad + wg, tag, next_rank);
                    }
                }
            }
        }

        if (do_wait) {
            if (lid == 0) {
                ishmem_uint64_wait_until(pad + wg, ISHMEM_CMP_EQ, tag);
            }
            item.barrier(sycl::access::fence_space::local_space);
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        }
    }
};

struct CrossNicQuietKernel {
    void operator()(sycl::nd_item<1> item) const { ishmemx_quiet_work_group(item.get_group()); }
};

struct CrossNicSignalKernel {
    uint64_t* local_pad;
    uint64_t* remote_pad;
    uint64_t tag;
    bool do_signal;
    bool do_wait;

    void operator()(sycl::nd_item<1> item) const {
        if (item.get_local_id(0) != 0) {
            return;
        }
        if (do_signal) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>
                remote_flag(*remote_pad);
            remote_flag.store(tag, sycl::memory_order::release);
        }
        if (do_wait) {
            sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>
                local_flag(*local_pad);
            while (local_flag.load(sycl::memory_order::acquire) != tag) {
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        }
    }
};

#endif  // DEEP_SYMM_USE_ISHMEM

at::Tensor cross_nic_ring_init(const at::Tensor& reference, std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(reference.device().is_xpu(), "cross_nic_ring_init: reference must be on XPU");
    c10::Device device(c10::DeviceType::XPU, reference.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();
    ensure_ishmem_initialized(reference.device().index());
    ensure_pad(2 * RING_MAX_CHANNELS * EXCHANGE_MAX_WG, queue);
    return reference;
#else
    TORCH_CHECK(false,
                "cross_nic_ring_init requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return reference;
#endif
}

at::Tensor cross_nic_ring_alloc_like(const at::Tensor& reference, std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(reference.device().is_xpu(), "cross_nic_ring_alloc_like: reference must be on XPU");
    TORCH_CHECK(reference.is_contiguous(), "cross_nic_ring_alloc_like: reference must be contiguous");
    c10::Device device(c10::DeviceType::XPU, reference.device().index());
    c10::DeviceGuard guard(device);
    ensure_ishmem_initialized(reference.device().index());

    const size_t bytes = static_cast<size_t>(reference.numel() * reference.element_size());
    void* ptr = ishmem_malloc(bytes);
    TORCH_CHECK(ptr != nullptr, "cross_nic_ring_alloc_like: ishmem_malloc failed for ", bytes, " bytes");
    {
        auto& state = get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.allocations.push_back(ptr);
    }
    return at::from_blob(ptr, reference.sizes(), reference.options());
#else
    TORCH_CHECK(false,
                "cross_nic_ring_alloc_like requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return reference;
#endif
}

at::Tensor cross_nic_ring_get_ipc_buffer(const at::Tensor& local_buffer, int64_t peer_rank, std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(local_buffer.device().is_xpu(), "cross_nic_ring_get_ipc_buffer: buffer must be on XPU");
    TORCH_CHECK(local_buffer.is_contiguous(), "cross_nic_ring_get_ipc_buffer: buffer must be contiguous");
    c10::Device device(c10::DeviceType::XPU, local_buffer.device().index());
    c10::DeviceGuard guard(device);

    auto& state = get_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        TORCH_CHECK(state.initialized, "cross_nic_ring_get_ipc_buffer: cross_nic_ring_init must be called collectively first");
    }

    const int32_t n_pes = ishmem_n_pes();
    TORCH_CHECK(
        peer_rank >= 0 && peer_rank < n_pes, "cross_nic_ring_get_ipc_buffer: peer_rank ", peer_rank, " out of range [0, ", n_pes, ")");
    void* peer_ptr = ishmemx_ipc_ptr(local_buffer.data_ptr(), static_cast<int>(peer_rank));
    TORCH_CHECK(peer_ptr != nullptr, "cross_nic_ring_get_ipc_buffer: PE ", peer_rank, " is not accessible through iSHMEM IPC");
    return at::from_blob(peer_ptr, local_buffer.sizes(), local_buffer.options());
#else
    TORCH_CHECK(false,
                "cross_nic_ring_get_ipc_buffer requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return local_buffer;
#endif
}

at::Tensor cross_nic_ring_finalize(const at::Tensor& reference, std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(reference.device().is_xpu(), "cross_nic_ring_finalize: reference must be on XPU");
    c10::Device device(c10::DeviceType::XPU, reference.device().index());
    c10::DeviceGuard guard(device);
    at::xpu::getCurrentXPUStream().synchronize();

    auto& state = get_state();
    std::vector<void*> allocations;
    uint64_t* pad = nullptr;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return reference;
        }
        allocations.swap(state.allocations);
        pad = state.pad;
        state.pad = nullptr;
        state.pad_slots = 0;
        state.channel_iterations.fill(0);
        state.peer_pad_ptrs.clear();
        state.initialized = false;
    }

    ishmem_barrier_all();
    for (void* ptr : allocations) {
        ishmem_free(ptr);
    }
    if (pad != nullptr) {
        ishmem_free(pad);
    }
    ishmem_finalize();
    return reference;
#else
    TORCH_CHECK(false,
                "cross_nic_ring_finalize requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return reference;
#endif
}

at::Tensor cross_nic_ring_signal(const at::Tensor& reference,
                                 int64_t next_rank,
                                 int64_t pre_rank,
                                 int64_t channel,
                                 bool do_signal,
                                 bool do_wait,
                                 std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(reference.device().is_xpu(), "cross_nic_ring_signal: reference must be on XPU");
    TORCH_CHECK(channel >= 0 && channel < RING_MAX_CHANNELS, "cross_nic_ring_signal: channel must be in [0, ", RING_MAX_CHANNELS, ")");
    c10::Device device(c10::DeviceType::XPU, reference.device().index());
    c10::DeviceGuard guard(device);
    auto& queue = at::xpu::getCurrentXPUStream().queue();

    uint64_t* pad;
    uint64_t tag;
    {
        auto& state = get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        TORCH_CHECK(state.initialized && state.pad != nullptr,
                    "cross_nic_ring_signal: cross_nic_ring_init must be called collectively first");
        pad = state.pad;
        tag = ++state.channel_iterations[static_cast<size_t>(channel)];
    }

    const int32_t my_pe = ishmem_my_pe();
    const int32_t n_pes = ishmem_n_pes();
    if (do_signal) {
        TORCH_CHECK(next_rank >= 0 && next_rank < n_pes, "cross_nic_ring_signal: next_rank ", next_rank, " out of range [0, ", n_pes, ")");
        TORCH_CHECK(next_rank != my_pe, "cross_nic_ring_signal: next_rank must differ from the local PE");
    }
    if (do_wait) {
        TORCH_CHECK(pre_rank >= 0 && pre_rank < n_pes, "cross_nic_ring_signal: pre_rank ", pre_rank, " out of range [0, ", n_pes, ")");
        TORCH_CHECK(pre_rank != my_pe, "cross_nic_ring_signal: pre_rank must differ from the local PE");
    }

    const int64_t pad_index = (channel * 2 + static_cast<int64_t>(tag % 2)) * static_cast<int64_t>(EXCHANGE_MAX_WG);
    uint64_t* channel_pad = pad + pad_index;
    uint64_t* remote_pad = nullptr;
    if (do_signal) {
        uint64_t* peer_pad = nullptr;
        {
            auto& state = get_state();
            std::lock_guard<std::mutex> lock(state.mutex);
            auto [it, inserted] = state.peer_pad_ptrs.try_emplace(static_cast<int32_t>(next_rank), nullptr);
            if (inserted || it->second == nullptr) {
                it->second = static_cast<uint64_t*>(ishmemx_ipc_ptr(state.pad, static_cast<int>(next_rank)));
            }
            peer_pad = it->second;
        }
        TORCH_CHECK(peer_pad != nullptr, "cross_nic_ring_signal: PE ", next_rank, " signal pad is not accessible through iSHMEM IPC");
        remote_pad = peer_pad + pad_index;
    }
    constexpr size_t threads = 32;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(threads), sycl::range<1>(threads)),
                         CrossNicSignalKernel{channel_pad, remote_pad, tag, do_signal, do_wait});
    });
    return reference;
#else
    TORCH_CHECK(false,
                "cross_nic_ring_signal requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return reference;
#endif
}

at::Tensor cross_nic_ipc_pull_step(
    at::Tensor local_dst, const at::Tensor& remote_src, int64_t next_rank, int64_t pre_rank, int64_t channel, std::string group_name) {
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(local_dst.is_contiguous(), "cross_nic_ipc_pull_step: local_dst must be contiguous");
    TORCH_CHECK(remote_src.is_contiguous(), "cross_nic_ipc_pull_step: remote_src must be contiguous");
    TORCH_CHECK(local_dst.scalar_type() == remote_src.scalar_type(), "cross_nic_ipc_pull_step: dtype mismatch");
    TORCH_CHECK(local_dst.numel() == remote_src.numel(), "cross_nic_ipc_pull_step: local_dst and remote_src numel mismatch");
    TORCH_CHECK(local_dst.device().is_xpu() && remote_src.device().is_xpu(), "cross_nic_ipc_pull_step: tensors must be on XPU");

    cross_nic_ring_signal(local_dst, next_rank, pre_rank, channel, true, true, group_name);
    c10::Device device(c10::DeviceType::XPU, local_dst.device().index());
    c10::DeviceGuard guard(device);
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const size_t bytes = static_cast<size_t>(local_dst.numel() * local_dst.element_size());
    queue.memcpy(local_dst.data_ptr(), remote_src.data_ptr(), bytes);
    return local_dst;
#else
    TORCH_CHECK(false,
                "cross_nic_ipc_pull_step requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return local_dst;
#endif
}

at::Tensor cross_nic_ring_step_impl(const at::Tensor& send,
                                    at::Tensor remote_dst,
                                    int64_t next_rank,
                                    int64_t pre_rank,
                                    int64_t channel,
                                    bool do_put,
                                    bool do_wait,
                                    std::string group_name,
                                    bool force_completion) {
    // group_name is accepted for signature symmetry; ISHMEM addresses peers by
    // global PE id, which already matches the process-group rank here.
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(send.is_contiguous(), "cross_nic_ring_step: `send` must be contiguous");
    TORCH_CHECK(remote_dst.is_contiguous(), "cross_nic_ring_step: `remote_dst` must be contiguous");
    TORCH_CHECK(send.scalar_type() == remote_dst.scalar_type(), "cross_nic_ring_step: dtype mismatch");
    TORCH_CHECK(send.numel() == remote_dst.numel(), "cross_nic_ring_step: `send` and `remote_dst` numel mismatch");
    TORCH_CHECK(send.device().is_xpu(), "cross_nic_ring_step: tensors must be on XPU");
    TORCH_CHECK(remote_dst.device().is_xpu(), "cross_nic_ring_step: tensors must be on XPU");
    TORCH_CHECK(channel >= 0 && channel < RING_MAX_CHANNELS, "cross_nic_ring_step: channel must be in [0, ", RING_MAX_CHANNELS, ")");

    if (send.numel() == 0) {
        return remote_dst;
    }

    c10::Device device(c10::DeviceType::XPU, send.device().index());
    c10::DeviceGuard guard(device);
    auto stream = at::xpu::getCurrentXPUStream();
    auto& queue = stream.queue();

    uint64_t* pad;
    uint64_t tag;
    {
        auto& state = get_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        TORCH_CHECK(state.initialized && state.pad != nullptr,
                    "cross_nic_ring_step: cross_nic_ring_init must be called collectively before ring steps");
        pad = state.pad;
        tag = ++state.channel_iterations[static_cast<size_t>(channel)];
    }

    const int32_t my_pe = ishmem_my_pe();
    const int32_t n_pes = ishmem_n_pes();
    if (do_put) {
        TORCH_CHECK(next_rank >= 0 && next_rank < n_pes, "cross_nic_ring_step: next_rank ", next_rank, " out of range [0, ", n_pes, ")");
        TORCH_CHECK(next_rank != my_pe, "cross_nic_ring_step: next_rank must differ from the local PE");
    }
    if (do_wait) {
        TORCH_CHECK(pre_rank >= 0 && pre_rank < n_pes, "cross_nic_ring_step: pre_rank ", pre_rank, " out of range [0, ", n_pes, ")");
        TORCH_CHECK(pre_rank != my_pe, "cross_nic_ring_step: pre_rank must differ from the local PE");
    }

    const size_t shard_bytes = static_cast<size_t>(send.numel() * send.element_size());
    auto* remote_dst_symm = static_cast<uint8_t*>(remote_dst.data_ptr());

    const int64_t threads = env_int("DEEPSYMM_CROSS_NIC_WG_SIZE", 64, 32, 1024);
    TORCH_CHECK((threads & (threads - 1)) == 0, "cross_nic_ring_step: DEEPSYMM_CROSS_NIC_WG_SIZE must be a power of two");
    const int32_t max_num_wg = static_cast<int32_t>(env_int("DEEPSYMM_CROSS_NIC_NUM_WG", 1, 1, EXCHANGE_MAX_WG));
    const bool combined_put_signal = env_flag("DEEPSYMM_CROSS_NIC_COMBINED_SIGNAL", false);
    const bool defer_quiet = !force_completion && env_flag("DEEPSYMM_CROSS_NIC_DEFER_QUIET", true);
    int32_t num_wg = 1;
    int64_t slice_bytes = static_cast<int64_t>(shard_bytes);
    compute_launch(static_cast<int64_t>(shard_bytes), threads, max_num_wg, num_wg, slice_bytes);

    const int64_t pad_index = (channel * 2 + static_cast<int64_t>(tag % 2)) * static_cast<int64_t>(EXCHANGE_MAX_WG);
    uint64_t* channel_pad = pad + pad_index;

    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * threads), sycl::range<1>(threads)),
                         CrossNicRingStepKernel{remote_dst_symm,
                                                static_cast<const uint8_t*>(send.data_ptr()),
                                                channel_pad,
                                                static_cast<int64_t>(shard_bytes),
                                                slice_bytes,
                                                static_cast<int32_t>(next_rank),
                                                tag,
                                                do_put,
                                                do_wait,
                                                combined_put_signal,
                                                defer_quiet});
    });

    return remote_dst;
#else
    TORCH_CHECK(false,
                "cross_nic_ring_step requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return remote_dst;
#endif
}

at::Tensor cross_nic_ring_step(const at::Tensor& send,
                               at::Tensor remote_dst,
                               int64_t next_rank,
                               int64_t pre_rank,
                               int64_t channel,
                               bool do_put,
                               bool do_wait,
                               std::string group_name) {
    return cross_nic_ring_step_impl(send, remote_dst, next_rank, pre_rank, channel, do_put, do_wait, std::move(group_name), false);
}

at::Tensor cross_nic_ring_quiet(const at::Tensor& reference, std::string group_name) {
    (void)group_name;
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(reference.device().is_xpu(), "cross_nic_ring_quiet: reference must be on XPU");
    c10::Device device(c10::DeviceType::XPU, reference.device().index());
    c10::DeviceGuard guard(device);
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    constexpr size_t threads = 64;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(threads), sycl::range<1>(threads)), CrossNicQuietKernel{});
    });
    return reference;
#else
    TORCH_CHECK(false,
                "cross_nic_ring_quiet requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return reference;
#endif
}

at::Tensor cross_nic_pair_exchange(
    const at::Tensor& source, at::Tensor symmetric_slot, int64_t peer_rank, int64_t channel, std::string group_name) {
#ifdef DEEP_SYMM_USE_ISHMEM
    TORCH_CHECK(source.is_contiguous(), "cross_nic_pair_exchange: source must be contiguous");
    TORCH_CHECK(symmetric_slot.is_contiguous(), "cross_nic_pair_exchange: symmetric_slot must be contiguous");
    TORCH_CHECK(source.scalar_type() == symmetric_slot.scalar_type(), "cross_nic_pair_exchange: dtype mismatch");
    TORCH_CHECK(source.numel() == symmetric_slot.numel(), "cross_nic_pair_exchange: source and symmetric_slot numel mismatch");
    TORCH_CHECK(source.device().is_xpu() && symmetric_slot.device().is_xpu(), "cross_nic_pair_exchange: tensors must be on XPU");

    c10::Device device(c10::DeviceType::XPU, source.device().index());
    c10::DeviceGuard guard(device);
    auto& queue = at::xpu::getCurrentXPUStream().queue();
    const size_t bytes = static_cast<size_t>(source.numel() * source.element_size());
    queue.memcpy(symmetric_slot.data_ptr(), source.data_ptr(), bytes);
    return cross_nic_ring_step_impl(symmetric_slot, symmetric_slot, peer_rank, peer_rank, channel, true, true, std::move(group_name), true);
#else
    TORCH_CHECK(false,
                "cross_nic_pair_exchange requires the ISHMEM backend, which was not "
                "enabled in this build (set ISHMEM_DIR / ISHMEM_ROOT before "
                "building to compile with -DDEEP_SYMM_USE_ISHMEM).");
    return symmetric_slot;
#endif
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(symm_mem, m) {
    m.def("cross_nic_ring_init(Tensor reference, str group_name) -> Tensor");
    m.def("cross_nic_ring_alloc_like(Tensor reference, str group_name) -> Tensor");
    m.def("cross_nic_ring_get_ipc_buffer(Tensor local_buffer, int peer_rank, str group_name) -> Tensor");
    m.def("cross_nic_ring_finalize(Tensor reference, str group_name) -> Tensor");
    m.def(
        "cross_nic_ring_signal(Tensor(a!) reference, int next_rank, int pre_rank, int channel, "
        "bool do_signal, bool do_wait, str group_name) -> Tensor(a!)");
    m.def(
        "cross_nic_ipc_pull_step(Tensor(a!) local_dst, Tensor remote_src, int next_rank, int pre_rank, "
        "int channel, str group_name) -> Tensor(a!)");
    m.def(
        "cross_nic_ring_step(Tensor send, Tensor(a!) remote_dst, int next_rank, int pre_rank, int channel, "
        "bool do_put, bool do_wait, str group_name) -> Tensor(a!)");
    m.def("cross_nic_ring_quiet(Tensor(a!) reference, str group_name) -> Tensor(a!)");
    m.def(
        "cross_nic_pair_exchange(Tensor source, Tensor(a!) symmetric_slot, int peer_rank, int channel, "
        "str group_name) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(symm_mem, XPU, m) {
    m.impl("cross_nic_ring_init", cross_nic_ring_init);
    m.impl("cross_nic_ring_alloc_like", cross_nic_ring_alloc_like);
    m.impl("cross_nic_ring_get_ipc_buffer", cross_nic_ring_get_ipc_buffer);
    m.impl("cross_nic_ring_finalize", cross_nic_ring_finalize);
    m.impl("cross_nic_ring_signal", cross_nic_ring_signal);
    m.impl("cross_nic_ipc_pull_step", cross_nic_ipc_pull_step);
    m.impl("cross_nic_ring_step", cross_nic_ring_step);
    m.impl("cross_nic_ring_quiet", cross_nic_ring_quiet);
    m.impl("cross_nic_pair_exchange", cross_nic_pair_exchange);
}
