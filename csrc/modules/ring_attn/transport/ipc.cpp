#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/extension.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <limits>
#include <memory>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include "ipc.hpp"
#include "sycl_copy_engine.hpp"

namespace FLASH_NAMESPACE {
namespace ring_attn {
namespace {

namespace py = pybind11;

constexpr uint64_t kRingControlMagic = 0x5359434c52494e47ULL;
constexpr uint32_t kRingControlVersion = 2;

size_t align_up_size(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

struct alignas(64) RingControlHeader {
    std::atomic<uint32_t> initialized;
    uint32_t version;
    uint32_t world;
    uint32_t slots;
    uint32_t handle_bytes;
    uint32_t reserved;
    uint64_t magic;
};

struct RingControlLayout {
    size_t total_size = 0;
    size_t handle_ready_off = 0;
    size_t handles_off = 0;
    size_t ready_off = 0;
    size_t free_off = 0;
    size_t barrier_epoch_off = 0;
    size_t work_done_off = 0;
    size_t mapping_closed_off = 0;
    size_t elapsed_ready_off = 0;
    size_t elapsed_ns_off = 0;
};

RingControlLayout ring_control_layout(uint32_t world, uint32_t slots, uint32_t handle_bytes) {
    RingControlLayout layout;
    size_t offset = align_up_size(sizeof(RingControlHeader), 64);

    layout.handle_ready_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * world;
    offset = align_up_size(offset, 64);
    layout.handles_off = offset;
    offset += static_cast<size_t>(world) * handle_bytes;
    offset = align_up_size(offset, 64);
    layout.ready_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * static_cast<size_t>(world) * slots;
    offset = align_up_size(offset, 64);
    layout.free_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * static_cast<size_t>(world) * slots;
    offset = align_up_size(offset, 64);
    layout.barrier_epoch_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * world;
    offset = align_up_size(offset, 64);
    layout.work_done_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * world;
    offset = align_up_size(offset, 64);
    layout.mapping_closed_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * world;
    offset = align_up_size(offset, 64);
    layout.elapsed_ready_off = offset;
    offset += sizeof(std::atomic<uint32_t>) * world;
    offset = align_up_size(offset, 64);
    layout.elapsed_ns_off = offset;
    offset += sizeof(uint64_t) * world;
    layout.total_size = align_up_size(offset, 4096);
    return layout;
}

timespec duration_to_timespec(std::chrono::steady_clock::duration duration) {
    if (duration <= std::chrono::steady_clock::duration::zero()) {
        return timespec{0, 1};
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
    return timespec{static_cast<time_t>(ns / 1000000000LL), static_cast<long>(ns % 1000000000LL)};
}

void futex_wake_shared(std::atomic<uint32_t>* address) {
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(address), FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
}

void publish_epoch(std::atomic<uint32_t>* address, uint32_t epoch) {
    address->store(epoch, std::memory_order_release);
    futex_wake_shared(address);
}

void wait_epoch(std::atomic<uint32_t>* address, uint32_t target, int64_t timeout_ms, const std::string& description) {
    TORCH_CHECK(timeout_ms > 0, "timeout_ms must be positive");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (int spin = 0; spin < 256; ++spin) {
        if (address->load(std::memory_order_acquire) >= target) {
            return;
        }
    }
    for (;;) {
        const uint32_t observed = address->load(std::memory_order_acquire);
        if (observed >= target) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        TORCH_CHECK(now < deadline,
                    "timed out waiting for ",
                    description,
                    ": target epoch=",
                    target,
                    ", observed epoch=",
                    observed,
                    ", timeout_ms=",
                    timeout_ms);
        const timespec timeout = duration_to_timespec(deadline - now);
        errno = 0;
        const int result =
            static_cast<int>(syscall(SYS_futex, reinterpret_cast<uint32_t*>(address), FUTEX_WAIT, observed, &timeout, nullptr, 0));
        if (result == 0 || errno == EAGAIN || errno == EINTR) {
            continue;
        }
        TORCH_CHECK(errno != ETIMEDOUT,
                    "timed out waiting for ",
                    description,
                    ": target epoch=",
                    target,
                    ", observed epoch=",
                    observed,
                    ", timeout_ms=",
                    timeout_ms);
        TORCH_CHECK(false, "futex wait failed while waiting for ", description, ": errno=", errno, " (", std::strerror(errno), ")");
    }
}

class RingControl {
public:
    RingControl(std::string name, int rank, int world, int slots, int handle_bytes, int64_t timeout_ms)
        : name_(std::move(name)),
          rank_(rank),
          world_(world),
          slots_(slots),
          handle_bytes_(handle_bytes),
          timeout_ms_(timeout_ms),
          layout_(ring_control_layout(world, slots, handle_bytes)) {
        TORCH_CHECK(!name_.empty() && name_[0] == '/', "shared-memory name must start with '/'");
        TORCH_CHECK(rank_ >= 0 && rank_ < world_, "rank out of range");
        TORCH_CHECK(world_ >= 2, "RingControl requires world >= 2");
        TORCH_CHECK(slots_ >= 1, "slots must be positive");
        TORCH_CHECK(handle_bytes_ > 0, "handle_bytes must be positive");
        TORCH_CHECK(timeout_ms_ > 0, "timeout_ms must be positive");
        if (rank_ == 0) {
            create_mapping();
            initialize_mapping();
        } else {
            open_mapping();
            wait_epoch(&header()->initialized, 1, timeout_ms_, "ring-control initialization");
        }
        validate_header();
    }

    ~RingControl() {
        try {
            close(false);
        } catch (...) {
        }
    }

    void publish_handle(const py::bytes& handle) {
        const std::string bytes = handle;
        TORCH_CHECK(
            static_cast<int>(bytes.size()) == handle_bytes_, "bad IPC handle size: expected ", handle_bytes_, ", got ", bytes.size());
        std::memcpy(handle_ptr(rank_), bytes.data(), bytes.size());
        publish_epoch(handle_ready(rank_), 1);
    }

    py::bytes wait_handle(int peer_rank) {
        check_rank(peer_rank);
        wait_epoch(handle_ready(peer_rank), 1, timeout_ms_, "IPC handle from rank " + std::to_string(peer_rank));
        return py::bytes(static_cast<const char*>(handle_ptr(peer_rank)), handle_bytes_);
    }

    void publish_packet(const py::bytes& packet, uint32_t epoch) {
        const std::string bytes = packet;
        TORCH_CHECK(epoch > 1, "packet epoch must be greater than 1");
        TORCH_CHECK(static_cast<int>(bytes.size()) <= handle_bytes_,
                    "control packet is too large: capacity ",
                    handle_bytes_,
                    ", got ",
                    bytes.size());
        std::memcpy(handle_ptr(rank_), bytes.data(), bytes.size());
        publish_epoch(handle_ready(rank_), epoch);
    }

    py::bytes wait_packet(int peer_rank, int packet_bytes, uint32_t epoch) {
        check_rank(peer_rank);
        TORCH_CHECK(epoch > 1, "packet epoch must be greater than 1");
        TORCH_CHECK(packet_bytes > 0 && packet_bytes <= handle_bytes_,
                    "control packet size must be in [1, ",
                    handle_bytes_,
                    "], got ",
                    packet_bytes);
        wait_epoch(handle_ready(peer_rank), epoch, timeout_ms_, "control packet from rank " + std::to_string(peer_rank));
        return py::bytes(static_cast<const char*>(handle_ptr(peer_rank)), packet_bytes);
    }

    void publish_ready(int owner_rank, int slot, uint32_t epoch) {
        check_entry(owner_rank, slot, epoch);
        publish_epoch(ready(owner_rank, slot), epoch);
    }

    void wait_ready(int owner_rank, int slot, uint32_t epoch) {
        check_entry(owner_rank, slot, epoch);
        wait_epoch(ready(owner_rank, slot),
                   epoch,
                   timeout_ms_,
                   "ready[rank=" + std::to_string(owner_rank) + "][slot=" + std::to_string(slot) + "]");
    }

    void publish_free(int owner_rank, int slot, uint32_t epoch) {
        check_entry(owner_rank, slot, epoch);
        publish_epoch(free_slot(owner_rank, slot), epoch);
    }

    void wait_free(int owner_rank, int slot, uint32_t epoch) {
        check_entry(owner_rank, slot, epoch);
        wait_epoch(free_slot(owner_rank, slot),
                   epoch,
                   timeout_ms_,
                   "free[rank=" + std::to_string(owner_rank) + "][slot=" + std::to_string(slot) + "]");
    }

    void barrier(uint32_t epoch) {
        TORCH_CHECK(epoch > 0, "barrier epoch must be positive");
        publish_epoch(barrier_epoch(rank_), epoch);
        for (int rank = 0; rank < world_; ++rank) {
            wait_epoch(barrier_epoch(rank), epoch, timeout_ms_, "barrier[rank=" + std::to_string(rank) + "]");
        }
    }

    void publish_work_done(int rank) {
        check_rank(rank);
        publish_epoch(work_done(rank), 1);
    }

    void wait_work_done(int rank) {
        check_rank(rank);
        wait_epoch(work_done(rank), 1, timeout_ms_, "work_done[rank=" + std::to_string(rank) + "]");
    }

    void publish_mapping_closed(int rank) {
        check_rank(rank);
        publish_epoch(mapping_closed(rank), 1);
    }

    void wait_mapping_closed(int rank) {
        check_rank(rank);
        wait_epoch(mapping_closed(rank), 1, timeout_ms_, "mapping_closed[rank=" + std::to_string(rank) + "]");
    }

    void publish_elapsed_ns(int rank, uint64_t elapsed_ns, uint32_t epoch) {
        check_rank(rank);
        TORCH_CHECK(epoch > 0, "elapsed epoch must be positive");
        elapsed_ns_ptr()[rank] = elapsed_ns;
        publish_epoch(elapsed_ready(rank), epoch);
    }

    uint64_t wait_max_elapsed_ns(uint32_t epoch) {
        TORCH_CHECK(epoch > 0, "elapsed epoch must be positive");
        uint64_t maximum = 0;
        for (int rank = 0; rank < world_; ++rank) {
            wait_epoch(elapsed_ready(rank), epoch, timeout_ms_, "elapsed_ns[rank=" + std::to_string(rank) + "]");
            maximum = std::max(maximum, elapsed_ns_ptr()[rank]);
        }
        return maximum;
    }

    void close(bool unlink_name) {
        if (mapping_ != MAP_FAILED) {
            munmap(mapping_, layout_.total_size);
            mapping_ = MAP_FAILED;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (unlink_name && !unlinked_) {
            TORCH_CHECK(shm_unlink(name_.c_str()) == 0 || errno == ENOENT,
                        "shm_unlink(",
                        name_,
                        ") failed: errno=",
                        errno,
                        " (",
                        std::strerror(errno),
                        ")");
            unlinked_ = true;
        }
    }

private:
    void create_mapping() {
        if (shm_unlink(name_.c_str()) != 0 && errno != ENOENT) {
            TORCH_CHECK(false, "shm_unlink(", name_, ") failed: errno=", errno);
        }
        fd_ = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        TORCH_CHECK(fd_ >= 0, "shm_open(create ", name_, ") failed: errno=", errno, " (", std::strerror(errno), ")");
        TORCH_CHECK(ftruncate(fd_, static_cast<off_t>(layout_.total_size)) == 0, "ftruncate(", name_, ") failed: errno=", errno);
        map_fd();
    }

    void open_mapping() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
        for (;;) {
            fd_ = shm_open(name_.c_str(), O_RDWR, 0600);
            if (fd_ >= 0) {
                struct stat status {};
                if (fstat(fd_, &status) == 0 && static_cast<size_t>(status.st_size) == layout_.total_size) {
                    break;
                }
                ::close(fd_);
                fd_ = -1;
            } else {
                TORCH_CHECK(errno == ENOENT, "shm_open(open ", name_, ") failed: errno=", errno, " (", std::strerror(errno), ")");
            }
            TORCH_CHECK(std::chrono::steady_clock::now() < deadline, "timed out opening shared ring control ", name_);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        map_fd();
    }

    void map_fd() {
        mapping_ = mmap(nullptr, layout_.total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        TORCH_CHECK(mapping_ != MAP_FAILED, "mmap(", name_, ") failed: errno=", errno, " (", std::strerror(errno), ")");
    }

    void initialize_mapping() {
        std::memset(mapping_, 0, layout_.total_size);
        auto* control_header = header();
        new (&control_header->initialized) std::atomic<uint32_t>(0);
        control_header->version = kRingControlVersion;
        control_header->world = world_;
        control_header->slots = slots_;
        control_header->handle_bytes = handle_bytes_;
        control_header->reserved = 0;
        control_header->magic = kRingControlMagic;
        initialize_atomic_array(layout_.handle_ready_off, world_);
        initialize_atomic_array(layout_.ready_off, static_cast<size_t>(world_) * slots_);
        initialize_atomic_array(layout_.free_off, static_cast<size_t>(world_) * slots_);
        initialize_atomic_array(layout_.barrier_epoch_off, world_);
        initialize_atomic_array(layout_.work_done_off, world_);
        initialize_atomic_array(layout_.mapping_closed_off, world_);
        initialize_atomic_array(layout_.elapsed_ready_off, world_);
        publish_epoch(&control_header->initialized, 1);
    }

    void validate_header() const {
        const auto* control_header = header();
        TORCH_CHECK(control_header->magic == kRingControlMagic, "bad ring-control shared-memory magic");
        TORCH_CHECK(control_header->version == kRingControlVersion, "ring-control version mismatch");
        TORCH_CHECK(static_cast<int>(control_header->world) == world_, "ring-control world mismatch");
        TORCH_CHECK(static_cast<int>(control_header->slots) == slots_, "ring-control slot mismatch");
        TORCH_CHECK(static_cast<int>(control_header->handle_bytes) == handle_bytes_, "ring-control handle size mismatch");
    }

    void initialize_atomic_array(size_t offset, size_t count) {
        auto* array = atomic_array(offset);
        for (size_t index = 0; index < count; ++index) {
            new (&array[index]) std::atomic<uint32_t>(0);
            TORCH_CHECK(array[index].is_lock_free(), "shared uint32_t atomics must be lock-free");
        }
    }

    RingControlHeader* header() const { return reinterpret_cast<RingControlHeader*>(mapping_); }
    void* at_offset(size_t offset) const { return static_cast<char*>(mapping_) + offset; }
    std::atomic<uint32_t>* atomic_array(size_t offset) const { return reinterpret_cast<std::atomic<uint32_t>*>(at_offset(offset)); }
    std::atomic<uint32_t>* handle_ready(int rank) const { return atomic_array(layout_.handle_ready_off) + rank; }
    void* handle_ptr(int rank) const {
        return static_cast<char*>(at_offset(layout_.handles_off)) + static_cast<size_t>(rank) * handle_bytes_;
    }
    std::atomic<uint32_t>* ready(int rank, int slot) const {
        return atomic_array(layout_.ready_off) + static_cast<size_t>(rank) * slots_ + slot;
    }
    std::atomic<uint32_t>* free_slot(int rank, int slot) const {
        return atomic_array(layout_.free_off) + static_cast<size_t>(rank) * slots_ + slot;
    }
    std::atomic<uint32_t>* barrier_epoch(int rank) const { return atomic_array(layout_.barrier_epoch_off) + rank; }
    std::atomic<uint32_t>* work_done(int rank) const { return atomic_array(layout_.work_done_off) + rank; }
    std::atomic<uint32_t>* mapping_closed(int rank) const { return atomic_array(layout_.mapping_closed_off) + rank; }
    std::atomic<uint32_t>* elapsed_ready(int rank) const { return atomic_array(layout_.elapsed_ready_off) + rank; }
    uint64_t* elapsed_ns_ptr() const { return reinterpret_cast<uint64_t*>(at_offset(layout_.elapsed_ns_off)); }
    void check_rank(int rank) const { TORCH_CHECK(rank >= 0 && rank < world_, "rank out of range: ", rank); }
    void check_entry(int rank, int slot, uint32_t epoch) const {
        check_rank(rank);
        TORCH_CHECK(slot >= 0 && slot < slots_, "slot out of range: ", slot);
        TORCH_CHECK(epoch > 0, "control epoch must be positive");
    }

    std::string name_;
    int rank_;
    int world_;
    int slots_;
    int handle_bytes_;
    int64_t timeout_ms_;
    RingControlLayout layout_;
    int fd_ = -1;
    void* mapping_ = MAP_FAILED;
    bool unlinked_ = false;
};

struct IpcEnv {
    IpcEnv(int index, uintptr_t address, const sycl::context& sycl_context, const sycl::device& sycl_device)
        : context_owner(sycl_context),
          device_owner(sycl_device),
          context(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_context)),
          device(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_device)),
          copy_engine(std::make_unique<SyclCopyEngine>(sycl_context, sycl_device)),
          queue_address(address),
          device_index(index) {}

    // Keep the runtime owners alive until the SYCL queue has been destroyed.
    sycl::context context_owner;
    sycl::device device_owner;
    ze_context_handle_t context = nullptr;
    ze_device_handle_t device = nullptr;
    std::unique_ptr<SyclCopyEngine> copy_engine;
    uintptr_t queue_address = 0;
    int device_index = -1;
};

struct ExportedHandle {
    ze_ipc_mem_handle_t handle{};
    int device_index = -1;
    int refcount = 0;
    // Multiple tensor suballocations may share one exported slab handle.
    // Keep ALL exported tensors alive until the final matching put.
    std::vector<at::Tensor> owners;
};

struct OpenedPeer {
    void* base = nullptr;
    int refcount = 0;
    std::shared_ptr<IpcEnv> env;
};

struct IpcRegistry {
    std::mutex mtx;
    bool ze_inited = false;
    std::unordered_map<int, std::shared_ptr<IpcEnv>> env_by_device;
    std::unordered_map<std::string, ExportedHandle> exported;
    std::unordered_map<std::string, OpenedPeer> opened;
};

IpcRegistry& ipc_registry() {
    static auto* reg = new IpcRegistry();
    return *reg;
}

struct LevelZeroApi {
    ze_result_t (*Init)(ze_init_flags_t) = nullptr;
    ze_result_t (*MemGetAddressRange)(ze_context_handle_t, const void*, void**, size_t*) = nullptr;
    ze_result_t (*MemGetIpcHandle)(ze_context_handle_t, const void*, ze_ipc_mem_handle_t*) = nullptr;
    ze_result_t (*MemPutIpcHandle)(ze_context_handle_t, ze_ipc_mem_handle_t) = nullptr;
    ze_result_t (*MemOpenIpcHandle)(ze_context_handle_t, ze_device_handle_t, ze_ipc_mem_handle_t, ze_ipc_memory_flags_t, void**) = nullptr;
    ze_result_t (*MemCloseIpcHandle)(ze_context_handle_t, void*) = nullptr;
};

template <typename FnT>
FnT ze_load_sym(void* ze_lib, const char* name) {
    auto* raw = dlsym(ze_lib, name);
    TORCH_CHECK(raw != nullptr, "Failed to resolve Level Zero symbol: ", name);
    return reinterpret_cast<FnT>(raw);
}

LevelZeroApi& ze() {
    static LevelZeroApi api = []() {
        void* ze_lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
        TORCH_CHECK(ze_lib != nullptr, "Failed to load Level Zero loader (libze_loader.so.1): ", dlerror());

        LevelZeroApi loaded;
        loaded.Init = ze_load_sym<decltype(loaded.Init)>(ze_lib, "zeInit");
        loaded.MemGetAddressRange = ze_load_sym<decltype(loaded.MemGetAddressRange)>(ze_lib, "zeMemGetAddressRange");
        loaded.MemGetIpcHandle = ze_load_sym<decltype(loaded.MemGetIpcHandle)>(ze_lib, "zeMemGetIpcHandle");
        loaded.MemPutIpcHandle = ze_load_sym<decltype(loaded.MemPutIpcHandle)>(ze_lib, "zeMemPutIpcHandle");
        loaded.MemOpenIpcHandle = ze_load_sym<decltype(loaded.MemOpenIpcHandle)>(ze_lib, "zeMemOpenIpcHandle");
        loaded.MemCloseIpcHandle = ze_load_sym<decltype(loaded.MemCloseIpcHandle)>(ze_lib, "zeMemCloseIpcHandle");
        return loaded;
    }();

    return api;
}

void ze_check(ze_result_t r, const char* what) {
    TORCH_CHECK(r == ZE_RESULT_SUCCESS, what, " failed with ze_result_t=", static_cast<int>(r));
}

std::shared_ptr<IpcEnv> env_for_device(int device_index) {
    auto& reg = ipc_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);

    auto& queue = c10::xpu::getCurrentXPUStream(device_index).queue();
    const auto queue_address = reinterpret_cast<uintptr_t>(&queue);

    auto it = reg.env_by_device.find(device_index);
    if (it != reg.env_by_device.end()) {
        TORCH_CHECK(it->second->queue_address == queue_address,
                    "device ",
                    device_index,
                    " was initialized with a different SYCL queue; all ring IPC "
                    "calls for a device must use one stream");
        return it->second;
    }

    if (!reg.ze_inited) {
        ze_check(ze().Init(0), "zeInit");
        reg.ze_inited = true;
    }

    auto env = std::make_shared<IpcEnv>(device_index, queue_address, queue.get_context(), queue.get_device());
    auto [ins_it, _] = reg.env_by_device.emplace(device_index, std::move(env));
    return ins_it->second;
}

std::string key_from_handle(const ze_ipc_mem_handle_t& handle) {
    return std::string(reinterpret_cast<const char*>(handle.data), sizeof(handle.data));
}

std::string device_handle_key(int device_index, const ze_ipc_mem_handle_t& handle) {
    return std::to_string(device_index) + ":" + key_from_handle(handle);
}

ze_ipc_mem_handle_t handle_from_tensor(const at::Tensor& handle_blob) {
    TORCH_CHECK(handle_blob.device().type() == c10::DeviceType::CPU, "handle_blob must be a CPU tensor");
    TORCH_CHECK(handle_blob.scalar_type() == at::kByte, "handle_blob must be torch.uint8");
    TORCH_CHECK(handle_blob.is_contiguous(), "handle_blob must be contiguous");

    ze_ipc_mem_handle_t handle = {};
    TORCH_CHECK(
        handle_blob.numel() == static_cast<int64_t>(sizeof(handle.data)), "handle_blob must contain ", sizeof(handle.data), " bytes");
    std::memcpy(handle.data, handle_blob.data_ptr(), sizeof(handle.data));
    return handle;
}

at::Tensor tensor_from_handle(const ze_ipc_mem_handle_t& handle) {
    at::Tensor blob = at::empty({static_cast<int64_t>(sizeof(handle.data))}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(blob.data_ptr(), handle.data, sizeof(handle.data));
    return blob;
}

void check_bshd_tensor(const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::XPU, name, " must be on XPU");
    TORCH_CHECK(t.dim() == 4, name, " must be rank-4 [B, S, H, D]");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void bind_ipc_control(pybind11::module_& module) {
    module.def(
        "ring_attn_ipc_make_arena",
        [](int device_index, int64_t nbytes) -> at::Tensor {
            TORCH_CHECK(device_index >= 0 && device_index <= std::numeric_limits<c10::DeviceIndex>::max(),
                        "invalid arena device index: ",
                        device_index);
            TORCH_CHECK(nbytes > 0, "arena nbytes must be positive");
            TORCH_CHECK(static_cast<uint64_t>(nbytes) <= std::numeric_limits<size_t>::max(), "arena nbytes exceeds size_t range");
            auto env = env_for_device(device_index);
            ze_device_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            desc.ordinal = 0;
            void* base = nullptr;
            ze_check(zeMemAllocDevice(env->context, &desc, static_cast<size_t>(nbytes), 4096, env->device, &base),
                     "zeMemAllocDevice(ring arena)");

            // RAII also covers exceptions while constructing the Tensor.
            // Retain the SYCL context/device owners until native memory is freed.
            auto allocation = std::shared_ptr<void>(base, [env](void* ptr) noexcept {
                if (ptr != nullptr) {
                    (void)zeMemFree(env->context, ptr);
                }
            });
            auto options = at::TensorOptions().dtype(at::kByte).device(at::kXPU, static_cast<c10::DeviceIndex>(device_index));
            return at::from_blob(
                base, {nbytes}, [allocation](void*) {}, options);
        },
        pybind11::arg("device_index"),
        pybind11::arg("nbytes"));

    pybind11::class_<RingControl, std::shared_ptr<RingControl>>(module, "RingControl", pybind11::module_local())
        .def(pybind11::init<std::string, int, int, int, int, int64_t>(),
             pybind11::arg("name"),
             pybind11::arg("rank"),
             pybind11::arg("world"),
             pybind11::arg("slots"),
             pybind11::arg("handle_bytes") = 64,
             pybind11::arg("timeout_ms") = 30000)
        .def("publish_handle", &RingControl::publish_handle)
        .def("wait_handle", &RingControl::wait_handle)
        .def("publish_packet", &RingControl::publish_packet)
        .def("wait_packet", &RingControl::wait_packet)
        .def("publish_ready", &RingControl::publish_ready)
        .def("wait_ready", &RingControl::wait_ready, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("publish_free", &RingControl::publish_free)
        .def("wait_free", &RingControl::wait_free, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("barrier", &RingControl::barrier, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("publish_work_done", &RingControl::publish_work_done)
        .def("wait_work_done", &RingControl::wait_work_done, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("publish_mapping_closed", &RingControl::publish_mapping_closed)
        .def("wait_mapping_closed", &RingControl::wait_mapping_closed, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("publish_elapsed_ns", &RingControl::publish_elapsed_ns)
        .def("wait_max_elapsed_ns", &RingControl::wait_max_elapsed_ns, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("close", &RingControl::close, pybind11::arg("unlink_name") = false);

    module.def(
        "ring_attn_ipc_synchronize",
        [](int device_index) {
            auto& reg = ipc_registry();
            std::lock_guard<std::mutex> lock(reg.mtx);
            const auto it = reg.env_by_device.find(device_index);
            if (it != reg.env_by_device.end()) {
                it->second->copy_engine->drain();
            }
        },
        pybind11::arg("device_index"),
        pybind11::call_guard<pybind11::gil_scoped_release>());

    module.def(
        "ring_attn_ipc_put_handle",
        [](int device_index, const at::Tensor& blob) {
            const auto handle = handle_from_tensor(blob);
            const auto key = device_handle_key(device_index, handle);
            auto& reg = ipc_registry();
            std::lock_guard<std::mutex> lock(reg.mtx);
            const auto it = reg.exported.find(key);
            TORCH_CHECK(it != reg.exported.end(), "Unknown or already released Ring IPC export");
            if (it->second.refcount > 1) {
                --it->second.refcount;
                return;
            }
            const auto env = reg.env_by_device.at(device_index);
            // Caller must first obtain the remote mapping-closed acknowledgement.
            ze_check(ze().MemPutIpcHandle(env->context, it->second.handle), "zeMemPutIpcHandle");
            reg.exported.erase(it);
        },
        pybind11::arg("device_index"),
        pybind11::arg("handle_blob"),
        pybind11::call_guard<pybind11::gil_scoped_release>());

    module.def(
        "ring_attn_ipc_collect",
        []() {
            auto& reg = ipc_registry();
            std::lock_guard<std::mutex> lock(reg.mtx);
            for (auto it = reg.env_by_device.begin(); it != reg.env_by_device.end();) {
                const int device_index = it->first;
                bool used = !it->second->copy_engine->empty();
                for (const auto& item : reg.exported) {
                    used |= item.second.device_index == device_index;
                }
                for (const auto& item : reg.opened) {
                    used |= item.second.env == it->second;
                }
                if (used) {
                    ++it;
                } else {
                    // No pending copy, export or imported mapping can reference this
                    // environment. Destroy queue resources before runtime teardown.
                    it = reg.env_by_device.erase(it);
                }
            }
        },
        pybind11::call_guard<pybind11::gil_scoped_release>());
}

std::tuple<at::Tensor, int64_t> ipc_get_handle_impl(const at::Tensor& src) {
    TORCH_CHECK(src.device().type() == c10::DeviceType::XPU, "src must be on XPU");
    TORCH_CHECK(src.is_contiguous(), "src must be contiguous");

    auto env = env_for_device(src.device().index());

    void* ptr = src.data_ptr();
    void* base = nullptr;
    size_t alloc_size = 0;
    ze_check(ze().MemGetAddressRange(env->context, ptr, &base, &alloc_size), "zeMemGetAddressRange");

    const int64_t offset = static_cast<int64_t>(reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base));
    TORCH_CHECK(offset >= 0 && static_cast<size_t>(offset) + src.nbytes() <= alloc_size,
                "tensor range is outside its Level-Zero allocation");

    ze_ipc_mem_handle_t handle = {};
    ze_check(ze().MemGetIpcHandle(env->context, base, &handle), "zeMemGetIpcHandle");

    const std::string key = device_handle_key(src.device().index(), handle);
    {
        auto& reg = ipc_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        auto it = reg.exported.find(key);
        if (it == reg.exported.end()) {
            ExportedHandle item;
            item.handle = handle;
            item.device_index = src.device().index();
            item.refcount = 1;
            item.owners.push_back(src);
            reg.exported.emplace(key, item);
        } else {
            it->second.owners.push_back(src);
            it->second.refcount += 1;
            ze_check(ze().MemPutIpcHandle(env->context, handle), "zeMemPutIpcHandle");
        }
    }

    return {tensor_from_handle(handle), offset};
}

uint64_t ipc_open_peer_impl(int64_t device_index, const at::Tensor& handle_blob) {
    auto env = env_for_device(static_cast<int>(device_index));
    const ze_ipc_mem_handle_t handle = handle_from_tensor(handle_blob);
    const std::string key = device_handle_key(env->device_index, handle);

    auto& reg = ipc_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    auto it = reg.opened.find(key);
    if (it != reg.opened.end()) {
        it->second.refcount += 1;
        return reinterpret_cast<uint64_t>(it->second.base);
    }

    void* peer_base = nullptr;
    ze_check(ze().MemOpenIpcHandle(env->context, env->device, handle, ZE_IPC_MEMORY_FLAG_BIAS_CACHED, &peer_base), "zeMemOpenIpcHandle");

    OpenedPeer peer;
    peer.base = peer_base;
    peer.refcount = 1;
    peer.env = env;
    reg.opened.emplace(key, peer);
    return reinterpret_cast<uint64_t>(peer_base);
}

void ipc_close_peer_impl(int64_t device_index, const at::Tensor& handle_blob) {
    auto env = env_for_device(static_cast<int>(device_index));
    const ze_ipc_mem_handle_t handle = handle_from_tensor(handle_blob);
    const std::string key = device_handle_key(env->device_index, handle);
    auto& reg = ipc_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    const auto it = reg.opened.find(key);
    if (it == reg.opened.end()) {
        return;
    }

    TORCH_CHECK(it->second.env == env, "IPC peer mapping is being closed with a different SYCL environment");
    if (it->second.refcount > 1) {
        --it->second.refcount;
        return;
    }

    // PyTorch stream synchronization does not drain our separate SYCL queue.
    // Do not erase the mapping until BOTH drain and native close succeed.
    env->copy_engine->drain();
    ze_check(ze().MemCloseIpcHandle(env->context, it->second.base), "zeMemCloseIpcHandle");
    reg.opened.erase(it);
}

void ipc_p2p_copy_wait_impl(uint64_t pending_copy) {
    TORCH_CHECK(pending_copy != 0, "pending_copy must be a non-null token");
    auto& reg = ipc_registry();
    std::lock_guard<std::mutex> lock(reg.mtx);
    for (const auto& item : reg.env_by_device) {
        auto& engine = *item.second->copy_engine;
        if (engine.contains(pending_copy)) {
            engine.wait(pending_copy);
            return;
        }
    }
    TORCH_CHECK(false, "Unknown or already retired Ring IPC token: ", pending_copy);
}

uint64_t ipc_p2p_copy_from_peer_ptr_impl(at::Tensor& dst, uint64_t peer_src, int64_t nbytes, bool non_blocking) {
    TORCH_CHECK(dst.device().type() == c10::DeviceType::XPU, "dst must be on XPU");
    TORCH_CHECK(dst.is_contiguous(), "dst must be contiguous");
    TORCH_CHECK(peer_src != 0, "peer_src must be a non-null pointer");
    TORCH_CHECK(nbytes > 0, "nbytes must be positive");
    TORCH_CHECK(static_cast<size_t>(nbytes) <= dst.nbytes(), "nbytes exceeds dst tensor size");

    const int device_index = dst.device().index();
    auto env = env_for_device(device_index);
    uint64_t token;
    {
        auto& reg = ipc_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        // collect() can run between env_for_device() and this lock.
        const auto it = reg.env_by_device.find(device_index);
        TORCH_CHECK(it != reg.env_by_device.end() && it->second == env, "Ring IPC environment was concurrently collected");
        token = env->copy_engine->submit_from_peer(dst, reinterpret_cast<const void*>(peer_src), static_cast<size_t>(nbytes));
    }
    if (!non_blocking) {
        ipc_p2p_copy_wait_impl(token);
        return 0;
    }
    return token;
}

uint64_t ipc_p2p_copy_to_peer_ptr_impl(const at::Tensor& src, uint64_t peer_dst, int64_t nbytes, bool non_blocking) {
    TORCH_CHECK(src.device().type() == c10::DeviceType::XPU, "src must be on XPU");
    TORCH_CHECK(src.is_contiguous(), "src must be contiguous");
    TORCH_CHECK(peer_dst != 0, "peer_dst must be a non-null pointer");
    TORCH_CHECK(nbytes > 0, "nbytes must be positive");
    TORCH_CHECK(static_cast<size_t>(nbytes) <= src.nbytes(), "nbytes exceeds src tensor size");

    const int device_index = src.device().index();
    auto env = env_for_device(device_index);
    uint64_t token;
    {
        auto& reg = ipc_registry();
        std::lock_guard<std::mutex> lock(reg.mtx);
        const auto it = reg.env_by_device.find(device_index);
        TORCH_CHECK(it != reg.env_by_device.end() && it->second == env, "Ring IPC environment was concurrently collected");
        token = env->copy_engine->submit_to_peer(reinterpret_cast<void*>(peer_dst), src, static_cast<size_t>(nbytes));
    }
    if (!non_blocking) {
        ipc_p2p_copy_wait_impl(token);
        return 0;
    }
    return token;
}

}  // namespace ring_attn
}  // namespace FLASH_NAMESPACE
