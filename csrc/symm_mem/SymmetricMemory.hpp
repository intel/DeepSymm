#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace deep_symm {

enum class SymmMemoryKind : uint8_t {
    IPC = 0,
    ISHMEM = 1,
};

struct SymmInitParams {
    int device_idx = -1;
    int rank = -1;
    int world_size = -1;
    std::string process_name;
    // Registered c10d group name; IPC exchange uses its store for handle exchange.
    std::string group_name;
};

struct SymmInfo {
    SymmMemoryKind kind = SymmMemoryKind::IPC;
    std::string process_name;
    int rank = -1;
    int world_size = -1;
    size_t total_bytes = 0;
};

struct SymmAllocation {
    void* local_ptr = nullptr;
    size_t size_bytes = 0;
};

struct SymmExchange {
    std::vector<void*> peer_ptrs;
    std::vector<void*> signal_ptrs;
};

class SymmetricMemory {
public:
    virtual ~SymmetricMemory() = default;

    virtual SymmMemoryKind kind() const = 0;
    virtual const char* kind_name() const = 0;

    virtual void init(const SymmInitParams& params) = 0;
    virtual void finalize() = 0;

    virtual SymmAllocation alloc(size_t size_bytes) = 0;
    virtual SymmExchange exchange(const SymmAllocation& allocation) = 0;
    virtual void free(const SymmAllocation& allocation) = 0;

    virtual SymmInfo info() const = 0;

    bool supports_native_symm() const { return true; }

    virtual void* get_sym_ptr(void* ptr, const int& dst_rank_idx) const = 0;
};

using SymmetricMemoryPtr = std::shared_ptr<SymmetricMemory>;

// ---------------------------------------------------------------------------
// Process-global registry: get-or-create with cache
// ---------------------------------------------------------------------------

/// Create a new SymmetricMemory without caching (factory only).
/// Implemented in the concrete backend .cpp files via this header;
/// the definition lives in a single TU (see note below).
SymmetricMemoryPtr create_symmetric_memory(const std::string& kind);

/// Thread-safe get-or-create.
/// Cache key: (kind, process_name, device_idx).
/// Returns cached instance if size >= min_size_bytes; otherwise rebuilds.
inline SymmetricMemoryPtr get_or_create_symmetric_memory(const std::string& kind, const SymmInitParams& params, size_t min_size_bytes = 0) {
    // Function-local statics: initialized once, thread-safe per C++11+.
    struct RegistryKey {
        std::string kind;
        std::string process_name;
        int device_idx;
        bool operator==(const RegistryKey& o) const {
            return kind == o.kind && process_name == o.process_name && device_idx == o.device_idx;
        }
    };
    struct KeyHash {
        size_t operator()(const RegistryKey& k) const {
            size_t h1 = std::hash<std::string>{}(k.kind);
            size_t h2 = std::hash<std::string>{}(k.process_name);
            size_t h3 = std::hash<int>{}(k.device_idx);
            return h1 ^ (h2 << 1) ^ (h3 << 2);
        }
    };
    static std::mutex mu;
    static std::unordered_map<RegistryKey, std::weak_ptr<SymmetricMemory>, KeyHash> cache;

    RegistryKey key{kind, params.process_name, params.device_idx};

    std::lock_guard<std::mutex> guard(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
        auto existing = it->second.lock();
        if (existing) {
            auto info = existing->info();
            if (info.rank != params.rank || info.world_size != params.world_size) {
                throw std::runtime_error(
                    "get_or_create_symmetric_memory: inconsistent rank/world_size "
                    "for cache key '" +
                    params.process_name + "'");
            }
            if (min_size_bytes <= static_cast<size_t>(info.total_bytes)) {
                return existing;
            }
            existing->finalize();
        }
        cache.erase(it);
    }

    auto sm = create_symmetric_memory(kind);
    sm->init(params);
    if (min_size_bytes > 0) {
        sm->alloc(min_size_bytes);
    }
    cache.emplace(std::move(key), sm);
    return sm;
}

}  // namespace deep_symm
