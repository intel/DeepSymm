#pragma once

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {
namespace ring_attn {

// All methods are serialized by IpcRegistry::mtx.
// The registry retains this engine until every submitted copy is retired.
class SyclCopyEngine {
public:
    SyclCopyEngine(const sycl::context& context, const sycl::device& device)
        : queue_(context, device, sycl::property_list{sycl::property::queue::in_order{}}) {
        const char* value = std::getenv("DEEPSYMM_RING_IPC_TIMEOUT_MS");
        const std::string text = value ? value : "120000";
        size_t parsed = 0;
        const auto timeout_ms = std::stoll(text, &parsed);
        TORCH_CHECK(parsed == text.size() && timeout_ms > 0, "DEEPSYMM_RING_IPC_TIMEOUT_MS must be a positive integer");
        timeout_ = std::chrono::milliseconds(timeout_ms);
    }

    SyclCopyEngine(const SyclCopyEngine&) = delete;
    SyclCopyEngine& operator=(const SyclCopyEngine&) = delete;

    uint64_t submit_from_peer(const at::Tensor& dst, const void* peer_src, size_t nbytes) {
        return submit_copy(dst.data_ptr(), peer_src, nbytes, dst);
    }

    uint64_t submit_to_peer(void* peer_dst, const at::Tensor& src, size_t nbytes) {
        return submit_copy(peer_dst, src.data_ptr(), nbytes, src);
    }

private:
    uint64_t submit_copy(void* dst, const void* src, size_t nbytes, const at::Tensor& retained) {
        TORCH_CHECK(pending_.size() < kCapacity, "Ring IPC copy event pool exhausted; wait outstanding tokens");

        // Tokens are process-wide and are never native pointer addresses.
        static std::atomic<uint64_t> next_token{1};
        const uint64_t token = next_token.fetch_add(1, std::memory_order_relaxed);
        TORCH_CHECK(token != 0, "Ring IPC completion token overflow");

        // Retain the local endpoint before submitting GPU work. Pulls retain the
        // destination; pushes retain the source until completion.
        const auto inserted = pending_.emplace(token, Transfer{sycl::event{}, retained});
        TORCH_CHECK(inserted.second, "Ring IPC completion token collision");
        try {
            inserted.first->second.event = queue_.memcpy(dst, src, nbytes);
        } catch (...) {
            pending_.erase(inserted.first);
            throw;
        }
        return token;
    }

public:
    bool contains(uint64_t token) const { return pending_.find(token) != pending_.end(); }

    bool empty() const { return pending_.empty(); }

    void wait(uint64_t token) {
        const auto it = pending_.find(token);
        TORCH_CHECK(it != pending_.end(), "Unknown or already retired Ring IPC token: ", token);
        const auto deadline = std::chrono::steady_clock::now() + timeout_;
        while (it->second.event.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
            TORCH_CHECK(std::chrono::steady_clock::now() < deadline,
                        "Timed out waiting for Ring IPC SYCL copy, token=",
                        token,
                        "; the local endpoint and event remain retained");
            std::this_thread::yield();
        }
        it->second.event.wait_and_throw();
        pending_.erase(it);
    }

    // Explicit teardown operation. It waits AND retires outstanding tokens.
    // On error, the failing and remaining records stay alive in the registry.
    void drain() {
        while (!pending_.empty()) {
            wait(pending_.begin()->first);
        }
    }

private:
    static constexpr size_t kCapacity = 256;

    struct Transfer {
        sycl::event event;
        at::Tensor retained;
    };

    sycl::queue queue_;
    std::unordered_map<uint64_t, Transfer> pending_;
    std::chrono::milliseconds timeout_{0};
};

}  // namespace ring_attn
}  // namespace FLASH_NAMESPACE