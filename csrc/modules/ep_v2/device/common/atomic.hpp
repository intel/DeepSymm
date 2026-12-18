#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace deep_symm::ep_v2::atomic {

template <typename dtype_t, sycl::memory_scope kScope = sycl::memory_scope::device>
using global_ref_t = sycl::atomic_ref<dtype_t, sycl::memory_order::relaxed, kScope, sycl::access::address_space::global_space>;

// `atomicAdd_block`: work-group scope on any address space (SLM in practice, as upstream). Generic keeps the CUDA
// semantics for global pointers too; for SLM pointers IGC resolves it to the same `atomic_*.slm` as `local_space`
// todo: here we might need to abstract the global and local address spaces for better portability
template <typename dtype_t>
using local_ref_t =
    sycl::atomic_ref<dtype_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::generic_space>;

template <typename dtype_t>
inline dtype_t add(dtype_t* ptr, const dtype_t& value) {
    return global_ref_t<dtype_t>(*ptr).fetch_add(value);
}

template <typename dtype_t>
inline dtype_t add_block(dtype_t* ptr, const dtype_t& value) {
    return local_ref_t<dtype_t>(*ptr).fetch_add(value);
}

template <typename dtype_t>
inline void red_add(dtype_t* ptr, const dtype_t& value) {
    global_ref_t<dtype_t>(*ptr).fetch_add(value);
}

// Polling device-scope atomic counters, which reside in L3
template <typename dtype_t>
inline dtype_t ld_relaxed(dtype_t* ptr) {
    return global_ref_t<dtype_t>(*ptr).load();
}

template <typename dtype_t>
inline dtype_t ld_acquire(dtype_t* ptr) {
    return global_ref_t<dtype_t>(*ptr).load(sycl::memory_order::acquire);
}

template <typename dtype_t>
inline void st_relaxed(dtype_t* ptr, const dtype_t& value) {
    global_ref_t<dtype_t>(*ptr).store(value);
}

template <typename dtype_t>
inline void st_release(dtype_t* ptr, const dtype_t& value) {
    global_ref_t<dtype_t>(*ptr).store(value, sycl::memory_order::release);
}

template <typename dtype_t>
inline dtype_t add_acq_rel(dtype_t* ptr, const dtype_t& value) {
    return global_ref_t<dtype_t>(*ptr).fetch_add(value, sycl::memory_order::acq_rel);
}

template <typename dtype_t>
inline dtype_t fetch_or(dtype_t* ptr, const dtype_t& value) {
    return global_ref_t<dtype_t>(*ptr).fetch_or(value);
}

}  // namespace deep_symm::ep_v2::atomic
