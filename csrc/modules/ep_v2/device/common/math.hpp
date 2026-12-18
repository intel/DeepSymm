#pragma once

#include <cstddef>
#include <cstdint>

namespace deep_symm::ep_v2::math {

template <typename T>
inline T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T>
inline constexpr T constexpr_ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T, bool kDoCeilAlignment = true>
inline T align(T a, T b) {
    return (kDoCeilAlignment ? ceil_div(a, b) : (a / b)) * b;
}

template <typename T, bool kDoCeilAlignment = true>
inline constexpr T constexpr_align(T a, T b) {
    return (kDoCeilAlignment ? constexpr_ceil_div(a, b) : (a / b)) * b;
}

template <typename dtype_t>
inline bool is_decoded_positive_ready(const dtype_t& value) {
    return value >= 0;
}

template <typename dtype_t>
inline dtype_t encode_decode_positive(const dtype_t& value) {
    return -value - static_cast<dtype_t>(1);
}

template <typename dtype_t = void>
inline dtype_t* advance_ptr(void* ptr, const int64_t num_bytes) {
    return reinterpret_cast<dtype_t*>(static_cast<int8_t*>(ptr) + num_bytes);
}

inline ptrdiff_t ptr_diff(const void* ptr, const void* base) {
    return static_cast<const int8_t*>(ptr) - static_cast<const int8_t*>(base);
}

}  // namespace deep_symm::ep_v2::math
