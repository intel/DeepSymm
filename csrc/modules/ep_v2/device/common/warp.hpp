#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/free_function_queries.hpp>

namespace deep_symm::ep_v2::warp {

constexpr int kWarpSize = 32;

inline sycl::sub_group get_sub_group() {
    return sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
}

inline int get_lane_idx() {
    return static_cast<int>(get_sub_group().get_local_linear_id());
}

inline int get_warp_idx() {
    return static_cast<int>(get_sub_group().get_group_linear_id());
}

inline bool elect_one_sync() {
    return get_lane_idx() == 0;
}

template <typename dtype_t>
inline dtype_t exchange(const dtype_t& value, const int& src_lane_idx) {
    return sycl::select_from_group(get_sub_group(), value, src_lane_idx);
}

inline uint32_t gather(const bool& value) {
    uint32_t bits = 0;
    sycl::ext::oneapi::group_ballot(get_sub_group(), value).extract_bits(bits);
    return bits;
}

inline int reduce_add(const int& value) {
    return sycl::reduce_over_group(get_sub_group(), value, sycl::plus<int>());
}

// Highest set lane, equivalent to `31 - __clz(mask)` (-1 for an empty mask)
inline int get_master_lane_idx(const uint32_t& mask) {
    return 31 - static_cast<int>(sycl::clz(mask));
}

// Lowest set lane, equivalent to `__ffs(mask) - 1` (-1 for an empty mask)
inline int get_first_lane_idx(const uint32_t& mask) {
    return mask == 0 ? -1 : static_cast<int>(sycl::ctz(mask));
}

// Whether this lane is the highest lane holding `value` (no `__match_any_sync` in SYCL)
inline bool deduplicate(const int& value, const int& lane_idx) {
    bool is_master = true;
#pragma unroll
    for (int i = 0; i < kWarpSize; ++i) {
        const auto other = exchange(value, i);
        is_master &= not(i > lane_idx and other == value);
    }
    return is_master;
}

// Mask of lanes holding the same `value`, equivalent to `__match_any_sync`
inline uint32_t match(const int& value) {
    uint32_t mask = 0;
#pragma unroll
    for (int i = 0; i < kWarpSize; ++i)
        mask |= static_cast<uint32_t>(exchange(value, i) == value) << i;
    return mask;
}

inline int warp_inclusive_sum(const int& value, const int& lane_idx) {
    return sycl::inclusive_scan_over_group(get_sub_group(), value, sycl::plus<int>());
}

inline int warp_exclusive_sum(const int& value, const int& lane_idx) {
    return warp_inclusive_sum(value, lane_idx) - value;
}

}  // namespace deep_symm::ep_v2::warp
