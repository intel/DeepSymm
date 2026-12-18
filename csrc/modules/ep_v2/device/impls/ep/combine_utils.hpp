#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <ep_v2/common/exception.hpp>
#include <ep_v2/device/common/compiled.hpp>
#include <ep_v2/device/common/math.hpp>
#include <ep_v2/device/common/warp.hpp>

namespace deep_symm::ep_v2::ep {

template <bool kUseExpandedLayout, bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr bool use_rank_layout() {
    if constexpr (kUseExpandedLayout and not kAllowMultipleReduction)
        return false;
    return kNumRanks <= kNumTopk;
}

template <bool kUseExpandedLayout, bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr int get_num_tokens_in_layout() {
    return use_rank_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>() ? kNumRanks : kNumTopk;
}

// With cross-NUMA forwarding, at most `kNumRanks / 2` same-NUMA contributors plus one cross-NUMA partner sum arrive at
// each source token: give each source its own contiguous `[kNumMaxTokensPerRank]` slot when `kNumTokensInLayout` fits
template <bool kForward, bool kUseExpandedLayout, bool kAllowMultipleReduction, int kNumRanks, int kNumTopk>
constexpr bool use_forward_slot_layout() {
    return kForward and (not kUseExpandedLayout or kAllowMultipleReduction) and
        (kNumRanks / 2 + 1 <= get_num_tokens_in_layout<kUseExpandedLayout, kAllowMultipleReduction, kNumRanks, kNumTopk>());
}

// Returns 0 if no factor works (checked by the callers' static assertions)
template <int kLength, int kMaxUnrollFactor, int kWarpSize = 32>
constexpr int get_max_unroll_factor() {
    for (int i = kMaxUnrollFactor; i >= 1; --i)
        if (kLength % (kWarpSize * i) == 0)
            return i;
    return 0;
}

// Sort valid top-k indices (set bits of `mask`) to the front, invalid ones are -1
// NOTES: `fetch_func` may be a sub-group collective, so it is called unconditionally
template <int kNumValidTopk, typename fetch_func_t>
inline void compute_topk_slots(int (&topk_slot_idx)[kNumValidTopk], uint32_t mask, const fetch_func_t& fetch_func) {
#pragma unroll
    for (int k = 0; k < kNumValidTopk; ++k) {
        const int lowest_idx = warp::get_first_lane_idx(mask);
        const auto fetched = fetch_func(lowest_idx >= 0 ? lowest_idx : 0);
        mask &= mask - 1;
        topk_slot_idx[k] = lowest_idx >= 0 ? fetched : -1;
    }
}

// Slice variant of `combine_reduce` over `[start_vec, min(start_vec + kVecsPerSplit, kHiddenVec))`.
template <int kHiddenVec, int kVecsPerSplit, int kUnrollFactor, int kNumValidTopk, typename load_func_t, typename store_func_t>
inline void combine_reduce_slice(const int& lane_idx,
                                 const int& start_vec,
                                 const int (&topk_slot_idx)[kNumValidTopk],
                                 const load_func_t& load_func,
                                 const store_func_t& store_func,
                                 const int4_t* bias_0 = nullptr,
                                 const int4_t* bias_1 = nullptr) {
    constexpr int kNumElemsPerVec = sizeof(int4_t) / sizeof(uint16_t);
    constexpr int kTileVecs = kUnrollFactor * 32;
    EP_STATIC_ASSERT(kUnrollFactor > 0, "Invalid unrolling");
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");
    EP_STATIC_ASSERT(kVecsPerSplit > 0 and kVecsPerSplit % 32 == 0, "kVecsPerSplit must be a positive multiple of 32");

    constexpr int kFullTiles = kVecsPerSplit / kTileVecs;
    constexpr int kTailStartOffset = kFullTiles * kTileVecs;
    constexpr int kTailVecs = kVecsPerSplit - kTailStartOffset;
    constexpr int kTailSteps = kTailVecs / 32;
    constexpr bool kMayHitEnd = (kHiddenVec % kVecsPerSplit) != 0;

    if constexpr (kFullTiles > 0) {
#pragma unroll 1
        for (int i = 0; i < kFullTiles; ++i) {
            const int base_vec_idx = start_vec + i * kTileVecs;
            if constexpr (kMayHitEnd) {
                if (base_vec_idx >= kHiddenVec)
                    return;
            }
            const bool need_bounds = kMayHitEnd and (base_vec_idx + kTileVecs > kHiddenVec);
            float reduced[kUnrollFactor][kNumElemsPerVec] = {};
            const auto accumulate = [&](const int& j, const int4_t& value) {
                const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                    reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
                }
            };
            const auto get_vec_idx = [=](const int& j) { return base_vec_idx + j * 32 + lane_idx; };

            if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j) {
                    const int vec_idx = get_vec_idx(j);
                    if (not need_bounds or vec_idx < kHiddenVec) {
                        if (bias_0 != nullptr)
                            accumulate(j, bias_0[vec_idx]);
                        if (bias_1 != nullptr)
                            accumulate(j, bias_1[vec_idx]);
                    }
                }
            }

#pragma unroll
            for (int k = 0; k < kNumValidTopk; ++k) {
                if (topk_slot_idx[k] < 0)
                    break;
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j) {
                    const int vec_idx = get_vec_idx(j);
                    if (not need_bounds or vec_idx < kHiddenVec)
                        accumulate(j, load_func(topk_slot_idx[k], vec_idx));
                }
            }

#pragma unroll
            for (int j = 0; j < kUnrollFactor; ++j) {
                const int vec_idx = get_vec_idx(j);
                if (not need_bounds or vec_idx < kHiddenVec) {
                    uint32_t words[4];
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                        const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                        words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    }
                    store_func(vec_idx, int4_t{words[0], words[1], words[2], words[3]});
                }
            }
        }
    }

    if constexpr (kTailSteps > 0) {
        const int base_vec_idx = start_vec + kTailStartOffset;
        if constexpr (kMayHitEnd) {
            if (base_vec_idx >= kHiddenVec)
                return;
        }
        const bool need_bounds = kMayHitEnd and (base_vec_idx + kTailVecs > kHiddenVec);
        float reduced[kTailSteps][kNumElemsPerVec] = {};
        const auto accumulate = [&](const int& j, const int4_t& value) {
            const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
            }
        };
        const auto get_vec_idx = [=](const int& j) { return base_vec_idx + j * 32 + lane_idx; };

        if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if (not need_bounds or vec_idx < kHiddenVec) {
                    if (bias_0 != nullptr)
                        accumulate(j, bias_0[vec_idx]);
                    if (bias_1 != nullptr)
                        accumulate(j, bias_1[vec_idx]);
                }
            }
        }

#pragma unroll
        for (int k = 0; k < kNumValidTopk; ++k) {
            if (topk_slot_idx[k] < 0)
                break;
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if (not need_bounds or vec_idx < kHiddenVec)
                    accumulate(j, load_func(topk_slot_idx[k], vec_idx));
            }
        }

#pragma unroll
        for (int j = 0; j < kTailSteps; ++j) {
            const int vec_idx = get_vec_idx(j);
            if (not need_bounds or vec_idx < kHiddenVec) {
                uint32_t words[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                    const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                    words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                store_func(vec_idx, int4_t{words[0], words[1], words[2], words[3]});
            }
        }
    }
}

// Sum BF16 rows (plus optional BF16 biases) in FP32, and store the BF16 result
// Differences from upstream: always FP32 accumulation (no BF16x2 add bypass), and the source loads and
// destination stores are callbacks, as there is no shared memory staging.
//   - `load_func(slot_idx, vec_idx)` returns the `int4_t` (8 x BF16) of a valid slot
//   - `store_func(vec_idx, value)` stores the reduced `int4_t`
template <int kHiddenVec, int kUnrollFactor, int kNumValidTopk, typename load_func_t, typename store_func_t>
inline void combine_reduce(const int& lane_idx,
                           const int (&topk_slot_idx)[kNumValidTopk],
                           const load_func_t& load_func,
                           const store_func_t& store_func,
                           const int4_t* bias_0 = nullptr,
                           const int4_t* bias_1 = nullptr) {
    constexpr int kNumElemsPerVec = sizeof(int4_t) / sizeof(uint16_t);
    EP_STATIC_ASSERT(kUnrollFactor > 0, "Invalid unrolling");
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    constexpr int kTileVecs = kUnrollFactor * 32;
    constexpr int kFullTiles = kHiddenVec / kTileVecs;
    constexpr int kTailStart = kFullTiles * kTileVecs;
    constexpr int kTailVecs = kHiddenVec - kTailStart;
    constexpr int kTailSteps = kTailVecs > 0 ? math::constexpr_ceil_div(kTailVecs, 32) : 0;

    if constexpr (kFullTiles > 0) {
#pragma unroll 1
        for (int i = 0; i < kFullTiles; ++i) {
            const int base_vec_idx = i * kTileVecs;
            float reduced[kUnrollFactor][kNumElemsPerVec] = {};
            const auto accumulate = [&](const int& j, const int4_t& value) {
                const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                    reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
                }
            };
            const auto get_vec_idx = [=](const int& j) { return base_vec_idx + j * 32 + lane_idx; };

            if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j) {
                    if (bias_0 != nullptr)
                        accumulate(j, bias_0[get_vec_idx(j)]);
                    if (bias_1 != nullptr)
                        accumulate(j, bias_1[get_vec_idx(j)]);
                }
            }

#pragma unroll
            for (int k = 0; k < kNumValidTopk; ++k) {
                if (topk_slot_idx[k] < 0)
                    break;
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j)
                    accumulate(j, load_func(topk_slot_idx[k], get_vec_idx(j)));
            }

#pragma unroll
            for (int j = 0; j < kUnrollFactor; ++j) {
                uint32_t words[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                    const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                    words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                store_func(get_vec_idx(j), int4_t{words[0], words[1], words[2], words[3]});
            }
        }
    }

    if constexpr (kTailSteps > 0) {
        constexpr bool kNeedTailBounds = (kTailVecs % 32) != 0;
        float reduced[kTailSteps][kNumElemsPerVec] = {};
        const auto accumulate = [&](const int& j, const int4_t& value) {
            const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
            }
        };
        const auto get_vec_idx = [=](const int& j) { return kTailStart + j * 32 + lane_idx; };

        if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if constexpr (kNeedTailBounds) {
                    if (vec_idx >= kHiddenVec)
                        continue;
                }
                if (bias_0 != nullptr)
                    accumulate(j, bias_0[vec_idx]);
                if (bias_1 != nullptr)
                    accumulate(j, bias_1[vec_idx]);
            }
        }

#pragma unroll
        for (int k = 0; k < kNumValidTopk; ++k) {
            if (topk_slot_idx[k] < 0)
                break;
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if constexpr (kNeedTailBounds) {
                    if (vec_idx >= kHiddenVec)
                        continue;
                }
                accumulate(j, load_func(topk_slot_idx[k], vec_idx));
            }
        }

#pragma unroll
        for (int j = 0; j < kTailSteps; ++j) {
            const int vec_idx = get_vec_idx(j);
            if constexpr (kNeedTailBounds) {
                if (vec_idx >= kHiddenVec)
                    continue;
            }
            uint32_t words[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            store_func(vec_idx, int4_t{words[0], words[1], words[2], words[3]});
        }
    }
}

// Scale a single BF16x8 vector by an FP32 weight and convert back to BF16x8.
inline int4_t scale_bf16x8(const int4_t& value, const float& weight) {
    const uint32_t words[4] = {value.x, value.y, value.z, value.w};
    uint32_t out_words[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const float lo_f = sycl::bit_cast<float>(words[l] << 16) * weight;
        const float hi_f = sycl::bit_cast<float>(words[l] & 0xffff0000u) * weight;
        const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(lo_f));
        const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(hi_f));
        out_words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return int4_t{out_words[0], out_words[1], out_words[2], out_words[3]};
}

// Weighted variant of `combine_reduce`: multiplies each slot's BF16 row by `slot_weights[k]` in FP32
// while accumulating, and stores the BF16 result.
template <int kHiddenVec, int kUnrollFactor, int kNumValidTopk, typename load_func_t, typename store_func_t>
inline void combine_reduce_weighted(const int& lane_idx,
                                    const int (&topk_slot_idx)[kNumValidTopk],
                                    const float (&slot_weights)[kNumValidTopk],
                                    const load_func_t& load_func,
                                    const store_func_t& store_func,
                                    const int4_t* bias_0 = nullptr,
                                    const int4_t* bias_1 = nullptr) {
    constexpr int kNumElemsPerVec = sizeof(int4_t) / sizeof(uint16_t);
    EP_STATIC_ASSERT(kUnrollFactor > 0, "Invalid unrolling");
    EP_STATIC_ASSERT(kNumValidTopk > 0, "Invalid top-k");

    constexpr int kTileVecs = kUnrollFactor * 32;
    constexpr int kFullTiles = kHiddenVec / kTileVecs;
    constexpr int kTailStart = kFullTiles * kTileVecs;
    constexpr int kTailVecs = kHiddenVec - kTailStart;
    constexpr int kTailSteps = kTailVecs > 0 ? math::constexpr_ceil_div(kTailVecs, 32) : 0;

    if constexpr (kFullTiles > 0) {
#pragma unroll 1
        for (int i = 0; i < kFullTiles; ++i) {
            const int base_vec_idx = i * kTileVecs;
            float reduced[kUnrollFactor][kNumElemsPerVec] = {};
            const auto accumulate = [&](const int& j, const int4_t& value) {
                const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                    reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
                }
            };
            const auto accumulate_weighted = [&](const int& j, const int4_t& value, const float& w) {
                const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16) * w;
                    reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u) * w;
                }
            };
            const auto get_vec_idx = [=](const int& j) { return base_vec_idx + j * 32 + lane_idx; };

            if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j) {
                    if (bias_0 != nullptr)
                        accumulate(j, bias_0[get_vec_idx(j)]);
                    if (bias_1 != nullptr)
                        accumulate(j, bias_1[get_vec_idx(j)]);
                }
            }

#pragma unroll
            for (int k = 0; k < kNumValidTopk; ++k) {
                if (topk_slot_idx[k] < 0)
                    break;
                const float w = slot_weights[k];
#pragma unroll
                for (int j = 0; j < kUnrollFactor; ++j)
                    accumulate_weighted(j, load_func(topk_slot_idx[k], get_vec_idx(j)), w);
            }

#pragma unroll
            for (int j = 0; j < kUnrollFactor; ++j) {
                uint32_t words[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                    const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                    words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                store_func(get_vec_idx(j), int4_t{words[0], words[1], words[2], words[3]});
            }
        }
    }

    if constexpr (kTailSteps > 0) {
        constexpr bool kNeedTailBounds = (kTailVecs % 32) != 0;
        float reduced[kTailSteps][kNumElemsPerVec] = {};
        const auto accumulate = [&](const int& j, const int4_t& value) {
            const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16);
                reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u);
            }
        };
        const auto accumulate_weighted = [&](const int& j, const int4_t& value, const float& w) {
            const uint32_t words[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                reduced[j][l * 2 + 0] += sycl::bit_cast<float>(words[l] << 16) * w;
                reduced[j][l * 2 + 1] += sycl::bit_cast<float>(words[l] & 0xffff0000u) * w;
            }
        };
        const auto get_vec_idx = [=](const int& j) { return kTailStart + j * 32 + lane_idx; };

        if (bias_0 != nullptr or bias_1 != nullptr) {
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if constexpr (kNeedTailBounds) {
                    if (vec_idx >= kHiddenVec)
                        continue;
                }
                if (bias_0 != nullptr)
                    accumulate(j, bias_0[vec_idx]);
                if (bias_1 != nullptr)
                    accumulate(j, bias_1[vec_idx]);
            }
        }

#pragma unroll
        for (int k = 0; k < kNumValidTopk; ++k) {
            if (topk_slot_idx[k] < 0)
                break;
            const float w = slot_weights[k];
#pragma unroll
            for (int j = 0; j < kTailSteps; ++j) {
                const int vec_idx = get_vec_idx(j);
                if constexpr (kNeedTailBounds) {
                    if (vec_idx >= kHiddenVec)
                        continue;
                }
                accumulate_weighted(j, load_func(topk_slot_idx[k], vec_idx), w);
            }
        }

#pragma unroll
        for (int j = 0; j < kTailSteps; ++j) {
            const int vec_idx = get_vec_idx(j);
            if constexpr (kNeedTailBounds) {
                if (vec_idx >= kHiddenVec)
                    continue;
            }
            uint32_t words[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const auto lo = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 0]));
                const auto hi = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(reduced[j][l * 2 + 1]));
                words[l] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            store_func(vec_idx, int4_t{words[0], words[1], words[2], words[3]});
        }
    }
}

}  // namespace deep_symm::ep_v2::ep
