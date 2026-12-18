#pragma once

#include <cstdint>

// todo: consider making EP_NUM_TOPK_IDX_BITS configurable for 32bit?
#ifndef EP_NUM_TOPK_IDX_BITS
#define EP_NUM_TOPK_IDX_BITS 64
#endif

namespace deep_symm::ep_v2 {

template <int kNumBits>
struct int_with_bits {};
template <>
struct int_with_bits<32> {
    using type = int32_t;
};
template <>
struct int_with_bits<64> {
    using type = int64_t;
};

using topk_idx_t = int_with_bits<EP_NUM_TOPK_IDX_BITS>::type;

struct alignas(16) int4_t {
    uint32_t x, y, z, w;
};

// todo: only consider block-wise and mxfp8, do we need nvfp8?
union sf_pack_t {
    float fp32;
    int ue8m0x4;
};

// Alignment requirements, aligned with 32B which is a memory burst
// Segment alignment inside a token (hidden / SF / metadata);
// todo: need to further check rnic micro architecture and check 64B is correct?
constexpr int kNumTokenAlignmentBytes = 32;
constexpr int kNumRDMAAlignmentBytes = 64;
constexpr int kNumAllocationAlignmentBytes = 2 * 1024 * 1024;
static_assert(kNumRDMAAlignmentBytes % kNumTokenAlignmentBytes == 0);
static_assert(kNumAllocationAlignmentBytes % kNumRDMAAlignmentBytes == 0);

// Communication limits
constexpr int kNumMaxRanks = 1024;
constexpr int kNumMaxRDMARanks = kNumMaxRanks;
constexpr int kNumMaxPCIeRanks = 8;
constexpr int kNumMaxScaleoutRanks = kNumMaxRanks;
constexpr int kNumMaxScaleupRanks = kNumMaxPCIeRanks;
// todo: for multiple parallel contexts, need further investigation
constexpr int kNumMaxContexts = 8;
constexpr int kNumMaxQPs = 1024;
constexpr int kDefaultQPDepth = 1024;
constexpr int kNumMaxSignalBytes = 64 * 1024 * 1024;

}  // namespace deep_symm::ep_v2
