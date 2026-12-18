/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 MXFP8 bridge for DeepSymm.
 *
 * Q/K/V are smoothed according to the caller's flags, quantized to E4M3 with
 * UE8M0 scales per 32-element GEMM-K block, and consumed by the native Xe3
 * block-scaled FMHA kernel. The bridge accepts packed HND/NHD BF16 inputs and
 * exposes a five-payload prepared layout (K, V, K scale, V scale, V mean).
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "namespace_config.h"
#include "attention_device.hpp"

namespace FLASH_NAMESPACE {
namespace {

using namespace cute;
using namespace deep_symm::mxfp8_detail;

constexpr float kFP8Max = 448.0f;
constexpr int kMXGroupSize = 32;
constexpr int kQuantWgSize = 256;
constexpr int kQuantVec = 8;
constexpr int kQuantSubgroups = kQuantWgSize / 32;
constexpr int kRedSlices = 8;
constexpr float kFloatMax = 3.402823466e+38f;
constexpr int kMaxJobs = 2;

// Validation hook for the NHD16 Q/K fast path. `DEEPSYMM_MXFP8_QK_GENERIC=1`
// selects the portable row-per-subgroup quantizer at process start; the
// explicit override lets unit tests A/B both kernels in one process.
std::atomic<int>& qk_nhd16_override() {
    static std::atomic<int> state{-1};
    return state;
}

bool qk_nhd16_enabled() {
    int const state = qk_nhd16_override().load(std::memory_order_relaxed);
    if (state >= 0) return state != 0;
    static bool const env_enabled = [] {
        char const* value = std::getenv("DEEPSYMM_MXFP8_QK_GENERIC");
        return value == nullptr || value[0] == '\0' || value[0] == '0';
    }();
    return env_enabled;
}

// Same contract for the tiled V quantizer: `DEEPSYMM_MXFP8_V_LEGACY=1` keeps
// the channel-per-lane kernel reachable for A/B testing.
std::atomic<int>& v_tiled_override() {
    static std::atomic<int> state{-1};
    return state;
}

bool v_tiled_enabled() {
    int const state = v_tiled_override().load(std::memory_order_relaxed);
    if (state >= 0) return state != 0;
    static bool const env_enabled = [] {
        char const* value = std::getenv("DEEPSYMM_MXFP8_V_LEGACY");
        return value == nullptr || value[0] == '\0' || value[0] == '0';
    }();
    return env_enabled;
}

template <typename U, int N>
struct alignas(sizeof(U) * N) Vec {
    U v[N];
};

CUTLASS_DEVICE float inverse_mx_scale(int exponent) {
    return sycl::bit_cast<float>(uint32_t(127 - exponent) << 23);
}

CUTLASS_DEVICE uint8_t to_e4m3_clamped(float x) {
    constexpr uint32_t kDenormMagic = 141u << 23;
    uint32_t bits = sycl::bit_cast<uint32_t>(x);
    uint32_t sign = bits & 0x80000000u;
    uint32_t mag = bits ^ sign;
    uint32_t out;
    if (mag < (121u << 23)) {
        float shifted = sycl::bit_cast<float>(mag) + sycl::bit_cast<float>(kDenormMagic);
        out = sycl::bit_cast<uint32_t>(shifted) - kDenormMagic;
    } else {
        uint32_t mant_odd = (mag >> 20) & 1u;
        out = (mag - (120u << 23) + 0x7ffffu + mant_odd) >> 20;
    }
    return uint8_t(out | (sign >> 24));
}

inline int job_of(const int* ends, int njobs, size_t index, size_t& local) {
    int job = 0;
    while (job + 1 < njobs && index >= size_t(ends[job])) ++job;
    local = index - (job == 0 ? size_t(0) : size_t(ends[job - 1]));
    return job;
}

// Q/K token-major MXFP8 quantizer. Rows are written into a sequence-padded
// packed-HND plane, so a block whose valid length is shorter than the padded
// length retains zeros in the tail. Scales are [outer, block, padded_seq].
template <typename T, bool Rotate>
struct Mxfp8QKQuant {
    const T* in[kMaxJobs];
    uint8_t* out[kMaxJobs];
    uint8_t* scale[kMaxJobs];
    int seq_len[kMaxJobs];
    int out_seq_len[kMaxJobs];
    int row_end[kMaxJobs];
    int in_stride_s[kMaxJobs];
    int in_stride_h[kMaxJobs];
    int in_stride_b[kMaxJobs];
    int in_heads[kMaxJobs];
    const float* rot_signs = nullptr;
    int njobs = 0;
    int block_dim = 128;
    size_t nrows = 0;
    // Optional compact slot -> original head map for hybrid attention. The
    // destination plane stays COMPACT (indexed by slot); only the source read
    // is redirected. Null keeps the identity mapping.
    const int* head_map = nullptr;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        auto sg = item.get_sub_group();
        size_t row = size_t(item.get_group(0)) * kQuantSubgroups + sg.get_group_id()[0];
        if (row >= nrows) return;
        size_t local = 0;
        int job = job_of(row_end, njobs, row, local);
        int outer = int(local / size_t(seq_len[job]));
        int s = int(local % size_t(seq_len[job]));
        int lane = int(sg.get_local_id()[0]);
        int nblk = block_dim / kMXGroupSize;
        int const src_head = head_map != nullptr ? head_map[outer % in_heads[job]]
                                                : outer % in_heads[job];
        uint8_t* row_out = out[job] + size_t((outer * out_seq_len[job] + s) * block_dim);
        // The source is always addressed through the ORIGINAL head index, which is
        // the slot itself for an ordinary call and the mapped head for a hybrid
        // one; `in_heads` describes the compact destination only.
        const T* row_in = in[job]
                        + size_t(outer / in_heads[job]) * in_stride_b[job]
                        + size_t(src_head) * in_stride_h[job]
                        + size_t(s) * in_stride_s[job];
        uint8_t* row_scale = scale[job]
                           + size_t(outer) * size_t(out_seq_len[job]) * nblk + s;
        if constexpr (Rotate) {
            run_rot(sg, row_in, row_out, row_scale, job, lane);
        } else {
            run_plain(sg, row_in, row_out, row_scale, job, nblk, lane);
        }
    }

    CUTLASS_DEVICE void run_plain(sycl::sub_group sg, const T* row_in, uint8_t* row_out,
                                  uint8_t* row_scale, int job, int nblk, int lane) const {
        CUTLASS_PRAGMA_UNROLL
        for (int block = 0; block < nblk; ++block) {
            int d = block * kMXGroupSize + lane;
            float value = static_cast<float>(row_in[d]);
            float amax = sycl::reduce_over_group(sg, sycl::fabs(value), sycl::maximum<float>{});
            float target = sycl::fmax(amax / kFP8Max, 1e-30f);
            int exponent = int(sycl::ceil(sycl::log2(target)));
            float inverse = inverse_mx_scale(exponent);
            if (lane == 0) row_scale[size_t(block) * out_seq_len[job]] = uint8_t(exponent + 127);
            row_out[d] = to_e4m3_clamped(sycl::clamp(value * inverse, -kFP8Max, kFP8Max));
        }
    }

    CUTLASS_DEVICE void run_rot(sycl::sub_group sg, const T* row_in, uint8_t* row_out,
                                uint8_t* row_scale, int job, int lane) const {
        constexpr int kElems = 4;
        constexpr float kInvSqrt128 = 0.08838834764831845f;
        using VecT = Vec<T, kElems>;
        using VecF = Vec<float, kElems>;
        using VecO = Vec<uint8_t, kElems>;
        VecT vin = *reinterpret_cast<const VecT*>(row_in + lane * kElems);
        VecF vs = *reinterpret_cast<const VecF*>(rot_signs + lane * kElems);
        float r[kElems];
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kElems; ++e) r[e] = static_cast<float>(vin.v[e]) * vs.v[e];
        float a0 = r[0] + r[1], a1 = r[0] - r[1];
        float a2 = r[2] + r[3], a3 = r[2] - r[3];
        r[0] = a0 + a2; r[2] = a0 - a2; r[1] = a1 + a3; r[3] = a1 - a3;
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < 5; ++stage) {
            int mask = 1 << stage;
            bool upper = (lane & mask) != 0;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < kElems; ++e) {
                float other = sycl::permute_group_by_xor(sg, r[e], uint32_t(mask));
                r[e] = upper ? (other - r[e]) : (r[e] + other);
            }
        }
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kElems; ++e) r[e] *= kInvSqrt128;
        float vals[kElems];
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kElems; ++e) vals[e] = static_cast<float>(static_cast<T>(r[e]));
        int block = lane / 8;
        float amax = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kElems; ++e) amax = sycl::fmax(amax, sycl::fabs(vals[e]));
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < 3; ++stage)
            amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, uint32_t(1 << stage)));
        float target = sycl::fmax(amax / kFP8Max, 1e-30f);
        int exponent = int(sycl::ceil(sycl::log2(target)));
        float inverse = inverse_mx_scale(exponent);
        if ((lane & 7) == 0) row_scale[size_t(block) * out_seq_len[job]] = uint8_t(exponent + 127);
        VecO vout;
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < kElems; ++e)
            vout.v[e] = to_e4m3_clamped(sycl::clamp(vals[e] * inverse, -kFP8Max, kFP8Max));
        *reinterpret_cast<VecO*>(row_out + lane * kElems) = vout;
    }
};

// Quantizes one 128-element row with the donor's 16-elements-per-lane
// rotation layout: lane `dchunk` owns elements [16*dchunk, 16*dchunk+16), the
// eight lanes of the row group perform the three remaining rotation stages,
// and adjacent lanes merge the 32-element MX block amax.
template <typename T>
CUTLASS_DEVICE void quantize_rot16_row(const T* src, uint8_t* dst, uint8_t* scale_row,
                                       const float* rot_signs, int dchunk, int out_seq,
                                       sycl::sub_group sg) {
    using VecT = Vec<T, 8>;
    using VecF = Vec<float, 16>;
    using VecO = Vec<uint8_t, 16>;
    VecT vin[2];
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < 2; ++index)
        vin[index] = *reinterpret_cast<const VecT*>(src + index * 8);
    VecF signs = *reinterpret_cast<const VecF*>(rot_signs + dchunk * 16);

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float values[16];
    CUTLASS_PRAGMA_UNROLL
    for (int element = 0; element < 16; ++element)
        values[element] = static_cast<float>(vin[element / 8].v[element % 8])
                        * signs.v[element];

    CUTLASS_PRAGMA_UNROLL
    for (int stride = 1; stride < 16; stride <<= 1) {
        CUTLASS_PRAGMA_UNROLL
        for (int element = 0; element < 16; element += 2 * stride) {
            CUTLASS_PRAGMA_UNROLL
            for (int offset = 0; offset < stride; ++offset) {
                float const lhs = values[element + offset];
                float const rhs = values[element + offset + stride];
                values[element + offset] = lhs + rhs;
                values[element + offset + stride] = lhs - rhs;
            }
        }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < 3; ++stage) {
        int const mask = 1 << stage;
        bool const upper = (dchunk & mask) != 0;
        CUTLASS_PRAGMA_UNROLL
        for (int element = 0; element < 16; ++element) {
            float const other = sycl::permute_group_by_xor(sg, values[element], uint32_t(mask));
            values[element] = upper ? (other - values[element]) : (values[element] + other);
        }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int element = 0; element < 16; ++element)
        values[element] = static_cast<float>(static_cast<T>(values[element] * kInvSqrt128));

    float amax = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int element = 0; element < 16; ++element)
        amax = sycl::fmax(amax, sycl::fabs(values[element]));
    // One 32-element MX block spans a pair of adjacent lanes.
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1u));

    float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
    int const exponent = int(sycl::ceil(sycl::log2(target)));
    float const inverse = inverse_mx_scale(exponent);
    int const block = dchunk / 2;
    if ((dchunk & 1) == 0) scale_row[size_t(block) * out_seq] = uint8_t(exponent + 127);

    VecO converted;
    CUTLASS_PRAGMA_UNROLL
    for (int element = 0; element < 16; ++element)
        converted.v[element] = to_e4m3_clamped(
            sycl::clamp(values[element] * inverse, -kFP8Max, kFP8Max));
    *reinterpret_cast<VecO*>(dst) = converted;
}

// Token-major NHD Q/K quantizer. One subgroup covers four heads of one token;
// each lane owns a 16-element head-dimension chunk. Both Q and K run in one
// launch.
template <typename T>
struct Mxfp8QKQuantNHD16 {
    const T* in[kMaxJobs];
    uint8_t* out[kMaxJobs];
    uint8_t* scale[kMaxJobs];
    int heads[kMaxJobs];
    int seq_len[kMaxJobs];
    int out_seq_len[kMaxJobs];
    int in_stride_s[kMaxJobs];
    int in_stride_h[kMaxJobs];
    int wg_end[kMaxJobs];
    const float* rot_signs = nullptr;
    int toks_per_sg = 24;
    int njobs = 0;
    size_t total_wgs = 0;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        auto sg = item.get_sub_group();
        size_t wg = item.get_group(0);
        if (wg >= total_wgs) return;

        size_t local = 0;
        int job = job_of(wg_end, njobs, wg, local);
        int const heads_job = heads[job];
        int const seq = seq_len[job];
        int const out_seq = out_seq_len[job];
        int const heads_per_wg = heads_job / 4;
        int const head_block = int(local % heads_per_wg);
        int const token_block = int(local / heads_per_wg);

        int const lane = int(sg.get_local_id()[0]);
        int const subgroup = int(sg.get_group_id()[0]);
        int const head = head_block * 4 + lane / 8;
        int const dchunk = lane % 8;

        int64_t t = int64_t(token_block) * toks_per_sg * kQuantSubgroups + subgroup;
        if (t >= seq) return;

        int const input_stride_s = in_stride_s[job];
        const T* const in_base = in[job] + int64_t(head) * in_stride_h[job] + dchunk * 16;
        uint8_t* const out_base = out[job] + dchunk * 16;
        uint8_t* const scale_base = scale[job] + int64_t(head) * int64_t(out_seq) * 4;

        int s = int(t);
        const T* p = in_base + t * input_stride_s;
        uint8_t* q = out_base + (int64_t(head) * out_seq + s) * 128;
        uint8_t* row_scale = scale_base + s;
        int64_t const p_step = int64_t(kQuantSubgroups) * input_stride_s;

        for (int iteration = 0; iteration < toks_per_sg; ++iteration) {
            if (t >= seq) break;
            quantize_rot16_row<T>(p, q, row_scale, rot_signs, dchunk, out_seq, sg);

            t += kQuantSubgroups;
            p += p_step;
            s += kQuantSubgroups;
            if (s >= seq) {
                s -= seq;
                q = out_base + (int64_t(head) * out_seq + s) * 128;
                row_scale = scale_base + s;
            } else {
                q += int64_t(kQuantSubgroups) * 128;
                row_scale += kQuantSubgroups;
            }
        }
    }
};

// Head-major HND Q/K quantizer. Consecutive tokens of one head are contiguous,
// so one subgroup covers four tokens: lanes 0-7 handle the first token, lanes
// 8-15 the second, and so on, and the whole group reads one 1 KB span.
template <typename T>
struct Mxfp8QKQuantHND16 {
    const T* in[kMaxJobs];
    uint8_t* out[kMaxJobs];
    uint8_t* scale[kMaxJobs];
    int heads[kMaxJobs];
    int seq_len[kMaxJobs];
    int out_seq_len[kMaxJobs];
    int in_stride_s[kMaxJobs];
    int in_stride_h[kMaxJobs];
    int wg_end[kMaxJobs];
    const float* rot_signs = nullptr;
    int rows_per_sg = 24;
    int njobs = 0;
    size_t total_wgs = 0;

    static constexpr int kRowsPerStep = 4;
    static constexpr int kTokensPerStep = kRowsPerStep * kQuantSubgroups;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        auto sg = item.get_sub_group();
        size_t wg = item.get_group(0);
        if (wg >= total_wgs) return;

        size_t local = 0;
        int job = job_of(wg_end, njobs, wg, local);
        int const heads_job = heads[job];
        int const seq = seq_len[job];
        int const out_seq = out_seq_len[job];
        int const head = int(local % heads_job);
        int const token_block = int(local / heads_job);

        int const lane = int(sg.get_local_id()[0]);
        int const subgroup = int(sg.get_group_id()[0]);
        int const row = lane / 8;
        int const dchunk = lane % 8;

        int64_t t = int64_t(token_block) * int64_t(rows_per_sg) * kTokensPerStep
                  + int64_t(subgroup) * kRowsPerStep;
        if (t >= seq) return;

        int const input_stride_s = in_stride_s[job];
        const T* const in_head = in[job] + int64_t(head) * in_stride_h[job] + dchunk * 16;
        uint8_t* const out_base = out[job] + dchunk * 16;
        uint8_t* const scale_head = scale[job] + int64_t(head) * int64_t(out_seq) * 4;

        for (int iteration = 0; iteration < rows_per_sg; ++iteration) {
            int64_t const row_token = t + row;
            if (row_token < seq) {
                quantize_rot16_row<T>(
                    in_head + row_token * input_stride_s,
                    out_base + (int64_t(head) * out_seq + row_token) * 128,
                    scale_head + row_token, rot_signs, dchunk, out_seq, sg);
            }
            t += kTokensPerStep;
            if (t >= seq) break;
        }
    }
};

// V quantizer: one lane owns one channel and walks one 32-token MX block.
// V scales are [outer, block, D] with a padded-block head stride.
template <typename T>
struct Mxfp8VQuant {
    const T* in = nullptr;
    const float* mean = nullptr;
    uint8_t* out = nullptr;
    uint8_t* scale = nullptr;
    int outer = 0;
    int seq_len = 0;
    int out_seq_len = 0;
    int head_dim = 128;
    int blocks = 0;
    int block_stride = 0;
    int in_stride_s = 0;
    int in_stride_h = 0;
    int in_stride_b = 0;
    int in_heads = 0;
    int64_t nsg = 0;
    // Optional compact slot -> original head map for hybrid attention.
    const int* head_map = nullptr;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        int64_t subgroup = int64_t(item.get_global_id(0)) / kMXGroupSize;
        if (subgroup >= nsg) return;
        int lane = int(item.get_local_id(0) % kMXGroupSize);
        int block = int(subgroup % blocks);
        int64_t outer_d = subgroup / blocks;
        int dchunk = int(outer_d % (head_dim / kMXGroupSize));
        int head_outer = int(outer_d / (head_dim / kMXGroupSize));
        // Destination slot vs. source head (identity without a map).
        int const src_head = head_map != nullptr ? head_map[head_outer % in_heads]
                                                : head_outer % in_heads;
        int d = dchunk * kMXGroupSize + lane;
        int valid = seq_len - block * kMXGroupSize;
        valid = sycl::min(valid, kMXGroupSize);
        size_t in_off = size_t(head_outer / in_heads) * in_stride_b
                      + size_t(src_head) * in_stride_h
                      + size_t(block) * kMXGroupSize * in_stride_s + d;
        const T* base = in + in_off;
        float mu = mean != nullptr ? mean[size_t(head_outer) * head_dim + d] : 0.0f;
        float vals[kMXGroupSize];
        float amax = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int s = 0; s < kMXGroupSize; ++s) {
            float value = s < valid ? static_cast<float>(base[size_t(s) * in_stride_s]) - mu : 0.0f;
            vals[s] = value;
            amax = sycl::fmax(amax, sycl::fabs(value));
        }
        float target = sycl::fmax(amax / kFP8Max, 1e-30f);
        int exponent = int(sycl::ceil(sycl::log2(target)));
        float inverse = inverse_mx_scale(exponent);
        scale[size_t(head_outer) * head_dim * block_stride + size_t(block) * head_dim + d] =
            uint8_t(exponent + 127);
        uint8_t* out_base = out + size_t((head_outer * out_seq_len + block * kMXGroupSize) * head_dim + d);
        CUTLASS_PRAGMA_UNROLL
        for (int s = 0; s < kMXGroupSize; ++s) {
            if (s < valid)
                out_base[size_t(s) * head_dim] =
                    to_e4m3_clamped(sycl::clamp(vals[s] * inverse, -kFP8Max, kFP8Max));
        }
    }
};

// Tiled V quantizer. One work-group stages a 32-token x 128-channel tile in
// shared local memory: the load and store phases move 16 contiguous channels
// per thread, and the quantize phase gives every thread 16 sequence positions
// of one channel. The two halves of the tile merge their partial amax in SLM,
// and the float tile is reused as the packed-byte staging buffer.
template <typename T>
struct Mxfp8VQuantTiled {
    const T* in = nullptr;
    const float* mean = nullptr;
    uint8_t* out = nullptr;
    uint8_t* scale = nullptr;
    int seq_len = 0;
    int out_seq_len = 0;
    int blocks = 0;
    int block_stride = 0;
    int in_stride_s = 0;
    int in_stride_h = 0;
    int in_stride_b = 0;
    int in_heads = 0;

    static constexpr int kThreads = kQuantWgSize;
    static constexpr int kHeadDim = 128;
    static constexpr int kTokenTile = 32;
    static constexpr int kPosPerThread = kTokenTile / 2;
    static constexpr int kTileElems = kTokenTile * kHeadDim;
    static constexpr int kSlmFloats = kTileElems + kThreads;

    // Optional compact slot -> original head map for hybrid attention.
    const int* head_map = nullptr;

    int src_head(int head_outer) const {
        return head_map != nullptr ? head_map[head_outer] : head_outer;
    }

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        int const block = int(item.get_group(0) % blocks);
        int const head_outer = int(item.get_group(0) / blocks);
        int const s0 = block * kTokenTile;

        int const tid = int(item.get_local_id(0));
        int const token = tid / 8;
        int const d0 = (tid % 8) * 16;
        int const s = s0 + token;
        float* row = nullptr;

        auto slm_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[kSlmFloats]>(
            item.get_group());
        float* slm = *slm_ptr;

        row = slm + token * kHeadDim + d0;
        if (s < seq_len) {
            int const src_outer = src_head(head_outer);
            const T* p = in + size_t(head_outer / in_heads) * in_stride_b
                       + size_t(src_outer) * in_stride_h
                       + size_t(s) * in_stride_s + d0;
            using VecT = Vec<T, 8>;
            VecT const lo = *reinterpret_cast<const VecT*>(p);
            VecT const hi = *reinterpret_cast<const VecT*>(p + 8);
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 8; ++e) {
                row[e] = static_cast<float>(lo.v[e]);
                row[8 + e] = static_cast<float>(hi.v[e]);
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 16; ++e) row[e] = 0.0f;
        }
        sycl::group_barrier(item.get_group());

        int const d = tid & (kHeadDim - 1);
        int const half = tid / kHeadDim;
        int const sl = half * kPosPerThread;
        float const mu = mean != nullptr ? mean[size_t(head_outer) * kHeadDim + d] : 0.0f;
        float vals[kPosPerThread];
        float amax = 0.0f;
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < kPosPerThread; ++t) {
            int const st = sl + t;
            float const value = (s0 + st < seq_len) ? slm[st * kHeadDim + d] - mu : 0.0f;
            vals[t] = value;
            amax = sycl::fmax(amax, sycl::fabs(value));
        }
        slm[kTileElems + tid] = amax;
        sycl::group_barrier(item.get_group());
        amax = sycl::fmax(amax, slm[kTileElems + (tid ^ kHeadDim)]);

        float const target = sycl::fmax(amax / kFP8Max, 1e-30f);
        int const exponent = int(sycl::ceil(sycl::log2(target)));
        float const inverse = inverse_mx_scale(exponent);
        if (half == 0 && s0 < seq_len) {
            scale[size_t(head_outer) * kHeadDim * block_stride + size_t(block) * kHeadDim + d] =
                uint8_t(exponent + 127);
        }

        // The packed-byte view aliases the float tile, so every quantize-phase
        // read has to finish before the first byte store lands.
        sycl::group_barrier(item.get_group());
        uint8_t* qslm = reinterpret_cast<uint8_t*>(slm);
        CUTLASS_PRAGMA_UNROLL
        for (int t = 0; t < kPosPerThread; ++t) {
            int const st = sl + t;
            if (s0 + st < seq_len)
                qslm[st * kHeadDim + d] =
                    to_e4m3_clamped(sycl::clamp(vals[t] * inverse, -kFP8Max, kFP8Max));
        }
        sycl::group_barrier(item.get_group());

        if (s < seq_len) {
            uint8_t* q = out + (size_t(head_outer) * out_seq_len + s) * kHeadDim + d0;
            uint8_t* staged = qslm + token * kHeadDim + d0;
            using VecO = Vec<uint8_t, 16>;
            VecO vout;
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 16; ++e) vout.v[e] = staged[e];
            *reinterpret_cast<VecO*>(q) = vout;
        }
    }
};

template <typename T>
struct Mxfp8MeanPartial {
    const T* in = nullptr;
    float* out = nullptr;
    int seq_len = 0;
    int nsplit = 0;
    int chunk = 0;
    int in_stride_s = 0;
    int in_stride_h = 0;
    int in_stride_b = 0;
    int in_heads = 0;
    int head_dim = 128;
    size_t nunits = 0;
    // Optional compact slot -> original head map for hybrid attention.
    const int* head_map = nullptr;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        size_t unit = size_t(item.get_group(0)) * kQuantSubgroups + item.get_local_id(0) / 32;
        if (unit >= nunits) return;
        auto sg = item.get_sub_group();
        int lane = int(item.get_local_id(0) % 32);
        int row = int(unit / nsplit);
        int split = int(unit % nsplit);
        int begin = split * chunk;
        int end = sycl::min(begin + chunk, seq_len);
        float* out_row = out + unit * head_dim;
        // Destination row is the compact slot; the source head may be remapped.
        int const src_row = head_map != nullptr ? head_map[row % in_heads] : row % in_heads;
        size_t row_base = size_t(row / in_heads) * in_stride_b + size_t(src_row) * in_stride_h;
        int d0 = (lane & 15) * 8;
        int token_half = lane >> 4;
        using VecT = Vec<T, 8>;
        float accum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int t = begin + token_half;
        for (; t + 1 < end; t += 2) {
            VecT vin = *reinterpret_cast<const VecT*>(in + row_base + size_t(t) * in_stride_s + d0);
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 8; ++e) accum[e] += static_cast<float>(vin.v[e]);
        }
        if (t < end) {
            VecT vin = *reinterpret_cast<const VecT*>(in + row_base + size_t(t) * in_stride_s + d0);
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 8; ++e) accum[e] += static_cast<float>(vin.v[e]);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int e = 0; e < 8; ++e) accum[e] += sycl::permute_group_by_xor(sg, accum[e], 16u);
        if (lane < 16) {
            CUTLASS_PRAGMA_UNROLL
            for (int e = 0; e < 8; ++e) out_row[d0 + e] = accum[e];
        }
    }
};

struct Mxfp8MeanReduce {
    const float* partial = nullptr;
    float* mean = nullptr;
    int nsplit = 0;
    float inv_seq_len = 0.0f;
    int total = 0;
    int head_dim = 128;

    [[intel::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<1> item) const {
        auto sg = item.get_sub_group();
        size_t g = item.get_global_id(0);
        int slice = int(g % kRedSlices);
        size_t index = g / kRedSlices;
        bool valid = index < size_t(total);
        if (!valid) index = 0;
        size_t row = index / head_dim;
        size_t d = index % head_dim;
        size_t offset = row * size_t(nsplit) * head_dim + d + size_t(slice) * head_dim;
        float sum = 0.0f;
        const float* p = partial + offset;
        size_t stride = size_t(head_dim) * kRedSlices;
        for (int split = slice; split < nsplit; split += kRedSlices, p += stride) sum += *p;
        CUTLASS_PRAGMA_UNROLL
        for (uint32_t mask = 1; mask < uint32_t(kRedSlices); mask <<= 1)
            sum += sycl::permute_group_by_xor(sg, sum, mask);
        if (valid && slice == 0) mean[index] = sum * inv_seq_len;
    }
};

struct Mxfp8Prep {
    at::Tensor q_data;
    at::Tensor k_data;
    at::Tensor v_data;
    at::Tensor q_scale;
    at::Tensor k_scale;
    at::Tensor v_scale;
    at::Tensor v_mean;
    int padded_sequence = 0;
};

// Copies the compact NHD staging output of the mapped fallback back into the
// caller's own [B,S,H,D] (NHD) or [B,H,S,D] (HND) tensor, one head at a time.
// Every head is an independent self-attention problem, so this is exact.
struct Mxfp8ScatterHeadsTag {};

struct Mxfp8ScatterHeads {
    const cutlass::bfloat16_t* src = nullptr;  // [selected, S, 128] compact NHD
    cutlass::bfloat16_t* dst = nullptr;        // caller layout
    const int* map = nullptr;
    int selected = 0;
    int sequence = 0;
    int heads = 0;
    bool dst_nhd = false;

    void operator()(sycl::id<3> id) const {
        int const slot = int(id[0]);
        int const s = int(id[1]);
        int const h = map[slot];
        size_t const row = dst_nhd
            ? (size_t(s) * size_t(heads) + size_t(h)) * 128
            : (size_t(h) * size_t(sequence) + size_t(s)) * 128;
        size_t const src_row = (size_t(slot) * size_t(sequence) + size_t(s)) * 128;
        // One head row is 128 BF16 = 256 B: sixteen 16 B vector copies.
        auto const* in = reinterpret_cast<const Vec<uint16_t, 8>*>(src + src_row);
        auto* out = reinterpret_cast<Vec<uint16_t, 8>*>(dst + row);
        CUTE_UNROLL
        for (int e = 0; e < 16; ++e) {
            out[e] = in[e];
        }
    }
};

bool validate_input(const at::Tensor& tensor) {
    if (!tensor.defined() || !tensor.device().is_xpu() || tensor.scalar_type() != at::kBFloat16 ||
        tensor.dim() != 4 || tensor.stride(3) != 1) return false;
    if (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 != 0) return false;
    for (int dim = 0; dim < 3; ++dim) {
        if (tensor.size(dim) > 1 && (tensor.stride(dim) * 2) % 8 != 0) return false;
    }
    int64_t span = 1;
    for (int dim = 0; dim < 4; ++dim) span += (tensor.size(dim) - 1) * tensor.stride(dim);
    return span <= std::numeric_limits<int>::max();
}

struct SourceStrides {
    int s;
    int h;
    int b;
};

SourceStrides source_strides(const at::Tensor& tensor, bool nhd) {
    return SourceStrides{
        int(nhd ? tensor.stride(1) : tensor.stride(2)),
        int(nhd ? tensor.stride(2) : tensor.stride(1)),
        int(tensor.stride(0)),
    };
}

std::pair<int, int> heads_sequence(const at::Tensor& tensor, bool nhd) {
    return nhd ? std::pair<int, int>{int(tensor.size(2)), int(tensor.size(1))}
               : std::pair<int, int>{int(tensor.size(1)), int(tensor.size(2))};
}

void compute_v_mean(sycl::queue& queue, const at::Tensor& v, bool nhd, int heads,
                    int valid_kv_len, at::Tensor& mean, const int* head_map = nullptr) {
    auto strides = source_strides(v, nhd);
    int max_split = valid_kv_len / 32 > 0 ? valid_kv_len / 32 : 1;
    int nsplit = 1024 / std::max(heads, 1);
    nsplit = std::clamp(nsplit, 1, max_split);
    int chunk = (valid_kv_len + nsplit - 1) / nsplit;
    nsplit = (valid_kv_len + chunk - 1) / chunk;
    auto partial = at::empty({int64_t(heads) * nsplit * 128}, mean.options());
    Mxfp8MeanPartial<sycl::ext::oneapi::bfloat16> partial_kernel{};
    partial_kernel.in = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(v.data_ptr());
    partial_kernel.out = partial.data_ptr<float>();
    partial_kernel.seq_len = valid_kv_len;
    partial_kernel.nsplit = nsplit;
    partial_kernel.chunk = chunk;
    partial_kernel.in_stride_s = strides.s;
    partial_kernel.in_stride_h = strides.h;
    partial_kernel.in_stride_b = strides.b;
    partial_kernel.in_heads = heads;
    partial_kernel.head_dim = 128;
    partial_kernel.head_map = head_map;
    partial_kernel.nunits = size_t(heads) * nsplit;
    size_t groups = (partial_kernel.nunits + kQuantSubgroups - 1) / kQuantSubgroups;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Mxfp8MeanPartial<sycl::ext::oneapi::bfloat16>>(
            sycl::nd_range<1>(groups * kQuantWgSize, kQuantWgSize), partial_kernel);
    });
    Mxfp8MeanReduce reduce_kernel{};
    reduce_kernel.partial = partial.data_ptr<float>();
    reduce_kernel.mean = mean.data_ptr<float>();
    reduce_kernel.nsplit = nsplit;
    reduce_kernel.inv_seq_len = 1.0f / float(valid_kv_len);
    reduce_kernel.total = heads * 128;
    size_t items = size_t(reduce_kernel.total) * kRedSlices;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Mxfp8MeanReduce>(
            sycl::nd_range<1>(((items + kQuantWgSize - 1) / kQuantWgSize) * kQuantWgSize, kQuantWgSize),
            reduce_kernel);
    });
}

void quantize_qk_pair(sycl::queue& queue, const at::Tensor& q, const at::Tensor& k,
                      bool nhd, int heads, int sequence, int valid_len,
                      int padded_sequence, uint8_t* q_out, uint8_t* q_scale,
                      uint8_t* k_out, uint8_t* k_scale, const float* rot_signs,
                      bool use_fast_qk, const int* head_map = nullptr) {
    int const njobs = valid_len > 0 ? 2 : 1;
    auto q_strides = source_strides(q, nhd);
    auto k_strides = source_strides(k, nhd);
    using Element = sycl::ext::oneapi::bfloat16;

    // A hybrid slot map breaks the "four contiguous heads per lane group"
    // premise of both 16-wide fast paths, so mapped calls always take the
    // generic per-head quantizer.
    if (head_map != nullptr) {
        use_fast_qk = false;
    }

    if (use_fast_qk && nhd && heads % 4 == 0 && rot_signs != nullptr) {
        constexpr int kTokensPerSubgroup = 24;
        auto workgroups = [&](int tokens) {
            int64_t const token_step = int64_t(kQuantSubgroups) * kTokensPerSubgroup;
            int64_t const blocks = (int64_t(tokens) + token_step - 1) / token_step;
            return int(blocks * (heads / 4));
        };

        Mxfp8QKQuantNHD16<Element> kernel{};
        kernel.njobs = njobs;
        kernel.toks_per_sg = kTokensPerSubgroup;
        kernel.rot_signs = rot_signs;

        kernel.in[0] = reinterpret_cast<const Element*>(q.data_ptr());
        kernel.out[0] = q_out;
        kernel.scale[0] = q_scale;
        kernel.heads[0] = heads;
        kernel.seq_len[0] = sequence;
        kernel.out_seq_len[0] = padded_sequence;
        kernel.in_stride_s[0] = q_strides.s;
        kernel.in_stride_h[0] = q_strides.h;
        kernel.wg_end[0] = workgroups(sequence);
        kernel.total_wgs = size_t(kernel.wg_end[0]);
        if (njobs == 2) {
            kernel.in[1] = reinterpret_cast<const Element*>(k.data_ptr());
            kernel.out[1] = k_out;
            kernel.scale[1] = k_scale;
            kernel.heads[1] = heads;
            kernel.seq_len[1] = valid_len;
            kernel.out_seq_len[1] = padded_sequence;
            kernel.in_stride_s[1] = k_strides.s;
            kernel.in_stride_h[1] = k_strides.h;
            kernel.wg_end[1] = kernel.wg_end[0] + workgroups(valid_len);
            kernel.total_wgs = size_t(kernel.wg_end[1]);
        }
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<Mxfp8QKQuantNHD16<Element>>(
                sycl::nd_range<1>(kernel.total_wgs * kQuantWgSize, kQuantWgSize), kernel);
        });
        return;
    }

    if (use_fast_qk && !nhd && rot_signs != nullptr) {
        constexpr int kRowsPerSubgroup = 24;
        auto workgroups = [&](int tokens) {
            int64_t const token_step = int64_t(Mxfp8QKQuantHND16<Element>::kTokensPerStep)
                                     * kRowsPerSubgroup;
            int64_t const blocks = (int64_t(tokens) + token_step - 1) / token_step;
            return int(blocks * heads);
        };

        Mxfp8QKQuantHND16<Element> kernel{};
        kernel.njobs = njobs;
        kernel.rows_per_sg = kRowsPerSubgroup;
        kernel.rot_signs = rot_signs;

        kernel.in[0] = reinterpret_cast<const Element*>(q.data_ptr());
        kernel.out[0] = q_out;
        kernel.scale[0] = q_scale;
        kernel.heads[0] = heads;
        kernel.seq_len[0] = sequence;
        kernel.out_seq_len[0] = padded_sequence;
        kernel.in_stride_s[0] = q_strides.s;
        kernel.in_stride_h[0] = q_strides.h;
        kernel.wg_end[0] = workgroups(sequence);
        kernel.total_wgs = size_t(kernel.wg_end[0]);
        if (njobs == 2) {
            kernel.in[1] = reinterpret_cast<const Element*>(k.data_ptr());
            kernel.out[1] = k_out;
            kernel.scale[1] = k_scale;
            kernel.heads[1] = heads;
            kernel.seq_len[1] = valid_len;
            kernel.out_seq_len[1] = padded_sequence;
            kernel.in_stride_s[1] = k_strides.s;
            kernel.in_stride_h[1] = k_strides.h;
            kernel.wg_end[1] = kernel.wg_end[0] + workgroups(valid_len);
            kernel.total_wgs = size_t(kernel.wg_end[1]);
        }
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<Mxfp8QKQuantHND16<Element>>(
                sycl::nd_range<1>(kernel.total_wgs * kQuantWgSize, kQuantWgSize), kernel);
        });
        return;
    }

    auto fill = [&](auto& kernel) {
        kernel.njobs = njobs;
        kernel.head_map = head_map;
        kernel.in[0] = reinterpret_cast<const Element*>(q.data_ptr());
        kernel.out[0] = q_out;
        kernel.scale[0] = q_scale;
        kernel.seq_len[0] = sequence;
        kernel.out_seq_len[0] = padded_sequence;
        kernel.in_stride_s[0] = q_strides.s;
        kernel.in_stride_h[0] = q_strides.h;
        kernel.in_stride_b[0] = q_strides.b;
        kernel.in_heads[0] = heads;
        kernel.row_end[0] = heads * sequence;
        kernel.nrows = size_t(heads) * sequence;
        kernel.rot_signs = rot_signs;
        if (njobs == 2) {
            kernel.in[1] = reinterpret_cast<const Element*>(k.data_ptr());
            kernel.out[1] = k_out;
            kernel.scale[1] = k_scale;
            kernel.seq_len[1] = valid_len;
            kernel.out_seq_len[1] = padded_sequence;
            kernel.in_stride_s[1] = k_strides.s;
            kernel.in_stride_h[1] = k_strides.h;
            kernel.in_stride_b[1] = k_strides.b;
            kernel.in_heads[1] = heads;
            kernel.row_end[1] = heads * (sequence + valid_len);
            kernel.nrows = size_t(heads) * (sequence + valid_len);
        }
    };

    if (rot_signs != nullptr) {
        Mxfp8QKQuant<Element, true> kernel{};
        fill(kernel);
        size_t groups = (kernel.nrows + kQuantSubgroups - 1) / kQuantSubgroups;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<Mxfp8QKQuant<Element, true>>(
                sycl::nd_range<1>(groups * kQuantWgSize, kQuantWgSize), kernel);
        });
    } else {
        Mxfp8QKQuant<Element, false> kernel{};
        fill(kernel);
        size_t groups = (kernel.nrows + kQuantSubgroups - 1) / kQuantSubgroups;
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<Mxfp8QKQuant<Element, false>>(
                sycl::nd_range<1>(groups * kQuantWgSize, kQuantWgSize), kernel);
        });
    }
}

void quantize_v(sycl::queue& queue, const at::Tensor& tensor, bool nhd, int heads, int valid_len,
                int padded_sequence, uint8_t* out, uint8_t* scale, const float* mean,
                const int* head_map = nullptr) {
    if (valid_len <= 0) return;
    auto strides = source_strides(tensor, nhd);
    int blocks = (valid_len + kMXGroupSize - 1) / kMXGroupSize;
    int block_stride = padded_sequence / kMXGroupSize;
    using Element = sycl::ext::oneapi::bfloat16;
    if (v_tiled_enabled()) {
        Mxfp8VQuantTiled<Element> kernel{};
        kernel.in = reinterpret_cast<const Element*>(tensor.data_ptr());
        kernel.head_map = head_map;
        kernel.mean = mean;
        kernel.out = out;
        kernel.scale = scale;
        kernel.seq_len = valid_len;
        kernel.out_seq_len = padded_sequence;
        kernel.blocks = blocks;
        kernel.block_stride = block_stride;
        kernel.in_stride_s = strides.s;
        kernel.in_stride_h = strides.h;
        kernel.in_stride_b = strides.b;
        kernel.in_heads = heads;
        size_t const groups = size_t(heads) * size_t(blocks);
        queue.submit([&](sycl::handler& cgh) {
            cgh.parallel_for<Mxfp8VQuantTiled<Element>>(
                sycl::nd_range<1>(groups * kQuantWgSize, kQuantWgSize), kernel);
        });
        return;
    }
    Mxfp8VQuant<Element> kernel{};
    kernel.in = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(tensor.data_ptr());
    kernel.head_map = head_map;
    kernel.mean = mean;
    kernel.out = out;
    kernel.scale = scale;
    kernel.outer = heads;
    kernel.seq_len = valid_len;
    kernel.out_seq_len = padded_sequence;
    kernel.head_dim = 128;
    kernel.blocks = blocks;
    kernel.block_stride = block_stride;
    kernel.in_stride_s = strides.s;
    kernel.in_stride_h = strides.h;
    kernel.in_stride_b = strides.b;
    kernel.in_heads = heads;
    kernel.nsg = int64_t(heads) * (128 / kMXGroupSize) * blocks;
    size_t work = ((kernel.nsg * kMXGroupSize + kQuantWgSize - 1) / kQuantWgSize) * kQuantWgSize;
    queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<Mxfp8VQuant<Element>>(
            sycl::nd_range<1>(work, kQuantWgSize), kernel);
    });
}

Mxfp8Prep quantize_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                        bool nhd, int64_t valid_kv_len, bool smooth_v,
                        const at::Tensor& rot_signs_tensor, const at::Tensor& rot_mask_tensor,
                        const std::vector<at::Tensor>& kv_outputs = {},
                        const int* head_map = nullptr,
                        int64_t staging_heads = -1) {
    TORCH_CHECK(validate_input(q) && validate_input(k) && validate_input(v),
                "MXFP8 requires aligned rank-4 BF16 XPU inputs");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "MXFP8 requires Q/K/V on the same XPU device");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "MXFP8 requires identical Q/K/V shapes");
    auto q_shape = heads_sequence(q, nhd);
    auto k_shape = heads_sequence(k, nhd);
    auto v_shape = heads_sequence(v, nhd);
    TORCH_CHECK(q_shape == k_shape && k_shape == v_shape,
                "MXFP8 requires identical Q/K/V head and sequence dimensions");
    int heads = q_shape.first;
    int sequence = q_shape.second;
    TORCH_CHECK(q.size(0) == 1 && heads > 0 && sequence > 0 && q.size(3) == 128,
                "MXFP8 requires B=1, H>0, S>0, D=128");
    // `staging_heads` is the number of COMPACT slots to pack. It is the caller's
    // full head count for an ordinary call, and the size of the head map for a
    // mapped (hybrid) call, where each slot reads its source head through the
    // map. Every allocation below follows the staging count, so a mapped call
    // never reserves room for heads it will not write.
    if (staging_heads > 0) {
        TORCH_CHECK(staging_heads <= heads,
                    "MXFP8 staging head count cannot exceed the input head count");
        heads = int(staging_heads);
    }
    TORCH_CHECK(valid_kv_len >= 0 && valid_kv_len <= sequence,
                "valid_kv_len must be in [0, sequence]");
    int padded_sequence = (sequence + 63) / 64 * 64;
    int64_t elements = int64_t(heads) * padded_sequence * 128;
    int64_t scale_qk = int64_t(heads) * padded_sequence * 4;
    int64_t scale_v = int64_t(heads) * (padded_sequence / kMXGroupSize) * 128;
    auto byte_options = q.options().dtype(at::kByte);
    auto float_options = q.options().dtype(at::kFloat);
    auto& queue = at::xpu::getCurrentXPUStream(q.get_device()).queue();
    Mxfp8Prep prep;
    prep.padded_sequence = padded_sequence;
    prep.q_data = at::empty({elements}, byte_options);
    prep.q_scale = at::empty({scale_qk}, byte_options);
    if (kv_outputs.empty()) {
        prep.k_data = at::empty({elements}, byte_options);
        prep.v_data = at::empty({elements}, byte_options);
        prep.k_scale = at::empty({scale_qk}, byte_options);
        prep.v_scale = at::empty({scale_v}, byte_options);
    } else {
        TORCH_CHECK(kv_outputs.size() == 5, "MXFP8 direct preparation expects five K/V outputs");
        int64_t sizes[] = {elements, elements, scale_qk, scale_v, int64_t(heads) * 128};
        at::ScalarType types[] = {at::kByte, at::kByte, at::kByte, at::kByte, at::kFloat};
        char const* names[] = {"key", "value", "key_scale", "value_scale", "value_mean"};
        for (size_t index = 0; index < kv_outputs.size(); ++index) {
            auto const& output = kv_outputs[index];
            TORCH_CHECK(output.is_xpu() && output.device() == q.device() &&
                            output.scalar_type() == types[index] && output.is_contiguous() &&
                            output.numel() == sizes[index],
                        "invalid MXFP8 ", names[index], " output");
        }
        prep.k_data = kv_outputs[0];
        prep.v_data = kv_outputs[1];
        prep.k_scale = kv_outputs[2];
        prep.v_scale = kv_outputs[3];
        prep.v_mean = kv_outputs[4];
    }
    if (!prep.v_mean.defined()) prep.v_mean = at::empty({1, heads, 128}, float_options);
    // Only the unpadded tail holds stale data: quantization writes every valid
    // row, so a whole-buffer memset would touch 1.5 GB per call at S=75600.
    int const tail_start = std::min(int(valid_kv_len), padded_sequence);
    int const tail_rows = padded_sequence - tail_start;
    if (tail_rows > 0) {
        prep.k_data.view({heads, padded_sequence, 128})
            .narrow(1, tail_start, tail_rows).zero_();
        prep.v_data.view({heads, padded_sequence, 128})
            .narrow(1, tail_start, tail_rows).zero_();
        prep.k_scale.view({heads, 4, padded_sequence})
            .narrow(2, tail_start, tail_rows).fill_(127);
        int const blocks = padded_sequence / kMXGroupSize;
        int const valid_blocks = std::min((tail_start + kMXGroupSize - 1) / kMXGroupSize, blocks);
        if (blocks > valid_blocks) {
            prep.v_scale.view({heads, blocks, 128})
                .narrow(1, valid_blocks, blocks - valid_blocks).fill_(127);
        }
    }
    bool const mean_written = smooth_v && valid_kv_len > 0;
    if (!mean_written) prep.v_mean.zero_();
    if (smooth_v && valid_kv_len > 0) compute_v_mean(queue, v, nhd, heads, int(valid_kv_len), prep.v_mean,
                                                    head_map);
    const float* rot_signs = nullptr;
    if (rot_signs_tensor.defined() && rot_signs_tensor.numel() > 0) {
        TORCH_CHECK(rot_signs_tensor.scalar_type() == at::kFloat && rot_signs_tensor.numel() == 128,
                    "qk_rotation signs must be float32[128]");
        rot_signs = rot_signs_tensor.data_ptr<float>();
    }
    (void)rot_mask_tensor;
    quantize_qk_pair(queue, q, k, nhd, heads, sequence, int(valid_kv_len), padded_sequence,
                     prep.q_data.data_ptr<uint8_t>(), prep.q_scale.data_ptr<uint8_t>(),
                     prep.k_data.data_ptr<uint8_t>(), prep.k_scale.data_ptr<uint8_t>(),
                     rot_signs, qk_nhd16_enabled(), head_map);
    quantize_v(queue, v, nhd, heads, int(valid_kv_len), padded_sequence,
               prep.v_data.data_ptr<uint8_t>(), prep.v_scale.data_ptr<uint8_t>(),
               smooth_v ? prep.v_mean.data_ptr<float>() : nullptr, head_map);
    return prep;
}

template <bool Accumulate>
struct Mxfp8Config {
    using ElementMX = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using ElementQ = typename ElementMX::DataType;
    using ElementScale = typename ElementMX::ScaleFactorType;
    using ElementO = cutlass::bfloat16_t;
    using ShapeQK = Shape<_512, _64, _128>;
    using ShapePV = Shape<_512, _64, _64>;
    using ShapeOut = Shape<_512, _128>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
    static constexpr int SGTileQ = get<0>(shape_div(ShapeQK{}, shape(SubgroupLayoutQK{})))();
    using MMAOperation = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
    using SubgroupLayoutPV = decltype(cutlass::mha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
    using StrideQ = cute::Stride<int, cute::Int<1>, int, int>;
    using StrideK = cute::Stride<int, cute::Int<1>, int, int>;
    using StrideV = cute::Stride<cute::Int<1>, int, int, int>;
    using StrideO = cute::Stride<int, cute::Int<1>, int, int>;
    using StrideScaleQK = cute::Stride<cute::Int<1>, int, int, int>;
    using StrideScaleV = cute::Stride<cute::Int<1>, int, int, int>;

    template <typename Stride>
    static auto dummy_tensor(Stride stride) {
        ElementQ value{};
        return make_tensor(make_gmem_ptr(&value), make_layout(repeat<rank_v<Stride>>(1), stride));
    }
    template <typename Element, typename Stride>
    static auto dummy_tensor_typed(Stride stride) {
        Element value{};
        return make_tensor(make_gmem_ptr(&value), make_layout(repeat<rank_v<Stride>>(1), stride));
    }

    using TensorQ = decltype(dummy_tensor(StrideQ{}));
    using TensorK = decltype(dummy_tensor(StrideK{}));
    using TensorV = decltype(dummy_tensor_typed<ElementQ>(StrideV{}));
    using TensorO = decltype(dummy_tensor_typed<ElementO>(StrideO{}));
    using TensorScaleQ = decltype(dummy_tensor_typed<ElementScale>(StrideScaleQK{}));
    using TensorScaleK = TensorScaleQ;
    using TensorScaleV = decltype(dummy_tensor_typed<ElementScale>(StrideScaleV{}));
    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;
    static constexpr int VTiles = get<1>(ShapeOut{}) / get<1>(ShapePV{});
    using CollectiveMainloop = SageMXFwdMainloop<
        cutlass::mha::XeDefault<2>, false, true, false, false, false,
        TiledMMAQK, TiledMMAPV, VTiles,
        TensorQ, TensorK, TensorV, TensorScaleQ, TensorScaleK, TensorScaleV,
        TensorK, TensorV>;
    // Always use the ring epilogue: its first-round specialization skips the
    // old-O load, and the store-only epilogue is several ms slower on CRI at
    // S=75600. Merge rounds keep their own specialization so the extra branch
    // does not leak into the ring steady state.
    using CollectiveEpilogue = FMHAFwdEpilogue<
        CollectiveMainloop, ShapeOut, TensorO, void, void,
        XeStoreCachePolicy::kDefault, true, !Accumulate>;
    using FMHAKernel = XeSageMXFwdKernel<
        cutlass::mha::kernel::FMHAProblemShape<false>, CollectiveMainloop, CollectiveEpilogue,
        cutlass::mha::kernel::XeFHMAIndividualTileScheduler<>>;

    static void run(const Mxfp8Prep& prep, at::Tensor& out, bool nhd, int heads, int sequence,
                    int valid_kv_len, bool smooth_v, float* lse, sycl::queue& queue,
                    const int* head_map = nullptr, int output_heads = -1) {
        int const o_heads = output_heads > 0 ? output_heads : heads;
        int padded_sequence = prep.padded_sequence;
        int padded_groups = padded_sequence / kMXGroupSize;
        typename FMHAKernel::ProblemShape shape{};
        shape.batch = 1;
        shape.num_heads_q = heads;
        shape.num_heads_kv = heads;
        shape.seq_len_qo = sequence;
        shape.seq_len_kv = valid_kv_len;
        shape.seq_len_kv_cache = 0;
        shape.head_size_qk = 128;
        shape.head_size_vo = 128;
        StrideQ dQ{128, cute::Int<1>{}, padded_sequence * 128, heads * padded_sequence * 128};
        StrideK dK{dQ};
        StrideV dV{Int<1>{}, 128, padded_sequence * 128, heads * padded_sequence * 128};
        StrideO dO = nhd
            ? StrideO{o_heads * 128, cute::Int<1>{}, 128, sequence * o_heads * 128}
            : StrideO{128, cute::Int<1>{}, sequence * 128, o_heads * sequence * 128};
        StrideScaleQK dScaleQ{cute::Int<1>{}, padded_sequence, padded_sequence * 4, heads * padded_sequence * 4};
        StrideScaleQK dScaleK{dScaleQ};
        StrideScaleV dScaleV{cute::Int<1>{}, 128, padded_groups * 128, heads * padded_groups * 128};

        typename CollectiveMainloop::Arguments mainloop_args{
            float(128.0f == 0.0f ? 0.0f : std::sqrt(1.0f / 128.0f)),
            nullptr, 0, nullptr,
            nullptr};
        typename CollectiveEpilogue::Arguments epilogue_args{};
        epilogue_args.lse_ptr = lse;
        epilogue_args.seq_len_qo = sequence;
        epilogue_args.num_heads_q = o_heads;
        epilogue_args.v_mean = smooth_v ? prep.v_mean.data_ptr<float>() : nullptr;
        epilogue_args.head_map = head_map;
        typename FMHAKernel::Arguments arguments{
            {.shape = shape,
             .Q = reinterpret_cast<const ElementQ*>(prep.q_data.data_ptr<uint8_t>()), .dQ = dQ,
             .K = reinterpret_cast<const ElementQ*>(prep.k_data.data_ptr<uint8_t>()), .dK = dK,
             .V = reinterpret_cast<const ElementQ*>(prep.v_data.data_ptr<uint8_t>()), .dV = dV,
             .O = reinterpret_cast<ElementO*>(out.data_ptr()), .dO = dO,
             .scaleQ = reinterpret_cast<const ElementScale*>(prep.q_scale.data_ptr<uint8_t>()), .dScaleQ = dScaleQ,
             .scaleK = reinterpret_cast<const ElementScale*>(prep.k_scale.data_ptr<uint8_t>()), .dScaleK = dScaleK,
             .scaleV = reinterpret_cast<const ElementScale*>(prep.v_scale.data_ptr<uint8_t>()), .dScaleV = dScaleV,
             .group_size = kMXGroupSize},
            mainloop_args,
            epilogue_args,
            cutlass::KernelHardwareInfo{}};
        arguments.hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(arguments.hw_info.device_id);
        TORCH_CHECK(FMHAKernel::can_implement(arguments), "MXFP8 FMHA configuration is unsupported");
        auto params = FMHAKernel::to_underlying_arguments(arguments, nullptr);
        sycl_mxfp8::launch_fmha<FMHAKernel>(queue, params);
    }
};

void launch_attention(const Mxfp8Prep& prep, at::Tensor& out, bool nhd, int heads, int sequence,
                      int valid_kv_len, bool smooth_v, bool merge, float* lse, sycl::queue& queue,
                      const int* head_map = nullptr, int output_heads = -1) {
    if (merge) {
        Mxfp8Config<true>::run(prep, out, nhd, heads, sequence, valid_kv_len, smooth_v, lse, queue,
                               head_map, output_heads);
    } else {
        Mxfp8Config<false>::run(prep, out, nhd, heads, sequence, valid_kv_len, smooth_v, lse, queue,
                                head_map, output_heads);
    }
}

void check_prepared_lse(const at::Tensor& lse, const at::Tensor& out, int heads, int sequence, bool merge) {
    TORCH_CHECK(lse.is_xpu() && lse.device() == out.device() && lse.scalar_type() == at::kFloat &&
                    lse.is_contiguous() &&
                    (lse.numel() == 0 ||
                     (lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == heads && lse.size(2) == sequence) ||
                     (lse.dim() == 3 && lse.size(0) == 1 && lse.size(1) == sequence && lse.size(2) == heads)),
                "MXFP8 LSE must be empty or float32 [1,H,S] on the output device");
    TORCH_CHECK(!merge || lse.numel() != 0, "MXFP8 merging requires the running LSE accumulator");
}

}  // namespace

void set_mxfp8_qk_fast_path(bool enabled) {
    qk_nhd16_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void set_mxfp8_v_fast_path(bool enabled) {
    v_tiled_override().store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void attn_mxfp8_fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                    at::Tensor& output, bool nhd, const at::Tensor& lse, bool smooth_v,
                    const at::Tensor& rot_signs, const at::Tensor& rot_mask) {
    auto& queue = at::xpu::getCurrentXPUStream(q.get_device()).queue();
    auto shape = heads_sequence(q, nhd);
    Mxfp8Prep prep = quantize_impl(q, k, v, nhd, shape.second, smooth_v, rot_signs, rot_mask);
    check_prepared_lse(lse, output, shape.first, shape.second, false);
    launch_attention(prep, output, nhd, shape.first, shape.second, shape.second, smooth_v, false,
                     lse.numel() ? lse.data_ptr<float>() : nullptr, queue);
}

std::vector<at::Tensor> quantize_mxfp8(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                       bool nhd, int64_t valid_kv_len, bool smooth_v,
                                       const at::Tensor& rot_signs, const at::Tensor& rot_mask,
                                       const std::vector<at::Tensor>& kv_outputs) {
    Mxfp8Prep prep = quantize_impl(q, k, v, nhd, valid_kv_len, smooth_v, rot_signs, rot_mask, kv_outputs);
    return {prep.q_data, prep.k_data, prep.v_data, prep.q_scale, prep.k_scale,
            prep.v_scale, prep.v_mean};
}

// Hybrid attention fallback: SageAttention V2 MXFP8 over an arbitrary, possibly
// non-contiguous subset of the caller's heads.
//
// The selected heads are quantized into COMPACT staging (slot i <-> original
// head head_map[i]) and the FMHA runs on `selected_heads` heads while its
// epilogue redirects O and LSE reads/writes through `head_map` directly into
// the caller's full-head tensors.
void attn_mxfp8_fwd_mapped(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           at::Tensor& output, bool nhd, const at::Tensor& lse, bool smooth_v,
                           const at::Tensor& rot_signs, const at::Tensor& rot_mask,
                           const at::Tensor& head_map, bool merge, int64_t valid_kv_len) {
    TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && output.is_xpu(),
                "MXFP8 mapped fallback requires XPU tensors");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes() && q.sizes() == output.sizes(),
                "MXFP8 mapped fallback requires identical Q/K/V/O shapes");
    TORCH_CHECK(k.is_contiguous() && v.is_contiguous() && output.is_contiguous(),
                "MXFP8 mapped fallback requires contiguous K/V/O");
    TORCH_CHECK(head_map.defined() && head_map.is_xpu() && head_map.scalar_type() == at::kInt &&
                    head_map.is_contiguous() && head_map.dim() == 1,
                "MXFP8 mapped fallback requires a contiguous int32 head map");
    auto shape = heads_sequence(q, nhd);
    int const heads = shape.first;
    int const sequence = shape.second;
    TORCH_CHECK(sequence == heads_sequence(k, nhd).second,
                "MXFP8 mapped fallback supports self-attention only (Sq == Skv)");
    int64_t const selected = head_map.numel();
    TORCH_CHECK(selected <= heads, "MXFP8 mapped fallback head map exceeds the head count");
    if (selected == 0) return;
    int const kv_len = valid_kv_len < 0 ? sequence : int(valid_kv_len);
    TORCH_CHECK(kv_len > 0 && kv_len <= sequence,
                "MXFP8 mapped fallback valid_kv_len must be in [1, sequence]");
    auto& queue = at::xpu::getCurrentXPUStream(q.get_device()).queue();
    Mxfp8Prep prep = quantize_impl(q, k, v, nhd, kv_len, smooth_v, rot_signs, rot_mask, {},
                                   head_map.data_ptr<int>(), selected);
    check_prepared_lse(lse, output, heads, sequence, merge);
    launch_attention(prep, output, nhd, int(selected), sequence, kv_len, smooth_v,
                     merge, lse.numel() ? lse.data_ptr<float>() : nullptr, queue,
                     head_map.data_ptr<int>(), heads);
}

// Backward-compatible wrapper; new callers should pass `kv_outputs` to quantize_mxfp8.
std::vector<at::Tensor> quantize_mxfp8_into(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                            const std::vector<at::Tensor>& kv_outputs, bool nhd,
                                            int64_t valid_kv_len, bool smooth_v,
                                            const at::Tensor& rot_signs, const at::Tensor& rot_mask) {
    return quantize_mxfp8(q, k, v, nhd, valid_kv_len, smooth_v, rot_signs, rot_mask, kv_outputs);
}

void attn_mxfp8_from_prepared(const std::vector<at::Tensor>& tensors, at::Tensor& output, bool nhd,
                              int64_t heads, int64_t sequence, const at::Tensor& lse, bool merge,
                              int64_t valid_kv_len, bool smooth_v) {
    TORCH_CHECK(tensors.size() == 7, "MXFP8 prepared attention expects seven tensors");
    TORCH_CHECK(heads > 0 && sequence > 0 && valid_kv_len > 0 && valid_kv_len <= sequence,
                "MXFP8 prepared attention requires 0 < valid_kv_len <= sequence");
    int padded_sequence = int((sequence + 63) / 64 * 64);
    int64_t elements = heads * padded_sequence * 128;
    int64_t scale_qk = heads * padded_sequence * 4;
    int64_t scale_v = heads * (padded_sequence / kMXGroupSize) * 128;
    int64_t sizes[] = {elements, elements, elements, scale_qk, scale_qk, scale_v, heads * 128};
    TORCH_CHECK(output.defined() && output.is_xpu() && output.scalar_type() == at::kBFloat16 &&
                    output.is_contiguous() && output.dim() == 4 && output.size(0) == 1 &&
                    output.size(3) == 128 &&
                    (nhd ? (output.size(1) == sequence && output.size(2) == heads)
                         : (output.size(1) == heads && output.size(2) == sequence)),
                "MXFP8 output must be contiguous BF16 [1,S,H,128] for NHD or [1,H,S,128] for HND");
    for (int index = 0; index < 6; ++index) {
        auto const& tensor = tensors[index];
        TORCH_CHECK(tensor.defined() && tensor.is_xpu() && tensor.device() == output.device() &&
                        tensor.scalar_type() == at::kByte && tensor.is_contiguous() &&
                        tensor.numel() == sizes[index],
                    "MXFP8 prepared payload ", index, " must be contiguous uint8 on the output device");
    }
    auto const& value_mean = tensors[6];
    TORCH_CHECK(value_mean.defined() && value_mean.is_xpu() && value_mean.device() == output.device() &&
                    value_mean.scalar_type() == at::kFloat && value_mean.is_contiguous() &&
                    value_mean.dim() == 3 && value_mean.size(0) == 1 &&
                    value_mean.size(1) == heads && value_mean.size(2) == 128,
                "MXFP8 V mean payload must be contiguous float32 [1,H,128] on the output device");
    if (smooth_v) {
        TORCH_CHECK(value_mean.numel() == heads * 128,
                    "MXFP8 smooth_v requires a V mean payload");
    }
    Mxfp8Prep prep;
    prep.q_data = tensors[0]; prep.k_data = tensors[1]; prep.v_data = tensors[2];
    prep.q_scale = tensors[3]; prep.k_scale = tensors[4]; prep.v_scale = tensors[5];
    prep.v_mean = tensors[6];
    prep.padded_sequence = padded_sequence;
    check_prepared_lse(lse, output, int(heads), int(sequence), merge);
    auto& queue = at::xpu::getCurrentXPUStream(output.get_device()).queue();
    launch_attention(prep, output, nhd, int(heads), int(sequence), int(valid_kv_len), smooth_v,
                     merge, lse.numel() ? lse.data_ptr<float>() : nullptr, queue);
}

}  // namespace FLASH_NAMESPACE
