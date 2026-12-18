// SPDX-License-Identifier: Apache-2.0
// Learned Mid-bucket mask predictor (see xe_moe_mid_mask.hpp); split out of vllm's
// grouped_gemm_xe3.cpp, which also holds the torch op registration the mega module does not use.
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <mutex>

#include "../kernel/xe_moe_greedy_plan.hpp"
#include "../kernel/xe_moe_mid_mlp_weights.hpp"

namespace gpu::cutlass_kernel::grouped_gemm::greedy {

namespace {

struct MidMlpTiles {
    int count = 0;
    int rows = 0;
    int min_rows = 0;
    int below_medium = 0;
};

struct MidDtypeInfo {
    int index = -1;
    double a_bytes = 0.0;
    double b_bytes = 0.0;
};

inline MidDtypeInfo mid_mlp_dtype(MidScaleTag scale_kind, int a_bits, int b_bits) {
    if (scale_kind == MidScaleTag::Plain && a_bits == 16 && b_bits == 16)
        return {0, 2.0, 2.0};
    if (scale_kind == MidScaleTag::Tensor && a_bits == 8 && b_bits == 8)
        return {1, 1.0, 1.0};
    if (scale_kind == MidScaleTag::BlockFp8 && a_bits == 8 && b_bits == 8)
        return {2, 1.0, 1.0};
    if (scale_kind == MidScaleTag::Block && a_bits == 8 && b_bits == 8)
        return {3, 1.0, 1.0};
    if (scale_kind == MidScaleTag::Block && a_bits == 4 && b_bits == 4)
        return {4, 0.5, 0.5};
    if (scale_kind == MidScaleTag::Block && a_bits == 8 && b_bits == 4)
        return {5, 1.0, 0.5};
    return {-1, 0.0, 0.0};
}

inline int mid_mlp_bit_class(int bit) {
    for (size_t c = 0; c < std::size(kMidFormulaClasses); ++c) {
        if (bit >= kMidFormulaClasses[c].first_bit && bit <= kMidFormulaClasses[c].last_bit)
            return int(c);
    }
    return int(std::size(kMidFormulaClasses));
}

inline void compute_mid_mlp_tiles(GreedyDtype dtype, int groups, int n, int k, int m, MidMlpTiles& normal, MidMlpTiles& mid) {
    const bool allow_eq = dtype != GreedyDtype::W4A8 && groups >= 128;
    const bool eq_mid = equal_mid_tail(groups, n, k);
    auto fill = [&](Kind kind, int medium_m, bool eq_m, bool eq_s, MidMlpTiles& o) {
        o = MidMlpTiles{};
        o.count = row_tiles(kind, m, eq_s);
        for (int t = 0; t < o.count; ++t) {
            const RowTile rt = row_tile(kind, m, t, eq_m, eq_s);
            o.rows += rt.height;
            o.min_rows = t == 0 ? rt.height : std::min(o.min_rows, rt.height);
            o.below_medium += rt.height < medium_m ? 1 : 0;
        }
    };
    fill(Kind::Normal, 192, false, allow_eq, normal);
    fill(Kind::Mid, 256, eq_mid, false, mid);
}

inline std::array<float, mid_mlp::kD> compute_mid_mlp_features(
    bool msu16, MidDtypeInfo const& dt, GreedyDtype dtype, int normal_n, int mid_n, int cores, int groups, int n, int k, int m, int bit) {
    constexpr int kDtypes = 6;
    MidMlpTiles normal, mid;
    compute_mid_mlp_tiles(dtype, groups, n, k, m, normal, mid);
    const double dm = m, dn = n, ab = dt.a_bytes, bb = dt.b_bytes;
    const double n_tiles_normal = std::ceil(dn / normal_n);
    const double n_tiles_mid = std::ceil(dn / mid_n);
    const double wgs_normal = double(groups) * normal.count * n_tiles_normal;
    const double wgs_mid = double(groups) * mid.count * n_tiles_mid;
    const double waves_normal = std::ceil(wgs_normal / cores);
    const double waves_mid = std::ceil(wgs_mid / cores);

    std::array<float, mid_mlp::kD> x{};
    int i = 0;
    x[i++] = msu16 ? 1.0f : 0.0f;
    for (int d = 0; d < kDtypes; ++d)
        x[i++] = d == dt.index ? 1.0f : 0.0f;
    x[i++] = float(ab);
    x[i++] = float(bb);
    x[i++] = float(std::log2(double(groups)));
    x[i++] = float(std::log2(dn));
    x[i++] = float(std::log2(double(k)));
    x[i++] = float(dm / 256.0);
    x[i++] = float(normal.count);
    x[i++] = float(mid.count);
    x[i++] = float((normal.rows - dm) / 64.0);
    x[i++] = float((mid.rows - dm) / 64.0);
    x[i++] = float(dm / normal.rows);
    x[i++] = float(dm / mid.rows);
    x[i++] = float(normal.below_medium);
    x[i++] = float(normal.min_rows / 256.0);
    x[i++] = float(mid.min_rows / 256.0);
    x[i++] = float(std::log2(n_tiles_normal));
    x[i++] = float(std::log2(n_tiles_mid));
    x[i++] = float(std::log2(wgs_normal));
    x[i++] = float(std::log2(wgs_mid));
    x[i++] = float(wgs_normal / (waves_normal * cores));
    x[i++] = float(wgs_mid / (waves_mid * cores));
    x[i++] = float(std::log2(waves_mid / waves_normal));
    x[i++] = float(std::log2((mid.count * dn * bb + n_tiles_mid * dm * ab) / (normal.count * dn * bb + n_tiles_normal * dm * ab)));
    x[i++] = float(std::log2((double(mid.rows) * n_tiles_mid * mid_n) / (double(normal.rows) * n_tiles_normal * normal_n)));
    x[i++] = float(std::log2(dm * dn / (dm * ab + dn * bb)));
    x[i++] = float(std::log2(double(groups) * dm) + std::log2(dn) + std::log2(double(k)));
    x[i++] = float(double(n % normal_n) / normal_n);
    x[i++] = mid_n == 384 ? 1.0f : 0.0f;
    const int cls = mid_mlp_bit_class(bit);
    for (int c = 0; c < mid_mlp::kClsCount; ++c)
        x[i++] = mid_mlp::kClsIdx[c] == cls ? 1.0f : 0.0f;
    return x;
}

}  // namespace

bool mid_mask_from_mlp(MidMask& mask,
                       GreedyDtype dtype,
                       MidScaleTag scale_kind,
                       int a_bits,
                       int b_bits,
                       int normal_n,
                       int mid_n,
                       int msu,
                       int cores,
                       int n,
                       int k,
                       int groups) {
    const MidDtypeInfo dt = mid_mlp_dtype(scale_kind, a_bits, b_bits);
    if (dt.index < 0 || cores <= 0 || normal_n <= 0 || mid_n <= 0)
        return false;
    using Key = std::array<int, 8>;
    static std::mutex cache_mutex;
    static std::map<Key, MidMask> cache;
    const Key key = {int(dtype), msu, normal_n, mid_n, n, k, groups, cores};
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (auto it = cache.find(key); it != cache.end()) {
            mask = it->second;
            return true;
        }
    }
    constexpr int kLastBit = kMidFormulaClasses[std::size(kMidFormulaClasses) - 1].last_bit;
    constexpr int kBits = kLastBit + 1;
    static_assert(kBits <= mid_mlp::kMaxBatch);
    std::array<std::array<float, mid_mlp::kD>, kBits> x;
    for (int bit = 0; bit < kBits; ++bit) {
        const int m = kMidMaskFirstM + kMidMaskRowsPerBit * (bit + 1) - 1;
        x[bit] = compute_mid_mlp_features(msu == 16, dt, dtype, normal_n, mid_n, cores, groups, n, k, m, bit);
    }
    float score[kBits];
    mid_mlp::mlp_predict_batch(x.data(), kBits, score);
    uint64_t half[2] = {0, 0};
    for (int bit = 0; bit < kBits; ++bit) {
        if (score[bit] > 0.0f)
            half[bit / 64] |= uint64_t{1} << (bit % 64);
    }
    mask = MidMask{half[0], half[1]};
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.emplace(key, mask);
    return true;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm::greedy
