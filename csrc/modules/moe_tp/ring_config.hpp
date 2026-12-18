#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace deep_symm::moe_tp {

constexpr int32_t kRingSignalPadSlotsPerRank = 1024;

inline int64_t read_nonnegative_env_or(const char* name, int64_t fallback) {
    if (const char* value = std::getenv(name)) {
        char* end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 0)
            return parsed;
    }
    return fallback;
}

inline int32_t read_positive_env_or(const char* name, int32_t fallback) {
    if (const char* value = std::getenv(name)) {
        const int parsed = std::atoi(value);
        if (parsed > 0) {
            return std::min(parsed, static_cast<int>(kRingSignalPadSlotsPerRank));
        }
    }
    return fallback;
}

// ===========================================================================
// Per-GPU-platform tuning. Every work-group cap and subgroups-per-work-group
// knob lives in one struct, with one hardcoded instance per platform
// (BMG / CRI). MOE_TP_GPU_PLATFORM picks the active instance (defaults to
// CRI); a per-knob env override still wins over either.
//
// Fields are grouped as:
//   1. collectives  (pure ring allgather / reduce-scatter): push + pull
//   2. moe_tp       (fused ring ops)
//        dispatch = allgather + permute:            push + pull
//        combine  = unpermute + reduce-scatter:     push + pull
// ===========================================================================
struct MoeTpPlatformConfig {
    // ---- 1. collectives ----------------------------------------------------
    // Push benefits from more concurrent remote stores; pull pays a
    // system-clean cost per work-group and hop, so it gets a smaller cap.
    int32_t ring_allgather_max_wg;            // push
    int32_t ring_allgather_pull_max_wg;       // pull
    int32_t ring_reduce_scatter_max_wg;       // push
    int32_t ring_reduce_scatter_pull_max_wg;  // pull

    // ---- 2a. moe_tp dispatch (allgather + permute) -------------------------
    int32_t ring_allgather_permute_push_max_wg;  // push
    int32_t ring_allgather_permute_pull_max_wg;  // pull
    // Pull: work-items per work-group, expressed as subgroups per work-group.
    int32_t subgroups_per_wg;
    int32_t no_scale_subgroups_per_wg;

    // ---- 2b. moe_tp combine (unpermute + reduce-scatter) -------------------
    // Balances read concurrency against the per-work-group system-release clean.
    int32_t ring_reduce_scatter_unpermute_max_wg;       // push
    int32_t ring_reduce_scatter_unpermute_pull_max_wg;  // pull
};

constexpr MoeTpPlatformConfig kBmgPlatformConfig{
    // 1. collectives
    /*ring_allgather_max_wg=*/128,
    /*ring_allgather_pull_max_wg=*/32,
    /*ring_reduce_scatter_max_wg=*/128,
    /*ring_reduce_scatter_pull_max_wg=*/32,
    // 2a. moe_tp dispatch
    /*ring_allgather_permute_push_max_wg=*/96,
    /*ring_allgather_permute_pull_max_wg=*/56,
    /*subgroups_per_wg=*/8,
    /*no_scale_subgroups_per_wg=*/4,
    // 2b. moe_tp combine
    /*ring_reduce_scatter_unpermute_max_wg=*/128,
    /*ring_reduce_scatter_unpermute_pull_max_wg=*/128,
};

constexpr MoeTpPlatformConfig kCriPlatformConfig{
    // 1. collectives
    /*ring_allgather_max_wg=*/256,
    /*ring_allgather_pull_max_wg=*/32,
    /*ring_reduce_scatter_max_wg=*/256,
    /*ring_reduce_scatter_pull_max_wg=*/32,
    // 2a. moe_tp dispatch
    /*ring_allgather_permute_push_max_wg=*/96,
    /*ring_allgather_permute_pull_max_wg=*/56,
    /*subgroups_per_wg=*/8,
    /*no_scale_subgroups_per_wg=*/4,
    // 2b. moe_tp combine
    /*ring_reduce_scatter_unpermute_max_wg=*/48,       // tune on CRI
    /*ring_reduce_scatter_unpermute_pull_max_wg=*/48,  // tune on CRI
};

// Non-platform-specific knobs (workload classification / cache-policy enum
// values), kept separate from the per-platform tuning struct above.
constexpr int32_t kRingPullHighScaleCols = 192;
// Push dispatch is bandwidth-bound on the local topk-scatter writes once the
// per-token payload is large enough. Measured on CRI/TP4 (bf16,
// tokens_per_rank=1024, topk=8): hidden=6144 goes 1.303ms(wg=96) ->
// 1.207ms(wg=16); hidden<=3072 still prefers the general push cap.
constexpr int32_t kRingAllgatherPermutePushLargePayloadMaxWg = 16;
constexpr int64_t kRingAllgatherPermutePushLargePayloadThresholdBytes = 8192;
constexpr int32_t kMoeTpCachePolicyWb = 7;        // L1 write-back, L3 cached/write-back
constexpr int32_t kMoeTpCachePolicyL1StL3Wb = 6;  // L1 streaming, L3 write-back

// LSC store cache control for the push (remote write) stores. Default is
// L1WB_L3WB; MOE_TP_PUSH_STORE=st selects L1ST_L3WB.
inline int32_t moe_tp_push_cache_policy() {
    static const int32_t value = [] {
        const char* env = std::getenv("MOE_TP_PUSH_STORE");
        if (env == nullptr)
            return kMoeTpCachePolicyWb;
        const std::string v(env);
        if (v == "st")
            return kMoeTpCachePolicyL1StL3Wb;
        return kMoeTpCachePolicyWb;
    }();
    return value;
}

// MOE_TP_GPU_PLATFORM=bmg selects kBmgPlatformConfig; anything else
// (including unset) defaults to kCriPlatformConfig.
inline const MoeTpPlatformConfig& active_platform_config() {
    static const MoeTpPlatformConfig* value = [] {
        const char* env = std::getenv("MOE_TP_GPU_PLATFORM");
        if (env == nullptr || env[0] == '\0')
            return &kCriPlatformConfig;
        std::string platform(env);
        for (char& c : platform) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        if (platform == "BMG")
            return &kBmgPlatformConfig;
        if (platform == "CRI")
            return &kCriPlatformConfig;
        throw std::invalid_argument("MOE_TP_GPU_PLATFORM must be BMG or CRI");
    }();
    return *value;
}

// Simple knobs: read_positive_env_or(env_name, active_platform_config().field),
// memoized.
#define DEEP_SYMM_WG_CAP_RUNTIME(fn_name, env_name, field)                                             \
    inline int32_t fn_name() {                                                                         \
        static const int32_t value = read_positive_env_or((env_name), active_platform_config().field); \
        return value;                                                                                  \
    }

// ===========================================================================
// 1. collectives (pure ring allgather / reduce-scatter)
// ===========================================================================
// Allgather push.
DEEP_SYMM_WG_CAP_RUNTIME(ring_allgather_max_wg_runtime, "RING_ALLGATHER_PURE_MAX_WG", ring_allgather_max_wg)
// Allgather pull.
DEEP_SYMM_WG_CAP_RUNTIME(ring_allgather_pull_max_wg_runtime, "RING_ALLGATHER_PULL_MAX_WG", ring_allgather_pull_max_wg)
// Reduce-scatter push.
DEEP_SYMM_WG_CAP_RUNTIME(ring_reduce_scatter_max_wg_runtime, "RING_REDUCE_SCATTER_PURE_MAX_WG", ring_reduce_scatter_max_wg)
// Reduce-scatter pull.
DEEP_SYMM_WG_CAP_RUNTIME(ring_reduce_scatter_pull_max_wg_runtime, "RING_REDUCE_SCATTER_PULL_MAX_WG", ring_reduce_scatter_pull_max_wg)

// ===========================================================================
// 2a. moe_tp dispatch (fused ring allgather + permute)
// ===========================================================================
// Push.
DEEP_SYMM_WG_CAP_RUNTIME(ring_allgather_permute_push_max_wg_runtime,
                         "RING_ALLGATHER_PERMUTE_PUSH_MAX_WG",
                         ring_allgather_permute_push_max_wg)
// Pull.
DEEP_SYMM_WG_CAP_RUNTIME(ring_allgather_permute_pull_max_wg_runtime,
                         "RING_ALLGATHER_PERMUTE_PULL_MAX_WG",
                         ring_allgather_permute_pull_max_wg)

// Push work-group cap for large per-token payloads (bytes_per_token = hidden *
// sizeof(scalar_t)). An explicit RING_ALLGATHER_PERMUTE_PUSH_MAX_WG always wins.
inline int32_t ring_allgather_permute_push_max_wg_runtime(int64_t bytes_per_token) {
    if (std::getenv("RING_ALLGATHER_PERMUTE_PUSH_MAX_WG") != nullptr)
        return ring_allgather_permute_push_max_wg_runtime();
    if (bytes_per_token >= kRingAllgatherPermutePushLargePayloadThresholdBytes)
        return kRingAllgatherPermutePushLargePayloadMaxWg;
    return ring_allgather_permute_push_max_wg_runtime();
}

inline int32_t ring_allgather_permute_pull_subgroup_size_runtime(bool dense_float_scale) {
    if (const char* value = std::getenv("RING_ALLGATHER_PERMUTE_PULL_SUBGROUP_SIZE")) {
        const int parsed = std::atoi(value);
        if (parsed == 16 || parsed == 32)
            return parsed;
        throw std::invalid_argument("RING_ALLGATHER_PERMUTE_PULL_SUBGROUP_SIZE must be 16 or 32");
    }

    return dense_float_scale ? 16 : 32;
}

inline int32_t ring_allgather_permute_pull_subgroups_per_wg_runtime(bool high_scale_workload) {
    const MoeTpPlatformConfig& cfg = active_platform_config();
    const int32_t fallback = high_scale_workload ? cfg.subgroups_per_wg : cfg.no_scale_subgroups_per_wg;
    const int32_t value = read_positive_env_or("RING_ALLGATHER_PERMUTE_PULL_SUBGROUPS_PER_WG", fallback);
    if (value > 16)
        throw std::invalid_argument("RING_ALLGATHER_PERMUTE_PULL_SUBGROUPS_PER_WG must be <= 16");
    return value;
}

// ===========================================================================
// 2b. moe_tp combine (fused ring unpermute + reduce-scatter)
// ===========================================================================
// Push.
DEEP_SYMM_WG_CAP_RUNTIME(ring_reduce_scatter_unpermute_max_wg_runtime, "RING_REDUCE_SCATTER_MAX_WG", ring_reduce_scatter_unpermute_max_wg)
// Pull.
DEEP_SYMM_WG_CAP_RUNTIME(ring_reduce_scatter_unpermute_pull_max_wg_runtime,
                         "RING_REDUCE_SCATTER_UNPERMUTE_PULL_MAX_WG",
                         ring_reduce_scatter_unpermute_pull_max_wg)

#undef DEEP_SYMM_WG_CAP_RUNTIME

// Fused reduce-scatter + unpermute PUSH, decoupled compute/push mode.

// Target work-group count for the push kernel. A positive value overrides both
// the autotuner's num_wg_hint and the default 2x-EU heuristic and is honored
// exactly (balanced split, no power-of-two snapping), clamped only to the
// token count and signal-pad capacity. 0 = unset.
inline int64_t ring_reduce_scatter_unpermute_push_num_wg_runtime() {
    static const int64_t value = read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_NUM_WG", 0);
    return value;
}

// Decoupled compute/push mode: GPU-wide number of pusher sub-groups (SIMD16,
// 32-byte stores). Default is on: 64 for up to 4 ranks, 16 for larger rings
// (tuned at 8 ranks, 438..1024 tokens/rank). The env var overrides; 0 = off.
inline int32_t ring_reduce_scatter_unpermute_push_total_store_sgs_runtime(int32_t world_size) {
    static const int64_t env_value = read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_TOTAL_STORE_SGS", -1);
    const int64_t value = env_value >= 0 ? env_value : (world_size > 4 ? 16 : 64);
    return static_cast<int32_t>(std::min<int64_t>(value, 1024));
}

// Decoupled mode: number of WGs the pusher sub-groups are spread over
// (0 = fewest WGs that hold them). Work-group size of the decoupled kernel
// (0 = hidden / 8 rounded to whole sub-groups). Piece size each pusher
// sub-group copies before flushing (default 64 KiB).
inline int64_t ring_reduce_scatter_unpermute_push_store_wgs_runtime() {
    static const int64_t value = read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_STORE_WGS", 0);
    return value;
}
inline int64_t ring_reduce_scatter_unpermute_push_wg_size_runtime() {
    static const int64_t value = read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_WG_SIZE", 0);
    return value;
}
inline int64_t ring_reduce_scatter_unpermute_push_piece_bytes_runtime() {
    static const int64_t value = read_nonnegative_env_or("RING_REDUCE_SCATTER_UNPERMUTE_PUSH_PIECE_BYTES", 384 * 1024);
    return value > 0 ? value : 384 * 1024;
}

}  // namespace deep_symm::moe_tp
