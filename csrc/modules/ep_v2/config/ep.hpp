#pragma once

#include "../device/comm/barrier.hpp"

// EP v2 model configurations: the tuned Xe core counts and warps of the dispatch (BF16 and FP8 E4M3, one FP32 scale
// per `kNumSFChannels` channels) and combine kernels per model shape. The kernels themselves are JIT-compiled (DeepJIT)
// for any shape at launch, see runtime/jit.hpp.
//
// The Xe core counts (`num_sms`) are tuned on CRI over PCIe P2P per tokens per rank in `kTunedTokens` (larger counts
// use the next listed one). `num_sms=0` picks them for the listed shapes. The optional warp tables (dispatch copy warps
// / combine warps per work-group) pair with the Xe core tables, 0 (or omitted) for the platform policy of
// runtime/device.hpp; an explicit `num_sms` off the tuned bucket takes the warps of its first entry (or of the last
// entry if no entry uses it), and unlisted shapes use the platform policy.
// To add a model, append an entry and tune its tables (or copy those of a similar shape).
namespace deep_symm::ep_v2::config {

inline constexpr int kNumTunedTokens = 14;
inline constexpr int kTunedTokens[kNumTunedTokens] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};

struct EpilogueConfig {
    int num_sms[kNumTunedTokens] = {};
    int num_warps[kNumTunedTokens] = {};
};

struct EPConfig {
    int num_ranks, hidden, num_experts, num_topk;
    // Xe cores per entry of `kTunedTokens`
    int dispatch_bf16_sms[kNumTunedTokens];
    int dispatch_fp8_sms[kNumTunedTokens];
    int combine_sms[kNumTunedTokens];
    // Warps per work-group per entry of `kTunedTokens` (dispatch: data-copy warps), 0 for the platform policy
    int dispatch_bf16_warps[kNumTunedTokens] = {};
    int dispatch_fp8_warps[kNumTunedTokens] = {};
    int combine_warps[kNumTunedTokens] = {};
    EpilogueConfig dispatch_fp8_epilogue = {};
    EpilogueConfig dispatch_fp8_padded_epilogue = {};
    EpilogueConfig combine_epilogue = {};
};

// clang-format off
inline constexpr EPConfig kEPConfigs[] = {
    // Generic benchmark
    {8, 7168, 256, 6,
     {12, 16, 12,  8, 16,  8, 24, 12, 12, 24, 16,  8,  2,  2},
     {24, 12, 12, 16,  8, 16, 24, 12, 12,  8, 24,  8,  8,  2},
     {16, 12, 16, 24, 24, 24, 24, 24, 32, 12, 12,  8,  8,  8}},
    // h7168 / 384 experts / top-8 (tables copied from the generic benchmark, not tuned yet)
    {8, 7168, 384, 8,
     {12, 16, 12,  8, 16,  8, 24, 12, 12, 24, 16,  8,  2,  2},
     {24, 12, 12, 16,  8, 16, 24, 12, 12,  8, 24,  8,  8,  2},
     {16, 12, 16, 24, 24, 24, 24, 24, 32, 12, 12,  8,  8,  8}},
    // Qwen3.8-Flash-Next
    {2, 2560, 512, 10,
     { 8, 16,  2, 16, 12,  8,  4, 16, 16, 24, 24, 24,  8,  8},
         { 4,  2,  4,  8, 24, 16, 32, 24, 32, 32, 32, 32,  4,  4},
         {32, 32, 32, 32, 16, 32, 32, 32, 32, 32, 32, 32, 24, 24},
         {},
         { 1,  1,  1,  1,  1,  1,  1,  2,  4,  8,  8, 12, 16, 16},
         {32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,  8, 12, 12},
         {{ 4, 12, 24, 32, 32, 32, 32, 32, 32, 32, 24, 32, 32, 32},
            { 1,  1,  1,  1,  1,  2,  4,  4,  8,  8,  8, 12, 12, 12}},
         {{32, 32, 32, 24, 32, 12, 32, 32, 32, 32, 24, 32, 32, 32},
            { 4,  8,  8,  8,  4, 12,  4,  4,  4,  4,  8, 12, 24, 12}},
         {{ 8,  8,  8, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32},
            { 1,  1,  1,  1,  1,  1,  2,  4,  8,  8, 16, 16, 24, 24}}},
        // GLM5.3-Flash: EU-only FP8 dispatch/combine tuned with the original test_ep.py on four CRI ranks.
        // BF16 dispatch is unchanged; 2048-token FP8 dispatch aligns with the 4096-token large-token bucket.
    {4, 4096, 288, 8,
     { 8,  8,  2,  4,  4,  8, 16, 16, 24, 24, 32, 24, 12,  8},
          { 2,  2,  4,  8, 16, 32, 32, 32, 32, 32, 32, 16, 16, 16},
            {32, 32, 32, 32, 32, 32, 32, 32, 32, 32,  4, 12, 12, 12},
     { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0},
            { 1,  1,  1,  1,  1,  1,  4,  4,  4,  8, 12, 16, 16, 28},
            {32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 16,  4,  4,  4},
            {{ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 32,  0,  0},
                { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 12,  0,  0}},
            {{ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 12,  0,  0},
                { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 24,  0,  0}},
            {{ 0,  0,  0,  0,  0,  0,  0,  0,  0,  8,  0, 32,  0,  0},
                { 0,  0,  0,  0,  0,  0,  0,  0,  0, 16,  0, 12,  0,  0}}},
    // DeepSeek-V4.1-Flash
    {8, 5120, 384, 6,
     { 4,  2,  8,  4,  8, 16, 16, 16, 16, 16, 24, 16,  2,  2},
     {32, 12,  4,  2,  8,  8, 16, 12, 16, 12, 24, 24, 16,  8},
     {16, 12, 12, 12, 32, 24, 24, 32, 32, 16, 12,  8,  8,  8}},
    // DeepSeek-V4-Flash
    {8, 4096, 256, 6,
     {24, 24,  8, 24, 32, 32, 16, 12, 24, 32, 32, 24, 24, 24},
     {24, 24,  8, 24, 32, 32, 16, 12, 24, 32, 32, 24, 24, 24},
     { 8,  8,  8, 16, 24, 32, 24, 24, 32, 32, 32, 32, 32, 32}},
    // GLM-5.3
    {8, 6144, 256, 8,
     {24, 12, 32, 16, 32, 32, 16, 16, 24, 32, 24, 24, 32, 16},
     {24, 12, 32, 16, 32, 32, 16, 16, 24, 32, 24, 24, 32, 16},
     {16, 32, 32, 16, 16, 32, 24, 32, 32, 32, 32, 12, 32, 16}},
    // DeepSeek-V4-Pro
    {8, 7168, 384, 6,
     {12, 32, 12,  4, 16, 16, 16, 16, 32, 32, 32, 32, 24, 32},
     {12, 32, 12,  4, 16, 16, 16, 16, 32, 32, 32, 32, 24, 32},
     {32, 32, 24,  8, 16, 32, 32,  8, 24, 16, 32, 32, 32, 24}},
};
// clang-format on
inline constexpr int kNumEPConfigs = sizeof(kEPConfigs) / sizeof(kEPConfigs[0]);

// Shared by every entry
inline constexpr int kNumSFChannels = 128;
// Every Xe core count of the tables above
#define EP_CONFIG_NUM_SMS 2, 4, 8, 12, 16, 24, 32
// Every warp count of the warp tables
#define EP_CONFIG_NUM_WARPS 1, 2, 4, 8, 12, 16, 24, 28, 32

enum class Kernel { DispatchBF16, DispatchFP8, Combine };

constexpr const int* get_sms_table(const EPConfig& config, const Kernel& kernel) {
    return kernel == Kernel::DispatchBF16 ? config.dispatch_bf16_sms
        : kernel == Kernel::DispatchFP8   ? config.dispatch_fp8_sms
                                          : config.combine_sms;
}

constexpr const int* get_warps_table(const EPConfig& config, const Kernel& kernel) {
    return kernel == Kernel::DispatchBF16 ? config.dispatch_bf16_warps
        : kernel == Kernel::DispatchFP8   ? config.dispatch_fp8_warps
                                          : config.combine_warps;
}

// Index of the entry with this shape, -1 if none
constexpr int find_config(const int& num_ranks, const int& hidden, const int& num_experts, const int& num_topk) {
    for (int i = 0; i < kNumEPConfigs; ++i) {
        const auto& config = kEPConfigs[i];
        if (config.num_ranks == num_ranks and config.hidden == hidden and config.num_experts == num_experts and config.num_topk == num_topk)
            return i;
    }
    return -1;
}

// Fallback index when an exact model shape is not listed: pick the first entry with the same `num_ranks` (EP size),
// or -1 if `num_ranks` is not supported in `kEPConfigs`
constexpr int find_fallback_config(const int& num_ranks) {
    for (int i = 0; i < kNumEPConfigs; ++i) {
        if (kEPConfigs[i].num_ranks == num_ranks)
            return i;
    }
    return -1;
}

// Whether `num_sms` is in the entry's table
constexpr bool is_tuned_num_sms(const int& config_idx, const Kernel& kernel, const int& num_sms) {
    const auto* table = get_sms_table(kEPConfigs[config_idx], kernel);
    for (int i = 0; i < kNumTunedTokens; ++i) {
        if (table[i] == num_sms)
            return true;
    }
    return false;
}

// Entry of `kTunedTokens` for `num_tokens` tokens per rank (the next listed token count, or the last one)
constexpr int get_tuned_token_idx(const int& num_tokens) {
    int i = 0;
    while (i < kNumTunedTokens - 1 and kTunedTokens[i] < num_tokens)
        ++i;
    return i;
}

// Tuned Xe cores for `num_tokens` tokens per rank
constexpr int get_tuned_num_sms(const int& config_idx, const Kernel& kernel, const int& num_tokens) {
    return get_sms_table(kEPConfigs[config_idx], kernel)[get_tuned_token_idx(num_tokens)];
}

// Fallback Xe cores for unlisted shapes, selected by `num_ranks` (EP size), `kernel`, and `num_tokens`; -1 if `num_ranks` is unsupported
constexpr int get_fallback_num_sms(const int& num_ranks, const Kernel& kernel, const int& num_tokens) {
    const int config_idx = find_fallback_config(num_ranks);
    if (config_idx < 0)
        return -1;
    return get_tuned_num_sms(config_idx, kernel, num_tokens);
}

struct EpilogueLaunchConfig {
    int num_sms;
    int num_warps;
    bool bypass_l2_store = false;
    int split_h = 1;
};

constexpr int quantize_ceil_discrete(const int& value, const int* candidates, const int& count) {
    for (int i = 0; i < count; ++i) {
        if (value <= candidates[i])
            return candidates[i];
    }
    return candidates[count - 1];
}

// Roofline launch policy for `dispatch_copy_epilogue` on a static-JIT discrete grid (calibrated for `kTileVecs = 8`).
constexpr EpilogueLaunchConfig get_roofline_dispatch_epilogue_config(const int& num_xe_cores,
                                                                     const int& num_recv_tokens,
                                                                     const int& num_expanded_tokens,
                                                                     const int& num_local_experts,
                                                                     const int& num_topk,
                                                                     const int& num_ranks,
                                                                     const int& expert_alignment,
                                                                     const int& num_hidden_bytes,
                                                                     const bool& do_expand,
                                                                     const bool& do_zero_padding) {
    constexpr int kSMBuckets[] = {4, 16, 32};
    constexpr int kWarpBuckets[] = {1, 2, 4, 8, 12, 16};
    constexpr int64_t kL2CapacityBytes = 32LL * 1024 * 1024;
    const int max_sms = num_xe_cores > 0 ? num_xe_cores : 32;

    int est_pad_tokens = 0;
    const int safe_ranks = num_ranks > 0 ? num_ranks : 1;
    const int avg_fanout = do_expand ? (num_topk + safe_ranks - 1) / safe_ranks : 1;
    const int64_t est_active_writes = static_cast<int64_t>(num_recv_tokens) * (avg_fanout > 1 ? avg_fanout : 1);
    if (do_expand and do_zero_padding and expert_alignment > 1) {
        // Bound active local experts by `est_active_writes` so small batches do not overestimate padding.
        const int64_t est_active_experts =
            est_active_writes < num_local_experts ? est_active_writes : static_cast<int64_t>(num_local_experts);
        const int64_t per_expert_pad = est_active_writes < num_local_experts ? (expert_alignment - 1) : (expert_alignment / 2);
        const int64_t analytic_pad = est_active_experts * per_expert_pad;
        const int64_t max_pad = num_expanded_tokens > 0 ? static_cast<int64_t>(num_expanded_tokens)
                                                        : static_cast<int64_t>(num_local_experts) * (expert_alignment - 1);
        est_pad_tokens = static_cast<int>(analytic_pad < max_pad ? analytic_pad : max_pad);
    }

    const int work_units = num_recv_tokens > est_pad_tokens ? num_recv_tokens : est_pad_tokens;
    if (work_units <= 0)
        return {kSMBuckets[0] < max_sms ? kSMBuckets[0] : max_sms, 1};

    if (work_units <= max_sms) {
        const int sms = quantize_ceil_discrete(work_units, kSMBuckets, 3);
        return {sms < max_sms ? sms : max_sms, 1};
    }

    int warp_sat = 8;
    bool bypass_l2_store = false;
    {
        const int64_t est_total_writes = (do_expand and do_zero_padding)
            ? (num_expanded_tokens > 0 ? static_cast<int64_t>(num_expanded_tokens) : est_active_writes + est_pad_tokens)
            : est_active_writes;
        const int64_t est_traffic_bytes =
            (static_cast<int64_t>(num_recv_tokens) + est_total_writes) * static_cast<int64_t>(num_hidden_bytes);
        // Bypass L2 (`uc.uc`) once write volume exceeds the 2 * L2 (64 MiB) RFO break-even.
        const int64_t est_write_bytes = est_total_writes * static_cast<int64_t>(num_hidden_bytes);
        bypass_l2_store = est_write_bytes > 2 * kL2CapacityBytes;

        const bool pad_dominated = do_expand and do_zero_padding and est_pad_tokens > num_recv_tokens;
        if (est_traffic_bytes <= kL2CapacityBytes) {
            warp_sat = pad_dominated ? 16 : 8;
        } else if (do_expand) {
            warp_sat = pad_dominated ? 12 : 8;
        } else {
            warp_sat = num_hidden_bytes >= 8192 ? 8 : (num_hidden_bytes >= 4096 ? 12 : 16);
        }
    }

    const int raw_warps = (work_units + max_sms - 1) / max_sms;
    const int quantized_warps = quantize_ceil_discrete(raw_warps, kWarpBuckets, 6);
    return {max_sms, quantized_warps < warp_sat ? quantized_warps : warp_sat, bypass_l2_store};
}

// Roofline launch policy for `combine_reduce_epilogue`.
constexpr EpilogueLaunchConfig get_roofline_combine_epilogue_config(const int& num_xe_cores,
                                                                    const int& num_combined_tokens,
                                                                    const int& hidden_elems,
                                                                    const int& num_ranks,
                                                                    const int& num_topk,
                                                                    const bool& use_expanded_layout,
                                                                    const bool& allow_multiple_reduction,
                                                                    const bool& forward) {
    constexpr int kSMBuckets[] = {4, 16, 32};
    constexpr int kWarpBuckets[] = {1, 2, 4, 8, 12, 16, 24};
    constexpr int kSplitHBuckets[] = {1, 2, 4, 8};
    constexpr int64_t kL2CapacityBytes = 32LL * 1024 * 1024;
    const int max_sms = num_xe_cores > 0 ? num_xe_cores : 32;

    if (num_combined_tokens <= 0)
        return {kSMBuckets[0] < max_sms ? kSMBuckets[0] : max_sms, 1, false, 1};

    const int safe_ranks = num_ranks > 0 ? num_ranks : 1;
    const int safe_topk = num_topk > 0 ? num_topk : 1;
    const bool per_expert = use_expanded_layout and not allow_multiple_reduction;
    const int max_slots = per_expert ? safe_topk : (forward ? (safe_ranks / 2 + 1) : (safe_ranks < safe_topk ? safe_ranks : safe_topk));
    const int est_read_slots = max_slots > 1 ? max_slots : 1;

    const int64_t row_bytes = static_cast<int64_t>(hidden_elems) * static_cast<int64_t>(sizeof(uint16_t));
    const int64_t est_traffic_bytes = static_cast<int64_t>(num_combined_tokens) * (est_read_slots + 1) * row_bytes;
    constexpr bool kBypassL2Store = false;

    const int hidden_vecs = (hidden_elems * static_cast<int>(sizeof(uint16_t))) / static_cast<int>(sizeof(int4_t));
    const int vec_chunks = (hidden_vecs + 31) / 32;
    const int max_useful_split = (vec_chunks + 4) / 4;
    const int target_split_tasks = vec_chunks >= 16 ? (max_sms * 4) : (max_sms * 2);
    int split_h = 1;
    if (num_combined_tokens < target_split_tasks and max_useful_split >= 2) {
        const int needed = target_split_tasks / num_combined_tokens;
        const int capped = needed < max_useful_split ? needed : max_useful_split;
        for (int i = 3; i >= 0; --i) {
            if (kSplitHBuckets[i] <= capped) {
                split_h = kSplitHBuckets[i];
                break;
            }
        }
    }

    const int total_tasks = num_combined_tokens * split_h;
    if (total_tasks <= max_sms) {
        const int sms = quantize_ceil_discrete(total_tasks, kSMBuckets, 3);
        return {sms < max_sms ? sms : max_sms, 1, kBypassL2Store, split_h};
    }

    int warp_sat = 16;
    if (est_traffic_bytes <= kL2CapacityBytes / 2) {
        warp_sat = split_h > 1 ? 4 : 8;
    } else if (est_traffic_bytes <= 2 * kL2CapacityBytes) {
        warp_sat = 16;
    } else {
        warp_sat = row_bytes >= 8192 ? 12 : 16;
    }

    const int raw_warps = (total_tasks + max_sms - 1) / max_sms;
    const int quantized_warps = quantize_ceil_discrete(raw_warps, kWarpBuckets, 7);
    return {max_sms, quantized_warps < warp_sat ? quantized_warps : warp_sat, kBypassL2Store, split_h};
}

constexpr EpilogueLaunchConfig get_tuned_epilogue_config(const int& config_idx,
                                                         const Kernel& kernel,
                                                         const int& num_tokens,
                                                         const int& default_sms,
                                                         const int& default_warps,
                                                         const bool& do_zero_padding = false) {
    if (config_idx < 0 or kernel == Kernel::DispatchBF16)
        return {default_sms, default_warps};
    const auto& config = kEPConfigs[config_idx];
    const auto& epilogue = kernel == Kernel::Combine ? config.combine_epilogue
        : do_zero_padding                            ? config.dispatch_fp8_padded_epilogue
                                                     : config.dispatch_fp8_epilogue;
    const int token_idx = get_tuned_token_idx(num_tokens);
    return {epilogue.num_sms[token_idx] > 0 ? epilogue.num_sms[token_idx] : default_sms,
            epilogue.num_warps[token_idx] > 0 ? epilogue.num_warps[token_idx] : default_warps};
}

// Warps of a launch on `num_sms` Xe cores: those of the `num_tokens` entry if it uses `num_sms`, else of the first entry
// that does; `default_warps` (the platform policy) for a 0 in the table
constexpr int get_tuned_num_warps(
    const int& config_idx, const Kernel& kernel, const int& num_sms, const int& num_tokens, const int& default_warps) {
    const auto* sms_table = get_sms_table(kEPConfigs[config_idx], kernel);
    const auto* warps_table = get_warps_table(kEPConfigs[config_idx], kernel);
    int i = get_tuned_token_idx(num_tokens);
    if (sms_table[i] != num_sms) {
        i = 0;
        while (i < kNumTunedTokens - 1 and sms_table[i] != num_sms)
            ++i;
    }
    return warps_table[i] > 0 ? warps_table[i] : default_warps;
}

constexpr bool is_listed_num_warps(const int& num_warps) {
    for (const int listed : {EP_CONFIG_NUM_WARPS}) {
        if (listed == num_warps)
            return true;
    }
    return false;
}

constexpr bool all_tuned_num_warps_listed() {
    for (const auto& config : kEPConfigs) {
        for (const auto kernel : {Kernel::DispatchBF16, Kernel::DispatchFP8, Kernel::Combine}) {
            for (int i = 0; i < kNumTunedTokens; ++i) {
                const int num_warps = get_warps_table(config, kernel)[i];
                if (num_warps != 0 and not is_listed_num_warps(num_warps))
                    return false;
            }
        }
    }
    return true;
}
static_assert(all_tuned_num_warps_listed(), "Every tuned warp count must be in `EP_CONFIG_NUM_WARPS`");

constexpr bool is_listed_num_sms(const int& num_sms) {
    for (const int listed : {EP_CONFIG_NUM_SMS}) {
        if (listed == num_sms)
            return true;
    }
    return false;
}

constexpr bool all_tuned_num_sms_listed() {
    for (const auto& config : kEPConfigs) {
        for (const auto kernel : {Kernel::DispatchBF16, Kernel::DispatchFP8, Kernel::Combine}) {
            for (int i = 0; i < kNumTunedTokens; ++i) {
                if (not is_listed_num_sms(get_sms_table(config, kernel)[i]))
                    return false;
            }
        }
    }
    return true;
}
static_assert(all_tuned_num_sms_listed(), "Every tuned Xe core count must be in `EP_CONFIG_NUM_SMS`");

constexpr bool all_tuned_epilogues_valid() {
    for (const auto& config : kEPConfigs) {
        for (const auto* epilogue : {&config.dispatch_fp8_epilogue, &config.dispatch_fp8_padded_epilogue, &config.combine_epilogue}) {
            for (int token_idx = 0; token_idx < kNumTunedTokens; ++token_idx) {
                const int num_sms = epilogue->num_sms[token_idx], num_warps = epilogue->num_warps[token_idx];
                if (num_sms < 0 or num_sms > 32 or num_warps < 0 or num_warps > 32 or (num_sms == 0) != (num_warps == 0))
                    return false;
            }
        }
    }
    return true;
}
static_assert(all_tuned_epilogues_valid(), "Tuned epilogues need paired Xe core and warp counts in 1-32, or zero for defaults");

constexpr bool all_hidden_sf_aligned() {
    for (const auto& config : kEPConfigs) {
        if (config.hidden % kNumSFChannels != 0)
            return false;
    }
    return true;
}
static_assert(all_hidden_sf_aligned(), "Hidden sizes must be multiples of `kNumSFChannels` (FP8 scales)");

// Launches with EP8 cross-NUMA forwarding (`num_tokens >= 16`) per entry of `kTunedTokens`, tuned on CRI with the two
// NUMA domains behind separate host bridges (FP8 dispatch, also used for BF16). Dispatch warps are the sender warps,
// combine warps the contributor warps; each next to its forwarder warps.
struct ForwardConfig {
    int num_ranks, hidden, num_experts, num_topk;
    int dispatch_sms[kNumTunedTokens];
    int dispatch_warps[kNumTunedTokens];
    int dispatch_forward_warps[kNumTunedTokens];
    int combine_sms[kNumTunedTokens];
    int combine_warps[kNumTunedTokens];
    int combine_forward_warps[kNumTunedTokens];
};

// clang-format off
inline constexpr ForwardConfig kForwardConfigs[] = {
    // Generic benchmark
    {8, 7168, 256, 6,
     {16, 16, 16, 16, 16,  8,  8, 16, 16, 12, 12, 16, 16, 16},
     {16, 16, 16, 16, 16,  8, 16, 16, 16, 24, 24, 24,  8,  8},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4},
     {32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 24, 24, 24, 24},
     {24, 24, 24, 24, 24, 24, 24, 24, 24,  8,  8,  8,  8,  8},
     { 8,  8,  8,  8,  8,  8,  8,  8,  8,  4,  4,  4,  4,  4}},
    // h7168 / 384 experts / top-8
    {8, 7168, 384, 8,
     {16, 16, 16, 16, 16,  8,  8, 16, 16, 12, 12, 16, 16, 16},
     {16, 16, 16, 16, 16,  8, 16, 16, 16, 24, 24, 24,  8,  8},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4},
     {32, 32, 32, 32, 32, 32, 32, 32, 32, 16, 24, 24, 24, 24},
     {24, 24, 24, 24, 24, 24, 24, 24, 24,  8,  8,  8,  8,  8},
     { 8,  8,  8,  8,  8,  8,  8,  8,  8,  4,  4,  4,  4,  4}},
    // DeepSeek-V4.1-Flash
    {8, 5120, 384, 6,
     {16, 16, 16, 16, 16,  8,  8, 16, 16, 32, 16, 12, 16, 16},
     {16, 16, 16, 16, 16,  8, 16, 16, 16,  8, 16, 24, 16, 16},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8},
     {32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 24, 24, 24, 24},
     {24, 24, 24, 24, 24, 24, 24, 24, 24, 24,  8,  8,  8,  8},
     { 8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  4,  4,  4,  4}},
    // DeepSeek-V4-Flash
    {8, 4096, 256, 6,
     {24, 24,  8, 24, 32, 32, 16, 12, 24, 32, 32, 24, 24, 24},
     { 4,  4,  4,  4, 16, 16, 12,  8,  8, 24,  8,  8,  8,  8},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4},
     { 8,  8,  8, 16, 24, 32, 24, 24, 32, 32, 32, 32, 32, 32},
     { 8,  8,  8,  8,  8,  8,  8,  8, 16,  8,  8, 12, 16, 16},
     { 4,  4,  4,  4,  4,  4,  8,  4,  4,  4,  4,  8,  4,  4}},
    // GLM-5.3
    {8, 6144, 256, 8,
     {24, 12, 32, 16, 32, 32, 16, 16, 24, 32, 24, 24, 32, 16},
     { 4,  4,  4,  4, 16, 16,  8,  8,  8, 16,  8,  8,  8, 16},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8},
     {16, 32, 32, 16, 16, 32, 24, 32, 32, 32, 32, 12, 32, 16},
     { 8, 12,  8,  8,  8,  8,  8,  8,  8,  8, 12, 24, 24, 16},
     { 4,  8,  4,  4,  4,  4,  4,  4,  4,  8,  8,  8,  8,  4}},
    // DeepSeek-V4-Pro
    {8, 7168, 384, 6,
     {12, 32, 12,  4, 16, 16, 16, 16, 32, 32, 32, 32, 24, 32},
     { 4,  4,  4,  4, 12, 16, 12,  8, 12,  8,  8, 16, 12, 12},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8},
     {32, 32, 24,  8, 16, 32, 32,  8, 24, 16, 32, 32, 32, 24},
     { 8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8, 12, 16},
     { 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  8,  4,  8,  4}},
};
// clang-format on

struct ForwardLaunchConfig {
    int num_sms;
    int num_warps;
    int num_forward_warps;
};

// Index of the forwarded entry with this shape, -1 if none
constexpr int find_forward_config(const int& num_ranks, const int& hidden, const int& num_experts, const int& num_topk) {
    for (int i = 0; i < static_cast<int>(sizeof(kForwardConfigs) / sizeof(kForwardConfigs[0])); ++i) {
        const auto& config = kForwardConfigs[i];
        if (config.num_ranks == num_ranks and config.hidden == hidden and config.num_experts == num_experts and config.num_topk == num_topk)
            return i;
    }
    return -1;
}

constexpr ForwardLaunchConfig get_forward_launch_config(const int& config_idx, const bool& is_combine, const int& num_tokens) {
    const auto& config = kForwardConfigs[config_idx];
    const int i = get_tuned_token_idx(num_tokens);
    return is_combine ? ForwardLaunchConfig{config.combine_sms[i], config.combine_warps[i], config.combine_forward_warps[i]}
                      : ForwardLaunchConfig{config.dispatch_sms[i], config.dispatch_warps[i], config.dispatch_forward_warps[i]};
}

constexpr bool all_forward_configs_valid() {
    for (const auto& config : kForwardConfigs) {
        for (int i = 0; i < kNumTunedTokens; ++i) {
            for (const bool is_combine : {false, true}) {
                const auto launch = ForwardLaunchConfig{is_combine ? config.combine_sms[i] : config.dispatch_sms[i],
                                                        is_combine ? config.combine_warps[i] : config.dispatch_warps[i],
                                                        is_combine ? config.combine_forward_warps[i] : config.dispatch_forward_warps[i]};
                // Dispatch work-groups also hold 4 notify warps
                if (not is_listed_num_sms(launch.num_sms) or not is_listed_num_warps(launch.num_warps) or
                    not is_listed_num_warps(launch.num_forward_warps) or
                    launch.num_warps + launch.num_forward_warps > (is_combine ? 32 : 28))
                    return false;
            }
        }
    }
    return true;
}
static_assert(all_forward_configs_valid(), "Forwarded launches need listed Xe core / warp counts within a work-group");

}  // namespace deep_symm::ep_v2::config
