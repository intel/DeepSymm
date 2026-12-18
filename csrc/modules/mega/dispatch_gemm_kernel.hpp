#pragma once

#include "dispatch_gemm.hpp"

#include "grouped_gemm/xe_3/kernel/xe_moe_gate_up_greedy.hpp"
#include "grouped_gemm/xe_3/runner/greedy_traits_w16.hpp"
#include "grouped_gemm/xe_3/runner/greedy_traits_w4a8.hpp"
#include "grouped_gemm/xe_3/runner/greedy_mxfp4_traits.hpp"

namespace deep_ep::dispatch_gemm {
namespace gg = gpu::cutlass_kernel::grouped_gemm;
namespace gp = gg::greedy;

using Atomic =
    sycl::atomic_ref<int32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space>;

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
enum DispatchLscStcc {
    kDispatchLscStccL1UcL3Wb = 2,
};
SYCL_EXTERNAL extern "C" void __builtin_IB_lsc_store_global_uchar_from_uint(__attribute__((opencl_global)) uint8_t* base,
                                                                            int off,
                                                                            uint32_t val,
                                                                            enum DispatchLscStcc cc);
#endif

// Streaming L1UC_L3UC stores for dispatch_only / optional bypass.
inline void lsc_store_uc_uc_u4(void* ptr, const sycl::int4& v) {
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(4)));
    Raw raw;
    __builtin_memcpy(&raw, &v, 16);
    asm volatile("lsc_store.ugm.uc.uc (M1, 16) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(raw) : "memory");
#else
    __builtin_memcpy(ptr, &v, 16);
#endif
}

inline void lsc_store_uc_uc_u8(void* ptr, const sycl::uint8& v) {
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(8)));
    Raw raw;
    __builtin_memcpy(&raw, &v, 32);
    asm volatile("lsc_store.ugm.uc.uc (M1, 16) flat[%0]:a64 %1:d32x8" : : "rw"(ptr), "rw"(raw) : "memory");
#else
    __builtin_memcpy(ptr, &v, 32);
#endif
}

inline uint32_t lsc_load_uc_uc_u32(const uint32_t* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
    uint32_t v;
    asm volatile("lsc_load.ugm.uc.uc (M1, 16) %0:d32 flat[%1]:a64" : "=rw"(v) : "rw"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

// L1UC_L3WB stores keep freshly pulled demand-driven blocks hot in L3 for sibling n_tile WGs.
inline void lsc_store_uc_wb_u4(void* ptr, const sycl::int4& v) {
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(4)));
    Raw raw;
    __builtin_memcpy(&raw, &v, 16);
    asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32x4" : : "rw"(ptr), "rw"(raw) : "memory");
#else
    __builtin_memcpy(ptr, &v, 16);
#endif
}

inline void lsc_store_uc_wb_u8(void* ptr, const sycl::uint8& v) {
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(8)));
    Raw raw;
    __builtin_memcpy(&raw, &v, 32);
    asm volatile("lsc_store.ugm.uc.wb (M1, 16) flat[%0]:a64 %1:d32x8" : : "rw"(ptr), "rw"(raw) : "memory");
#else
    __builtin_memcpy(ptr, &v, 32);
#endif
}

inline void lsc_store_demand_u8(void* ptr, const sycl::uint8& v) {
#ifdef DEEPEP_DISPATCH_DEMAND_UC
    lsc_store_uc_uc_u8(ptr, v);
#else
    lsc_store_uc_wb_u8(ptr, v);
#endif
}

inline void lsc_store_demand_u4(void* ptr, const sycl::int4& v) {
#ifdef DEEPEP_DISPATCH_DEMAND_UC
    lsc_store_uc_uc_u4(ptr, v);
#else
    lsc_store_uc_wb_u4(ptr, v);
#endif
}

inline sycl::uint8 lsc_load_ca_ca_u8(const void* ptr) {
    sycl::uint8 v;
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(8)));
    Raw raw;
    asm volatile("lsc_load.ugm.ca.ca (M1, 16) %0:d32x8 flat[%1]:a64" : "=rw"(raw) : "rw"(ptr));
    __builtin_memcpy(&v, &raw, 32);
#else
    __builtin_memcpy(&v, ptr, 32);
#endif
    return v;
}

inline sycl::uint8 lsc_load_uc_uc_u8(const void* ptr) {
    sycl::uint8 v;
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(8)));
    Raw raw;
    asm volatile("lsc_load.ugm.uc.uc (M1, 16) %0:d32x8 flat[%1]:a64" : "=rw"(raw) : "rw"(ptr));
    __builtin_memcpy(&v, &raw, 32);
#else
    __builtin_memcpy(&v, ptr, 32);
#endif
    return v;
}

inline sycl::uint8 lsc_load_uc_ca_u8(const void* ptr) {
    sycl::uint8 v;
#ifdef __SYCL_DEVICE_ONLY__
    using Raw = uint32_t __attribute__((ext_vector_type(8)));
    Raw raw;
    asm volatile("lsc_load.ugm.uc.ca (M1, 16) %0:d32x8 flat[%1]:a64" : "=rw"(raw) : "rw"(ptr));
    __builtin_memcpy(&v, &raw, 32);
#else
    __builtin_memcpy(&v, ptr, 32);
#endif
    return v;
}

// Keep L3 write-combining (L1UC_L3WB) for strided 1-byte UE8M0 scale stores.
inline void lsc_store_uc_wb_byte(uint8_t* ptr, uint8_t v) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
    __builtin_IB_lsc_store_global_uchar_from_uint((__attribute__((opencl_global)) uint8_t*)ptr, 0, uint32_t(v), kDispatchLscStccL1UcL3Wb);
#else
    *ptr = v;
#endif
}
// BF16: bf16 x bf16. W4A8: e4m3 tokens x prepacked e2m1 weights. MXFP4: e2m1 tokens x
// MXFP4-prepacked e2m1 weights. Both scaled types use UE8M0 per-32 scales.
template <gg::GreedyDtype Dtype, int NarrowN = 0, bool QuantD = false>
struct Tiles {
    using Traits = gg::GreedyTraits<Dtype>;
    static constexpr int kNormalN = Traits::NormalN / 2;
    static constexpr int kMidN = Traits::MidN / 2;
    static constexpr int kTinyN = gp::kTinyN / 2;
    static constexpr bool kQuantReg = QuantD && Dtype == gg::GreedyDtype::MXFP4;
    template <int M, int N, bool Tiny>
    using Policy = typename gg::GateUpPolicy<Dtype, M, N, Traits::TileK, Tiny, NarrowN>::type;
    using T32 = Policy<32, kTinyN, true>;
    // QuantD (W4A8): an 8-row Tiny tile splits 2 subgroup rows below one 8-row MMA atom, so run it as 32.
    using T8 = std::conditional_t<QuantD && !kQuantReg, T32, Policy<8, kTinyN, true>>;
    using T64 = Policy<64, kTinyN, true>;
    using T128 = Policy<128, kTinyN, true>;
    using N32 = Policy<32, kNormalN, true>;
    using N192 = Policy<192, kNormalN, false>;
    using N256 = Policy<256, kNormalN, false>;
    using M192 = Policy<192, kMidN, false>;
    using M256 = Policy<256, kMidN, false>;
    using M320 = Policy<320, kMidN, false>;
    static constexpr int kThreads = N192::Threads;
    static_assert(kThreads == T8::Threads && kThreads == T32::Threads && kThreads == T64::Threads && kThreads == T128::Threads &&
                  kThreads == N32::Threads && kThreads == N256::Threads && kThreads == M192::Threads && kThreads == M256::Threads &&
                  kThreads == M320::Threads);

    template <class P>
    static constexpr int tile_elems() {
        using TS = typename P::TileShape;
        return int(cute::size<0>(TS{})) * int(cute::size<1>(TS{}));
    }

    static constexpr int kQuantSlmElems = kQuantReg ? 2 * gg::kGateUpQuantScratch
        : QuantD ? cute::max(cute::max(cute::max(tile_elems<N32>(), tile_elems<N192>()), cute::max(tile_elems<N256>(), tile_elems<M192>())),
                             cute::max(cute::max(tile_elems<M256>(), tile_elems<M320>()),
                                       cute::max(tile_elems<T32>(), cute::max(tile_elems<T64>(), tile_elems<T128>()))))
                 : 1;
    static_assert(size_t(kQuantSlmElems) * 2 <= 192 * 1024, "QuantD staging tile must leave SLM for the plan");
};

// Half-width MXFP4 prefill geometry (HalfN=64, 16 subgroups / 256 threads, 2 WGs per XeCore),
// mirroring launch_gate_up_half<MXFP4, SILU, Clamp, 64, QuantD>.
template <bool QuantD, int HalfN = 64>
struct HalfTiles {
    using Traits = gg::GreedyTraits<gg::GreedyDtype::MXFP4>;
    static constexpr int kK = Traits::TileK;
    static constexpr int kNormalN = HalfN;
    static constexpr int kMidN = HalfN;
    static constexpr int kTinyN = gp::kTinyN / 4;
    static constexpr int kAtomN = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 8, gp::kTinyN, kK, true>::AtomN;
    static constexpr int kWideSGN = QuantD ? HalfN / 32 : 4;
    static constexpr int kWideSGM = 16 / kWideSGN;
    static constexpr int kTinySGN = QuantD ? kTinyN / 32 : (kTinyN / kAtomN < 16 ? kTinyN / kAtomN : 16);
    static constexpr int kTinySGM = 16 / kTinySGN;
    static constexpr int kN32SGN = kNormalN / kAtomN < 16 ? kNormalN / kAtomN : 16;
    static constexpr int kN32SGM = 16 / kN32SGN;

    using T32 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 32, kTinyN, kK, true, kTinySGM, kTinySGN>;
    using T8 = T32;
    using T64 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 64, kTinyN, kK, true, kTinySGM, kTinySGN>;
    using T128 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 128, kTinyN, kK, true, kTinySGM, kTinySGN>;
    using N32 = std::conditional_t<QuantD,
                                   gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 64, kNormalN, kK, true, 8, kNormalN / 32>,
                                   gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 32, kNormalN, kK, true, kN32SGM, kN32SGN>>;
    using N192 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 192, kNormalN, kK, false, kWideSGM, kWideSGN>;
    using N256 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 256, kNormalN, kK, false, kWideSGM, kWideSGN>;
    using M192 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 192, kMidN, kK, false, kWideSGM, kWideSGN>;
    using M256 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 256, kMidN, kK, false, kWideSGM, kWideSGN>;
    using M320 = gg::GreedyTilePolicy<gg::GreedyDtype::MXFP4, 320, kMidN, kK, false, kWideSGM, kWideSGN>;
    static constexpr int kThreads = N192::Threads;
    static_assert(kThreads == 256 && kThreads == T8::Threads && kThreads == T32::Threads && kThreads == T64::Threads &&
                  kThreads == T128::Threads && kThreads == N32::Threads && kThreads == N256::Threads && kThreads == M192::Threads &&
                  kThreads == M256::Threads && kThreads == M320::Threads);

    static constexpr int kQuantSlmRows = cute::max(cute::max(320 / kWideSGM, 256 / kWideSGM), cute::max(128 / kTinySGM, 64 / 8));
    static constexpr size_t kQuantSlmElems = QuantD ? size_t(16) * kQuantSlmRows * 32 : 1;
};

inline gg::GateUpArguments gate_up_args(const DispatchGemmParams& p) {
    gg::GateUpArguments args{};
    args.a = p.post_tokens;
    args.sa = p.post_sf;
    args.b = p.weights;
    args.sb = p.weights_sf;
    args.d = p.output;
    args.d_scale = p.output_sf;
    args.counts = p.counts;
    args.n = p.intermediate;
    args.k = p.hidden;
    args.b_k = p.hidden;
    args.groups = p.experts;
    args.total_rows = p.rows;
    args.tile_counter = reinterpret_cast<int32_t*>(p.workspace + p.layout.tile_counter);
    args.dynamic_scheduler = true;
    args.quant_large = p.quant_large;
    args.activation = gg::MoEActivationKind::Silu;
    args.clamp_limit = p.activation_clamp;
    return args;
}

template <gg::GreedyDtype Dtype>
class DispatchOnlyKernel {
    static constexpr bool kScaled = Dtype != gg::GreedyDtype::BF16;
    static constexpr int kElemsPerChunk = Dtype == gg::GreedyDtype::MXFP4 ? 32 : kScaled ? 16 : 8;
    DispatchGemmParams p_;

    void copy_owner(int row, int lane) const {
        const int peer = p_.indices[2 * row];
        const int source_row = p_.indices[2 * row + 1];
        const int chunks = p_.hidden / kElemsPerChunk;
        const uint8_t* source_bytes = reinterpret_cast<const uint8_t*>(p_.peer_ptrs[peer]) + int64_t(source_row) * chunks * 16;
        const int scale_k = kScaled ? p_.hidden / 32 : 0;
        const uint8_t* source_sf =
            kScaled ? reinterpret_cast<const uint8_t*>(p_.peer_sf_ptrs[peer]) + int64_t(source_row) * scale_k : nullptr;

        if ((chunks & 1) == 0 && ((reinterpret_cast<uintptr_t>(source_bytes) & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(p_.post_tokens) & 31) == 0)) {
            const int u8_chunks = chunks >> 1;
            const auto* src_u8 = reinterpret_cast<const sycl::uint8*>(source_bytes);
            auto* dst_base_u8 = static_cast<sycl::uint8*>(p_.post_tokens);
            constexpr int kTile = 4;
            for (int base = lane; base < u8_chunks; base += 16 * kTile) {
                sycl::uint8 values[kTile];
                uint8_t s0[kTile];
                uint8_t s1[kTile];
#pragma unroll
                for (int u = 0; u < kTile; ++u) {
                    const int idx = base + u * 16;
                    if (idx < u8_chunks) {
                        values[u] = lsc_load_ca_ca_u8(src_u8 + idx);
                        if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
                            s0[u] = source_sf[2 * idx];
                            s1[u] = source_sf[2 * idx + 1];
                        } else if constexpr (kScaled) {
                            s0[u] = source_sf[idx];
                        }
                    }
                }
                for (int dst = row, next = p_.dup_list[row];; dst = next, next = p_.dup_next[dst]) {
                    auto* dst_row = dst_base_u8 + int64_t(dst) * u8_chunks + base;
#pragma unroll
                    for (int u = 0; u < kTile; ++u) {
                        if (base + u * 16 < u8_chunks)
                            lsc_store_uc_uc_u8(dst_row + u * 16, values[u]);
                    }
                    if constexpr (kScaled) {
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        uint8_t* sf_dst = p_.post_sf + offset;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            const int idx = base + u * 16;
                            if (idx < u8_chunks) {
                                if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx) * pitch, s0[u]);
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx + 1) * pitch, s1[u]);
                                } else {
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(idx) * pitch, s0[u]);
                                }
                            }
                        }
                    }
                    if (next < 0)
                        break;
                }
            }
            return;
        }

        const auto* source = reinterpret_cast<const sycl::int4*>(source_bytes);
        auto* dst_base = static_cast<sycl::int4*>(p_.post_tokens);
        constexpr int kTile = 5;
        for (int base = lane; base < chunks; base += 16 * kTile) {
            sycl::int4 values[kTile];
            uint8_t svals[kTile];
            const bool do_scales = kScaled && (base < scale_k);
#pragma unroll
            for (int u = 0; u < kTile; ++u) {
                if (base + u * 16 < chunks)
                    values[u] = source[base + u * 16];
                if constexpr (kScaled) {
                    if (do_scales && base + u * 16 < scale_k)
                        svals[u] = source_sf[base + u * 16];
                }
            }
            for (int dst = row, next = p_.dup_list[row];; dst = next, next = p_.dup_next[dst]) {
                auto* dst_row = dst_base + int64_t(dst) * chunks + base;
#pragma unroll
                for (int u = 0; u < kTile; ++u) {
                    if (base + u * 16 < chunks)
                        lsc_store_uc_uc_u4(dst_row + u * 16, values[u]);
                }
                if constexpr (kScaled) {
                    if (do_scales) {
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        uint8_t* sf_dst = p_.post_sf + offset + int64_t(base) * pitch;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            if (base + u * 16 < scale_k)
                                lsc_store_uc_wb_byte(sf_dst + int64_t(u * 16) * pitch, svals[u]);
                        }
                    }
                }
                if (next < 0)
                    break;
            }
        }
    }

public:
    static constexpr int kDispatchTeams = 16;
    static constexpr int kThreads = kDispatchTeams * 16;

    explicit DispatchOnlyKernel(DispatchGemmParams p) : p_(p) {}

    void operator()(sycl::nd_item<3> item) const {
        const int local = int(item.get_local_linear_id());
        const int sg_id = local >> 4;
        const int lane = local & 15;
        const int owners = p_.owner_rows[0];
        const int team_id = int(item.get_group_linear_id()) * kDispatchTeams + sg_id;
        const int total_teams = p_.workers * kDispatchTeams;
        for (int idx = team_id; idx < owners; idx += total_teams) {
            copy_owner(p_.owner_rows[1 + idx], lane);
        }
    }
};

template <gg::GreedyDtype Dtype>
void launch_dispatch_only_impl(DispatchGemmParams p, sycl::queue& queue) {
    using Kernel = DispatchOnlyKernel<Dtype>;
    namespace oneapi = sycl::ext::oneapi::experimental;
    const oneapi::properties properties{oneapi::sub_group_size<16>};
    queue.submit([&](sycl::handler& handler) {
        handler.parallel_for(sycl::nd_range<3>({1, 1, size_t(p.workers) * Kernel::kThreads}, {1, 1, size_t(Kernel::kThreads)}),
                             properties,
                             [=](sycl::nd_item<3> item) {
                                 Kernel kernel(p);
                                 kernel(item);
                             });
    });
}

// Clamp is a template parameter so the unclamped kernel carries no clamped GEMM path (codegen / registers).
template <gg::GreedyDtype Dtype, bool Clamp, int NarrowN = 0, bool QuantD = false, bool QuantLarge = false, bool Half = false>
class DispatchGateUp {
    using T = std::conditional_t<Half, HalfTiles<QuantD, 64>, Tiles<Dtype, NarrowN, QuantD>>;
    using Traits = typename T::Traits;
    static constexpr bool kScaled = Dtype != gg::GreedyDtype::BF16;
    // 16-byte chunks per token row: BF16 is 2 bytes per element, FP8 one, FP4 half.
    static constexpr int kElemsPerChunk = Dtype == gg::GreedyDtype::MXFP4 ? 32 : kScaled ? 16 : 8;
    DispatchGemmParams p_;
    gg::GateUpArguments args_;
    int epoch_;

    int32_t* counter(int64_t offset) const { return reinterpret_cast<int32_t*>(p_.workspace + offset); }

    void copy_owner(int row, int lane) const {
        const int peer = p_.indices[2 * row];
        const int source_row = p_.indices[2 * row + 1];
        const int chunks = p_.hidden / kElemsPerChunk;
        const uint8_t* source_bytes = reinterpret_cast<const uint8_t*>(p_.peer_ptrs[peer]) + int64_t(source_row) * chunks * 16;
        const int scale_k = kScaled ? p_.hidden / 32 : 0;
        const uint8_t* source_sf =
            kScaled ? reinterpret_cast<const uint8_t*>(p_.peer_sf_ptrs[peer]) + int64_t(source_row) * scale_k : nullptr;

        if ((chunks & 1) == 0 && ((reinterpret_cast<uintptr_t>(source_bytes) & 31) == 0) &&
            ((reinterpret_cast<uintptr_t>(p_.post_tokens) & 31) == 0)) {
            const int u8_chunks = chunks >> 1;
            const auto* src_u8 = reinterpret_cast<const sycl::uint8*>(source_bytes);
            auto* dst_base_u8 = static_cast<sycl::uint8*>(p_.post_tokens);
            constexpr int kTile = 5;
            for (int base = lane; base < u8_chunks; base += 16 * kTile) {
                sycl::uint8 vals[kTile];
                uint16_t s01[kTile];
                uint8_t s0[kTile];
#pragma unroll
                for (int u = 0; u < kTile; ++u) {
                    const int idx = base + u * 16;
                    if (idx < u8_chunks) {
                        vals[u] = lsc_load_ca_ca_u8(src_u8 + idx);
                        if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
                            s01[u] = reinterpret_cast<const uint16_t*>(source_sf)[idx];
                        } else if constexpr (kScaled) {
                            s0[u] = source_sf[idx];
                        }
                    }
                }
                for (int dst = row, next = p_.dup_list[row];; dst = next, next = p_.dup_next[dst]) {
                    auto* dst_row = dst_base_u8 + int64_t(dst) * u8_chunks + base;
#pragma unroll
                    for (int u = 0; u < kTile; ++u) {
                        if (base + u * 16 < u8_chunks) {
                            if (p_.dispatch_wgs > 0)
                                lsc_store_uc_wb_u8(dst_row + u * 16, vals[u]);
                            else
                                lsc_store_uc_uc_u8(dst_row + u * 16, vals[u]);
                        }
                    }
                    if constexpr (kScaled) {
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        uint8_t* sf_dst = p_.post_sf + offset;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            const int idx = base + u * 16;
                            if (idx < u8_chunks) {
                                if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx) * pitch, static_cast<uint8_t>(s01[u] & 0xFFu));
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx + 1) * pitch, static_cast<uint8_t>(s01[u] >> 8));
                                } else {
                                    lsc_store_uc_wb_byte(sf_dst + int64_t(idx) * pitch, s0[u]);
                                }
                            }
                        }
                    }
                    if (next < 0)
                        break;
                }
            }
            return;
        }

        const auto* source = reinterpret_cast<const sycl::int4*>(source_bytes);
        auto* dst_base = static_cast<sycl::int4*>(p_.post_tokens);
        for (int idx = lane; idx < chunks; idx += 16) {
            const sycl::int4 val = source[idx];
            const uint8_t sval = (kScaled && idx < scale_k) ? source_sf[idx] : uint8_t(0);
            for (int dst = row, next = p_.dup_list[row];; dst = next, next = p_.dup_next[dst]) {
                lsc_store_uc_uc_u4(dst_base + int64_t(dst) * chunks + idx, val);
                if constexpr (kScaled) {
                    if (idx < scale_k) {
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        lsc_store_uc_wb_byte(p_.post_sf + offset + int64_t(idx) * pitch, sval);
                    }
                }
                if (next < 0)
                    break;
            }
        }
    }

    // Issue PCIe reads for two owners back-to-back before storing either, doubling in-flight
    // PCIe read concurrency per subgroup for MXFP4 rows fitting in a single kTile=5 pass.
    void copy_two_owners(int row0, int row1, int lane) const {
        if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
            const int chunks = p_.hidden / kElemsPerChunk;
            const int u8_chunks = chunks >> 1;
            constexpr int kTile = 5;
            if ((chunks & 1) == 0 && u8_chunks <= 16 * kTile && ((reinterpret_cast<uintptr_t>(p_.post_tokens) & 31) == 0)) {
                const int peer0 = p_.indices[2 * row0];
                const int src_row0 = p_.indices[2 * row0 + 1];
                const int peer1 = p_.indices[2 * row1];
                const int src_row1 = p_.indices[2 * row1 + 1];
                const uint8_t* src_bytes0 = reinterpret_cast<const uint8_t*>(p_.peer_ptrs[peer0]) + int64_t(src_row0) * chunks * 16;
                const uint8_t* src_bytes1 = reinterpret_cast<const uint8_t*>(p_.peer_ptrs[peer1]) + int64_t(src_row1) * chunks * 16;
                if (((reinterpret_cast<uintptr_t>(src_bytes0) & 31) == 0) && ((reinterpret_cast<uintptr_t>(src_bytes1) & 31) == 0)) {
                    const int scale_k = p_.hidden / 32;
                    const uint16_t* sf0 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(p_.peer_sf_ptrs[peer0]) +
                                                                            int64_t(src_row0) * scale_k);
                    const uint16_t* sf1 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(p_.peer_sf_ptrs[peer1]) +
                                                                            int64_t(src_row1) * scale_k);
                    const auto* src_u8_0 = reinterpret_cast<const sycl::uint8*>(src_bytes0);
                    const auto* src_u8_1 = reinterpret_cast<const sycl::uint8*>(src_bytes1);
                    auto* dst_base_u8 = static_cast<sycl::uint8*>(p_.post_tokens);

                    sycl::uint8 vals0[kTile], vals1[kTile];
                    uint16_t s01_0[kTile], s01_1[kTile];
#pragma unroll
                    for (int u = 0; u < kTile; ++u) {
                        const int idx = lane + u * 16;
                        if (idx < u8_chunks) {
                            vals0[u] = lsc_load_ca_ca_u8(src_u8_0 + idx);
                            s01_0[u] = sf0[idx];
                        }
                    }
#pragma unroll
                    for (int u = 0; u < kTile; ++u) {
                        const int idx = lane + u * 16;
                        if (idx < u8_chunks) {
                            vals1[u] = lsc_load_ca_ca_u8(src_u8_1 + idx);
                            s01_1[u] = sf1[idx];
                        }
                    }
                    for (int dst = row0, next = p_.dup_list[row0];; dst = next, next = p_.dup_next[dst]) {
                        auto* dst_row = dst_base_u8 + int64_t(dst) * u8_chunks + lane;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            if (lane + u * 16 < u8_chunks)
                                lsc_store_uc_wb_u8(dst_row + u * 16, vals0[u]);
                        }
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        uint8_t* sf_dst = p_.post_sf + offset;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            const int idx = lane + u * 16;
                            if (idx < u8_chunks) {
                                lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx) * pitch, static_cast<uint8_t>(s01_0[u] & 0xFFu));
                                lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx + 1) * pitch, static_cast<uint8_t>(s01_0[u] >> 8));
                            }
                        }
                        if (next < 0)
                            break;
                    }
                    for (int dst = row1, next = p_.dup_list[row1];; dst = next, next = p_.dup_next[dst]) {
                        auto* dst_row = dst_base_u8 + int64_t(dst) * u8_chunks + lane;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            if (lane + u * 16 < u8_chunks)
                                lsc_store_uc_wb_u8(dst_row + u * 16, vals1[u]);
                        }
                        const int64_t offset = p_.sf_index[2 * dst];
                        const int64_t pitch = p_.sf_index[2 * dst + 1];
                        uint8_t* sf_dst = p_.post_sf + offset;
#pragma unroll
                        for (int u = 0; u < kTile; ++u) {
                            const int idx = lane + u * 16;
                            if (idx < u8_chunks) {
                                lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx) * pitch, static_cast<uint8_t>(s01_1[u] & 0xFFu));
                                lsc_store_uc_wb_byte(sf_dst + int64_t(2 * idx + 1) * pitch, static_cast<uint8_t>(s01_1[u] >> 8));
                            }
                        }
                        if (next < 0)
                            break;
                    }
                    return;
                }
            }
        }
        copy_owner(row0, lane);
        copy_owner(row1, lane);
    }

    void publish_owner(int row) const {
        int next = p_.dup_list[row];
        while (true) {
            const int block = row / p_.block_m;
            Atomic filled(counter(p_.layout.arrivals)[block]);
            if (filled.fetch_add(1, sycl::memory_order::relaxed) == p_.block_need[block] - 1) {
                filled.store(0, sycl::memory_order::relaxed);
                Atomic ready(counter(p_.layout.ready)[block]);
                ready.store(epoch_ + 1, sycl::memory_order::release);
            }
            if (next < 0)
                break;
            row = next;
            next = p_.dup_next[row];
        }
    }

    void dispatch(sycl::nd_item<3> item, int32_t* shared) const {
        const int local = int(item.get_local_linear_id());
        const int sg = local >> 4;
        const int lane = local & 15;
        constexpr int teams = T::kThreads / 16;
        // owner_rows[0] holds the owner count written by the routing kernel; rows start at [1].
        const int owners = p_.owner_rows[0];
        if (p_.dispatch_wgs == 0) {
            const int team_id = int(item.get_group_linear_id()) * teams + sg;
            const int total_teams = p_.workers * teams;
            for (int index = team_id; index < owners; index += total_teams) {
                copy_owner(p_.owner_rows[1 + index], lane);
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            item.barrier(sycl::access::fence_space::local_space);
            if (local == 0) {
                Atomic done(*counter(p_.layout.dispatch_done));
                done.fetch_add(1, sycl::memory_order::release);
                while (done.load(sycl::memory_order::acquire) < p_.workers) {
                }
            }
            item.barrier(sycl::access::fence_space::local_space);
            return;
        }
        int sub = 1;
        int local_done = 0;
        while (true) {
            const int claim_size = teams * sub;
            if (local == 0) {
                Atomic next(*counter(p_.layout.dispatch_counter));
                shared[0] = next.fetch_add(claim_size, sycl::memory_order::relaxed);
            }
            item.barrier(sycl::access::fence_space::local_space);
            const int first = shared[0];
            if (first >= owners) {
                item.barrier(sycl::access::fence_space::local_space);
                break;
            }
            for (int k = 0; k < sub; k += 2) {
                const int idx0 = first + k * teams + sg;
                const int idx1 = (k + 1 < sub) ? (first + (k + 1) * teams + sg) : owners;
                if (idx1 < owners) {
                    copy_two_owners(p_.owner_rows[1 + idx0], p_.owner_rows[1 + idx1], lane);
                } else if (idx0 < owners) {
                    copy_owner(p_.owner_rows[1 + idx0], lane);
                }
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::group_barrier(item.get_sub_group());
            if (lane == 0) {
                for (int k = 0; k < sub; ++k) {
                    const int index = first + k * teams + sg;
                    if (index < owners)
                        publish_owner(p_.owner_rows[1 + index]);
                }
            }
            if (local == 0)
                local_done += sycl::min(claim_size, owners - first);
            item.barrier(sycl::access::fence_space::local_space);
            sub = 2;
        }
        if (local == 0 && local_done > 0) {
            Atomic done(*counter(p_.layout.dispatch_done));
            done.fetch_add(local_done, sycl::memory_order::release);
        }
    }

    void wait_blocks_ready(int b0, int b1, int owners, sycl::nd_item<3> item, int32_t* shared, bool& all_dispatched) const {
        if (item.get_local_linear_id() == 0) {
            for (int block = b0; block <= b1; ++block) {
                Atomic signal(counter(p_.layout.ready)[block]);
                while (signal.load(sycl::memory_order::acquire) != epoch_ + 1) {
                }
            }
            Atomic done(*counter(p_.layout.dispatch_done));
            shared[0] = (done.load(sycl::memory_order::acquire) >= owners) ? 2 : 1;
        }
        item.barrier(sycl::access::fence_space::local_space);
        if (shared[0] == 2)
            all_dispatched = true;
        item.barrier(sycl::access::fence_space::local_space);
    }

    template <class Tile, bool SkipDead = false>
    void tile(gp::Work work, uint16_t* qslm) const {
        gg::gate_up_tile<Tile, gg::MoEActivationType::SILU, Clamp, Half, QuantD, SkipDead>(args_, work, qslm);
    }

    void finish(sycl::nd_item<3> item) const {
        item.barrier(sycl::access::fence_space::global_and_local);
        if (item.get_local_linear_id() != 0)
            return;
        Atomic exits(*counter(p_.layout.exits));
        if (exits.fetch_add(1, sycl::memory_order::acq_rel) == p_.workers - 1) {
            Atomic dispatch_counter(*counter(p_.layout.dispatch_counter));
            Atomic dispatch_done(*counter(p_.layout.dispatch_done));
            Atomic tile_counter(*counter(p_.layout.tile_counter));
            dispatch_counter.store(0, sycl::memory_order::relaxed);
            dispatch_done.store(0, sycl::memory_order::relaxed);
            tile_counter.store(0, sycl::memory_order::relaxed);
            exits.store(0, sycl::memory_order::relaxed);
            Atomic epoch(*counter(p_.layout.epoch));
            epoch.store(epoch_ + 1, sycl::memory_order::release);
        }
    }

public:
    static constexpr int kThreads = T::kThreads;
    static constexpr size_t kQuantSlmElems = T::kQuantSlmElems;

    DispatchGateUp(DispatchGemmParams p, gg::GateUpArguments args) : p_(p), args_(args) {}

    void operator()(sycl::nd_item<3> item, int32_t* shared, char* storage, gp::TileClaim claim, uint16_t* qslm) {
        Atomic epoch(*counter(p_.layout.epoch));
        epoch_ = epoch.load(sycl::memory_order::acquire);
        const int worker = item.get_group_linear_id();
        if (p_.dispatch_wgs == 0 || worker >= p_.workers - p_.dispatch_wgs)
            dispatch(item, shared);
        const int owners = p_.owner_rows[0];
        bool all_dispatched = (p_.dispatch_wgs == 0);
        constexpr bool kWideSkipDead = !Half && QuantLarge;
        const gp::MidWindow window = args_.k >= Traits::MinK ? gp::MidWindow{128, Traits::MidMax} : gp::MidWindow{};
        auto plan = gp::plan_storage(storage, p_.experts);
        gp::build_plan<T::kMidN, T::kNormalN, T::kTinyN>(plan, args_.counts, p_.experts, args_.n, window, item);
        const int gemm_workers = p_.dispatch_wgs > 0 ? (p_.workers - p_.dispatch_wgs) : p_.workers;
        gp::Scheduler<T::kMidN, T::kNormalN, false, T::kTinyN> scheduler(
            plan, args_.counts, p_.experts, args_.n, window, worker, gemm_workers, false);
        int64_t linear = (p_.dispatch_wgs > 0 && worker >= gemm_workers)
            ? gp::advance_tile(item, 0, args_.tile_counter, gemm_workers, true, claim)
            : scheduler.first_tile();
        for (;;) {
            const auto work = scheduler.work_at(linear);
            if (!work.valid())
                break;
            if (!all_dispatched) {
                const int64_t row = work.row_offset + work.tile.offset;
                const int rows = sycl::min(work.tile.height, work.rows - work.tile.offset);
                const int b0 = int(row / p_.block_m);
                const int b1 = int((row + rows - 1) / p_.block_m);
                wait_blocks_ready(b0, b1, owners, item, shared, all_dispatched);
            }
            switch (work.tile.bucket) {
                case gp::Bucket::Tiny8:
                    tile<typename T::T8>(work, qslm);
                    break;
                case gp::Bucket::Tiny32:
                    tile<typename T::T32>(work, qslm);
                    break;
                case gp::Bucket::Tiny64:
                    tile<typename T::T64>(work, qslm);
                    break;
                case gp::Bucket::Tiny128:
                    tile<typename T::T128>(work, qslm);
                    break;
                case gp::Bucket::Normal32:
                    tile<typename T::N32>(work, qslm);
                    break;
                case gp::Bucket::Normal192:
                    tile<typename T::N192, kWideSkipDead>(work, qslm);
                    break;
                case gp::Bucket::Normal256:
                    tile<typename T::N256, kWideSkipDead>(work, qslm);
                    break;
                case gp::Bucket::Mid192:
                    tile<typename T::M192, kWideSkipDead>(work, qslm);
                    break;
                case gp::Bucket::Mid256:
                    tile<typename T::M256, kWideSkipDead>(work, qslm);
                    break;
                case gp::Bucket::Mid320:
                    tile<typename T::M320, kWideSkipDead>(work, qslm);
                    break;
            }
            linear = gp::advance_tile(item, linear, args_.tile_counter, gemm_workers, true, claim);
        }
        finish(item);
    }
};

template <gg::GreedyDtype Dtype, bool Clamp, int NarrowN = 0, bool QuantD = false, bool QuantLarge = false, bool Half = false>
void launch_fused_impl(DispatchGemmParams p, sycl::queue& queue) {
    if constexpr (Half) {
        p.workers *= 2;       // Half-width prefill runs 2 WGs per XeCore.
        p.dispatch_wgs *= 2;  // Keep the same XeCore share dedicated to dispatch.
    }
    using Kernel = DispatchGateUp<Dtype, Clamp, NarrowN, QuantD, QuantLarge, Half>;
    constexpr int kThreads = Kernel::kThreads;
    constexpr size_t kQuantSlmElems = Kernel::kQuantSlmElems;
    const auto args = gate_up_args(p);
    namespace oneapi = sycl::ext::oneapi::experimental;
    const oneapi::properties properties{oneapi::sub_group_size<16>, VLLM_GRF_PROP(VLLM_GRF_SIZE)};
    queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<char, 1> plan(sycl::range<1>(gp::plan_bytes(p.experts)), handler);
        sycl::local_accessor<int32_t, 1> shared(sycl::range<1>(2), handler);
        sycl::local_accessor<int32_t, 1> claims(sycl::range<1>(2), handler);
        sycl::local_accessor<uint16_t, 1> quant_storage(sycl::range<1>(kQuantSlmElems), handler);
        handler.parallel_for(
            sycl::nd_range<3>({1, 1, size_t(p.workers) * kThreads}, {1, 1, size_t(kThreads)}), properties, [=](sycl::nd_item<3> item) {
                uint16_t* qslm = nullptr;
                if constexpr (QuantD) {
                    qslm = quant_storage.template get_multi_ptr<sycl::access::decorated::no>().get();
                    if constexpr (Half) {
                        qslm += int(item.get_sub_group().get_group_linear_id()) * (HalfTiles<true, 64>::kQuantSlmRows * 32);
                    }
                }
                Kernel kernel(p, args);
                kernel(item,
                       shared.get_multi_ptr<sycl::access::decorated::no>().get(),
                       plan.get_multi_ptr<sycl::access::decorated::no>().get(),
                       gp::TileClaim(claims, item),
                       qslm);
            });
    });
}

template <gg::GreedyDtype Dtype, bool Clamp>
void launch_fused_clamp(DispatchGemmParams p, sycl::queue& queue) {
    if constexpr (Dtype == gg::GreedyDtype::MXFP4) {
        const bool aligned = ((int64_t(p.hidden) + 31) / 32) % 16 == 0 && (reinterpret_cast<uintptr_t>(p.post_sf) & 63) == 0 &&
            (reinterpret_cast<uintptr_t>(p.weights_sf) & 63) == 0;
        const bool half = !p.dispatch_only && aligned && p.intermediate % 64 == 0 && p.intermediate % 128 != 0 &&
            int64_t(p.routed_rows) >= int64_t(p.experts) * gp::kTinyMaxRows;
        if (p.output_sf != nullptr) {
            if (half && (reinterpret_cast<uintptr_t>(p.output) & 15) == 0) {
                return launch_fused_impl<Dtype, Clamp, 0, true, false, true>(p, queue);
            }
            if constexpr (!Clamp) {
                TORCH_CHECK((reinterpret_cast<uintptr_t>(p.output) & 63) == 0,
                            "fused MXFP4 gate/up output quantization on the general kernel needs a 64-byte aligned output");
                if (p.quant_large) {
                    return launch_fused_impl<Dtype, false, 0, true, true, false>(p, queue);
                }
                return launch_fused_impl<Dtype, false, 0, true, false, false>(p, queue);
            }
            TORCH_CHECK(false,
                        "fused MXFP4 gate/up output quantization with clamp needs the half-width prefill kernel: "
                        "(H/32) % 16 == 0, 64-byte aligned scales, inter % 64 == 0 and inter % 128 != 0, "
                        "routed_rows >= experts * 128 and 16-byte aligned output");
        }
        if (half) {
            return launch_fused_impl<Dtype, Clamp, 0, false, false, true>(p, queue);
        }
        return launch_fused_impl<Dtype, Clamp, 0, false, false, false>(p, queue);
    } else if constexpr (Dtype == gg::GreedyDtype::W4A8) {
        if (p.output_sf != nullptr) {
            TORCH_CHECK(p.intermediate % 32 == 0 && (reinterpret_cast<uintptr_t>(p.output) & 15) == 0,
                        "fused MXFP8 gate/up output quantization needs inter % 32 == 0 and a 16-byte aligned output");
            return launch_fused_impl<Dtype, Clamp, 0, true, false, false>(p, queue);
        }
        return launch_fused_impl<Dtype, Clamp, 0, false, false, false>(p, queue);
    } else {
        TORCH_CHECK(p.output_sf == nullptr, "fused gate/up output quantization is only supported for MXFP4 and W4A8");
        if (!p.dispatch_only && p.intermediate <= 64) {
            return launch_fused_impl<Dtype, Clamp, 64, false, false, false>(p, queue);
        }
        if (!p.dispatch_only && p.intermediate <= 128) {
            return launch_fused_impl<Dtype, Clamp, 128, false, false, false>(p, queue);
        }
        return launch_fused_impl<Dtype, Clamp, 0, false, false, false>(p, queue);
    }
}

template <gg::GreedyDtype Dtype>
void launch_fused(DispatchGemmParams p, sycl::queue& queue) {
    if (p.dispatch_only) {
        launch_dispatch_only_impl<Dtype>(p, queue);
        return;
    }
    if (p.activation_clamp > 0.0f)
        launch_fused_clamp<Dtype, true>(p, queue);
    else
        launch_fused_clamp<Dtype, false>(p, queue);
}

}  // namespace deep_ep::dispatch_gemm
