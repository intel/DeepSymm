// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Forward kernel and tile scheduler for dense, non-causal transposed-QK attention.
// Uses one work-group per tile and expects batch 1, no GQA, and quantized Q/K/V
// with UE8M0 group scales.
#pragma once

#include "cutlass/cutlass.h"
#include "tqk_tune.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "sage_v3_tqk_epilogue.hpp"
#include "sage_v3_tqk_quant.hpp" // QuantizeQkRowsFunctor (fused Q quantize)
#include "../sageattn_v3_pure_kernel.hpp" // PureFMHAProblemShape

namespace cutlass::fmha::kernel {

using namespace cute;

// Tile scheduler of the dense pure FMHA (batch 1, no GQA), one work-group per
// tile. Tiles run in groups of `group` heads, Q-tile-major inside a group (Q
// tiles last first), so a wave spreads over several heads' K/V instead of many
// work-groups reading the same panels, while the group's K/V stays resident in
// the LLC. The group holds as many heads as fit kGroupKVBytes of quantized
// K/V; below kMinGroup heads the order stays head-major.
struct TqkGroupedTileScheduler {
  static constexpr double kGroupKVBytes = double(TQK_GROUP_MB) * 1024 * 1024;
  static constexpr int kKVBytesPerRow = 136; // E2M1 K + V codes + UE8M0 scales
  static constexpr int kMinGroup = TQK_MIN_GROUP;
  // All heads' quantized K/V fit the last-level cache: one group, so the WGs
  // in flight store whole rows of an NHD output.
  static constexpr double kAllHeadsKVBytes = 16.0 * 1024 * 1024;

  struct Params {
    dim3 grid;
    int q_tiles;
    int heads;
    int group;
    int xe_cores; // hw_info.sm_count (32 when not queried)
  };
  Params params;
  bool valid_ = true;
  int tile_ = 0; // linear tile index in the grouped order

  CUTLASS_DEVICE
  TqkGroupedTileScheduler(Params const &p) : params(p) {
    tile_ = int(BlockIdxX());
  }

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(ProblemShape const &shape,
                                        KernelHardwareInfo hw_info,
                                        TileShape const &tile_shape) {
    int const q_tiles =
        cute::ceil_div(int(shape.seq_len_qo), int(cute::get<0>(tile_shape)));
    int const heads = shape.num_heads_q;
    double const kv_bytes = double(shape.seq_len_kv) * kKVBytesPerRow;
    int group = int(cute::min(double(heads), kGroupKVBytes / kv_bytes));
    if (group < kMinGroup)
      group = 1;
    if (heads * kv_bytes <= kAllHeadsKVBytes)
      group = heads;
    int const xe_cores = hw_info.sm_count > 0 ? hw_info.sm_count : 32;
    return {dim3(q_tiles * heads, 1, 1), q_tiles, heads, group, xe_cores};
  }

  template <int Num_SGs> static dim3 get_grid_shape(Params const &params) {
    return params.grid;
  }

  CUTLASS_DEVICE bool is_valid() const { return valid_; }

  // Coordinate of linear tile `tile` (q block, 0, head, 0).
  CUTLASS_DEVICE auto coord_of(int tile) const {
    int const g = params.group;
    int const base = tile / (g * params.q_tiles) * g;
    int const r = tile - base * params.q_tiles;
    int const gc = cute::min(g, params.heads - base);
    int const qt = r / gc;
    return cute::make_coord(params.q_tiles - 1 - qt, 0, base + (r - qt * gc),
                            0);
  }
  CUTLASS_DEVICE auto get_block_coord() const { return coord_of(tile_); }

  CUTLASS_DEVICE int divide_head_group(int head_q) const { return head_q; }

  CUTLASS_DEVICE TqkGroupedTileScheduler &operator++() {
    valid_ = false;
    return *this;
  }
};

// Phase offset: the first wave puts work-group i on Xe-core i mod C (C =
// hw_info.sm_count Xe-cores, e.g. 32 on SKU4; 2 resident 512-GRF work-groups of
// 16 sub-groups each), so work-groups C..2C-1 share their XVEs with 0..C-1;
// with tiles of equal length the two run in lockstep and enter epilogue /
// prologue together while the matrix pipe idles. Work-groups C..2C-1 start
// TQK_DELAY_PER_PANEL GT ticks per K panel
// of the round later (a fraction of one tile's time, so it scales with the
// keys); later work-groups inherit the offset of the slot they refill. Timing
// only: results do not depend on it. 0 = off.
CUTLASS_DEVICE void tqk_phase_delay(int ticks) {
#if defined(__SYCL_DEVICE_ONLY__)
  // tsc is read into element 0 only: broadcast it so every lane sees the same
  // value (the loop is sub-group uniform); the trip count is bounded.
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  auto tsc = [&]() {
    uint32_t v = 0;
    asm volatile("{\n.decl L v_type=G type=UD num_elts=1 alias=<%0,0>\n"
                 "mov (M1_NM, 1) L(0,0)<1> %%tsc(0,0)<0;1,0>\n}\n"
                 : "+rw"(v));
    return sycl::select_from_group(sg, v, 0);
  };
  uint32_t const t0 = tsc();
  for (int it = 0; it < (1 << 22); ++it)
    if (uint32_t(tsc() - t0) >= uint32_t(ticks))
      break;
#endif
}
// FuseQ_ = true compiles the fused Q quantize (the first round quantizes its own Q rows) into this instantiation
// only; FuseQ_ = false (the default, every merge round) has the plain Params and body without it.
template <class ProblemShape_, class CollectiveMainloop_,
          class CollectiveEpilogue_, class TileScheduler_, bool FuseQ_ = false>
class TqkXeFMHAFwdKernel {

public:
  using ProblemShape = ProblemShape_;
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ =
      decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK =
      decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV =
      decltype(stride(typename CollectiveMainloop::TensorScaleV{}));
  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;
  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));

  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize =
      is_empty_v<SharedStorage> ? size_t(0) : sizeof(SharedStorage);

  // Operands are the padded HND grids the quantizers write: Q [Sq, D], K / V^T
  // panels, per-head strides in elements.
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ *Q;
    StrideQ dQ;
    const ElementK *K;
    StrideK dK;
    const ElementV *V;
    StrideV dV;
    ElementO *O;
    StrideO dO;
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    int group_size = 32;
  };

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    KernelHardwareInfo hw_info{};
  };

  // Optional fused Q quantize (FuseQ): the first round quantizes the BF16 Q rows of its tile (head head_q, rows
  // blk_q x TileQ ..) into the prepared Q / Q-scale buffers with the standalone quantizer's own row function
  // (QuantizeQkRowsFunctor::quantize_row<0>: same UOS / E2M1 arithmetic, bit-identical output), so later rounds read
  // them as usual. Each (tile, head) belongs to exactly one work-group.
  using FuseQFunctor =
      deep_symm::ring_attn::tqk::QuantizeQkRowsFunctor<ElementQ, ElementScale, false>;

  static constexpr bool FuseQ = FuseQ_;
  // TQK_FUSE_Q_REGS (tqk_tune.hpp): 1 = the fused first round quantizes each lane's Q row before the mainloop and
  // hands the codes / scales over in registers (stores them for later rounds, no fence / barrier / re-load); 0 = the
  // work-group quantizes its tile, fences, waits at a work-group barrier and re-loads it with 2D block loads.
  // FuseQSink: per-group sink of quantize_row that keeps the codes / scale bytes in registers.
  struct FuseQSink {
    static constexpr bool kOn = true;
    uint32_t *words;
    uint8_t *scales;
    bool store;
    CUTLASS_DEVICE void operator()(int b, deep_symm::ring_attn::tqk::QuantU32x4 const &out, uint8_t scale) const {
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j)
        words[4 * b + j] = out[j];
      scales[b] = scale;
    }
  };
  struct ParamsPlain {
    KernelArguments kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
  };
  struct ParamsFuseQ {
    KernelArguments kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
    FuseQFunctor fuse_q{};
  };
  using Params = std::conditional_t<FuseQ, ParamsFuseQ, ParamsPlain>;
  // The lane's Q row, quantized in the kernel before the mainloop's setup; the mainloop copies it.
  struct FuseQPre {
    static constexpr bool kOn = true;
    uint32_t words[16];
    uint8_t sbytes[4];
    CUTLASS_DEVICE void quantize(int, uint32_t (&w)[16], uint8_t (&e)[4], bool) const {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 16; ++i)
        w[i] = words[i];
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i)
        e[i] = sbytes[i];
    }
  };
  struct NoQRegs { // the mainloop's plain Q path (same as its default TqkNoQRegs)
    static constexpr bool kOn = false;
  };
  static Params to_underlying_arguments(Arguments const &args,
                                        void *workspace) {
    return {
        args.kernel,
        CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
        CollectiveEpilogue::to_underlying_arguments(args.epilogue, workspace),
        TileScheduler::to_underlying_arguments(args.kernel.shape, args.hw_info,
                                               TileShapeO{})};
  }

  static bool can_implement(Arguments const &args) {
    return CollectiveMainloop::can_implement(args.mainloop) &&
           CollectiveEpilogue::can_implement(args.epilogue);
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(
        params.scheduler);
  }

  static dim3 get_block_shape() {
    return dim3(SGPerWG::value * intel::sg_size, 1, 1);
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage &shared_storage =
        *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const &s = p.shape;
    TileScheduler tile_scheduler{params.scheduler};

    // FoldPass 1 lists each sub-group whose scores left the folded window
    // under its head (fold_list[head][i] = Q block * SGPerWG + sub-group, i <
    // fold_count[head]). FoldPass 2 (Q quantized without the fold multiplier,
    // the same grid) recomputes them: the work-group of tile (q block i, head
    // h) in the tile scheduler's order takes the entries i * SGPerWG.. of head
    // h, one per sub-group; the sub-groups past the last entry repeat one of
    // the work-group's entries without storing it, so that the whole
    // work-group issues its prefetches.
    constexpr int kFoldPass = CollectiveMainloop::FoldPass;
    int thr_id = int(ThreadIdxX());
    [[maybe_unused]] int fold_q_block = 0, fold_head = 0;
    [[maybe_unused]] bool fold_repeat = false;
    if constexpr (kFoldPass == 2) {
      auto const slot_block = tile_scheduler.get_block_coord();
      int const first = int(get<0>(slot_block)) * SGPerWG::value;
      fold_head = int(get<2>(slot_block));
      int const count = params.mainloop.fold_count[fold_head];
      if (first >= count)
        return;
      int slot = first + thr_id / intel::sg_size;
      fold_repeat = slot >= count;
      if (fold_repeat)
        slot = first + (slot - first) % (count - first);
      int const e =
          params.mainloop
              .fold_list[int64_t(fold_head) * params.scheduler.q_tiles *
                             SGPerWG::value +
                         slot];
      fold_q_block = e / SGPerWG::value;
      thr_id = (e % SGPerWG::value) * intel::sg_size + thr_id % intel::sg_size;
    }
    // FoldPass 1: a head the fold pre-pass flagged is computed by FoldPass 2
    // only (its sub-groups are listed already). Work-group uniform; the
    // barrier ahead of the check keeps pass 1 at its speed.
    if constexpr (kFoldPass == 1) {
      sycl::group_barrier(get_work_group<3>());
      if (params.mainloop
              .fold_skip[int(get<2>(tile_scheduler.get_block_coord()))])
        return;
    }
    // R work-groups share an Xe-core (32 hardware threads of 512 GRF per
    // core): the first-wave work-group b has rank b / C on its core (C = the
    // device's Xe-core count, params.scheduler.xe_cores); ranks 1..R-1 start
    // rank x 2 / R x TQK_DELAY_PER_PANEL ticks per K panel late.
    constexpr int kResident = 32 / SGPerWG::value;
    if constexpr (TQK_DELAY_PER_PANEL > 0 && kFoldPass == 0 && kResident >= 2) {
      int const rank = int(BlockIdxX()) / params.scheduler.xe_cores;
      if (rank >= 1 && rank < kResident)
        tqk_phase_delay(rank * TQK_DELAY_SPREAD * TQK_DELAY_PER_PANEL / kResident *
                       cute::ceil_div(int(s.seq_len_kv),
                                      int(get<1>(TileShapeQK{}))));
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto coord = tile_scheduler.get_block_coord();
      if constexpr (kFoldPass == 2)
        coord = make_coord(fold_q_block, 0, fold_head, 0);
      auto [blk_q, blk_v, head_q, idx_b] = coord; // (Q,V,h,b)
      auto blk_qv = make_coord(blk_q, blk_v);
      int const seq_len_qo = s.seq_len_qo;
      int const seq_len = s.seq_len_kv;
      if (blk_q * get<0>(TileShapeQK{}) >= seq_len_qo)
        continue;
      [[maybe_unused]] std::conditional_t<FuseQ && TQK_FUSE_Q_REGS, FuseQPre, NoQRegs> qpre{};
      if constexpr (FuseQ && TQK_FUSE_Q_REGS) {
        static_assert(kFoldPass == 0, "fused Q quantize: FoldPass 0 only");
        constexpr int kAtomK = CollectiveMainloop::ATOM_K;
        int const sgid = thr_id / intel::sg_size;
        int const row = int(blk_q) * CollectiveMainloop::BLK_Q + (sgid / kAtomK) * CollectiveMainloop::SG_Q +
                        thr_id % intel::sg_size;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 16; ++i)
          qpre.words[i] = 0u;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i)
          qpre.sbytes[i] = 127;
        params.fuse_q.template quantize_row<0, 0, false, FuseQSink>(
            row, int(head_q), nullptr, FuseQSink{qpre.words, qpre.sbytes, sgid % kAtomK == 0});
      }
      if constexpr (FuseQ && !TQK_FUSE_Q_REGS) {
        constexpr int kTileQ = std::decay_t<decltype(get<0>(TileShapeQK{}))>::value;
        constexpr int kThreads = SGPerWG::value * intel::sg_size;
        for (int r = int(ThreadIdxX()); r < kTileQ; r += kThreads)
          params.fuse_q.template quantize_row<0>(int(blk_q) * kTileQ + r,
                                                 int(head_q));
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::work_group);
        sycl::group_barrier(get_work_group<3>());
      }

      // The quantizers write K / V and their scales into storage padded to a
      // whole K panel; the mainloop loads whole panels, so the K / V extents
      // are rounded up to the panel count. The logical seq_len still masks the
      // last panel's scores.
      int const k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int const kv_extent = k_blocks * get<1>(TileShapeQK{});

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, 1, 1);
      auto shape_K = make_shape(kv_extent, s.head_size_qk, 1, 1);
      auto shape_V = make_shape(s.head_size_vo, kv_extent, 1, 1);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, 1, 1);

      // Q / K / V are byte tensors of packed 4-bit elements: select the head by
      // an explicit byte offset.
      auto dcQ = const_cast<ElementQ *>(reinterpret_cast<ElementQ const *>(
          reinterpret_cast<uint8_t const *>(p.Q) +
          int64_t(head_q) * int64_t(get<2>(p.dQ)) * sizeof_bits_v<ElementQ> /
              8));
      auto dcK = const_cast<ElementK *>(reinterpret_cast<ElementK const *>(
          reinterpret_cast<uint8_t const *>(p.K) +
          int64_t(head_q) * int64_t(get<2>(p.dK)) * sizeof_bits_v<ElementK> /
              8));
      auto dcV = const_cast<ElementV *>(reinterpret_cast<ElementV const *>(
          reinterpret_cast<uint8_t const *>(p.V) +
          int64_t(head_q) * int64_t(get<2>(p.dV)) * sizeof_bits_v<ElementV> /
              8));
      auto ptrO = p.O + int64_t(head_q) * int64_t(get<2>(p.dO));

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, p.dQ));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, p.dK));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, p.dV));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, p.dO));

      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      auto O_head = O(_, _, 0, 0);
      bool const direct_o = epilogue.can_store_rows(O_head) && !fold_repeat;
      cutlass::fmha::collective::TqkMainloopHook<CollectiveEpilogue,
                                                 decltype(O_head)>
          panel_hook{&epilogue, O_head, direct_o};
#if TQK_ROWS_EPI
      panel_hook.head_q = int(head_q);
      panel_hook.idx_b = int(idx_b);
#endif

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      auto scale_q = cute::ceil_div(s.head_size_qk, p.group_size);
      auto scale_k = cute::ceil_div(s.head_size_qk, p.group_size);
      int const scale_v = cute::ceil_div(kv_extent, p.group_size);
      auto shape_scale_Q = make_shape(seq_len_qo, scale_q, 1, 1);
      auto shape_scale_K = make_shape(kv_extent, scale_k, 1, 1);
      auto shape_scale_V = make_shape(s.head_size_vo, scale_v, 1, 1);

      auto dcScaleQ =
          const_cast<ElementScale *>(p.scaleQ + head_q * get<2>(p.dScaleQ));
      auto dcScaleK =
          const_cast<ElementScale *>(p.scaleK + head_q * get<2>(p.dScaleK));
      auto dcScaleV =
          const_cast<ElementScale *>(p.scaleV + head_q * get<2>(p.dScaleV));
      Tensor ScaleQ = make_tensor(make_gmem_ptr(dcScaleQ),
                                  make_layout(shape_scale_Q, p.dScaleQ));
      Tensor ScaleK = make_tensor(make_gmem_ptr(dcScaleK),
                                  make_layout(shape_scale_K, p.dScaleK));
      Tensor ScaleV = make_tensor(make_gmem_ptr(dcScaleV),
                                  make_layout(shape_scale_V, p.dScaleV));

#define TQK_MAINLOOP_ARGS                                                      \
  Q(_, _, 0, 0), K(_, _, 0, 0), V(_, _, 0, 0), tArA, tA_max, tA_sum, blk_qv,   \
      k_blocks, thr_id, seq_len, ScaleQ(_, _, 0, 0), ScaleK(_, _, 0, 0),       \
      ScaleV(_, _, 0, 0), panel_hook
      bool run_epilogue = !direct_o && !fold_repeat;
      if constexpr (CollectiveMainloop::Fold) {
        if (mainloop.template operator()<1>(TQK_MAINLOOP_ARGS)) {
          run_epilogue = false;
          if (thr_id % intel::sg_size == 0) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                count(params.mainloop.fold_count[head_q]);
            params.mainloop
                .fold_list[int64_t(head_q) * params.scheduler.q_tiles *
                               SGPerWG::value +
                           count.fetch_add(1)] =
                blk_q * SGPerWG::value + thr_id / intel::sg_size;
          }
        }
      } else if constexpr (FuseQ && TQK_FUSE_Q_REGS) {
        mainloop(TQK_MAINLOOP_ARGS, qpre);
      } else {
        mainloop(TQK_MAINLOOP_ARGS);
      }
#undef TQK_MAINLOOP_ARGS
      if constexpr (!is_empty_v<MainloopSharedStorage> &&
                    !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }

      // The mainloop has stored O itself when direct_o.
      if (run_epilogue) {
        epilogue(O(_, _, 0, 0), tArA, tA_max, tA_sum, blk_qv, thr_id, head_q,
                 idx_b);
      }
    }
  }
};

} // namespace cutlass::fmha::kernel
