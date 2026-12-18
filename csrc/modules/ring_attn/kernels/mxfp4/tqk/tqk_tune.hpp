// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Compile-time defaults for the transposed-QK MXFP4 FMHA, tuned for SKU4.
// Override individual settings with -D.
#pragma once

// Query rows per work-group of the prepared (ring) route: 128, 256 or 512 (sub-groups of 16 rows).
#ifndef TQK_QTILE
#define TQK_QTILE 256
#endif
// Query rows per work-group on SKU4 (device 0x674f / 0x6751) when TQK_DEVICE_SELECT is 1.
#ifndef TQK_SKU4_QTILE
#define TQK_SKU4_QTILE 128
#endif
// K / V^T prefetch depth in panels (the prologue prefetches this many; the loop keeps it ahead).
#ifndef TQK_STAGES
#define TQK_STAGES 4
#endif
// Tile scheduler: heads per group = TQK_GROUP_MB MiB / (Skv x 136 B) of quantized K/V, so a group stays in the LLC.
#ifndef TQK_GROUP_MB
#define TQK_GROUP_MB 8
#endif
// Tile scheduler: below this many heads per group the tile order stays head-major.
#ifndef TQK_MIN_GROUP
#define TQK_MIN_GROUP 4
#endif
// PV placement: 0 = PV of panel a deferred to step b as same-accumulator pairs; 1 = each step its own
// den + PV after the next panel's QK; 2 = each step its own den + PV before the next QK.
#ifndef TQK_PV_ORDER
#define TQK_PV_ORDER 0
#endif
// PV placement on SKU4 when TQK_DEVICE_SELECT is 1 (values as TQK_PV_ORDER).
#ifndef TQK_SKU4_PV_ORDER
#define TQK_SKU4_PV_ORDER 1
#endif
// 1: O rescale with SIMD32 multiplies (half the instructions of the rescale branch).
#ifndef TQK_RESCALE32
#define TQK_RESCALE32 1
#endif
// First-wave phase offset: GT ticks per K panel by which the second resident work-group of an Xe-core starts later
// (sage_v3_tqk_kernel.hpp tqk_phase_delay); 0 = off.
#ifndef TQK_DELAY_PER_PANEL
#define TQK_DELAY_PER_PANEL 330
#endif
// Phase offset spread: first-wave rank r of R work-groups per Xe-core starts r x SPREAD / R x TQK_DELAY_PER_PANEL
// ticks per K panel late.
#ifndef TQK_DELAY_SPREAD
#define TQK_DELAY_SPREAD 2
#endif
// 1: on SKU4 use TQK_SKU4_QTILE / TQK_SKU4_PV_ORDER, other devices keep TQK_QTILE / TQK_PV_ORDER
// (attention_tqk.hpp tqk_prepared_into); 0: TQK_QTILE / TQK_PV_ORDER everywhere.
#ifndef TQK_DEVICE_SELECT
#define TQK_DEVICE_SELECT 1
#endif
// 1: the merge (Accumulate) and LSE-writing epilogues also store from the mainloop's lane = row layout
// (store_rows_m), skipping the hand-off to the F2 accumulator layout and the 2D-block epilogue; 0: only the plain
// BF16 no-LSE round stores rows directly. Same arithmetic per element.
#ifndef TQK_ROWS_EPI
#define TQK_ROWS_EPI 1
#endif
// Fused Q quantize (first round): 1 = each lane quantizes its own Q row in the kernel and the mainloop takes the
// codes / scales from registers; 0 = the work-group quantizes its Q tile, fences and re-loads it with 2D block loads.
#ifndef TQK_FUSE_Q_REGS
#define TQK_FUSE_Q_REGS 1
#endif
