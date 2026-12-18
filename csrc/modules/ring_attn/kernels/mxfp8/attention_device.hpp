/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SageAttention V2 MXFP8 FMHA launch helpers for DeepSymm.
 **************************************************************************************************/
#pragma once

#include "namespace_config.h"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cute/util/compat/launch.hpp"
#include "attention_mainloop.hpp"
#include "attention_kernel.hpp"
#include "attention_epilogue.hpp"

namespace sycl_mxfp8 {

constexpr int kHeadDim = 128;
constexpr int kGroupSize = 32;
constexpr int kSequenceAlignment = 64;

template <class FMHAKernel>
void launch_fmha(sycl::queue& queue, typename FMHAKernel::Params const& params) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    auto const block = FMHAKernel::get_block_shape();
    auto const grid = FMHAKernel::get_grid_shape(params);
    compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(FMHAKernel::SharedStorageSize)};
    compat::experimental::kernel_properties kernel_props{syclex::sub_group_size<cute::intel::sg_size>, intelex::grf_size<512>};
    compat::experimental::launch_policy policy{
        compat::dim3(grid.x, grid.y, grid.z), compat::dim3(block.x, block.y, block.z), launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel, false>(policy, queue, params);
}

}  // namespace sycl_mxfp8
