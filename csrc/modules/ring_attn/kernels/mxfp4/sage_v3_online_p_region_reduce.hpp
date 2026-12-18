/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

namespace sage_v3_online_p_mxfp4 {
struct FusedRegionSubgroupMax2 {
    CUTE_DEVICE static void reduce(float& value0, float& value1) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
        asm("{\n"
            ".decl A v_type=G type=F num_elts=16 alias=<%0,0>\n"
            ".decl B v_type=G type=F num_elts=16 alias=<%1,0>\n"
            ".decl X v_type=G type=F num_elts=16 align=wordx32\n"
            ".decl Y v_type=G type=F num_elts=16 align=wordx32\n"
            "max (M1_NM,8) X(0,0)<1> A(0,0)<8;8,1> A(0,8)<8;8,1>\n"
            "max (M1_NM,8) Y(0,0)<1> B(0,0)<8;8,1> B(0,8)<8;8,1>\n"
            "max (M1_NM,4) X(0,0)<1> X(0,0)<4;4,1> X(0,4)<4;4,1>\n"
            "max (M1_NM,4) Y(0,0)<1> Y(0,0)<4;4,1> Y(0,4)<4;4,1>\n"
            "max (M1_NM,2) X(0,0)<1> X(0,0)<2;2,1> X(0,2)<2;2,1>\n"
            "max (M1_NM,2) Y(0,0)<1> Y(0,0)<2;2,1> Y(0,2)<2;2,1>\n"
            "max (M1_NM,1) X(0,0)<1> X(0,0)<0;1,0> X(0,1)<0;1,0>\n"
            "max (M1_NM,1) Y(0,0)<1> Y(0,0)<0;1,0> Y(0,1)<0;1,0>\n"
            "mov (M1_NM,16) A(0,0)<1> X(0,0)<0;1,0>\n"
            "mov (M1_NM,16) B(0,0)<1> Y(0,0)<0;1,0>\n"
            "}\n"
            : "+rw"(value0), "+rw"(value1));
#else
        CUTE_INVALID_CONTROL_PATH("FusedRegionSubgroupMax2 requires Intel Xe SYCL device target");
#endif
    }
};
}  // namespace sage_v3_online_p_mxfp4
