// SPDX-License-Identifier: Apache-2.0
#pragma once

// Namespace-suffix mechanism used to compile the shared quant sources
// (fp8_quant.cpp / mxfp4_quant.cpp / cache.cpp) twice:
//
//   * once into the _C extension with the ASM path DISABLED  -> fallback impl
//   * once into libquant_asm_xe3.so with the ASM path ENABLED -> Xe3p asm impl
//
#ifndef VLLM_QUANT_NS
#define VLLM_QUANT_NS vllm_quant_fallback
#endif

// SYCL names a kernel by its functor type, so the two builds also need
// distinct kernel namespaces or only the first registered image would run.
#if defined(VLLM_QUANT_KERNEL_NS)
// deepsymm: predefined so these kernels never share SYCL kernel names with a vllm-xpu-kernels build in-process.
#elif defined(VLLM_QUANT_ASM_BUILD)
#define VLLM_QUANT_KERNEL_NS quant_kernels_asm
#else
#define VLLM_QUANT_KERNEL_NS quant_kernels_fallback
#endif
