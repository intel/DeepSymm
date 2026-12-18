#pragma once

// The kernel property that selects 512 registers per thread was spelled
// `grf_size` in DPC++ before 2026.3 and is spelled `maximum_registers` from
// 2026.3 on. They are distinct properties (`PropKind::GRFSize` vs
// `PropKind::MaximumRegisters`) and are mutually exclusive, so only one of them
// can be passed per launch.
//
// The newer toolchain accepts the legacy `grf_size` but can generate different
// code. Keep the version check in sync with setup.py's device-link policy
// so the compile and link stages use the same toolchain boundary.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260300
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#define DEEPSYMM_GRF_PROP(N) sycl::ext::intel::experimental::maximum_registers<N>
#else
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DEEPSYMM_GRF_PROP(N) sycl::ext::intel::experimental::grf_size<N>
#endif
