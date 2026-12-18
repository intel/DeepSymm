#pragma once

#include <sycl/sycl.hpp>

#ifndef SYCL_EXTERNAL
#define SYCL_EXTERNAL
#endif

// todo: consider abstracting named barrier usage for better portability across different backends and check requirements for sycl
// path SPIR-V NamedBarrier builtins (`cl_khr_subgroup_named_barrier`), reused from the legacy `csrc/modules/moe_ep/api.hpp` NOTES:
//   - Must be declared at global scope, IGC resolves them by their exact global mangled names
//     (the link-time "undefined function" warnings are expected)
//   - `named_barrier_init(count)` takes the number of participating sub-groups (not work-items)
//   - IGC requires the handle to be a plain SSA local of the function calling `work_group_named_barrier`,
//     so keep `named_barrier_init` and `work_group_named_barrier` in the same (inlined) function
#if defined(__SYCL_DEVICE_ONLY__) and defined(__SPIR__)
struct __namedBarrier;
extern SYCL_EXTERNAL __namedBarrier __attribute__((opencl_local)) * named_barrier_init(int count);
extern SYCL_EXTERNAL void work_group_named_barrier(__namedBarrier __attribute__((opencl_local)) *, unsigned int);
#endif

namespace deep_symm::ep_v2 {

// Memory-fence flags accepted by `work_group_named_barrier` (`CLK_LOCAL_MEM_FENCE` / `CLK_GLOBAL_MEM_FENCE`)
constexpr unsigned int kNamedBarrierLocalFence = 0x1;
constexpr unsigned int kNamedBarrierLocalGlobalFence = 0x3;

}  // namespace deep_symm::ep_v2
