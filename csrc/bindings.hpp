#pragma once

#include <pybind11/pybind11.h>

namespace deep_symm {

/// Register all module-level pybind11 bindings (async_tp, moe_tp, etc.)
/// into the given module. Call from PYBIND11_MODULE when ready.
void register_module_bindings(pybind11::module_& m);

/// Register symmetric memory bindings.
void bind_symmetric_memory(pybind11::module_& m);

}  // namespace deep_symm
