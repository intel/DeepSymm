#pragma once

#include <pybind11/pybind11.h>

namespace deep_symm {

void bind_symmetric_memory(pybind11::module_& m);

}  // namespace deep_symm
