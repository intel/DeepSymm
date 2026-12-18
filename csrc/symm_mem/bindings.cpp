#include "bindings.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "IPCSymmetricMemory.hpp"
#ifdef DEEPSYMM_USE_INTERNODE
#include "ISHMEMSymmetricMemory.hpp"
#endif
#include "SymmetricMemory.hpp"

namespace py = pybind11;

namespace deep_symm {

// Definition of the factory declared in SymmetricMemory.hpp.
SymmetricMemoryPtr create_symmetric_memory(const std::string& kind) {
    if (kind == "ipc") {
        return std::make_shared<IPCSymmetricMemory>();
    }
#ifdef DEEPSYMM_USE_INTERNODE
    if (kind == "ishmem") {
        return std::make_shared<ISHMEMSymmetricMemory>();
    }
#endif
    throw std::runtime_error("Unknown symmetric memory kind: " + kind);
}

void bind_symmetric_memory(py::module_& m) {
    py::enum_<SymmMemoryKind>(m, "SymmMemoryKind").value("IPC", SymmMemoryKind::IPC).value("ISHMEM", SymmMemoryKind::ISHMEM);

    py::class_<SymmInitParams>(m, "SymmInitParams")
        .def(py::init<>())
        .def_readwrite("device_idx", &SymmInitParams::device_idx)
        .def_readwrite("rank", &SymmInitParams::rank)
        .def_readwrite("world_size", &SymmInitParams::world_size)
        .def_readwrite("process_name", &SymmInitParams::process_name)
        .def_readwrite("group_name", &SymmInitParams::group_name);

    py::class_<SymmInfo>(m, "SymmInfo")
        .def_readonly("kind", &SymmInfo::kind)
        .def_readonly("process_name", &SymmInfo::process_name)
        .def_readonly("rank", &SymmInfo::rank)
        .def_readonly("world_size", &SymmInfo::world_size)
        .def_readonly("total_bytes", &SymmInfo::total_bytes);

    py::class_<SymmAllocation>(m, "SymmAllocation")
        .def_property_readonly("local_ptr", [](const SymmAllocation& a) { return reinterpret_cast<uintptr_t>(a.local_ptr); })
        .def_readonly("size_bytes", &SymmAllocation::size_bytes);

    py::class_<SymmExchange>(m, "SymmExchange")
        .def_property_readonly("peer_ptrs",
                               [](const SymmExchange& e) {
                                   std::vector<uintptr_t> ptrs;
                                   ptrs.reserve(e.peer_ptrs.size());
                                   for (auto* p : e.peer_ptrs) {
                                       ptrs.push_back(reinterpret_cast<uintptr_t>(p));
                                   }
                                   return ptrs;
                               })
        .def_property_readonly("signal_ptrs", [](const SymmExchange& e) {
            std::vector<uintptr_t> ptrs;
            ptrs.reserve(e.signal_ptrs.size());
            for (auto* p : e.signal_ptrs) {
                ptrs.push_back(reinterpret_cast<uintptr_t>(p));
            }
            return ptrs;
        });

    py::class_<SymmetricMemory, SymmetricMemoryPtr>(m, "SymmetricMemory")
        .def("kind", &SymmetricMemory::kind)
        .def("kind_name", &SymmetricMemory::kind_name)
        .def("init", &SymmetricMemory::init, py::arg("params"))
        .def("finalize", &SymmetricMemory::finalize)
        .def("alloc", &SymmetricMemory::alloc, py::arg("size_bytes"))
        .def("exchange", &SymmetricMemory::exchange, py::arg("allocation"))
        .def("free", &SymmetricMemory::free, py::arg("allocation"))
        .def("info", &SymmetricMemory::info)
        .def("supports_native_symm", &SymmetricMemory::supports_native_symm)
        .def(
            "get_sym_ptr",
            [](const SymmetricMemory& self, uintptr_t ptr, int dst_rank_idx) {
                return reinterpret_cast<uintptr_t>(self.get_sym_ptr(reinterpret_cast<void*>(ptr), dst_rank_idx));
            },
            py::arg("ptr"),
            py::arg("dst_rank_idx"));

    py::class_<IPCSymmetricMemory, SymmetricMemory, std::shared_ptr<IPCSymmetricMemory>>(m, "IPCSymmetricMemory").def(py::init<>());

#ifdef DEEPSYMM_USE_INTERNODE
    py::class_<ISHMEMSymmetricMemory, SymmetricMemory, std::shared_ptr<ISHMEMSymmetricMemory>>(m, "ISHMEMSymmetricMemory")
        .def(py::init<>());
#endif

    m.def(
        "create_symmetric_memory",
        [](const std::string& kind) -> SymmetricMemoryPtr { return create_symmetric_memory(kind); },
        py::arg("kind"));

    m.def("get_available_backends", []() {
        std::vector<std::string> backends;
        backends.emplace_back("ipc");
#ifdef DEEPSYMM_USE_INTERNODE
        backends.emplace_back("ishmem");
#endif
        return backends;
    });

    m.def("get_preferred_backend", []() -> std::string { return "ipc"; });

    m.def(
        "get_or_create_symmetric_memory",
        [](const std::string& kind, const SymmInitParams& params, size_t min_size_bytes) -> SymmetricMemoryPtr {
            return get_or_create_symmetric_memory(kind, params, min_size_bytes);
        },
        py::arg("kind"),
        py::arg("params"),
        py::arg("min_size_bytes") = 0);
}

}  // namespace deep_symm
