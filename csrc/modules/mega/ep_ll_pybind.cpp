#include <torch/extension.h>

#include "ep_combine.hpp"
#include "ep_dispatch.hpp"
#include "mega_routing.hpp"
#include "quantize.hpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_l2_acts",
          &deep_ep::mega_moe::quantize_l2_acts,
          py::arg("input"),
          py::arg("desc"),
          py::arg("output"),
          py::arg("scales"),
          py::arg("fp4"));
    auto routing = m.def_submodule("routing");
    routing.def("scratch_numel", &deep_ep::mega_routing::scratch_numel);
    routing.def("route",
                &deep_ep::mega_routing::route,
                py::arg("peers"),
                py::arg("scratch"),
                py::arg("desc"),
                py::arg("indices"),
                py::arg("owner_rows"),
                py::arg("dup_list"),
                py::arg("dup_next"),
                py::arg("block_need"),
                py::arg("rank"),
                py::arg("tokens"),
                py::arg("topk"),
                py::arg("topk_offset"),
                py::arg("flags_offset"),
                py::arg("block_m"),
                py::arg("scale_k"),
                py::arg("tag"),
                py::arg("sf_index") = py::none(),
                py::arg("weights_offset") = 0,
                py::arg("row_weights") = py::none(),
                py::arg("scale_desc") = py::none(),
                py::arg("active_tokens") = 0,
                py::arg("row_slot") = py::none(),
                py::arg("slot_hits") = py::none(),
                py::arg("slot_row_indices") = py::none());
    auto ep = m.def_submodule("ep_dispatch");
    ep.def("dispatch_ll",
           &deep_ep::mega_moe::ep_dispatch_ll,
           py::arg("peers"),
           py::arg("x"),
           py::arg("x_sf"),
           py::arg("topk_idx"),
           py::arg("rank"),
           py::arg("experts_per_rank"),
           py::arg("groups"),
           py::arg("data_offset"),
           py::arg("sf_offset"),
           py::arg("tag"),
           py::arg("direct") = false,
           py::arg("topk_offset") = -1,
           py::arg("topk_weights") = py::none(),
           py::arg("weights_offset") = -1,
           py::arg("meta_offset") = -1,
           py::arg("counters") = py::none(),
           py::arg("capacity") = -1);
    ep.def("dispatch_copy",
           &deep_ep::mega_moe::ep_dispatch_copy,
           py::arg("recv"),
           py::arg("recv_sf"),
           py::arg("x"),
           py::arg("x_sf"),
           py::arg("index"),
           py::arg("output"),
           py::arg("output_sf"));
    ep.def("local_permute",
           &deep_ep::mega_moe::ep_local_permute,
           py::arg("x"),
           py::arg("x_sf"),
           py::arg("scatter"),
           py::arg("output"),
           py::arg("output_sf"),
           py::arg("recv") = py::none(),
           py::arg("recv_sf") = py::none(),
           py::arg("index") = py::none());
    auto combine = m.def_submodule("ep_combine");
    combine.def("local_unpermute", &deep_ep::mega_moe::ep_local_unpermute);
    combine.def("combine_ll",
                &deep_ep::mega_moe::ep_combine_ll,
                py::arg("peers"),
                py::arg("input"),
                py::arg("output"),
                py::arg("rank"),
                py::arg("groups"),
                py::arg("data_offset"),
                py::arg("tag"),
                py::arg("recv_idx"),
                py::arg("routes"),
                py::arg("local_experts"),
                py::arg("direct") = false,
                py::arg("compact_rows") = py::none(),
                py::arg("bias0") = py::none(),
                py::arg("bias1") = py::none(),
                py::arg("active_rows") = py::none());
}
