#include "bindings.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#ifdef DEEP_SYMM_ENABLE_ASYNC_TP
#include "modules/async_tp/AllgatherGemmOps.hpp"
#endif
#include "modules/moe_tp/ops.hpp"

namespace py = pybind11;

namespace deep_symm {

void register_module_bindings(py::module_& m) {
#ifdef DEEP_SYMM_ENABLE_ASYNC_TP
    // =======================================================================
    // Async TP ops
    // =======================================================================
    m.def("fused_all_gather_matmul",
          &::c10d::symmetric_memory::fused_all_gather_matmul_xpu,
          py::arg("A_shard"),
          py::arg("Bs"),
          py::arg("gather_dim"),
          py::arg("group_name"),
          py::arg("return_A") = false);

    m.def("fused_matmul_reduce_scatter",
          &::c10d::symmetric_memory::fused_matmul_reduce_scatter_xpu,
          py::arg("A"),
          py::arg("B"),
          py::arg("reduce_op"),
          py::arg("scatter_dim"),
          py::arg("group_name"));
#endif

    // =======================================================================
    // MoE TP ops — local permute / allgather permute
    // =======================================================================
    m.def("local_permute_copy_",
          &::local_permute_copy_,
          py::arg("src_hidden"),
          py::arg("scatter_idx"),
          py::arg("remote_token_offset"),
          py::arg("remap_hidden_states"));

    m.def("allgather_permute",
          &::allgather_permute,
          py::arg("rank_buffers_ptr"),
          py::arg("scatter_idx"),
          py::arg("remap_hidden_states"),
          py::arg("rank"),
          py::arg("world_size"),
          py::arg("weights_rank_ptrs"),
          py::arg("global_topk_weights"),
          py::arg("topk_storage_stride"),
          py::arg("scale_rank_ptrs") = std::nullopt,
          py::arg("global_scale") = std::nullopt,
          py::arg("permuted_scale") = std::nullopt,
          py::arg("scale_cols") = 0);

    m.def("allgather", &::allgather, py::arg("rank_buffers_ptr"), py::arg("output"), py::arg("rank"), py::arg("world_size"));

    // =======================================================================
    // MoE TP ops — unpermute / reduce scatter
    // =======================================================================
    m.def("local_unpermute_copy_",
          &::local_unpermute_copy_,
          py::arg("expert_output"),
          py::arg("scatter_idx"),
          py::arg("topk_weights"),
          py::arg("token_offset"),
          py::arg("token_count"),
          py::arg("output"));

    m.def("local_unpermute_copy_v2",
          &::local_unpermute_copy_v2,
          py::arg("expert_output"),
          py::arg("scatter_idx"),
          py::arg("global_topk_idx"),
          py::arg("rows_per_expert"),
          py::arg("topk_weights"),
          py::arg("token_offset"),
          py::arg("token_count"),
          py::arg("output"));

    m.def("unpermute_reduce_scatter",
          &::unpermute_reduce_scatter,
          py::arg("rank_buffers_ptr"),
          py::arg("scatter_idx"),
          py::arg("topk_weights"),
          py::arg("output"),
          py::arg("rank"),
          py::arg("world_size"));

    m.def("sum_reduction", &::sum_reduction, py::arg("recv_buf"), py::arg("output"), py::arg("rank"), py::arg("world_size"));

    m.def("reduce_scatter_sum",
          &::reduce_scatter_sum,
          py::arg("rank_buffers_ptr"),
          py::arg("output"),
          py::arg("rank"),
          py::arg("world_size"));
}

}  // namespace deep_symm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    deep_symm::bind_symmetric_memory(m);
    deep_symm::register_module_bindings(m);

    // Re-export symbols from the standalone CRI-only ring attention extension
    // when available so callers importing deep_symm_cpp directly stay compatible.
    try {
        py::module_ ring_mod = py::module_::import("deep_symm_ring_attn_cpp");
        py::dict ring_dict = ring_mod.attr("__dict__");
        for (auto item : ring_dict) {
            std::string key = py::str(item.first);
            if (key.rfind("__", 0) != 0 && !py::hasattr(m, key.c_str())) {
                m.attr(key.c_str()) = item.second;
            }
        }
    } catch (const py::error_already_set&) {
        // Optional extension: not present on non-CRI builds or when ring attn is disabled.
    }
}
