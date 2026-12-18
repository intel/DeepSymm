#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "modules/ring_attn/ops.hpp"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    FLASH_NAMESPACE::ring_attn::bind_ipc_control(m);
    m.def("ring_attn_fmha_round", &FLASH_NAMESPACE::attn_bf16_ring_round);
    m.def("ring_attn_fp8_round", &FLASH_NAMESPACE::attn_fp8_ring_round);
    m.def("quantize_fp8", &FLASH_NAMESPACE::quantize_fp8);
    m.def("quantize_fp8_into", &FLASH_NAMESPACE::quantize_fp8_into);
    m.def("attn_fp8_prepare", &FLASH_NAMESPACE::quantize_fp8);
    m.def("attn_fp8_prepare_into", &FLASH_NAMESPACE::quantize_fp8_into);
    m.def("attn_fp8_mixed", &FLASH_NAMESPACE::attn_fp8_mixed_fwd);
    m.def("quantize_fp8_mixed",
          &FLASH_NAMESPACE::quantize_fp8_mixed,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    m.def("quantize_fp8_mixed_into",
          &FLASH_NAMESPACE::quantize_fp8_mixed_into,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("kv_outputs"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    // Legacy quantization-only aliases; prefer quantize_* in new code.
    m.def("attn_fp8_mixed_prepare",
          &FLASH_NAMESPACE::quantize_fp8_mixed,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    m.def("attn_fp8_mixed_prepare_into",
          &FLASH_NAMESPACE::quantize_fp8_mixed_into,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("kv_outputs"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    m.def("quantize_fp8_mixed_hmt",
          &FLASH_NAMESPACE::quantize_fp8_mixed_hmt,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    m.def("quantize_fp8_mixed_hmt_into",
          &FLASH_NAMESPACE::quantize_fp8_mixed_hmt_into,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("kv_outputs"),
          py::arg("nhd"),
          py::arg("valid_kv_len") = -1);
    // Attention-only: consumes packed quantized tensors and scales.
    m.def("attn_fp8_mixed_from_quantized", &FLASH_NAMESPACE::attn_fp8_mixed_from_prepared);
    m.def("attn_fp8_mixed_from_prepared",  // Compatibility alias.
          &FLASH_NAMESPACE::attn_fp8_mixed_from_prepared);
    m.def("attn_mxfp4", &FLASH_NAMESPACE::attn_mxfp4_fwd);
    m.def("quantize_mxfp4", &FLASH_NAMESPACE::quantize_mxfp4);
    m.def("quantize_mxfp4_into", &FLASH_NAMESPACE::quantize_mxfp4_into);
    m.def("quantize_mxfp4_hmt", &FLASH_NAMESPACE::quantize_mxfp4_hmt);
    m.def("quantize_mxfp4_hmt_into", &FLASH_NAMESPACE::quantize_mxfp4_hmt_into);
    // Legacy quantization-only aliases; prefer quantize_* in new code.
    m.def("attn_mxfp4_prepare", &FLASH_NAMESPACE::quantize_mxfp4);
    m.def("attn_mxfp4_prepare_into", &FLASH_NAMESPACE::quantize_mxfp4_into);
    // Attention-only: consumes packed quantized tensors and scales.
    m.def("attn_mxfp4_from_quantized", &FLASH_NAMESPACE::attn_mxfp4_from_prepared);
    m.def("attn_mxfp4_from_prepared",  // Compatibility alias.
          &FLASH_NAMESPACE::attn_mxfp4_from_prepared);
    // deepklox PR #995 port (panel format + transposed-QK kernel).
    m.def("mxfp4_tqk_format", &FLASH_NAMESPACE::mxfp4_tqk_format);
    m.def("quantize_mxfp4_tqk", &FLASH_NAMESPACE::quantize_mxfp4_tqk);
    m.def("quantize_mxfp4_tqk_into", &FLASH_NAMESPACE::quantize_mxfp4_tqk_into);
    m.def("attn_mxfp4_tqk_from_prepared", &FLASH_NAMESPACE::attn_mxfp4_tqk_from_prepared);
    m.def("quantize_mxfp4_tqk_kv_into", &FLASH_NAMESPACE::quantize_mxfp4_tqk_kv_into);
    m.def("attn_mxfp4_tqk_from_prepared_fuse_q", &FLASH_NAMESPACE::attn_mxfp4_tqk_from_prepared_fuse_q);
    m.def("sage_v2", &FLASH_NAMESPACE::attn_mxfp8_fwd);
    m.def("sage_v2_from_prepared", &FLASH_NAMESPACE::attn_mxfp8_from_prepared);
    m.def("attn_mxfp8", &FLASH_NAMESPACE::attn_mxfp8_fwd, "Deprecated compatibility alias; prefer sage_v2.");
    m.def("quantize_mxfp8",
          &FLASH_NAMESPACE::quantize_mxfp8,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("nhd"),
          py::arg("valid_kv_len"),
          py::arg("smooth_v"),
          py::arg("rot_signs"),
          py::arg("rot_mask"),
          py::arg("kv_outputs") = std::vector<at::Tensor>{});
    m.def("quantize_mxfp8_into",
          &FLASH_NAMESPACE::quantize_mxfp8_into,
          "Deprecated compatibility wrapper; prefer quantize_mxfp8(..., kv_outputs=...).");
    m.def("set_mxfp8_qk_fast_path", &FLASH_NAMESPACE::set_mxfp8_qk_fast_path);
    m.def("set_mxfp8_v_fast_path", &FLASH_NAMESPACE::set_mxfp8_v_fast_path);
    m.def("attn_mxfp8_prepare", &FLASH_NAMESPACE::quantize_mxfp8);
    m.def("attn_mxfp8_prepare_into", &FLASH_NAMESPACE::quantize_mxfp8_into);
    m.def("attn_mxfp8_from_quantized", &FLASH_NAMESPACE::attn_mxfp8_from_prepared);
    m.def("attn_mxfp8_from_prepared", &FLASH_NAMESPACE::attn_mxfp8_from_prepared);
    // Per-head hybrid attention: BF16 outlier heads + quantized main heads.
    m.def("attn_phhybrid",
          &FLASH_NAMESPACE::attn_phhybrid_fwd,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("nhd"),
          py::arg("outlier_heads"),
          py::arg("main_head_method"),
          py::arg("dynamic_ratio") = -1.0,
          py::arg("dynamic_kmin") = 2,
          py::arg("dynamic_kmax") = 8,
          py::arg("fp8_scale_mode") = "per_head",
          py::arg("outlier_mode") = "k",
          py::arg("fallback_backend") = "mxfp8",
          py::arg("fallback_smooth_v") = true,
          py::arg("fallback_rot_signs") = py::none(),
          py::arg("fallback_rot_mask") = py::none(),
          py::arg("hmt") = false);
    m.def("attn_phhybrid_ring_round",
          &FLASH_NAMESPACE::phhybrid_ring_round,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("out") = py::none(),
          py::arg("lse") = py::none(),
          py::arg("softmax_scale") = py::none(),
          py::arg("nhd") = false,
          py::arg("outlier_heads") = 1,
          py::arg("main_head_method") = "fp8",
          py::arg("dynamic_ratio") = -1.0,
          py::arg("dynamic_kmin") = 2,
          py::arg("dynamic_kmax") = 8,
          py::arg("fp8_scale_mode") = "per_head",
          py::arg("outlier_mode") = "k",
          py::arg("fallback_backend") = "mxfp8",
          py::arg("fallback_smooth_v") = true,
          py::arg("fallback_rot_signs") = py::none(),
          py::arg("fallback_rot_mask") = py::none(),
          py::arg("valid_kv_len") = -1,
          py::arg("hmt") = false);
    m.def("ring_attn_ipc_get_handle", &FLASH_NAMESPACE::ring_attn::ipc_get_handle_impl);
    m.def("ring_attn_ipc_open_peer", &FLASH_NAMESPACE::ring_attn::ipc_open_peer_impl);
    m.def("ring_attn_ipc_close_peer", &FLASH_NAMESPACE::ring_attn::ipc_close_peer_impl, py::call_guard<py::gil_scoped_release>());
    m.def("ring_attn_ipc_p2p_copy_from_peer_ptr",
          &FLASH_NAMESPACE::ring_attn::ipc_p2p_copy_from_peer_ptr_impl,
          py::call_guard<py::gil_scoped_release>());
    m.def("ring_attn_ipc_p2p_copy_to_peer_ptr",
          &FLASH_NAMESPACE::ring_attn::ipc_p2p_copy_to_peer_ptr_impl,
          py::call_guard<py::gil_scoped_release>());
    m.def("ring_attn_ipc_p2p_copy_wait", &FLASH_NAMESPACE::ring_attn::ipc_p2p_copy_wait_impl, py::call_guard<py::gil_scoped_release>());
}
