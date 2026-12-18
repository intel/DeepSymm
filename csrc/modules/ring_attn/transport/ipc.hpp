#pragma once

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>

#include <optional>
#include <cstdint>
#include <tuple>

#include "../namespace_config.h"

namespace FLASH_NAMESPACE {

namespace ring_attn {

std::tuple<at::Tensor, at::Tensor> fmha_round_impl(const at::Tensor& q,
                                                   const at::Tensor& k,
                                                   const at::Tensor& v,
                                                   std::optional<at::Tensor> out_,
                                                   std::optional<at::Tensor> lse_,
                                                   std::optional<double> softmax_scale_,
                                                   bool causal,
                                                   int64_t valid_kv_len);

std::tuple<at::Tensor, int64_t> ipc_get_handle_impl(const at::Tensor& src);

uint64_t ipc_open_peer_impl(int64_t device_index, const at::Tensor& handle_blob);

void ipc_close_peer_impl(int64_t device_index, const at::Tensor& handle_blob);

uint64_t ipc_p2p_copy_from_peer_ptr_impl(at::Tensor& dst, uint64_t peer_src, int64_t nbytes, bool non_blocking);

uint64_t ipc_p2p_copy_to_peer_ptr_impl(const at::Tensor& src, uint64_t peer_dst, int64_t nbytes, bool non_blocking);

void ipc_p2p_copy_wait_impl(uint64_t pending_copy);

void bind_ipc_control(pybind11::module_& module);

}  // namespace ring_attn

std::tuple<at::Tensor, at::Tensor> ring_attn_fmha_round(const at::Tensor& q,
                                                        const at::Tensor& k,
                                                        const at::Tensor& v,
                                                        std::optional<at::Tensor> out_,
                                                        std::optional<at::Tensor> lse_,
                                                        std::optional<double> softmax_scale_,
                                                        bool causal,
                                                        int64_t valid_kv_len);

std::tuple<at::Tensor, int64_t> ring_attn_ipc_get_handle(const at::Tensor& src);

uint64_t ring_attn_ipc_open_peer(int64_t device_index, const at::Tensor& handle_blob);

void ring_attn_ipc_close_peer(int64_t device_index, const at::Tensor& handle_blob);

uint64_t ring_attn_ipc_p2p_copy_from_peer_ptr(at::Tensor& dst, uint64_t peer_src, int64_t nbytes, bool non_blocking);

uint64_t ring_attn_ipc_p2p_copy_to_peer_ptr(const at::Tensor& src, uint64_t peer_dst, int64_t nbytes, bool non_blocking);

void ring_attn_ipc_p2p_copy_wait(uint64_t pending_copy);

}  // namespace FLASH_NAMESPACE
