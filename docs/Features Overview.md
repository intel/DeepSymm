# DeepSymm API summary

## DeepSymm Expert Parallel (EP v1 style) API (`deep_symm.moe_ep`)

Use scenario:
- Intel XPU/SYCL port of upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT License) for Expert Parallel token dispatch/combine in MoE training and inference.
- Intranode (IPC) and internode (iSHMEM) high-throughput and low-latency communication for expert routing.

Details: [DeepEP.md](DeepEP.md), [intranode_ll_design.md](intranode_ll_design.md), [internode_normal_design.md](internode_normal_design.md), [internode_ll_design.md](internode_ll_design.md)

- `Buffer(group, num_pcie_bytes, num_rdma_bytes, low_latency_mode, explicitly_destroy, enable_shrink, comm)`
  - `Buffer.destroy()`
  - `Buffer.get_dispatch_layout(topk_idx, num_experts, previous_event, async_finish, allocate_on_comm_stream)`
  - `Buffer.dispatch(x, handle, num_tokens_per_rank, ..., config, previous_event, async_finish, allocate_on_comm_stream)`
  - `Buffer.combine(x, handle, topk_weights, bias, config, previous_event, async_finish, allocate_on_comm_stream)`
  - `Buffer.internode_dispatch(...)` / `Buffer.internode_combine(...)` — internode path (iSHMEM)
  - `Buffer.low_latency_dispatch(...)` / `Buffer.low_latency_combine(...)` — low-latency path; `Buffer.clean_low_latency_buffer(num_max_dispatch_tokens_per_rank, hidden, num_experts)`
  - `Buffer.low_latency_update_mask_buffer(rank_to_mask, mask)` / `low_latency_query_mask_buffer(mask_status)` / `low_latency_clean_mask_buffer()` — rank masking

## DeepSymm Expert Parallel (EP v2 style) API (`deep_symm.ep_v2`)

Use scenario:
- DeepEP v2-style expert-parallel dispatch/combine implementation over intranode PCIe peers (informed by upstream [DeepEP](https://github.com/deepseek-ai/DeepEP)).
- vLLM integration through an elastic-buffer adapter.

Details: [EP V2 BKC.md](EP%20V2%20BKC.md)

- `EPBuffer(group, ...)`
  - `EPBuffer.dispatch(x, topk_idx, topk_weights, cumulative_local_expert_recv_stats, num_experts, num_max_tokens_per_rank, expert_alignment, num_sms, num_qps, previous_event, async_with_compute_stream, allocate_on_comm_stream, handle, do_handle_copy, do_cpu_sync, do_expand, do_zero_padding, defer_epilogue)`
  - `EPBuffer.combine(x, handle, topk_weights, bias, num_sms, num_qps, previous_event, async_with_compute_stream, allocate_on_comm_stream, defer_epilogue)`
  - `EPBuffer.get_buffer_size_hint(...)`, `get_theoretical_num_sms(...)`, `get_theoretical_num_qps()`, `barrier(...)`, `destroy()`
- `EPHandle` — dispatch handle consumed by `combine`
- `VllmElasticBufferAdapter` — adapts `EPBuffer` to the vLLM elastic-buffer interface

## MOE TP API (`deep_symm.moe_tp`)

Use scenario:
- Tensor Parallel MoE forward path where token routing is fused with communication.
- Reducing intermediate memory traffic via allgather-permute and unpermute-reduce-scatter fusion.

Details: [MOE TP.md](MOE%20TP.md)

- `SymmBuffer(group, num_max_tokens_per_rank, hidden, num_topk, combine_reduce_type, dispatch_scale_dtype, dispatch_group_size)`
  - `SymmBuffer.allgather_local_permute_fusion(hidden_shard, topk_idx, topk_weights, num_experts, remap_hidden_states)` → `(Tensor, SymmHandle)`
  - `SymmBuffer.unpermute_reducescatter_fusion(expert_output, handle, output)` → `Tensor`
- `get_available_backends()` / `get_preferred_backend()` — query the native MoE TP backends
- `SymmHandle` — dataclass containing scatter_idx, global_topk_weights, global_topk_idx, rows_per_expert, abs_scatter_idx

## Async TP API (`deep_symm.async_tp`)

Use scenario:
- Transformer TP linear layers that need overlap between matmul and collectives.
- Fused all-gather-matmul and matmul-reduce-scatter pipelines for lower end-to-end latency.

Details: [Async TP.md](Async%20TP.md)

- `fused_all_gather_matmul(A_shard, B, gather_dim, group_name, return_A=False, out_dtype=None)` → `Tensor`
- `fused_all_gather_scaled_matmul(A_shard, B, A_scale, B_scale, gather_dim, group_name, bias, result_scale, out_dtype, use_fast_accum)` → `Tensor`
- `fused_matmul_reduce_scatter(A, B, reduce_op, scatter_dim, group_name)` → `Tensor`
- `fused_scaled_matmul_reduce_scatter(A, B, A_scale, B_scale, reduce_op, orig_scatter_dim, scatter_dim_after_maybe_reshape, group_name, output_shape, bias, result_scale, out_dtype, use_fast_accum)` → `Tensor`
- `fused_all_gather_scaled_matmul_v2(...)` / `fused_scaled_matmul_v2_reduce_scatter(...)` — v2 variants of the scaled ops (see [Async TP.md](Async%20TP.md) for signatures)

## Ring Attention API (`deep_symm.ring_attn`)

Use scenario:
- Sequence-parallel inference where each XPU owns a local Q/K/V block.
- Overlapping IPC ring K/V transfers with BF16 or quantized attention rounds.

Details: [Ring Attention.md](Ring%20Attention.md)

- `ring_attn_ipc_forward(process_group, q, k, v, ..., valid_kv_lens, precision)` → `Tensor` or `(Tensor, Tensor)`
- `ring_attn_ipc_clear_cache()` — collectively release cached IPC arenas and peer mappings
- Supported precision modes: `bf16`, `fp8`, `fp8_mixed`, `fp8_mixed_hmt`, `mxfp4`, `mxfp4_hmt`, `mxfp8`, and `phhybrid`
- `phhybrid(q, k, v, ..., outlier_heads, main_head_method)` → `Tensor` runs
  local attention with outlier heads plus an FP8 or MXFP main-head engine

## Mega MoE (`deep_symm.mega`)

Use scenario:
- Xe3 expert-parallel MoE decode with fused dispatch, L1 + SwiGLU, L2 and weighted combine.
- Fused MXFP4/FP8/BF16 expert compute and communication in one symmetric buffer.

Details: [Mega.md](Mega.md)

Inspired by DeepGEMM `deep_gemm.mega`:

- `get_symm_buffer_for_mega_moe(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden, num_shared_experts, mma_type, ...)` → `SymmBuffer`
- `get_token_alignment_for_mega_moe()` — token alignment of `num_max_tokens_per_rank`
- `transform_weights_for_mega_moe(l1_weights, l2_weights)` — BF16 weights, transposed to dense-N
- `fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, shared_l1_weights, shared_l2_weights, cumulative_local_expert_recv_stats, recipe, activation, ...)`
- `fp4_fp4_mega_moe(...)`, `bf16_bf16_mega_moe(...)`, `bf16_mega_moe(...)`


## Collectives (`deep_symm.collectives`)

Use scenario:
- Ring allgather / reduce-scatter and all-reduce for IPC (PCIe) and iSHMEM (PCIe + RDMA) rings.

Details: [Collectives.md](Collectives.md)

- `all_reduce_out_of_place(input, output, group)` — picks one-shot or two-shot by size; `query_deepsymm_allreduce_size(world_size)`
- `ring_allgather_ishmem` / `ring_reduce_scatter_ishmem` / `one_shot_all_reduce_ishmem` / `two_shot_all_reduce_ishmem` — iSHMEM
- `RingTopology`, `PeerTopology`, `finalize_ring_ishmem`


## Topology Tool (`deep_symm.tools.topology`)

Use scenario:
- Rank layout discovery from launcher environment variables.
- Same-node / same-switch / same-NUMA peer grouping for XPU communication.
- IPC vs iSHMEM backend selection for peer transfers.

Details: [Topology.md](Topology.md)

- `Topology.from_env(validate)` — build a rank and local-node topology view
- `Topology.same_node_ranks(include_self)` / `same_switch_ranks(include_self)` / `same_numa_ranks(include_self)` — list peer groups
- `Topology.transport_to(peer)` — return `Transport.PCIe` or `Transport.NIC`
- `select_backend(peer, topology)` — return `"ipc"` for PCIe peers and `"ishmem"` for NIC peers
