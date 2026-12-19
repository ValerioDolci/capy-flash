ninfer_add_op_bench(ninfer_silu_mul_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/silu_mul_bench.cu")
ninfer_add_op_bench(ninfer_residual_add_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/residual_add_bench.cu")
ninfer_add_op_bench(ninfer_scaled_residual_add_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/scaled_residual_add_bench.cu")
ninfer_add_op_bench(ninfer_sigmoid_mul_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/sigmoid_mul_bench.cu")
ninfer_add_op_bench(ninfer_rmsnorm_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/rmsnorm_bench.cu")
ninfer_add_op_bench(ninfer_rmsnorm_pack_tail_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/rmsnorm_pack_tail_bench.cu")
ninfer_add_op_bench(ninfer_gdn_gating_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdn_gating_bench.cu")
ninfer_add_op_bench(ninfer_gdn_gating_proj_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdn_gating_proj_bench.cu")
ninfer_add_op_bench(ninfer_dynamic_grouped_conv_prepare_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv_prepare_bench.cu")
ninfer_add_op_bench(ninfer_linear_dynamic_grouped_conv_add_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/linear_dynamic_grouped_conv_add_bench.cu")
ninfer_add_op_bench(ninfer_gated_delta_net_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net_bench.cu")
ninfer_add_op_bench(ninfer_qsa_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/qsa_bench.cu")
ninfer_add_op_bench(ninfer_dsa_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/dsa_bench.cu")
ninfer_add_op_bench(ninfer_qsa_staging_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/qsa_staging_bench.cu")
ninfer_add_op_bench(ninfer_gdn_replay_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdn_replay_bench.cu")
ninfer_add_op_bench(ninfer_rope_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/rope_bench.cu")
ninfer_add_op_bench(ninfer_rope_axial_2d_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/rope_axial_2d_bench.cu")
ninfer_add_op_bench(ninfer_rmsnorm_rope_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope_bench.cu")
ninfer_add_op_bench(ninfer_add_bias_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/add_bias_bench.cu")
ninfer_add_op_bench(ninfer_gelu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gelu_bench.cu")
ninfer_add_op_bench(ninfer_layer_norm_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/layer_norm_bench.cu")
ninfer_add_op_bench(ninfer_vision_pos_embed_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/vision_pos_embed_bench.cu")
ninfer_add_op_bench(ninfer_scatter_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/scatter_bench.cu")
ninfer_add_op_bench(ninfer_scatter_bf16_batch_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/scatter_bf16_batch_bench.cu")
ninfer_add_op_bench(ninfer_packed_softmax_attention_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/packed_softmax_attention_bench.cu")
ninfer_add_op_bench(ninfer_prepare_ragged_prefix_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/prepare_ragged_prefix_bench.cu")
ninfer_add_op_bench(ninfer_embedding_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/embedding_bench.cu")
ninfer_add_op_bench(ninfer_position_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/position_bench.cu")
ninfer_add_op_bench(ninfer_argmax_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/argmax_bench.cu")
ninfer_add_op_bench(ninfer_causal_conv1d_silu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/causal_conv1d_silu_bench.cu")
ninfer_add_op_bench(ninfer_linear_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/linear_bench.cu")
ninfer_add_op_bench(ninfer_linear_topk_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/linear_topk_bench.cu")
ninfer_add_op_bench(ninfer_candidate_selector_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/candidate_selector_bench.cu")
ninfer_add_op_bench(ninfer_gdn_input_proj_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj_bench.cu")
ninfer_add_op_bench(ninfer_gdn_input_proj_conv_snapshot_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj_conv_snapshot_bench.cu")
ninfer_add_op_bench(ninfer_attn_input_proj_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/attn_input_proj_bench.cu")
ninfer_add_op_bench(ninfer_q8_linear_swiglu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/q8_linear_swiglu_bench.cu")
ninfer_add_op_bench(ninfer_nvfp4_linear_swiglu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/nvfp4_linear_swiglu_bench.cu")
ninfer_add_op_bench(ninfer_fp8_linear_swiglu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/fp8_linear_swiglu_bench.cu")
ninfer_add_op_bench(ninfer_q4_linear_swiglu_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/q4_linear_swiglu_bench.cu")
ninfer_add_op_bench(ninfer_q5_linear_add_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/q5_linear_add_bench.cu")
ninfer_add_op_bench(ninfer_bf16_linear_add_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/bf16_linear_add_bench.cu")
ninfer_add_op_bench(ninfer_bf16_linear_bias_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/bf16_linear_bias_bench.cu")
ninfer_add_op_bench(ninfer_nvfp4_linear_add_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/nvfp4_linear_add_bench.cu")
ninfer_add_op_bench(ninfer_fp8_linear_add_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/fp8_linear_add_bench.cu")
ninfer_add_op_bench(ninfer_causal_softmax_attention_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/causal_softmax_attention_bench.cu")
ninfer_add_op_bench(ninfer_sliding_window_attention_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/sliding_window_attention_bench.cu")
ninfer_add_op_bench(ninfer_relative_sink_attention_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/relative_sink_attention_bench.cu")
ninfer_add_op_bench(ninfer_glimmer_attention_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/glimmer_attention_bench.cu")
ninfer_add_op_bench(ninfer_kv_cache_append_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/kv_cache_append_bench.cu")
ninfer_add_op_bench(ninfer_prepare_masked_block_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/prepare_masked_block_bench.cu")
ninfer_add_op_bench(ninfer_sampling_select_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/sampling_select_bench.cu")
ninfer_add_op_bench(ninfer_moe_slots_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/moe_slots_bench.cu")
ninfer_add_op_bench(ninfer_host_moe_layer_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/host_moe_layer_bench.cu")
# Stream memory operations of the CUDA driver API.
target_link_libraries(ninfer_host_moe_layer_bench PRIVATE CUDA::cuda_driver)
ninfer_add_op_bench(ninfer_linear_pair_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/linear_pair_bench.cu")
ninfer_add_op_bench(ninfer_context_kv_materialize_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize_bench.cu")
ninfer_add_op_bench(ninfer_mtp_pack_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/mtp_pack_bench.cu")
ninfer_add_op_bench(ninfer_proposal_remap_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/proposal_remap_bench.cu")
ninfer_add_op_bench(ninfer_hyper_connection_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/hyper_connection_bench.cu")
ninfer_add_op_bench(ninfer_ple_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/ple_bench.cu")
ninfer_add_op_bench(ninfer_miss_split_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/miss_split_bench.cu")

# Routed experts on the CPU, GGUF blocks vs NVFP4, on real banks (CPU only, no CUDA).
add_executable(ninfer_host_gguf_bench "${CMAKE_CURRENT_LIST_DIR}/bench_host_gguf.cpp")
ninfer_internal_includes(ninfer_host_gguf_bench)
target_link_libraries(ninfer_host_gguf_bench PRIVATE ninfer_host_moe ninfer::json)
ninfer_add_op_bench(ninfer_moe_bank_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/moe_bank_bench.cu")
ninfer_add_op_bench(ninfer_moe_relu2_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/moe_relu2_bench.cu")
ninfer_add_op_bench(ninfer_message_gate_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/message_gate_bench.cu")
ninfer_add_op_bench(ninfer_message_gate_wide_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/message_gate_wide_bench.cu")
ninfer_add_op_bench(ninfer_short_conv_record_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/short_conv_record_bench.cu")
ninfer_add_op_bench(ninfer_dspark_draft_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/dspark_draft_bench.cu")
ninfer_add_op_bench(ninfer_residual_stream_ops_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/residual_stream_ops_bench.cu")
ninfer_add_op_bench(ninfer_inkling2_linear_bench
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/inkling2_linear_bench.cu")
ninfer_add_op_bench(ninfer_inkling2_l2_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/inkling2_l2_bench.cu")
ninfer_add_op_bench(ninfer_launch_floor_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/launch_floor_bench.cu")
ninfer_add_op_bench(ninfer_m5_ops_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/m5_ops_bench.cu")

# The relu² routed experts on the CPU (HostRelu2Executor) at the decode's shapes (CPU only).
add_executable(ninfer_host_relu2_bench "${CMAKE_CURRENT_LIST_DIR}/host_relu2_bench.cpp")
ninfer_internal_includes(ninfer_host_relu2_bench)
target_link_libraries(ninfer_host_relu2_bench PRIVATE ninfer_host_relu2)
# moe_slots_relu2 in a decode chain (CUDA Graph, cold weights) against bytes read / bandwidth.
ninfer_add_op_bench(ninfer_moe_relu2_chain_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/moe_relu2_chain_bench.cu")
# The Mistral 5 output head with FP32 logits against the BF16 ops::linear head (decode and verification T).
ninfer_add_op_bench(ninfer_m5_head_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/m5_head_bench.cu")
ninfer_add_op_bench(ninfer_gdp_prefill_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/gdp_prefill_bench.cu")
# Hidden-6656 NVFP4 Ops (Linear problems, glimmer_head, glimmer_embedding_nvfp4): decode chains
# against the bandwidth rule and prefill FLOP/s against the reference problems.
ninfer_add_op_bench(ninfer_glimmer_head_bench SOURCES "${CMAKE_CURRENT_LIST_DIR}/glimmer_head_bench.cu")
