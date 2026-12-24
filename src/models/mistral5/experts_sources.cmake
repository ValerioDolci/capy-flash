# Mistral 5 routed-expert backends: resident, offload (slot cache, CPU executor through the
# host expert mailbox, prefill streaming, miss split), mapped, and rank 1's offload peer.
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/m5_experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/m5_expert_stream.cpp"
)
