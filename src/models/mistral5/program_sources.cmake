# Mistral 5 Program (lanes, admission, transactions, context cache, decode graphs, MTP) and its
# StateImage and Text entry points (ninfer_model_runtime).
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/measurement.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/text_context.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/prompt_pass.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/draft_shortlist.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/head_screen.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/planning/startup.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/planning/graph_profiles.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/m5_routed_expert_runtime.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prompt_types.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program_impl.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/attention_envelopes.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/forced_tokens.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/kv_binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/storage/elastic_index.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/round_buffers.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/validation_hooks.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/graphs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/decode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefill.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/target_verification.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/tp2/program_impl_tp2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/tp2/mtp_bridge_tp2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/tp2/target_verification_tp2.cpp"
)
# The Program consumes the family frontend's prepared prompts and builds the frontend of an instance.
target_link_libraries(ninfer_model_runtime PUBLIC ninfer_mistral5_frontend)
