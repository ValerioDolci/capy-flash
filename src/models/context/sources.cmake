# The context store shared by the families whose Program keeps paged KV and StateImages
# (ninfer_model_runtime).
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/context_store.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/decode_graphs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/grammar_masks.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/planning/checkpoint_recovery.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/planning/context_work.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/planning/pressure.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/planning/pressure_planner.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/planning/request_plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/context.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/disk_identity.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/disk_kv.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/prefix_identity.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/storage/state_image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/transactions/capture.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/transactions/commit.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/transactions/materialization.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/transactions/sequence_start.cpp"
)
