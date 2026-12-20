# The Vision layer the families share (src/models/vision/), on fake items and a fake family (CPU
# only): the preparation of a prompt's media and the prefill plan of its items.
ninfer_add_test(ninfer_vision_media_preparation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_preparation.cpp"
  LIBRARIES ninfer_vision_frontend ninfer_runtime_support)
ninfer_add_test(ninfer_vision_prefill_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_plan.cpp"
  LIBRARIES ninfer_vision_frontend)

# The multi-item handoff of a Vision prefill (PrefillSession::enable_multi_item) on one GPU, and on
# two at tp 2: a fake encoder tags every merged token; chunks cut by the session and by the caller.
ninfer_add_test(ninfer_vision_prefill_session_multi_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_session_multi.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_vision_prefill_session_multi_test PROPERTIES SKIP_RETURN_CODE 77)
