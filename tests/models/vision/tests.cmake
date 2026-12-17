# The Vision layer the families share (src/models/vision/), on fake items and a fake family (CPU
# only): the preparation of a prompt's media and the prefill plan of its items.
ninfer_add_test(ninfer_vision_media_preparation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_preparation.cpp"
  LIBRARIES ninfer_vision_frontend ninfer_runtime_support)
ninfer_add_test(ninfer_vision_prefill_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_plan.cpp"
  LIBRARIES ninfer_vision_frontend)
