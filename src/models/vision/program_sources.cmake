# The device part of the Vision layer: the Vision regions of a rank's workspace and the prefill
# session that encodes each item, and the streaming of a tower's weights. It joins
# ninfer_model_runtime, where the families' Programs live.
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/prefill_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/weight_stream.cpp"
)
