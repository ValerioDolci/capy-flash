# The tool names the engine writes for the chat templates against the templates' own search (CPU
# only).
ninfer_add_test(ninfer_tool_names_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_names.cpp"
  LIBRARIES ninfer_model_runtime)
