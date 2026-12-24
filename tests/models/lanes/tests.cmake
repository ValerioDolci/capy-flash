# The host sampler of the lane families over device logit columns (models/lanes/logit_columns.h)
# against the same sampler over the whole column.
ninfer_add_op_test(ninfer_lanes_logit_columns_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_logit_columns.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/lanes/logit_columns.cpp"
  LIBRARIES ninfer_ops)
