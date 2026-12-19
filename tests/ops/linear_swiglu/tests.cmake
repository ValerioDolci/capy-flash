add_library(ninfer_linear_swiglu_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_swiglu_test_common.cpp")
ninfer_test_includes(ninfer_linear_swiglu_test_support)
ninfer_op_oracle_options(ninfer_linear_swiglu_test_support)
ninfer_link_engine(ninfer_linear_swiglu_test_support PUBLIC ninfer_ops)

ninfer_add_op_test(ninfer_linear_swiglu_q4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES ninfer_linear_swiglu_test_support)

ninfer_add_op_test(ninfer_linear_swiglu_q8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES ninfer_linear_swiglu_test_support)

ninfer_add_op_test(ninfer_linear_swiglu_nvfp4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4.cpp"
  LIBRARIES ninfer_linear_swiglu_test_support)

ninfer_add_op_test(ninfer_linear_swiglu_fp8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8.cpp"
  LIBRARIES ninfer_linear_swiglu_test_support)

# One two-device rank's gate|up at hidden 6656 against the Linear + silu_mul chain bit for bit and
# against the FP64 oracle; one part per run with its argument (chain, oracle).
ninfer_add_op_test(ninfer_linear_swiglu_nvfp4_glimmer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_glimmer.cpp"
  LIBRARIES ninfer_linear_swiglu_test_support ninfer_linear_test_support)
