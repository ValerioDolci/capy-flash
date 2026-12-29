add_library(ninfer_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_test_common.cpp")
ninfer_test_includes(ninfer_linear_test_support)
ninfer_op_oracle_options(ninfer_linear_test_support)
ninfer_link_engine(ninfer_linear_test_support PUBLIC ninfer_ops)

ninfer_add_op_test(ninfer_linear_q4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

# 27b-16gb: q3_g128_fp16. The storage test is CPU-only; the A16 test needs a GPU (exit 77).
ninfer_add_test(ninfer_q3_storage_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q3_storage_host.cpp")

ninfer_add_op_test(ninfer_linear_q3_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q3_a16.cpp"
  LIBRARIES ninfer_ops)

# Q3 prefill: the A8 prefill routes (tall workspace route == in-kernel quantizing tile, bit for
# bit, and == a host emulation); NINFER_Q3_BENCH=1|2 adds (2: only) a timing table.
ninfer_add_op_test(ninfer_linear_q3_a8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q3_a8.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_q5_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q6_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q6_head_route_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_head_route.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_q8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_nvfp4_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_nvfp4_a4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a4.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_fp8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_fp8_a8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_mxfp8_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_a16.cpp"
  LIBRARIES ninfer_linear_test_support)

ninfer_add_op_test(ninfer_linear_bf16_a16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_a16.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_bf16_inkling2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_inkling2.cpp"
  LIBRARIES ninfer_ops)

# Mistral 5 Nano BF16 shapes: FP64 oracle and the generic route's bits (shapes/mistral5.cu).
ninfer_add_op_test(ninfer_linear_bf16_mistral5_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_mistral5.cpp"
  LIBRARIES ninfer_ops)

# The split planes of a BF16 matrix (QType::BF16_SPLIT12) against its words, bit for bit.
ninfer_add_op_test(ninfer_linear_split_bf16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_bf16.cpp"
  LIBRARIES ninfer_ops)

# ops::linear_beside: bits, and the order of the stream around it.
ninfer_add_op_test(ninfer_linear_beside_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_beside.cu"
  LIBRARIES ninfer_ops)

# ops::linear with a bias operand (BF16 generic bias kernels) against an FP64 oracle.
ninfer_add_op_test(ninfer_linear_bf16_bias_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_bias.cpp"
  LIBRARIES ninfer_ops)

# NVFP4 problems at hidden 6656: two-device rank shapes and one-device parents against the FP64
# oracle; one shape per run with its NxK argument.
ninfer_add_op_test(ninfer_linear_nvfp4_glimmer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_glimmer.cpp"
  LIBRARIES ninfer_linear_test_support)
