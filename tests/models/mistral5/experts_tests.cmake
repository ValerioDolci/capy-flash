# Mistral 5 routed-expert backends: offload (window protocol, slot cache, CPU executor),
# resident and mapped, on synthetic banks of the real geometry.
ninfer_add_test(ninfer_m5_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_m5_experts.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_m5_experts_test PROPERTIES SKIP_RETURN_CODE 77)

# The same backends on one MoE layer of the reference's synthetic checkpoint, against FP64 and the
# reference's Op vector: ninfer_m5_experts_synth_test <consolidated.safetensors> <ops vector>
# (skips without them).
set(NINFER_TEST_M5_SYNTH_CHECKPOINT "" CACHE FILEPATH
  "Mistral 5 synthetic checkpoint (consolidated.safetensors) for ninfer_m5_experts_synth_test")
set(NINFER_TEST_M5_SYNTH_OPS "" CACHE FILEPATH
  "The reference's Op vector of that checkpoint for ninfer_m5_experts_synth_test")
set(m5_experts_synth_args)
if(NINFER_TEST_M5_SYNTH_CHECKPOINT AND NINFER_TEST_M5_SYNTH_OPS)
  set(m5_experts_synth_args "${NINFER_TEST_M5_SYNTH_CHECKPOINT}" "${NINFER_TEST_M5_SYNTH_OPS}")
endif()
ninfer_add_test(ninfer_m5_experts_synth_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_m5_experts_synth.cpp"
  LIBRARIES ninfer_model_runtime ninfer::json
  ARGS ${m5_experts_synth_args})
set_tests_properties(ninfer_m5_experts_synth_test PROPERTIES SKIP_RETURN_CODE 77)

# Per-layer slot demand curves from routing dumps through the policy, for tools/m5_slot_curves.py
# (needs routing dumps, so not a CTest).
add_executable(ninfer_m5_slot_curves "${CMAKE_CURRENT_LIST_DIR}/m5_slot_curves.cpp")
ninfer_test_includes(ninfer_m5_slot_curves)
# ninfer_model_runtime: the backend defaults (M5OffloadOptions) the replay follows.
ninfer_link_engine(ninfer_m5_slot_curves PRIVATE ninfer_core ninfer_model_runtime)
