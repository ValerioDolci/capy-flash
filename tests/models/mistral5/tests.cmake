# Mistral 5 (NemoChonk Nano) Text config on the released params.json (copy in this directory):
# dimensions, the 40-block table, rejections (CPU only).
ninfer_add_test(ninfer_mistral5_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Tensor-parallel placement of every logical parameter of the released geometry with MTP at tp 1
# and 2 against an independently written table (CPU only).
ninfer_add_test(ninfer_mistral5_shard_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shard_map.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Decoder state planning: DSA pools (bytes per token, plane order), GDP state pool and ReplaySSM
# records at tp 1 and 2 (CPU only).
ninfer_add_test(ninfer_mistral5_decoder_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decoder_state.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime)

# The passes and chunks of a prompt (CPU only): divisions, and random prompts against the steps the
# scheduler counts.
ninfer_add_test(ninfer_mistral5_prompt_pass_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_pass_plan.cpp"
  LIBRARIES ninfer_model_runtime)

# The BF16 matrices the loader keeps as split planes: every word back, one allocation of their size.
ninfer_add_test(ninfer_mistral5_split_parents_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_parents.cpp"
  LIBRARIES ninfer_model_loading)
set_tests_properties(ninfer_mistral5_split_parents_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The MTP shortlist's two row blocks at tp 1 and tp 2 over synthetic output heads, word for word
# the head rows of the token IDs they map to.
ninfer_add_test(ninfer_mistral5_draft_shortlist_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_shortlist.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_draft_shortlist_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# Loading at tp 1 and tp 2: every device parent byte-compared with the host-applied slice (split
# planes unpacked first), the expert banks one host copy, the per-rank views and Parameters. The
# artifact comes from tools/convert/mistral5.py (synthetic or released checkpoint); left empty, the
# tests skip (77).
set(NINFER_TEST_MISTRAL5_ARTIFACT "" CACHE FILEPATH
  "Mistral 5 artifact (tools/convert/mistral5.py) for the loading tests")
set(mistral5_artifact_args)
if(NINFER_TEST_MISTRAL5_ARTIFACT)
  set(mistral5_artifact_args --artifact "${NINFER_TEST_MISTRAL5_ARTIFACT}")
endif()
ninfer_add_test(ninfer_mistral5_loading_tp2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_tp2.cpp"
  LIBRARIES ninfer_model_runtime
  ARGS ${mistral5_artifact_args} --tp 2)
add_test(NAME ninfer_mistral5_loading_tp1_test
  COMMAND ninfer_mistral5_loading_tp2_test ${mistral5_artifact_args} --tp 1)
set_tests_properties(ninfer_mistral5_loading_tp2_test ninfer_mistral5_loading_tp1_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The Text forward below the Engine (m5_tf_driver.cpp): teacher-forcing dumps (tfdump/1) to compare
# with the reference, and greedy generation by hand; not run by ctest.
ninfer_add_test(ninfer_mistral5_tf_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/m5_tf_driver.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_tf_driver PROPERTIES DISABLED TRUE)
# Two streams against the serial order, bit for bit, at tp 1 and tp 2 on the synthetic artifact
# with the reference's ids (a JSON with prompt_ids); skipped without them. The two streams run 8
# passes, each against the serial order: a race between M and R changes the bits of some passes
# only.
set(NINFER_TEST_MISTRAL5_IDS "" CACHE FILEPATH "Ids (JSON with prompt_ids) for the forward tests")
set(mistral5_forward_args)
if(NINFER_TEST_MISTRAL5_ARTIFACT AND NINFER_TEST_MISTRAL5_IDS)
  set(mistral5_forward_args --artifact "${NINFER_TEST_MISTRAL5_ARTIFACT}"
    --ids "${NINFER_TEST_MISTRAL5_IDS}")
endif()
# The directory of a libninfer_shared.so whose prompt passes leave their last column at the end of the
# carried hidden columns (TextContext::prefill_chunk): the tail tests must tell it from this build's.
set(NINFER_TEST_M5_MISPLACED_TAIL_DIR "" CACHE PATH "Library that misplaces the last column of a pass")
foreach(tp 1 2)
  add_test(NAME ninfer_mistral5_two_stream_tp${tp}_test
    COMMAND ninfer_mistral5_tf_driver ${mistral5_forward_args} --mode two-stream --block 64
    --repeat 8 --tp ${tp} --out "${CMAKE_CURRENT_BINARY_DIR}/m5_two_stream_tp${tp}")
  # Passes of 4 blocks at tp 1, 2 at tp 2 (Forward::run_pass) against single blocks, bit for bit.
  math(EXPR mistral5_pass_chunks "6 - 2 * ${tp}")
  add_test(NAME ninfer_mistral5_prompt_pass_tp${tp}_test
    COMMAND ninfer_mistral5_tf_driver ${mistral5_forward_args} --mode pass --block 64
    --chunks ${mistral5_pass_chunks} --repeat 2 --tp ${tp} --out "${CMAKE_CURRENT_BINARY_DIR}/m5_prompt_pass_tp${tp}")
  # The last column a pass leaves for the tail copy, against the same chunks one per call.
  add_test(NAME ninfer_mistral5_prompt_pass_tail_tp${tp}_test
    COMMAND ninfer_mistral5_tf_driver ${mistral5_forward_args} --mode tail --block 4352
    --chunks 2 --tp ${tp} --serial --embedding-host)
  if(NINFER_TEST_M5_MISPLACED_TAIL_DIR)
    add_test(NAME ninfer_mistral5_prompt_pass_tail_unfixed_tp${tp}_test
      COMMAND ninfer_mistral5_tf_driver ${mistral5_forward_args} --mode tail --block 4352
      --chunks 2 --tp ${tp} --serial --embedding-host --misplaced-tail)
    set_tests_properties(ninfer_mistral5_prompt_pass_tail_unfixed_tp${tp}_test PROPERTIES
      SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory
      ENVIRONMENT "LD_LIBRARY_PATH=${NINFER_TEST_M5_MISPLACED_TAIL_DIR}")
  endif()
  set_tests_properties(ninfer_mistral5_two_stream_tp${tp}_test
    ninfer_mistral5_prompt_pass_tp${tp}_test
    ninfer_mistral5_prompt_pass_tail_tp${tp}_test
    PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)
endforeach()

# The fragments of the frontend and of the other tracks join when they exist (OPTIONAL).
include("${CMAKE_CURRENT_LIST_DIR}/frontend_tests.cmake" OPTIONAL)
include("${CMAKE_CURRENT_LIST_DIR}/experts_tests.cmake" OPTIONAL)
include("${CMAKE_CURRENT_LIST_DIR}/program_tests.cmake" OPTIONAL)

# The vision tower below the Engine (m5_vision_driver.cpp): checkpoint tensors from a safetensors
# file, streamed encode of preprocessed images, BF16 tap dumps for the reference; not run by ctest.
ninfer_add_test(ninfer_mistral5_vision_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/m5_vision_driver.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_vision_driver PROPERTIES DISABLED TRUE)

# The image processor against the reference preprocessing (tools/ref_m5/pixtral_ref.py, exported
# by tools/ref_m5/compare_tower.py): patch payloads vs float32 CHW pixels; not run by ctest.
ninfer_add_test(ninfer_mistral5_processor_check
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/m5_processor_check.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_processor_check PROPERTIES DISABLED TRUE)
