# Mistral 5 Program through the public Engine. The GPU tests read the artifact from
# NINFER_TEST_M5_ARTIFACT (an artifact with the mtp component, synthetic or real; the cache
# variable of the same name sets it for ctest) and skip (77) without it or with fewer CUDA devices
# than their tp.
set(NINFER_TEST_M5_ARTIFACT "" CACHE FILEPATH
  "Mistral 5 artifact with the mtp component for the Program tests through the Engine")

# MTP rounds (K = 3) with frozen expert residency: MTP == no-draft == oracle drafts, acceptance per
# draft position, a cancelled row, continuation through the MTP bridge; at tp 1 and tp 2.
ninfer_add_test(ninfer_mistral5_mtp_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_m5_mtp.cpp"
  LIBRARIES ninfer_engine ninfer_core ${CMAKE_DL_LIBS})
set_target_properties(ninfer_mistral5_mtp_engine_test PROPERTIES ENABLE_EXPORTS TRUE)
add_test(NAME ninfer_mistral5_mtp_engine_tp2_test
  COMMAND ninfer_mistral5_mtp_engine_test --tp 2)

# Prefix reuse: endpoint resume, a shared chat prefix against a fresh Engine and an unrelated
# prompt from the root; at tp 1, tp 2 and tp 2 with MTP rounds.
ninfer_add_test(ninfer_mistral5_prefix_reuse_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_m5_prefix_reuse.cpp"
  LIBRARIES ninfer_engine)
add_test(NAME ninfer_mistral5_prefix_reuse_tp2_test
  COMMAND ninfer_mistral5_prefix_reuse_test --tp 2)
add_test(NAME ninfer_mistral5_prefix_reuse_mtp_tp2_test
  COMMAND ninfer_mistral5_prefix_reuse_test --tp 2 --spec 3)

# The same with the K/V in RAM (EngineOptions::kv_ram_active): MTP rounds and prefix reuse.
add_test(NAME ninfer_mistral5_mtp_engine_kvram_test
  COMMAND ninfer_mistral5_mtp_engine_test --kv-ram 1)
add_test(NAME ninfer_mistral5_mtp_engine_kvram_tp2_test
  COMMAND ninfer_mistral5_mtp_engine_test --tp 2 --kv-ram 1)
add_test(NAME ninfer_mistral5_prefix_reuse_kvram_test
  COMMAND ninfer_mistral5_prefix_reuse_test --kv-ram 1)
add_test(NAME ninfer_mistral5_prefix_reuse_kvram_mtp_tp2_test
  COMMAND ninfer_mistral5_prefix_reuse_test --tp 2 --spec 3 --kv-ram 1)
# The disk tier: saved at shutdown, resumed by a new Engine (at tp 1, and at tp 2 with MTP).
add_test(NAME ninfer_mistral5_prefix_reuse_disk_test
  COMMAND ninfer_mistral5_prefix_reuse_test --disk 1 --chat 0)
add_test(NAME ninfer_mistral5_prefix_reuse_disk_mtp_tp2_test
  COMMAND ninfer_mistral5_prefix_reuse_test --tp 2 --spec 3 --disk 1 --chat 0)

# Long prompts whose wide chunks run as passes against the same chunks one by one: tokens, resumes,
# a cancelled prefill, two lanes, a narrow rest; at tp 1 and tp 2 with MTP rounds. The chunk is the
# one the slots of the released artifact lend on 16 GB, and the KV pool leaves them that room.
ninfer_add_test(ninfer_mistral5_prompt_pass_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_m5_prompt_pass.cpp"
  LIBRARIES ninfer_engine
  ARGS --wide 8192 --capacity 8)
add_test(NAME ninfer_mistral5_prompt_pass_engine_tp2_test
  COMMAND ninfer_mistral5_prompt_pass_engine_test --tp 2 --wide 16384 --capacity 8)

set_tests_properties(
  ninfer_mistral5_mtp_engine_test
  ninfer_mistral5_mtp_engine_tp2_test
  ninfer_mistral5_prefix_reuse_test
  ninfer_mistral5_prefix_reuse_tp2_test
  ninfer_mistral5_prefix_reuse_mtp_tp2_test
  ninfer_mistral5_mtp_engine_kvram_test
  ninfer_mistral5_mtp_engine_kvram_tp2_test
  ninfer_mistral5_prefix_reuse_kvram_test
  ninfer_mistral5_prefix_reuse_kvram_mtp_tp2_test
  ninfer_mistral5_prefix_reuse_disk_test
  ninfer_mistral5_prefix_reuse_disk_mtp_tp2_test
  ninfer_mistral5_prompt_pass_engine_test
  ninfer_mistral5_prompt_pass_engine_tp2_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)
if(NINFER_TEST_M5_ARTIFACT)
  set_tests_properties(
    ninfer_mistral5_mtp_engine_test
    ninfer_mistral5_mtp_engine_tp2_test
    ninfer_mistral5_prefix_reuse_test
    ninfer_mistral5_prefix_reuse_tp2_test
    ninfer_mistral5_prefix_reuse_mtp_tp2_test
    ninfer_mistral5_mtp_engine_kvram_test
    ninfer_mistral5_mtp_engine_kvram_tp2_test
    ninfer_mistral5_prefix_reuse_kvram_test
    ninfer_mistral5_prefix_reuse_kvram_mtp_tp2_test
    ninfer_mistral5_prefix_reuse_disk_test
    ninfer_mistral5_prefix_reuse_disk_mtp_tp2_test
    ninfer_mistral5_prompt_pass_engine_test
    ninfer_mistral5_prompt_pass_engine_tp2_test
    PROPERTIES ENVIRONMENT "NINFER_TEST_M5_ARTIFACT=${NINFER_TEST_M5_ARTIFACT}")
endif()

# Validation driver (not a CTest): Engine greedy from fixed ids (reference prompts or greedy
# references), the greedy comparison with the reference margins, decode speed and MTP acceptance.
add_executable(ninfer_mistral5_engine_driver "${CMAKE_CURRENT_LIST_DIR}/m5_engine_driver.cpp")
ninfer_test_includes(ninfer_mistral5_engine_driver)
ninfer_link_engine(ninfer_mistral5_engine_driver PRIVATE ninfer_engine ninfer::json)

# MTP layer check (not a CTest): teacher forcing of execution/forward/mtp.h and the output head
# against a reference tfdump/1 directory (mtp_logits), in one prefill call and one row per call.
add_executable(ninfer_mistral5_mtp_check "${CMAKE_CURRENT_LIST_DIR}/m5_mtp_check.cpp")
ninfer_test_includes(ninfer_mistral5_mtp_check)
ninfer_link_engine(ninfer_mistral5_mtp_check PRIVATE ninfer_model_runtime)
