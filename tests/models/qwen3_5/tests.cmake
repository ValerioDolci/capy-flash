ninfer_add_test(ninfer_qwen3_5_loading_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen3_5_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninfer_model_loading)

# The synthetic Qwen4Exp artifacts of the loading and Engine tests below. They are not generated
# by the build: tools/capy_flash/make_test_artifact.sh writes a random checkpoint of the real
# per-layer geometry (512 experts, about 11 GB) from the config and tokenizer of a real
# Qwen3.8-Flash-Next checkpoint and converts it on the CPU into an artifact of about 8 GB, which is
# too much to download or write on every build. Generate them once and give their paths here;
# CTest then runs the tests with them, in place of the shell variables of the same names the
# Engine tests read. Left empty, the loading tests skip (77) and the Engine tests read the shell
# variables, skipping without them.
set(NINFER_TEST_QWEN4_ARTIFACT "" CACHE FILEPATH
  "Synthetic Qwen4Exp artifact with MTP (make_test_artifact.sh) for the Qwen4 loading and Engine tests")
set(NINFER_TEST_QWEN4_VISION_ARTIFACT "" CACHE FILEPATH
  "Synthetic Qwen4Exp artifact with Vision and MTP (make_test_artifact.sh --vision) for ninfer_qwen4_vision_engine_test")
set(qwen4_artifact_args)
if(NINFER_TEST_QWEN4_ARTIFACT)
  set(qwen4_artifact_args --artifact "${NINFER_TEST_QWEN4_ARTIFACT}" --mtp)
endif()

# Qwen4Exp (Qwen3.8-Flash-Next): synthetic ModelOpt checkpoint -> both Flash-Next recipes -> load.
# The interop driver below supplies tiny artifacts and expectations; on its own the test plans and
# materializes NINFER_TEST_QWEN4_ARTIFACT (real per-layer geometry) and skips (77) without it.
ninfer_add_test(ninfer_qwen4_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_qwen4.cpp"
  LIBRARIES ninfer_model_loading
  ARGS ${qwen4_artifact_args})

# Qwen4Exp at tp 2: placement of every parameter of a real-geometry artifact, per-rank
# bytes, and (two devices) every device parent byte-compared with the host-applied slice. Runs on
# NINFER_TEST_QWEN4_ARTIFACT; skips (77) without it or below two devices.
ninfer_add_test(ninfer_qwen4_tp2_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_qwen4_tp2.cpp"
  LIBRARIES ninfer_model_loading
  ARGS ${qwen4_artifact_args})

# Needs torch and safetensors in Python3_EXECUTABLE (it writes the checkpoint and converts it,
# a few MB and seconds on the CPU); skips (77) without them.
add_test(NAME ninfer_qwen4_loading_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/qwen4_load_interop.py"
    $<TARGET_FILE:ninfer_qwen4_loading_test>)

set_tests_properties(
  ninfer_qwen3_5_loading_real_test
  ninfer_qwen4_loading_test
  ninfer_qwen4_tp2_loading_test
  ninfer_qwen4_loading_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4Exp routed-expert backends: the offload backend's windows, fills, misses, executor failure
# and MTP-layer logs over synthetic banks (GPU, AVX-512 VNNI; skips 77 otherwise), and the window
# protocol's error paths (CPU only).
ninfer_add_test(ninfer_qwen4_offload_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_offload_experts.cpp"
  LIBRARIES ninfer_model_runtime)

# The disk tier's token identity: pictures of the same size, text-only prompts, frontiers inside
# a Vision item (CPU only).
ninfer_add_test(ninfer_qwen3_5_disk_identity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_disk_identity.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_qwen4_draft_head_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_draft_head.cpp"
  LIBRARIES ninfer_model_runtime)

set_tests_properties(
  ninfer_qwen4_offload_experts_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

# The host values the Qwen Vision path derives from media (prepared prompts, control tables,
# prefix and disk identities), pinned as recorded hashes (CPU only).
ninfer_add_test(ninfer_qwen3_5_vision_identity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_identity.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen3_5_runtime_mechanisms_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen3_5_state_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_state_image_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_state_image_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen3_5_context_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_context_store_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_prefix_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES ninfer_engine ninfer_model_loading)

set_tests_properties(
  ninfer_qwen3_5_prefix_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# The `consumed-suffix` scenario of the prefix test (a consumed source whose KV suffix is shared
# with a branch evicted by the same materialization) on the synthetic Flash-Next artifact, which
# fits one board, without a speculative backend and with MTP (NINFER_TEST_SPECULATIVE=none|mtp runs
# one of them). Skips (77) without NINFER_TEST_QWEN4_ARTIFACT.
add_test(NAME ninfer_qwen3_5_prefix_consumed_suffix_test
  COMMAND ninfer_qwen3_5_prefix_real_test)
set_tests_properties(
  ninfer_qwen3_5_prefix_consumed_suffix_test
  PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_PREFIX_REAL_SCENARIO=consumed-suffix;NINFER_TEST_ARTIFACT=${NINFER_TEST_QWEN4_ARTIFACT}")

# The `private-long-anchor` scenario of the prefix test (anchors before a later message captured,
# reused by a branch and replaced at the per-continuation limit) on the synthetic Flash-Next
# artifact, which fits one board. Skips (77) without NINFER_TEST_QWEN4_ARTIFACT.
add_test(NAME ninfer_qwen3_5_prefix_private_long_anchor_test
  COMMAND ninfer_qwen3_5_prefix_real_test)
set_tests_properties(
  ninfer_qwen3_5_prefix_private_long_anchor_test
  PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_PREFIX_REAL_SCENARIO=private-long-anchor;NINFER_TEST_ARTIFACT=${NINFER_TEST_QWEN4_ARTIFACT}")

# Qwen4Exp at tp 2 against tp 1 through the Engine. Skips (77) without
# NINFER_TEST_QWEN4_ARTIFACT (the synthetic fn4) or without two devices.
ninfer_add_test(ninfer_qwen4_tp2_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_qwen4_tp2.cpp"
  LIBRARIES ninfer_engine ninfer_core)

# Qwen family: an Engine of more than 8 requests is refused before its weights load. Skips (77)
# without NINFER_TEST_QWEN4_ARTIFACT (the synthetic fn4) or without a CUDA device.
ninfer_add_test(ninfer_qwen_concurrency_ceiling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_concurrency_ceiling.cpp"
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen_concurrency_ceiling_test PROPERTIES SKIP_RETURN_CODE 77)

set_tests_properties(
  ninfer_qwen4_tp2_engine_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4Exp at tp 2: a prompt chunk that fails inside its MoE host exchange leaves the exchange free,
# and the next scoring reproduces the scores before it. Link-time wrappers around
# ops::moe_accumulate_shared and HostExchange::{begin,finish,abandon}_sum_f32 (and the
# columns_ready/combine_columns trace) inject the failure, no production hooks. Skips (77) without
# NINFER_TEST_QWEN4_ARTIFACT or without two devices.
ninfer_add_test(ninfer_qwen4_tp2_moe_abandon_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_qwen4_tp2_moe_abandon.cpp"
  LIBRARIES ninfer_engine ninfer_core CUDA::cudart
  WRAP _ZN6ninfer3ops21moe_accumulate_sharedERKNS_6TensorES3_RS1_P11CUstream_st
       _ZN6ninfer3ops12HostExchange13begin_sum_f32ERKSt5arrayINS_6TensorELm2EES6_PS5_NS1_7PayloadERKNS_16ExecutionContextE
       _ZN6ninfer3ops12HostExchange14finish_sum_f32Ev
       _ZN6ninfer3ops12HostExchange15abandon_sum_f32Ev
       _ZN6ninfer3ops12HostExchange13columns_readyEill
       _ZN6ninfer3ops12HostExchange15combine_columnsEl)

# Engine-level route, payload and diagnostic witnesses on the same executable and four-layer fn4
# fixture. Direct-route cases skip (77) without effective peer access; all skip (77) without
# NINFER_TEST_QWEN4_ARTIFACT or without two devices.
add_test(NAME ninfer_qwen4_tp2_payload_isolation_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --payload-isolation)
add_test(NAME ninfer_qwen4_tp2_disk_payload_cache_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --disk-payload-cache)
add_test(NAME ninfer_qwen4_tp2_moe_abandon_direct_fp16_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --direct-fp16)
add_test(NAME ninfer_qwen4_tp2_moe_abandon_direct_int8_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --direct-int8)
add_test(NAME ninfer_qwen4_tp2_sliced_mixer_pinned_fp16_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --sliced-mixer pinned fp16)
add_test(NAME ninfer_qwen4_tp2_sliced_mixer_pinned_int8_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --sliced-mixer pinned int8)
add_test(NAME ninfer_qwen4_tp2_sliced_mixer_direct_fp16_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --sliced-mixer direct fp16)
add_test(NAME ninfer_qwen4_tp2_sliced_mixer_direct_int8_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --sliced-mixer direct int8)

# Per-route/payload XDUMP witnesses on the same executable and four-layer fn4 fixture: eager prefill
# writes the isolated TFDUMP/XDUMP partials while the packed exchange still finishes.
add_test(NAME ninfer_qwen4_tp2_xdump_witness_direct_fp16_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --xdump-witness direct fp16)
add_test(NAME ninfer_qwen4_tp2_xdump_witness_direct_int8_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --xdump-witness direct int8)
add_test(NAME ninfer_qwen4_tp2_xdump_witness_pinned_fp16_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --xdump-witness pinned fp16)
add_test(NAME ninfer_qwen4_tp2_xdump_witness_pinned_int8_test
  COMMAND ninfer_qwen4_tp2_moe_abandon_test --xdump-witness pinned int8)

set_tests_properties(
  ninfer_qwen4_tp2_moe_abandon_test
  ninfer_qwen4_tp2_payload_isolation_test
  ninfer_qwen4_tp2_disk_payload_cache_test
  ninfer_qwen4_tp2_moe_abandon_direct_fp16_test
  ninfer_qwen4_tp2_moe_abandon_direct_int8_test
  ninfer_qwen4_tp2_sliced_mixer_pinned_fp16_test
  ninfer_qwen4_tp2_sliced_mixer_pinned_int8_test
  ninfer_qwen4_tp2_sliced_mixer_direct_fp16_test
  ninfer_qwen4_tp2_sliced_mixer_direct_int8_test
  ninfer_qwen4_tp2_xdump_witness_direct_fp16_test
  ninfer_qwen4_tp2_xdump_witness_direct_int8_test
  ninfer_qwen4_tp2_xdump_witness_pinned_fp16_test
  ninfer_qwen4_tp2_xdump_witness_pinned_int8_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# A request whose Main KV pages are taken between its admission and its reservation (an
# activation, a prefix fork) is queued again and completes, the Engine keeps its retained context;
# a shared-prefix capture whose snapshot finds the pool full is skipped and the request keeps its
# tokens (NINFER_TEST_KV_FULL=activation|fork|consume|backend|restore|capture runs one variant).
# Link-time wrappers around DeviceKVPagePool::resize_reservation and
# Program::progress_context_transaction hold the pool's free pages for the chosen reservation or
# capture step, as the running requests' Device KV leases do; no production hooks. One board,
# synthetic Flash-Next artifact. Skips (77) without NINFER_TEST_QWEN4_ARTIFACT.
ninfer_add_test(ninfer_qwen3_5_kv_pool_full_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_kv_pool_full.cpp"
  LIBRARIES ninfer_engine ninfer_model_loading
  WRAP _ZN6ninfer16DeviceKVPagePool18resize_reservationERNS_23DeviceKVPageReservationEj
       _ZN6ninfer6models7context7Program28progress_context_transactionENS_7runtime20CancellationFlagViewE)
set_tests_properties(
  ninfer_qwen3_5_kv_pool_full_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4Exp MTP rounds through the Engine: MTP == no-draft == oracle drafts with mapped and
# offloaded experts, and a cancelled row. Skips (77) without NINFER_TEST_QWEN4_ARTIFACT (a
# synthetic artifact with an MTP layer: tools/capy_flash/make_test_artifact.sh).
ninfer_add_test(ninfer_qwen4_mtp_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_qwen4_mtp.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen4_mtp_engine_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4Exp with Vision at tp 2 and tp 1 (MTP, offload experts): text invariance, MTP == no-draft
# on an image prompt and its resumed second turn, tower copy parity across ranks. Skips (77)
# without NINFER_TEST_QWEN4_VISION_ARTIFACT (a synthetic artifact with Vision and MTP components).
ninfer_add_test(ninfer_qwen4_vision_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_qwen4_vision.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen4_vision_engine_test
  PROPERTIES SKIP_RETURN_CODE 77)

if(NINFER_TEST_QWEN4_ARTIFACT)
  set_tests_properties(ninfer_qwen4_tp2_engine_test ninfer_qwen4_tp2_moe_abandon_test
    ninfer_qwen4_tp2_payload_isolation_test
    ninfer_qwen4_tp2_disk_payload_cache_test
    ninfer_qwen4_tp2_moe_abandon_direct_fp16_test
    ninfer_qwen4_tp2_moe_abandon_direct_int8_test
    ninfer_qwen4_tp2_sliced_mixer_pinned_fp16_test
    ninfer_qwen4_tp2_sliced_mixer_pinned_int8_test
    ninfer_qwen4_tp2_sliced_mixer_direct_fp16_test
    ninfer_qwen4_tp2_sliced_mixer_direct_int8_test
    ninfer_qwen4_tp2_xdump_witness_direct_fp16_test
    ninfer_qwen4_tp2_xdump_witness_direct_int8_test
    ninfer_qwen4_tp2_xdump_witness_pinned_fp16_test
    ninfer_qwen4_tp2_xdump_witness_pinned_int8_test
    ninfer_qwen4_mtp_engine_test ninfer_qwen_concurrency_ceiling_test
    ninfer_qwen3_5_kv_pool_full_test PROPERTIES
    ENVIRONMENT "NINFER_TEST_QWEN4_ARTIFACT=${NINFER_TEST_QWEN4_ARTIFACT}")
endif()
if(NINFER_TEST_QWEN4_VISION_ARTIFACT)
  set_tests_properties(ninfer_qwen4_vision_engine_test PROPERTIES
    ENVIRONMENT "NINFER_TEST_QWEN4_VISION_ARTIFACT=${NINFER_TEST_QWEN4_VISION_ARTIFACT}")
endif()

ninfer_add_test(ninfer_qwen3_5_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES ninfer_engine ninfer_model_loading ninfer_core)

add_test(NAME ninfer_qwen3_5_score_tp2_real_test
  COMMAND ninfer_qwen3_5_score_real_test tp2)

set_tests_properties(
  ninfer_qwen3_5_score_real_test
  ninfer_qwen3_5_score_tp2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_vision_workspace_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_vision_workspace_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_dflash2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES ninfer_engine ninfer_model_loading)

set_tests_properties(
  ninfer_qwen3_5_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_dflash_prefill_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_dflash_prefill_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_visual_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_shard_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shard_map.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen4_shard_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shard_map_qwen4.cpp"
  LIBRARIES ninfer_model_loading ninfer_model_runtime)

# The Qwen4 LoRA adapter's file checks, scaling and per-rank operands against a one-device reference
# (CPU only).
ninfer_add_test(ninfer_qwen4_lora_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen3_5_sharded_load_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sharded_load_real.cpp"
  LIBRARIES ninfer_model_runtime)

add_test(NAME ninfer_qwen3_5_sharded_load_mtp_real_test
  COMMAND ninfer_qwen3_5_sharded_load_real_test mtp)

set_tests_properties(
  ninfer_qwen3_5_sharded_load_real_test
  ninfer_qwen3_5_sharded_load_mtp_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_text_context_tp2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_context_tp2.cpp"
  LIBRARIES ninfer_model_runtime)

add_test(NAME ninfer_qwen3_5_text_context_tp2_real_test
  COMMAND ninfer_qwen3_5_text_context_tp2_test real)

set_tests_properties(
  ninfer_qwen3_5_text_context_tp2_test
  ninfer_qwen3_5_text_context_tp2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_engine_tp2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_tp2_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_engine_tp2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_engine_mtp_tp2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_mtp_tp2_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)

add_test(NAME ninfer_qwen3_5_engine_mtp_tp2_optimized_real_test
  COMMAND ninfer_qwen3_5_engine_mtp_tp2_real_test optimized)

set_tests_properties(
  ninfer_qwen3_5_engine_mtp_tp2_real_test
  ninfer_qwen3_5_engine_mtp_tp2_optimized_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_engine_dflash2_tp2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_tp2_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)

add_test(NAME ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test
  COMMAND ninfer_qwen3_5_engine_dflash2_tp2_real_test eager)

set_tests_properties(
  ninfer_qwen3_5_engine_dflash2_tp2_real_test
  ninfer_qwen3_5_engine_dflash2_tp2_eager_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_engine_vision_tp2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_vision_tp2_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)

add_test(NAME ninfer_qwen3_5_engine_vision_tp2_mtp_real_test
  COMMAND ninfer_qwen3_5_engine_vision_tp2_real_test mtp)

add_test(NAME ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test
  COMMAND ninfer_qwen3_5_engine_vision_tp2_real_test dflash2)

set_tests_properties(
  ninfer_qwen3_5_engine_vision_tp2_real_test
  ninfer_qwen3_5_engine_vision_tp2_mtp_real_test
  ninfer_qwen3_5_engine_vision_tp2_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_ple_gather_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_gather.cpp"
  LIBRARIES ninfer_model_runtime)

# Qwen4Exp validation driver (not a CTest): Engine scoring / greedy generation over fixed ids for
# a teacher-forcing harness (tfdump/1 format, src/models/qwen3_5/execution/qwen4_tfdump.h).
add_executable(ninfer_qwen4_tf_driver "${CMAKE_CURRENT_LIST_DIR}/qwen4_tf_driver.cpp")
ninfer_link_engine(ninfer_qwen4_tf_driver PRIVATE ninfer_engine)

# The GGUF slot arena of the offload backend against the expert cache's slot
# numbering (CPU only).
ninfer_add_test(ninfer_qwen4_gguf_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_gguf_pool.cpp"
  LIBRARIES ninfer_model_runtime)

# Graph profile planning: the QSA split top-k tiers (CPU only).
ninfer_add_test(ninfer_qwen3_5_graph_profiles_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_graph_profiles.cpp"
  LIBRARIES ninfer_engine ninfer_core)
