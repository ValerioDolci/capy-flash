# Glimmer Text config on the released checkpoint's config.json (a copy in this directory, without
# its quantized-layer list) and on a synthetic 8-layer one derived from it (CPU only).
ninfer_add_test(ninfer_glimmer_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Tensor-parallel placement of every logical parameter of the released and the synthetic
# geometry (CPU only).
ninfer_add_test(ninfer_glimmer_shard_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shard_map.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime)

# The LoRA adapter's file checks, scaling and per-rank operands against a one-device reference
# (CPU only).
ninfer_add_test(ninfer_glimmer_lora_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# The per-rank KV state: its plan at tp 1 and tp 2, the draft margin and the rings' wrap simulated
# over the planned capacity, a pool of several lanes (CPU only).
ninfer_add_test(ninfer_glimmer_kv_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_state.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime)

# The rotary table against the reference's 64 FP32 words, bit for bit (CPU only).
ninfer_add_test(ninfer_glimmer_rotary_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rotary.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime)

# Loading at tp 1 and tp 2: every device parent byte-compared with the host-applied slice, the
# per-rank views and Parameters. The artifacts are not built here: tools/convert/glimmer.py
# writes them from the synthetic reference checkpoint (tools/ref_gl/synthetic.py) and from the
# released checkpoint. Left empty, the tests skip (77).
set(NINFER_TEST_GLIMMER_SYNTH_ARTIFACT "" CACHE FILEPATH
  "Synthetic Glimmer artifact (tools/ref_gl/synthetic.py + tools/convert) for the loading tests")
set(NINFER_TEST_GLIMMER_ARTIFACT "" CACHE FILEPATH
  "Muse Glimmer 1.5 artifact for the tests on the released model")
set(glimmer_synth_args)
if(NINFER_TEST_GLIMMER_SYNTH_ARTIFACT)
  set(glimmer_synth_args --artifact "${NINFER_TEST_GLIMMER_SYNTH_ARTIFACT}")
endif()
set(glimmer_real_args)
if(NINFER_TEST_GLIMMER_ARTIFACT)
  set(glimmer_real_args --artifact "${NINFER_TEST_GLIMMER_ARTIFACT}")
endif()
ninfer_add_test(ninfer_glimmer_loading_tp2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_tp2.cpp"
  LIBRARIES ninfer_model_runtime
  ARGS ${glimmer_synth_args} --tp 2)
add_test(NAME ninfer_glimmer_loading_tp1_test
  COMMAND ninfer_glimmer_loading_tp2_test ${glimmer_synth_args} --tp 1)
add_test(NAME ninfer_glimmer_loading_tp2_real_test
  COMMAND ninfer_glimmer_loading_tp2_test ${glimmer_real_args} --tp 2)
# The same with the token embedding in one mapped page-locked host copy (--embedding-host).
add_test(NAME ninfer_glimmer_loading_embedding_host_tp2_test
  COMMAND ninfer_glimmer_loading_tp2_test ${glimmer_synth_args} --tp 2 --embedding-host)
add_test(NAME ninfer_glimmer_loading_embedding_host_tp1_test
  COMMAND ninfer_glimmer_loading_tp2_test ${glimmer_synth_args} --tp 1 --embedding-host)
set_tests_properties(
  ninfer_glimmer_loading_tp2_test
  ninfer_glimmer_loading_tp1_test
  ninfer_glimmer_loading_tp2_real_test
  ninfer_glimmer_loading_embedding_host_tp2_test
  ninfer_glimmer_loading_embedding_host_tp1_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The Text forward below the Engine (glimmer_tf_driver.cpp): teacher-forcing dumps (tfdump/1),
# greedy generation by hand, and registered checks on the synthetic artifact with the reference's
# ids (NINFER_TEST_GLIMMER_SYNTH_IDS): prefill blocks of 1, 7 and 16 against token-by-token decode
# and four rows decoded together against each alone, bit for bit, at tp 2 (the two-device NVFP4
# shapes keep one arithmetic per column up to 16 columns; the one-device shapes do not); wide prompt
# calls, cut in slices, against calls that run whole, bit for bit; the calls of a prompt beside
# other lanes, whose last one alone would take another route of the global attention, against the
# calls of the lone prompt they are pieces of, bit for bit, on BF16 and on K8V4 global pages; the
# decode graph against eager. Without the artifact they skip (77).
set(NINFER_TEST_GLIMMER_SYNTH_IDS "" CACHE FILEPATH
  "Token ids (text or reference JSON) for the forward tests on the synthetic Glimmer artifact")
ninfer_add_test(ninfer_glimmer_tf_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/glimmer_tf_driver.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_glimmer_tf_driver PROPERTIES DISABLED TRUE)
set(NINFER_TEST_GLIMMER_SYNTH_LORA "" CACHE FILEPATH
  "Converted LoRA adapter of the synthetic Glimmer artifact (tools/ref_gl/synthetic.py gls-8l-lora)")
set(glimmer_forward_args)
if(NINFER_TEST_GLIMMER_SYNTH_ARTIFACT AND NINFER_TEST_GLIMMER_SYNTH_IDS)
  set(glimmer_forward_args --artifact "${NINFER_TEST_GLIMMER_SYNTH_ARTIFACT}"
    --ids "${NINFER_TEST_GLIMMER_SYNTH_IDS}")
endif()
# tp 2 against tp 1 in blocks of 16 (A16 on every projection at both widths): KL of the capped
# logits within twice the synthetic reference's floor-a16 distance from its FP64 oracle
# (floor-a16/gls-8l-corto.json: KL mean 4.42e-2, max 9.39e-2), every replicated value
# bit-identical on the two ranks.
add_test(NAME ninfer_glimmer_forward_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode tp-parity --block 16
  --kl-mean 8.85e-2 --kl-max 1.88e-1)
add_test(NAME ninfer_glimmer_forward_blocks_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode blocks --tp 2 --block 1,7,16
  --lanes 4)
add_test(NAME ninfer_glimmer_forward_chunks_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode chunks --tp 2 --length 9100
  --block 768,1500,2048,2900,4096)
add_test(NAME ninfer_glimmer_forward_pieces_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode chunks --tp 2 --length 35016
  --block 2048/4096)
add_test(NAME ninfer_glimmer_forward_pieces_k8v4_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode chunks --tp 2 --length 6344
  --block 2048/4096 --kv k8v4)
add_test(NAME ninfer_glimmer_forward_graph_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_forward_args} --mode generate --tp 2 --block 16
  --max-new 32 --graph-check)
set_tests_properties(
  ninfer_glimmer_forward_tp2_test
  ninfer_glimmer_forward_blocks_tp2_test
  ninfer_glimmer_forward_chunks_tp2_test
  ninfer_glimmer_forward_pieces_tp2_test
  ninfer_glimmer_forward_pieces_k8v4_tp2_test
  ninfer_glimmer_forward_graph_tp2_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)
# The same checks with an adapter on the text layers.
set(glimmer_lora_args)
if(glimmer_forward_args AND NINFER_TEST_GLIMMER_SYNTH_LORA)
  set(glimmer_lora_args ${glimmer_forward_args} --lora "${NINFER_TEST_GLIMMER_SYNTH_LORA}")
endif()
# The comparison with tp 1 sees a correction that misses the all-reduce, or enters on one rank only.
add_test(NAME ninfer_glimmer_forward_lora_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_lora_args} --mode tp-parity --block 16
  --kl-mean 8.85e-2 --kl-max 1.88e-1)
add_test(NAME ninfer_glimmer_forward_lora_blocks_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_lora_args} --mode blocks --tp 2 --block 1,7,16
  --lanes 4)
add_test(NAME ninfer_glimmer_forward_lora_chunks_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_lora_args} --mode chunks --tp 2 --length 9100
  --block 768,1500,2048,2900,4096)
add_test(NAME ninfer_glimmer_forward_lora_graph_tp2_test
  COMMAND ninfer_glimmer_tf_driver ${glimmer_lora_args} --mode generate --tp 2 --block 16
  --max-new 32 --graph-check)
# Each operand's adapter reaches the logits on every route: a decode token, a block of 16 and a
# prompt chunk, on one device and on two.
foreach(tp 1 2)
  add_test(NAME ninfer_glimmer_forward_lora_operands_tp${tp}_test
    COMMAND ninfer_glimmer_tf_driver ${glimmer_lora_args} --mode lora --tp ${tp} --block 1,16,512)
endforeach()
set_tests_properties(
  ninfer_glimmer_forward_lora_operands_tp1_test
  ninfer_glimmer_forward_lora_operands_tp2_test
  ninfer_glimmer_forward_lora_tp2_test
  ninfer_glimmer_forward_lora_blocks_tp2_test
  ninfer_glimmer_forward_lora_chunks_tp2_test
  ninfer_glimmer_forward_lora_graph_tp2_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The decode step from the captured CUDA Graphs against the same step run eagerly, through the
# Program's execution (test_decode_graph.cpp): KV state and capped logits byte for byte after
# every step, one lane and four lanes decoded as rows of one call, on the synthetic artifact at
# tp 1 and tp 2 and on the real one at tp 2. The tp2_p2p and tp2_host cases apply the direct and
# configured-off peer policies before loading and assert the selected direct/host prefill transport
# and captured mailbox. Without the artifacts they skip (77).
ninfer_add_test(ninfer_glimmer_decode_graph_tp2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_graph.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime
  ARGS ${glimmer_synth_args} --tp 2)
add_test(NAME ninfer_glimmer_decode_graph_tp1_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 1)
add_test(NAME ninfer_glimmer_decode_graph_rows_tp2_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --lanes 4)
add_test(NAME ninfer_glimmer_decode_graph_tp2_real_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_real_args} --tp 2)
add_test(NAME ninfer_glimmer_decode_graph_k8v4_rows_tp2_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --lanes 4 --kv k8v4)
add_test(NAME ninfer_glimmer_decode_graph_tp2_p2p_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --require-p2p)
add_test(NAME ninfer_glimmer_decode_graph_tp2_host_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --no-tp-p2p)
set_tests_properties(
  ninfer_glimmer_decode_graph_tp2_test
  ninfer_glimmer_decode_graph_tp1_test
  ninfer_glimmer_decode_graph_rows_tp2_test
  ninfer_glimmer_decode_graph_tp2_real_test
  ninfer_glimmer_decode_graph_k8v4_rows_tp2_test
  ninfer_glimmer_decode_graph_tp2_p2p_test
  ninfer_glimmer_decode_graph_tp2_host_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# Prefix reuse through the public Engine on the real artifact at tp 2 (test_prefix_reuse.cpp):
# endpoint and prompt-anchor resumes against the same requests from the root, the same prompt asked
# again, two conversations that alternate, an eviction, an answer that outgrows the free pages and
# conversations that share their system message; blocks of 16 make the resumed and the cold runs
# compare bit for bit. Then the same with the drafter, and both on three lanes, where conversations
# also resume while the other lanes write. The shared system message once more with wide blocks,
# where only a prefill that always stops at its end gives the cold run's bits. The lanes with the
# drafter also on K8V4 global pages. Without the artifact they skip (77).
ninfer_add_test(ninfer_glimmer_prefix_reuse_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_reuse.cpp"
  LIBRARIES ninfer_engine
  ARGS ${glimmer_real_args} --tp 2 --prefill-chunk 16)
add_test(NAME ninfer_glimmer_prefix_reuse_dflash2_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_args} --tp 2 --prefill-chunk 16
  --draft-tokens 7)
add_test(NAME ninfer_glimmer_prefix_reuse_lanes_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_args} --tp 2 --prefill-chunk 16 --lanes 3)
add_test(NAME ninfer_glimmer_prefix_reuse_lanes_dflash2_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_args} --tp 2 --prefill-chunk 16 --lanes 3
  --draft-tokens 7)
add_test(NAME ninfer_glimmer_prefix_reuse_k8v4_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_args} --tp 2 --prefill-chunk 16 --lanes 3
  --draft-tokens 7 --kv k8v4)
add_test(NAME ninfer_glimmer_prefix_reuse_shared_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_args} --tp 2 --prefill-chunk 1024 --lanes 2
  --draft-tokens 7 --part shared)
# With an adapter, three lanes and the drafter: what the cache keeps was computed with the adapter.
set(NINFER_TEST_GLIMMER_LORA "" CACHE FILEPATH
  "Converted LoRA adapter of Muse Glimmer 1.5 (tools/convert/glimmer_lora.py) for the prefix reuse test")
set(glimmer_real_lora_args)
if(glimmer_real_args AND NINFER_TEST_GLIMMER_LORA)
  set(glimmer_real_lora_args ${glimmer_real_args} --lora "${NINFER_TEST_GLIMMER_LORA}")
endif()
add_test(NAME ninfer_glimmer_prefix_reuse_lora_test
  COMMAND ninfer_glimmer_prefix_reuse_test ${glimmer_real_lora_args} --tp 2 --prefill-chunk 16
  --lanes 3 --draft-tokens 7)
set_tests_properties(ninfer_glimmer_prefix_reuse_lora_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)
set_tests_properties(ninfer_glimmer_prefix_reuse_test ninfer_glimmer_prefix_reuse_dflash2_test
  ninfer_glimmer_prefix_reuse_lanes_test ninfer_glimmer_prefix_reuse_lanes_dflash2_test
  ninfer_glimmer_prefix_reuse_k8v4_test ninfer_glimmer_prefix_reuse_shared_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The context cache of the Program (test_context_cache.cpp): the real Program and ResourceManager
# over a model of the execution whose every value depends on all the state visible at its position,
# against the same requests from the root: conversations that alternate, anchors, prompts asked
# again, evictions, lease growth, shared leading blocks, cancellations, failures and a random mix,
# on one lane and on several (CPU only, no artifact).
ninfer_add_test(ninfer_glimmer_context_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_cache.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime)

# How a prompt is cut into calls and a call into slices, over every length (CPU only).
ninfer_add_test(ninfer_glimmer_prefill_slices_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_slices.cpp"
  LIBRARIES ninfer_model_runtime)

# The image tower's patch order and control tables against the reference's own functions (CPU
# only).
ninfer_add_test(ninfer_glimmer_vision_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_layout.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading ninfer_vision_frontend)

# The image tower below the Engine (glimmer_vision_driver.cpp): its stages on images' patch rows,
# compared off line with the reference's (tools/ref_gl/vision_ref.py), and the encode time.
ninfer_add_test(ninfer_glimmer_vision_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/glimmer_vision_driver.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_glimmer_vision_driver PROPERTIES DISABLED TRUE)

# Images through the public Engine (tests/models/vision/test_engine_vision.cpp) on the synthetic
# artifact with the tower added (tools/capy_flash/add_vision.py) at tp 2, the tower on rank 1: the
# prompt ceiling, determinism, chunks cut by images, four lanes against each alone, prefix reuse
# around images; and, on the released model with its tower, conversations that share their system
# message with other images, with the drafter. Without the artifacts they skip (77).
set(NINFER_TEST_GLIMMER_SYNTH_VISION_ARTIFACT "" CACHE FILEPATH
  "Synthetic Glimmer artifact with the vision component for ninfer_glimmer_engine_vision_test")
set(NINFER_TEST_GLIMMER_VISION_ARTIFACT "" CACHE FILEPATH
  "Muse Glimmer 1.5 artifact with the vision component for ninfer_glimmer_engine_vision_real_test")
set(glimmer_synth_vision_args)
if(NINFER_TEST_GLIMMER_SYNTH_VISION_ARTIFACT)
  set(glimmer_synth_vision_args --artifact "${NINFER_TEST_GLIMMER_SYNTH_VISION_ARTIFACT}")
endif()
set(glimmer_real_vision_args)
if(NINFER_TEST_GLIMMER_VISION_ARTIFACT)
  set(glimmer_real_vision_args --artifact "${NINFER_TEST_GLIMMER_VISION_ARTIFACT}")
endif()
# The tower's parents in one mapped page-locked host copy each, beside the token embedding's.
add_test(NAME ninfer_glimmer_loading_vision_tp2_test
  COMMAND ninfer_glimmer_loading_tp2_test ${glimmer_synth_vision_args} --tp 2 --vision
  --embedding-host)
ninfer_add_test(ninfer_glimmer_engine_vision_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../vision/test_engine_vision.cpp"
  LIBRARIES ninfer_engine ninfer::json
  ARGS ${glimmer_synth_vision_args} --tp 2 --vision-device 1)
add_test(NAME ninfer_glimmer_engine_vision_real_test
  COMMAND ninfer_glimmer_engine_vision_test ${glimmer_real_vision_args} --tp 2 --vision-device 1
  --draft-tokens 7 --part kept)
set_tests_properties(ninfer_glimmer_loading_vision_tp2_test
  ninfer_glimmer_engine_vision_test ninfer_glimmer_engine_vision_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The Program-level transport driver and comparator
# (program_transport_driver.cpp, program_transport_compare.cpp): loads a synthetic Glimmer
# artifact, applies peer policy before loading, constructs the production ProgramExecution and
# asserts the selected prefill-overlap status; compares the 2x2 matrix of call width 2,048
# (sliced) and 512 (whole) over the direct and configured-off arms with three observation
# checkpoints (immediately after prefill, after the first continuation step or verification round,
# and at the end), including metadata for both ranks' KV bytes, nonempty capped logits and the
# drafter's context/pending frontiers. The DFlash2 matrix checks the materialized context at prompt
# completion and pending features after the first round. The vision matrix places one synthetic
# image across the 1,024-column slice boundary of a 2,048-token call and requires that geometry on
# the wide arms. Each arm is a fresh process.
# Without the artifact, its component, or direct peer access these skip (77).
ninfer_add_test(ninfer_glimmer_program_transport_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/program_transport_driver.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime)
set_tests_properties(ninfer_glimmer_program_transport_driver PROPERTIES DISABLED TRUE)
ninfer_add_test(ninfer_glimmer_program_transport_compare
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/program_transport_compare.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_glimmer_program_transport_compare PROPERTIES DISABLED TRUE)
add_test(NAME ninfer_glimmer_program_transport_tp2_test
  COMMAND ninfer_glimmer_program_transport_compare
  --driver ninfer_glimmer_program_transport_driver ${glimmer_synth_args})
add_test(NAME ninfer_glimmer_program_transport_dflash2_tp2_test
  COMMAND ninfer_glimmer_program_transport_compare
  --driver ninfer_glimmer_program_transport_driver ${glimmer_synth_args} --draft-tokens 7)
add_test(NAME ninfer_glimmer_program_transport_vision_tp2_test
  COMMAND ninfer_glimmer_program_transport_compare
  --driver ninfer_glimmer_program_transport_driver ${glimmer_synth_vision_args} --vision)
add_test(NAME ninfer_glimmer_program_transport_vision_real_test
  COMMAND ninfer_glimmer_program_transport_compare
  --driver ninfer_glimmer_program_transport_driver ${glimmer_real_vision_args} --vision)
set_tests_properties(
  ninfer_glimmer_program_transport_tp2_test
  ninfer_glimmer_program_transport_dflash2_tp2_test
  ninfer_glimmer_program_transport_vision_tp2_test
  ninfer_glimmer_program_transport_vision_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# Public-Engine transport exactness driver and comparator
# (engine_transport_driver.cpp, engine_transport_compare.cpp): a fresh Engine process per arm with
# prefix reuse disabled, greedy sampling and CUDA Graphs enabled, asserting the selected eager and
# prefill transports and captured mailbox. It compares generated tokens, accepted draft counts,
# finish reason and prompt/cached-prefix counts at chunk widths 4,096 and 2,048, an exact-width
# unsliced control, DFlash2 (requiring verification rounds), and deterministic vision prompts whose
# image geometry is verified against the production slice rule. The narrow chunk-16 vision case
# remains as image-chunk scheduler coverage; the sliced vision cases require an image crossing a
# slice boundary inside a prefill call. Each skips (77) without its artifact or direct peer access.
ninfer_add_test(ninfer_glimmer_engine_transport_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/engine_transport_driver.cpp"
  LIBRARIES ninfer_engine ninfer::json)
set_tests_properties(ninfer_glimmer_engine_transport_driver PROPERTIES DISABLED TRUE)
ninfer_add_test(ninfer_glimmer_engine_transport_compare
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/engine_transport_compare.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_glimmer_engine_transport_compare PROPERTIES DISABLED TRUE)
add_test(NAME ninfer_glimmer_engine_transport_4096_tp2_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_synth_args}
  --prefill-chunk 4096 --prompt-length 9100 --generate 16)
add_test(NAME ninfer_glimmer_engine_transport_2048_tp2_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_synth_args}
  --prefill-chunk 2048 --prompt-length 9100 --generate 16)
add_test(NAME ninfer_glimmer_engine_transport_unsliced_tp2_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_synth_args}
  --prefill-chunk 512 --prompt-length 512 --generate 16)
add_test(NAME ninfer_glimmer_engine_transport_dflash2_tp2_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_synth_args}
  --prefill-chunk 2048 --prompt-length 9100 --generate 16 --draft-tokens 7)
add_test(NAME ninfer_glimmer_engine_transport_vision_real_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_real_vision_args}
  --prefill-chunk 16 --prompt-length 0 --generate 16 --vision)
add_test(NAME ninfer_glimmer_engine_transport_vision_sliced_tp2_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_synth_vision_args}
  --prefill-chunk 2048 --prompt-length 0 --generate 16 --vision --require-sliced-image)
add_test(NAME ninfer_glimmer_engine_transport_vision_sliced_real_test
  COMMAND ninfer_glimmer_engine_transport_compare
  --driver ninfer_glimmer_engine_transport_driver ${glimmer_real_vision_args}
  --prefill-chunk 2048 --prompt-length 0 --generate 8 --vision --require-sliced-image)
set_tests_properties(
  ninfer_glimmer_engine_transport_4096_tp2_test
  ninfer_glimmer_engine_transport_2048_tp2_test
  ninfer_glimmer_engine_transport_unsliced_tp2_test
  ninfer_glimmer_engine_transport_dflash2_tp2_test
  ninfer_glimmer_engine_transport_vision_real_test
  ninfer_glimmer_engine_transport_vision_sliced_tp2_test
  ninfer_glimmer_engine_transport_vision_sliced_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The frontend's tests and the drafter's join with their own fragments.
include(${CMAKE_CURRENT_LIST_DIR}/frontend_tests.cmake OPTIONAL)
include(${CMAKE_CURRENT_LIST_DIR}/dflash2_tests.cmake OPTIONAL)
