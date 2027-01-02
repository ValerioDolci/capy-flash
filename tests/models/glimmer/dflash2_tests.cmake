# The DFlash2 drafter's component config on the drafter checkpoint's config.json (a copy in this
# directory) and its rejections (CPU only).
ninfer_add_test(ninfer_glimmer_dflash2_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_config.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Tensor-parallel placement of every drafter parameter of the checkpoint's geometry, with and
# without --embedding-host, and its rejections (CPU only).
ninfer_add_test(ninfer_glimmer_dflash2_shard_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_shard.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Speculative rounds with the artifact's drafter against decoding without it, through the Program's
# execution (test_spec_round.cpp): the same tokens at K = 1, 3, 7 and 15 with the rounds' graphs,
# and at K = 3 eagerly, on the synthetic artifact (its random drafter proposes and the rounds
# verify, whatever it accepts) and on the real one, at tp 2: the two-device shapes give a round's
# columns the bits of decode steps, the one-device NVFP4 shapes do not. The sampled test draws at
# temperature 1 with the drafts drawn by the text's noise or by argmax. The drafter reads the output
# head through its screen, and all of it in the eager test and in the decode graph tests below.
# The p2p and host cases apply the direct and configured-off peer policies before loading and
# assert the selected prefill transport and captured mailbox. Without the artifacts they skip (77).
ninfer_add_test(ninfer_glimmer_spec_round_tp2_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_spec_round.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime
  ARGS ${glimmer_synth_args} --tp 2 --max-new 48 --draft-tokens 1,3,7,15)
add_test(NAME ninfer_glimmer_spec_round_tp2_p2p_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_synth_args} --tp 2 --max-new 48
  --draft-tokens 1,3,7,15 --require-p2p)
add_test(NAME ninfer_glimmer_spec_round_tp2_host_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_synth_args} --tp 2 --max-new 48
  --draft-tokens 1,3,7,15 --no-tp-p2p)
add_test(NAME ninfer_glimmer_spec_round_eager_tp2_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_synth_args} --tp 2 --max-new 48
  --draft-tokens 3 --eager --whole-head)
add_test(NAME ninfer_glimmer_spec_round_tp2_real_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_real_args} --tp 2 --max-new 64
  --draft-tokens 3,7,15)
# Rounds of 2, 3 and 4 rows on one group of lanes: every row's tokens against its prompt alone
# without the drafter, its accepted drafts against rounds of its own, two rows or all of them sampled,
# ordinary steps in between, rows that come and go.
add_test(NAME ninfer_glimmer_spec_round_rows_tp2_real_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_real_args} --tp 2 --max-new 64
  --draft-tokens 7 --rows 2,3,4)
add_test(NAME ninfer_glimmer_spec_round_sampled_tp2_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_synth_args} --tp 2 --max-new 48
  --draft-tokens 3,7 --seeds 1,2 --no-greedy)
add_test(NAME ninfer_glimmer_spec_round_sampled_tp2_real_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_real_args} --tp 2 --max-new 64
  --draft-tokens 7 --seeds 1,2 --no-greedy)
# Rounds that draft K tokens or 15 and verify as many as pay (--adaptive-draft 15): prices and
# extents that go through both blocks and every width.
add_test(NAME ninfer_glimmer_spec_round_adaptive_tp2_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_synth_args} --tp 2 --max-new 96
  --draft-tokens 3,7 --adaptive --seeds 1)
add_test(NAME ninfer_glimmer_spec_round_adaptive_tp2_real_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_real_args} --tp 2 --max-new 128
  --draft-tokens 7 --adaptive --seeds 1)
# With an adapter on the text layers (NINFER_TEST_GLIMMER_SYNTH_LORA, tests.cmake), greedy and
# sampled: the drafter reads the adapted layers' outputs and the adapted model verifies.
set(glimmer_spec_lora_args)
if(glimmer_synth_args AND NINFER_TEST_GLIMMER_SYNTH_LORA)
  set(glimmer_spec_lora_args ${glimmer_synth_args} --lora "${NINFER_TEST_GLIMMER_SYNTH_LORA}")
endif()
add_test(NAME ninfer_glimmer_spec_round_lora_tp2_test
  COMMAND ninfer_glimmer_spec_round_tp2_test ${glimmer_spec_lora_args} --tp 2 --max-new 48
  --draft-tokens 1,3,7,15 --seeds 1)
set_tests_properties(
  ninfer_glimmer_spec_round_lora_tp2_test
  ninfer_glimmer_spec_round_tp2_test
  ninfer_glimmer_spec_round_tp2_p2p_test
  ninfer_glimmer_spec_round_tp2_host_test
  ninfer_glimmer_spec_round_eager_tp2_test
  ninfer_glimmer_spec_round_tp2_real_test
  ninfer_glimmer_spec_round_rows_tp2_real_test
  ninfer_glimmer_spec_round_sampled_tp2_test
  ninfer_glimmer_spec_round_sampled_tp2_real_test
  ninfer_glimmer_spec_round_adaptive_tp2_test
  ninfer_glimmer_spec_round_adaptive_tp2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# The drafter replayed over a reference's rounds (drafter_replay.cpp; tools/ref_gl/dflash2_ref.py
# writes them from the reference checkpoints), from the whole output head and through its screen:
# the reference's target accepts nearly as many of its drafts as of the reference's. Without the
# artifact or the reference they skip (77).
set(NINFER_TEST_GLIMMER_DRAFTER_REFERENCE "" CACHE PATH
  "Reference rounds of the DFlash2 drafter (tools/ref_gl/dflash2_ref.py) for its replay tests")
set(glimmer_replay_args)
if(glimmer_real_args AND NINFER_TEST_GLIMMER_DRAFTER_REFERENCE)
  set(glimmer_replay_args ${glimmer_real_args}
    --reference "${NINFER_TEST_GLIMMER_DRAFTER_REFERENCE}" --tp 2 --least-accepted 0.9)
endif()
ninfer_add_test(ninfer_glimmer_drafter_replay
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/drafter_replay.cpp"
  LIBRARIES ninfer_model_runtime
  ARGS ${glimmer_replay_args})
add_test(NAME ninfer_glimmer_drafter_replay_screen
  COMMAND ninfer_glimmer_drafter_replay ${glimmer_replay_args} --screen)
set_tests_properties(ninfer_glimmer_drafter_replay ninfer_glimmer_drafter_replay_screen
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)

# --spec auto's choice between a round and an ordinary step and its step costs
# (program/drafter_choice.h, drafter_costs.h): the table and its calibration, rounds at short
# contexts, ordinary steps with spaced probes when rounds do not pay, back to rounds when the
# probes accept (CPU only).
ninfer_add_test(ninfer_glimmer_drafter_choice_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_drafter_choice.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glimmer/program/drafter_choice.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glimmer/program/drafter_costs.cpp"
  LIBRARIES ninfer_core)

# The drafts a round of --adaptive-draft verifies (program/speculative/width.h): the graph widths,
# free and dear columns, confident and doubtful blocks (CPU only).
ninfer_add_test(ninfer_glimmer_round_width_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_round_width.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/glimmer/program/speculative/width.cpp"
  LIBRARIES ninfer_core)

# Rounds and ordinary steps that feed the drafter (--spec auto) from the decode graph against the
# same calls run eagerly (test_decode_graph.cpp --auto): the same state bytes and tokens after
# every call, for one lane and for the rows of two and of four. Without the artifacts they skip
# (77).
add_test(NAME ninfer_glimmer_auto_decode_graph_tp2_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --auto 3)
foreach(lanes 2 4)
  add_test(NAME ninfer_glimmer_auto_decode_graph_rows${lanes}_tp2_test
    COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_synth_args} --tp 2 --lanes ${lanes}
    --auto 7)
endforeach()
add_test(NAME ninfer_glimmer_auto_decode_graph_tp2_real_test
  COMMAND ninfer_glimmer_decode_graph_tp2_test ${glimmer_real_args} --tp 2 --auto 7)
set_tests_properties(
  ninfer_glimmer_auto_decode_graph_tp2_test
  ninfer_glimmer_auto_decode_graph_rows2_tp2_test
  ninfer_glimmer_auto_decode_graph_rows4_tp2_test
  ninfer_glimmer_auto_decode_graph_tp2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RESOURCE_LOCK ninfer_gpu_memory)
