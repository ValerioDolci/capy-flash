# Muse Glimmer frontend tests (CPU only); included by tests.cmake of the family.

# The reasoning effort of a Glimmer request through the serve translation: every protocol name
# against the template's four efforts (D13), thinking off, numbers rejected.
ninfer_add_test(ninfer_glimmer_effort_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_effort.cpp"
  LIBRARIES ninfer_serve)

# The tokenizer, chat template and output parser against the Hugging Face tokenizer and template
# and vLLM's MuseGlimmerToolParser (frontend_fixture.json, written by
# tools/ref_gl/frontend_fixtures.py). Point NINFER_TEST_GLIMMER_TOKENIZER_DIR at a Muse Glimmer
# checkpoint directory (tokenizer.json, tokenizer_config.json, generation_config.json,
# chat_template.jinja); without it the tests skip. NINFER_TEST_GLIMMER_TOKENIZER_RANDOM adds the
# tool's --random-out strings (4 000 by default).
set(NINFER_TEST_GLIMMER_TOKENIZER_DIR "" CACHE PATH
  "Muse Glimmer checkpoint directory with tokenizer files for the glimmer frontend tests")
set(NINFER_TEST_GLIMMER_TOKENIZER_RANDOM "" CACHE FILEPATH
  "Random strings with reference ids (frontend_fixtures.py --random-out)")
set(glimmer_frontend_env)
if(NINFER_TEST_GLIMMER_TOKENIZER_DIR)
  list(APPEND glimmer_frontend_env
    "NINFER_TEST_GLIMMER_TOKENIZER_DIR=${NINFER_TEST_GLIMMER_TOKENIZER_DIR}")
endif()
if(NINFER_TEST_GLIMMER_TOKENIZER_RANDOM)
  list(APPEND glimmer_frontend_env
    "NINFER_TEST_GLIMMER_TOKENIZER_RANDOM=${NINFER_TEST_GLIMMER_TOKENIZER_RANDOM}")
endif()
ninfer_add_test(ninfer_glimmer_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_glimmer_frontend)
set_tests_properties(ninfer_glimmer_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
if(glimmer_frontend_env)
  set_tests_properties(ninfer_glimmer_frontend_test PROPERTIES ENVIRONMENT "${glimmer_frontend_env}")
endif()

# The image processor through the common media preparation: patch payloads and grids against the
# reference processor's (vision_fixture.json, tools/ref_gl/vision_fixture.py), the item ceiling and
# video refused.
ninfer_add_test(ninfer_glimmer_vision_processor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_processor.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_glimmer_frontend ninfer_model_loading)

# The Frontend contract: preparation and prefix frontiers on the same fixture, the fixture's
# generated turns through output sessions in steps of 1 and 7 tokens, stop tokens and strings,
# the thinking budget, preview/discard/commit, continuation, guard tokens and sampling defaults;
# prompts with images (vision_fixture.json).
ninfer_add_test(ninfer_glimmer_frontend_contract_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_contract.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_glimmer_frontend)
set_tests_properties(ninfer_glimmer_frontend_contract_test PROPERTIES SKIP_RETURN_CODE 77)
if(glimmer_frontend_env)
  set_tests_properties(ninfer_glimmer_frontend_contract_test PROPERTIES
    ENVIRONMENT "${glimmer_frontend_env}")
endif()
