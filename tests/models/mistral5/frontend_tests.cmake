# Mistral 5 frontend against mistral_common and vLLM's MistralParser (tokenizer_fixture.json,
# written by tools/ref_m5/tokenizer_fixtures.py). Point NINFER_TEST_MISTRAL5_TOKENIZER_DIR at a
# checkpoint directory with tekken.json (and params.json); without it the test skips.
# NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM adds the tool's --random-out strings (4 000 by default).
set(NINFER_TEST_MISTRAL5_TOKENIZER_DIR "" CACHE PATH
  "Mistral 5 checkpoint directory with tekken.json for ninfer_mistral5_frontend_test")
set(NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM "" CACHE FILEPATH
  "Random strings with reference ids (tokenizer_fixtures.py --random-out)")
ninfer_add_test(ninfer_mistral5_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_mistral5_frontend)
set_tests_properties(ninfer_mistral5_frontend_test PROPERTIES SKIP_RETURN_CODE 77)
set(mistral5_frontend_env)
if(NINFER_TEST_MISTRAL5_TOKENIZER_DIR)
  list(APPEND mistral5_frontend_env
    "NINFER_TEST_MISTRAL5_TOKENIZER_DIR=${NINFER_TEST_MISTRAL5_TOKENIZER_DIR}")
endif()
if(NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM)
  list(APPEND mistral5_frontend_env
    "NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM=${NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM}")
endif()
if(mistral5_frontend_env)
  set_tests_properties(ninfer_mistral5_frontend_test PROPERTIES ENVIRONMENT "${mistral5_frontend_env}")
endif()

# The image processor (token grid, OpenCV INTER_AREA) and the image rows of the chat; CPU only.
# The chat part needs NINFER_TEST_MISTRAL5_TOKENIZER_DIR and is left out without it.
ninfer_add_test(ninfer_mistral5_vision_processor_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_processor.cpp"
  LIBRARIES ninfer_mistral5_frontend)
if(mistral5_frontend_env)
  set_tests_properties(ninfer_mistral5_vision_processor_test PROPERTIES ENVIRONMENT "${mistral5_frontend_env}")
endif()
