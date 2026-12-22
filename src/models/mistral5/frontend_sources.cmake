# Mistral 5 frontend (library ninfer_mistral5_frontend): tekken tokenizer, chat template v15,
# output parser, image processor and prompt preparation behind the Engine's frontend contract.
add_library(ninfer_mistral5_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
)
ninfer_internal_includes(ninfer_mistral5_frontend)
# Fine Unicode categories of the tekken pre-tokenization come from utf8proc directly.
target_include_directories(ninfer_mistral5_frontend PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer_mistral5_frontend PUBLIC ninfer_text ninfer::json ninfer_vision_frontend
  PRIVATE ninfer_runtime_support ninfer_media_decode)
