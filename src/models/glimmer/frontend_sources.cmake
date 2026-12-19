# Muse Glimmer frontend: tokenizer, chat template, prompt preparation and output sessions behind
# the Engine's frontend contract. A library of its own, linked by the glimmer model instance; text
# only.
add_library(ninfer_glimmer_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
)
ninfer_internal_includes(ninfer_glimmer_frontend)
# Fine Unicode categories of the o200k pre-tokenization and of the parser's \w come from utf8proc.
target_include_directories(ninfer_glimmer_frontend PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer_glimmer_frontend
  PUBLIC ninfer_text ninfer_jinja ninfer::json PRIVATE ninfer_runtime_support)
