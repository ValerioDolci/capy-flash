# Muse Glimmer frontend: tokenizer, chat template, image processor, prompt preparation and output
# sessions behind the Engine's frontend contract. A library of its own, linked by the glimmer model
# instance; images go through the Vision layer's media preparation (ninfer_vision_frontend) and the
# media decoder, their patches in the tower's order (vision_layout.h, ninfer_model_loading).
add_library(ninfer_glimmer_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/turn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
)
ninfer_internal_includes(ninfer_glimmer_frontend)
# The Unicode categories of the parser's \w come from utf8proc.
target_include_directories(ninfer_glimmer_frontend PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer_glimmer_frontend
  PUBLIC ninfer_frontend_support
  PRIVATE ninfer_runtime_support ninfer_media_decode ninfer_model_loading)
