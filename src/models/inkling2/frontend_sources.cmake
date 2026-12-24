# Inkling 2 frontend: tokenizer, chat template, image processor, prompt preparation and output
# sessions behind the Engine's frontend contract. A library of its own, linked by the inkling2 model
# instance; images go through the Vision layer's media preparation (ninfer_vision_frontend) and the
# media decoder.
add_library(ninfer_inkling2_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/turn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
)
ninfer_internal_includes(ninfer_inkling2_frontend)
target_link_libraries(ninfer_inkling2_frontend
  PUBLIC ninfer_frontend_support
  PRIVATE ninfer_media_decode)
