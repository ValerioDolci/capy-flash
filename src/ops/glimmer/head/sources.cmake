target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/glimmer_head.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/embedding.cu"
  "${CMAKE_CURRENT_LIST_DIR}/head.cu"
  "${CMAKE_CURRENT_LIST_DIR}/screen.cu"
)
