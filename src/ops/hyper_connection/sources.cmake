target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/hyper_connection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/elementwise.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mix_h2048.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mix_small_t.cu"
  "${CMAKE_CURRENT_LIST_DIR}/up_collapse.cu"
  "${CMAKE_CURRENT_LIST_DIR}/up_rank640.cu"
)
