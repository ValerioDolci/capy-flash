target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/glimmer_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/qk_prep.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention.cu"
)
