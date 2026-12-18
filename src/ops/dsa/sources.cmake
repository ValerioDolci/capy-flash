target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dsa.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/append.cu"
  "${CMAKE_CURRENT_LIST_DIR}/select.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention.cu"
)
