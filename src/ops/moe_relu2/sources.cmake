target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/moe_relu2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wide.cu"
  "${CMAKE_CURRENT_LIST_DIR}/stream.cu"
)
