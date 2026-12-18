target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_product.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/replay_fold.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/conv_norm.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/conv_silu.cu"
  "${CMAKE_CURRENT_LIST_DIR}/output_gate_norm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/recurrent.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fold.cu"
  "${CMAKE_CURRENT_LIST_DIR}/decode_layer.cu"
  "${CMAKE_CURRENT_LIST_DIR}/chunked/prepare.cu"
  "${CMAKE_CURRENT_LIST_DIR}/chunked/recurrence.cu"
)
