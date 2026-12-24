target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/bindings.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/sharding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/text.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision_layout.cpp"
)

target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/tp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state/kv_state.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state/ring_kv.cpp"
)

include("${CMAKE_CURRENT_LIST_DIR}/frontend_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dflash2_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/engine_sources.cmake")
