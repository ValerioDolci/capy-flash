# Mistral 5 (NemoChonk Nano) family: config, logical parameters, loading and sharding
# (ninfer_model_loading); parameters, forward and decoder state (ninfer_model_runtime).
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/bindings.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/sharding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/split_parents.cpp"
)

target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/kv_staging.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/m5_tfdump.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/tp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/tp2/exchange_prefetch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state/decoder_state.cpp"
)

include("${CMAKE_CURRENT_LIST_DIR}/frontend_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/experts_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/program_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/engine_sources.cmake")
