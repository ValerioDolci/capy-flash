# What the families' block drafters share: the DFlash2 geometry joins the loading library, the ranks
# and the DFlash2 core the runtime library.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dflash2_config.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dflash2_core.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ranks.cpp"
)
