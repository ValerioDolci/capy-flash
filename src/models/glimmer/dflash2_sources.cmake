# The DFlash2 drafter of the glimmer family: its config and bindings join the loading library, its
# operands, forward and verification round the runtime library.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/draft/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/draft.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/draft/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/draft/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/round.cpp"
)
