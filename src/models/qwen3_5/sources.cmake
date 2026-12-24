# Qwen family (Qwen3.5 dense and Qwen4Exp): one manifest per layer.
include("${CMAKE_CURRENT_LIST_DIR}/loading_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/frontend_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/execution_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/program_sources.cmake")

# The model instance joins ninfer_engine, where the common Engine cores it instantiates live.
target_sources(ninfer_engine PRIVATE "${CMAKE_CURRENT_LIST_DIR}/instance.cpp")
