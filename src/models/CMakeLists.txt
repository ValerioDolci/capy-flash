# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops)

include(vision/frontend_sources.cmake)

add_library(ninfer_model_runtime STATIC)
ninfer_internal_includes(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support ninfer_vision_frontend
  PRIVATE ninfer_media_decode ninfer_jinja)

include(vision/program_sources.cmake)
include(qwen3_5/loading_sources.cmake)
include(qwen3_5/frontend_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(inkling2/sources.cmake)
include(inkling2/frontend_sources.cmake)
include(mistral5/sources.cmake)
include(mistral5/frontend_sources.cmake)
include(mistral5/experts_sources.cmake)
include(mistral5/program_sources.cmake)
include(glimmer/sources.cmake)
include(glimmer/frontend_sources.cmake)
include(glimmer/dflash2_sources.cmake)
