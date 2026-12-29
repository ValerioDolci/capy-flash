# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC config_members.cpp registry.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops)

include(vision/frontend_sources.cmake)

# Structured output of the model frontends: request matchers over text/grammar.h (XGrammar).
add_library(ninfer_output_constraint STATIC output_constraint.cpp)
ninfer_internal_includes(ninfer_output_constraint)
target_link_libraries(ninfer_output_constraint PUBLIC ninfer_grammar)

# What the families' frontend libraries share: the output session (frontend/output_session.h) and
# the chat frontend over the checkpoint's Jinja template (frontend/chat_frontend.h).
add_library(ninfer_frontend_support STATIC
  frontend/chat_context.cpp
  frontend/chat_frontend.cpp
  frontend/generation_config.cpp
  frontend/stop_strings.cpp)
ninfer_internal_includes(ninfer_frontend_support)
target_link_libraries(ninfer_frontend_support
  PUBLIC ninfer_text ninfer_jinja ninfer::json ninfer_vision_frontend ninfer_output_constraint)

add_library(ninfer_model_runtime STATIC)
ninfer_internal_includes(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support ninfer_vision_frontend
  PRIVATE ninfer_media_decode ninfer_jinja)

include(vision/program_sources.cmake)
include(context/sources.cmake)
include(drafters/sources.cmake)
include(lora/sources.cmake)

# The table of the families the Engine can load, what the lane families' startups share, and each
# family's own sources.cmake.
target_sources(ninfer_engine PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/families.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/lanes/logit_columns.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/lanes/options.cpp")
set(NINFER_MODEL_FAMILIES qwen3_5 inkling2 mistral5 glimmer)
foreach(family IN LISTS NINFER_MODEL_FAMILIES)
  include(${family}/sources.cmake)
endforeach()
