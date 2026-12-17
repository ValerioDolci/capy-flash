# The host part of the Vision layer shared by the model families with a Vision tower: the media
# items of a prepared prompt, the cache of prepared media, the preparation of a prompt's media, the
# image resize of the processors, the check of the Engine's Vision options and the prefill plan of
# the items. The families' frontends, their Programs and the Engine link it.
add_library(ninfer_vision_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/sha256.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/media_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/media_preparation.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/image_resize.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/engine_options.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prefill_plan.cpp"
)
ninfer_internal_includes(ninfer_vision_frontend)
# The preparation worker pool (core/host_worker_pool.h) and the request's cancellation
# (CancellationView).
target_link_libraries(ninfer_vision_frontend PRIVATE ninfer_core ninfer_runtime_support)
