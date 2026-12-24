# Mistral 5 model instance. It joins ninfer_engine, where the common Engine cores it instantiates live.
target_sources(ninfer_engine PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/instance.cpp"
)
