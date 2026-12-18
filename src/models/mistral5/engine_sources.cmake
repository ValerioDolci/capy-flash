# Mistral 5 model instance and Engine family. They join ninfer_engine, where the common Engine
# cores they instantiate live; src/runtime/CMakeLists.txt includes this list after defining that
# target.
target_sources(ninfer_engine PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/instance.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/engine_family.cpp"
)
