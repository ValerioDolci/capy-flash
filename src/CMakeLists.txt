# Components own targets and dependencies; source manifests remain explicit.
add_subdirectory(core)
add_subdirectory(artifact)
add_subdirectory(text)
add_subdirectory(media)
add_subdirectory(ops)
add_subdirectory(runtime)
# After runtime: the model families add their Programs and instances to ninfer_engine.
add_subdirectory(models)

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_subdirectory(product)
  add_subdirectory(serve)
endif()

# Tests and benchmarks link the engine through one shared library holding, whole, every static
# library declared up to here (src/ and the bundled third_party/ code): one copy of the device code
# instead of one per executable (ninfer_link_engine). The RDC archives bring the device link they
# resolved themselves. The product programs keep linking the archives.
if(BUILD_TESTING OR NINFER_BUILD_BENCHMARKS)
  ninfer_static_libraries(${PROJECT_SOURCE_DIR} archives)
  list(JOIN archives "," whole)
  # A shared library needs a source of its own; all of its code comes from the archives.
  file(CONFIGURE OUTPUT ninfer_shared.cpp CONTENT "// Code from the archives linked whole.\n")
  add_library(ninfer_shared SHARED ${CMAKE_CURRENT_BINARY_DIR}/ninfer_shared.cpp)
  target_link_libraries(ninfer_shared
    PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${whole}>"
    # Engine headers expose the CUDA runtime API, which tests and benchmarks call directly.
    INTERFACE CUDA::cudart)
  target_link_options(ninfer_shared PRIVATE LINKER:--no-undefined)
  set_target_properties(ninfer_shared PROPERTIES
    NINFER_ARCHIVES "${archives}"
    NINFER_DEVICE_CODE ON)
endif()
