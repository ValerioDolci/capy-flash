# Host (CPU) relu² routed-expert executor (HostRelu2Executor): plain C++, no CUDA. The AVX-512 BF16
# and AVX2 kernels carry their ISA in a #pragma GCC target after the includes and run only after
# the cpuid check. No FMA contraction: every FMA of the kernels is explicit, and the scalar sums
# fl32(w * o) and the activation round as written.
add_library(ninfer_host_relu2 STATIC
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_avx512.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_avx2.cpp")
ninfer_internal_includes(ninfer_host_relu2)
target_link_libraries(ninfer_host_relu2 PUBLIC ninfer_host_moe)
set_source_files_properties(
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_avx512.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/host_relu2_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_link_libraries(ninfer_ops PUBLIC ninfer_host_relu2)
target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/host_relu2_service.cpp")
