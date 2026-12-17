# Test declarations are included from tests/CMakeLists.txt so executable paths and
# CTest working directories stay under build/tests.
function(ninfer_test_includes target)
  ninfer_internal_includes(${target})
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
endfunction()

# LIBRARIES are linked with ninfer_link_engine (cmake/NinferTargets.cmake). WRAP names symbols the
# test replaces with its __wrap_<symbol> at link time; the wrappers reach only code linked into the
# executable, so such a test links its libraries statically.
function(ninfer_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NEEDS_SOURCE_DIR" "" "SOURCES;LIBRARIES;ARGS;WRAP")
  add_executable(${name} ${arg_SOURCES})
  ninfer_test_includes(${name})
  if(arg_WRAP)
    target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
    list(TRANSFORM arg_WRAP PREPEND "LINKER:--wrap=")
    target_link_options(${name} PRIVATE ${arg_WRAP})
  else()
    ninfer_link_engine(${name} PRIVATE ${arg_LIBRARIES})
  endif()
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      NINFER_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      NINFER_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS})
endfunction()

# Apply these to the translation unit containing the oracle, including shared
# test support libraries. Executable options do not propagate into those libraries.
function(ninfer_op_oracle_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(ninfer_add_op_test name)
  ninfer_add_test(${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  ninfer_op_oracle_options(${name})
endfunction()
