add_library(ninfer_text STATIC
  unicode.cpp
  script_mask.cpp
  bpe.cpp
  utf8_stream.cpp
  tokenizer_json.cpp
  word_split.cpp
  o200k_tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
ninfer_internal_includes(ninfer_text)
target_include_directories(ninfer_text PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
# text/bpe_merges.h and text/tokenizer_json.h read tokenizer files; their users link ninfer::json
# themselves.
target_link_libraries(ninfer_text PRIVATE ninfer::json)
# utf8proc is compiled in, not imported from a DLL (its header defaults to dllimport on Windows).
target_compile_definitions(ninfer_text PUBLIC UTF8PROC_STATIC)

# Language evaluation reuses the engine's Unicode and JSON dependencies.
target_sources(ninfer_jinja PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/jinja.cpp)
ninfer_internal_includes(ninfer_jinja)
target_include_directories(ninfer_jinja PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer_jinja PRIVATE ninfer_text ninfer::json)

# Structured output: GBNF / JSON Schema / regex / choice compiled by XGrammar. Linked by the
# frontends through ninfer_output_constraint (models/CMakeLists.txt).
add_library(ninfer_grammar STATIC grammar.cpp json_schema.cpp schema_composition.cpp json_input.cpp
  constraint_limits.cpp)
ninfer_internal_includes(ninfer_grammar)
target_include_directories(ninfer_grammar PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_grammar SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)
target_link_libraries(ninfer_grammar PRIVATE ninfer_xgrammar ninfer_text ninfer::json)
