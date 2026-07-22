cmake_minimum_required(VERSION 3.20)
project(llm_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ENABLE_ASAN "Build with AddressSanitizer (ADR-021)" OFF)

# --- Shared strictness flags (ADR-021: /W4 /permissive-, warnings-as-errors) ---
add_library(engine_flags INTERFACE)
if(MSVC)
  target_compile_options(engine_flags INTERFACE /W4 /permissive- /WX /EHsc /utf-8)
  if(ENABLE_ASAN)
    target_compile_options(engine_flags INTERFACE /fsanitize=address)
    target_compile_definitions(engine_flags INTERFACE _DISABLE_VECTOR_ANNOTATION _DISABLE_STRING_ANNOTATION)
  endif()
else()
  target_compile_options(engine_flags INTERFACE -Wall -Wextra -Werror)
  if(ENABLE_ASAN)
    target_compile_options(engine_flags INTERFACE -fsanitize=address -fno-omit-frame-pointer)
    target_link_options(engine_flags INTERFACE -fsanitize=address)
  endif()
endif()

# --- The engine core library (no I/O policy; ADR-016). Grows per phase. ---
add_library(engine_core
  src/ops.cpp
  src/ops_avx2.cpp
  src/ops_avx512.cpp
  src/quant.cpp
  src/result.cpp
  src/loader.cpp
  src/forward.cpp
  src/tokenizer.cpp
  src/sampler.cpp
  src/runtime.cpp
  src/generate.cpp
  src/threadpool.cpp
  src/platform.cpp
  src/gguf.cpp
  src/speculative.cpp
  src/sanitize.cpp
)
target_include_directories(engine_core PUBLIC include)
target_link_libraries(engine_core PUBLIC engine_flags)

# The AVX2 kernel is the ONLY unit built with AVX2 codegen (ADR-008); the rest
# stays generic so the binary runs on pre-AVX2 CPUs (runtime dispatch decides).
if(MSVC)
  set_source_files_properties(src/ops_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/ops_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties(src/ops_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  set_source_files_properties(src/ops_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw")
endif()

# --- The CLI app (thin; ADR-016) ---
add_executable(llm app/main.cpp)
target_link_libraries(llm PRIVATE engine_core)

# --- Tests (no external framework; ADR-017) ---
enable_testing()
add_executable(unit_tests
  tests/main.cpp
  tests/test_ops.cpp
  tests/test_result.cpp
  tests/test_loader.cpp
  tests/test_forward.cpp
  tests/test_tokenizer.cpp
  tests/test_generation.cpp
  tests/test_threads.cpp
  tests/test_simd.cpp
  tests/test_quant.cpp
  tests/test_gguf.cpp
  tests/test_speculative.cpp
  tests/test_sanitize.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(engine_core PUBLIC Threads::Threads)
target_link_libraries(unit_tests PRIVATE engine_core)
target_compile_definitions(unit_tests PRIVATE MODEL_DIR="${CMAKE_SOURCE_DIR}/models")
add_test(NAME unit COMMAND unit_tests)
