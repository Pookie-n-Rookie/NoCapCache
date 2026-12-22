cmake_minimum_required(VERSION 3.20)
project(nocapcache LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Sanitizers: -DNC_SANITIZE=address | thread | undefined
set(NC_SANITIZE "" CACHE STRING "Sanitizer to enable")
if(NC_SANITIZE)
  add_compile_options(-fsanitize=${NC_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${NC_SANITIZE})
endif()

add_compile_options(-Wall -Wextra -Wshadow)

enable_testing()

set(NC_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/concepts)
add_subdirectory(concepts/00-foundations/reference-oracle)
add_subdirectory(concepts/00-foundations/timing-harness)
add_subdirectory(concepts/00-foundations/data-pipeline)
add_subdirectory(concepts/02-cache-methods/page-pool)
add_subdirectory(concepts/01-model/weight-format)
add_subdirectory(concepts/01-model/transformer)
add_subdirectory(concepts/05-benchmarks/cache-cliff)
