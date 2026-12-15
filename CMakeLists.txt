# Mirror of the Makefile for IDE users (CLion, VSCode) and for `cmake --build`.
# The flags and the tool list are identical on purpose; they must stay in sync
# with the Makefile.
cmake_minimum_required(VERSION 3.20)
project(disk_ivfpq LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# GLOB + CONFIGURE_DEPENDS so the source list cannot drift from the
# Makefile's `$(wildcard src/*.cpp)`.
file(GLOB IVFPQ_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
list(SORT IVFPQ_SOURCES)

add_library(ivfpq_core STATIC ${IVFPQ_SOURCES})

target_include_directories(ivfpq_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# pread/mmap/posix_memalign are POSIX 2008 APIs; strict ANSI hides them.
target_compile_definitions(ivfpq_core PUBLIC
  _POSIX_C_SOURCE=200809L
  _FILE_OFFSET_BITS=64
)

target_compile_options(ivfpq_core PUBLIC
  -O3
  -g
  -Wall
  -Wextra
  -Werror
  -mavx2
  -fno-exceptions
  -fno-rtti
  -fno-omit-frame-pointer
  -pthread
)

find_package(Threads REQUIRED)
target_link_libraries(ivfpq_core PUBLIC Threads::Threads)

foreach(TOOL baseline_scan index_pack index_train ivfpq_search ivfpq_compare ivfpq_topk)
  add_executable(${TOOL} tools/${TOOL}.cpp)
  target_link_libraries(${TOOL} PRIVATE ivfpq_core)
endforeach()
