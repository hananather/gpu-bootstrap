cmake_minimum_required(VERSION 3.18)
project(gpu_bootstrap VERSION 0.1.0 LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(GPU_BOOTSTRAP_CUDA "Build native CUDA kernels with nvcc" OFF)
option(GPU_BOOTSTRAP_PORTABLE "Build without -march=native" OFF)
option(GPU_BOOTSTRAP_BUILD_TESTS "Build native C/CUDA test binaries" ON)
option(GPU_BOOTSTRAP_BUILD_BENCH "Build native C/CUDA benchmark binaries" ON)

set(GB_SOURCES
  src/cpu/rao_wu.c
  src/cpu/iid.c
  src/cpu/implicit_gemm.c
  src/cpu/stats.c
  src/cpu/runtime.c
)

if(APPLE)
  enable_language(OBJC)
  list(APPEND GB_SOURCES src/metal/metal_host.m)
endif()

if(GPU_BOOTSTRAP_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 90)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  list(APPEND GB_SOURCES src/cuda/rao_wu.cu src/cuda/iid.cu src/cuda/implicit_gemm.cu)
endif()

add_library(gpubootstrap SHARED ${GB_SOURCES})
target_include_directories(gpubootstrap PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(gpubootstrap PRIVATE
  "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Werror>"
  "$<$<COMPILE_LANGUAGE:OBJC>:-Wall;-Wextra;-Werror;-fobjc-arc>"
)

if(NOT GPU_BOOTSTRAP_PORTABLE)
  target_compile_options(gpubootstrap PRIVATE "$<$<COMPILE_LANGUAGE:C>:-march=native>")
endif()

find_package(OpenMP)
if(OpenMP_C_FOUND)
  target_link_libraries(gpubootstrap PRIVATE OpenMP::OpenMP_C)
endif()

target_link_libraries(gpubootstrap PRIVATE m)

if(APPLE)
  target_compile_definitions(gpubootstrap PRIVATE
    GPU_BOOTSTRAP_HAS_METAL=1
    GPU_BOOTSTRAP_HAS_ACCELERATE=1
    ACCELERATE_NEW_LAPACK=1
  )
  target_link_libraries(gpubootstrap PRIVATE
    "-framework Metal" "-framework Foundation" "-framework Accelerate"
  )
endif()

if(GPU_BOOTSTRAP_CUDA)
  target_compile_definitions(gpubootstrap PRIVATE GPU_BOOTSTRAP_HAS_CUDA=1)
endif()

if(GPU_BOOTSTRAP_BUILD_TESTS)
  enable_testing()
  add_executable(test_core tests/test_core.c)
  target_link_libraries(test_core PRIVATE gpubootstrap m)
  target_compile_options(test_core PRIVATE -Wall -Wextra -Werror)
  add_test(NAME core_c_tests COMMAND test_core WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  if(GPU_BOOTSTRAP_CUDA)
    add_executable(test_cuda tests/test_cuda.cu)
    target_link_libraries(test_cuda PRIVATE gpubootstrap m)
    add_test(NAME cuda_tests COMMAND test_cuda WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
endif()

if(GPU_BOOTSTRAP_BUILD_BENCH)
  add_executable(bench_cpu benchmarks/native/bench_main.c)
  target_link_libraries(bench_cpu PRIVATE gpubootstrap m)
  target_compile_options(bench_cpu PRIVATE -Wall -Wextra -Werror)

  if(GPU_BOOTSTRAP_CUDA)
    add_executable(bench_cuda benchmarks/native/bench_cuda.cu)
    target_link_libraries(bench_cuda PRIVATE gpubootstrap m)
  endif()
endif()
