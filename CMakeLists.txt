cmake_minimum_required(VERSION 3.18)
project(gpu_bootstrap VERSION 0.1.0 LANGUAGES C)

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
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  list(APPEND GB_SOURCES src/cuda/rao_wu.cu src/cuda/iid.cu)
endif()

add_library(gpubootstrap SHARED ${GB_SOURCES})
target_include_directories(gpubootstrap PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(gpubootstrap PRIVATE
  $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>
  $<$<COMPILE_LANGUAGE:OBJC>:-O3 -Wall -Wextra -Werror -fobjc-arc>
)

if(NOT GPU_BOOTSTRAP_PORTABLE)
  target_compile_options(gpubootstrap PRIVATE $<$<COMPILE_LANGUAGE:C>:-march=native>)
endif()

find_package(OpenMP)
if(OpenMP_C_FOUND)
  target_link_libraries(gpubootstrap PUBLIC OpenMP::OpenMP_C)
endif()

target_link_libraries(gpubootstrap PUBLIC m)

if(APPLE)
  target_compile_definitions(gpubootstrap PRIVATE
    GPU_BOOTSTRAP_HAS_METAL=1
    GPU_BOOTSTRAP_METAL_SHADER_PATH="${CMAKE_CURRENT_SOURCE_DIR}/src/metal/rao_wu.metal"
  )
  target_link_libraries(gpubootstrap PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(GPU_BOOTSTRAP_CUDA)
  target_compile_definitions(gpubootstrap PRIVATE GPU_BOOTSTRAP_HAS_CUDA=1)
endif()

if(GPU_BOOTSTRAP_BUILD_TESTS)
  enable_testing()
  add_executable(test_core tests/test_core.c)
  target_link_libraries(test_core PRIVATE gpubootstrap)
  add_test(NAME core_c_tests COMMAND test_core)

  if(GPU_BOOTSTRAP_CUDA)
    add_executable(test_cuda tests/test_cuda.cu)
    target_link_libraries(test_cuda PRIVATE gpubootstrap)
    add_test(NAME cuda_tests COMMAND test_cuda)
  endif()
endif()

if(GPU_BOOTSTRAP_BUILD_BENCH)
  add_executable(bench_cpu bench/bench_main.c)
  target_link_libraries(bench_cpu PRIVATE gpubootstrap)

  if(GPU_BOOTSTRAP_CUDA)
    add_executable(bench_cuda bench/bench_cuda.cu)
    target_link_libraries(bench_cuda PRIVATE gpubootstrap)
  endif()
endif()
