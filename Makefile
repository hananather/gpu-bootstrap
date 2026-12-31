# Native build for gpu-bootstrap (C11/OpenMP/AVX-512 + Apple Metal + optional CUDA).
#
# Usage:
#   make              # Build libgpubootstrap.{so,dylib} and libgpubootstrap.a
#   make test         # Build and run native C (+ Metal on macOS) test suite
#   make bench        # Build and run native C (+ Metal on macOS) benchmark CLI
#   make USE_CUDA=1   # Also compile native CUDA kernels and CUDA test/bench via nvcc
#   make clean        # Remove build artifacts

CC        ?= cc
NVCC      ?= nvcc
UNAME_S   := $(shell uname -s)
BUILD_DIR := build

CFLAGS_COMMON := -std=c11 -O3 -Wall -Wextra -Werror -fPIC -Iinclude
ifndef PORTABLE
  CFLAGS_COMMON += -march=native
endif

# Probe OpenMP support cleanly on the active C compiler (compile + link check).
HAS_OPENMP := $(shell printf 'int omp_get_max_threads(void);\nint main(void){return omp_get_max_threads();}\n' | $(CC) -x c -fopenmp - -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_OPENMP),1)
  CFLAGS_COMMON += -fopenmp
  LDFLAGS_EXTRA += -fopenmp
endif

CPU_SRCS := src/cpu/rao_wu.c src/cpu/iid.c src/cpu/implicit_gemm.c src/cpu/stats.c src/cpu/runtime.c
CPU_OBJS := $(patsubst src/cpu/%.c,$(BUILD_DIR)/cpu_%.o,$(CPU_SRCS))
LIB_OBJS := $(CPU_OBJS)
LIBS     := -lm

ifeq ($(UNAME_S),Darwin)
  SHLIB       := $(BUILD_DIR)/libgpubootstrap.dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libgpubootstrap.dylib
  CFLAGS_COMMON += -DGPU_BOOTSTRAP_HAS_METAL
  METAL_OBJ   := $(BUILD_DIR)/metal_host.o
  LIB_OBJS    += $(METAL_OBJ)
  LIBS        += -framework Metal -framework Foundation
else
  SHLIB       := $(BUILD_DIR)/libgpubootstrap.so
  SHLIB_FLAGS := -shared
endif

STLIB := $(BUILD_DIR)/libgpubootstrap.a

ifeq ($(USE_CUDA),1)
  CUDA_ARCH     ?= sm_90
  CFLAGS_COMMON += -DGPU_BOOTSTRAP_HAS_CUDA
  NVCCFLAGS     := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude --compiler-options -fPIC
  CUDA_OBJS     := $(BUILD_DIR)/cuda_rao_wu.o $(BUILD_DIR)/cuda_iid.o
  LIB_OBJS      += $(CUDA_OBJS)
  LIBS          += -lcudart -lstdc++
  LINK_CC       := $(NVCC)
else
  LINK_CC       := $(CC)
endif

.PHONY: all lib test bench clean

all: lib

lib: $(SHLIB) $(STLIB)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cpu_%.o: src/cpu/%.c include/gpu_bootstrap.h include/philox_cpu.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

ifeq ($(UNAME_S),Darwin)
$(METAL_OBJ): src/metal/metal_host.m include/gpu_bootstrap.h | $(BUILD_DIR)
	$(CC) -O3 -Wall -Wextra -Werror -fPIC -fobjc-arc -Iinclude \
	  -DGPU_BOOTSTRAP_METAL_SHADER_PATH=\"$(CURDIR)/src/metal/rao_wu.metal\" \
	  -c $< -o $@
endif

ifeq ($(USE_CUDA),1)
$(BUILD_DIR)/cuda_%.o: src/cuda/%.cu include/gpu_bootstrap.h include/philox_cuda.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
endif

$(SHLIB): $(LIB_OBJS)
ifeq ($(USE_CUDA),1)
	$(NVCC) -shared -o $@ $(LIB_OBJS) $(LDFLAGS_EXTRA) $(LIBS)
else
	$(CC) $(SHLIB_FLAGS) -o $@ $(LIB_OBJS) $(LDFLAGS_EXTRA) $(LIBS)
endif

$(STLIB): $(LIB_OBJS)
	ar rcs $@ $(LIB_OBJS)

$(BUILD_DIR)/test_core: tests/test_core.c $(STLIB) include/gpu_bootstrap.h
	$(CC) $(CFLAGS_COMMON) $< $(STLIB) -o $@ $(LDFLAGS_EXTRA) $(LIBS)

$(BUILD_DIR)/bench_cpu: bench/bench_main.c $(STLIB) include/gpu_bootstrap.h
	$(CC) $(CFLAGS_COMMON) $< $(STLIB) -o $@ $(LDFLAGS_EXTRA) $(LIBS)

ifeq ($(USE_CUDA),1)
$(BUILD_DIR)/test_cuda: tests/test_cuda.cu $(STLIB) include/gpu_bootstrap.h
	$(NVCC) $(NVCCFLAGS) $< $(STLIB) -o $@ $(LDFLAGS_EXTRA) $(LIBS)

$(BUILD_DIR)/bench_cuda: bench/bench_cuda.cu $(STLIB) include/gpu_bootstrap.h
	$(NVCC) $(NVCCFLAGS) $< $(STLIB) -o $@ $(LDFLAGS_EXTRA) $(LIBS)
endif

test: $(BUILD_DIR)/test_core $(if $(filter 1,$(USE_CUDA)),$(BUILD_DIR)/test_cuda)
	./$(BUILD_DIR)/test_core
ifeq ($(USE_CUDA),1)
	./$(BUILD_DIR)/test_cuda
endif

bench: $(BUILD_DIR)/bench_cpu $(if $(filter 1,$(USE_CUDA)),$(BUILD_DIR)/bench_cuda)
	./$(BUILD_DIR)/bench_cpu
ifeq ($(USE_CUDA),1)
	./$(BUILD_DIR)/bench_cuda
endif

clean:
	rm -rf $(BUILD_DIR)
