# Native build for gpu-bootstrap (C11/OpenMP/GCD/NEON/AVX + Apple Metal + optional CUDA).
#
# Usage:
#   make              # Build libgpubootstrap.{so,dylib} and libgpubootstrap.a
#   make test         # Build and run native C (+ Metal on macOS) test suite
#   make bench        # Build and run native C (+ Metal on macOS) benchmark CLI
#   make USE_CUDA=1   # Also compile native CUDA kernels and CUDA test/bench via nvcc
#   make PORTABLE=1   # Build without -march=native
#   make clean        # Remove build artifacts

CC        ?= cc
NVCC      ?= nvcc
UNAME_S   := $(shell uname -s)
BUILD_DIR := build

CFLAGS_COMMON := -std=c11 -O3 -Wall -Wextra -Werror -fPIC -Iinclude
ifneq ($(PORTABLE),1)
  CFLAGS_COMMON += -march=native
endif

# Probe OpenMP support cleanly on the active C compiler (compile + link check).
HAS_OPENMP := $(shell printf 'int omp_get_max_threads(void);\nint main(void){return omp_get_max_threads();}\n' | $(CC) -x c -fopenmp - -o /dev/null 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_OPENMP),1)
  CFLAGS_COMMON += -fopenmp
  CC_LDFLAGS    += -fopenmp
  NVCC_LDFLAGS  += -Xcompiler -fopenmp
endif

CPU_SRCS := src/cpu/rao_wu.c src/cpu/iid.c src/cpu/implicit_gemm.c src/cpu/stats.c src/cpu/runtime.c
CPU_OBJS := $(patsubst src/cpu/%.c,$(BUILD_DIR)/cpu_%.o,$(CPU_SRCS))
LIB_OBJS := $(CPU_OBJS)
LIBS     := -lm

ifeq ($(UNAME_S),Darwin)
  SHLIB       := $(BUILD_DIR)/libgpubootstrap.dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libgpubootstrap.dylib
  CFLAGS_COMMON += -DGPU_BOOTSTRAP_HAS_METAL -DGPU_BOOTSTRAP_HAS_ACCELERATE -DACCELERATE_NEW_LAPACK
  METAL_OBJ   := $(BUILD_DIR)/metal_host.o
  LIB_OBJS    += $(METAL_OBJ)
  LIBS        += -framework Metal -framework Foundation -framework Accelerate
else
  SHLIB       := $(BUILD_DIR)/libgpubootstrap.so
  SHLIB_FLAGS := -shared -Wl,-soname,libgpubootstrap.so
endif

STLIB := $(BUILD_DIR)/libgpubootstrap.a

ifeq ($(USE_CUDA),1)
  CUDA_ARCH     ?= sm_90
  CFLAGS_COMMON += -DGPU_BOOTSTRAP_HAS_CUDA
  NVCCFLAGS     := -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude --compiler-options -fPIC
  CUDA_OBJS     := $(BUILD_DIR)/cuda_rao_wu.o $(BUILD_DIR)/cuda_iid.o $(BUILD_DIR)/cuda_implicit_gemm.o
  LIB_OBJS      += $(CUDA_OBJS)
  LIBS          += -lcudart -lstdc++
  LINK_CC       := $(NVCC)
  LINK_LDFLAGS  := $(NVCC_LDFLAGS)
else
  LINK_CC       := $(CC)
  LINK_LDFLAGS  := $(CC_LDFLAGS)
endif

.PHONY: all lib test bench clean

all: lib

lib: $(SHLIB) $(STLIB)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/cpu_%.o: src/cpu/%.c src/cpu/parallel.h include/gpu_bootstrap.h include/philox_cpu.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

ifeq ($(UNAME_S),Darwin)
$(METAL_OBJ): src/metal/metal_host.m include/gpu_bootstrap.h | $(BUILD_DIR)
	$(CC) -O3 -Wall -Wextra -Werror -fPIC -fobjc-arc -Iinclude -c $< -o $@
endif

ifeq ($(USE_CUDA),1)
$(BUILD_DIR)/cuda_%.o: src/cuda/%.cu include/gpu_bootstrap.h include/philox_cuda.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
endif

$(SHLIB): $(LIB_OBJS)
ifeq ($(USE_CUDA),1)
	$(NVCC) -shared -o $@ $(LIB_OBJS) $(NVCC_LDFLAGS) $(LIBS)
else
	$(CC) $(SHLIB_FLAGS) -o $@ $(LIB_OBJS) $(CC_LDFLAGS) $(LIBS)
endif

$(STLIB): $(LIB_OBJS)
	ar rcs $@ $(LIB_OBJS)

$(BUILD_DIR)/test_core.o: tests/test_core.c include/gpu_bootstrap.h include/philox_cpu.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

$(BUILD_DIR)/test_core: $(BUILD_DIR)/test_core.o $(STLIB)
	$(LINK_CC) $(BUILD_DIR)/test_core.o $(STLIB) -o $@ $(LINK_LDFLAGS) $(LIBS)

$(BUILD_DIR)/bench_cpu.o: benchmarks/native/bench_main.c include/gpu_bootstrap.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_COMMON) -c $< -o $@

$(BUILD_DIR)/bench_cpu: $(BUILD_DIR)/bench_cpu.o $(STLIB)
	$(LINK_CC) $(BUILD_DIR)/bench_cpu.o $(STLIB) -o $@ $(LINK_LDFLAGS) $(LIBS)

ifeq ($(USE_CUDA),1)
$(BUILD_DIR)/test_cuda: tests/test_cuda.cu $(STLIB) include/gpu_bootstrap.h
	$(NVCC) $(NVCCFLAGS) $< $(STLIB) -o $@ $(NVCC_LDFLAGS) $(LIBS)

$(BUILD_DIR)/bench_cuda: benchmarks/native/bench_cuda.cu $(STLIB) include/gpu_bootstrap.h
	$(NVCC) $(NVCCFLAGS) $< $(STLIB) -o $@ $(NVCC_LDFLAGS) $(LIBS)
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
