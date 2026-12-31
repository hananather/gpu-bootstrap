/*
 * Runtime introspection, exported Philox/Lemire primitives, fallback backend
 * stubs (when compiled without Metal or CUDA), and optional Python C-extension
 * entrypoint.
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

int gb_threads_available(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int gb_simd_bits(void) {
#if defined(__AVX512F__)
  return 512;
#else
  return 0;
#endif
}

int gb_openmp_enabled(void) {
#ifdef _OPENMP
  return 1;
#else
  return 0;
#endif
}

void gb_philox4x32_r(uint32_t c[4], uint32_t k0, uint32_t k1, int rounds) {
  philox_rounds(c, k0, k1, rounds);
}

void gb_draw_indices_cpu(int64_t n_h, int64_t B, int64_t draws, uint32_t group, int64_t start,
                         uint32_t k0, uint32_t k1, uint32_t* out) {
  if (n_h <= 0 || B <= 0 || draws <= 0 || !out) return;
  uint32_t bound = (uint32_t)n_h;
  uint32_t threshold = (0u - bound) % bound;
  for (int64_t b = 0; b < B; ++b) {
    uint32_t rep = (uint32_t)(start + b);
    uint32_t* row = out + b * draws;
    for (uint32_t q = 0; 4 * (uint64_t)q < (uint64_t)draws; ++q) {
      uint32_t rem = (uint32_t)((uint64_t)draws - 4 * (uint64_t)q);
      uint32_t count = rem < 4 ? rem : 4;
      scalar_block(q, count, rep, group, bound, threshold, k0, k1, row + 4 * q, 1);
    }
  }
}

/* Fallback Metal stubs when compiled without Apple Metal (e.g. Linux). */
#ifndef GPU_BOOTSTRAP_HAS_METAL
int gb_metal_available(void) { return 0; }
const char* gb_metal_device_name(void) { return ""; }
int gb_metal_rao_wu(const float* y, const uint32_t* offset, const float* scale, uint32_t H,
                    uint32_t B, uint32_t start, uint32_t k0, uint32_t k1, uint32_t record,
                    uint32_t threads_per_group, float* out, uint32_t* index, double* elapsed_ms) {
  (void)y;
  (void)offset;
  (void)scale;
  (void)H;
  (void)B;
  (void)start;
  (void)k0;
  (void)k1;
  (void)record;
  (void)threads_per_group;
  (void)out;
  (void)index;
  (void)elapsed_ms;
  return GB_ERR_NO_DEVICE;
}
#endif

/* Fallback CUDA stubs when compiled without nvcc / CUDA runtime. */
#ifndef GPU_BOOTSTRAP_HAS_CUDA
int gb_cuda_available(void) { return 0; }
int gb_cuda_device_name(char* buf, int buf_len) {
  if (buf && buf_len > 0) buf[0] = '\0';
  return GB_ERR_NO_DEVICE;
}
int gb_cuda_rao_wu(const float* y, const uint32_t* offset, const float* scale, uint32_t H,
                   uint32_t B, uint32_t start, uint32_t k0, uint32_t k1, uint32_t record,
                   int variant, uint32_t block_size, float* out, uint32_t* index,
                   double* kernel_ms) {
  (void)y; (void)offset; (void)scale; (void)H; (void)B; (void)start;
  (void)k0; (void)k1; (void)record; (void)variant; (void)block_size;
  (void)out; (void)index; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
int gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                        uint32_t start, uint32_t k0, uint32_t k1, uint32_t record, int variant,
                        uint32_t block_size, float* out, uint32_t* index, double* kernel_ms) {
  (void)F; (void)R; (void)n; (void)C; (void)B; (void)start;
  (void)k0; (void)k1; (void)record; (void)variant; (void)block_size;
  (void)out; (void)index; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
int gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                        uint32_t start, uint32_t k0, uint32_t k1, uint32_t block_size, float* out,
                        double* kernel_ms) {
  (void)F; (void)R; (void)n; (void)C; (void)B; (void)start;
  (void)k0; (void)k1; (void)block_size; (void)out; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
int gb_cuda_rao_wu_create(const float* y, const uint32_t* offset, const float* scale, uint32_t H,
                          uint32_t B, uint32_t start, uint32_t k0, uint32_t k1, int variant,
                          uint32_t block_size, int use_graph,
                          gb_cuda_rao_wu_handle_t** handle_out) {
  (void)y; (void)offset; (void)scale; (void)H; (void)B; (void)start;
  (void)k0; (void)k1; (void)variant; (void)block_size; (void)use_graph;
  if (handle_out) *handle_out = NULL;
  return GB_ERR_NO_DEVICE;
}
int gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* handle, float* out_host, double* kernel_ms) {
  (void)handle; (void)out_host; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
void gb_cuda_rao_wu_destroy(gb_cuda_rao_wu_handle_t* handle) { (void)handle; }
#endif

#ifdef GPU_BOOTSTRAP_PYTHON_EXT
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyMethodDef module_methods[] = {
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_native_lib",
    "Compiled native C/OpenMP/AVX-512/Metal library for gpu-bootstrap.",
    -1,
    module_methods,
};

PyMODINIT_FUNC PyInit__native_lib(void) {
  return PyModule_Create(&module_def);
}
#endif
