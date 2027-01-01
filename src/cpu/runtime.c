/*
 * Runtime introspection, exported Philox/Lemire primitives, fallback backend
 * stubs (when compiled without Metal or CUDA), and optional Python C-extension
 * entrypoint.
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#include <limits.h>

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

gb_status_t gb_philox4x32_r(uint32_t c[4], uint32_t k0, uint32_t k1, int rounds) {
  if (!c || rounds < 1) return GB_ERR_INVALID_ARG;
  philox_rounds(c, k0, k1, rounds);
  return GB_OK;
}

gb_status_t gb_draw_indices_cpu(int64_t n_h, int64_t B, int64_t draws, uint32_t group,
                                int64_t start, uint32_t k0, uint32_t k1,
                                uint32_t* GB_RESTRICT out) {
  if (!out || n_h < 1 || (uint64_t)n_h > UINT32_MAX || B <= 0 || draws <= 0 ||
      (uint64_t)draws > 4ULL * UINT32_MAX) {
    return GB_ERR_INVALID_ARG;
  }
  uint32_t bound = (uint32_t)n_h;
  uint32_t threshold = (0u - bound) % bound;
  for (int64_t b = 0; b < B; ++b) {
    uint32_t rep = (uint32_t)((uint64_t)start + (uint64_t)b);
    uint32_t* row = out + (size_t)b * (size_t)draws;
    for (uint64_t q = 0; 4ULL * q < (uint64_t)draws; ++q) {
      uint64_t rem = (uint64_t)draws - 4ULL * q;
      uint32_t count = rem < 4ULL ? (uint32_t)rem : 4u;
      scalar_block((uint32_t)q, count, rep, group, bound, threshold, k0, k1,
                   row + (size_t)(4ULL * q));
    }
  }
  return GB_OK;
}

/* Fallback Metal stubs when compiled without Apple Metal (e.g. Linux). */
#ifndef GPU_BOOTSTRAP_HAS_METAL
int gb_metal_available(void) { return 0; }
const char* gb_metal_device_name(void) { return ""; }
gb_status_t gb_metal_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                            uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                            uint32_t record, uint32_t threads_per_group, float* out,
                            uint32_t* index, double* elapsed_ms) {
  (void)ytilde; (void)offset; (void)scale; (void)H; (void)B; (void)start;
  (void)k0; (void)k1; (void)record; (void)threads_per_group;
  (void)out; (void)index; (void)elapsed_ms;
  return GB_ERR_NO_DEVICE;
}
#endif

/* Fallback CUDA stubs when compiled without nvcc / CUDA runtime. */
#ifndef GPU_BOOTSTRAP_HAS_CUDA
int gb_cuda_available(void) { return 0; }
gb_status_t gb_cuda_device_name(char* buf, int buf_len) {
  if (buf && buf_len > 0) buf[0] = '\0';
  return GB_ERR_NO_DEVICE;
}
gb_status_t gb_cuda_rao_wu(const float* ytilde, const uint32_t* offset, const float* scale,
                           uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                           uint32_t record, gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                           float* out, uint32_t* index, double* kernel_ms) {
  (void)ytilde; (void)offset; (void)scale; (void)H; (void)B; (void)start;
  (void)k0; (void)k1; (void)record; (void)variant; (void)block_size;
  (void)out; (void)index; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
gb_status_t gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                                uint32_t start, uint32_t k0, uint32_t k1, uint32_t record,
                                gb_cuda_iid_variant_t variant, uint32_t block_size, float* out,
                                uint32_t* index, double* kernel_ms) {
  (void)F; (void)R; (void)n; (void)C; (void)B; (void)start;
  (void)k0; (void)k1; (void)record; (void)variant; (void)block_size;
  (void)out; (void)index; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
gb_status_t gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C, uint32_t B,
                                uint32_t start, uint32_t k0, uint32_t k1, uint32_t block_size,
                                float* out, double* kernel_ms) {
  (void)F; (void)R; (void)n; (void)C; (void)B; (void)start;
  (void)k0; (void)k1; (void)block_size; (void)out; (void)kernel_ms;
  return GB_ERR_NO_DEVICE;
}
gb_status_t gb_cuda_rao_wu_create(const float* ytilde, const uint32_t* offset, const float* scale,
                                  uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                  gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                                  int use_graph, gb_cuda_rao_wu_handle_t** handle_out) {
  (void)ytilde; (void)offset; (void)scale; (void)H; (void)B; (void)start;
  (void)k0; (void)k1; (void)variant; (void)block_size; (void)use_graph;
  if (handle_out) *handle_out = NULL;
  return GB_ERR_NO_DEVICE;
}
gb_status_t gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* handle, float* out_host,
                               double* kernel_ms) {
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
