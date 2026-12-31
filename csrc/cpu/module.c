/*
 * Runtime capability introspection and optional Python C-extension entrypoint
 * for gpu_bootstrap._cpu_kernels.
 */

#ifdef _OPENMP
#include <omp.h>
#endif

int threads_available(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int simd_bits(void) {
#if defined(__AVX512F__)
  return 512;
#else
  return 0;
#endif
}

int openmp_enabled(void) {
#ifdef _OPENMP
  return 1;
#else
  return 0;
#endif
}

#ifdef GPU_BOOTSTRAP_PYTHON_EXT
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyMethodDef module_methods[] = {
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_cpu_kernels",
    "Compiled C/OpenMP/AVX-512 bootstrap kernels.",
    -1,
    module_methods,
};

PyMODINIT_FUNC PyInit__cpu_kernels(void) {
  return PyModule_Create(&module_def);
}
#endif
