/*
 * Standalone native C/Metal CLI benchmark for gpu-bootstrap (zero Python required).
 *
 * Usage:
 *   ./build/bench_cpu          # Full benchmark sweep across CPU scalar/SIMD and Metal GPU
 *   ./build/bench_cpu --quick  # Short smoke benchmark (suitable for CI)
 */

#define _POSIX_C_SOURCE 200809L

#include "gpu_bootstrap.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
#ifdef CLOCK_MONOTONIC
  clock_gettime(CLOCK_MONOTONIC, &ts);
#else
  timespec_get(&ts, TIME_UTC);
#endif
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static void* xmalloc(size_t bytes) {
  void* p = malloc(bytes);
  if (!p) {
    fprintf(stderr, "error: out of memory allocating %zu bytes\n", bytes);
    exit(1);
  }
  return p;
}

static double safe_rate(double work, double ms) {
  return (ms > 0.0) ? (work / (ms * 1e6)) : 0.0;
}

static void bench_rao_wu(int64_t H, int64_t n_per_stratum, int64_t B, int repeats) {
  int64_t n = H * n_per_stratum;
  int64_t draws = n - H;

  int64_t* off64 = (int64_t*)xmalloc((size_t)(H + 1) * sizeof(int64_t));
  uint32_t* off32 = (uint32_t*)xmalloc((size_t)(H + 1) * sizeof(uint32_t));
  double* y64 = (double*)xmalloc((size_t)n * sizeof(double));
  float* y32 = (float*)xmalloc((size_t)n * sizeof(float));
  double* sc64 = (double*)xmalloc((size_t)H * sizeof(double));
  float* sc32 = (float*)xmalloc((size_t)H * sizeof(float));
  double* out64 = (double*)xmalloc((size_t)B * sizeof(double));
  float* out32 = (float*)xmalloc((size_t)B * sizeof(float));

  uint64_t st = 42;
  off64[0] = 0;
  off32[0] = 0;
  for (int64_t h = 0; h < H; ++h) {
    off64[h + 1] = off64[h] + n_per_stratum;
    off32[h + 1] = (uint32_t)off64[h + 1];
    sc64[h] = 10.0 / (double)(n_per_stratum - 1);
    sc32[h] = (float)sc64[h];
    for (int64_t i = off64[h]; i < off64[h + 1]; ++i) {
      double v = (double)(splitmix64(&st) >> 11) * 0x1.0p-53 - 0.5;
      y64[i] = v;
      y32[i] = (float)v;
    }
  }

  double best_sc = 1e30, best_si = 1e30, best_mtl = 1e30;
  int mtl_ok = 0;
  gb_metal_rao_wu_handle_t* mh = NULL;
  if (gb_metal_available()) {
    if (gb_metal_rao_wu_create(y32, off32, sc32, (uint32_t)H, (uint32_t)B, 0, 1u, 2u, 0, &mh) ==
        GB_OK) {
      (void)gb_metal_rao_wu_run(mh, NULL, NULL); /* warmup */
    }
  }

  for (int r = 0; r < repeats; ++r) {
    double t0 = now_ms();
    if (gb_rao_wu_cpu(y64, off64, sc64, H, B, 0, 1u, 2u, 0, 0, out64, NULL) != GB_OK) exit(1);
    double dt = now_ms() - t0;
    if (dt < best_sc) best_sc = dt;

    t0 = now_ms();
    if (gb_rao_wu_cpu_simd(y64, off64, sc64, H, B, 0, 1u, 2u, 0, 0, out64, NULL) != GB_OK) exit(1);
    dt = now_ms() - t0;
    if (dt < best_si) best_si = dt;

    if (mh) {
      double gpu_ms = 0.0;
      if (gb_metal_rao_wu_run(mh, out32, &gpu_ms) == GB_OK) {
        mtl_ok = 1;
        if (gpu_ms < best_mtl) best_mtl = gpu_ms;
      }
    }
  }
  gb_metal_rao_wu_destroy(mh);

  double total_draws = (double)B * (double)draws;
  printf("  Rao-Wu  (n=%-6lld H=%-3lld B=%-6lld) | CPU scalar: %6.2f ms (%5.2f Gd/s) | "
         "CPU SIMD: %6.2f ms (%5.2f Gd/s)",
         (long long)n, (long long)H, (long long)B, best_sc, safe_rate(total_draws, best_sc),
         best_si, safe_rate(total_draws, best_si));
  if (mtl_ok) {
    printf(" | Metal GPU: %6.2f ms (%5.2f Gd/s)", best_mtl, safe_rate(total_draws, best_mtl));
  }
  printf("\n");

  free(out32);
  free(out64);
  free(sc32);
  free(sc64);
  free(y32);
  free(y64);
  free(off32);
  free(off64);
}

static void bench_implicit_gemm(int64_t n, int64_t k, int64_t B, int repeats) {
  double* Phi64 = (double*)xmalloc((size_t)(n * k) * sizeof(double));
  float* Phi32 = (float*)xmalloc((size_t)(n * k) * sizeof(float));
  double* out = (double*)xmalloc((size_t)(B * k) * sizeof(double));
  uint64_t st = 77;
  for (int64_t i = 0; i < n * k; ++i) {
    double v = (double)(splitmix64(&st) >> 11) * 0x1.0p-53 - 0.5;
    Phi64[i] = v;
    Phi32[i] = (float)v;
  }

  gb_gemm_opts_t op = gb_gemm_opts_default();
  gb_gemm_opts_t orad = gb_gemm_opts_default();
  orad.scheme = GB_WEIGHT_RADEMACHER;

  double best_pois = 1e30, best_rad = 1e30;
  double best_mtl_p = 1e30, best_mtl_r = 1e30;
  int mtl_ok = 0;

  if (gb_metal_available()) {
    (void)gb_metal_implicit_gemm(Phi32, (uint32_t)n, (uint32_t)k, (uint32_t)B, 2026ULL, &op, out,
                                 NULL);
  }

  for (int r = 0; r < repeats; ++r) {
    double t0 = now_ms();
    if (gb_implicit_gemm_cpu(Phi64, n, k, B, 2026ULL, &op, out) != GB_OK) exit(1);
    double dt = now_ms() - t0;
    if (dt < best_pois) best_pois = dt;

    t0 = now_ms();
    if (gb_implicit_gemm_cpu(Phi64, n, k, B, 2026ULL, &orad, out) != GB_OK) exit(1);
    dt = now_ms() - t0;
    if (dt < best_rad) best_rad = dt;

    if (gb_metal_available()) {
      double g_ms = 0.0;
      if (gb_metal_implicit_gemm(Phi32, (uint32_t)n, (uint32_t)k, (uint32_t)B, 2026ULL, &op, out,
                                 &g_ms) == GB_OK) {
        mtl_ok = 1;
        if (g_ms < best_mtl_p) best_mtl_p = g_ms;
      }
      if (gb_metal_implicit_gemm(Phi32, (uint32_t)n, (uint32_t)k, (uint32_t)B, 2026ULL, &orad, out,
                                 &g_ms) == GB_OK) {
        if (g_ms < best_mtl_r) best_mtl_r = g_ms;
      }
    }
  }

  double flops = 2.0 * (double)B * (double)n * (double)k;
  printf("  T=W*Phi (n=%-6lld k=%-2lld B=%-5lld) | CPU P16: %5.2f ms (%6.1f GF/s) | "
         "CPU Rad: %5.2f ms (%6.1f GF/s)",
         (long long)n, (long long)k, (long long)B, best_pois, safe_rate(flops, best_pois), best_rad,
         safe_rate(flops, best_rad));
  if (mtl_ok) {
    printf(" | Metal P16: %5.2f ms (%6.1f GF/s) | Metal Rad: %5.2f ms (%6.1f GF/s)", best_mtl_p,
           safe_rate(flops, best_mtl_p), best_mtl_r, safe_rate(flops, best_mtl_r));
  }
  printf("\n");

  free(out);
  free(Phi32);
  free(Phi64);
}

int main(int argc, char** argv) {
  int quick = 0;
  if (argc > 1) {
    if (strcmp(argv[1], "--quick") == 0) {
      quick = 1;
    } else if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
      printf("Usage: %s [--quick]\n", argv[0]);
      return 0;
    } else {
      fprintf(stderr, "Unknown option: %s\nUsage: %s [--quick]\n", argv[1], argv[0]);
      return 2;
    }
  }

  printf("gpu-bootstrap native benchmark\n");
  printf("  Threading: %s | Threads: %d | SIMD bits: %d | Metal: %s (%s)\n\n",
         gb_threading_backend(), gb_threads_available(), gb_simd_bits(),
         gb_metal_available() ? "available" : "unavailable",
         gb_metal_available() ? gb_metal_device_name() : "none");

  if (quick) {
    bench_rao_wu(10, 200, 1000, 2);
    bench_implicit_gemm(2048, 8, 512, 2);
  } else {
    bench_rao_wu(20, 500, 2000, 3);
    bench_rao_wu(20, 500, 10000, 3);
    bench_implicit_gemm(16384, 8, 1024, 3);
    bench_implicit_gemm(65536, 32, 2048, 3);
  }
  return 0;
}
