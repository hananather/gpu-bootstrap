/*
 * Standalone native C/Metal CLI benchmark for gpu-bootstrap (zero Python required).
 *
 * Usage:
 *   ./build/bench_cpu          # Full benchmark sweep across CPU scalar/SIMD and Metal GPU
 *   ./build/bench_cpu --quick  # Short smoke benchmark (suitable for CI)
 */

#include "gpu_bootstrap.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static void bench_rao_wu(int64_t H, int64_t n_per_stratum, int64_t B, int repeats) {
  int64_t n = H * n_per_stratum;
  int64_t draws = n - H;

  int64_t* off64 = (int64_t*)malloc((size_t)(H + 1) * sizeof(int64_t));
  uint32_t* off32 = (uint32_t*)malloc((size_t)(H + 1) * sizeof(uint32_t));
  double* y64 = (double*)malloc((size_t)n * sizeof(double));
  float* y32 = (float*)malloc((size_t)n * sizeof(float));
  double* sc64 = (double*)malloc((size_t)H * sizeof(double));
  float* sc32 = (float*)malloc((size_t)H * sizeof(float));
  double* out64 = (double*)malloc((size_t)B * sizeof(double));
  float* out32 = (float*)malloc((size_t)B * sizeof(float));

  uint64_t st = 42;
  off64[0] = 0;
  off32[0] = 0;
  for (int64_t h = 0; h < H; ++h) {
    off64[h + 1] = off64[h] + n_per_stratum;
    off32[h + 1] = (uint32_t)off64[h + 1];
    sc64[h] = 10.0 / (double)(n_per_stratum - 1);
    sc32[h] = (float)sc64[h];
    for (int64_t i = off64[h]; i < off64[h + 1]; ++i) {
      double v = (double)(splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
      y64[i] = v;
      y32[i] = (float)v;
    }
  }

  double best_sc = 1e30, best_si = 1e30, best_mtl = 1e30;
  for (int r = 0; r < repeats; ++r) {
    double t0 = now_ms();
    gb_rao_wu_cpu(y64, off64, sc64, H, B, 0, 1u, 2u, 0, 0, out64, NULL);
    double dt = now_ms() - t0;
    if (dt < best_sc) best_sc = dt;

    t0 = now_ms();
    gb_rao_wu_cpu_simd(y64, off64, sc64, H, B, 0, 1u, 2u, 0, 0, out64, NULL);
    dt = now_ms() - t0;
    if (dt < best_si) best_si = dt;

    if (gb_metal_available()) {
      double gpu_ms = 0.0;
      if (gb_metal_rao_wu(y32, off32, sc32, (uint32_t)H, (uint32_t)B, 0, 1u, 2u, 0, 128, out32,
                          NULL, &gpu_ms) == GB_OK &&
          gpu_ms < best_mtl) {
        best_mtl = gpu_ms;
      }
    }
  }

  double total_draws = (double)B * (double)draws;
  printf("  Rao-Wu (n=%-6lld H=%-3lld B=%-6lld) | CPU scalar: %7.2f ms (%5.2f Gdraws/s) | "
         "CPU SIMD: %7.2f ms (%5.2f Gdraws/s)",
         (long long)n, (long long)H, (long long)B, best_sc, total_draws / (best_sc * 1e6), best_si,
         total_draws / (best_si * 1e6));
  if (gb_metal_available()) {
    printf(" | Metal GPU: %7.2f ms (%5.2f Gdraws/s)", best_mtl, total_draws / (best_mtl * 1e6));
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
  double* Phi = (double*)malloc((size_t)(n * k) * sizeof(double));
  double* out = (double*)malloc((size_t)(B * k) * sizeof(double));
  uint64_t st = 77;
  for (int64_t i = 0; i < n * k; ++i) {
    Phi[i] = (double)(splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
  }

  double best_pois = 1e30, best_rad = 1e30;
  for (int r = 0; r < repeats; ++r) {
    double t0 = now_ms();
    gb_implicit_gemm_cpu(Phi, n, k, B, 2026ULL, GB_WEIGHT_POISSON, 16, 10, 0, GB_ACCUM_FP64, 64, 0,
                         0, out);
    double dt = now_ms() - t0;
    if (dt < best_pois) best_pois = dt;

    t0 = now_ms();
    gb_implicit_gemm_cpu(Phi, n, k, B, 2026ULL, GB_WEIGHT_RADEMACHER, 16, 10, 0, GB_ACCUM_FP64, 64,
                         0, 0, out);
    dt = now_ms() - t0;
    if (dt < best_rad) best_rad = dt;
  }

  double flops = 2.0 * (double)B * (double)n * (double)k;
  printf("  T=W*Phi (n=%-6lld k=%-2lld B=%-5lld) | Poisson16:  %7.2f ms (%5.2f GFLOP/s)  | "
         "Rademacher: %7.2f ms (%5.2f GFLOP/s)\n",
         (long long)n, (long long)k, (long long)B, best_pois, flops / (best_pois * 1e6), best_rad,
         flops / (best_rad * 1e6));

  free(out);
  free(Phi);
}

int main(int argc, char** argv) {
  int quick = (argc > 1 && strcmp(argv[1], "--quick") == 0);

  printf("gpu-bootstrap native benchmark\n");
  printf("  OpenMP: %s | Threads: %d | AVX-512 bits: %d | Metal: %s (%s)\n\n",
         gb_openmp_enabled() ? "enabled" : "disabled", gb_threads_available(), gb_simd_bits(),
         gb_metal_available() ? "available" : "unavailable",
         gb_metal_available() ? gb_metal_device_name() : "none");

  if (quick) {
    bench_rao_wu(10, 200, 1000, 2);
    bench_implicit_gemm(2048, 8, 512, 2);
  } else {
    bench_rao_wu(20, 500, 2000, 3);
    bench_rao_wu(20, 500, 10000, 3);
    bench_implicit_gemm(4096, 8, 1024, 3);
    bench_implicit_gemm(16384, 8, 1024, 3);
  }
  return 0;
}
