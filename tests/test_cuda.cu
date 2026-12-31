/*
 * Standalone native CUDA C++ test suite for gpu-bootstrap (zero Python required).
 * Build and run via: make test USE_CUDA=1
 */

#include "gpu_bootstrap.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                  \
      return 1;                                                                            \
    }                                                                                      \
  } while (0)

#define RUN_TEST(fn)                                                                       \
  do {                                                                                     \
    if (fn() == 0) {                                                                       \
      printf("  [PASS] %s\n", #fn);                                                        \
      ++g_passed;                                                                          \
    } else {                                                                               \
      printf("  [FAIL] %s\n", #fn);                                                        \
      ++g_failed;                                                                          \
    }                                                                                      \
  } while (0)

static uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static double rand_uniform(uint64_t* state) {
  return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static int test_cuda_rao_wu_variants_and_graph(void) {
  const uint32_t H = 4;
  const uint32_t n_h[4] = {7, 40, 2, 513};
  const double N_h[4] = {50.0, 400.0, 9.0, 2000.0};
  uint32_t offset32[5] = {0};
  int64_t offset64[5] = {0};
  for (uint32_t h = 0; h < H; ++h) {
    offset32[h + 1] = offset32[h] + n_h[h];
    offset64[h + 1] = (int64_t)offset32[h + 1];
  }
  uint32_t n = offset32[H], draws = n - H;

  double* y64 = (double*)malloc((size_t)n * sizeof(double));
  float* y32 = (float*)malloc((size_t)n * sizeof(float));
  double scale64[4];
  float scale32[4];
  uint64_t st = 101;
  for (uint32_t h = 0; h < H; ++h) {
    double mean = 0.0;
    for (uint32_t i = offset32[h]; i < offset32[h + 1]; ++i) {
      y64[i] = 600.0 + 150.0 * rand_uniform(&st);
      mean += y64[i];
    }
    mean /= (double)n_h[h];
    for (uint32_t i = offset32[h]; i < offset32[h + 1]; ++i) {
      y64[i] -= mean;
      y32[i] = (float)y64[i];
    }
    double f_h = (double)n_h[h] / N_h[h];
    scale64[h] = N_h[h] * sqrt(1.0 - f_h) / (double)(n_h[h] - 1);
    scale32[h] = (float)scale64[h];
  }

  uint32_t B = 256, record = 32, start = 19;
  uint32_t k0 = 0xCAFEBABEu, k1 = 0x01234567u;
  double* out_cpu = (double*)malloc((size_t)B * sizeof(double));
  float* out_gpu = (float*)malloc((size_t)B * sizeof(float));
  float* out_graph = (float*)malloc((size_t)B * sizeof(float));
  uint32_t* idx_cpu = (uint32_t*)malloc((size_t)(record * draws) * sizeof(uint32_t));
  uint32_t* idx_gpu = (uint32_t*)malloc((size_t)(record * draws) * sizeof(uint32_t));

  gb_rao_wu_cpu(y64, offset64, scale64, H, B, start, k0, k1, record, 0, out_cpu, idx_cpu);

  for (int variant = GB_CUDA_RAO_WU_BLOCK; variant <= GB_CUDA_RAO_WU_WARP_SHARED; ++variant) {
    double ms = 0.0;
    int rc = gb_cuda_rao_wu(y32, offset32, scale32, H, B, start, k0, k1, record, variant, 0,
                            out_gpu, idx_gpu, &ms);
    CHECK(rc == GB_OK, "gb_cuda_rao_wu failed");
    CHECK(memcmp(idx_cpu, idx_gpu, (size_t)(record * draws) * sizeof(uint32_t)) == 0,
          "CUDA Rao-Wu indices differ from CPU");
    double max_ref = 1e-12, max_diff = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
      double a = fabs(out_cpu[b]);
      double d = fabs((double)out_gpu[b] - out_cpu[b]);
      if (a > max_ref) max_ref = a;
      if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff <= 1e-5 * max_ref, "CUDA Rao-Wu float32 mismatch vs CPU float64");

    /* Verify resident CUDA Graph matches standard launch bit-for-bit. */
    gb_cuda_rao_wu_handle_t* h = NULL;
    rc = gb_cuda_rao_wu_create(y32, offset32, scale32, H, B, start, k0, k1, variant, 0, 1, &h);
    CHECK(rc == GB_OK && h != NULL, "gb_cuda_rao_wu_create failed");
    rc = gb_cuda_rao_wu_run(h, out_graph, &ms);
    CHECK(rc == GB_OK, "gb_cuda_rao_wu_run failed");
    CHECK(memcmp(out_gpu, out_graph, (size_t)B * sizeof(float)) == 0,
          "CUDA Graph output differs from standard launch");
    gb_cuda_rao_wu_destroy(h);
  }

  free(idx_gpu);
  free(idx_cpu);
  free(out_graph);
  free(out_gpu);
  free(out_cpu);
  free(y32);
  free(y64);
  return 0;
}

static int test_cuda_iid_variants(void) {
  uint32_t R = 3, n = 157, B = 64, start = 4;
  uint32_t k0 = 0xDEADBEEFu, k1 = 0x11223344u;
  uint64_t st = 2026;

  for (uint32_t C = 1; C <= 2; ++C) {
    uint32_t K = (C == 2) ? 5u : 1u;
    float* F = (float*)malloc((size_t)(R * n * C) * sizeof(float));
    double* out_cpu = (double*)malloc((size_t)(R * B * K) * sizeof(double));
    float* out_gpu = (float*)malloc((size_t)(R * B * K) * sizeof(float));
    uint32_t* idx_cpu = (uint32_t*)malloc((size_t)(R * B * n) * sizeof(uint32_t));
    uint32_t* idx_gpu = (uint32_t*)malloc((size_t)(R * B * n) * sizeof(uint32_t));

    for (uint32_t i = 0; i < R * n * C; ++i) F[i] = (float)(2.0 * rand_uniform(&st) - 1.0);
    gb_iid_moments_cpu(F, R, n, C, B, start, k0, k1, B, 0, out_cpu, idx_cpu);

    for (int v = GB_CUDA_IID_PLAIN_GLOBAL; v <= GB_CUDA_IID_UNROLLED_SHARED; ++v) {
      double ms = 0.0;
      int rc = gb_cuda_iid_moments(F, R, n, C, B, start, k0, k1, B, v, 256, out_gpu, idx_gpu, &ms);
      CHECK(rc == GB_OK, "gb_cuda_iid_moments failed");
      CHECK(memcmp(idx_cpu, idx_gpu, (size_t)(R * B * n) * sizeof(uint32_t)) == 0,
            "CUDA i.i.d. indices differ from CPU");
      double max_ref = 1e-12, max_diff = 0.0;
      for (uint32_t i = 0; i < R * B * K; ++i) {
        double a = fabs(out_cpu[i]);
        double d = fabs((double)out_gpu[i] - out_cpu[i]);
        if (a > max_ref) max_ref = a;
        if (d > max_diff) max_diff = d;
      }
      CHECK(max_diff <= 1e-5 * max_ref, "CUDA i.i.d. float32 mismatch vs CPU float64");
    }

    uint32_t Kp = (C == 2) ? 6u : 2u;
    float* out_pois = (float*)malloc((size_t)(R * B * Kp) * sizeof(float));
    double ms = 0.0;
    int rc = gb_cuda_iid_poisson(F, R, n, C, B, start, k0, k1, 256, out_pois, &ms);
    CHECK(rc == GB_OK, "gb_cuda_iid_poisson failed");
    double mean_w = 0.0;
    for (uint32_t i = 0; i < R * B; ++i) mean_w += (double)out_pois[i * Kp] / (double)n;
    mean_w /= (double)(R * B);
    CHECK(fabs(mean_w - 1.0) < 0.05, "CUDA Poisson total weight mean far from 1");

    free(out_pois);
    free(idx_gpu);
    free(idx_cpu);
    free(out_gpu);
    free(out_cpu);
    free(F);
  }
  return 0;
}

int main(void) {
  if (!gb_cuda_available()) {
    printf("No CUDA device available; skipping CUDA tests.\n");
    return 0;
  }
  char name[128];
  gb_cuda_device_name(name, (int)sizeof(name));
  printf("gpu-bootstrap native CUDA test suite (%s)\n", name);

  RUN_TEST(test_cuda_rao_wu_variants_and_graph);
  RUN_TEST(test_cuda_iid_variants);

  printf("CUDA Summary: %d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
