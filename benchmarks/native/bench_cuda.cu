/*
 * Standalone native CUDA CLI benchmark for gpu-bootstrap (zero Python required).
 * Build and run via: make bench USE_CUDA=1
 */

#include "gpu_bootstrap.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

int main(void) {
  if (!gb_cuda_available()) {
    printf("No CUDA device available.\n");
    return 0;
  }
  char name[128];
  if (gb_cuda_device_name(name, (int)sizeof(name)) != GB_OK) name[0] = '\0';
  printf("gpu-bootstrap native CUDA benchmark (%s)\n\n", name);

  const uint32_t H = 20, n_h = 500, n = H * n_h, B = 20000;
  uint32_t* off = (uint32_t*)xmalloc(((size_t)H + 1u) * sizeof(uint32_t));
  float* y = (float*)xmalloc((size_t)n * sizeof(float));
  float* sc = (float*)xmalloc((size_t)H * sizeof(float));

  uint64_t st = 42;
  off[0] = 0;
  for (uint32_t h = 0; h < H; ++h) {
    off[h + 1] = off[h] + n_h;
    sc[h] = 10.0f / (float)(n_h - 1);
    for (uint32_t i = off[h]; i < off[h + 1]; ++i) {
      y[i] = (float)((double)(splitmix64(&st) >> 11) * 0x1.0p-53 - 0.5);
    }
  }

  const char* names[3] = {"block", "warp", "warp_shared"};
  double total_draws = (double)B * (double)(n - H);

  for (int v = 0; v < 3; ++v) {
    gb_cuda_rao_wu_handle_t* h = NULL;
    if (gb_cuda_rao_wu_create(y, off, sc, H, B, 0, 1u, 2u, (gb_cuda_rao_wu_variant_t)v, 0, 1, &h) !=
        GB_OK) {
      fprintf(stderr, "  CUDA Rao-Wu %-12s: create failed\n", names[v]);
      continue;
    }
    if (gb_cuda_rao_wu_run(h, NULL, NULL) != GB_OK) {
      gb_cuda_rao_wu_destroy(h);
      continue;
    }
    double best = 1e30;
    int ok = 1;
    for (int r = 0; r < 10; ++r) {
      double ms = 0.0;
      if (gb_cuda_rao_wu_run(h, NULL, &ms) != GB_OK) {
        ok = 0;
        break;
      }
      if (ms < best) best = ms;
    }
    if (ok && best > 0.0) {
      printf("  CUDA Rao-Wu %-12s (n=%u B=%u, Graph): %6.3f ms (%6.2f Gdraws/s)\n", names[v], n, B,
             best, total_draws / (best * 1e6));
    }
    gb_cuda_rao_wu_destroy(h);
  }

  /* Native CUDA WMMA T = W Phi benchmark (n=10000, B=100000, K=16 & K=64). */
  const uint32_t ks[2] = {16, 64};
  for (int ki = 0; ki < 2; ++ki) {
    uint32_t ng = 10000, Bg = 100000, K = ks[ki];
    float* phi = (float*)xmalloc((size_t)ng * K * sizeof(float));
    double* out = (double*)xmalloc((size_t)Bg * K * sizeof(double));
    for (size_t i = 0; i < (size_t)ng * K; ++i) {
      phi[i] = (float)((double)(splitmix64(&st) >> 11) * 0x1.0p-53 - 0.5);
    }
    gb_gemm_opts_t op = gb_gemm_opts_default();
    op.accum = GB_ACCUM_COMPENSATED;
    gb_gemm_opts_t orad = op;
    orad.scheme = GB_WEIGHT_RADEMACHER;

    double ms_p = 0.0, ms_r = 0.0;
    (void)gb_cuda_implicit_gemm(phi, ng, K, Bg, 42ULL, &op, out, NULL);
    (void)gb_cuda_implicit_gemm(phi, ng, K, Bg, 42ULL, &op, out, &ms_p);
    (void)gb_cuda_implicit_gemm(phi, ng, K, Bg, 42ULL, &orad, out, &ms_r);
    double flops = 2.0 * (double)Bg * (double)ng * (double)K;
    printf("  CUDA WMMA T=W*Phi (n=%u K=%u B=%u) | P16: %6.2f ms (%5.1f TF/s) | "
           "Rad: %6.2f ms (%5.1f TF/s)\n",
           ng, K, Bg, ms_p, ms_p > 0.0 ? flops / (ms_p * 1e9) : 0.0, ms_r,
           ms_r > 0.0 ? flops / (ms_r * 1e9) : 0.0);
    free(out);
    free(phi);
  }

  /* i.i.d. correlation pairs benchmark (R=1000 datasets, n=157, B=2000). */
  uint32_t R = 1000, n_iid = 157, B_iid = 2000;
  float* F = (float*)xmalloc((size_t)R * (size_t)n_iid * 2u * sizeof(float));
  float* out_iid = (float*)xmalloc((size_t)R * (size_t)B_iid * 6u * sizeof(float));
  for (size_t i = 0; i < (size_t)R * (size_t)n_iid * 2u; ++i) {
    F[i] = (float)((double)(splitmix64(&st) >> 11) * 0x1.0p-53 - 0.5);
  }

  double ms_unrolled = 1e30, ms_poisson = 1e30;
  (void)gb_cuda_iid_moments(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 0, GB_CUDA_IID_UNROLLED_SHARED, 256,
                            out_iid, NULL, NULL);
  (void)gb_cuda_iid_poisson(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 256, out_iid, NULL);

  int ok_u = 1, ok_p = 1;
  for (int r = 0; r < 5; ++r) {
    double ms = 0.0;
    if (gb_cuda_iid_moments(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 0, GB_CUDA_IID_UNROLLED_SHARED, 256,
                            out_iid, NULL, &ms) != GB_OK) {
      ok_u = 0;
      break;
    }
    if (ms < ms_unrolled) ms_unrolled = ms;
  }
  for (int r = 0; r < 5; ++r) {
    double ms = 0.0;
    if (gb_cuda_iid_poisson(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 256, out_iid, &ms) != GB_OK) {
      ok_p = 0;
      break;
    }
    if (ms < ms_poisson) ms_poisson = ms;
  }
  if (ok_u && ok_p) {
    printf("  CUDA i.i.d. pairs (R=%u n=%u B=%u) | unrolled_shared: %6.3f ms | poisson16: %6.3f ms\n",
           R, n_iid, B_iid, ms_unrolled, ms_poisson);
  }

  free(out_iid);
  free(F);
  free(sc);
  free(y);
  free(off);
  return 0;
}
