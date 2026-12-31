/*
 * Standalone native CUDA CLI benchmark for gpu-bootstrap (zero Python required).
 * Build and run via: make bench USE_CUDA=1
 */

#include "gpu_bootstrap.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

int main(void) {
  if (!gb_cuda_available()) {
    printf("No CUDA device available.\n");
    return 0;
  }
  char name[128];
  gb_cuda_device_name(name, (int)sizeof(name));
  printf("gpu-bootstrap native CUDA benchmark (%s)\n\n", name);

  const uint32_t H = 20, n_h = 500, n = H * n_h, B = 20000;
  uint32_t* off = (uint32_t*)malloc((size_t)(H + 1) * sizeof(uint32_t));
  float* y = (float*)malloc((size_t)n * sizeof(float));
  float* sc = (float*)malloc((size_t)H * sizeof(float));
  float* out = (float*)malloc((size_t)B * sizeof(float));

  uint64_t st = 42;
  off[0] = 0;
  for (uint32_t h = 0; h < H; ++h) {
    off[h + 1] = off[h] + n_h;
    sc[h] = 10.0f / (float)(n_h - 1);
    for (uint32_t i = off[h]; i < off[h + 1]; ++i) {
      y[i] = (float)((double)(splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0) - 0.5);
    }
  }

  const char* names[3] = {"block", "warp", "warp_shared"};
  double total_draws = (double)B * (double)(n - H);

  for (int v = 0; v < 3; ++v) {
    gb_cuda_rao_wu_handle_t* h = NULL;
    if (gb_cuda_rao_wu_create(y, off, sc, H, B, 0, 1u, 2u, v, 0, 1, &h) != GB_OK) continue;
    /* Warmup */
    gb_cuda_rao_wu_run(h, NULL, NULL);
    double best = 1e30;
    for (int r = 0; r < 10; ++r) {
      double ms = 0.0;
      gb_cuda_rao_wu_run(h, NULL, &ms);
      if (ms < best) best = ms;
    }
    printf("  CUDA Rao-Wu %-12s (n=%u B=%u, Graph): %6.3f ms (%6.2f Gdraws/s)\n", names[v], n, B,
           best, total_draws / (best * 1e6));
    gb_cuda_rao_wu_destroy(h);
  }

  /* i.i.d. correlation pairs benchmark (R=1000 datasets, n=157, B=2000). */
  uint32_t R = 1000, n_iid = 157, B_iid = 2000;
  float* F = (float*)malloc((size_t)(R * n_iid * 2) * sizeof(float));
  float* out_iid = (float*)malloc((size_t)(R * B_iid * 6) * sizeof(float));
  for (uint32_t i = 0; i < R * n_iid * 2; ++i) {
    F[i] = (float)((double)(splitmix64(&st) >> 11) * (1.0 / 9007199254740992.0) - 0.5);
  }
  double ms_unrolled = 0.0, ms_poisson = 0.0;
  gb_cuda_iid_moments(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 0, GB_CUDA_IID_UNROLLED_SHARED, 256,
                      out_iid, NULL, &ms_unrolled);
  gb_cuda_iid_poisson(F, R, n_iid, 2, B_iid, 0, 1u, 2u, 256, out_iid, &ms_poisson);
  printf("  CUDA i.i.d. pairs (R=%u n=%u B=%u) | unrolled_shared: %6.3f ms | poisson: %6.3f ms\n",
         R, n_iid, B_iid, ms_unrolled, ms_poisson);

  free(out_iid);
  free(F);
  free(out);
  free(sc);
  free(y);
  free(off);
  return 0;
}
