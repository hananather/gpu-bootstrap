/*
 * Standalone native C11 test suite for gpu-bootstrap (zero Python required).
 *
 * Verifies:
 *   1. Random123 Philox4x32-10 known-answer vectors (Salmon et al. 2011)
 *   2. Lemire exact bounded-integer uniformity & rejection retries (Lemire 2019)
 *   3. Stratified Rao-Wu CPU scalar vs SIMD bit-identical draws & HT variance law
 *   4. i.i.d. moments CPU scalar vs SIMD across C in {1, 2} and tail/rejection sizes
 *   5. Matrix-free implicit GEMM T = W Phi (Poisson 16/32-bit, Rademacher 1-bit,
 *      dynamic fp16 scaling, 2D Philox counter > 2^31, Neumaier compensation,
 *      and col0 sharded streaming invariance)
 *   6. CASI kidney dataset correlation, O(n) jackknife, and O(B) Quickselect BCa CIs
 *   7. Defensive edge cases: zero variance, BCa poles/NaN, rounding-mode independence,
 *      fp64 + fp16-split, singleton strata, and invalid argument rejection
 *   8. Native Apple Silicon Metal GPU parity: Rao-Wu + resident handle +
 *      simdgroup_matrix implicit GEMM (Poisson16/32, Rademacher, col0 shards, Neumaier)
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;
static int g_skipped = 0;

#define CHECK(cond, msg)                                                                   \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                  \
      return 1;                                                                            \
    }                                                                                      \
  } while (0)

#define RUN_TEST(fn)                                                                       \
  do {                                                                                     \
    int rc = fn();                                                                         \
    if (rc == 0) {                                                                         \
      printf("  [PASS] %s\n", #fn);                                                        \
      ++g_passed;                                                                          \
    } else if (rc == 2) {                                                                  \
      printf("  [SKIP] %s\n", #fn);                                                        \
      ++g_skipped;                                                                         \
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
  return (double)(splitmix64(state) >> 11) * 0x1.0p-53;
}

static int test_philox_random123_vectors(void) {
  const uint32_t counters[3][4] = {
      {0u, 0u, 0u, 0u},
      {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
      {0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u},
  };
  const uint32_t keys[3][2] = {
      {0u, 0u},
      {0xFFFFFFFFu, 0xFFFFFFFFu},
      {0xA4093822u, 0x299F31D0u},
  };
  const uint32_t expected[3][4] = {
      {0x6627E8D5u, 0xE169C58Du, 0xBC57AC4Cu, 0x9B00DBD8u},
      {0x408F276Du, 0x41C83B0Eu, 0xA20BC7C6u, 0x6D5451FDu},
      {0xD16CFE09u, 0x94FDCCEBu, 0x5001E420u, 0x24126EA1u},
  };

  for (int i = 0; i < 3; ++i) {
    uint32_t c[4] = {counters[i][0], counters[i][1], counters[i][2], counters[i][3]};
    CHECK(gb_philox4x32_r(c, keys[i][0], keys[i][1], 10) == GB_OK, "gb_philox4x32_r failed");
    for (int e = 0; e < 4; ++e) {
      CHECK(c[e] == expected[i][e], "Philox4x32-10 mismatch vs Random123 vector");
    }
  }
  return 0;
}

static int test_lemire_uniformity_and_retry(void) {
  int counts[6] = {0};
  int n8 = 6;
  int thresh8 = (256 - n8) % n8;
  for (int x = 0; x < 256; ++x) {
    int m = x * n8;
    if ((m & 0xFF) >= thresh8) counts[m >> 8]++;
  }
  for (int i = 0; i < 6; ++i) CHECK(counts[i] == 256 / 6, "8-bit Lemire not exactly uniform");

  int64_t n_h = 300001;
  int64_t draws = n_h - 1;
  uint32_t k0 = 0x12345678u, k1 = 0x9ABCDEF0u;
  uint32_t* idx = (uint32_t*)malloc((size_t)draws * sizeof(uint32_t));
  CHECK(idx != NULL, "malloc failed");

  CHECK(gb_draw_indices_cpu(n_h, 1, draws, 0u, 0, k0, k1, idx) == GB_OK, "draw_indices failed");

  uint32_t threshold = (0u - (uint32_t)n_h) % (uint32_t)n_h;
  int rejected_seen = 0;
  for (int64_t j = 0; j < draws; ++j) {
    CHECK(idx[j] < (uint32_t)n_h, "drawn index out of bounds");
    uint32_t q = (uint32_t)(j / 4);
    uint32_t e = (uint32_t)(j % 4);
    uint32_t w[4] = {q, 0u, 0u, 0u};
    philox(w, k0, k1);
    uint64_t prod = (uint64_t)w[e] * (uint64_t)n_h;
    if ((uint32_t)prod < threshold) {
      ++rejected_seen;
      uint32_t r = 0;
      do {
        ++r;
        uint32_t again[4] = {q, 0u, 0u, r};
        philox(again, k0, k1);
        prod = (uint64_t)again[e] * (uint64_t)n_h;
      } while ((uint32_t)prod < threshold);
    }
    CHECK(idx[j] == (uint32_t)(prod >> 32), "Lemire retry mismatch");
  }
  CHECK(rejected_seen > 0, "expected at least one Lemire rejection for n_h=300001");
  free(idx);
  return 0;
}

static int test_rao_wu_cpu_and_ht_variance(void) {
  const int64_t H = 4;
  const int64_t n_h[4] = {7, 40, 2, 513};
  const int64_t N_h[4] = {50, 400, 9, 2000};
  int64_t offset[5] = {0};
  for (int64_t h = 0; h < H; ++h) offset[h + 1] = offset[h] + n_h[h];
  int64_t n = offset[H], draws = n - H;

  double* y = (double*)malloc((size_t)n * sizeof(double));
  double* ytilde = (double*)malloc((size_t)n * sizeof(double));
  double scale[4];
  CHECK(y && ytilde, "malloc failed");

  uint64_t st = 42;
  double exact_ht_var = 0.0;
  for (int64_t h = 0; h < H; ++h) {
    double mean = 0.0;
    for (int64_t i = offset[h]; i < offset[h + 1]; ++i) {
      y[i] = 600.0 + 150.0 * rand_uniform(&st);
      mean += y[i];
    }
    mean /= (double)n_h[h];
    double ss = 0.0;
    for (int64_t i = offset[h]; i < offset[h + 1]; ++i) {
      ytilde[i] = y[i] - mean;
      ss += ytilde[i] * ytilde[i];
    }
    double f_h = (double)n_h[h] / (double)N_h[h];
    scale[h] = (double)N_h[h] * sqrt(1.0 - f_h) / (double)(n_h[h] - 1);
    exact_ht_var += (double)N_h[h] * (double)N_h[h] * (1.0 - f_h) * (ss / (double)(n_h[h] - 1)) /
                    (double)n_h[h];
  }

  int64_t B_chk = 64;
  uint32_t k0 = 0xCAFEBABEu, k1 = 0x01234567u;
  double* out_sc = (double*)malloc((size_t)B_chk * sizeof(double));
  double* out_si = (double*)malloc((size_t)B_chk * sizeof(double));
  double* out_half = (double*)malloc((size_t)B_chk * sizeof(double));
  uint32_t* idx_sc = (uint32_t*)malloc((size_t)(B_chk * draws) * sizeof(uint32_t));
  uint32_t* idx_si = (uint32_t*)malloc((size_t)(B_chk * draws) * sizeof(uint32_t));
  int64_t B_mc = 20000;
  double* mc = (double*)malloc((size_t)B_mc * sizeof(double));
  CHECK(out_sc && out_si && out_half && idx_sc && idx_si && mc, "malloc failed");

  CHECK(gb_rao_wu_cpu(ytilde, offset, scale, H, B_chk, 11, k0, k1, B_chk, 2, out_sc, idx_sc) ==
            GB_OK,
        "gb_rao_wu_cpu failed");
  CHECK(gb_rao_wu_cpu_simd(ytilde, offset, scale, H, B_chk, 11, k0, k1, B_chk, 2, out_si, idx_si) ==
            GB_OK,
        "gb_rao_wu_cpu_simd failed");

  CHECK(memcmp(idx_sc, idx_si, (size_t)(B_chk * draws) * sizeof(uint32_t)) == 0,
        "Rao-Wu scalar vs SIMD indices differ");
  double max_ref = 0.0, max_diff = 0.0;
  for (int64_t b = 0; b < B_chk; ++b) {
    double a = fabs(out_sc[b]);
    double d = fabs(out_sc[b] - out_si[b]);
    if (a > max_ref) max_ref = a;
    if (d > max_diff) max_diff = d;
  }
  CHECK(max_diff <= 1e-12 * max_ref, "Rao-Wu scalar vs SIMD float64 mismatch");

  CHECK(gb_rao_wu_cpu_simd(ytilde, offset, scale, H, 24, 11, k0, k1, 0, 2, out_half, NULL) == GB_OK,
        "chunk 1 failed");
  CHECK(gb_rao_wu_cpu_simd(ytilde, offset, scale, H, 40, 35, k0, k1, 0, 2, out_half + 24, NULL) ==
            GB_OK,
        "chunk 2 failed");
  for (int64_t b = 0; b < B_chk; ++b) {
    CHECK(fabs(out_half[b] - out_si[b]) <= 1e-12 * max_ref, "Rao-Wu batch chunking mismatch");
  }

  CHECK(gb_rao_wu_cpu_simd(ytilde, offset, scale, H, B_mc, 0, k0, k1, 0, 0, mc, NULL) == GB_OK,
        "MC Rao-Wu failed");
  double mean = 0.0;
  for (int64_t b = 0; b < B_mc; ++b) mean += mc[b];
  mean /= (double)B_mc;
  double var = 0.0;
  for (int64_t b = 0; b < B_mc; ++b) {
    double d = mc[b] - mean;
    var += d * d;
  }
  var /= (double)(B_mc - 1);
  CHECK(fabs(var - exact_ht_var) / exact_ht_var < 0.04, "Rao-Wu variance diverged from HT");

  free(mc);
  free(idx_si);
  free(idx_sc);
  free(out_half);
  free(out_si);
  free(out_sc);
  free(ytilde);
  free(y);
  return 0;
}

static int test_iid_moments_scalar_vs_simd(void) {
  const int64_t cases[6][3] = {
      {157, 3, 24},
      {192, 2, 8},
      {158, 2, 8},
      {159, 2, 8},
      {3, 2, 8},
      {300001, 1, 2},
  };
  uint64_t st = 7;
  uint32_t k0 = 0xDEADBEEFu, k1 = 0xFACEB00Cu;

  for (int ci = 0; ci < 6; ++ci) {
    int64_t n = cases[ci][0], R = cases[ci][1], B = cases[ci][2];
    for (int64_t C = 1; C <= 2; ++C) {
      int64_t K = (C == 2) ? 5 : 1;
      float* F = (float*)malloc((size_t)(R * n * C) * sizeof(float));
      double* out_sc = (double*)malloc((size_t)(R * B * K) * sizeof(double));
      double* out_si = (double*)malloc((size_t)(R * B * K) * sizeof(double));
      uint32_t* idx_sc = (uint32_t*)malloc((size_t)(R * B * n) * sizeof(uint32_t));
      uint32_t* idx_si = (uint32_t*)malloc((size_t)(R * B * n) * sizeof(uint32_t));
      CHECK(F && out_sc && out_si && idx_sc && idx_si, "malloc failed");

      for (int64_t i = 0; i < R * n * C; ++i) F[i] = (float)(2.0 * rand_uniform(&st) - 1.0);

      CHECK(gb_iid_moments_cpu(F, R, n, C, B, 5, k0, k1, B + 10, 2, out_sc, idx_sc) == GB_OK,
            "gb_iid_moments_cpu failed");
      CHECK(gb_iid_moments_cpu_simd(F, R, n, C, B, 5, k0, k1, B + 10, 2, out_si, idx_si) == GB_OK,
            "gb_iid_moments_cpu_simd failed");

      CHECK(memcmp(idx_sc, idx_si, (size_t)(R * B * n) * sizeof(uint32_t)) == 0,
            "i.i.d. scalar vs SIMD indices differ");
      double max_ref = 1e-12, max_diff = 0.0;
      for (int64_t i = 0; i < R * B * K; ++i) {
        double a = fabs(out_sc[i]);
        double d = fabs(out_sc[i] - out_si[i]);
        if (a > max_ref) max_ref = a;
        if (d > max_diff) max_diff = d;
      }
      CHECK(max_diff <= 1e-12 * max_ref, "i.i.d. scalar vs SIMD sums mismatch");

      free(idx_si);
      free(idx_sc);
      free(out_si);
      free(out_sc);
      free(F);
    }
  }
  return 0;
}

static int test_implicit_gemm_properties_and_sharding(void) {
  int64_t n = 384, k = 4, B = 64;
  double scales[4] = {1e12, 1e-12, 1e5, 0.0};
  double* Phi = (double*)malloc((size_t)(n * k) * sizeof(double));
  double* T_ref = (double*)malloc((size_t)(B * k) * sizeof(double));
  double* T_sim = (double*)malloc((size_t)(B * k) * sizeof(double));
  double* T_fp64_split = (double*)malloc((size_t)(B * k) * sizeof(double));
  double* T_sharded = (double*)malloc((size_t)(B * k) * sizeof(double));
  CHECK(Phi && T_ref && T_sim && T_fp64_split && T_sharded, "malloc failed");

  uint64_t st = 1234;
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t c = 0; c < k; ++c) {
      Phi[i * k + c] = (2.0 * rand_uniform(&st) - 1.0) * scales[c];
    }
  }

  gb_gemm_opts_t opts = gb_gemm_opts_default();
  opts.threads = 2;
  CHECK(gb_implicit_gemm_cpu(Phi, n, k, B, 7, &opts, T_ref) == GB_OK, "fp64 ref failed");

  /* Verify col0 sharding + accumulate_into_out matches unsharded run to fp64 precision. */
  const gb_weight_scheme_t sh_schemes[3] = {GB_WEIGHT_POISSON, GB_WEIGHT_POISSON,
                                            GB_WEIGHT_RADEMACHER};
  const int sh_bits[3] = {16, 32, 16};
  for (int s = 0; s < 3; ++s) {
    gb_gemm_opts_t o0 = gb_gemm_opts_default();
    o0.scheme = sh_schemes[s];
    o0.bits = sh_bits[s];
    o0.threads = 2;
    CHECK(gb_implicit_gemm_cpu(Phi, n, k, B, 7, &o0, T_ref) == GB_OK, "unsharded failed");

    o0.col0 = 0;
    o0.accumulate_into_out = 0;
    CHECK(gb_implicit_gemm_cpu(Phi, 128, k, B, 7, &o0, T_sharded) == GB_OK, "shard 0 failed");
    o0.col0 = 128;
    o0.accumulate_into_out = 1;
    CHECK(gb_implicit_gemm_cpu(Phi + 128 * k, n - 128, k, B, 7, &o0, T_sharded) == GB_OK,
          "shard 1 failed");
    for (int64_t c = 0; c < 3; ++c) {
      double max_r = 1e-12, max_e = 0.0;
      for (int64_t b = 0; b < B; ++b) {
        double r = fabs(T_ref[b * k + c]);
        double e = fabs(T_sharded[b * k + c] - T_ref[b * k + c]);
        if (r > max_r) max_r = r;
        if (e > max_e) max_e = e;
      }
      CHECK(max_e / max_r < 1e-12, "col0 sharded sum mismatch vs unsharded");
    }
  }

  /* Verify dynamic fp16 split across 24 orders of magnitude. */
  CHECK(gb_implicit_gemm_cpu(Phi, n, k, B, 7, &opts, T_ref) == GB_OK, "fp64 ref 2 failed");
  opts.accum = GB_ACCUM_COMPENSATED;
  opts.simulate_fp16_split = 1;
  CHECK(gb_implicit_gemm_cpu(Phi, n, k, B, 7, &opts, T_sim) == GB_OK, "fp16 split comp failed");
  opts.accum = GB_ACCUM_FP64;
  CHECK(gb_implicit_gemm_cpu(Phi, n, k, B, 7, &opts, T_fp64_split) == GB_OK,
        "fp16 split fp64 failed");

  for (int64_t c = 0; c < 3; ++c) {
    double max_ref = 0.0, max_err = 0.0, max_err64 = 0.0;
    for (int64_t b = 0; b < B; ++b) {
      double v = T_sim[b * k + c];
      CHECK(isfinite(v), "fp16-split produced non-finite value");
      double r = fabs(T_ref[b * k + c]);
      double e = fabs(v - T_ref[b * k + c]);
      double e64 = fabs(T_fp64_split[b * k + c] - T_ref[b * k + c]);
      if (r > max_ref) max_ref = r;
      if (e > max_err) max_err = e;
      if (e64 > max_err64) max_err64 = e64;
    }
    CHECK(max_err / max_ref < 1e-5, "fp16-split relative error exceeded 1e-5");
    CHECK(max_err64 / max_ref < 1e-5, "fp64 fp16-split relative error exceeded 1e-5");
  }
  for (int64_t b = 0; b < B; ++b) CHECK(T_sim[b * k + 3] == 0.0, "zero column not exact zero");
  free(T_sharded);
  free(T_fp64_split);
  free(T_sim);
  free(T_ref);
  free(Phi);

  /* 2D Philox counter chunking + no 32-bit wrap-around past 2^31. */
  int64_t nw = 200, Bw = 32;
  int32_t* W_full = (int32_t*)malloc((size_t)(Bw * nw) * sizeof(int32_t));
  int32_t* W_part = (int32_t*)malloc((size_t)(Bw * nw) * sizeof(int32_t));
  int32_t* W_high = (int32_t*)malloc((size_t)(8 * nw) * sizeof(int32_t));
  CHECK(W_full && W_part && W_high, "malloc failed");

  for (int s = 0; s < 3; ++s) {
    gb_gemm_opts_t wo = gb_gemm_opts_default();
    wo.scheme = sh_schemes[s];
    wo.bits = sh_bits[s];
    wo.threads = 2;
    CHECK(gb_weights_cpu(nw, Bw, 123456789ULL, &wo, W_full) == GB_OK, "W_full failed");
    CHECK(gb_weights_cpu(nw, 13, 123456789ULL, &wo, W_part) == GB_OK, "W_part1 failed");
    wo.row0 = 13;
    CHECK(gb_weights_cpu(nw, Bw - 13, 123456789ULL, &wo, W_part + 13 * nw) == GB_OK,
          "W_part2 failed");
    CHECK(memcmp(W_full, W_part, (size_t)(Bw * nw) * sizeof(int32_t)) == 0,
          "row0 chunking mismatch");
    wo.row0 = ((int64_t)1 << 31) + 17;
    CHECK(gb_weights_cpu(nw, 8, 123456789ULL, &wo, W_high) == GB_OK, "W_high failed");
    CHECK(memcmp(W_full, W_high, (size_t)(8 * nw) * sizeof(int32_t)) != 0,
          "high row0 wrapped onto row 0");
  }
  free(W_high);
  free(W_part);
  free(W_full);

  /* Neumaier compensated fp32 eliminates large-n tile drift vs naive fp32. */
  int64_t n_drift = 32768, B_drift = 16;
  double* y_drift = (double*)malloc((size_t)n_drift * sizeof(double));
  double out_f64[16], out_naive[16], out_comp[16];
  CHECK(y_drift != NULL, "malloc failed");
  for (int64_t i = 0; i < n_drift; ++i) y_drift[i] = (i < 64) ? 1.0e6 : 1.0;

  gb_gemm_opts_t od = gb_gemm_opts_default();
  od.threads = 2;
  CHECK(gb_implicit_gemm_cpu(y_drift, n_drift, 1, B_drift, 11, &od, out_f64) == GB_OK, "f64 failed");
  od.accum = GB_ACCUM_FP32;
  CHECK(gb_implicit_gemm_cpu(y_drift, n_drift, 1, B_drift, 11, &od, out_naive) == GB_OK,
        "fp32 failed");
  od.accum = GB_ACCUM_COMPENSATED;
  CHECK(gb_implicit_gemm_cpu(y_drift, n_drift, 1, B_drift, 11, &od, out_comp) == GB_OK,
        "comp failed");

  double err_naive = 0.0, err_comp = 0.0;
  for (int64_t b = 0; b < B_drift; ++b) {
    double en = fabs(out_naive[b] - out_f64[b]);
    double ec = fabs(out_comp[b] - out_f64[b]);
    if (en > err_naive) err_naive = en;
    if (ec > err_comp) err_comp = ec;
  }
  CHECK(err_naive > 50.0, "expected naive fp32 to drift by > 50");
  CHECK(err_comp < 1e-6, "expected Neumaier fp32 to match fp64 within 1e-6");
  free(y_drift);

  /* Poisson(1) & Rademacher weight distribution moments. */
  int64_t nd = 512, Bd = 1000;
  int32_t* W = (int32_t*)malloc((size_t)(nd * Bd) * sizeof(int32_t));
  CHECK(W != NULL, "malloc failed");
  CHECK(gb_weights_cpu(nd, Bd, 2026ULL, NULL, W) == GB_OK, "Poisson weights failed");
  double sum = 0.0, sum2 = 0.0;
  for (int64_t i = 0; i < nd * Bd; ++i) {
    sum += (double)W[i];
    sum2 += (double)W[i] * (double)W[i];
  }
  double mean = sum / (double)(nd * Bd);
  double var = sum2 / (double)(nd * Bd) - mean * mean;
  CHECK(fabs(mean - 1.0) < 0.01 && fabs(var - 1.0) < 0.02, "Poisson(1) moments out of tolerance");

  gb_gemm_opts_t wr = gb_gemm_opts_default();
  wr.scheme = GB_WEIGHT_RADEMACHER;
  CHECK(gb_weights_cpu(nd, Bd, 2026ULL, &wr, W) == GB_OK, "Rademacher weights failed");
  sum = 0.0;
  sum2 = 0.0;
  for (int64_t i = 0; i < nd * Bd; ++i) {
    CHECK(W[i] == -1 || W[i] == 1, "Rademacher weight not in {-1, +1}");
    sum += (double)W[i];
    sum2 += (double)W[i] * (double)W[i];
  }
  mean = sum / (double)(nd * Bd);
  var = sum2 / (double)(nd * Bd) - mean * mean;
  CHECK(fabs(mean) < 0.01 && fabs(var - 1.0) < 0.01, "Rademacher moments out of tolerance");
  free(W);
  return 0;
}

static int test_kidney_stats_and_bca(void) {
  FILE* fp = fopen("benchmarks/data/kidney.txt", "r");
  if (!fp) return 2;

  char header[256];
  if (!fgets(header, sizeof(header), fp)) {
    fclose(fp);
    return 1;
  }

  float raw[256 * 2];
  int64_t n = 0;
  double mx = 0.0, my = 0.0;
  double x_val, y_val;
  while (n < 256 && fscanf(fp, "%lf %lf", &x_val, &y_val) == 2) {
    raw[2 * n] = (float)x_val;
    raw[2 * n + 1] = (float)y_val;
    mx += x_val;
    my += y_val;
    ++n;
  }
  fclose(fp);
  CHECK(n == 157, "expected 157 rows in CASI kidney.txt");

  mx /= (double)n;
  my /= (double)n;
  float F[157 * 2];
  double total[5] = {0.0};
  for (int64_t i = 0; i < n; ++i) {
    F[2 * i] = (float)((double)raw[2 * i] - mx);
    F[2 * i + 1] = (float)((double)raw[2 * i + 1] - my);
    double x = (double)F[2 * i], y = (double)F[2 * i + 1];
    total[0] += x;
    total[1] += y;
    total[2] += x * x;
    total[3] += y * y;
    total[4] += x * y;
  }
  double theta = 0.0;
  CHECK(gb_correlation_from_sums(total, 1, n, &theta) == GB_OK, "correlation failed");
  CHECK(fabs(theta - (-0.572)) < 0.001, "kidney correlation != -0.572 (CASI p. 157)");

  double jack[157];
  CHECK(gb_jackknife_correlation(F, n, jack) == GB_OK, "jackknife failed");
  for (int64_t drop = 0; drop < n; ++drop) {
    double s[5] = {0.0};
    for (int64_t i = 0; i < n; ++i) {
      if (i == drop) continue;
      double x = (double)F[2 * i], y = (double)F[2 * i + 1];
      s[0] += x; s[1] += y; s[2] += x * x; s[3] += y * y; s[4] += x * y;
    }
    double r_direct = 0.0;
    CHECK(gb_correlation_from_sums(s, 1, n - 1, &r_direct) == GB_OK, "direct corr failed");
    CHECK(fabs(jack[drop] - r_direct) < 1e-12, "O(n) jackknife mismatch vs direct O(n^2)");
  }

  int64_t B = 2000;
  double* sums = (double*)malloc((size_t)(B * 5) * sizeof(double));
  double* reps = (double*)malloc((size_t)B * sizeof(double));
  CHECK(sums && reps, "malloc failed");
  CHECK(gb_iid_moments_cpu_simd(F, 1, n, 2, B, 0, 0x11112222u, 0x33334444u, 0, 0, sums, NULL) ==
            GB_OK,
        "iid moments failed");
  CHECK(gb_correlation_from_sums(sums, B, n, reps) == GB_OK, "rep correlations failed");

  double ci_std[2], ci_pct[2], ci_bca[2];
  CHECK(gb_intervals_from_replicates(reps, B, theta, jack, n, 0.05, ci_std, ci_pct, ci_bca) ==
            GB_OK,
        "intervals failed");
  CHECK(ci_std[0] < theta && theta < ci_std[1], "theta outside standard CI");
  CHECK(ci_pct[0] < theta && theta < ci_pct[1], "theta outside percentile CI");
  CHECK(ci_bca[0] < theta && theta < ci_bca[1], "theta outside BCa CI");
  CHECK(ci_bca[0] > -0.75 && ci_bca[1] < -0.40, "BCa CI out of expected kidney range");

  free(reps);
  free(sums);
  return 0;
}

static int test_edge_cases(void) {
  double bad_sums[2][5] = {
      {10.0, 10.0, 10.0, 10.0, 10.0},
      {10.0, 10.0, 9.99, 9.99, 10.0},
  };
  double r_out[2] = {-99.0, -99.0};
  CHECK(gb_correlation_from_sums(&bad_sums[0][0], 2, 10, r_out) == GB_OK, "corr bad_sums failed");
  CHECK(r_out[0] == 0.0 && r_out[1] == 0.0, "degenerate variance did not yield 0.0 correlation");

  double reps[8] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  double jack_const[4] = {4.5, 4.5, 4.5, 4.5};
  double jack_skew[4] = {0.0, 0.0, 0.0, -100.0};
  double ci_std[2], ci_pct[2], ci_bca[2];

  CHECK(gb_intervals_from_replicates(reps, 8, 4.5, jack_const, 4, 0.05, ci_std, ci_pct, ci_bca) ==
            GB_OK,
        "BCa constant jackknife failed");
  CHECK(isfinite(ci_bca[0]) && isfinite(ci_bca[1]) && ci_bca[0] <= ci_bca[1],
        "BCa constant jackknife produced NaN or inverted CI");

  CHECK(gb_intervals_from_replicates(reps, 8, 0.0, jack_const, 4, 0.05, ci_std, ci_pct, ci_bca) ==
            GB_OK,
        "BCa p0 == 0 failed");
  CHECK(ci_bca[0] == 1.0 && ci_bca[1] == 1.0, "BCa p0 == 0 unexpected bounds");

  CHECK(gb_intervals_from_replicates(reps, 8, 7.5, jack_skew, 4, 0.05, ci_std, ci_pct, ci_bca) ==
            GB_OK,
        "BCa pole test failed");
  CHECK(isfinite(ci_bca[0]) && isfinite(ci_bca[1]) && ci_bca[0] <= ci_bca[1],
        "BCa pole produced inverted or NaN interval");

  CHECK(gb_intervals_from_replicates(reps, 8, 4.5, NULL, 0, 0.05, ci_std, ci_pct, ci_bca) ==
            GB_ERR_INVALID_ARG,
        "expected error when out_bca != NULL without jackknife");
  CHECK(gb_intervals_from_replicates(reps, 8, 4.5, jack_const, 4, NAN, ci_std, ci_pct, ci_bca) ==
            GB_ERR_INVALID_ARG,
        "expected error on NaN alpha");
  double reps_nan[4] = {1.0, NAN, 3.0, 4.0};
  CHECK(gb_intervals_from_replicates(reps_nan, 4, 2.0, jack_const, 4, 0.05, ci_std, ci_pct,
                                     ci_bca) == GB_ERR_INVALID_ARG,
        "expected error on NaN replicate");

  double y_s[2] = {0.0, 0.0}, sc_s[2] = {0.0, 0.0}, out_s[4] = {1.0, 1.0, 1.0, 1.0};
  int64_t bad_off[3] = {0, 0, 2};
  int64_t single_off[3] = {0, 1, 2};
  CHECK(gb_rao_wu_cpu(y_s, bad_off, sc_s, 2, 4, 0, 1u, 2u, 0, 1, out_s, NULL) == GB_ERR_INVALID_ARG,
        "expected error on n_h == 0 stratum");
  CHECK(gb_rao_wu_cpu(y_s, single_off, sc_s, 2, 4, 0, 1u, 2u, 2, 1, out_s, NULL) == GB_OK,
        "singleton strata failed");
  CHECK(out_s[0] == 0.0 && out_s[3] == 0.0, "singleton strata nonzero output");

  float f_dummy[4] = {0.0f};
  double d_dummy[4] = {0.0};
  CHECK(gb_iid_moments_cpu(f_dummy, 1, 0, 2, 4, 0, 1u, 2u, 0, 1, d_dummy, NULL) ==
            GB_ERR_INVALID_ARG,
        "expected error on n == 0");
  CHECK(gb_iid_moments_cpu(f_dummy, 1, 2, 3, 4, 0, 1u, 2u, 0, 1, d_dummy, NULL) ==
            GB_ERR_INVALID_ARG,
        "expected error on C == 3");

  /* Unaligned col0 rejected cleanly. */
  gb_gemm_opts_t bad_col0 = gb_gemm_opts_default();
  bad_col0.col0 = 64;
  CHECK(gb_implicit_gemm_cpu(y_s, 2, 1, 2, 1ULL, &bad_col0, out_s) == GB_ERR_INVALID_ARG,
        "expected error on col0 % 128 != 0");

  /* round_to_fp16 independence from dynamic FP rounding mode (FE_TOWARDZERO vs FE_TONEAREST). */
  double phi_r[8] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  double out_near[4], out_zero[4];
  gb_gemm_opts_t ro = gb_gemm_opts_default();
  ro.accum = GB_ACCUM_FP64;
  ro.simulate_fp16_split = 1;
  ro.threads = 1;
  int saved_rm = fegetround();
  fesetround(FE_TONEAREST);
  CHECK(gb_implicit_gemm_cpu(phi_r, 8, 1, 4, 99, &ro, out_near) == GB_OK, "FE_TONEAREST failed");
  fesetround(FE_TOWARDZERO);
  CHECK(gb_implicit_gemm_cpu(phi_r, 8, 1, 4, 99, &ro, out_zero) == GB_OK, "FE_TOWARDZERO failed");
  fesetround(saved_rm);
  for (int b = 0; b < 4; ++b) {
    CHECK(fabs(out_near[b] - out_zero[b]) <= 1e-12, "fp16 split depended on rounding mode");
  }
  return 0;
}

static int test_metal_rao_wu_and_implicit_gemm(void) {
  if (!gb_metal_available()) return 2;

  /* 1. Metal Rao-Wu (one-shot + resident handle) parity vs CPU. */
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
  CHECK(y64 && y32, "malloc failed");

  uint64_t st = 999;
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

  /* Verify Metal Rao-Wu across all 3 dispatch regimes: simdgroup, sub4 (B>=1024), thread (B>=8192). */
  const uint32_t rw_Bs[3] = {256u, 1050u, 8200u};
  for (int ri = 0; ri < 3; ++ri) {
    uint32_t B = rw_Bs[ri];
    uint32_t record = 32u, start = 17u;
    uint32_t k0 = 0x13579BDFu, k1 = 0x2468ACE0u;
    double* out_cpu = (double*)malloc((size_t)B * sizeof(double));
    float* out_gpu = (float*)malloc((size_t)B * sizeof(float));
    float* out_res = (float*)malloc((size_t)B * sizeof(float));
    uint32_t* idx_cpu = (uint32_t*)malloc((size_t)(record * draws) * sizeof(uint32_t));
    uint32_t* idx_gpu = (uint32_t*)malloc((size_t)(record * draws) * sizeof(uint32_t));
    CHECK(out_cpu && out_gpu && out_res && idx_cpu && idx_gpu, "malloc failed");

    CHECK(gb_rao_wu_cpu(y64, offset64, scale64, H, B, start, k0, k1, record, 0, out_cpu, idx_cpu) ==
              GB_OK,
          "CPU Rao-Wu failed");
    double ms = 0.0;
    CHECK(gb_metal_rao_wu(y32, offset32, scale32, H, B, start, k0, k1, record, 0, out_gpu, idx_gpu,
                          &ms) == GB_OK,
          "gb_metal_rao_wu failed");
    CHECK(memcmp(idx_cpu, idx_gpu, (size_t)(record * draws) * sizeof(uint32_t)) == 0,
          "Metal GPU drawn indices differ from C CPU");

    gb_metal_rao_wu_handle_t* mh = NULL;
    CHECK(gb_metal_rao_wu_create(y32, offset32, scale32, H, B, start, k0, k1, 0, &mh) == GB_OK &&
              mh != NULL,
          "gb_metal_rao_wu_create failed");
    CHECK(gb_metal_rao_wu_run(mh, out_res, &ms) == GB_OK, "gb_metal_rao_wu_run failed");
    gb_metal_rao_wu_destroy(mh);

    double max_ref = 1e-12, max_diff = 0.0, max_res_diff = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
      double a = fabs(out_cpu[b]);
      double d = fabs((double)out_gpu[b] - out_cpu[b]);
      double dr = fabs((double)out_res[b] - out_cpu[b]);
      if (a > max_ref) max_ref = a;
      if (d > max_diff) max_diff = d;
      if (dr > max_res_diff) max_res_diff = dr;
    }
    CHECK(max_diff <= 1e-5 * max_ref && max_res_diff <= 1e-5 * max_ref,
          "Metal Rao-Wu float32 mismatch vs CPU float64");
    if (ri == 0) {
      CHECK(gb_metal_rao_wu(y32, offset32, scale32, H, B, start, k0, k1, 0, 17, out_gpu, NULL,
                            &ms) == GB_ERR_INVALID_ARG,
            "Metal accepted invalid threads_per_group");
    }

    free(idx_gpu);
    free(idx_cpu);
    free(out_res);
    free(out_gpu);
    free(out_cpu);
  }
  free(y32);
  free(y64);

  /*
   * 2. Metal implicit GEMM T = W Phi parity across all 4 kernel tiers + CPU SME bn=256:
   *    - dot_k4 (k = 1, 2, 3, 4; non-aligned n=4357 tails + Split-N + col0 sharding)
   *    - mma_k8 (k = 5; unaligned k + Split-N)
   *    - mma_k32 (k = 17 unsplit + explicit W*Phi CPU SME check; k = 32 crossing 8192 flush)
   *    - mma_k64 (k = 71; 8-sg 64x64x32 unaligned k/B + crossing 8192 flush)
   */
  const uint32_t cases_n[8] = {4357u, 4357u, 4357u, 4357u, 4352u, 512u, 9000u, 9000u};
  const uint32_t cases_k[8] = {1u, 2u, 3u, 4u, 5u, 17u, 32u, 71u};
  const uint32_t cases_B[8] = {70u, 70u, 70u, 70u, 70u, 96u, 70u, 70u};
  for (int ci = 0; ci < 8; ++ci) {
    uint32_t ng = cases_n[ci], kg = cases_k[ci], Bg = cases_B[ci];
    double* phi64 = (double*)malloc((size_t)ng * kg * sizeof(double));
    float* phi32 = (float*)malloc((size_t)ng * kg * sizeof(float));
    double* t_cpu = (double*)malloc((size_t)Bg * kg * sizeof(double));
    double* t_mtl = (double*)malloc((size_t)Bg * kg * sizeof(double));
    double* t_sh = (double*)malloc((size_t)Bg * kg * sizeof(double));
    CHECK(phi64 && phi32 && t_cpu && t_mtl && t_sh, "malloc failed");

    for (size_t i = 0; i < (size_t)ng * kg; ++i) {
      float v = (float)(2.0 * rand_uniform(&st) - 1.0);
      phi32[i] = v;
      phi64[i] = (double)v;
    }

    const gb_weight_scheme_t schemes[3] = {GB_WEIGHT_POISSON, GB_WEIGHT_POISSON,
                                           GB_WEIGHT_RADEMACHER};
    const int bits_arr[3] = {16, 32, 16};
    for (int s = 0; s < 3; ++s) {
      double ms = 0.0;
      gb_gemm_opts_t go = gb_gemm_opts_default();
      go.scheme = schemes[s];
      go.bits = bits_arr[s];
      go.row0 = 13;
      CHECK(gb_implicit_gemm_cpu(phi64, ng, kg, Bg, 2026ULL, &go, t_cpu) == GB_OK,
            "CPU gemm failed");
      CHECK(gb_metal_implicit_gemm(phi32, ng, kg, Bg, 2026ULL, &go, t_mtl, &ms) == GB_OK,
            "Metal gemm failed");

      /* Cross-check CPU SME bn=256 / NEON (fp64 + compensated fp32 + fp16-split) vs explicit W*Phi. */
      if (ci == 5) {
        int32_t* Wref = (int32_t*)malloc((size_t)Bg * ng * sizeof(int32_t));
        double* t_comp = (double*)malloc((size_t)Bg * kg * sizeof(double));
        double* t_split = (double*)malloc((size_t)Bg * kg * sizeof(double));
        CHECK(Wref != NULL && t_comp != NULL && t_split != NULL, "malloc failed");
        CHECK(gb_weights_cpu(ng, Bg, 2026ULL, &go, Wref) == GB_OK, "gb_weights_cpu failed");
        gb_gemm_opts_t gc = go;
        gc.accum = GB_ACCUM_COMPENSATED;
        gc.block_n = 512;
        CHECK(gb_implicit_gemm_cpu(phi64, ng, kg, Bg, 2026ULL, &gc, t_comp) == GB_OK,
              "CPU compensated gemm failed");
        gc.simulate_fp16_split = 1;
        CHECK(gb_implicit_gemm_cpu(phi64, ng, kg, Bg, 2026ULL, &gc, t_split) == GB_OK,
              "CPU fp16-split compensated gemm failed");
        double mr_c = 1e-12, md_c = 0.0, md_s = 0.0;
        for (uint32_t b = 0; b < Bg; ++b) {
          for (uint32_t c = 0; c < kg; ++c) {
            double ref = 0.0;
            for (uint32_t j = 0; j < ng; ++j) {
              ref += (double)Wref[(size_t)b * ng + j] * phi64[(size_t)j * kg + c];
            }
            size_t idx = (size_t)b * kg + c;
            CHECK(fabs(t_cpu[idx] - ref) <= 1e-11 * (fabs(ref) + 1.0),
                  "CPU SME/NEON gemm diverged from explicit W * Phi");
            if (fabs(ref) > mr_c) mr_c = fabs(ref);
            if (fabs(t_comp[idx] - ref) > md_c) md_c = fabs(t_comp[idx] - ref);
            if (fabs(t_split[idx] - ref) > md_s) md_s = fabs(t_split[idx] - ref);
          }
        }
        CHECK(md_c <= 1e-5 * mr_c && md_s <= 1e-5 * mr_c,
              "CPU compensated/fp16-split SME gemm mismatch vs exact fp64");
        free(t_split);
        free(t_comp);
        free(Wref);
      }

      /* Also verify direct GB_ACCUM_FP32 (!FC_USE_COMP) path on dot_k4 and 8-sg mma_k64. */
      if ((ci == 0 || ci == 3 || ci == 7) && s != 1) {
        gb_gemm_opts_t gf = go;
        gf.accum = GB_ACCUM_FP32;
        CHECK(gb_metal_implicit_gemm(phi32, ng, kg, Bg, 2026ULL, &gf, t_sh, &ms) == GB_OK,
              "Metal fp32 gemm failed");
        double mr_f = 1e-12, md_f = 0.0;
        for (size_t i = 0; i < (size_t)Bg * kg; ++i) {
          double a = fabs(t_cpu[i]);
          double d = fabs(t_sh[i] - t_cpu[i]);
          if (a > mr_f) mr_f = a;
          if (d > md_f) md_f = d;
        }
        CHECK(md_f <= 2e-5 * mr_f, "Metal fp32 implicit GEMM mismatch vs CPU fp64");
      }

      /* Sharded col0 = 0 + split_n must match unsharded Metal & CPU. */
      uint32_t split_n = (ng > 1024u) ? 2048u : 256u;
      go.col0 = 0;
      go.accumulate_into_out = 0;
      CHECK(gb_metal_implicit_gemm(phi32, split_n, kg, Bg, 2026ULL, &go, t_sh, &ms) == GB_OK,
            "Metal shard 0 failed");
      go.col0 = (int64_t)split_n;
      go.accumulate_into_out = 1;
      CHECK(gb_metal_implicit_gemm(phi32 + (size_t)split_n * kg, ng - split_n, kg, Bg, 2026ULL,
                                   &go, t_sh, &ms) == GB_OK,
            "Metal shard 1 failed");

      double mr = 1e-12, md = 0.0, ms_d = 0.0;
      for (size_t i = 0; i < (size_t)Bg * kg; ++i) {
        double a = fabs(t_cpu[i]);
        double d = fabs(t_mtl[i] - t_cpu[i]);
        double ds = fabs(t_sh[i] - t_cpu[i]);
        if (a > mr) mr = a;
        if (d > md) md = d;
        if (ds > ms_d) ms_d = ds;
      }
      CHECK(md <= 1e-5 * mr && ms_d <= 1e-5 * mr, "Metal implicit GEMM mismatch vs CPU fp64");
    }

    free(t_sh);
    free(t_mtl);
    free(t_cpu);
    free(phi32);
    free(phi64);
  }
  return 0;
}

int main(void) {
  printf("gpu-bootstrap native C test suite\n");
  printf("  Threading: %s | Threads: %d | SIMD bits: %d | Metal: %s (%s)\n",
         gb_threading_backend(), gb_threads_available(), gb_simd_bits(),
         gb_metal_available() ? "available" : "unavailable",
         gb_metal_available() ? gb_metal_device_name() : "none");

  RUN_TEST(test_philox_random123_vectors);
  RUN_TEST(test_lemire_uniformity_and_retry);
  RUN_TEST(test_rao_wu_cpu_and_ht_variance);
  RUN_TEST(test_iid_moments_scalar_vs_simd);
  RUN_TEST(test_implicit_gemm_properties_and_sharding);
  RUN_TEST(test_kidney_stats_and_bca);
  RUN_TEST(test_edge_cases);
  RUN_TEST(test_metal_rao_wu_and_implicit_gemm);

  printf("Summary: %d passed, %d skipped, %d failed\n", g_passed, g_skipped, g_failed);
  return g_failed == 0 ? 0 : 1;
}
