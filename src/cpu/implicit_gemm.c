/*
 * Matrix-free weighted sums T = W Phi in native C11 + OpenMP.
 *
 * Bit-identical CPU twin of the GPU implicit GEMM generator:
 *   - 2D uint32 Philox4x32-r counter (q, row0 + b, 0, 0) eliminates 32-bit wrap-around.
 *   - Poisson(1) weights via 16-bit 3-step binary search or 31-bit CDF inversion.
 *   - Rademacher (+/-1) wild bootstrap weights at 1 bit per weight (128 weights / block).
 *   - Streams weight tiles on the stack (O(1) weight memory, never allocates B x n).
 *   - Supports exact fp64, naive fp32, Neumaier-compensated fp32, and dynamic-scaled
 *     IEEE-754 binary16 (hi + lo) splitting matching Tensor Core execution.
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Exact round(2^31 * F(k)) for k = 0..8 where F is the Poisson(1) CDF. */
static const int32_t GB_CDF31[9] = {
    790015084, 1580030169, 1975037711, 2106706892, 2139624187,
    2146207646, 2147304889, 2147461638, 2147481232,
};

/* Exact round(2^16 * F(k)) for k = 0..6 where F is the Poisson(1) CDF. */
static const int32_t GB_CDF16[7] = {
    24109, 48219, 60273, 64292, 65296, 65497, 65531,
};

static inline int32_t poisson31(uint32_t r) {
  int32_t u = (int32_t)(r >> 1);
  int32_t w = 0;
  for (int i = 0; i < 9; ++i) w += (u >= GB_CDF31[i]);
  return w;
}

static inline int32_t poisson16(uint32_t u16) {
  int32_t u = (int32_t)u16;
  int32_t t1 = u >= GB_CDF16[3];
  int32_t t2 = u >= (t1 ? GB_CDF16[5] : GB_CDF16[1]);
  int32_t t3 = u >= (t1 ? (t2 ? GB_CDF16[6] : GB_CDF16[4])
                        : (t2 ? GB_CDF16[2] : GB_CDF16[0]));
  return 4 * t1 + 2 * t2 + t3;
}

/*
 * Generate weights for columns [n0, n1) of replicate `row` into w_out[0 .. n1 - n0 - 1].
 * Matches the 2D counter (q, row, 0, 0) layout of the GPU kernel bit for bit.
 */
static void generate_weight_slice(int64_t n0, int64_t n1, uint32_t row, uint32_t k0, uint32_t k1,
                                  int scheme, int bits, int rounds, int32_t* w_out) {
  if (scheme == GB_WEIGHT_RADEMACHER) {
    int64_t q0 = n0 / 128;
    int64_t q1 = (n1 + 127) / 128;
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 128;
      int64_t lo = base > n0 ? base : n0;
      int64_t hi = (base + 128) < n1 ? (base + 128) : n1;
      for (int64_t j = lo; j < hi; ++j) {
        int64_t loc = j - base;
        uint32_t bit = (c[loc >> 5] >> (uint32_t)(loc & 31)) & 1u;
        w_out[j - n0] = (int32_t)(2 * (int32_t)bit - 1);
      }
    }
    return;
  }

  if (bits == 32) {
    int64_t q0 = n0 / 4;
    int64_t q1 = (n1 + 3) / 4;
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 4;
      for (int e = 0; e < 4; ++e) {
        int64_t j = base + e;
        if (j >= n0 && j < n1) w_out[j - n0] = poisson31(c[e]);
      }
    }
    return;
  }

  /* Default: 16-bit Poisson(1), 8 weights per Philox block. */
  int64_t q0 = n0 / 8;
  int64_t q1 = (n1 + 7) / 8;
  for (int64_t q = q0; q < q1; ++q) {
    uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
    philox_rounds(c, k0, k1, rounds);
    int64_t base = q * 8;
    for (int e = 0; e < 4; ++e) {
      int64_t j0 = base + 2 * e;
      int64_t j1 = j0 + 1;
      if (j0 >= n0 && j0 < n1) w_out[j0 - n0] = poisson16(c[e] & 0xFFFFu);
      if (j1 >= n0 && j1 < n1) w_out[j1 - n0] = poisson16((c[e] >> 16) & 0xFFFFu);
    }
  }
}

/* Exact IEEE-754 double -> binary16 -> double round-to-nearest-even (portable C11). */
static double round_to_fp16(double x) {
  if (x == 0.0 || !isfinite(x)) return x;
  int sign = signbit(x) ? -1 : 1;
  double ax = fabs(x);
  if (ax >= 65520.0) return sign * INFINITY;
  int exp = 0;
  double frac = frexp(ax, &exp); /* ax = frac * 2^exp, frac in [0.5, 1.0) */
  int biased = exp + 14;         /* IEEE-754 binary16 normal exponent in [1..30] */
  if (biased >= 1) {
    /* 11 bits of precision (1 implicit + 10 explicit): scale frac to [1024, 2048). */
    double scaled = ldexp(frac, 11);
    double r = rint(scaled);
    if (fabs(scaled - r) == 0.5 && fmod(r, 2.0) != 0.0) {
      r = (r > scaled) ? (r - 1.0) : (r + 1.0);
    }
    double val = ldexp(r, exp - 11);
    return sign * (val > 65504.0 ? INFINITY : val);
  }
  /* Subnormal range: quantum is 2^-24. */
  double scaled = ldexp(ax, 24);
  double r = rint(scaled);
  if (fabs(scaled - r) == 0.5 && fmod(r, 2.0) != 0.0) {
    r = (r > scaled) ? (r - 1.0) : (r + 1.0);
  }
  return sign * ldexp(r, -24);
}

void gb_weights_cpu(int64_t n, int64_t B, uint64_t seed, int scheme, int bits, int rounds,
                    int64_t row0, int threads, int32_t* out) {
  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
  if (threads <= 0) threads = gb_threads_available();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
  (void)threads;
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t row = (uint32_t)((uint64_t)row0 + (uint64_t)b);
    generate_weight_slice(0, n, row, k0, k1, scheme, bits, rounds, out + b * n);
  }
}

void gb_implicit_gemm_cpu(const double* phi, int64_t n, int64_t k, int64_t B, uint64_t seed,
                          int scheme, int bits, int rounds, int64_t row0, int accum_mode,
                          int block_n, int simulate_fp16_split, int threads, double* out) {
  if (n <= 0 || k <= 0 || B <= 0) return;
  if (block_n <= 0) block_n = 64;
  if (threads <= 0) threads = gb_threads_available();
#ifndef _OPENMP
  (void)threads;
#endif

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);

  /* Fast exact fp64 streaming path: zero heap allocation for Phi or W. */
  if (accum_mode == GB_ACCUM_FP64 && !simulate_fp16_split) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int64_t b = 0; b < B; ++b) {
      uint32_t row = (uint32_t)((uint64_t)row0 + (uint64_t)b);
      double* out_row = out + b * k;
      for (int64_t c = 0; c < k; ++c) out_row[c] = 0.0;

      int32_t w_tile[128];
      int64_t step = block_n < 128 ? block_n : 128;
      for (int64_t n0 = 0; n0 < n; n0 += step) {
        int64_t n1 = (n0 + step) < n ? (n0 + step) : n;
        generate_weight_slice(n0, n1, row, k0, k1, scheme, bits, rounds, w_tile);
        for (int64_t j = n0; j < n1; ++j) {
          double w = (double)w_tile[j - n0];
          if (w == 0.0) continue;
          const double* p_row = phi + j * k;
          for (int64_t c = 0; c < k; ++c) out_row[c] += w * p_row[c];
        }
      }
    }
    return;
  }

  /* Scaled fp16-split and/or fp32 / Neumaier-compensated tiled path. */
  double* col_scale = (double*)malloc((size_t)k * sizeof(double));
  float* hi_f = (float*)malloc((size_t)n * (size_t)k * sizeof(float));
  float* lo_f = simulate_fp16_split ? (float*)malloc((size_t)n * (size_t)k * sizeof(float)) : NULL;
  if (!col_scale || !hi_f || (simulate_fp16_split && !lo_f)) {
    free(col_scale);
    free(hi_f);
    free(lo_f);
    return;
  }

  for (int64_t c = 0; c < k; ++c) {
    if (simulate_fp16_split) {
      double m = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        double v = fabs(phi[j * k + c]);
        if (v > m) m = v;
      }
      col_scale[c] = m > 0.0 ? m : 1.0;
    } else {
      col_scale[c] = 1.0;
    }
  }

  for (int64_t j = 0; j < n; ++j) {
    for (int64_t c = 0; c < k; ++c) {
      double v = phi[j * k + c] / col_scale[c];
      if (simulate_fp16_split) {
        double h = round_to_fp16(v);
        double l = round_to_fp16(v - h);
        hi_f[j * k + c] = (float)h;
        lo_f[j * k + c] = (float)l;
      } else {
        hi_f[j * k + c] = (float)v;
      }
    }
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t row = (uint32_t)((uint64_t)row0 + (uint64_t)b);
    float* acc = (float*)calloc((size_t)k, sizeof(float));
    float* comp = (float*)calloc((size_t)k, sizeof(float));
    float* delta_hi = (float*)malloc((size_t)k * sizeof(float));
    float* delta_lo = simulate_fp16_split ? (float*)malloc((size_t)k * sizeof(float)) : NULL;
    int32_t* w_tile = (int32_t*)malloc((size_t)block_n * sizeof(int32_t));

    if (acc && comp && delta_hi && w_tile && (!simulate_fp16_split || delta_lo)) {
      for (int64_t n0 = 0; n0 < n; n0 += block_n) {
        int64_t n1 = (n0 + block_n) < n ? (n0 + block_n) : n;
        generate_weight_slice(n0, n1, row, k0, k1, scheme, bits, rounds, w_tile);
        memset(delta_hi, 0, (size_t)k * sizeof(float));
        if (delta_lo) memset(delta_lo, 0, (size_t)k * sizeof(float));

        for (int64_t j = n0; j < n1; ++j) {
          float w = (float)w_tile[j - n0];
          if (w == 0.0f) continue;
          const float* ph = hi_f + j * k;
          for (int64_t c = 0; c < k; ++c) delta_hi[c] += w * ph[c];
          if (delta_lo) {
            const float* pl = lo_f + j * k;
            for (int64_t c = 0; c < k; ++c) delta_lo[c] += w * pl[c];
          }
        }

        for (int64_t c = 0; c < k; ++c) {
          float delta = delta_lo ? (delta_hi[c] + delta_lo[c]) : delta_hi[c];
          if (accum_mode == GB_ACCUM_COMPENSATED) {
            float a = acc[c];
            float t = a + delta;
            if (fabsf(a) >= fabsf(delta)) {
              comp[c] += (a - t) + delta;
            } else {
              comp[c] += (delta - t) + a;
            }
            acc[c] = t;
          } else {
            acc[c] += delta;
          }
        }
      }

      double* out_row = out + b * k;
      for (int64_t c = 0; c < k; ++c) {
        double sum = (accum_mode == GB_ACCUM_COMPENSATED)
                         ? ((double)acc[c] + (double)comp[c])
                         : (double)acc[c];
        out_row[c] = sum * col_scale[c];
      }
    }

    free(acc);
    free(comp);
    free(delta_hi);
    free(delta_lo);
    free(w_tile);
  }

  free(col_scale);
  free(hi_f);
  free(lo_f);
}
