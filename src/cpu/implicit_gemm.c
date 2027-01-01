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
                                  gb_weight_scheme_t scheme, int bits, int rounds,
                                  int32_t* w_out) {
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

  /* 16-bit Poisson(1): 8 weights per Philox block. */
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

/* Round non-negative finite s to nearest integer, ties to even (rounding-mode independent). */
static inline double round_even_pos(double s) {
  double fl = floor(s);
  double rem = s - fl;
  if (rem > 0.5) return fl + 1.0;
  if (rem < 0.5) return fl;
  return (fmod(fl, 2.0) == 0.0) ? fl : (fl + 1.0);
}

/* Exact IEEE-754 double -> binary16 -> double round-to-nearest-even (portable C11). */
static double round_to_fp16(double x) {
  if (x == 0.0 || !isfinite(x)) return x;
  double ax = fabs(x);
  if (ax >= 65520.0) return copysign(INFINITY, x);
  int exp = 0;
  double frac = frexp(ax, &exp); /* ax = frac * 2^exp, frac in [0.5, 1.0) */
  if (exp + 14 >= 1) {
    double r = round_even_pos(ldexp(frac, 11));
    double val = ldexp(r, exp - 11);
    return copysign(val > 65504.0 ? INFINITY : val, x);
  }
  double r = round_even_pos(ldexp(ax, 24));
  return copysign(ldexp(r, -24), x);
}

static gb_status_t resolve_gemm_opts(const gb_gemm_opts_t* in_opts, gb_gemm_opts_t* out_opts) {
  gb_gemm_opts_t o = in_opts ? *in_opts : gb_gemm_opts_default();
  if (o.scheme != GB_WEIGHT_POISSON && o.scheme != GB_WEIGHT_RADEMACHER) return GB_ERR_INVALID_ARG;
  if (o.accum != GB_ACCUM_FP64 && o.accum != GB_ACCUM_FP32 && o.accum != GB_ACCUM_COMPENSATED) {
    return GB_ERR_INVALID_ARG;
  }
  if (o.scheme == GB_WEIGHT_POISSON && o.bits != 16 && o.bits != 32) return GB_ERR_INVALID_ARG;
  if (o.rounds < 1 || o.row0 < 0) return GB_ERR_INVALID_ARG;
  if (o.block_n <= 0) o.block_n = 64;
  if (o.threads <= 0) o.threads = gb_threads_available();
  *out_opts = o;
  return GB_OK;
}

gb_status_t gb_weights_cpu(int64_t n, int64_t B, uint64_t seed, const gb_gemm_opts_t* opts,
                           int32_t* GB_RESTRICT out) {
  if (n <= 0 || B <= 0 || !out) return GB_ERR_INVALID_ARG;
  gb_gemm_opts_t o;
  gb_status_t st = resolve_gemm_opts(opts, &o);
  if (st != GB_OK) return st;

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(o.threads)
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t row = (uint32_t)((uint64_t)o.row0 + (uint64_t)b);
    generate_weight_slice(0, n, row, k0, k1, o.scheme, o.bits, o.rounds,
                          out + (size_t)b * (size_t)n);
  }
  return GB_OK;
}

/* Exact fp64 streaming path (zero heap allocation). */
static void implicit_gemm_fp64_stream(const double* GB_RESTRICT phi, int64_t n, int64_t k,
                                      int64_t B, uint32_t k0, uint32_t k1,
                                      const gb_gemm_opts_t* o, double* GB_RESTRICT out) {
  int64_t step = o->block_n < 128 ? o->block_n : 128;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(o->threads)
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t row = (uint32_t)((uint64_t)o->row0 + (uint64_t)b);
    double* out_row = out + (size_t)b * (size_t)k;
    for (int64_t c = 0; c < k; ++c) out_row[c] = 0.0;

    int32_t w_tile[128];
    for (int64_t n0 = 0; n0 < n; n0 += step) {
      int64_t n1 = (n0 + step) < n ? (n0 + step) : n;
      generate_weight_slice(n0, n1, row, k0, k1, o->scheme, o->bits, o->rounds, w_tile);
      for (int64_t j = n0; j < n1; ++j) {
        double w = (double)w_tile[j - n0];
        if (w == 0.0) continue;
        const double* p_row = phi + (size_t)j * (size_t)k;
        for (int64_t c = 0; c < k; ++c) out_row[c] += w * p_row[c];
      }
    }
  }
}

/* Prepare column scales and float32/fp16-split representation of Phi. */
static gb_status_t prepare_phi_scaled(const double* phi, int64_t n, int64_t k,
                                      int simulate_fp16_split, double** col_scale_out,
                                      float** hi_out, float** lo_out) {
  if ((size_t)n > SIZE_MAX / (size_t)k) return GB_ERR_ALLOC;
  size_t nk = (size_t)n * (size_t)k;
  if (nk > SIZE_MAX / sizeof(float)) return GB_ERR_ALLOC;

  double* col_scale = (double*)malloc((size_t)k * sizeof(double));
  float* hi_f = (float*)malloc(nk * sizeof(float));
  float* lo_f = simulate_fp16_split ? (float*)malloc(nk * sizeof(float)) : NULL;
  if (!col_scale || !hi_f || (simulate_fp16_split && !lo_f)) {
    free(col_scale);
    free(hi_f);
    free(lo_f);
    return GB_ERR_ALLOC;
  }

  for (int64_t c = 0; c < k; ++c) {
    if (simulate_fp16_split) {
      double m = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        double v = fabs(phi[(size_t)j * (size_t)k + (size_t)c]);
        if (isfinite(v) && v > m) m = v;
      }
      col_scale[c] = m > 0.0 ? m : 1.0;
    } else {
      col_scale[c] = 1.0;
    }
  }

  for (int64_t j = 0; j < n; ++j) {
    for (int64_t c = 0; c < k; ++c) {
      size_t idx = (size_t)j * (size_t)k + (size_t)c;
      double v = phi[idx] / col_scale[c];
      if (simulate_fp16_split) {
        double h = round_to_fp16(v);
        double l = round_to_fp16(v - h);
        hi_f[idx] = (float)h;
        lo_f[idx] = (float)l;
      } else {
        hi_f[idx] = (float)v;
      }
    }
  }

  *col_scale_out = col_scale;
  *hi_out = hi_f;
  *lo_out = lo_f;
  return GB_OK;
}

/* Tiled OpenMP path with once-per-thread scratch buffers (fp64, fp32, or Neumaier). */
static gb_status_t implicit_gemm_tiled(const double* col_scale, const float* hi_f,
                                       const float* lo_f, int64_t n, int64_t k, int64_t B,
                                       uint32_t k0, uint32_t k1, const gb_gemm_opts_t* o,
                                       double* GB_RESTRICT out) {
  int64_t eff_bn = (int64_t)o->block_n < n ? (int64_t)o->block_n : n;
  int alloc_failed = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(o->threads)
#endif
  {
    int use_fp64 = (o->accum == GB_ACCUM_FP64);
    int use_comp = (o->accum == GB_ACCUM_COMPENSATED);
    double* acc64 = use_fp64 ? (double*)malloc((size_t)k * sizeof(double)) : NULL;
    float* acc32 = !use_fp64 ? (float*)malloc((size_t)k * sizeof(float)) : NULL;
    float* comp32 = use_comp ? (float*)malloc((size_t)k * sizeof(float)) : NULL;
    float* delta_hi = !use_fp64 ? (float*)malloc((size_t)k * sizeof(float)) : NULL;
    float* delta_lo = (!use_fp64 && lo_f) ? (float*)malloc((size_t)k * sizeof(float)) : NULL;
    int32_t* w_tile = (int32_t*)malloc((size_t)eff_bn * sizeof(int32_t));

    int ok = (w_tile != NULL) &&
             (use_fp64 ? (acc64 != NULL)
                       : (acc32 != NULL && delta_hi != NULL && (!use_comp || comp32 != NULL) &&
                          (!lo_f || delta_lo != NULL)));
    if (!ok) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
      alloc_failed = 1;
    }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t b = 0; b < B; ++b) {
      if (!ok) continue;
      uint32_t row = (uint32_t)((uint64_t)o->row0 + (uint64_t)b);
      double* out_row = out + (size_t)b * (size_t)k;

      if (use_fp64) {
        for (int64_t c = 0; c < k; ++c) acc64[c] = 0.0;
        for (int64_t n0 = 0; n0 < n; n0 += eff_bn) {
          int64_t n1 = (n0 + eff_bn) < n ? (n0 + eff_bn) : n;
          generate_weight_slice(n0, n1, row, k0, k1, o->scheme, o->bits, o->rounds, w_tile);
          for (int64_t j = n0; j < n1; ++j) {
            double w = (double)w_tile[j - n0];
            if (w == 0.0) continue;
            const float* ph = hi_f + (size_t)j * (size_t)k;
            const float* pl = lo_f ? (lo_f + (size_t)j * (size_t)k) : NULL;
            for (int64_t c = 0; c < k; ++c) {
              double val = (double)ph[c] + (pl ? (double)pl[c] : 0.0);
              acc64[c] += w * val;
            }
          }
        }
        for (int64_t c = 0; c < k; ++c) out_row[c] = acc64[c] * col_scale[c];
        continue;
      }

      memset(acc32, 0, (size_t)k * sizeof(float));
      if (comp32) memset(comp32, 0, (size_t)k * sizeof(float));

      for (int64_t n0 = 0; n0 < n; n0 += eff_bn) {
        int64_t n1 = (n0 + eff_bn) < n ? (n0 + eff_bn) : n;
        generate_weight_slice(n0, n1, row, k0, k1, o->scheme, o->bits, o->rounds, w_tile);
        memset(delta_hi, 0, (size_t)k * sizeof(float));
        if (delta_lo) memset(delta_lo, 0, (size_t)k * sizeof(float));

        for (int64_t j = n0; j < n1; ++j) {
          float w = (float)w_tile[j - n0];
          if (w == 0.0f) continue;
          const float* ph = hi_f + (size_t)j * (size_t)k;
          for (int64_t c = 0; c < k; ++c) delta_hi[c] += w * ph[c];
          if (delta_lo) {
            const float* pl = lo_f + (size_t)j * (size_t)k;
            for (int64_t c = 0; c < k; ++c) delta_lo[c] += w * pl[c];
          }
        }

        for (int64_t c = 0; c < k; ++c) {
          float delta = delta_lo ? (delta_hi[c] + delta_lo[c]) : delta_hi[c];
          if (use_comp) {
            float a = acc32[c];
            float t = a + delta;
            if (isfinite(t)) {
              if (fabsf(a) >= fabsf(delta)) {
                comp32[c] += (a - t) + delta;
              } else {
                comp32[c] += (delta - t) + a;
              }
            }
            acc32[c] = t;
          } else {
            acc32[c] += delta;
          }
        }
      }

      for (int64_t c = 0; c < k; ++c) {
        double sum = use_comp ? ((double)acc32[c] + (double)comp32[c]) : (double)acc32[c];
        out_row[c] = sum * col_scale[c];
      }
    }

    free(acc64);
    free(acc32);
    free(comp32);
    free(delta_hi);
    free(delta_lo);
    free(w_tile);
  }

  return alloc_failed ? GB_ERR_ALLOC : GB_OK;
}

gb_status_t gb_implicit_gemm_cpu(const double* GB_RESTRICT phi, int64_t n, int64_t k, int64_t B,
                                 uint64_t seed, const gb_gemm_opts_t* opts,
                                 double* GB_RESTRICT out) {
  if (!phi || !out || n <= 0 || k <= 0 || B <= 0) return GB_ERR_INVALID_ARG;
  gb_gemm_opts_t o;
  gb_status_t st = resolve_gemm_opts(opts, &o);
  if (st != GB_OK) return st;

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);

  if (o.accum == GB_ACCUM_FP64 && !o.simulate_fp16_split) {
    implicit_gemm_fp64_stream(phi, n, k, B, k0, k1, &o, out);
    return GB_OK;
  }

  double* col_scale = NULL;
  float* hi_f = NULL;
  float* lo_f = NULL;
  st = prepare_phi_scaled(phi, n, k, o.simulate_fp16_split, &col_scale, &hi_f, &lo_f);
  if (st != GB_OK) return st;

  st = implicit_gemm_tiled(col_scale, hi_f, lo_f, n, k, B, k0, k1, &o, out);
  free(col_scale);
  free(hi_f);
  free(lo_f);
  return st;
}
