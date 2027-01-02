/*
 * CPU multi-threaded + multi-ISA SIMD kernels for i.i.d. bootstrap moments.
 *
 * Processes R datasets of n float32 units with C = 1 or 2 columns across B replicates,
 * accumulating K = 1 or 5 float64 sums using bit-identical Philox4x32-10 + Lemire draws.
 */

#include "gpu_bootstrap.h"
#include "parallel.h"
#include "philox_cpu.h"

#include <limits.h>

static gb_status_t validate_iid_args(const float* F, int64_t R, int64_t n, int64_t C, int64_t B,
                                     const double* out) {
  if (!F || !out || R <= 0 || B <= 0 || n < 1 || n > INT32_MAX || (C != 1 && C != 2)) {
    return GB_ERR_INVALID_ARG;
  }
  return GB_OK;
}

static inline void add_unit(double* s, const float* f, int64_t C, uint32_t i) {
  double x = f[C * (int64_t)i];
  s[0] += x;
  if (C == 2) {
    double y = f[2 * (int64_t)i + 1];
    s[1] += y;
    s[2] += x * x;
    s[3] += y * y;
    s[4] += x * y;
  }
}

static void scalar_from(uint32_t q, uint32_t n, uint32_t replicate, uint32_t r,
                        uint32_t threshold, uint32_t k0, uint32_t k1, const float* f, int64_t C,
                        double* s, uint32_t* kept) {
  for (; 4ULL * (uint64_t)q < n; ++q) {
    uint32_t rem = n - 4u * q;
    uint32_t count = rem < 4u ? rem : 4u;
    uint32_t idx[4];
    scalar_block(q, count, replicate, r, n, threshold, k0, k1, idx);
    for (uint32_t e = 0; e < count; ++e) {
      add_unit(s, f, C, idx[e]);
      if (kept) kept[4ULL * q + e] = idx[e];
    }
  }
}

typedef struct {
  const float* F;
  int64_t n;
  int64_t C;
  int64_t B;
  int64_t K;
  int64_t rec;
  int64_t start;
  uint32_t threshold;
  uint32_t k0;
  uint32_t k1;
  double* out;
  uint32_t* index;
} iid_ctx_t;

static void iid_scalar_worker(int64_t lo, int64_t hi, void* raw) {
  const iid_ctx_t* ctx = (const iid_ctx_t*)raw;
  uint32_t m = (uint32_t)ctx->n;
  for (int64_t k = lo; k < hi; ++k) {
    int64_t r = k / ctx->B;
    int64_t b = k % ctx->B;
    uint32_t replicate = (uint32_t)((uint64_t)ctx->start + (uint64_t)b);
    double s[5] = {0.0};
    uint32_t* kept =
        (b < ctx->rec) ? ctx->index + ((size_t)r * (size_t)ctx->rec + (size_t)b) * (size_t)ctx->n
                       : NULL;
    scalar_from(0, m, replicate, (uint32_t)r, ctx->threshold, ctx->k0, ctx->k1,
                ctx->F + (size_t)r * (size_t)ctx->n * (size_t)ctx->C, ctx->C, s, kept);
    for (int64_t c = 0; c < ctx->K; ++c) ctx->out[(size_t)k * (size_t)ctx->K + (size_t)c] = s[c];
  }
}

#if defined(__AVX512F__)
static inline __m512d half_pd(__m512 v, int h) {
  __m256 part = h ? _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
                  : _mm512_castps512_ps256(v);
  return _mm512_cvtps_pd(part);
}

static inline void gather_moments(double lane[5][PHILOX_SIMD_LANES], const float* f, int64_t C,
                                  uint32_t idx[4][PHILOX_SIMD_LANES]) {
  int K = (C == 2) ? 5 : 1;
  __m512d a[5][2];
  for (int c = 0; c < K; ++c) {
    a[c][0] = _mm512_loadu_pd(lane[c]);
    a[c][1] = _mm512_loadu_pd(lane[c] + 8);
  }
  for (int e = 0; e < 4; ++e) {
    __m512i v = _mm512_loadu_si512(idx[e]);
    /* Use hardware scale 8 for C == 2 so indices stay in [0, INT32_MAX] without doubling. */
    __m512 x = (C == 2) ? _mm512_i32gather_ps(v, f, 8) : _mm512_i32gather_ps(v, f, 4);
    __m512 y = (C == 2) ? _mm512_i32gather_ps(v, f + 1, 8) : x;
    for (int h = 0; h < 2; ++h) {
      __m512d xd = half_pd(x, h);
      a[0][h] = _mm512_add_pd(a[0][h], xd);
      if (C == 2) {
        __m512d yd = half_pd(y, h);
        a[1][h] = _mm512_add_pd(a[1][h], yd);
        a[2][h] = _mm512_fmadd_pd(xd, xd, a[2][h]);
        a[3][h] = _mm512_fmadd_pd(yd, yd, a[3][h]);
        a[4][h] = _mm512_fmadd_pd(xd, yd, a[4][h]);
      }
    }
  }
  for (int c = 0; c < K; ++c) {
    _mm512_storeu_pd(lane[c], a[c][0]);
    _mm512_storeu_pd(lane[c] + 8, a[c][1]);
  }
}
#elif defined(__AVX2__)
static inline void gather_moments(double lane[5][PHILOX_SIMD_LANES], const float* f, int64_t C,
                                  uint32_t idx[4][PHILOX_SIMD_LANES]) {
  int K = (C == 2) ? 5 : 1;
  __m256d a[5][2];
  for (int c = 0; c < K; ++c) {
    a[c][0] = _mm256_loadu_pd(lane[c]);
    a[c][1] = _mm256_loadu_pd(lane[c] + 4);
  }
  for (int e = 0; e < 4; ++e) {
    __m256i v = _mm256_loadu_si256((const __m256i*)idx[e]);
    __m256 x = (C == 2) ? _mm256_i32gather_ps(f, v, 8) : _mm256_i32gather_ps(f, v, 4);
    __m256 y = (C == 2) ? _mm256_i32gather_ps(f + 1, v, 8) : x;
    __m128 x_parts[2] = {_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)};
    __m128 y_parts[2] = {_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)};
    for (int h = 0; h < 2; ++h) {
      __m256d xd = _mm256_cvtps_pd(x_parts[h]);
      a[0][h] = _mm256_add_pd(a[0][h], xd);
      if (C == 2) {
        __m256d yd = _mm256_cvtps_pd(y_parts[h]);
        a[1][h] = _mm256_add_pd(a[1][h], yd);
#if defined(__FMA__)
        a[2][h] = _mm256_fmadd_pd(xd, xd, a[2][h]);
        a[3][h] = _mm256_fmadd_pd(yd, yd, a[3][h]);
        a[4][h] = _mm256_fmadd_pd(xd, yd, a[4][h]);
#else
        a[2][h] = _mm256_add_pd(a[2][h], _mm256_mul_pd(xd, xd));
        a[3][h] = _mm256_add_pd(a[3][h], _mm256_mul_pd(yd, yd));
        a[4][h] = _mm256_add_pd(a[4][h], _mm256_mul_pd(xd, yd));
#endif
      }
    }
  }
  for (int c = 0; c < K; ++c) {
    _mm256_storeu_pd(lane[c], a[c][0]);
    _mm256_storeu_pd(lane[c] + 4, a[c][1]);
  }
}
#else
static inline void gather_moments(double lane[5][PHILOX_SIMD_LANES], const float* f, int64_t C,
                                  uint32_t idx[4][PHILOX_SIMD_LANES]) {
  if (C == 2) {
    for (int e = 0; e < 4; ++e) {
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
        int64_t pos = 2 * (int64_t)idx[e][l];
        double x = (double)f[pos];
        double y = (double)f[pos + 1];
        lane[0][l] += x;
        lane[1][l] += y;
        lane[2][l] += x * x;
        lane[3][l] += y * y;
        lane[4][l] += x * y;
      }
    }
  } else {
    for (int e = 0; e < 4; ++e) {
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
        lane[0][l] += (double)f[idx[e][l]];
      }
    }
  }
}
#endif

static void iid_simd_worker(int64_t lo, int64_t hi, void* raw) {
  const iid_ctx_t* ctx = (const iid_ctx_t*)raw;
  uint32_t m = (uint32_t)ctx->n;
  for (int64_t k = lo; k < hi; ++k) {
    int64_t r = k / ctx->B;
    int64_t b = k % ctx->B;
    uint32_t replicate = (uint32_t)((uint64_t)ctx->start + (uint64_t)b);
    const float* f = ctx->F + (size_t)r * (size_t)ctx->n * (size_t)ctx->C;
    uint32_t* kept =
        (b < ctx->rec) ? ctx->index + ((size_t)r * (size_t)ctx->rec + (size_t)b) * (size_t)ctx->n
                       : NULL;
    double lane[5][PHILOX_SIMD_LANES] = {{0.0}};
    double s[5] = {0.0};
    uint32_t q = 0;
#if defined(GB_PHILOX_NEON)
    if (!kept) {
      if (ctx->C == 1) {
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        for (; 4ULL * ((uint64_t)q + 4ULL) <= m; q += 4u) {
          uint32x4_t hi[4];
          if (__builtin_expect(
                  philox_blocks_lemire_neon_reg(q, replicate, (uint32_t)r, m, ctx->threshold,
                                                ctx->k0, ctx->k1, hi),
                  0)) {
            for (int l = 0; l < 4; ++l) {
              uint32_t tmp[4];
              scalar_block(q + (uint32_t)l, 4, replicate, (uint32_t)r, m, ctx->threshold, ctx->k0,
                           ctx->k1, tmp);
              double sum_l = ((double)f[tmp[0]] + (double)f[tmp[1]]) +
                             ((double)f[tmp[2]] + (double)f[tmp[3]]);
              if (l == 0) a0 += sum_l;
              else if (l == 1) a1 += sum_l;
              else if (l == 2) a2 += sum_l;
              else a3 += sum_l;
            }
          } else {
            a0 += ((double)f[vgetq_lane_u32(hi[0], 0)] + (double)f[vgetq_lane_u32(hi[1], 0)]) +
                  ((double)f[vgetq_lane_u32(hi[2], 0)] + (double)f[vgetq_lane_u32(hi[3], 0)]);
            a1 += ((double)f[vgetq_lane_u32(hi[0], 1)] + (double)f[vgetq_lane_u32(hi[1], 1)]) +
                  ((double)f[vgetq_lane_u32(hi[2], 1)] + (double)f[vgetq_lane_u32(hi[3], 1)]);
            a2 += ((double)f[vgetq_lane_u32(hi[0], 2)] + (double)f[vgetq_lane_u32(hi[1], 2)]) +
                  ((double)f[vgetq_lane_u32(hi[2], 2)] + (double)f[vgetq_lane_u32(hi[3], 2)]);
            a3 += ((double)f[vgetq_lane_u32(hi[0], 3)] + (double)f[vgetq_lane_u32(hi[1], 3)]) +
                  ((double)f[vgetq_lane_u32(hi[2], 3)] + (double)f[vgetq_lane_u32(hi[3], 3)]);
          }
        }
        lane[0][0] = a0;
        lane[0][1] = a1;
        lane[0][2] = a2;
        lane[0][3] = a3;
      } else {
        float64x2_t sxy0 = vdupq_n_f64(0.0), sxy1 = vdupq_n_f64(0.0);
        float64x2_t sxy2 = vdupq_n_f64(0.0), sxy3 = vdupq_n_f64(0.0);
        float64x2_t sq0 = vdupq_n_f64(0.0), sq1 = vdupq_n_f64(0.0);
        float64x2_t sq2 = vdupq_n_f64(0.0), sq3 = vdupq_n_f64(0.0);
        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
        for (; 4ULL * ((uint64_t)q + 4ULL) <= m; q += 4u) {
          uint32x4_t hi[4];
          if (__builtin_expect(
                  philox_blocks_lemire_neon_reg(q, replicate, (uint32_t)r, m, ctx->threshold,
                                                ctx->k0, ctx->k1, hi),
                  0)) {
            for (int l = 0; l < 4; ++l) {
              uint32_t tmp[4];
              scalar_block(q + (uint32_t)l, 4, replicate, (uint32_t)r, m, ctx->threshold, ctx->k0,
                           ctx->k1, tmp);
              for (int e = 0; e < 4; ++e) {
                float64x2_t v = vcvt_f64_f32(vld1_f32(f + 2 * (int64_t)tmp[e]));
                double prod = vgetq_lane_f64(v, 0) * vgetq_lane_f64(v, 1);
                if (l == 0) { sxy0 = vaddq_f64(sxy0, v); sq0 = vfmaq_f64(sq0, v, v); c0 += prod; }
                else if (l == 1) { sxy1 = vaddq_f64(sxy1, v); sq1 = vfmaq_f64(sq1, v, v); c1 += prod; }
                else if (l == 2) { sxy2 = vaddq_f64(sxy2, v); sq2 = vfmaq_f64(sq2, v, v); c2 += prod; }
                else { sxy3 = vaddq_f64(sxy3, v); sq3 = vfmaq_f64(sq3, v, v); c3 += prod; }
              }
            }
          } else {
            for (int e = 0; e < 4; ++e) {
              float64x2_t v0 = vcvt_f64_f32(vld1_f32(f + 2 * (int64_t)vgetq_lane_u32(hi[e], 0)));
              float64x2_t v1 = vcvt_f64_f32(vld1_f32(f + 2 * (int64_t)vgetq_lane_u32(hi[e], 1)));
              float64x2_t v2 = vcvt_f64_f32(vld1_f32(f + 2 * (int64_t)vgetq_lane_u32(hi[e], 2)));
              float64x2_t v3 = vcvt_f64_f32(vld1_f32(f + 2 * (int64_t)vgetq_lane_u32(hi[e], 3)));
              sxy0 = vaddq_f64(sxy0, v0); sq0 = vfmaq_f64(sq0, v0, v0);
              c0 += vgetq_lane_f64(v0, 0) * vgetq_lane_f64(v0, 1);
              sxy1 = vaddq_f64(sxy1, v1); sq1 = vfmaq_f64(sq1, v1, v1);
              c1 += vgetq_lane_f64(v1, 0) * vgetq_lane_f64(v1, 1);
              sxy2 = vaddq_f64(sxy2, v2); sq2 = vfmaq_f64(sq2, v2, v2);
              c2 += vgetq_lane_f64(v2, 0) * vgetq_lane_f64(v2, 1);
              sxy3 = vaddq_f64(sxy3, v3); sq3 = vfmaq_f64(sq3, v3, v3);
              c3 += vgetq_lane_f64(v3, 0) * vgetq_lane_f64(v3, 1);
            }
          }
        }
        lane[0][0] = vgetq_lane_f64(sxy0, 0); lane[1][0] = vgetq_lane_f64(sxy0, 1);
        lane[0][1] = vgetq_lane_f64(sxy1, 0); lane[1][1] = vgetq_lane_f64(sxy1, 1);
        lane[0][2] = vgetq_lane_f64(sxy2, 0); lane[1][2] = vgetq_lane_f64(sxy2, 1);
        lane[0][3] = vgetq_lane_f64(sxy3, 0); lane[1][3] = vgetq_lane_f64(sxy3, 1);
        lane[2][0] = vgetq_lane_f64(sq0, 0);  lane[3][0] = vgetq_lane_f64(sq0, 1);
        lane[2][1] = vgetq_lane_f64(sq1, 0);  lane[3][1] = vgetq_lane_f64(sq1, 1);
        lane[2][2] = vgetq_lane_f64(sq2, 0);  lane[3][2] = vgetq_lane_f64(sq2, 1);
        lane[2][3] = vgetq_lane_f64(sq3, 0);  lane[3][3] = vgetq_lane_f64(sq3, 1);
        lane[4][0] = c0; lane[4][1] = c1; lane[4][2] = c2; lane[4][3] = c3;
      }
    } else
#endif
    {
      for (; 4ULL * ((uint64_t)q + PHILOX_SIMD_LANES) <= m; q += PHILOX_SIMD_LANES) {
        uint32_t idx[4][PHILOX_SIMD_LANES];
        philox_draw_simd(q, replicate, (uint32_t)r, m, ctx->threshold, ctx->k0, ctx->k1, idx, kept);
        gather_moments(lane, f, ctx->C, idx);
      }
    }
    for (int64_t c = 0; c < ctx->K; ++c) {
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) s[c] += lane[c][l];
    }
    scalar_from(q, m, replicate, (uint32_t)r, ctx->threshold, ctx->k0, ctx->k1, f, ctx->C, s,
                kept);
    for (int64_t c = 0; c < ctx->K; ++c) ctx->out[(size_t)k * (size_t)ctx->K + (size_t)c] = s[c];
  }
}

/* Scalar variant: parallel over all R * B replicates. */
gb_status_t gb_iid_moments_cpu(const float* GB_RESTRICT F, int64_t R, int64_t n, int64_t C,
                               int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                               int64_t record, int threads, double* GB_RESTRICT out,
                               uint32_t* GB_RESTRICT index) {
  gb_status_t status = validate_iid_args(F, R, n, C, B, out);
  if (status != GB_OK) return status;

  int64_t K = (C == 2) ? 5 : 1;
  uint32_t m = (uint32_t)n;
  uint32_t threshold = (0u - m) % m;
  int64_t rec = (record > 0 && index != NULL) ? (record < B ? record : B) : 0;
  iid_ctx_t ctx = {F, n, C, B, K, rec, start, threshold, k0, k1, out, index};
  gb_parallel_for(R * B, threads, iid_scalar_worker, &ctx);
  return GB_OK;
}

/* SIMD variant: PHILOX_SIMD_LANES blocks per step with K float64 sums per lane. */
gb_status_t gb_iid_moments_cpu_simd(const float* GB_RESTRICT F, int64_t R, int64_t n, int64_t C,
                                    int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                                    int64_t record, int threads, double* GB_RESTRICT out,
                                    uint32_t* GB_RESTRICT index) {
  gb_status_t status = validate_iid_args(F, R, n, C, B, out);
  if (status != GB_OK) return status;

  int64_t K = (C == 2) ? 5 : 1;
  uint32_t m = (uint32_t)n;
  uint32_t threshold = (0u - m) % m;
  int64_t rec = (record > 0 && index != NULL) ? (record < B ? record : B) : 0;
  iid_ctx_t ctx = {F, n, C, B, K, rec, start, threshold, k0, k1, out, index};
  gb_parallel_for(R * B, threads, iid_simd_worker, &ctx);
  return GB_OK;
}
