/*
 * CPU OpenMP + AVX-512 kernels for the i.i.d. bootstrap moments (means & correlation pairs).
 *
 * Processes R datasets of n float32 units with C = 1 or 2 columns across B replicates,
 * accumulating K = 1 or 5 float64 sums using bit-identical Philox4x32-10 + Lemire draws.
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#ifdef _OPENMP
#include <omp.h>
#endif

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
  for (; 4 * (uint64_t)q < n; ++q) {
    uint32_t count = n - 4 * q < 4 ? n - 4 * q : 4;
    uint32_t idx[4];
    scalar_block(q, count, replicate, r, n, threshold, k0, k1, idx, 1);
    for (uint32_t e = 0; e < count; ++e) {
      add_unit(s, f, C, idx[e]);
      if (kept) kept[4 * q + e] = idx[e];
    }
  }
}

/* Scalar variant: OpenMP parallel over all R * B replicates. */
void gb_iid_moments_cpu(const float* F, int64_t R, int64_t n, int64_t C, int64_t B, int64_t start,
                        uint32_t k0, uint32_t k1, int64_t record, int threads, double* out,
                        uint32_t* index) {
  int64_t K = C == 2 ? 5 : 1;
  uint32_t threshold = (0u - (uint32_t)n) % (uint32_t)n;
  if (threads <= 0) threads = gb_threads_available();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
  (void)threads;
#endif
  for (int64_t k = 0; k < R * B; ++k) {
    int64_t r = k / B;
    int64_t b = k % B;
    double s[5] = {0.0};
    uint32_t* kept = (b < record && index != NULL) ? index + (r * record + b) * n : NULL;
    scalar_from(0, (uint32_t)n, (uint32_t)(start + b), (uint32_t)r, threshold, k0, k1,
                F + r * n * C, C, s, kept);
    for (int64_t c = 0; c < K; ++c) out[k * K + c] = s[c];
  }
}

#if defined(__AVX512F__)
static inline __m512d half_pd(__m512 v, int h) {
  __m256 part = h ? _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
                  : _mm512_castps512_ps256(v);
  return _mm512_cvtps_pd(part);
}

static void gather_moments(double lane[5][PHILOX_SIMD_LANES], const float* f, int64_t C,
                           uint32_t idx[4][PHILOX_SIMD_LANES]) {
  int K = C == 2 ? 5 : 1;
  __m512d a[5][2];
  for (int c = 0; c < K; ++c) {
    a[c][0] = _mm512_loadu_pd(lane[c]);
    a[c][1] = _mm512_loadu_pd(lane[c] + 8);
  }
  for (int e = 0; e < 4; ++e) {
    __m512i v = _mm512_loadu_si512(idx[e]);
    if (C == 2) v = _mm512_add_epi32(v, v);
    __m512 x = _mm512_i32gather_ps(v, f, 4);
    __m512 y = C == 2 ? _mm512_i32gather_ps(v, f + 1, 4) : x;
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
#else
static void gather_moments(double lane[5][PHILOX_SIMD_LANES], const float* f, int64_t C,
                           uint32_t idx[4][PHILOX_SIMD_LANES]) {
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      double x = f[C * (int64_t)idx[e][l]];
      lane[0][l] += x;
      if (C == 2) {
        double y = f[2 * (int64_t)idx[e][l] + 1];
        lane[1][l] += y;
        lane[2][l] += x * x;
        lane[3][l] += y * y;
        lane[4][l] += x * y;
      }
    }
  }
}
#endif

/* SIMD variant: 16 Philox blocks (64 draws) per step with K float64 sums per lane. */
void gb_iid_moments_cpu_simd(const float* F, int64_t R, int64_t n, int64_t C, int64_t B,
                             int64_t start, uint32_t k0, uint32_t k1, int64_t record, int threads,
                             double* out, uint32_t* index) {
  int64_t K = C == 2 ? 5 : 1;
  uint32_t m = (uint32_t)n;
  uint32_t threshold = (0u - m) % m;
  if (threads <= 0) threads = gb_threads_available();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
  (void)threads;
#endif
  for (int64_t k = 0; k < R * B; ++k) {
    int64_t r = k / B;
    int64_t b = k % B;
    uint32_t replicate = (uint32_t)(start + b);
    const float* f = F + r * n * C;
    uint32_t* kept = (b < record && index != NULL) ? index + (r * record + b) * n : NULL;
    double lane[5][PHILOX_SIMD_LANES] = {{0.0}};
    double s[5] = {0.0};
    uint32_t q = 0;
    for (; 4 * ((uint64_t)q + PHILOX_SIMD_LANES) <= m; q += PHILOX_SIMD_LANES) {
      uint32_t idx[4][PHILOX_SIMD_LANES];
      if (philox_blocks_lemire(q, replicate, (uint32_t)r, m, threshold, k0, k1, idx)) {
        for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
          scalar_block(q + (uint32_t)l, 4, replicate, (uint32_t)r, m, threshold, k0, k1,
                       &idx[0][l], PHILOX_SIMD_LANES);
        }
      }
      gather_moments(lane, f, C, idx);
      if (kept) {
        for (int e = 0; e < 4; ++e) {
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            kept[4 * (q + (uint32_t)l) + (uint32_t)e] = idx[e][l];
          }
        }
      }
    }
    for (int64_t c = 0; c < K; ++c) {
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) s[c] += lane[c][l];
    }
    scalar_from(q, m, replicate, (uint32_t)r, threshold, k0, k1, f, C, s, kept);
    for (int64_t c = 0; c < K; ++c) out[k * K + c] = s[c];
  }
}
