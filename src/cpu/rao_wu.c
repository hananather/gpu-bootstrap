/*
 * CPU OpenMP + AVX-512 kernels for the stratified Rao-Wu survey bootstrap.
 *
 * Computes t*_b - t = sum_h scale_h * sum_{j=1}^{n_h - 1} ytilde[I_{b,h,j}]
 * in float64 using bit-identical Philox4x32-10 + Lemire draws.
 */

#include "gpu_bootstrap.h"
#include "philox_cpu.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/* Scalar variant: one Philox block at a time, OpenMP parallel over replicates. */
void gb_rao_wu_cpu(const double* y, const int64_t* offset, const double* scale, int64_t H,
                   int64_t B, int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                   int threads, double* out, uint32_t* index) {
  int64_t draws = offset[H] - H;
  if (threads <= 0) threads = gb_threads_available();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
  (void)threads;
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t replicate = (uint32_t)(start + b);
    double acc = 0.0;
    for (int64_t h = 0; h < H; ++h) {
      int64_t first = offset[h];
      uint32_t n_h = (uint32_t)(offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1;
      uint32_t threshold = (0u - n_h) % n_h; /* (2^32 - n_h) mod n_h */
      double part = 0.0;
      for (uint32_t q = 0; 4 * (uint64_t)q < m; ++q) {
        uint32_t words[4] = {q, replicate, (uint32_t)h, 0u};
        philox(words, k0, k1);
        for (uint32_t e = 0; e < 4 && 4 * q + e < m; ++e) {
          uint32_t i = lemire_draw(words[e], q, e, replicate, (uint32_t)h, n_h, threshold, k0, k1);
          part += y[first + i];
          if (b < record && index != NULL) index[b * draws + first - h + 4 * q + e] = i;
        }
      }
      acc += scale[h] * part;
    }
    out[b] = acc;
  }
}

/* Vectorized gather-add across 16 SIMD lanes (AVX-512 intrinsics where available). */
#if defined(__AVX512F__)
static void gather_add(double lane[PHILOX_SIMD_LANES], const double* y_h,
                       uint32_t idx[4][PHILOX_SIMD_LANES]) {
  __m512d low = _mm512_loadu_pd(lane);
  __m512d high = _mm512_loadu_pd(lane + 8);
  for (int e = 0; e < 4; ++e) {
    __m512i v = _mm512_loadu_si512(idx[e]);
    low = _mm512_add_pd(low, _mm512_i32gather_pd(_mm512_castsi512_si256(v), y_h, 8));
    high = _mm512_add_pd(high, _mm512_i32gather_pd(_mm512_extracti64x4_epi64(v, 1), y_h, 8));
  }
  _mm512_storeu_pd(lane, low);
  _mm512_storeu_pd(lane + 8, high);
}
#else
static void gather_add(double lane[PHILOX_SIMD_LANES], const double* y_h,
                       uint32_t idx[4][PHILOX_SIMD_LANES]) {
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      lane[l] += y_h[idx[e][l]];
    }
  }
}
#endif

/* SIMD variant: 16 Philox blocks (64 draws) per step with per-lane float64 sums. */
void gb_rao_wu_cpu_simd(const double* y, const int64_t* offset, const double* scale, int64_t H,
                        int64_t B, int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                        int threads, double* out, uint32_t* index) {
  int64_t draws = offset[H] - H;
  if (threads <= 0) threads = gb_threads_available();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#else
  (void)threads;
#endif
  for (int64_t b = 0; b < B; ++b) {
    uint32_t replicate = (uint32_t)(start + b);
    double acc = 0.0;
    for (int64_t h = 0; h < H; ++h) {
      int64_t first = offset[h];
      uint32_t n_h = (uint32_t)(offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1;
      uint32_t threshold = (0u - n_h) % n_h;
      const double* y_h = y + first;
      uint32_t* kept = (b < record && index != NULL) ? index + b * draws + first - h : NULL;
      double lane[PHILOX_SIMD_LANES] = {0.0};
      uint32_t q = 0;
      for (; 4 * ((uint64_t)q + PHILOX_SIMD_LANES) <= m; q += PHILOX_SIMD_LANES) {
        uint32_t idx[4][PHILOX_SIMD_LANES];
        if (philox_blocks_lemire(q, replicate, (uint32_t)h, n_h, threshold, k0, k1, idx)) {
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            scalar_block(q + (uint32_t)l, 4, replicate, (uint32_t)h, n_h, threshold, k0, k1,
                         &idx[0][l], PHILOX_SIMD_LANES);
          }
        }
        gather_add(lane, y_h, idx);
        if (kept) {
          for (int e = 0; e < 4; ++e) {
            for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
              kept[4 * (q + (uint32_t)l) + (uint32_t)e] = idx[e][l];
            }
          }
        }
      }
      double part = 0.0;
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) part += lane[l];
      for (; 4 * (uint64_t)q < m; ++q) {
        uint32_t count = m - 4 * q < 4 ? m - 4 * q : 4;
        uint32_t idx[4];
        scalar_block(q, count, replicate, (uint32_t)h, n_h, threshold, k0, k1, idx, 1);
        for (uint32_t e = 0; e < count; ++e) {
          part += y_h[idx[e]];
          if (kept) kept[4 * q + e] = idx[e];
        }
      }
      acc += scale[h] * part;
    }
    out[b] = acc;
  }
}
