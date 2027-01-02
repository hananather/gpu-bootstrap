/*
 * CPU multi-threaded + multi-ISA SIMD kernels for the stratified Rao-Wu survey bootstrap.
 *
 * Computes t*_b - t = sum_h scale_h * sum_{j=1}^{n_h - 1} ytilde[I_{b,h,j}]
 * in float64 using bit-identical Philox4x32-10 + Lemire draws.
 */

#include "gpu_bootstrap.h"
#include "parallel.h"
#include "philox_cpu.h"

#include <limits.h>
#include <stdlib.h>

static gb_status_t validate_rao_wu_args(const double* ytilde, const int64_t* offset,
                                        const double* scale, int64_t H, int64_t B,
                                        const double* out) {
  if (!ytilde || !offset || !scale || !out || H <= 0 || B <= 0) return GB_ERR_INVALID_ARG;
  if (offset[0] != 0) return GB_ERR_INVALID_ARG;
  for (int64_t h = 0; h < H; ++h) {
    int64_t n_h = offset[h + 1] - offset[h];
    if (n_h < 1 || n_h > INT32_MAX) return GB_ERR_INVALID_ARG;
  }
  return GB_OK;
}

typedef struct {
  const double* ytilde;
  const int64_t* offset;
  const double* scale;
  const uint32_t* thresholds;
  int64_t H;
  int64_t draws;
  int64_t rec;
  int64_t start;
  uint32_t k0;
  uint32_t k1;
  double* out;
  uint32_t* index;
} rao_wu_ctx_t;

static void rao_wu_scalar_worker(int64_t lo, int64_t hi, void* raw) {
  const rao_wu_ctx_t* c = (const rao_wu_ctx_t*)raw;
  for (int64_t b = lo; b < hi; ++b) {
    uint32_t replicate = (uint32_t)((uint64_t)c->start + (uint64_t)b);
    double acc = 0.0;
    for (int64_t h = 0; h < c->H; ++h) {
      int64_t first = c->offset[h];
      uint32_t n_h = (uint32_t)(c->offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1;
      uint32_t threshold = c->thresholds[h];
      const double* y_h = c->ytilde + first;
      uint32_t* kept = (b < c->rec)
                           ? c->index + (size_t)b * (size_t)c->draws + (size_t)(first - h)
                           : NULL;
      double part = 0.0;
      uint32_t full = m >> 2;
      for (uint32_t q = 0; q < full; ++q) {
        uint32_t idx[4];
        scalar_block(q, 4u, replicate, (uint32_t)h, n_h, threshold, c->k0, c->k1, idx);
        part += y_h[idx[0]] + y_h[idx[1]] + y_h[idx[2]] + y_h[idx[3]];
        if (kept) {
          kept[4ULL * q + 0ULL] = idx[0];
          kept[4ULL * q + 1ULL] = idx[1];
          kept[4ULL * q + 2ULL] = idx[2];
          kept[4ULL * q + 3ULL] = idx[3];
        }
      }
      uint32_t rem = m & 3u;
      if (rem > 0u) {
        uint32_t idx[4];
        scalar_block(full, rem, replicate, (uint32_t)h, n_h, threshold, c->k0, c->k1, idx);
        for (uint32_t e = 0; e < rem; ++e) {
          part += y_h[idx[e]];
          if (kept) kept[4ULL * full + e] = idx[e];
        }
      }
      acc += c->scale[h] * part;
    }
    c->out[b] = acc;
  }
}

/* Vectorized gather-add across PHILOX_SIMD_LANES lanes. */
#if defined(__AVX512F__)
static inline void gather_add(double lane[PHILOX_SIMD_LANES], const double* y_h,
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
#elif defined(__AVX2__)
static inline void gather_add(double lane[PHILOX_SIMD_LANES], const double* y_h,
                              uint32_t idx[4][PHILOX_SIMD_LANES]) {
  __m256d low = _mm256_loadu_pd(lane);
  __m256d high = _mm256_loadu_pd(lane + 4);
  for (int e = 0; e < 4; ++e) {
    __m128i v0 = _mm_loadu_si128((const __m128i*)idx[e]);
    __m128i v1 = _mm_loadu_si128((const __m128i*)(idx[e] + 4));
    low = _mm256_add_pd(low, _mm256_i32gather_pd(y_h, v0, 8));
    high = _mm256_add_pd(high, _mm256_i32gather_pd(y_h, v1, 8));
  }
  _mm256_storeu_pd(lane, low);
  _mm256_storeu_pd(lane + 4, high);
}
#else
static inline void gather_add(double lane[PHILOX_SIMD_LANES], const double* y_h,
                              uint32_t idx[4][PHILOX_SIMD_LANES]) {
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      lane[l] += y_h[idx[e][l]];
    }
  }
}
#endif

static void rao_wu_simd_worker(int64_t lo, int64_t hi, void* raw) {
  const rao_wu_ctx_t* c = (const rao_wu_ctx_t*)raw;
  for (int64_t b = lo; b < hi; ++b) {
    uint32_t replicate = (uint32_t)((uint64_t)c->start + (uint64_t)b);
    double acc = 0.0;
    for (int64_t h = 0; h < c->H; ++h) {
      int64_t first = c->offset[h];
      uint32_t n_h = (uint32_t)(c->offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1;
      uint32_t threshold = c->thresholds[h];
      const double* y_h = c->ytilde + first;
      uint32_t* kept = (b < c->rec)
                           ? c->index + (size_t)b * (size_t)c->draws + (size_t)(first - h)
                           : NULL;
      double lane[PHILOX_SIMD_LANES] = {0.0};
      uint32_t q = 0;
#if defined(GB_PHILOX_NEON)
      if (!kept) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; 4ULL * ((uint64_t)q + 4ULL) <= m; q += 4u) {
          uint32x4_t hi[4];
          if (__builtin_expect(
                  philox_blocks_lemire_neon_reg(q, replicate, (uint32_t)h, n_h, threshold,
                                                c->k0, c->k1, hi),
                  0)) {
            for (int l = 0; l < 4; ++l) {
              uint32_t tmp[4];
              scalar_block(q + (uint32_t)l, 4, replicate, (uint32_t)h, n_h, threshold, c->k0,
                           c->k1, tmp);
              double sum_l = (y_h[tmp[0]] + y_h[tmp[1]]) + (y_h[tmp[2]] + y_h[tmp[3]]);
              if (l == 0) s0 += sum_l;
              else if (l == 1) s1 += sum_l;
              else if (l == 2) s2 += sum_l;
              else s3 += sum_l;
            }
          } else {
            s0 += (y_h[vgetq_lane_u32(hi[0], 0)] + y_h[vgetq_lane_u32(hi[1], 0)]) +
                  (y_h[vgetq_lane_u32(hi[2], 0)] + y_h[vgetq_lane_u32(hi[3], 0)]);
            s1 += (y_h[vgetq_lane_u32(hi[0], 1)] + y_h[vgetq_lane_u32(hi[1], 1)]) +
                  (y_h[vgetq_lane_u32(hi[2], 1)] + y_h[vgetq_lane_u32(hi[3], 1)]);
            s2 += (y_h[vgetq_lane_u32(hi[0], 2)] + y_h[vgetq_lane_u32(hi[1], 2)]) +
                  (y_h[vgetq_lane_u32(hi[2], 2)] + y_h[vgetq_lane_u32(hi[3], 2)]);
            s3 += (y_h[vgetq_lane_u32(hi[0], 3)] + y_h[vgetq_lane_u32(hi[1], 3)]) +
                  (y_h[vgetq_lane_u32(hi[2], 3)] + y_h[vgetq_lane_u32(hi[3], 3)]);
          }
        }
        lane[0] = s0;
        lane[1] = s1;
        lane[2] = s2;
        lane[3] = s3;
      } else
#endif
      {
        for (; 4ULL * ((uint64_t)q + PHILOX_SIMD_LANES) <= m; q += PHILOX_SIMD_LANES) {
          uint32_t idx[4][PHILOX_SIMD_LANES];
          philox_draw_simd(q, replicate, (uint32_t)h, n_h, threshold, c->k0, c->k1, idx, kept);
          gather_add(lane, y_h, idx);
        }
      }
      double part = 0.0;
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) part += lane[l];
      for (; 4ULL * (uint64_t)q < m; ++q) {
        uint32_t rem = m - 4u * q;
        uint32_t count = rem < 4u ? rem : 4u;
        uint32_t idx[4];
        scalar_block(q, count, replicate, (uint32_t)h, n_h, threshold, c->k0, c->k1, idx);
        for (uint32_t e = 0; e < count; ++e) {
          part += y_h[idx[e]];
          if (kept) kept[4ULL * q + e] = idx[e];
        }
      }
      acc += c->scale[h] * part;
    }
    c->out[b] = acc;
  }
}

static gb_status_t run_rao_wu(const double* ytilde, const int64_t* offset, const double* scale,
                              int64_t H, int64_t B, int64_t start, uint32_t k0, uint32_t k1,
                              int64_t record, int threads, double* out, uint32_t* index,
                              gb_range_fn worker) {
  gb_status_t status = validate_rao_wu_args(ytilde, offset, scale, H, B, out);
  if (status != GB_OK) return status;

  uint32_t thresh_stack[256];
  uint32_t* thresholds = thresh_stack;
  if (H > 256) {
    thresholds = (uint32_t*)malloc((size_t)H * sizeof(uint32_t));
    if (!thresholds) return GB_ERR_ALLOC;
  }
  for (int64_t h = 0; h < H; ++h) {
    uint32_t n_h = (uint32_t)(offset[h + 1] - offset[h]);
    thresholds[h] = (0u - n_h) % n_h; /* (2^32 - n_h) mod n_h */
  }

  int64_t draws = offset[H] - H;
  int64_t rec = (record > 0 && index != NULL && draws > 0) ? (record < B ? record : B) : 0;
  rao_wu_ctx_t ctx = {ytilde, offset, scale, thresholds, H, draws, rec, start, k0, k1, out, index};
  gb_parallel_for(B, threads, worker, &ctx);

  if (thresholds != thresh_stack) free(thresholds);
  return GB_OK;
}

/* Scalar variant: one Philox block at a time, parallel over replicates. */
gb_status_t gb_rao_wu_cpu(const double* GB_RESTRICT ytilde, const int64_t* GB_RESTRICT offset,
                          const double* GB_RESTRICT scale, int64_t H, int64_t B, int64_t start,
                          uint32_t k0, uint32_t k1, int64_t record, int threads,
                          double* GB_RESTRICT out, uint32_t* GB_RESTRICT index) {
  return run_rao_wu(ytilde, offset, scale, H, B, start, k0, k1, record, threads, out, index,
                    rao_wu_scalar_worker);
}

/* SIMD variant: PHILOX_SIMD_LANES blocks per step with per-lane float64 sums. */
gb_status_t gb_rao_wu_cpu_simd(const double* GB_RESTRICT ytilde,
                               const int64_t* GB_RESTRICT offset,
                               const double* GB_RESTRICT scale, int64_t H, int64_t B,
                               int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                               int threads, double* GB_RESTRICT out,
                               uint32_t* GB_RESTRICT index) {
  return run_rao_wu(ytilde, offset, scale, H, B, start, k0, k1, record, threads, out, index,
                    rao_wu_simd_worker);
}
