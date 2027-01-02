/*
 * Matrix-free weighted sums T = W Phi in native C11 + multi-platform threading + SIMD.
 *
 * Bit-identical CPU twin of the GPU implicit GEMM generator:
 *   - 2D uint32 Philox4x32-r counter (q_offset + q, row0 + b, 0, 0) eliminates 32-bit wrap-around
 *     and enables bit-exact row sharding via `col0` (multiples of 128).
 *   - Poisson(1) weights via 16-bit 3-step binary search or 31-bit CDF inversion.
 *   - Rademacher (+/-1) wild bootstrap weights at 1 bit per weight (128 weights / block).
 *   - Cache-blocked (BB = 32, BN = 64/128) branchless microkernel keeps Phi L1-resident and
 *     generates W on the fly using SIMD Philox (AVX-512 / AVX2 / ARM64 NEON).
 *   - Supports exact fp64, naive fp32, Neumaier-compensated fp32, dynamic-scaled IEEE-754
 *     binary16 (hi + lo) splitting, and shard accumulation (`accumulate_into_out`).
 */

#include "gpu_bootstrap.h"
#include "parallel.h"
#include "philox_cpu.h"

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) && defined(GPU_BOOTSTRAP_HAS_ACCELERATE)
#include <Accelerate/Accelerate.h>
#define GB_USE_ACCELERATE_DGEMM 1
#endif

#define GB_TILE_BB 32
#define GB_TILE_BB_SME 64
/* 64-byte SME vector-aligned strides: 72 doubles = 576 B (9x64, non-pow2), 64 floats = 256 B. */
#define GB_TILE_BB_SME_STRIDE_F64 72
#define GB_TILE_BB_SME_STRIDE_F32 64
#define GB_TILE_BN_POIS 64
#define GB_TILE_BN_RAD 128
#define GB_TILE_BN_SME 256
#define GB_STACK_K_LIMIT 64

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
 * Generate int32 weights for global columns [g_n0, g_n1) of replicate `row` into
 * w_out[0 .. g_n1 - g_n0 - 1], using SIMD Philox across full blocks.
 */
static void generate_weight_slice(int64_t g_n0, int64_t g_n1, uint32_t row, uint32_t k0,
                                  uint32_t k1, gb_weight_scheme_t scheme, int bits, int rounds,
                                  int32_t* w_out) {
  if (scheme == GB_WEIGHT_RADEMACHER) {
    int64_t q0 = g_n0 / 128;
    int64_t q1 = (g_n1 + 127) / 128;
    int64_t q = q0;
    for (; q + PHILOX_SIMD_LANES <= q1; q += PHILOX_SIMD_LANES) {
      uint32_t words[4][PHILOX_SIMD_LANES];
      philox_rounds_lanes((uint32_t)q, row, 0u, 0u, k0, k1, rounds, words);
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
        int64_t base = (q + l) * 128;
        int64_t lo = base > g_n0 ? base : g_n0;
        int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
        for (int64_t j = lo; j < hi; ++j) {
          int64_t loc = j - base;
          uint32_t bit = (words[loc >> 5][l] >> (uint32_t)(loc & 31)) & 1u;
          w_out[j - g_n0] = 2 * (int32_t)bit - 1;
        }
      }
    }
    for (; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 128;
      int64_t lo = base > g_n0 ? base : g_n0;
      int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
      for (int64_t j = lo; j < hi; ++j) {
        int64_t loc = j - base;
        uint32_t bit = (c[loc >> 5] >> (uint32_t)(loc & 31)) & 1u;
        w_out[j - g_n0] = 2 * (int32_t)bit - 1;
      }
    }
    return;
  }

  if (bits == 32) {
    int64_t q0 = g_n0 / 4;
    int64_t q1 = (g_n1 + 3) / 4;
    int64_t q = q0;
    for (; q + PHILOX_SIMD_LANES <= q1; q += PHILOX_SIMD_LANES) {
      uint32_t words[4][PHILOX_SIMD_LANES];
      philox_rounds_lanes((uint32_t)q, row, 0u, 0u, k0, k1, rounds, words);
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
        int64_t base = (q + l) * 4;
        for (int e = 0; e < 4; ++e) {
          int64_t j = base + e;
          if (j >= g_n0 && j < g_n1) w_out[j - g_n0] = poisson31(words[e][l]);
        }
      }
    }
    for (; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 4;
      for (int e = 0; e < 4; ++e) {
        int64_t j = base + e;
        if (j >= g_n0 && j < g_n1) w_out[j - g_n0] = poisson31(c[e]);
      }
    }
    return;
  }

  /* 16-bit Poisson(1): 8 weights per Philox block. */
  int64_t q0 = g_n0 / 8;
  int64_t q1 = (g_n1 + 7) / 8;
  int64_t q = q0;
  for (; q + PHILOX_SIMD_LANES <= q1; q += PHILOX_SIMD_LANES) {
    uint32_t words[4][PHILOX_SIMD_LANES];
    philox_rounds_lanes((uint32_t)q, row, 0u, 0u, k0, k1, rounds, words);
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      int64_t base = (q + l) * 8;
      for (int e = 0; e < 4; ++e) {
        int64_t j0 = base + 2 * e;
        int64_t j1 = j0 + 1;
        if (j0 >= g_n0 && j0 < g_n1) w_out[j0 - g_n0] = poisson16(words[e][l] & 0xFFFFu);
        if (j1 >= g_n0 && j1 < g_n1) w_out[j1 - g_n0] = poisson16((words[e][l] >> 16) & 0xFFFFu);
      }
    }
  }
  for (; q < q1; ++q) {
    uint32_t c[4] = {(uint32_t)q, row, 0u, 0u};
    philox_rounds(c, k0, k1, rounds);
    int64_t base = q * 8;
    for (int e = 0; e < 4; ++e) {
      int64_t j0 = base + 2 * e;
      int64_t j1 = j0 + 1;
      if (j0 >= g_n0 && j0 < g_n1) w_out[j0 - g_n0] = poisson16(c[e] & 0xFFFFu);
      if (j1 >= g_n0 && j1 < g_n1) w_out[j1 - g_n0] = poisson16((c[e] >> 16) & 0xFFFFu);
    }
  }
}

/*
 * Generate a transposed weight tile w_t[j - g_n0][b] for bb <= GB_TILE_BB rows
 * starting at `row0` and global columns [g_n0, g_n1) (g_n1 - g_n0 <= 128).
 * Vectorizes across rows in SIMD lanes so consecutive rows sit contiguous in w_t[j][b..b+L-1].
 */
#if defined(GB_PHILOX_NEON)
static inline float32x4_t neon_poisson31_f32(uint32x4_t r) {
  uint32x4_t u = vshrq_n_u32(r, 1);
  uint32x4_t w = vdupq_n_u32(0u);
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[0])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[1])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[2])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[3])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[4])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[5])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[6])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[7])));
  w = vsubq_u32(w, vcgeq_u32(u, vdupq_n_u32((uint32_t)GB_CDF31[8])));
  return vcvtq_f32_u32(w);
}

static inline uint16x8_t neon_poisson16_u16(uint32x4_t r) {
  uint16x8_t u = vreinterpretq_u16_u32(r);
  uint16x8_t c0 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[0]));
  uint16x8_t c1 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[1]));
  uint16x8_t c2 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[2]));
  uint16x8_t c3 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[3]));
  uint16x8_t c4 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[4]));
  uint16x8_t c5 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[5]));
  uint16x8_t c6 = vcgeq_u16(u, vdupq_n_u16((uint16_t)GB_CDF16[6]));
  uint16x8_t s01 = vaddq_u16(c0, c1);
  uint16x8_t s23 = vaddq_u16(c2, c3);
  uint16x8_t s45 = vaddq_u16(c4, c5);
  uint16x8_t neg = vaddq_u16(vaddq_u16(s01, s23), vaddq_u16(s45, c6));
  return vsubq_u16(vdupq_n_u16(0u), neg);
}

static inline void store_f32x4_as_f64(double* dst, float32x4_t v) {
  vst1q_f64(dst, vcvt_f64_f32(vget_low_f32(v)));
  vst1q_f64(dst + 2, vcvt_high_f64_f32(v));
}
#endif

static void generate_weight_tile_f64(int64_t g_n0, int64_t g_n1, uint32_t row0, int64_t bb,
                                     int64_t w_stride, uint32_t k0, uint32_t k1,
                                     gb_weight_scheme_t scheme, int bits, int rounds,
                                     double* GB_RESTRICT w_t) {
  int64_t b = 0;

  if (scheme == GB_WEIGHT_RADEMACHER) {
    int64_t q0 = g_n0 / 128;
    int64_t q1 = (g_n1 + 127) / 128;
#if defined(GB_PHILOX_NEON)
    static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
    const uint32x4_t lanes = vld1q_u32(k_lanes);
    const uint64x2_t f64_one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    for (; b + 4 <= bb; b += 4) {
      uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
      for (int64_t q = q0; q < q1; ++q) {
        uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
        philox_rounds_neon(c, k0, k1, rounds);
        int64_t base = q * 128;
        if (base >= g_n0 && base + 128 <= g_n1) {
          int64_t jbase = base - g_n0;
          for (int e = 0; e < 4; ++e) {
            /* Direct u64 -> f64 IEEE-754 sign-bit construction (eliminates f32->f64 converts). */
            uint32x4_t inv = vmvnq_u32(c[e]);
            uint64x2_t lo = vmovl_u32(vget_low_u32(inv));
            uint64x2_t hi = vmovl_high_u32(inv);
            double* dst = w_t + (size_t)(jbase + e * 32) * (size_t)w_stride + (size_t)b;
            for (int bit = 0; bit < 32; ++bit) {
              vst1q_f64(dst + 0, vreinterpretq_f64_u64(vorrq_u64(vshlq_n_u64(lo, 63), f64_one_bits)));
              vst1q_f64(dst + 2, vreinterpretq_f64_u64(vorrq_u64(vshlq_n_u64(hi, 63), f64_one_bits)));
              lo = vshrq_n_u64(lo, 1);
              hi = vshrq_n_u64(hi, 1);
              dst += w_stride;
            }
          }
        } else {
          uint32_t words[4][4];
          for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
          int64_t lo = base > g_n0 ? base : g_n0;
          int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
          for (int64_t j = lo; j < hi; ++j) {
            int64_t loc = j - base;
            double* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) {
              uint32_t bit = (words[loc >> 5][l] >> (uint32_t)(loc & 31)) & 1u;
              dst[l] = (double)(2 * (int32_t)bit - 1);
            }
          }
        }
      }
    }
#else
    for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t words[4][PHILOX_SIMD_LANES];
        philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
        int64_t base = q * 128;
        int64_t lo = base > g_n0 ? base : g_n0;
        int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
        for (int64_t j = lo; j < hi; ++j) {
          int64_t loc = j - base;
          double* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            uint32_t bit = (words[loc >> 5][l] >> (uint32_t)(loc & 31)) & 1u;
            dst[l] = (double)(2 * (int32_t)bit - 1);
          }
        }
      }
    }
#endif
    for (; b < bb; ++b) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
        philox_rounds(c, k0, k1, rounds);
        int64_t base = q * 128;
        int64_t lo = base > g_n0 ? base : g_n0;
        int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
        for (int64_t j = lo; j < hi; ++j) {
          int64_t loc = j - base;
          uint32_t bit = (c[loc >> 5] >> (uint32_t)(loc & 31)) & 1u;
          w_t[(size_t)(j - g_n0) * (size_t)w_stride + (size_t)b] = (double)(2 * (int32_t)bit - 1);
        }
      }
    }
    return;
  }

  if (bits == 32) {
    int64_t q0 = g_n0 / 4;
    int64_t q1 = (g_n1 + 3) / 4;
#if defined(GB_PHILOX_NEON)
    static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
    const uint32x4_t lanes = vld1q_u32(k_lanes);
    for (; b + 4 <= bb; b += 4) {
      uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
      for (int64_t q = q0; q < q1; ++q) {
        uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
        philox_rounds_neon(c, k0, k1, rounds);
        int64_t base = q * 4;
        if (base >= g_n0 && base + 4 <= g_n1) {
          int64_t jbase = base - g_n0;
          for (int e = 0; e < 4; ++e) {
            store_f32x4_as_f64(w_t + (size_t)(jbase + e) * (size_t)w_stride + (size_t)b,
                               neon_poisson31_f32(c[e]));
          }
        } else {
          uint32_t words[4][4];
          for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
          for (int e = 0; e < 4; ++e) {
            int64_t j = base + e;
            if (j >= g_n0 && j < g_n1) {
              double* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
              for (int l = 0; l < 4; ++l) dst[l] = (double)poisson31(words[e][l]);
            }
          }
        }
      }
    }
#else
    for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t words[4][PHILOX_SIMD_LANES];
        philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
        int64_t base = q * 4;
        for (int e = 0; e < 4; ++e) {
          int64_t j = base + e;
          if (j >= g_n0 && j < g_n1) {
            double* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
              dst[l] = (double)poisson31(words[e][l]);
            }
          }
        }
      }
    }
#endif
    for (; b < bb; ++b) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
        philox_rounds(c, k0, k1, rounds);
        int64_t base = q * 4;
        for (int e = 0; e < 4; ++e) {
          int64_t j = base + e;
          if (j >= g_n0 && j < g_n1) {
            w_t[(size_t)(j - g_n0) * (size_t)w_stride + (size_t)b] = (double)poisson31(c[e]);
          }
        }
      }
    }
    return;
  }

  /* 16-bit Poisson(1): 8 weights per Philox block. */
  int64_t q0 = g_n0 / 8;
  int64_t q1 = (g_n1 + 7) / 8;
#if defined(GB_PHILOX_NEON)
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  const uint32x4_t lanes = vld1q_u32(k_lanes);
  for (; b + 4 <= bb; b += 4) {
    uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
    for (int64_t q = q0; q < q1; ++q) {
      uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
      philox_rounds_neon(c, k0, k1, rounds);
      int64_t base = q * 8;
      if (base >= g_n0 && base + 8 <= g_n1) {
        int64_t jbase = base - g_n0;
        for (int e = 0; e < 4; ++e) {
          uint16x8_t w16 = neon_poisson16_u16(c[e]);
          uint16x4_t w_lo = vuzp1_u16(vget_low_u16(w16), vget_high_u16(w16));
          uint16x4_t w_hi = vuzp2_u16(vget_low_u16(w16), vget_high_u16(w16));
          store_f32x4_as_f64(w_t + (size_t)(jbase + 2 * e) * (size_t)w_stride + (size_t)b,
                             vcvtq_f32_u32(vmovl_u16(w_lo)));
          store_f32x4_as_f64(w_t + (size_t)(jbase + 2 * e + 1) * (size_t)w_stride + (size_t)b,
                             vcvtq_f32_u32(vmovl_u16(w_hi)));
        }
      } else {
        uint32_t words[4][4];
        for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
        for (int e = 0; e < 4; ++e) {
          int64_t j0 = base + 2 * e;
          int64_t j1 = j0 + 1;
          if (j0 >= g_n0 && j0 < g_n1) {
            double* dst = w_t + (size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) dst[l] = (double)poisson16(words[e][l] & 0xFFFFu);
          }
          if (j1 >= g_n0 && j1 < g_n1) {
            double* dst = w_t + (size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) dst[l] = (double)poisson16((words[e][l] >> 16) & 0xFFFFu);
          }
        }
      }
    }
  }
#else
  for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t words[4][PHILOX_SIMD_LANES];
      philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
      int64_t base = q * 8;
      for (int e = 0; e < 4; ++e) {
        int64_t j0 = base + 2 * e;
        int64_t j1 = j0 + 1;
        if (j0 >= g_n0 && j0 < g_n1) {
          double* dst = w_t + (size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            dst[l] = (double)poisson16(words[e][l] & 0xFFFFu);
          }
        }
        if (j1 >= g_n0 && j1 < g_n1) {
          double* dst = w_t + (size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            dst[l] = (double)poisson16((words[e][l] >> 16) & 0xFFFFu);
          }
        }
      }
    }
  }
#endif
  for (; b < bb; ++b) {
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 8;
      for (int e = 0; e < 4; ++e) {
        int64_t j0 = base + 2 * e;
        int64_t j1 = j0 + 1;
        if (j0 >= g_n0 && j0 < g_n1) {
          w_t[(size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b] =
              (double)poisson16(c[e] & 0xFFFFu);
        }
        if (j1 >= g_n0 && j1 < g_n1) {
          w_t[(size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b] =
              (double)poisson16((c[e] >> 16) & 0xFFFFu);
        }
      }
    }
  }
}

/* Branchless register-blocked microkernel: acc[bb x k] += w_t[bn x bb]^T * phi_tile[bn x k]. */
static void gemm_accum_f64(const double w_t[][GB_TILE_BB], const double* GB_RESTRICT phi_tile,
                           int64_t bn, int64_t bb, int64_t k, double* GB_RESTRICT acc) {
  int64_t b = 0;
  for (; b + 4 <= bb; b += 4) {
    double* r0 = acc + (size_t)(b + 0) * (size_t)k;
    double* r1 = acc + (size_t)(b + 1) * (size_t)k;
    double* r2 = acc + (size_t)(b + 2) * (size_t)k;
    double* r3 = acc + (size_t)(b + 3) * (size_t)k;

    int64_t c = 0;
    for (; c + 8 <= k; c += 8) {
#if defined(GB_PHILOX_NEON)
      float64x2_t a00 = vld1q_f64(r0 + c + 0), a01 = vld1q_f64(r0 + c + 2);
      float64x2_t a02 = vld1q_f64(r0 + c + 4), a03 = vld1q_f64(r0 + c + 6);
      float64x2_t a10 = vld1q_f64(r1 + c + 0), a11 = vld1q_f64(r1 + c + 2);
      float64x2_t a12 = vld1q_f64(r1 + c + 4), a13 = vld1q_f64(r1 + c + 6);
      float64x2_t a20 = vld1q_f64(r2 + c + 0), a21 = vld1q_f64(r2 + c + 2);
      float64x2_t a22 = vld1q_f64(r2 + c + 4), a23 = vld1q_f64(r2 + c + 6);
      float64x2_t a30 = vld1q_f64(r3 + c + 0), a31 = vld1q_f64(r3 + c + 2);
      float64x2_t a32 = vld1q_f64(r3 + c + 4), a33 = vld1q_f64(r3 + c + 6);
      const double* p = phi_tile + c;
      for (int64_t j = 0; j < bn; ++j) {
        float64x2_t p0 = vld1q_f64(p + 0);
        float64x2_t p1 = vld1q_f64(p + 2);
        float64x2_t p2 = vld1q_f64(p + 4);
        float64x2_t p3 = vld1q_f64(p + 6);
        float64x2_t w01 = vld1q_f64(&w_t[j][b]);
        float64x2_t w23 = vld1q_f64(&w_t[j][b + 2]);
        a00 = vfmaq_laneq_f64(a00, p0, w01, 0);
        a01 = vfmaq_laneq_f64(a01, p1, w01, 0);
        a02 = vfmaq_laneq_f64(a02, p2, w01, 0);
        a03 = vfmaq_laneq_f64(a03, p3, w01, 0);
        a10 = vfmaq_laneq_f64(a10, p0, w01, 1);
        a11 = vfmaq_laneq_f64(a11, p1, w01, 1);
        a12 = vfmaq_laneq_f64(a12, p2, w01, 1);
        a13 = vfmaq_laneq_f64(a13, p3, w01, 1);
        a20 = vfmaq_laneq_f64(a20, p0, w23, 0);
        a21 = vfmaq_laneq_f64(a21, p1, w23, 0);
        a22 = vfmaq_laneq_f64(a22, p2, w23, 0);
        a23 = vfmaq_laneq_f64(a23, p3, w23, 0);
        a30 = vfmaq_laneq_f64(a30, p0, w23, 1);
        a31 = vfmaq_laneq_f64(a31, p1, w23, 1);
        a32 = vfmaq_laneq_f64(a32, p2, w23, 1);
        a33 = vfmaq_laneq_f64(a33, p3, w23, 1);
        p += k;
      }
      vst1q_f64(r0 + c + 0, a00); vst1q_f64(r0 + c + 2, a01);
      vst1q_f64(r0 + c + 4, a02); vst1q_f64(r0 + c + 6, a03);
      vst1q_f64(r1 + c + 0, a10); vst1q_f64(r1 + c + 2, a11);
      vst1q_f64(r1 + c + 4, a12); vst1q_f64(r1 + c + 6, a13);
      vst1q_f64(r2 + c + 0, a20); vst1q_f64(r2 + c + 2, a21);
      vst1q_f64(r2 + c + 4, a22); vst1q_f64(r2 + c + 6, a23);
      vst1q_f64(r3 + c + 0, a30); vst1q_f64(r3 + c + 2, a31);
      vst1q_f64(r3 + c + 4, a32); vst1q_f64(r3 + c + 6, a33);
#else
      double a0[8], a1[8], a2[8], a3[8];
      for (int u = 0; u < 8; ++u) {
        a0[u] = r0[c + u]; a1[u] = r1[c + u]; a2[u] = r2[c + u]; a3[u] = r3[c + u];
      }
      const double* p = phi_tile + c;
      for (int64_t j = 0; j < bn; ++j) {
        double w0 = w_t[j][b + 0], w1 = w_t[j][b + 1];
        double w2 = w_t[j][b + 2], w3 = w_t[j][b + 3];
        for (int u = 0; u < 8; ++u) {
          double pv = p[u];
          a0[u] += w0 * pv;
          a1[u] += w1 * pv;
          a2[u] += w2 * pv;
          a3[u] += w3 * pv;
        }
        p += k;
      }
      for (int u = 0; u < 8; ++u) {
        r0[c + u] = a0[u]; r1[c + u] = a1[u]; r2[c + u] = a2[u]; r3[c + u] = a3[u];
      }
#endif
    }
    for (; c + 4 <= k; c += 4) {
      double a0[4], a1[4], a2[4], a3[4];
      for (int u = 0; u < 4; ++u) {
        a0[u] = r0[c + u]; a1[u] = r1[c + u]; a2[u] = r2[c + u]; a3[u] = r3[c + u];
      }
      const double* p = phi_tile + c;
      for (int64_t j = 0; j < bn; ++j) {
        double w0 = w_t[j][b + 0], w1 = w_t[j][b + 1];
        double w2 = w_t[j][b + 2], w3 = w_t[j][b + 3];
        for (int u = 0; u < 4; ++u) {
          double pv = p[u];
          a0[u] += w0 * pv;
          a1[u] += w1 * pv;
          a2[u] += w2 * pv;
          a3[u] += w3 * pv;
        }
        p += k;
      }
      for (int u = 0; u < 4; ++u) {
        r0[c + u] = a0[u]; r1[c + u] = a1[u]; r2[c + u] = a2[u]; r3[c + u] = a3[u];
      }
    }
    for (; c < k; ++c) {
      double a0 = r0[c], a1 = r1[c], a2 = r2[c], a3 = r3[c];
      const double* p = phi_tile + c;
      for (int64_t j = 0; j < bn; ++j) {
        double pv = *p;
        a0 += w_t[j][b + 0] * pv;
        a1 += w_t[j][b + 1] * pv;
        a2 += w_t[j][b + 2] * pv;
        a3 += w_t[j][b + 3] * pv;
        p += k;
      }
      r0[c] = a0; r1[c] = a1; r2[c] = a2; r3[c] = a3;
    }
  }

  for (; b < bb; ++b) {
    double* rb = acc + (size_t)b * (size_t)k;
    const double* p = phi_tile;
    for (int64_t j = 0; j < bn; ++j) {
      double w = w_t[j][b];
      for (int64_t c = 0; c < k; ++c) rb[c] += w * p[c];
      p += k;
    }
  }
}

/* Native float32 transposed weight tile generator for GB_ACCUM_COMPENSATED / GB_ACCUM_FP32. */
static void generate_weight_tile_f32(int64_t g_n0, int64_t g_n1, uint32_t row0, int64_t bb,
                                     int64_t w_stride, uint32_t k0, uint32_t k1,
                                     gb_weight_scheme_t scheme, int bits, int rounds,
                                     float* GB_RESTRICT w_t) {
  int64_t b = 0;

  if (scheme == GB_WEIGHT_RADEMACHER) {
    int64_t q0 = g_n0 / 128;
    int64_t q1 = (g_n1 + 127) / 128;
#if defined(GB_PHILOX_NEON)
    static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
    const uint32x4_t lanes = vld1q_u32(k_lanes);
    const uint32x4_t f32_one_bits = vdupq_n_u32(0x3F800000u);
    for (; b + 4 <= bb; b += 4) {
      uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
      for (int64_t q = q0; q < q1; ++q) {
        uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
        philox_rounds_neon(c, k0, k1, rounds);
        int64_t base = q * 128;
        if (base >= g_n0 && base + 128 <= g_n1) {
          int64_t jbase = base - g_n0;
          for (int e = 0; e < 4; ++e) {
            uint32x4_t inv = vmvnq_u32(c[e]);
            float* dst = w_t + (size_t)(jbase + e * 32) * (size_t)w_stride + (size_t)b;
            for (int bit = 0; bit < 32; ++bit) {
              vst1q_f32(dst, vreinterpretq_f32_u32(vorrq_u32(vshlq_n_u32(inv, 31), f32_one_bits)));
              inv = vshrq_n_u32(inv, 1);
              dst += w_stride;
            }
          }
        } else {
          uint32_t words[4][4];
          for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
          int64_t lo = base > g_n0 ? base : g_n0;
          int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
          for (int64_t j = lo; j < hi; ++j) {
            int64_t loc = j - base;
            float* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) {
              uint32_t bit = (words[loc >> 5][l] >> (uint32_t)(loc & 31)) & 1u;
              dst[l] = (float)(2 * (int32_t)bit - 1);
            }
          }
        }
      }
    }
#else
    for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t words[4][PHILOX_SIMD_LANES];
        philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
        int64_t base = q * 128;
        int64_t lo = base > g_n0 ? base : g_n0;
        int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
        for (int64_t j = lo; j < hi; ++j) {
          int64_t loc = j - base;
          float* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            uint32_t bit = (words[loc >> 5][l] >> (uint32_t)(loc & 31)) & 1u;
            dst[l] = (float)(2 * (int32_t)bit - 1);
          }
        }
      }
    }
#endif
    for (; b < bb; ++b) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
        philox_rounds(c, k0, k1, rounds);
        int64_t base = q * 128;
        int64_t lo = base > g_n0 ? base : g_n0;
        int64_t hi = (base + 128) < g_n1 ? (base + 128) : g_n1;
        for (int64_t j = lo; j < hi; ++j) {
          int64_t loc = j - base;
          uint32_t bit = (c[loc >> 5] >> (uint32_t)(loc & 31)) & 1u;
          w_t[(size_t)(j - g_n0) * (size_t)w_stride + (size_t)b] = (float)(2 * (int32_t)bit - 1);
        }
      }
    }
    return;
  }

  if (bits == 32) {
    int64_t q0 = g_n0 / 4;
    int64_t q1 = (g_n1 + 3) / 4;
#if defined(GB_PHILOX_NEON)
    static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
    const uint32x4_t lanes = vld1q_u32(k_lanes);
    for (; b + 4 <= bb; b += 4) {
      uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
      for (int64_t q = q0; q < q1; ++q) {
        uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
        philox_rounds_neon(c, k0, k1, rounds);
        int64_t base = q * 4;
        if (base >= g_n0 && base + 4 <= g_n1) {
          int64_t jbase = base - g_n0;
          for (int e = 0; e < 4; ++e) {
            vst1q_f32(w_t + (size_t)(jbase + e) * (size_t)w_stride + (size_t)b,
                      neon_poisson31_f32(c[e]));
          }
        } else {
          uint32_t words[4][4];
          for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
          for (int e = 0; e < 4; ++e) {
            int64_t j = base + e;
            if (j >= g_n0 && j < g_n1) {
              float* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
              for (int l = 0; l < 4; ++l) dst[l] = (float)poisson31(words[e][l]);
            }
          }
        }
      }
    }
#else
    for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t words[4][PHILOX_SIMD_LANES];
        philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
        int64_t base = q * 4;
        for (int e = 0; e < 4; ++e) {
          int64_t j = base + e;
          if (j >= g_n0 && j < g_n1) {
            float* dst = w_t + (size_t)(j - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < PHILOX_SIMD_LANES; ++l) dst[l] = (float)poisson31(words[e][l]);
          }
        }
      }
    }
#endif
    for (; b < bb; ++b) {
      for (int64_t q = q0; q < q1; ++q) {
        uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
        philox_rounds(c, k0, k1, rounds);
        int64_t base = q * 4;
        for (int e = 0; e < 4; ++e) {
          int64_t j = base + e;
          if (j >= g_n0 && j < g_n1) {
            w_t[(size_t)(j - g_n0) * (size_t)w_stride + (size_t)b] = (float)poisson31(c[e]);
          }
        }
      }
    }
    return;
  }

  /* 16-bit Poisson(1): 8 weights per Philox block. */
  int64_t q0 = g_n0 / 8;
  int64_t q1 = (g_n1 + 7) / 8;
#if defined(GB_PHILOX_NEON)
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  const uint32x4_t lanes = vld1q_u32(k_lanes);
  for (; b + 4 <= bb; b += 4) {
    uint32x4_t vrow = vaddq_u32(vdupq_n_u32(row0 + (uint32_t)b), lanes);
    for (int64_t q = q0; q < q1; ++q) {
      uint32x4_t c[4] = {vdupq_n_u32((uint32_t)q), vrow, vdupq_n_u32(0u), vdupq_n_u32(0u)};
      philox_rounds_neon(c, k0, k1, rounds);
      int64_t base = q * 8;
      if (base >= g_n0 && base + 8 <= g_n1) {
        int64_t jbase = base - g_n0;
        for (int e = 0; e < 4; ++e) {
          uint16x8_t w16 = neon_poisson16_u16(c[e]);
          uint16x4_t w_lo = vuzp1_u16(vget_low_u16(w16), vget_high_u16(w16));
          uint16x4_t w_hi = vuzp2_u16(vget_low_u16(w16), vget_high_u16(w16));
          vst1q_f32(w_t + (size_t)(jbase + 2 * e) * (size_t)w_stride + (size_t)b,
                    vcvtq_f32_u32(vmovl_u16(w_lo)));
          vst1q_f32(w_t + (size_t)(jbase + 2 * e + 1) * (size_t)w_stride + (size_t)b,
                    vcvtq_f32_u32(vmovl_u16(w_hi)));
        }
      } else {
        uint32_t words[4][4];
        for (int e = 0; e < 4; ++e) vst1q_u32(words[e], c[e]);
        for (int e = 0; e < 4; ++e) {
          int64_t j0 = base + 2 * e;
          int64_t j1 = j0 + 1;
          if (j0 >= g_n0 && j0 < g_n1) {
            float* dst = w_t + (size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) dst[l] = (float)poisson16(words[e][l] & 0xFFFFu);
          }
          if (j1 >= g_n0 && j1 < g_n1) {
            float* dst = w_t + (size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b;
            for (int l = 0; l < 4; ++l) dst[l] = (float)poisson16((words[e][l] >> 16) & 0xFFFFu);
          }
        }
      }
    }
  }
#else
  for (; b + PHILOX_SIMD_LANES <= bb; b += PHILOX_SIMD_LANES) {
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t words[4][PHILOX_SIMD_LANES];
      philox_rounds_lanes_rows((uint32_t)q, row0 + (uint32_t)b, 0u, 0u, k0, k1, rounds, words);
      int64_t base = q * 8;
      for (int e = 0; e < 4; ++e) {
        int64_t j0 = base + 2 * e;
        int64_t j1 = j0 + 1;
        if (j0 >= g_n0 && j0 < g_n1) {
          float* dst = w_t + (size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            dst[l] = (float)poisson16(words[e][l] & 0xFFFFu);
          }
        }
        if (j1 >= g_n0 && j1 < g_n1) {
          float* dst = w_t + (size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b;
          for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
            dst[l] = (float)poisson16((words[e][l] >> 16) & 0xFFFFu);
          }
        }
      }
    }
  }
#endif
  for (; b < bb; ++b) {
    for (int64_t q = q0; q < q1; ++q) {
      uint32_t c[4] = {(uint32_t)q, row0 + (uint32_t)b, 0u, 0u};
      philox_rounds(c, k0, k1, rounds);
      int64_t base = q * 8;
      for (int e = 0; e < 4; ++e) {
        int64_t j0 = base + 2 * e;
        int64_t j1 = j0 + 1;
        if (j0 >= g_n0 && j0 < g_n1) {
          w_t[(size_t)(j0 - g_n0) * (size_t)w_stride + (size_t)b] =
              (float)poisson16(c[e] & 0xFFFFu);
        }
        if (j1 >= g_n0 && j1 < g_n1) {
          w_t[(size_t)(j1 - g_n0) * (size_t)w_stride + (size_t)b] =
              (float)poisson16((c[e] >> 16) & 0xFFFFu);
        }
      }
    }
  }
}

/* Vectorized float32 microkernel: acc[bb x k] += w_t[bn x w_stride]^T * phi_tile[bn x k]. */
static void gemm_accum_f32(const float* GB_RESTRICT w_t, int64_t w_stride,
                           const float* GB_RESTRICT phi_tile, int64_t bn, int64_t bb, int64_t k,
                           float* GB_RESTRICT acc) {
  int64_t b = 0;
  for (; b + 4 <= bb; b += 4) {
    float* r0 = acc + (size_t)(b + 0) * (size_t)k;
    float* r1 = acc + (size_t)(b + 1) * (size_t)k;
    float* r2 = acc + (size_t)(b + 2) * (size_t)k;
    float* r3 = acc + (size_t)(b + 3) * (size_t)k;

    int64_t c = 0;
    for (; c + 8 <= k; c += 8) {
#if defined(GB_PHILOX_NEON)
      float32x4_t a00 = vld1q_f32(r0 + c + 0), a01 = vld1q_f32(r0 + c + 4);
      float32x4_t a10 = vld1q_f32(r1 + c + 0), a11 = vld1q_f32(r1 + c + 4);
      float32x4_t a20 = vld1q_f32(r2 + c + 0), a21 = vld1q_f32(r2 + c + 4);
      float32x4_t a30 = vld1q_f32(r3 + c + 0), a31 = vld1q_f32(r3 + c + 4);
      const float* p = phi_tile + c;
      const float* wp = w_t + b;
      for (int64_t j = 0; j < bn; ++j) {
        float32x4_t p0 = vld1q_f32(p + 0);
        float32x4_t p1 = vld1q_f32(p + 4);
        float32x4_t wv = vld1q_f32(wp);
        a00 = vfmaq_laneq_f32(a00, p0, wv, 0);
        a01 = vfmaq_laneq_f32(a01, p1, wv, 0);
        a10 = vfmaq_laneq_f32(a10, p0, wv, 1);
        a11 = vfmaq_laneq_f32(a11, p1, wv, 1);
        a20 = vfmaq_laneq_f32(a20, p0, wv, 2);
        a21 = vfmaq_laneq_f32(a21, p1, wv, 2);
        a30 = vfmaq_laneq_f32(a30, p0, wv, 3);
        a31 = vfmaq_laneq_f32(a31, p1, wv, 3);
        p += k;
        wp += w_stride;
      }
      vst1q_f32(r0 + c + 0, a00); vst1q_f32(r0 + c + 4, a01);
      vst1q_f32(r1 + c + 0, a10); vst1q_f32(r1 + c + 4, a11);
      vst1q_f32(r2 + c + 0, a20); vst1q_f32(r2 + c + 4, a21);
      vst1q_f32(r3 + c + 0, a30); vst1q_f32(r3 + c + 4, a31);
#else
      float a0[8], a1[8], a2[8], a3[8];
      for (int u = 0; u < 8; ++u) {
        a0[u] = r0[c + u]; a1[u] = r1[c + u]; a2[u] = r2[c + u]; a3[u] = r3[c + u];
      }
      const float* p = phi_tile + c;
      const float* wp = w_t + b;
      for (int64_t j = 0; j < bn; ++j) {
        float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
        for (int u = 0; u < 8; ++u) {
          float pv = p[u];
          a0[u] += w0 * pv;
          a1[u] += w1 * pv;
          a2[u] += w2 * pv;
          a3[u] += w3 * pv;
        }
        p += k;
        wp += w_stride;
      }
      for (int u = 0; u < 8; ++u) {
        r0[c + u] = a0[u]; r1[c + u] = a1[u]; r2[c + u] = a2[u]; r3[c + u] = a3[u];
      }
#endif
    }
    for (; c < k; ++c) {
      float a0 = r0[c], a1 = r1[c], a2 = r2[c], a3 = r3[c];
      const float* p = phi_tile + c;
      const float* wp = w_t + b;
      for (int64_t j = 0; j < bn; ++j) {
        float pv = *p;
        a0 += wp[0] * pv;
        a1 += wp[1] * pv;
        a2 += wp[2] * pv;
        a3 += wp[3] * pv;
        p += k;
        wp += w_stride;
      }
      r0[c] = a0; r1[c] = a1; r2[c] = a2; r3[c] = a3;
    }
  }
  for (; b < bb; ++b) {
    float* rb = acc + (size_t)b * (size_t)k;
    const float* p = phi_tile;
    const float* wp = w_t + b;
    for (int64_t j = 0; j < bn; ++j) {
      float w = *wp;
      for (int64_t c = 0; c < k; ++c) rb[c] += w * p[c];
      p += k;
      wp += w_stride;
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
  if (o.rounds < 1 || o.row0 < 0 || o.col0 < 0 || (o.col0 % 128) != 0) return GB_ERR_INVALID_ARG;
  if (o.block_n <= 0) o.block_n = 64;
  if (o.threads <= 0) o.threads = gb_threads_available();
  *out_opts = o;
  return GB_OK;
}

typedef struct {
  int64_t n;
  uint32_t k0;
  uint32_t k1;
  gb_gemm_opts_t o;
  int32_t* out;
} weights_ctx_t;

static void weights_worker(int64_t lo, int64_t hi, void* raw) {
  const weights_ctx_t* c = (const weights_ctx_t*)raw;
  for (int64_t b = lo; b < hi; ++b) {
    uint32_t row = (uint32_t)((uint64_t)c->o.row0 + (uint64_t)b);
    generate_weight_slice(c->o.col0, c->o.col0 + c->n, row, c->k0, c->k1, c->o.scheme, c->o.bits,
                          c->o.rounds, c->out + (size_t)b * (size_t)c->n);
  }
}

gb_status_t gb_weights_cpu(int64_t n, int64_t B, uint64_t seed, const gb_gemm_opts_t* opts,
                           int32_t* GB_RESTRICT out) {
  if (n <= 0 || B <= 0 || !out) return GB_ERR_INVALID_ARG;
  gb_gemm_opts_t o;
  gb_status_t st = resolve_gemm_opts(opts, &o);
  if (st != GB_OK) return st;

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
  weights_ctx_t ctx = {n, k0, k1, o, out};
  gb_parallel_for(B, o.threads, weights_worker, &ctx);
  return GB_OK;
}

typedef struct {
  const double* phi;
  int64_t n;
  int64_t k;
  int64_t B;
  uint32_t k0;
  uint32_t k1;
  gb_gemm_opts_t o;
  double* out;
  atomic_int alloc_failed;
} fp64_stream_ctx_t;

static void fp64_stream_worker(int64_t lo_strip, int64_t hi_strip, void* raw) {
  fp64_stream_ctx_t* ctx = (fp64_stream_ctx_t*)raw;
  const int64_t n = ctx->n;
  const int64_t k = ctx->k;
  const int64_t B = ctx->B;
  const gb_gemm_opts_t* o = &ctx->o;
#if defined(GB_USE_ACCELERATE_DGEMM)
  /* Use Apple SME cblas_dgemm for k >= 16 (full 16-wide ZA tiles); NEON microkernel wins at k < 16. */
  const int use_sme = (k >= 16 && k <= INT_MAX && B >= 32);
  const int64_t tile_bb = (use_sme && B >= 64) ? GB_TILE_BB_SME : GB_TILE_BB;
  const int64_t w_stride = (tile_bb == GB_TILE_BB_SME) ? GB_TILE_BB_SME_STRIDE_F64 : GB_TILE_BB;
  const int64_t step = use_sme ? GB_TILE_BN_SME
                               : ((o->scheme == GB_WEIGHT_RADEMACHER && k <= 32) ? GB_TILE_BN_RAD
                                                                                 : GB_TILE_BN_POIS);
#else
  const int use_sme = 0;
  const int64_t tile_bb = GB_TILE_BB;
  const int64_t w_stride = GB_TILE_BB;
  /* Keep w_t + phi_tile + acc_buf inside L1d (128 KiB on Apple M4) when k > 32. */
  const int64_t step = (o->scheme == GB_WEIGHT_RADEMACHER && k <= 32) ? GB_TILE_BN_RAD
                                                                       : GB_TILE_BN_POIS;
#endif

  _Alignas(64) double acc_stack[GB_TILE_BB_SME * GB_STACK_K_LIMIT];
  double* acc_buf = acc_stack;
  if (k > GB_STACK_K_LIMIT) {
    acc_buf = (double*)malloc((size_t)tile_bb * (size_t)k * sizeof(double));
    if (!acc_buf) {
      atomic_store_explicit(&ctx->alloc_failed, 1, memory_order_relaxed);
      return;
    }
  }

  _Alignas(64) double w_stack[GB_TILE_BN_RAD * GB_TILE_BB];
  double* w_t = w_stack;
#if defined(GB_USE_ACCELERATE_DGEMM)
  if (use_sme) {
    size_t w_bytes = ((size_t)step * (size_t)w_stride * sizeof(double) + 63u) & ~(size_t)63u;
    w_t = (double*)aligned_alloc(64, w_bytes);
    if (!w_t) {
      if (acc_buf != acc_stack) free(acc_buf);
      atomic_store_explicit(&ctx->alloc_failed, 1, memory_order_relaxed);
      return;
    }
  }
#endif

  for (int64_t s = lo_strip; s < hi_strip; ++s) {
    int64_t b0 = s * tile_bb;
    int64_t bb = (b0 + tile_bb <= B) ? tile_bb : (B - b0);
    uint32_t row0 = (uint32_t)((uint64_t)o->row0 + (uint64_t)b0);

    if (!use_sme) {
      memset(acc_buf, 0, (size_t)bb * (size_t)k * sizeof(double));
    }

    for (int64_t n0 = 0; n0 < n; n0 += step) {
      int64_t n1 = (n0 + step < n) ? (n0 + step) : n;
      int64_t bn = n1 - n0;
      generate_weight_tile_f64(o->col0 + n0, o->col0 + n1, row0, bb, w_stride, ctx->k0, ctx->k1,
                               o->scheme, o->bits, o->rounds, w_t);
#if defined(GB_USE_ACCELERATE_DGEMM)
      if (use_sme) {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)bb, (int)k, (int)bn, 1.0, w_t,
                    (int)w_stride, ctx->phi + (size_t)n0 * (size_t)k, (int)k,
                    (n0 == 0 ? 0.0 : 1.0), acc_buf, (int)k);
        continue;
      }
#endif
      gemm_accum_f64((const double(*)[GB_TILE_BB])w_t, ctx->phi + (size_t)n0 * (size_t)k, bn, bb, k,
                     acc_buf);
    }

    double* out_strip = ctx->out + (size_t)b0 * (size_t)k;
    size_t count = (size_t)bb * (size_t)k;
    if (o->accumulate_into_out) {
      for (size_t i = 0; i < count; ++i) out_strip[i] += acc_buf[i];
    } else {
      memcpy(out_strip, acc_buf, count * sizeof(double));
    }
  }

  if (w_t != w_stack) free(w_t);
  if (acc_buf != acc_stack) free(acc_buf);
}

/* Exact fp64 cache-blocked streaming path (zero heap allocation for k <= 64). */
static gb_status_t implicit_gemm_fp64_stream(const double* GB_RESTRICT phi, int64_t n, int64_t k,
                                             int64_t B, uint32_t k0, uint32_t k1,
                                             const gb_gemm_opts_t* o, double* GB_RESTRICT out) {
#if defined(GB_USE_ACCELERATE_DGEMM)
  int64_t tile_bb = (k >= 16 && k <= INT_MAX && B >= 64) ? GB_TILE_BB_SME : GB_TILE_BB;
#else
  int64_t tile_bb = GB_TILE_BB;
#endif
  int64_t nstrips = (B + tile_bb - 1) / tile_bb;
  fp64_stream_ctx_t ctx;
  ctx.phi = phi;
  ctx.n = n;
  ctx.k = k;
  ctx.B = B;
  ctx.k0 = k0;
  ctx.k1 = k1;
  ctx.o = *o;
  ctx.out = out;
  atomic_init(&ctx.alloc_failed, 0);

  gb_parallel_for(nstrips, o->threads, fp64_stream_worker, &ctx);
  return atomic_load_explicit(&ctx.alloc_failed, memory_order_relaxed) ? GB_ERR_ALLOC : GB_OK;
}

typedef struct {
  const double* phi;
  const double* col_scale;
  float* hi_f;
  float* lo_f;
  int64_t k;
  int simulate_fp16_split;
} phi_cast_ctx_t;

static void phi_cast_worker(int64_t lo_row, int64_t hi_row, void* raw) {
  const phi_cast_ctx_t* c = (const phi_cast_ctx_t*)raw;
  const int64_t k = c->k;
  if (!c->simulate_fp16_split) {
    size_t start = (size_t)lo_row * (size_t)k;
    size_t end = (size_t)hi_row * (size_t)k;
    for (size_t idx = start; idx < end; ++idx) {
      c->hi_f[idx] = (float)c->phi[idx];
    }
    return;
  }
  for (int64_t j = lo_row; j < hi_row; ++j) {
    size_t base = (size_t)j * (size_t)k;
    for (int64_t col = 0; col < k; ++col) {
      double v = c->phi[base + (size_t)col] / c->col_scale[col];
      double h = round_to_fp16(v);
      double l = round_to_fp16(v - h);
      c->hi_f[base + (size_t)col] = (float)h;
      c->lo_f[base + (size_t)col] = (float)l;
    }
  }
}

/* Prepare column scales and float32/fp16-split representation of Phi. */
static gb_status_t prepare_phi_scaled(const double* phi, int64_t n, int64_t k,
                                      int simulate_fp16_split, int threads, double** col_scale_out,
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

  phi_cast_ctx_t cast_ctx = {phi, col_scale, hi_f, lo_f, k, simulate_fp16_split};
  if (nk >= 65536u && n >= 64) {
    gb_parallel_for(n, threads, phi_cast_worker, &cast_ctx);
  } else {
    phi_cast_worker(0, n, &cast_ctx);
  }

  *col_scale_out = col_scale;
  *hi_out = hi_f;
  *lo_out = lo_f;
  return GB_OK;
}

typedef struct {
  const double* col_scale;
  const float* hi_f;
  const float* lo_f;
  int64_t n;
  int64_t k;
  int64_t B;
  int64_t eff_bn;
  uint32_t k0;
  uint32_t k1;
  gb_gemm_opts_t o;
  double* out;
  atomic_int alloc_failed;
} tiled_ctx_t;

static void tiled_worker(int64_t lo_strip, int64_t hi_strip, void* raw) {
  tiled_ctx_t* ctx = (tiled_ctx_t*)raw;
  const int64_t n = ctx->n;
  const int64_t k = ctx->k;
  const int64_t B = ctx->B;
  const int64_t eff_bn = ctx->eff_bn;
  const gb_gemm_opts_t* o = &ctx->o;
  const int use_fp64 = (o->accum == GB_ACCUM_FP64);
  const int use_comp = (o->accum == GB_ACCUM_COMPENSATED);
#if defined(GB_USE_ACCELERATE_DGEMM)
  const int use_sme_f32 = (!use_fp64 && k >= 16 && k <= INT_MAX && B >= 32);
  const int64_t tile_bb = (use_sme_f32 && B >= 64) ? GB_TILE_BB_SME : GB_TILE_BB;
  const int64_t w_stride_f32 = (tile_bb == GB_TILE_BB_SME) ? GB_TILE_BB_SME_STRIDE_F32 : GB_TILE_BB;
  const int64_t f32_step = use_sme_f32 ? GB_TILE_BN_SME : GB_TILE_BN_RAD;
#else
  const int use_sme_f32 = 0;
  const int64_t tile_bb = GB_TILE_BB;
  const int64_t w_stride_f32 = GB_TILE_BB;
  const int64_t f32_step = GB_TILE_BN_RAD;
#endif
  const size_t strip_elems = (size_t)tile_bb * (size_t)k;

  double* acc64 = use_fp64 ? (double*)malloc(strip_elems * sizeof(double)) : NULL;
  float* acc32 = !use_fp64 ? (float*)malloc(strip_elems * sizeof(float)) : NULL;
  float* comp32 = use_comp ? (float*)malloc(strip_elems * sizeof(float)) : NULL;
  float* delta_hi = !use_fp64 ? (float*)malloc(strip_elems * sizeof(float)) : NULL;
  float* delta_lo = (!use_fp64 && ctx->lo_f) ? (float*)malloc(strip_elems * sizeof(float)) : NULL;

  double w_t[GB_TILE_BN_RAD][GB_TILE_BB];
  _Alignas(64) float w_f32_stack[GB_TILE_BN_RAD * GB_TILE_BB];
  float* w_f32 = w_f32_stack;
#if defined(GB_USE_ACCELERATE_DGEMM)
  if (use_sme_f32) {
    size_t wf_bytes = ((size_t)f32_step * (size_t)w_stride_f32 * sizeof(float) + 63u) & ~(size_t)63u;
    w_f32 = (float*)aligned_alloc(64, wf_bytes);
  }
#endif

  int ok = use_fp64 ? (acc64 != NULL)
                    : (acc32 != NULL && delta_hi != NULL && w_f32 != NULL &&
                       (!use_comp || comp32 != NULL) && (!ctx->lo_f || delta_lo != NULL));
  if (!ok) {
    atomic_store_explicit(&ctx->alloc_failed, 1, memory_order_relaxed);
    if (w_f32 != w_f32_stack) free(w_f32);
    free(acc64);
    free(acc32);
    free(comp32);
    free(delta_hi);
    free(delta_lo);
    return;
  }

  for (int64_t s = lo_strip; s < hi_strip; ++s) {
    int64_t b0 = s * tile_bb;
    int64_t bb = (b0 + tile_bb <= B) ? tile_bb : (B - b0);
    uint32_t row0 = (uint32_t)((uint64_t)o->row0 + (uint64_t)b0);
    size_t active = (size_t)bb * (size_t)k;

    if (use_fp64) {
      memset(acc64, 0, active * sizeof(double));
      for (int64_t n0 = 0; n0 < n; n0 += GB_TILE_BN_RAD) {
        int64_t n1 = (n0 + GB_TILE_BN_RAD < n) ? (n0 + GB_TILE_BN_RAD) : n;
        int64_t bn = n1 - n0;
        generate_weight_tile_f64(o->col0 + n0, o->col0 + n1, row0, bb, GB_TILE_BB, ctx->k0,
                                 ctx->k1, o->scheme, o->bits, o->rounds, &w_t[0][0]);
        for (int64_t j = 0; j < bn; ++j) {
          const float* ph = ctx->hi_f + (size_t)(n0 + j) * (size_t)k;
          const float* pl = ctx->lo_f ? (ctx->lo_f + (size_t)(n0 + j) * (size_t)k) : NULL;
          for (int64_t b = 0; b < bb; ++b) {
            double w = w_t[j][b];
            double* ar = acc64 + (size_t)b * (size_t)k;
            if (pl) {
              for (int64_t c = 0; c < k; ++c) ar[c] += w * ((double)ph[c] + (double)pl[c]);
            } else {
              for (int64_t c = 0; c < k; ++c) ar[c] += w * (double)ph[c];
            }
          }
        }
      }
      for (int64_t b = 0; b < bb; ++b) {
        double* out_row = ctx->out + (size_t)(b0 + b) * (size_t)k;
        const double* ar = acc64 + (size_t)b * (size_t)k;
        if (o->accumulate_into_out) {
          for (int64_t c = 0; c < k; ++c) out_row[c] += ar[c] * ctx->col_scale[c];
        } else {
          for (int64_t c = 0; c < k; ++c) out_row[c] = ar[c] * ctx->col_scale[c];
        }
      }
      continue;
    }

    memset(acc32, 0, active * sizeof(float));
    if (comp32) memset(comp32, 0, active * sizeof(float));

    for (int64_t n0 = 0; n0 < n; n0 += eff_bn) {
      int64_t n1 = (n0 + eff_bn < n) ? (n0 + eff_bn) : n;
      if (!use_sme_f32) {
        memset(delta_hi, 0, active * sizeof(float));
        if (delta_lo) memset(delta_lo, 0, active * sizeof(float));
      }

      for (int64_t s0 = n0; s0 < n1; s0 += f32_step) {
        int64_t s1 = (s0 + f32_step < n1) ? (s0 + f32_step) : n1;
        int64_t sbn = s1 - s0;
        generate_weight_tile_f32(o->col0 + s0, o->col0 + s1, row0, bb, w_stride_f32, ctx->k0,
                                 ctx->k1, o->scheme, o->bits, o->rounds, w_f32);
#if defined(GB_USE_ACCELERATE_DGEMM)
        if (use_sme_f32) {
          float beta = (s0 == n0) ? 0.0f : 1.0f;
          cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)bb, (int)k, (int)sbn, 1.0f,
                      w_f32, (int)w_stride_f32, ctx->hi_f + (size_t)s0 * (size_t)k, (int)k, beta,
                      delta_hi, (int)k);
          if (delta_lo) {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)bb, (int)k, (int)sbn, 1.0f,
                        w_f32, (int)w_stride_f32, ctx->lo_f + (size_t)s0 * (size_t)k, (int)k, beta,
                        delta_lo, (int)k);
          }
          continue;
        }
#endif
        gemm_accum_f32(w_f32, w_stride_f32, ctx->hi_f + (size_t)s0 * (size_t)k, sbn, bb, k,
                       delta_hi);
        if (delta_lo) {
          gemm_accum_f32(w_f32, w_stride_f32, ctx->lo_f + (size_t)s0 * (size_t)k, sbn, bb, k,
                         delta_lo);
        }
      }

      for (size_t idx = 0; idx < active; ++idx) {
        float delta = delta_lo ? (delta_hi[idx] + delta_lo[idx]) : delta_hi[idx];
        if (use_comp) {
          float a = acc32[idx];
          float t = a + delta;
          if (isfinite(t)) {
            if (fabsf(a) >= fabsf(delta)) {
              comp32[idx] += (a - t) + delta;
            } else {
              comp32[idx] += (delta - t) + a;
            }
          }
          acc32[idx] = t;
        } else {
          acc32[idx] += delta;
        }
      }
    }

    for (int64_t b = 0; b < bb; ++b) {
      double* out_row = ctx->out + (size_t)(b0 + b) * (size_t)k;
      const float* a32 = acc32 + (size_t)b * (size_t)k;
      const float* c32 = comp32 ? (comp32 + (size_t)b * (size_t)k) : NULL;
      for (int64_t c = 0; c < k; ++c) {
        double sum = use_comp ? ((double)a32[c] + (double)c32[c]) : (double)a32[c];
        double val = sum * ctx->col_scale[c];
        if (o->accumulate_into_out) {
          out_row[c] += val;
        } else {
          out_row[c] = val;
        }
      }
    }
  }

  if (w_f32 != w_f32_stack) free(w_f32);
  free(acc64);
  free(acc32);
  free(comp32);
  free(delta_hi);
  free(delta_lo);
}

static gb_status_t implicit_gemm_tiled(const double* col_scale, const float* hi_f,
                                       const float* lo_f, int64_t n, int64_t k, int64_t B,
                                       uint32_t k0, uint32_t k1, const gb_gemm_opts_t* o,
                                       double* GB_RESTRICT out) {
  int64_t eff_bn = (int64_t)o->block_n < n ? (int64_t)o->block_n : n;
#if defined(GB_USE_ACCELERATE_DGEMM)
  int64_t tile_bb =
      (o->accum != GB_ACCUM_FP64 && k >= 16 && k <= INT_MAX && B >= 64) ? GB_TILE_BB_SME
                                                                        : GB_TILE_BB;
#else
  int64_t tile_bb = GB_TILE_BB;
#endif
  int64_t nstrips = (B + tile_bb - 1) / tile_bb;

  tiled_ctx_t ctx;
  ctx.col_scale = col_scale;
  ctx.hi_f = hi_f;
  ctx.lo_f = lo_f;
  ctx.n = n;
  ctx.k = k;
  ctx.B = B;
  ctx.eff_bn = eff_bn;
  ctx.k0 = k0;
  ctx.k1 = k1;
  ctx.o = *o;
  ctx.out = out;
  atomic_init(&ctx.alloc_failed, 0);

  gb_parallel_for(nstrips, o->threads, tiled_worker, &ctx);
  return atomic_load_explicit(&ctx.alloc_failed, memory_order_relaxed) ? GB_ERR_ALLOC : GB_OK;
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
    return implicit_gemm_fp64_stream(phi, n, k, B, k0, k1, &o, out);
  }

  double* col_scale = NULL;
  float* hi_f = NULL;
  float* lo_f = NULL;
  st = prepare_phi_scaled(phi, n, k, o.simulate_fp16_split, o.threads, &col_scale, &hi_f, &lo_f);
  if (st != GB_OK) return st;

  st = implicit_gemm_tiled(col_scale, hi_f, lo_f, n, k, B, k0, k1, &o, out);
  free(col_scale);
  free(hi_f);
  free(lo_f);
  return st;
}
