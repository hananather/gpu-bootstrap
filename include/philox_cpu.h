/*
 * Shared CPU Philox4x32-r PRNG and Lemire bounded-integer rejection.
 *
 * Multi-ISA SIMD backends:
 *   - AVX-512F  (16 lanes = 64 draws / step)
 *   - AVX2      ( 8 lanes = 32 draws / step)
 *   - ARM64 NEON (4 lanes = 16 draws / step, fits completely in NEON registers)
 *   - Portable C11 fallback (4 lanes, zero stack bloat)
 *
 * References:
 *   Salmon et al. (2011), "Parallel Random Numbers: As Easy as 1, 2, 3", SC11.
 *   Lemire (2019), "Fast Random Integer Generation in an Interval", ACM TOMACS.
 */

#ifndef GPU_BOOTSTRAP_PHILOX_CPU_H
#define GPU_BOOTSTRAP_PHILOX_CPU_H

#include <stdint.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#define PHILOX_SIMD_LANES 16
#elif defined(__AVX2__)
#include <immintrin.h>
#define PHILOX_SIMD_LANES 8
#elif defined(__aarch64__) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_neon.h>
#define GB_PHILOX_NEON 1
#define PHILOX_SIMD_LANES 4
#else
#define PHILOX_SIMD_LANES 4
#endif

#define PHILOX_DEFAULT_ROUNDS 10
#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u

/* Philox4x32-r in place on 4x32-bit counter c with 2x32-bit key (k0, k1). */
static inline void philox_rounds(uint32_t c[4], uint32_t k0, uint32_t k1, int rounds) {
  for (int round = 0; round < rounds; ++round) {
    uint64_t p0 = (uint64_t)PHILOX_M0 * c[0];
    uint64_t p1 = (uint64_t)PHILOX_M1 * c[2];
    uint32_t c0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0;
    uint32_t c2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
    c[0] = c0;
    c[1] = (uint32_t)p1;
    c[2] = c2;
    c[3] = (uint32_t)p0;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
}

/* Standard 10-round Philox4x32-10. */
static inline void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
  philox_rounds(c, k0, k1, PHILOX_DEFAULT_ROUNDS);
}

/* Map 32-bit word w at slot e of counter (q, replicate, group, 0) via Lemire's rule. */
static inline uint32_t lemire_draw(uint32_t w, uint32_t q, uint32_t e, uint32_t replicate,
                                   uint32_t group, uint32_t bound, uint32_t threshold,
                                   uint32_t k0, uint32_t k1) {
  uint64_t product = (uint64_t)w * bound;
  for (uint32_t r = 1; (uint32_t)product < threshold; ++r) {
    uint32_t again[4] = {q, replicate, group, r};
    philox(again, k0, k1);
    product = (uint64_t)again[e] * bound;
  }
  return (uint32_t)(product >> 32);
}

/* Scalar draws for `count` words (1..4) of Philox block q into contiguous `out[0..count-1]`. */
static inline void scalar_block(uint32_t q, uint32_t count, uint32_t replicate, uint32_t group,
                                uint32_t bound, uint32_t threshold, uint32_t k0, uint32_t k1,
                                uint32_t* out) {
  uint32_t words[4] = {q, replicate, group, 0u};
  philox(words, k0, k1);
  for (uint32_t e = 0; e < count; ++e) {
    out[e] = lemire_draw(words[e], q, e, replicate, group, bound, threshold, k0, k1);
  }
}

#if defined(__AVX512F__)

/* High and low 32-bit words of a * b across all 16 lanes using 64-bit vpmuludq. */
static inline void mulhilo_avx512(__m512i a, __m512i b, __m512i* hi, __m512i* lo) {
  __m512i even = _mm512_mul_epu32(a, b);
  __m512i odd = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
  *lo = _mm512_mask_blend_epi32(0xAAAA, even, _mm512_slli_epi64(odd, 32));
  *hi = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd);
}

static inline void philox_rounds_avx512(__m512i c[4], uint32_t k0, uint32_t k1, int rounds) {
  const __m512i m0 = _mm512_set1_epi32((int)PHILOX_M0);
  const __m512i m1 = _mm512_set1_epi32((int)PHILOX_M1);
  for (int round = 0; round < rounds; ++round) {
    __m512i hi0, lo0, hi1, lo1;
    mulhilo_avx512(c[0], m0, &hi0, &lo0);
    mulhilo_avx512(c[2], m1, &hi1, &lo1);
    c[0] = _mm512_xor_si512(_mm512_xor_si512(hi1, c[1]), _mm512_set1_epi32((int)k0));
    c[2] = _mm512_xor_si512(_mm512_xor_si512(hi0, c[3]), _mm512_set1_epi32((int)k1));
    c[1] = lo1;
    c[3] = lo0;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
}

/* Compute PHILOX_SIMD_LANES blocks for counters (q + l, c1, c2, c3). */
static inline void philox_rounds_lanes(uint32_t q, uint32_t c1, uint32_t c2, uint32_t c3,
                                       uint32_t k0, uint32_t k1, int rounds,
                                       uint32_t out[4][PHILOX_SIMD_LANES]) {
  const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512i c[4] = {
      _mm512_add_epi32(_mm512_set1_epi32((int)q), lanes),
      _mm512_set1_epi32((int)c1),
      _mm512_set1_epi32((int)c2),
      _mm512_set1_epi32((int)c3),
  };
  philox_rounds_avx512(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) _mm512_storeu_si512(out[e], c[e]);
}

/* Compute PHILOX_SIMD_LANES blocks for counters (q, row0 + l, c2, c3). */
static inline void philox_rounds_lanes_rows(uint32_t q, uint32_t row0, uint32_t c2, uint32_t c3,
                                            uint32_t k0, uint32_t k1, int rounds,
                                            uint32_t out[4][PHILOX_SIMD_LANES]) {
  const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512i c[4] = {
      _mm512_set1_epi32((int)q),
      _mm512_add_epi32(_mm512_set1_epi32((int)row0), lanes),
      _mm512_set1_epi32((int)c2),
      _mm512_set1_epi32((int)c3),
  };
  philox_rounds_avx512(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) _mm512_storeu_si512(out[e], c[e]);
}

static inline int philox_blocks_lemire(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES]) {
  const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512i c[4] = {
      _mm512_add_epi32(_mm512_set1_epi32((int)q), lanes),
      _mm512_set1_epi32((int)replicate),
      _mm512_set1_epi32((int)group),
      _mm512_setzero_si512(),
  };
  philox_rounds_avx512(c, k0, k1, PHILOX_DEFAULT_ROUNDS);
  const __m512i vbound = _mm512_set1_epi32((int)bound);
  const __m512i vthresh = _mm512_set1_epi32((int)threshold);
  __mmask16 rejected = 0;
  for (int e = 0; e < 4; ++e) {
    __m512i hi, lo;
    mulhilo_avx512(c[e], vbound, &hi, &lo);
    rejected |= _mm512_cmplt_epu32_mask(lo, vthresh);
    _mm512_storeu_si512(idx[e], hi);
  }
  return rejected != 0;
}

#elif defined(__AVX2__)

/* High and low 32-bit words of a * b across all 8 lanes using 64-bit vpmuludq. */
static inline void mulhilo_avx2(__m256i a, __m256i b, __m256i* hi, __m256i* lo) {
  __m256i even = _mm256_mul_epu32(a, b);
  __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
  *lo = _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA);
  *hi = _mm256_blend_epi32(_mm256_srli_epi64(even, 32), odd, 0xAA);
}

static inline void philox_rounds_avx2(__m256i c[4], uint32_t k0, uint32_t k1, int rounds) {
  const __m256i m0 = _mm256_set1_epi32((int)PHILOX_M0);
  const __m256i m1 = _mm256_set1_epi32((int)PHILOX_M1);
  for (int round = 0; round < rounds; ++round) {
    __m256i hi0, lo0, hi1, lo1;
    mulhilo_avx2(c[0], m0, &hi0, &lo0);
    mulhilo_avx2(c[2], m1, &hi1, &lo1);
    c[0] = _mm256_xor_si256(_mm256_xor_si256(hi1, c[1]), _mm256_set1_epi32((int)k0));
    c[2] = _mm256_xor_si256(_mm256_xor_si256(hi0, c[3]), _mm256_set1_epi32((int)k1));
    c[1] = lo1;
    c[3] = lo0;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
}

static inline void philox_rounds_lanes(uint32_t q, uint32_t c1, uint32_t c2, uint32_t c3,
                                       uint32_t k0, uint32_t k1, int rounds,
                                       uint32_t out[4][PHILOX_SIMD_LANES]) {
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i c[4] = {
      _mm256_add_epi32(_mm256_set1_epi32((int)q), lanes),
      _mm256_set1_epi32((int)c1),
      _mm256_set1_epi32((int)c2),
      _mm256_set1_epi32((int)c3),
  };
  philox_rounds_avx2(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) _mm256_storeu_si256((__m256i*)out[e], c[e]);
}

static inline void philox_rounds_lanes_rows(uint32_t q, uint32_t row0, uint32_t c2, uint32_t c3,
                                            uint32_t k0, uint32_t k1, int rounds,
                                            uint32_t out[4][PHILOX_SIMD_LANES]) {
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i c[4] = {
      _mm256_set1_epi32((int)q),
      _mm256_add_epi32(_mm256_set1_epi32((int)row0), lanes),
      _mm256_set1_epi32((int)c2),
      _mm256_set1_epi32((int)c3),
  };
  philox_rounds_avx2(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) _mm256_storeu_si256((__m256i*)out[e], c[e]);
}

static inline int philox_blocks_lemire(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES]) {
  const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i c[4] = {
      _mm256_add_epi32(_mm256_set1_epi32((int)q), lanes),
      _mm256_set1_epi32((int)replicate),
      _mm256_set1_epi32((int)group),
      _mm256_setzero_si256(),
  };
  philox_rounds_avx2(c, k0, k1, PHILOX_DEFAULT_ROUNDS);
  const __m256i vbound = _mm256_set1_epi32((int)bound);
  const __m256i sign = _mm256_set1_epi32((int)0x80000000u);
  const __m256i vthresh_s = _mm256_xor_si256(_mm256_set1_epi32((int)threshold), sign);
  __m256i rejected = _mm256_setzero_si256();
  for (int e = 0; e < 4; ++e) {
    __m256i hi, lo;
    mulhilo_avx2(c[e], vbound, &hi, &lo);
    rejected = _mm256_or_si256(rejected, _mm256_cmpgt_epi32(vthresh_s, _mm256_xor_si256(lo, sign)));
    _mm256_storeu_si256((__m256i*)idx[e], hi);
  }
  return _mm256_movemask_epi8(rejected) != 0;
}

#elif defined(GB_PHILOX_NEON)

/* High and low 32-bit words of a * b across 4 lanes via umull + umull2 + uzp1/uzp2. */
static inline void mulhilo_neon(uint32x4_t a, uint32x4_t b, uint32x4_t* hi, uint32x4_t* lo) {
  uint32x4_t p_lo = vreinterpretq_u32_u64(vmull_u32(vget_low_u32(a), vget_low_u32(b)));
  uint32x4_t p_hi = vreinterpretq_u32_u64(vmull_high_u32(a, b));
  *lo = vuzp1q_u32(p_lo, p_hi);
  *hi = vuzp2q_u32(p_lo, p_hi);
}

static inline void philox_step_neon(uint32x4_t c[4], uint32x4_t m0, uint32x4_t m1,
                                    uint32_t k0, uint32_t k1) {
  uint32x4_t hi0, lo0, hi1, lo1;
  mulhilo_neon(c[0], m0, &hi0, &lo0);
  mulhilo_neon(c[2], m1, &hi1, &lo1);
  c[0] = veorq_u32(veorq_u32(hi1, c[1]), vdupq_n_u32(k0));
  c[2] = veorq_u32(veorq_u32(hi0, c[3]), vdupq_n_u32(k1));
  c[1] = lo1;
  c[3] = lo0;
}

static inline void philox_rounds_neon(uint32x4_t c[4], uint32_t k0, uint32_t k1, int rounds) {
  const uint32x4_t m0 = vdupq_n_u32(PHILOX_M0);
  const uint32x4_t m1 = vdupq_n_u32(PHILOX_M1);
  if (rounds == 10) {
    philox_step_neon(c, m0, m1, k0 + 0u * PHILOX_W0, k1 + 0u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 1u * PHILOX_W0, k1 + 1u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 2u * PHILOX_W0, k1 + 2u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 3u * PHILOX_W0, k1 + 3u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 4u * PHILOX_W0, k1 + 4u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 5u * PHILOX_W0, k1 + 5u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 6u * PHILOX_W0, k1 + 6u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 7u * PHILOX_W0, k1 + 7u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 8u * PHILOX_W0, k1 + 8u * PHILOX_W1);
    philox_step_neon(c, m0, m1, k0 + 9u * PHILOX_W0, k1 + 9u * PHILOX_W1);
    return;
  }
  for (int round = 0; round < rounds; ++round) {
    philox_step_neon(c, m0, m1, k0, k1);
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
}

/* Register-only NEON Philox4x32-10 + Lemire (avoids stack store-to-load forwarding stalls). */
static inline int philox_blocks_lemire_neon_reg(uint32_t q, uint32_t replicate, uint32_t group,
                                                uint32_t bound, uint32_t threshold, uint32_t k0,
                                                uint32_t k1, uint32x4_t hi_out[4]) {
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  uint32x4_t c[4] = {
      vaddq_u32(vdupq_n_u32(q), vld1q_u32(k_lanes)),
      vdupq_n_u32(replicate),
      vdupq_n_u32(group),
      vdupq_n_u32(0u),
  };
  philox_rounds_neon(c, k0, k1, PHILOX_DEFAULT_ROUNDS);
  const uint32x4_t vbound = vdupq_n_u32(bound);
  uint32x4_t lo0, lo1, lo2, lo3;
  mulhilo_neon(c[0], vbound, &hi_out[0], &lo0);
  mulhilo_neon(c[1], vbound, &hi_out[1], &lo1);
  mulhilo_neon(c[2], vbound, &hi_out[2], &lo2);
  mulhilo_neon(c[3], vbound, &hi_out[3], &lo3);
  uint32x4_t min_lo = vminq_u32(vminq_u32(lo0, lo1), vminq_u32(lo2, lo3));
  return vminvq_u32(min_lo) < threshold;
}

static inline void philox_rounds_lanes(uint32_t q, uint32_t c1, uint32_t c2, uint32_t c3,
                                       uint32_t k0, uint32_t k1, int rounds,
                                       uint32_t out[4][PHILOX_SIMD_LANES]) {
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  uint32x4_t c[4] = {
      vaddq_u32(vdupq_n_u32(q), vld1q_u32(k_lanes)),
      vdupq_n_u32(c1),
      vdupq_n_u32(c2),
      vdupq_n_u32(c3),
  };
  philox_rounds_neon(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) vst1q_u32(out[e], c[e]);
}

static inline void philox_rounds_lanes_rows(uint32_t q, uint32_t row0, uint32_t c2, uint32_t c3,
                                            uint32_t k0, uint32_t k1, int rounds,
                                            uint32_t out[4][PHILOX_SIMD_LANES]) {
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  uint32x4_t c[4] = {
      vdupq_n_u32(q),
      vaddq_u32(vdupq_n_u32(row0), vld1q_u32(k_lanes)),
      vdupq_n_u32(c2),
      vdupq_n_u32(c3),
  };
  philox_rounds_neon(c, k0, k1, rounds);
  for (int e = 0; e < 4; ++e) vst1q_u32(out[e], c[e]);
}

static inline int philox_blocks_lemire(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES]) {
  static const uint32_t k_lanes[4] = {0u, 1u, 2u, 3u};
  uint32x4_t c[4] = {
      vaddq_u32(vdupq_n_u32(q), vld1q_u32(k_lanes)),
      vdupq_n_u32(replicate),
      vdupq_n_u32(group),
      vdupq_n_u32(0u),
  };
  philox_rounds_neon(c, k0, k1, PHILOX_DEFAULT_ROUNDS);
  const uint32x4_t vbound = vdupq_n_u32(bound);
  const uint32x4_t vthresh = vdupq_n_u32(threshold);
  uint32x4_t rejected = vdupq_n_u32(0u);
  for (int e = 0; e < 4; ++e) {
    uint32x4_t hi, lo;
    mulhilo_neon(c[e], vbound, &hi, &lo);
    rejected = vorrq_u32(rejected, vcltq_u32(lo, vthresh));
    vst1q_u32(idx[e], hi);
  }
  return vmaxvq_u32(rejected) != 0u;
}

#else

/* Portable 4-lane scalar fallback (compact register footprint, zero stack bloat). */
static inline void philox_rounds_lanes(uint32_t q, uint32_t c1, uint32_t c2, uint32_t c3,
                                       uint32_t k0, uint32_t k1, int rounds,
                                       uint32_t out[4][PHILOX_SIMD_LANES]) {
  for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
    uint32_t c[4] = {q + (uint32_t)l, c1, c2, c3};
    philox_rounds(c, k0, k1, rounds);
    for (int e = 0; e < 4; ++e) out[e][l] = c[e];
  }
}

static inline void philox_rounds_lanes_rows(uint32_t q, uint32_t row0, uint32_t c2, uint32_t c3,
                                            uint32_t k0, uint32_t k1, int rounds,
                                            uint32_t out[4][PHILOX_SIMD_LANES]) {
  for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
    uint32_t c[4] = {q, row0 + (uint32_t)l, c2, c3};
    philox_rounds(c, k0, k1, rounds);
    for (int e = 0; e < 4; ++e) out[e][l] = c[e];
  }
}

static inline int philox_blocks_lemire(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES]) {
  uint32_t c[4][PHILOX_SIMD_LANES];
  philox_rounds_lanes(q, replicate, group, 0u, k0, k1, PHILOX_DEFAULT_ROUNDS, c);
  uint32_t rejected = 0u;
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      uint64_t product = (uint64_t)c[e][l] * bound;
      idx[e][l] = (uint32_t)(product >> 32);
      rejected |= (uint32_t)((uint32_t)product < threshold);
    }
  }
  return rejected != 0u;
}

#endif

/*
 * Generate 4 * PHILOX_SIMD_LANES exact Lemire-bounded draws across SIMD lanes,
 * safely retrying any rare rejection via a local 4-word buffer, and optionally
 * scattering recorded draws into `kept`.
 */
static inline void philox_draw_simd(uint32_t q, uint32_t replicate, uint32_t group,
                                    uint32_t bound, uint32_t threshold, uint32_t k0,
                                    uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES],
                                    uint32_t* kept) {
  if (philox_blocks_lemire(q, replicate, group, bound, threshold, k0, k1, idx)) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      uint32_t tmp[4];
      scalar_block(q + (uint32_t)l, 4, replicate, group, bound, threshold, k0, k1, tmp);
      for (int e = 0; e < 4; ++e) idx[e][l] = tmp[e];
    }
  }
  if (kept) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      uint64_t dst = 4ULL * (uint64_t)(q + (uint32_t)l);
      kept[dst + 0ULL] = idx[0][l];
      kept[dst + 1ULL] = idx[1][l];
      kept[dst + 2ULL] = idx[2][l];
      kept[dst + 3ULL] = idx[3][l];
    }
  }
}

/* Backwards-compatible alias for philox_draw_simd. */
static inline void philox_draw_64_simd(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES],
                                       uint32_t* kept) {
  philox_draw_simd(q, replicate, group, bound, threshold, k0, k1, idx, kept);
}

#endif /* GPU_BOOTSTRAP_PHILOX_CPU_H */
