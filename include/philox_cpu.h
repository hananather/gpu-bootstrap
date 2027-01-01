/*
 * Shared CPU Philox4x32-r PRNG and Lemire bounded-integer rejection.
 *
 * References:
 *   Salmon et al. (2011), "Parallel Random Numbers: As Easy as 1, 2, 3", SC11.
 *   Lemire (2019), "Fast Random Integer Generation in an Interval", ACM TOMACS.
 */

#ifndef GPU_BOOTSTRAP_PHILOX_CPU_H
#define GPU_BOOTSTRAP_PHILOX_CPU_H

#include <stdint.h>

#define PHILOX_SIMD_LANES 16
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
#include <immintrin.h>

/* High and low 32-bit words of a * b across all 16 lanes using 64-bit vpmuludq. */
static inline void mulhilo_avx512(__m512i a, __m512i b, __m512i* hi, __m512i* lo) {
  __m512i even = _mm512_mul_epu32(a, b);
  __m512i odd = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
  *lo = _mm512_mask_blend_epi32(0xAAAA, even, _mm512_slli_epi64(odd, 32));
  *hi = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd);
}

/*
 * Generate 16 Philox blocks (64 draws) side-by-side in AVX-512 registers.
 * Writes indices into idx[e][l] and returns nonzero if any draw needs Lemire retry.
 */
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
  for (int round = 0; round < PHILOX_DEFAULT_ROUNDS; ++round) {
    __m512i hi0, lo0, hi1, lo1;
    mulhilo_avx512(c[0], _mm512_set1_epi32((int)PHILOX_M0), &hi0, &lo0);
    mulhilo_avx512(c[2], _mm512_set1_epi32((int)PHILOX_M1), &hi1, &lo1);
    c[0] = _mm512_xor_si512(_mm512_xor_si512(hi1, c[1]), _mm512_set1_epi32((int)k0));
    c[2] = _mm512_xor_si512(_mm512_xor_si512(hi0, c[3]), _mm512_set1_epi32((int)k1));
    c[1] = lo1;
    c[3] = lo0;
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
  __mmask16 rejected = 0;
  for (int e = 0; e < 4; ++e) {
    __m512i hi, lo;
    mulhilo_avx512(c[e], _mm512_set1_epi32((int)bound), &hi, &lo);
    rejected |= _mm512_cmplt_epu32_mask(lo, _mm512_set1_epi32((int)threshold));
    _mm512_storeu_si512(idx[e], hi);
  }
  return rejected != 0;
}

#else

/* Portable 16-lane fallback when compiling without AVX-512 (e.g. Apple Silicon / AVX2). */
static inline int philox_blocks_lemire(uint32_t q, uint32_t replicate, uint32_t group,
                                       uint32_t bound, uint32_t threshold, uint32_t k0,
                                       uint32_t k1, uint32_t idx[4][PHILOX_SIMD_LANES]) {
  uint32_t c[4][PHILOX_SIMD_LANES];
  uint32_t rejected = 0;
  for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
    c[0][l] = q + (uint32_t)l;
    c[1][l] = replicate;
    c[2][l] = group;
    c[3][l] = 0u;
  }
  for (int round = 0; round < PHILOX_DEFAULT_ROUNDS; ++round) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      uint64_t p0 = (uint64_t)PHILOX_M0 * c[0][l];
      uint64_t p1 = (uint64_t)PHILOX_M1 * c[2][l];
      uint32_t c0 = (uint32_t)(p1 >> 32) ^ c[1][l] ^ k0;
      uint32_t c2 = (uint32_t)(p0 >> 32) ^ c[3][l] ^ k1;
      c[0][l] = c0;
      c[1][l] = (uint32_t)p1;
      c[2][l] = c2;
      c[3][l] = (uint32_t)p0;
    }
    k0 += PHILOX_W0;
    k1 += PHILOX_W1;
  }
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
      uint64_t product = (uint64_t)c[e][l] * bound;
      idx[e][l] = (uint32_t)(product >> 32);
      rejected |= (uint32_t)product < threshold;
    }
  }
  return rejected != 0;
}

#endif

/*
 * Generate 64 exact Lemire-bounded draws across 16 SIMD lanes, safely retrying
 * any rare rejection via a local 4-word buffer (strict C11 bounds-safe), and
 * optionally scattering recorded draws into `kept`.
 */
static inline void philox_draw_64_simd(uint32_t q, uint32_t replicate, uint32_t group,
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
    for (int e = 0; e < 4; ++e) {
      for (int l = 0; l < PHILOX_SIMD_LANES; ++l) {
        kept[4ULL * (uint64_t)(q + (uint32_t)l) + (uint64_t)e] = idx[e][l];
      }
    }
  }
}

#endif /* GPU_BOOTSTRAP_PHILOX_CPU_H */
