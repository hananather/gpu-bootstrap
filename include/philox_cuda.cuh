/*
 * Shared CUDA device helpers: Philox4x32-10 PRNG and 32-lane warp reduction.
 *
 * Reference:
 *   Salmon et al. (2011), "Parallel Random Numbers: As Easy as 1, 2, 3", SC11.
 */

#ifndef GPU_BOOTSTRAP_PHILOX_CUDA_CUH
#define GPU_BOOTSTRAP_PHILOX_CUDA_CUH

__device__ inline uint4 philox(uint4 c, uint2 k) {
  for (int round = 0; round < 10; ++round) {
    unsigned hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    unsigned hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}

__device__ inline unsigned philox_word(uint4 c, unsigned e) {
  return e == 0 ? c.x : e == 1 ? c.y : e == 2 ? c.z : c.w;
}

__device__ inline float warp_sum(float v) {
  for (int o = 16; o > 0; o /= 2) {
    v += __shfl_down_sync(0xffffffffu, v, o);
  }
  return v; /* Sum arrives in lane 0. */
}

#endif /* GPU_BOOTSTRAP_PHILOX_CUDA_CUH */
