/*
 * CUDA kernels for i.i.d. multinomial (plain/unrolled, global/shared) and Poisson(1)
 * bootstrap moments over R datasets of n observations with C = 1 or 2 columns.
 */

#include "philox_cuda.cuh"

/* Lemire's exact bounded-integer rule for word w at slot e of Philox block q. */
__device__ __forceinline__ unsigned lemire(unsigned w, unsigned q, unsigned e, unsigned b,
                                           unsigned r, unsigned n, unsigned threshold,
                                           uint2 key) {
  unsigned long long product = (unsigned long long)w * n;
  for (unsigned t = 1; (unsigned)product < threshold; ++t) {
    product = (unsigned long long)philox_word(philox(make_uint4(q, b, r, t), key), e) * n;
  }
  return (unsigned)(product >> 32);
}

/* Rare rejection retry path kept out of line for the unrolled kernel. */
__device__ __noinline__ unsigned retry(unsigned q, unsigned e, unsigned b, unsigned r,
                                       unsigned n, unsigned threshold, uint2 key) {
  unsigned long long product;
  unsigned t = 0;
  do {
    product = (unsigned long long)philox_word(philox(make_uint4(q, b, r, ++t), key), e) * n;
  } while ((unsigned)product < threshold);
  return (unsigned)(product >> 32);
}

template <int C>
__device__ __forceinline__ void add_terms(float* s, const float* f, unsigned i) {
  if constexpr (C == 1) {
    s[0] += f[i];
  } else {
    float2 v = reinterpret_cast<const float2*>(f)[i];
    s[0] += v.x;
    s[1] += v.y;
    s[2] += v.x * v.x;
    s[3] += v.y * v.y;
    s[4] += v.x * v.y;
  }
}

/*
 * One 32-lane warp per replicate (r, b), 8 replicates per 256-thread block.
 * SHARED stages dataset r in shared memory; UNROLLED processes 4 draws straight-line.
 */
template <int C, bool SHARED, bool UNROLLED, bool RECORD>
__device__ __forceinline__ void multinomial(const float* F, unsigned n, unsigned B,
                                            unsigned start, unsigned k0, unsigned k1,
                                            unsigned record, float* out, unsigned* index) {
  constexpr int K = C == 2 ? 5 : 1;
  extern __shared__ float staged[];
  unsigned r = blockIdx.y, lane = threadIdx.x % 32;
  unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const float* f = F + (size_t)r * n * C;
  if (SHARED) {
    for (unsigned k = threadIdx.x; k < C * n; k += blockDim.x) staged[k] = f[k];
    __syncthreads();
    f = staged;
  }
  if (b >= B) return;
  uint2 key = make_uint2(k0, k1);
  unsigned replicate = start + b, threshold = (0u - n) % n;
  bool kept = RECORD && b < record;
  unsigned* draws = index + ((size_t)r * record + b) * n;
  float s[K] = {};
  if (!UNROLLED) {
    for (unsigned q = lane; 4 * q < n; q += 32) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      for (unsigned e = 0; e < 4 && 4 * q + e < n; ++e) {
        unsigned i = lemire(philox_word(w, e), q, e, replicate, r, n, threshold, key);
        add_terms<C>(s, f, i);
        if (kept) draws[4 * q + e] = i;
      }
    }
  } else {
    unsigned nblocks = n / 4;
    for (unsigned q = lane; q < nblocks; q += 32) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      unsigned i[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (unsigned e = 0; e < 4; ++e) {
        unsigned long long product = (unsigned long long)i[e] * n;
        i[e] = (unsigned)(product >> 32);
        if ((unsigned)product < threshold) i[e] = retry(q, e, replicate, r, n, threshold, key);
      }
#pragma unroll
      for (unsigned e = 0; e < 4; ++e) add_terms<C>(s, f, i[e]);
      if (kept) {
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) draws[4 * q + e] = i[e];
      }
    }
    if (lane == nblocks % 32 && 4 * nblocks < n) {
      uint4 w = philox(make_uint4(nblocks, replicate, r, 0u), key);
      for (unsigned e = 0; 4 * nblocks + e < n; ++e) {
        unsigned i = lemire(philox_word(w, e), nblocks, e, replicate, r, n, threshold, key);
        add_terms<C>(s, f, i);
        if (kept) draws[4 * nblocks + e] = i;
      }
    }
  }
#pragma unroll
  for (int c = 0; c < K; ++c) {
    float v = warp_sum(s[c]);
    if (lane == 0) out[((size_t)r * B + b) * K + c] = v;
  }
}

/* Exact floor(2^32 * F(k)) for k = 0..11, where F is the Poisson(1) CDF. */
static __constant__ unsigned POISSON[12] = {
    1580030168u, 3160060337u, 3950075421u, 4213413783u, 4279248373u, 4292415291u,
    4294609777u, 4294923276u, 4294962463u, 4294966817u, 4294967252u, 4294967292u,
};

__device__ __noinline__ unsigned poisson_tail(unsigned u) {
  unsigned w = 6;
  while (w < 12 && u >= POISSON[w]) ++w;
  return w;
}

__device__ __forceinline__ float poisson1(unsigned u) {
  unsigned w = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) w += u >= POISSON[k];
  return (float)(u >= POISSON[5] ? poisson_tail(u) : w);
}

/* One warp per 4 replicates (4*g..4*g+3); lanes read observations in sequential order. */
template <int C>
__device__ __forceinline__ void poisson(const float* F, unsigned n, unsigned B, unsigned start,
                                        unsigned k0, unsigned k1, float* out) {
  constexpr int K = C == 2 ? 6 : 2;
  unsigned r = blockIdx.y, lane = threadIdx.x % 32;
  unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (4 * g >= B) return;
  const float* f = F + (size_t)r * n * C;
  uint2 key = make_uint2(k0, k1);
  float s[4][K] = {};
  for (unsigned i = lane; i < n; i += 32) {
    uint4 u = philox(make_uint4(i, start / 4 + g, r, 0u), key);
    float w[4] = {poisson1(u.x), poisson1(u.y), poisson1(u.z), poisson1(u.w)};
    float t[K - 1];
    if constexpr (C == 1) {
      t[0] = f[i];
    } else {
      float2 v = reinterpret_cast<const float2*>(f)[i];
      t[0] = v.x;
      t[1] = v.y;
      t[2] = v.x * v.x;
      t[3] = v.y * v.y;
      t[4] = v.x * v.y;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s[e][0] += w[e];
#pragma unroll
      for (int c = 1; c < K; ++c) s[e][c] += w[e] * t[c - 1];
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
#pragma unroll
    for (int c = 0; c < K; ++c) {
      float v = warp_sum(s[e][c]);
      if (lane == 0 && 4 * g + e < B) out[((size_t)r * B + 4 * g + e) * K + c] = v;
    }
  }
}

#define ENTRY(C, NAME, SHARED, UNROLLED, RECORD)                                            \
  extern "C" __global__ void iid_##NAME(const float* F, unsigned n, unsigned B,             \
                                        unsigned start, unsigned k0, unsigned k1,           \
                                        unsigned record, float* out, unsigned* index) {     \
    multinomial<C, SHARED, UNROLLED, RECORD>(F, n, B, start, k0, k1, record, out, index);   \
  }
#define MULTINOMIAL(C, NAME, SHARED, UNROLLED)                                              \
  ENTRY(C, NAME, SHARED, UNROLLED, false) ENTRY(C, NAME##_record, SHARED, UNROLLED, true)
MULTINOMIAL(2, pairs_plain_global, false, false)
MULTINOMIAL(2, pairs_plain_shared, true, false)
MULTINOMIAL(2, pairs_unrolled_global, false, true)
MULTINOMIAL(2, pairs_unrolled_shared, true, true)
MULTINOMIAL(1, mean_plain_global, false, false)
MULTINOMIAL(1, mean_plain_shared, true, false)
MULTINOMIAL(1, mean_unrolled_global, false, true)
MULTINOMIAL(1, mean_unrolled_shared, true, true)

#define POISSON_KERNEL(C, NAME)                                                             \
  extern "C" __global__ void iid_##NAME(const float* F, unsigned n, unsigned B,             \
                                        unsigned start, unsigned k0, unsigned k1,           \
                                        float* out) {                                       \
    poisson<C>(F, n, B, start, k0, k1, out);                                                \
  }
POISSON_KERNEL(2, pairs_poisson)
POISSON_KERNEL(1, mean_poisson)
