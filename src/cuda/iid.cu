/*
 * CUDA kernels and native C host API for i.i.d. multinomial (plain/unrolled,
 * global/shared) and Poisson(1) bootstrap moments over R datasets of n observations
 * with C = 1 or 2 columns.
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
 * One 32-lane warp per replicate (r, b), blockDim.x / 32 replicates per block.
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

#ifndef __CUDACC_RTC__

#include "gpu_bootstrap.h"

#include <cuda_runtime.h>

extern "C" int gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C,
                                   uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                   uint32_t record, int variant, uint32_t block_size,
                                   float* out, uint32_t* index, double* kernel_ms) {
  if (!F || !out || R == 0 || n == 0 || B == 0 || (C != 1 && C != 2)) return GB_ERR_INVALID_ARG;
  if (block_size == 0) block_size = 256u;
  if (block_size % 32u != 0) return GB_ERR_INVALID_ARG;

  if (record > B) record = B;
  bool rec = (record > 0 && index != NULL);
  uint32_t K = (C == 2) ? 5u : 1u;
  bool shared = (variant == GB_CUDA_IID_PLAIN_SHARED || variant == GB_CUDA_IID_UNROLLED_SHARED);
  size_t smem = shared ? (size_t)C * (size_t)n * sizeof(float) : 0u;

  size_t f_bytes = (size_t)R * (size_t)n * (size_t)C * sizeof(float);
  size_t out_bytes = (size_t)R * (size_t)B * (size_t)K * sizeof(float);
  size_t idx_bytes = rec ? (size_t)R * (size_t)record * (size_t)n * sizeof(unsigned) : sizeof(unsigned);

  float *d_F = NULL, *d_out = NULL;
  unsigned* d_index = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;
  int status = GB_OK;

  if (cudaMalloc(&d_F, f_bytes) != cudaSuccess || cudaMalloc(&d_out, out_bytes) != cudaSuccess ||
      cudaMalloc(&d_index, idx_bytes) != cudaSuccess) {
    status = GB_ERR_ALLOC;
    goto cleanup;
  }
  if (cudaMemcpy(d_F, F, f_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

  {
    unsigned warps = block_size / 32u;
    dim3 grid((B + warps - 1u) / warps, R);
    cudaEventRecord(ev_start, 0);

#define DISPATCH_IID(FN) FN<<<grid, block_size, smem>>>(d_F, n, B, start, k0, k1, record, d_out, d_index)
    if (C == 2) {
      if (variant == GB_CUDA_IID_PLAIN_GLOBAL) {
        if (rec) DISPATCH_IID(iid_pairs_plain_global_record); else DISPATCH_IID(iid_pairs_plain_global);
      } else if (variant == GB_CUDA_IID_PLAIN_SHARED) {
        if (rec) DISPATCH_IID(iid_pairs_plain_shared_record); else DISPATCH_IID(iid_pairs_plain_shared);
      } else if (variant == GB_CUDA_IID_UNROLLED_GLOBAL) {
        if (rec) DISPATCH_IID(iid_pairs_unrolled_global_record); else DISPATCH_IID(iid_pairs_unrolled_global);
      } else {
        if (rec) DISPATCH_IID(iid_pairs_unrolled_shared_record); else DISPATCH_IID(iid_pairs_unrolled_shared);
      }
    } else {
      if (variant == GB_CUDA_IID_PLAIN_GLOBAL) {
        if (rec) DISPATCH_IID(iid_mean_plain_global_record); else DISPATCH_IID(iid_mean_plain_global);
      } else if (variant == GB_CUDA_IID_PLAIN_SHARED) {
        if (rec) DISPATCH_IID(iid_mean_plain_shared_record); else DISPATCH_IID(iid_mean_plain_shared);
      } else if (variant == GB_CUDA_IID_UNROLLED_GLOBAL) {
        if (rec) DISPATCH_IID(iid_mean_unrolled_global_record); else DISPATCH_IID(iid_mean_unrolled_global);
      } else {
        if (rec) DISPATCH_IID(iid_mean_unrolled_shared_record); else DISPATCH_IID(iid_mean_unrolled_shared);
      }
    }
#undef DISPATCH_IID

    cudaEventRecord(ev_stop, 0);
  }

  if (cudaGetLastError() != cudaSuccess || cudaEventSynchronize(ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }
  if (kernel_ms) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    *kernel_ms = (double)ms;
  }
  if (cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }
  if (rec && cudaMemcpy(index, d_index, idx_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

cleanup:
  if (ev_start) cudaEventDestroy(ev_start);
  if (ev_stop) cudaEventDestroy(ev_stop);
  cudaFree(d_F);
  cudaFree(d_out);
  cudaFree(d_index);
  return status;
}

extern "C" int gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C,
                                   uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                   uint32_t block_size, float* out, double* kernel_ms) {
  if (!F || !out || R == 0 || n == 0 || B == 0 || (C != 1 && C != 2) || (start % 4u != 0)) {
    return GB_ERR_INVALID_ARG;
  }
  if (block_size == 0) block_size = 256u;
  if (block_size % 32u != 0) return GB_ERR_INVALID_ARG;

  uint32_t K = (C == 2) ? 6u : 2u;
  size_t f_bytes = (size_t)R * (size_t)n * (size_t)C * sizeof(float);
  size_t out_bytes = (size_t)R * (size_t)B * (size_t)K * sizeof(float);

  float *d_F = NULL, *d_out = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;
  int status = GB_OK;

  if (cudaMalloc(&d_F, f_bytes) != cudaSuccess || cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
    status = GB_ERR_ALLOC;
    goto cleanup;
  }
  if (cudaMemcpy(d_F, F, f_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

  {
    unsigned groups = (B + 3u) / 4u;
    unsigned warps = block_size / 32u;
    dim3 grid((groups + warps - 1u) / warps, R);
    cudaEventRecord(ev_start, 0);
    if (C == 2) {
      iid_pairs_poisson<<<grid, block_size>>>(d_F, n, B, start, k0, k1, d_out);
    } else {
      iid_mean_poisson<<<grid, block_size>>>(d_F, n, B, start, k0, k1, d_out);
    }
    cudaEventRecord(ev_stop, 0);
  }

  if (cudaGetLastError() != cudaSuccess || cudaEventSynchronize(ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }
  if (kernel_ms) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    *kernel_ms = (double)ms;
  }
  if (cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

cleanup:
  if (ev_start) cudaEventDestroy(ev_start);
  if (ev_stop) cudaEventDestroy(ev_stop);
  cudaFree(d_F);
  cudaFree(d_out);
  return status;
}

#endif /* __CUDACC_RTC__ */
