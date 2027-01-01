/*
 * CUDA kernels and native C host API for i.i.d. multinomial (plain/unrolled,
 * global/shared) and 16-bit Poisson(1) (8 replicates/warp) bootstrap moments over
 * R datasets of n observations with C = 1 or 2 columns.
 *
 * Note: For C == 2, device array F must be 8-byte aligned (guaranteed by cudaMalloc).
 */

#include "philox_cuda.cuh"

/* Lemire's exact bounded-integer rule for word w at slot e of Philox block q. */
__device__ __forceinline__ unsigned lemire(unsigned w, unsigned q, unsigned e, unsigned b,
                                           unsigned r, unsigned n, unsigned threshold, uint2 key) {
  unsigned long long product = (unsigned long long)w * n;
  for (unsigned t = 1u; (unsigned)product < threshold; ++t) {
    product = (unsigned long long)philox_word(philox(make_uint4(q, b, r, t), key), e) * n;
  }
  return (unsigned)(product >> 32);
}

/*
 * Out-of-line slow path for a 4-draw Philox block when any of the 4 words triggers
 * Lemire rejection (probability <= 4 * n / 2^32). Returning uint4 by value keeps
 * stack_bytes == 0 and lets the hot path combine all 4 checks into a single branch.
 */
__device__ __noinline__ uint4 retry_block(unsigned q, unsigned b, unsigned r, unsigned n,
                                          unsigned threshold, uint2 key) {
  uint4 w = philox(make_uint4(q, b, r, 0u), key);
  return make_uint4(lemire(w.x, q, 0u, b, r, n, threshold, key),
                    lemire(w.y, q, 1u, b, r, n, threshold, key),
                    lemire(w.z, q, 2u, b, r, n, threshold, key),
                    lemire(w.w, q, 3u, b, r, n, threshold, key));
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
 * SHARED stages dataset r in shared memory; UNROLLED processes 4 draws straight-line
 * with a single combined Lemire retry branch.
 */
template <int C, bool SHARED, bool UNROLLED, bool RECORD>
__device__ __forceinline__ void multinomial(const float* F, unsigned n, unsigned B,
                                            unsigned start, unsigned k0, unsigned k1,
                                            unsigned record, float* out, unsigned* index) {
  constexpr int K = C == 2 ? 5 : 1;
  extern __shared__ float staged[];
  unsigned r = blockIdx.y, lane = threadIdx.x % 32u;
  unsigned b = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
  const float* f = F + (size_t)r * (size_t)n * (size_t)C;
  if constexpr (SHARED) {
    for (unsigned k = threadIdx.x; k < (unsigned)C * n; k += blockDim.x) staged[k] = f[k];
    __syncthreads();
    f = staged;
  }
  if (b >= B) return;
  uint2 key = make_uint2(k0, k1);
  unsigned replicate = start + b, threshold = (0u - n) % n;
  bool kept = RECORD && b < record;
  unsigned* draws =
      kept ? (index + ((size_t)r * (size_t)record + (size_t)b) * (size_t)n) : nullptr;
  if constexpr (!RECORD) {
    (void)record;
    (void)index;
    (void)draws;
  }
  float s[K] = {};
  if constexpr (!UNROLLED) {
    for (unsigned q = lane; 4ull * q < (unsigned long long)n; q += 32u) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      for (unsigned e = 0u; e < 4u && 4ull * q + e < (unsigned long long)n; ++e) {
        unsigned i = lemire(philox_word(w, e), q, e, replicate, r, n, threshold, key);
        add_terms<C>(s, f, i);
        if constexpr (RECORD) {
          if (kept) draws[(size_t)4 * (size_t)q + (size_t)e] = i;
        }
      }
    }
  } else {
    unsigned nblocks = n / 4u;
    for (unsigned q = lane; q < nblocks; q += 32u) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      unsigned long long p[4] = {
          (unsigned long long)w.x * n,
          (unsigned long long)w.y * n,
          (unsigned long long)w.z * n,
          (unsigned long long)w.w * n,
      };
      unsigned i[4];
#pragma unroll
      for (unsigned e = 0u; e < 4u; ++e) i[e] = (unsigned)(p[e] >> 32);

      bool any_rej = ((unsigned)p[0] < threshold) | ((unsigned)p[1] < threshold) |
                     ((unsigned)p[2] < threshold) | ((unsigned)p[3] < threshold);
      if (__builtin_expect(any_rej, 0)) {
        uint4 fixed = retry_block(q, replicate, r, n, threshold, key);
        i[0] = fixed.x;
        i[1] = fixed.y;
        i[2] = fixed.z;
        i[3] = fixed.w;
      }

#pragma unroll
      for (unsigned e = 0u; e < 4u; ++e) add_terms<C>(s, f, i[e]);
      if constexpr (RECORD) {
        if (kept) {
          size_t base = (size_t)4 * (size_t)q;
#pragma unroll
          for (unsigned e = 0u; e < 4u; ++e) draws[base + (size_t)e] = i[e];
        }
      }
    }
    if (lane == nblocks % 32u && (n & 3u) != 0u) {
      uint4 w = philox(make_uint4(nblocks, replicate, r, 0u), key);
      unsigned rem = n & 3u;
      for (unsigned e = 0u; e < rem; ++e) {
        unsigned i = lemire(philox_word(w, e), nblocks, e, replicate, r, n, threshold, key);
        add_terms<C>(s, f, i);
        if constexpr (RECORD) {
          if (kept) draws[(size_t)4 * (size_t)nblocks + (size_t)e] = i;
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < K; ++c) {
    float v = warp_sum(s[c]);
    if (lane == 0u) out[((size_t)r * (size_t)B + (size_t)b) * (size_t)K + (size_t)c] = v;
  }
}

/*
 * Exact round(2^16 * F(k)) for k = 0..6 where F is the Poisson(1) CDF:
 *   CDF16 = {24109, 48219, 60273, 64292, 65296, 65497, 65531}
 * Branchless 3-step binary search maps u16 in [0, 65535] -> Poisson(1) weight in [0, 7].
 */
__device__ __forceinline__ float poisson16(unsigned u16) {
  constexpr unsigned CDF16[7] = {24109u, 48219u, 60273u, 64292u, 65296u, 65497u, 65531u};
  unsigned t1 = u16 >= CDF16[3];
  unsigned t2 = u16 >= (t1 ? CDF16[5] : CDF16[1]);
  unsigned t3 = u16 >= (t1 ? (t2 ? CDF16[6] : CDF16[4]) : (t2 ? CDF16[2] : CDF16[0]));
  return (float)((t1 << 2) | (t2 << 1) | t3);
}

/*
 * One warp per 8 replicates (8*g..8*g+7) using 16-bit 3-step binary search.
 * Halves Philox calls per draw and eliminates the branchy tail loop; requires start % 8 == 0.
 */
template <int C>
__device__ __forceinline__ void poisson(const float* F, unsigned n, unsigned B, unsigned start,
                                        unsigned k0, unsigned k1, float* out) {
  constexpr int K = C == 2 ? 6 : 2;
  unsigned r = blockIdx.y, lane = threadIdx.x % 32u;
  unsigned g = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
  if (8ull * g >= (unsigned long long)B) return;
  const float* f = F + (size_t)r * (size_t)n * (size_t)C;
  uint2 key = make_uint2(k0, k1);
  float s[8][K] = {};
  for (unsigned i = lane; i < n; i += 32u) {
    uint4 u = philox(make_uint4(i, start / 8u + g, r, 0u), key);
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
    unsigned words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float w0 = poisson16(words[q] & 0xFFFFu);
      float w1 = poisson16((words[q] >> 16) & 0xFFFFu);
      s[2 * q][0] += w0;
      s[2 * q + 1][0] += w1;
#pragma unroll
      for (int c = 1; c < K; ++c) {
        s[2 * q][c] += w0 * t[c - 1];
        s[2 * q + 1][c] += w1 * t[c - 1];
      }
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    size_t rep = (size_t)8 * (size_t)g + (size_t)e;
#pragma unroll
    for (int c = 0; c < K; ++c) {
      float v = warp_sum(s[e][c]);
      if (lane == 0u && rep < (size_t)B) {
        out[((size_t)r * (size_t)B + rep) * (size_t)K + (size_t)c] = v;
      }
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

#undef ENTRY
#undef MULTINOMIAL
#undef POISSON_KERNEL

#ifndef __CUDACC_RTC__

#include "gpu_bootstrap.h"

#include <cuda_runtime.h>

#define CUDA_TRY(expr, err_status)                                                         \
  do {                                                                                     \
    if ((expr) != cudaSuccess) {                                                           \
      status = (err_status);                                                               \
      goto cleanup;                                                                        \
    }                                                                                      \
  } while (0)

typedef void (*iid_kernel_fn)(const float*, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, float*, unsigned*);

static iid_kernel_fn select_iid_kernel(uint32_t C, gb_cuda_iid_variant_t variant, bool rec) {
  static const iid_kernel_fn table[2][4][2] = {
      {
          {iid_mean_plain_global, iid_mean_plain_global_record},
          {iid_mean_plain_shared, iid_mean_plain_shared_record},
          {iid_mean_unrolled_global, iid_mean_unrolled_global_record},
          {iid_mean_unrolled_shared, iid_mean_unrolled_shared_record},
      },
      {
          {iid_pairs_plain_global, iid_pairs_plain_global_record},
          {iid_pairs_plain_shared, iid_pairs_plain_shared_record},
          {iid_pairs_unrolled_global, iid_pairs_unrolled_global_record},
          {iid_pairs_unrolled_shared, iid_pairs_unrolled_shared_record},
      },
  };
  return table[C == 2 ? 1 : 0][(int)variant][rec ? 1 : 0];
}

static gb_status_t configure_iid_smem(const void* fn, size_t smem) {
  if (smem == 0) return GB_OK;
  int dev = 0, max_optin = 0;
  cudaFuncAttributes attr;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
          cudaSuccess ||
      cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    return GB_ERR_RUNTIME;
  }
  if ((size_t)max_optin <= attr.sharedSizeBytes) return GB_ERR_INVALID_ARG;
  size_t limit = (size_t)max_optin - attr.sharedSizeBytes;
  if (smem > limit) return GB_ERR_INVALID_ARG;
  if (smem > 49152u) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)limit) !=
        cudaSuccess) {
      return GB_ERR_RUNTIME;
    }
  }
  return GB_OK;
}

extern "C" gb_status_t gb_cuda_iid_moments(const float* F, uint32_t R, uint32_t n, uint32_t C,
                                           uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                           uint32_t record, gb_cuda_iid_variant_t variant,
                                           uint32_t block_size, float* out, uint32_t* index,
                                           double* kernel_ms) {
  if (!F || !out || R == 0 || R > 65535u || n == 0 || B == 0 || (C != 1 && C != 2)) {
    return GB_ERR_INVALID_ARG;
  }
  if (variant < GB_CUDA_IID_PLAIN_GLOBAL || variant > GB_CUDA_IID_UNROLLED_SHARED) {
    return GB_ERR_INVALID_ARG;
  }

  bool shared = (variant == GB_CUDA_IID_PLAIN_SHARED || variant == GB_CUDA_IID_UNROLLED_SHARED);
  size_t smem = shared ? (size_t)C * (size_t)n * sizeof(float) : 0u;
  /* Double SMEM-limited occupancy on Ampere/Hopper (e.g., 80 KB SMEM -> 2 CTAs/SM -> 50%). */
  if (block_size == 0) block_size = (smem > 49152u) ? 512u : 256u;
  if (block_size % 32u != 0 || block_size > 1024u) return GB_ERR_INVALID_ARG;
  if (!gb_cuda_available()) return GB_ERR_NO_DEVICE;

  if (record > B) record = B;
  bool rec = (record > 0 && index != NULL);
  uint32_t rec_eff = rec ? record : 0u;
  uint32_t K = (C == 2) ? 5u : 1u;

  iid_kernel_fn fn = select_iid_kernel(C, variant, rec);
  gb_status_t status = configure_iid_smem((const void*)fn, smem);
  if (status != GB_OK) return status;

  size_t f_bytes = (size_t)R * (size_t)n * (size_t)C * sizeof(float);
  size_t out_bytes = (size_t)R * (size_t)B * (size_t)K * sizeof(float);
  size_t idx_bytes =
      rec ? (size_t)R * (size_t)rec_eff * (size_t)n * sizeof(unsigned) : sizeof(unsigned);

  float *d_F = NULL, *d_out = NULL;
  unsigned* d_index = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;

  CUDA_TRY(cudaMalloc(&d_F, f_bytes), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_out, out_bytes), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_index, idx_bytes), GB_ERR_ALLOC);
  CUDA_TRY(cudaMemcpy(d_F, F, f_bytes, cudaMemcpyHostToDevice), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventCreate(&ev_start), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventCreate(&ev_stop), GB_ERR_RUNTIME);

  {
    uint64_t warps = (uint64_t)(block_size / 32u);
    uint64_t grid_x = ((uint64_t)B + warps - 1u) / warps;
    dim3 grid((unsigned)grid_x, R);
    CUDA_TRY(cudaEventRecord(ev_start, 0), GB_ERR_RUNTIME);
    fn<<<grid, block_size, smem>>>(d_F, n, B, start, k0, k1, rec_eff, d_out, d_index);
    CUDA_TRY(cudaGetLastError(), GB_ERR_RUNTIME);
    CUDA_TRY(cudaEventRecord(ev_stop, 0), GB_ERR_RUNTIME);
  }

  CUDA_TRY(cudaEventSynchronize(ev_stop), GB_ERR_RUNTIME);
  if (kernel_ms) {
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, ev_start, ev_stop), GB_ERR_RUNTIME);
    *kernel_ms = (double)ms;
  }
  CUDA_TRY(cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost), GB_ERR_RUNTIME);
  if (rec) {
    CUDA_TRY(cudaMemcpy(index, d_index, idx_bytes, cudaMemcpyDeviceToHost), GB_ERR_RUNTIME);
  }

cleanup:
  if (ev_start) cudaEventDestroy(ev_start);
  if (ev_stop) cudaEventDestroy(ev_stop);
  cudaFree(d_F);
  cudaFree(d_out);
  cudaFree(d_index);
  return status;
}

extern "C" gb_status_t gb_cuda_iid_poisson(const float* F, uint32_t R, uint32_t n, uint32_t C,
                                           uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                                           uint32_t block_size, float* out, double* kernel_ms) {
  if (!F || !out || R == 0 || R > 65535u || n == 0 || B == 0 || (C != 1 && C != 2) ||
      (start % 8u != 0u)) {
    return GB_ERR_INVALID_ARG;
  }
  if (block_size == 0) block_size = 256u;
  if (block_size % 32u != 0 || block_size > 1024u) return GB_ERR_INVALID_ARG;
  if (!gb_cuda_available()) return GB_ERR_NO_DEVICE;

  uint32_t K = (C == 2) ? 6u : 2u;
  size_t f_bytes = (size_t)R * (size_t)n * (size_t)C * sizeof(float);
  size_t out_bytes = (size_t)R * (size_t)B * (size_t)K * sizeof(float);

  float *d_F = NULL, *d_out = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;
  gb_status_t status = GB_OK;

  CUDA_TRY(cudaMalloc(&d_F, f_bytes), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_out, out_bytes), GB_ERR_ALLOC);
  CUDA_TRY(cudaMemcpy(d_F, F, f_bytes, cudaMemcpyHostToDevice), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventCreate(&ev_start), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventCreate(&ev_stop), GB_ERR_RUNTIME);

  {
    uint64_t groups = ((uint64_t)B + 7u) / 8u;
    uint64_t warps = (uint64_t)(block_size / 32u);
    uint64_t grid_x = (groups + warps - 1u) / warps;
    dim3 grid((unsigned)grid_x, R);
    CUDA_TRY(cudaEventRecord(ev_start, 0), GB_ERR_RUNTIME);
    if (C == 2) {
      iid_pairs_poisson<<<grid, block_size>>>(d_F, n, B, start, k0, k1, d_out);
    } else {
      iid_mean_poisson<<<grid, block_size>>>(d_F, n, B, start, k0, k1, d_out);
    }
    CUDA_TRY(cudaGetLastError(), GB_ERR_RUNTIME);
    CUDA_TRY(cudaEventRecord(ev_stop, 0), GB_ERR_RUNTIME);
  }

  CUDA_TRY(cudaEventSynchronize(ev_stop), GB_ERR_RUNTIME);
  if (kernel_ms) {
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, ev_start, ev_stop), GB_ERR_RUNTIME);
    *kernel_ms = (double)ms;
  }
  CUDA_TRY(cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost), GB_ERR_RUNTIME);

cleanup:
  if (ev_start) cudaEventDestroy(ev_start);
  if (ev_stop) cudaEventDestroy(ev_stop);
  cudaFree(d_F);
  cudaFree(d_out);
  return status;
}

#undef CUDA_TRY
#endif /* __CUDACC_RTC__ */
