/*
 * CUDA kernels and native C host API for the stratified Rao-Wu survey bootstrap.
 *
 * Kernels (each instantiated with RECORD=false for zero-overhead timing/production
 * and RECORD=true for draw verification):
 *   - rao_wu_philox[_record]             ("block"):       one thread block per replicate
 *   - rao_wu_philox_warp[_record]        ("warp"):        one 32-lane warp per replicate
 *   - rao_wu_philox_warp_shared[_record] ("warp_shared"): stages ytilde in shared memory
 *
 * The hot loop processes 4 draws straight-line per Philox4x32-10 call, merges all
 * four Lemire rejection checks into one branch, and keeps retries out of line so
 * SM90 SASS stays near ~22 instructions/draw with zero register spills.
 *
 * Host runtime wrappers (under #ifndef __CUDACC_RTC__) compile directly with nvcc
 * with zero Python dependency, including dynamic >48 KB shared memory opt-in and
 * resident CUDA Graph execution.
 */

#include "philox_cuda.cuh"

enum {
  CFG_H = 0,
  CFG_START = 1,
  CFG_K0 = 2,
  CFG_K1 = 3,
  CFG_DRAWS = 4,
  CFG_RECORD = 5,
  CFG_B = 6,
  CFG_LEN = 7,
};

/* Exact Lemire bounded-integer draw for a single lane word. */
__device__ __forceinline__ unsigned rao_wu_lemire_lane(unsigned w, unsigned q, unsigned e,
                                                       unsigned replicate, unsigned h,
                                                       unsigned n_h, unsigned threshold,
                                                       uint2 key) {
  unsigned long long product = (unsigned long long)w * n_h;
  for (unsigned r = 1u; (unsigned)product < threshold; ++r) {
    product =
        (unsigned long long)philox_word(philox(make_uint4(q, replicate, h, r), key), e) * n_h;
  }
  return (unsigned)(product >> 32);
}

/*
 * Out-of-line slow path for a 4-draw Philox block when any of the 4 words triggers
 * Lemire rejection (probability <= 4 * n_h / 2^32). Returning uint4 by value keeps
 * stack_bytes == 0 and avoids keeping hot-path products live across the branch.
 */
__device__ __noinline__ uint4 rao_wu_retry_block(unsigned q, unsigned replicate, unsigned h,
                                                 unsigned n_h, unsigned threshold, uint2 key) {
  uint4 words = philox(make_uint4(q, replicate, h, 0u), key);
  return make_uint4(rao_wu_lemire_lane(words.x, q, 0u, replicate, h, n_h, threshold, key),
                    rao_wu_lemire_lane(words.y, q, 1u, replicate, h, n_h, threshold, key),
                    rao_wu_lemire_lane(words.z, q, 2u, replicate, h, n_h, threshold, key),
                    rao_wu_lemire_lane(words.w, q, 3u, replicate, h, n_h, threshold, key));
}

/*
 * Thread t of the T threads collaborating on replicate b computes its partial
 * contribution to t*_b - t.
 */
template <bool RECORD>
__device__ __forceinline__ float thread_sum(const float* y, const unsigned* offset,
                                            const float* scale, const unsigned* cfg, unsigned b,
                                            unsigned t, unsigned T, unsigned* index) {
  unsigned H = cfg[CFG_H];
  unsigned replicate = cfg[CFG_START] + b;
  unsigned draws = cfg[CFG_DRAWS];
  bool kept = RECORD && (b < cfg[CFG_RECORD]);
  if constexpr (!RECORD) {
    (void)draws;
    (void)index;
  }
  uint2 key = make_uint2(cfg[CFG_K0], cfg[CFG_K1]);
  float acc = 0.0f;

  for (unsigned h = 0u; h < H; ++h) {
    unsigned first = offset[h];
    unsigned n_h = offset[h + 1u] - first;
    if (n_h < 2u) continue;
    unsigned m = n_h - 1u;
    unsigned threshold = (0u - n_h) % n_h; /* (2^32 - n_h) mod n_h */
    unsigned nblocks = m / 4u;
    const float* y_h = y + first;
    unsigned* idx_h =
        kept ? (index + (size_t)b * (size_t)draws + (size_t)(first - h)) : nullptr;
    float part = 0.0f;

    for (unsigned q = t; q < nblocks; q += T) {
      uint4 words = philox(make_uint4(q, replicate, h, 0u), key);
      unsigned long long p[4] = {
          (unsigned long long)words.x * n_h,
          (unsigned long long)words.y * n_h,
          (unsigned long long)words.z * n_h,
          (unsigned long long)words.w * n_h,
      };
      unsigned idx[4];
#pragma unroll
      for (unsigned e = 0u; e < 4u; ++e) idx[e] = (unsigned)(p[e] >> 32);

      bool any_rej = ((unsigned)p[0] < threshold) | ((unsigned)p[1] < threshold) |
                     ((unsigned)p[2] < threshold) | ((unsigned)p[3] < threshold);
      if (__builtin_expect(any_rej, 0)) {
        uint4 fixed = rao_wu_retry_block(q, replicate, h, n_h, threshold, key);
        idx[0] = fixed.x;
        idx[1] = fixed.y;
        idx[2] = fixed.z;
        idx[3] = fixed.w;
      }

#pragma unroll
      for (unsigned e = 0u; e < 4u; ++e) part += y_h[idx[e]];

      if constexpr (RECORD) {
        if (kept) {
          size_t base = (size_t)4 * (size_t)q;
#pragma unroll
          for (unsigned e = 0u; e < 4u; ++e) idx_h[base + (size_t)e] = idx[e];
        }
      }
    }

    if (t == (nblocks % T) && (m & 3u) != 0u) {
      uint4 words = philox(make_uint4(nblocks, replicate, h, 0u), key);
      unsigned rem = m & 3u;
      for (unsigned e = 0u; e < rem; ++e) {
        unsigned i =
            rao_wu_lemire_lane(philox_word(words, e), nblocks, e, replicate, h, n_h, threshold, key);
        part += y_h[i];
        if constexpr (RECORD) {
          if (kept) idx_h[(size_t)4 * (size_t)nblocks + (size_t)e] = i;
        }
      }
    }

    acc += scale[h] * part;
  }
  return acc;
}

template <bool RECORD>
__device__ __forceinline__ void rao_wu_block_impl(const float* y, const unsigned* offset,
                                                  const float* scale, const unsigned* cfg,
                                                  float* out, unsigned* index) {
  unsigned b = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t % 32u, group = t / 32u;
  float acc = warp_sum(thread_sum<RECORD>(y, offset, scale, cfg, b, t, T, index));
  __shared__ float partial[32];
  if (lane == 0u) partial[group] = acc;
  __syncthreads();
  if (group == 0u) {
    acc = warp_sum(lane < (T + 31u) / 32u ? partial[lane] : 0.0f);
    if (lane == 0u) out[b] = acc;
  }
}

template <bool RECORD>
__device__ __forceinline__ void rao_wu_warp_impl(const float* y, const unsigned* offset,
                                                 const float* scale, const unsigned* cfg,
                                                 float* out, unsigned* index) {
  unsigned lane = threadIdx.x % 32u;
  unsigned b = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
  if (b >= cfg[CFG_B]) return;
  float acc = warp_sum(thread_sum<RECORD>(y, offset, scale, cfg, b, lane, 32u, index));
  if (lane == 0u) out[b] = acc;
}

template <bool RECORD>
__device__ __forceinline__ void rao_wu_warp_shared_impl(const float* y, const unsigned* offset,
                                                        const float* scale, const unsigned* cfg,
                                                        float* out, unsigned* index) {
  extern __shared__ float ys[];
  unsigned n = cfg[CFG_DRAWS] + cfg[CFG_H];
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x) ys[i] = y[i];
  __syncthreads();
  unsigned lane = threadIdx.x % 32u;
  unsigned b = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
  if (b >= cfg[CFG_B]) return;
  float acc = warp_sum(thread_sum<RECORD>(ys, offset, scale, cfg, b, lane, 32u, index));
  if (lane == 0u) out[b] = acc;
}

#define RAO_WU_ENTRY(NAME, IMPL, REC)                                                       \
  extern "C" __global__ void NAME(const float* y, const unsigned* offset,                   \
                                  const float* scale, const unsigned* cfg, float* out,      \
                                  unsigned* index) {                                        \
    IMPL<REC>(y, offset, scale, cfg, out, index);                                           \
  }

RAO_WU_ENTRY(rao_wu_philox, rao_wu_block_impl, false)
RAO_WU_ENTRY(rao_wu_philox_record, rao_wu_block_impl, true)
RAO_WU_ENTRY(rao_wu_philox_warp, rao_wu_warp_impl, false)
RAO_WU_ENTRY(rao_wu_philox_warp_record, rao_wu_warp_impl, true)
RAO_WU_ENTRY(rao_wu_philox_warp_shared, rao_wu_warp_shared_impl, false)
RAO_WU_ENTRY(rao_wu_philox_warp_shared_record, rao_wu_warp_shared_impl, true)

#undef RAO_WU_ENTRY

#ifndef __CUDACC_RTC__

#include "gpu_bootstrap.h"

#include <cuda_runtime.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_TRY(expr, err_status)                                                         \
  do {                                                                                     \
    if ((expr) != cudaSuccess) {                                                           \
      status = (err_status);                                                               \
      goto cleanup;                                                                        \
    }                                                                                      \
  } while (0)

typedef void (*rao_wu_kernel_fn)(const float*, const unsigned*, const float*, const unsigned*,
                                 float*, unsigned*);

static rao_wu_kernel_fn select_rao_wu_kernel(gb_cuda_rao_wu_variant_t variant, bool rec) {
  static const rao_wu_kernel_fn table[3][2] = {
      {rao_wu_philox, rao_wu_philox_record},
      {rao_wu_philox_warp, rao_wu_philox_warp_record},
      {rao_wu_philox_warp_shared, rao_wu_philox_warp_shared_record},
  };
  return table[(int)variant][rec ? 1 : 0];
}

static gb_status_t configure_dynamic_smem(const void* fn, size_t smem) {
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

static gb_status_t validate_rao_wu_cuda(const float* ytilde, const uint32_t* offset,
                                        const float* scale, uint32_t H, uint32_t B,
                                        gb_cuda_rao_wu_variant_t variant, uint32_t* block_size_io,
                                        uint32_t* n_out) {
  if (!ytilde || !offset || !scale || H == 0 || B == 0) return GB_ERR_INVALID_ARG;
  if (variant < GB_CUDA_RAO_WU_BLOCK || variant > GB_CUDA_RAO_WU_WARP_SHARED) {
    return GB_ERR_INVALID_ARG;
  }
  if (variant == GB_CUDA_RAO_WU_BLOCK && B > 2147483647u) return GB_ERR_INVALID_ARG;
  if (offset[0] != 0) return GB_ERR_INVALID_ARG;
  for (uint32_t h = 0; h < H; ++h) {
    if (offset[h + 1] <= offset[h]) return GB_ERR_INVALID_ARG;
  }
  uint32_t n = offset[H];
  uint32_t bs = *block_size_io;
  if (bs == 0) {
    if (variant == GB_CUDA_RAO_WU_BLOCK) {
      bs = 128u;
    } else if (variant == GB_CUDA_RAO_WU_WARP_SHARED && (size_t)n * sizeof(float) > 49152u) {
      bs = 512u;
    } else {
      bs = 256u;
    }
  }
  if (bs % 32u != 0 || bs > 1024u) return GB_ERR_INVALID_ARG;
  *block_size_io = bs;
  *n_out = n;
  return GB_OK;
}

static cudaError_t launch_rao_wu_kernel(gb_cuda_rao_wu_variant_t variant, bool rec, uint32_t B,
                                        uint32_t n, uint32_t block_size, const float* d_y,
                                        const unsigned* d_offset, const float* d_scale,
                                        const unsigned* d_cfg, float* d_out, unsigned* d_index,
                                        cudaStream_t stream) {
  rao_wu_kernel_fn fn = select_rao_wu_kernel(variant, rec);
  if (variant == GB_CUDA_RAO_WU_BLOCK) {
    fn<<<B, block_size, 0, stream>>>(d_y, d_offset, d_scale, d_cfg, d_out, d_index);
  } else {
    uint64_t warps = (uint64_t)(block_size / 32u);
    uint64_t grid = ((uint64_t)B + warps - 1u) / warps;
    size_t smem = (variant == GB_CUDA_RAO_WU_WARP_SHARED) ? ((size_t)n * sizeof(float)) : 0u;
    fn<<<(unsigned)grid, block_size, smem, stream>>>(d_y, d_offset, d_scale, d_cfg, d_out, d_index);
  }
  return cudaGetLastError();
}

extern "C" int gb_cuda_available(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError(); /* Clear sticky error when no driver/GPU is present. */
    return 0;
  }
  return count > 0 ? 1 : 0;
}

extern "C" gb_status_t gb_cuda_device_name(char* buf, int buf_len) {
  if (!buf || buf_len <= 0) return GB_ERR_INVALID_ARG;
  int dev = 0;
  cudaDeviceProp prop;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    buf[0] = '\0';
    return GB_ERR_NO_DEVICE;
  }
  strncpy(buf, prop.name, (size_t)(buf_len - 1));
  buf[buf_len - 1] = '\0';
  return GB_OK;
}

extern "C" gb_status_t gb_cuda_rao_wu(const float* ytilde, const uint32_t* offset,
                                      const float* scale, uint32_t H, uint32_t B, uint32_t start,
                                      uint32_t k0, uint32_t k1, uint32_t record,
                                      gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                                      float* out, uint32_t* index, double* kernel_ms) {
  if (!out) return GB_ERR_INVALID_ARG;
  uint32_t n = 0;
  gb_status_t status = validate_rao_wu_cuda(ytilde, offset, scale, H, B, variant, &block_size, &n);
  if (status != GB_OK) return status;
  if (!gb_cuda_available()) return GB_ERR_NO_DEVICE;

  uint32_t draws = n - H;
  if (record > B) record = B;
  uint32_t rec_eff = (record > 0 && index != NULL && draws > 0) ? record : 0u;
  bool rec = rec_eff > 0u;

  if (variant == GB_CUDA_RAO_WU_WARP_SHARED) {
    rao_wu_kernel_fn fn = select_rao_wu_kernel(variant, rec);
    status = configure_dynamic_smem((const void*)fn, (size_t)n * sizeof(float));
    if (status != GB_OK) return status;
  }

  uint32_t cfg[CFG_LEN] = {H, start, k0, k1, draws, rec_eff, B};
  size_t idx_count = rec ? (size_t)rec_eff * (size_t)draws : 1u;

  float *d_y = NULL, *d_scale = NULL, *d_out = NULL;
  unsigned *d_offset = NULL, *d_cfg = NULL, *d_index = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;

  CUDA_TRY(cudaMalloc(&d_y, (size_t)n * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_offset, ((size_t)H + 1u) * sizeof(unsigned)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_scale, (size_t)H * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_cfg, CFG_LEN * sizeof(unsigned)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_out, (size_t)B * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&d_index, idx_count * sizeof(unsigned)), GB_ERR_ALLOC);

  CUDA_TRY(cudaMemcpy(d_y, ytilde, (size_t)n * sizeof(float), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(d_offset, offset, ((size_t)H + 1u) * sizeof(unsigned),
                      cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(d_scale, scale, (size_t)H * sizeof(float), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(d_cfg, cfg, CFG_LEN * sizeof(unsigned), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);

  CUDA_TRY(cudaEventCreate(&ev_start), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventCreate(&ev_stop), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventRecord(ev_start, 0), GB_ERR_RUNTIME);
  CUDA_TRY(launch_rao_wu_kernel(variant, rec, B, n, block_size, d_y, d_offset, d_scale, d_cfg,
                                d_out, d_index, 0),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventRecord(ev_stop, 0), GB_ERR_RUNTIME);
  CUDA_TRY(cudaEventSynchronize(ev_stop), GB_ERR_RUNTIME);

  if (kernel_ms) {
    float ms = 0.0f;
    CUDA_TRY(cudaEventElapsedTime(&ms, ev_start, ev_stop), GB_ERR_RUNTIME);
    *kernel_ms = (double)ms;
  }

  CUDA_TRY(cudaMemcpy(out, d_out, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost),
           GB_ERR_RUNTIME);
  if (rec) {
    CUDA_TRY(cudaMemcpy(index, d_index, idx_count * sizeof(unsigned), cudaMemcpyDeviceToHost),
             GB_ERR_RUNTIME);
  }

cleanup:
  if (ev_start) cudaEventDestroy(ev_start);
  if (ev_stop) cudaEventDestroy(ev_stop);
  cudaFree(d_y);
  cudaFree(d_offset);
  cudaFree(d_scale);
  cudaFree(d_cfg);
  cudaFree(d_out);
  cudaFree(d_index);
  return status;
}

struct gb_cuda_rao_wu_handle {
  float* d_y;
  unsigned* d_offset;
  float* d_scale;
  unsigned* d_cfg;
  float* d_out;
  unsigned* d_index;
  uint32_t n;
  uint32_t B;
  gb_cuda_rao_wu_variant_t variant;
  uint32_t block_size;
  int use_graph;
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t graph_exec;
  cudaEvent_t ev_start;
  cudaEvent_t ev_stop;
};

extern "C" gb_status_t gb_cuda_rao_wu_create(const float* ytilde, const uint32_t* offset,
                                             const float* scale, uint32_t H, uint32_t B,
                                             uint32_t start, uint32_t k0, uint32_t k1,
                                             gb_cuda_rao_wu_variant_t variant, uint32_t block_size,
                                             int use_graph, gb_cuda_rao_wu_handle_t** handle_out) {
  if (!handle_out) return GB_ERR_INVALID_ARG;
  *handle_out = NULL;

  uint32_t n = 0;
  gb_status_t status = validate_rao_wu_cuda(ytilde, offset, scale, H, B, variant, &block_size, &n);
  if (status != GB_OK) return status;
  if (!gb_cuda_available()) return GB_ERR_NO_DEVICE;

  if (variant == GB_CUDA_RAO_WU_WARP_SHARED) {
    status = configure_dynamic_smem((const void*)rao_wu_philox_warp_shared,
                                    (size_t)n * sizeof(float));
    if (status != GB_OK) return status;
  }

  gb_cuda_rao_wu_handle_t* h =
      (gb_cuda_rao_wu_handle_t*)calloc(1, sizeof(gb_cuda_rao_wu_handle_t));
  if (!h) return GB_ERR_ALLOC;

  h->n = n;
  h->B = B;
  h->variant = variant;
  h->block_size = block_size;
  h->use_graph = use_graph ? 1 : 0;

  uint32_t cfg[CFG_LEN] = {H, start, k0, k1, n - H, 0u, B};

  CUDA_TRY(cudaStreamCreate(&h->stream), GB_ERR_ALLOC);
  CUDA_TRY(cudaEventCreate(&h->ev_start), GB_ERR_ALLOC);
  CUDA_TRY(cudaEventCreate(&h->ev_stop), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_y, (size_t)h->n * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_offset, ((size_t)H + 1u) * sizeof(unsigned)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_scale, (size_t)H * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_cfg, CFG_LEN * sizeof(unsigned)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_out, (size_t)B * sizeof(float)), GB_ERR_ALLOC);
  CUDA_TRY(cudaMalloc(&h->d_index, sizeof(unsigned)), GB_ERR_ALLOC);

  CUDA_TRY(cudaMemcpy(h->d_y, ytilde, (size_t)h->n * sizeof(float), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(h->d_offset, offset, ((size_t)H + 1u) * sizeof(unsigned),
                      cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(h->d_scale, scale, (size_t)H * sizeof(float), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);
  CUDA_TRY(cudaMemcpy(h->d_cfg, cfg, CFG_LEN * sizeof(unsigned), cudaMemcpyHostToDevice),
           GB_ERR_RUNTIME);

  if (h->use_graph) {
    CUDA_TRY(cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeThreadLocal), GB_ERR_RUNTIME);
    cudaError_t launch_err = launch_rao_wu_kernel(h->variant, false, h->B, h->n, h->block_size,
                                                  h->d_y, h->d_offset, h->d_scale, h->d_cfg,
                                                  h->d_out, h->d_index, h->stream);
    cudaError_t end_err = cudaStreamEndCapture(h->stream, &h->graph);
    if (launch_err != cudaSuccess || end_err != cudaSuccess) {
      status = GB_ERR_RUNTIME;
      goto cleanup;
    }
#if CUDART_VERSION >= 12000
    CUDA_TRY(cudaGraphInstantiate(&h->graph_exec, h->graph, 0ULL), GB_ERR_RUNTIME);
#else
    CUDA_TRY(cudaGraphInstantiate(&h->graph_exec, h->graph, NULL, NULL, 0), GB_ERR_RUNTIME);
#endif
  }

  *handle_out = h;
  return GB_OK;

cleanup:
  gb_cuda_rao_wu_destroy(h);
  return status;
}

extern "C" gb_status_t gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* h, float* out_host,
                                          double* kernel_ms) {
  if (!h) return GB_ERR_INVALID_ARG;
  if (cudaEventRecord(h->ev_start, h->stream) != cudaSuccess) return GB_ERR_RUNTIME;
  if (h->use_graph) {
    if (cudaGraphLaunch(h->graph_exec, h->stream) != cudaSuccess) return GB_ERR_RUNTIME;
  } else {
    if (launch_rao_wu_kernel(h->variant, false, h->B, h->n, h->block_size, h->d_y, h->d_offset,
                             h->d_scale, h->d_cfg, h->d_out, h->d_index, h->stream) !=
        cudaSuccess) {
      return GB_ERR_RUNTIME;
    }
  }
  if (cudaEventRecord(h->ev_stop, h->stream) != cudaSuccess) return GB_ERR_RUNTIME;
  if (out_host) {
    if (cudaMemcpyAsync(out_host, h->d_out, (size_t)h->B * sizeof(float), cudaMemcpyDeviceToHost,
                        h->stream) != cudaSuccess) {
      return GB_ERR_RUNTIME;
    }
  }
  if (cudaStreamSynchronize(h->stream) != cudaSuccess) return GB_ERR_RUNTIME;
  if (kernel_ms) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, h->ev_start, h->ev_stop) != cudaSuccess) return GB_ERR_RUNTIME;
    *kernel_ms = (double)ms;
  }
  return GB_OK;
}

extern "C" void gb_cuda_rao_wu_destroy(gb_cuda_rao_wu_handle_t* h) {
  if (!h) return;
  if (h->graph_exec) cudaGraphExecDestroy(h->graph_exec);
  if (h->graph) cudaGraphDestroy(h->graph);
  if (h->ev_start) cudaEventDestroy(h->ev_start);
  if (h->ev_stop) cudaEventDestroy(h->ev_stop);
  if (h->stream) cudaStreamDestroy(h->stream);
  cudaFree(h->d_y);
  cudaFree(h->d_offset);
  cudaFree(h->d_scale);
  cudaFree(h->d_cfg);
  cudaFree(h->d_out);
  cudaFree(h->d_index);
  free(h);
}

#undef CUDA_TRY
#endif /* __CUDACC_RTC__ */
