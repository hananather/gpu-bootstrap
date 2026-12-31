/*
 * CUDA kernels and native C host API for the stratified Rao-Wu survey bootstrap.
 *
 * Kernels:
 *   - rao_wu_philox             ("block"): one thread block per replicate
 *   - rao_wu_philox_warp        ("warp"):  one 32-lane warp per replicate
 *   - rao_wu_philox_warp_shared ("warp_shared"): stages ytilde in shared memory
 *
 * Host runtime wrappers (under #ifndef __CUDACC_RTC__) compile directly with nvcc
 * with zero Python dependency, including resident CUDA Graph execution.
 */

#include "philox_cuda.cuh"

/*
 * Thread t of the T threads collaborating on replicate b computes its partial
 * contribution to t*_b - t. cfg holds [H, start, k0, k1, n - H, record, B].
 */
__device__ __forceinline__ float thread_sum(const float* y, const unsigned* offset,
                                            const float* scale, const unsigned* cfg,
                                            unsigned b, unsigned t, unsigned T,
                                            unsigned* index) {
  unsigned H = cfg[0], replicate = cfg[1] + b, draws = cfg[4];
  bool record = b < cfg[5];
  uint2 key = make_uint2(cfg[2], cfg[3]);
  float acc = 0.0f;
  for (unsigned h = 0; h < H; ++h) {
    unsigned first = offset[h], n_h = offset[h + 1] - first;
    if (n_h < 2) continue;
    unsigned m = n_h - 1, threshold = (0u - n_h) % n_h; /* (2^32 - n_h) mod n_h */
    float part = 0.0f;
    for (unsigned q = t; 4 * q < m; q += T) {
      uint4 words = philox(make_uint4(q, replicate, h, 0u), key);
      for (unsigned e = 0; e < 4 && 4 * q + e < m; ++e) {
        unsigned long long product = (unsigned long long)philox_word(words, e) * n_h;
        for (unsigned r = 1; (unsigned)product < threshold; ++r) {
          product =
              (unsigned long long)philox_word(philox(make_uint4(q, replicate, h, r), key), e) * n_h;
        }
        unsigned i = (unsigned)(product >> 32);
        part += y[first + i];
        if (record) index[b * draws + first - h + 4 * q + e] = i;
      }
    }
    acc += scale[h] * part;
  }
  return acc;
}

extern "C" __global__ void rao_wu_philox(const float* y, const unsigned* offset,
                                         const float* scale, const unsigned* cfg,
                                         float* out, unsigned* index) {
  unsigned b = blockIdx.x, t = threadIdx.x, T = blockDim.x, lane = t % 32, group = t / 32;
  float acc = warp_sum(thread_sum(y, offset, scale, cfg, b, t, T, index));
  __shared__ float partial[32];
  if (lane == 0) partial[group] = acc;
  __syncthreads();
  if (group == 0) {
    acc = warp_sum(lane < (T + 31) / 32 ? partial[lane] : 0.0f);
    if (lane == 0) out[b] = acc;
  }
}

extern "C" __global__ void rao_wu_philox_warp(const float* y, const unsigned* offset,
                                              const float* scale, const unsigned* cfg,
                                              float* out, unsigned* index) {
  unsigned lane = threadIdx.x % 32;
  unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= cfg[6]) return;
  float acc = warp_sum(thread_sum(y, offset, scale, cfg, b, lane, 32, index));
  if (lane == 0) out[b] = acc;
}

extern "C" __global__ void rao_wu_philox_warp_shared(const float* y, const unsigned* offset,
                                                     const float* scale, const unsigned* cfg,
                                                     float* out, unsigned* index) {
  extern __shared__ float ys[];
  for (unsigned i = threadIdx.x; i < cfg[4] + cfg[0]; i += blockDim.x) ys[i] = y[i];
  __syncthreads();
  unsigned lane = threadIdx.x % 32;
  unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= cfg[6]) return;
  float acc = warp_sum(thread_sum(ys, offset, scale, cfg, b, lane, 32, index));
  if (lane == 0) out[b] = acc;
}

#ifndef __CUDACC_RTC__

#include "gpu_bootstrap.h"

#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>

static void launch_rao_wu_kernel(int variant, unsigned B, unsigned n, unsigned block_size,
                                 const float* d_y, const unsigned* d_offset, const float* d_scale,
                                 const unsigned* d_cfg, float* d_out, unsigned* d_index,
                                 cudaStream_t stream) {
  if (variant == GB_CUDA_RAO_WU_BLOCK) {
    rao_wu_philox<<<B, block_size, 0, stream>>>(d_y, d_offset, d_scale, d_cfg, d_out, d_index);
  } else {
    unsigned warps_per_block = block_size / 32u;
    unsigned grid = (B + warps_per_block - 1u) / warps_per_block;
    if (variant == GB_CUDA_RAO_WU_WARP) {
      rao_wu_philox_warp<<<grid, block_size, 0, stream>>>(d_y, d_offset, d_scale, d_cfg, d_out,
                                                          d_index);
    } else {
      size_t smem = (size_t)n * sizeof(float);
      rao_wu_philox_warp_shared<<<grid, block_size, smem, stream>>>(d_y, d_offset, d_scale, d_cfg,
                                                                    d_out, d_index);
    }
  }
}

extern "C" int gb_cuda_available(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
  return count > 0 ? 1 : 0;
}

extern "C" int gb_cuda_device_name(char* buf, int buf_len) {
  if (!buf || buf_len <= 0) return GB_ERR_INVALID_ARG;
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    buf[0] = '\0';
    return GB_ERR_NO_DEVICE;
  }
  strncpy(buf, prop.name, (size_t)(buf_len - 1));
  buf[buf_len - 1] = '\0';
  return GB_OK;
}

extern "C" int gb_cuda_rao_wu(const float* y, const uint32_t* offset, const float* scale,
                              uint32_t H, uint32_t B, uint32_t start, uint32_t k0, uint32_t k1,
                              uint32_t record, int variant, uint32_t block_size, float* out,
                              uint32_t* index, double* kernel_ms) {
  if (!y || !offset || !scale || !out || H == 0 || B == 0) return GB_ERR_INVALID_ARG;
  if (block_size == 0) block_size = (variant == GB_CUDA_RAO_WU_BLOCK) ? 128u : 256u;
  if (block_size % 32u != 0) return GB_ERR_INVALID_ARG;

  uint32_t n = offset[H];
  uint32_t draws = n - H;
  if (record > B) record = B;
  uint32_t cfg[7] = {H, start, k0, k1, draws, record, B};

  float *d_y = NULL, *d_scale = NULL, *d_out = NULL;
  unsigned *d_offset = NULL, *d_cfg = NULL, *d_index = NULL;
  cudaEvent_t ev_start = NULL, ev_stop = NULL;
  int status = GB_OK;

  size_t idx_count = (record > 0 && index != NULL) ? (size_t)record * (size_t)draws : 1u;

  if (cudaMalloc(&d_y, (size_t)n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_offset, (size_t)(H + 1) * sizeof(unsigned)) != cudaSuccess ||
      cudaMalloc(&d_scale, (size_t)H * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_cfg, 7u * sizeof(unsigned)) != cudaSuccess ||
      cudaMalloc(&d_out, (size_t)B * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_index, idx_count * sizeof(unsigned)) != cudaSuccess) {
    status = GB_ERR_ALLOC;
    goto cleanup;
  }

  if (cudaMemcpy(d_y, y, (size_t)n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_offset, offset, (size_t)(H + 1) * sizeof(unsigned), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(d_scale, scale, (size_t)H * sizeof(float), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(d_cfg, cfg, 7u * sizeof(unsigned), cudaMemcpyHostToDevice) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

  if (cudaEventCreate(&ev_start) != cudaSuccess || cudaEventCreate(&ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

  cudaEventRecord(ev_start, 0);
  launch_rao_wu_kernel(variant, B, n, block_size, d_y, d_offset, d_scale, d_cfg, d_out, d_index,
                       0);
  cudaEventRecord(ev_stop, 0);

  if (cudaGetLastError() != cudaSuccess || cudaEventSynchronize(ev_stop) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }

  if (kernel_ms) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    *kernel_ms = (double)ms;
  }

  if (cudaMemcpy(out, d_out, (size_t)B * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    status = GB_ERR_RUNTIME;
    goto cleanup;
  }
  if (record > 0 && index != NULL) {
    if (cudaMemcpy(index, d_index, idx_count * sizeof(unsigned), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      status = GB_ERR_RUNTIME;
      goto cleanup;
    }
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
  int variant;
  uint32_t block_size;
  int use_graph;
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t graph_exec;
  cudaEvent_t ev_start;
  cudaEvent_t ev_stop;
};

extern "C" int gb_cuda_rao_wu_create(const float* y, const uint32_t* offset, const float* scale,
                                     uint32_t H, uint32_t B, uint32_t start, uint32_t k0,
                                     uint32_t k1, int variant, uint32_t block_size, int use_graph,
                                     gb_cuda_rao_wu_handle_t** handle_out) {
  if (!y || !offset || !scale || !handle_out || H == 0 || B == 0) return GB_ERR_INVALID_ARG;
  if (block_size == 0) block_size = (variant == GB_CUDA_RAO_WU_BLOCK) ? 128u : 256u;
  if (block_size % 32u != 0) return GB_ERR_INVALID_ARG;

  gb_cuda_rao_wu_handle_t* h =
      (gb_cuda_rao_wu_handle_t*)calloc(1, sizeof(gb_cuda_rao_wu_handle_t));
  if (!h) return GB_ERR_ALLOC;

  h->n = offset[H];
  h->B = B;
  h->variant = variant;
  h->block_size = block_size;
  h->use_graph = use_graph ? 1 : 0;

  uint32_t cfg[7] = {H, start, k0, k1, h->n - H, 0u, B};

  if (cudaStreamCreate(&h->stream) != cudaSuccess ||
      cudaEventCreate(&h->ev_start) != cudaSuccess ||
      cudaEventCreate(&h->ev_stop) != cudaSuccess ||
      cudaMalloc(&h->d_y, (size_t)h->n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&h->d_offset, (size_t)(H + 1) * sizeof(unsigned)) != cudaSuccess ||
      cudaMalloc(&h->d_scale, (size_t)H * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&h->d_cfg, 7u * sizeof(unsigned)) != cudaSuccess ||
      cudaMalloc(&h->d_out, (size_t)B * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&h->d_index, sizeof(unsigned)) != cudaSuccess) {
    gb_cuda_rao_wu_destroy(h);
    return GB_ERR_ALLOC;
  }

  if (cudaMemcpy(h->d_y, y, (size_t)h->n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(h->d_offset, offset, (size_t)(H + 1) * sizeof(unsigned), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(h->d_scale, scale, (size_t)H * sizeof(float), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(h->d_cfg, cfg, 7u * sizeof(unsigned), cudaMemcpyHostToDevice) != cudaSuccess) {
    gb_cuda_rao_wu_destroy(h);
    return GB_ERR_RUNTIME;
  }

  if (h->use_graph) {
    if (cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
      gb_cuda_rao_wu_destroy(h);
      return GB_ERR_RUNTIME;
    }
    launch_rao_wu_kernel(h->variant, h->B, h->n, h->block_size, h->d_y, h->d_offset, h->d_scale,
                         h->d_cfg, h->d_out, h->d_index, h->stream);
    if (cudaStreamEndCapture(h->stream, &h->graph) != cudaSuccess) {
      gb_cuda_rao_wu_destroy(h);
      return GB_ERR_RUNTIME;
    }
#if CUDART_VERSION >= 12000
    cudaError_t inst = cudaGraphInstantiate(&h->graph_exec, h->graph, 0);
#else
    cudaError_t inst = cudaGraphInstantiate(&h->graph_exec, h->graph, NULL, NULL, 0);
#endif
    if (inst != cudaSuccess) {
      gb_cuda_rao_wu_destroy(h);
      return GB_ERR_RUNTIME;
    }
  }

  *handle_out = h;
  return GB_OK;
}

extern "C" int gb_cuda_rao_wu_run(gb_cuda_rao_wu_handle_t* h, float* out_host, double* kernel_ms) {
  if (!h) return GB_ERR_INVALID_ARG;
  cudaEventRecord(h->ev_start, h->stream);
  if (h->use_graph) {
    if (cudaGraphLaunch(h->graph_exec, h->stream) != cudaSuccess) return GB_ERR_RUNTIME;
  } else {
    launch_rao_wu_kernel(h->variant, h->B, h->n, h->block_size, h->d_y, h->d_offset, h->d_scale,
                         h->d_cfg, h->d_out, h->d_index, h->stream);
    if (cudaGetLastError() != cudaSuccess) return GB_ERR_RUNTIME;
  }
  cudaEventRecord(h->ev_stop, h->stream);
  if (cudaEventSynchronize(h->ev_stop) != cudaSuccess) return GB_ERR_RUNTIME;

  if (kernel_ms) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, h->ev_start, h->ev_stop);
    *kernel_ms = (double)ms;
  }
  if (out_host) {
    if (cudaMemcpy(out_host, h->d_out, (size_t)h->B * sizeof(float), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      return GB_ERR_RUNTIME;
    }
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

#endif /* __CUDACC_RTC__ */
