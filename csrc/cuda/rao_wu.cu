/*
 * CUDA kernels for the stratified Rao-Wu survey bootstrap (block, warp, warp_shared).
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

/* "block": one block per replicate, reduced across warps via shared memory. */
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

/* "warp": one 32-lane warp per replicate, blockDim.x / 32 replicates per block. */
extern "C" __global__ void rao_wu_philox_warp(const float* y, const unsigned* offset,
                                              const float* scale, const unsigned* cfg,
                                              float* out, unsigned* index) {
  unsigned lane = threadIdx.x % 32;
  unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= cfg[6]) return;
  float acc = warp_sum(thread_sum(y, offset, scale, cfg, b, lane, 32, index));
  if (lane == 0) out[b] = acc;
}

/* "warp_shared": stage ytilde into shared memory once per block, then warp-reduce. */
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
