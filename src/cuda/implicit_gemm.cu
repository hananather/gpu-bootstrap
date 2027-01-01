/*
 * Portable native CUDA matrix-free T = W Phi (implicit GEMM) backend.
 *
 * Features:
 *   - Uses standard <mma.h> (nvcuda::wmma 16x16x16 fp16 -> fp32 Tensor Core fragments)
 *     compiling cleanly across sm_75 (T4), sm_80 (A100), sm_86/sm_89 (L4/4090), and
 *     sm_90 (H100/H200) via nvcc with zero Triton or PyTorch dependency.
 *   - Clean scalar shared-memory fallback for __CUDA_ARCH__ < 700.
 *   - Exact 2D Philox4x32-r counter (q_offset + q, row0 + b, 0, 0) matching
 *     src/cpu/implicit_gemm.c and python/gpu_bootstrap/triton_gemm.py bit for bit
 *     across Poisson(1) 16-bit, Poisson(1) 32-bit, and Rademacher (+/-1, 128-wide
 *     tiles with zero wasted Philox bits).
 *   - Reuses each generated W tile across multiple K strips (up to 128 columns/CTA).
 *   - Device-side dynamic per-column scaling + fp16 (hi, lo) split + Neumaier
 *     compensated fp32 tile accumulation promoted to IEEE-754 float64 at epilogue,
 *     plus an exact float64 kernel path when opts->accum == GB_ACCUM_FP64.
 *   - Double-buffered 2-stream async sharding (pinned host staging + overlapping H2D
 *     and compute) when n exceeds the shard threshold, enabling out-of-core /
 *     billion-row datasets in constant VRAM with exact float64 shard reduction.
 */

#include "philox_cuda.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#ifndef __CUDACC_RTC__
#include <stdint.h>
#else
typedef signed char int8_t;
typedef unsigned long long uint64_t;
#endif

enum {
  GEMM_SCHEME_POISSON = 0,
  GEMM_SCHEME_RADEMACHER = 1,
};

/* Variable-round Philox4x32-r (fast unrolled paths for 10 and 7 rounds). */
__device__ __forceinline__ uint4 philox_r(uint4 c, uint2 k, int rounds) {
  if (rounds == 10) return philox(c, k);
  if (rounds == 7) {
#pragma unroll
    for (int round = 0; round < 7; ++round) {
      unsigned hi0 = __umulhi(GB_PHILOX_M0, c.x), lo0 = GB_PHILOX_M0 * c.x;
      unsigned hi1 = __umulhi(GB_PHILOX_M1, c.z), lo1 = GB_PHILOX_M1 * c.z;
      c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
      k.x += GB_PHILOX_W0;
      k.y += GB_PHILOX_W1;
    }
    return c;
  }
  for (int round = 0; round < rounds; ++round) {
    unsigned hi0 = __umulhi(GB_PHILOX_M0, c.x), lo0 = GB_PHILOX_M0 * c.x;
    unsigned hi1 = __umulhi(GB_PHILOX_M1, c.z), lo1 = GB_PHILOX_M1 * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += GB_PHILOX_W0;
    k.y += GB_PHILOX_W1;
  }
  return c;
}

/* Exact 31-bit Poisson(1) CDF inversion matching GB_CDF31 in implicit_gemm.c. */
__device__ __forceinline__ int gemm_poisson31(unsigned r) {
  int u = (int)(r >> 1);
  int w = 0;
  w += (u >= 790015084);
  w += (u >= 1580030169);
  w += (u >= 1975037711);
  w += (u >= 2106706892);
  w += (u >= 2139624187);
  w += (u >= 2146207646);
  w += (u >= 2147304889);
  w += (u >= 2147461638);
  w += (u >= 2147481232);
  return w;
}

/* Exact 16-bit 3-step binary search matching GB_CDF16 in implicit_gemm.c. */
__device__ __forceinline__ int gemm_poisson16(unsigned u16) {
  unsigned t1 = u16 >= 64292u;
  unsigned t2 = u16 >= (t1 ? 65497u : 48219u);
  unsigned t3 = u16 >= (t1 ? (t2 ? 65531u : 65296u) : (t2 ? 60273u : 24109u));
  return (int)((t1 << 2) | (t2 << 1) | t3);
}

/* Convert integer weight in [-1, 9] to half or int8_t. */
template <typename T>
__device__ __forceinline__ T cast_weight(int w);

template <>
__device__ __forceinline__ half cast_weight<half>(int w) {
  return __float2half((float)w);
}

template <>
__device__ __forceinline__ int8_t cast_weight<int8_t>(int w) {
  return (int8_t)w;
}

/*
 * Cooperatively generate a (64 x BN) weight tile in shared memory using 256 threads.
 *   - Rademacher (SCHEME == 1): BN = 128, 64 Philox calls total (0 wasted bits).
 *   - Poisson32  (BITS == 32):  BN = 64,  1024 Philox calls (4 per thread).
 *   - Poisson16  (BITS == 16):  BN = 64,  512 Philox calls (2 per thread).
 * Requires col0 % 128 == 0 and n0 % BN == 0.
 */
template <typename WT, int SCHEME, int BITS, int W_STRIDE>
__device__ __forceinline__ void generate_w_tile(WT* w_s, uint4* rad_words, unsigned tid,
                                                unsigned b_block_base, unsigned n0, unsigned n,
                                                uint64_t row0, uint64_t col0, uint2 key,
                                                int rounds) {
  if constexpr (SCHEME == GEMM_SCHEME_RADEMACHER) {
    unsigned q_val = (unsigned)((col0 + (uint64_t)n0) / 128ull);
    if (tid < 64u) {
      unsigned row = (unsigned)(row0 + (uint64_t)b_block_base + (uint64_t)tid);
      rad_words[tid] = philox_r(make_uint4(q_val, row, 0u, 0u), key, rounds);
    }
    __syncthreads();
    unsigned row_loc = tid >> 2;
    unsigned w_idx = tid & 3u;
    unsigned word = philox_word(rad_words[row_loc], w_idx);
    unsigned col_base = w_idx * 32u;
    WT* dst = w_s + row_loc * W_STRIDE + col_base;
#pragma unroll
    for (unsigned bit = 0u; bit < 32u; ++bit) {
      unsigned col = col_base + bit;
      int val = (n0 + col < n) ? (2 * (int)((word >> bit) & 1u) - 1) : 0;
      dst[bit] = cast_weight<WT>(val);
    }
  } else if constexpr (BITS == 32) {
    (void)rad_words;
    unsigned q_base = (unsigned)((col0 + (uint64_t)n0) / 4ull);
#pragma unroll
    for (unsigned step = 0u; step < 4u; ++step) {
      unsigned id = tid + step * 256u; /* 0..1023 -> 64 rows x 16 Philox blocks */
      unsigned row_loc = id >> 4;
      unsigned q_loc = id & 15u;
      unsigned row = (unsigned)(row0 + (uint64_t)b_block_base + (uint64_t)row_loc);
      uint4 c = philox_r(make_uint4(q_base + q_loc, row, 0u, 0u), key, rounds);
      unsigned col_base = q_loc * 4u;
      WT* dst = w_s + row_loc * W_STRIDE + col_base;
      dst[0] = cast_weight<WT>((n0 + col_base + 0u < n) ? gemm_poisson31(c.x) : 0);
      dst[1] = cast_weight<WT>((n0 + col_base + 1u < n) ? gemm_poisson31(c.y) : 0);
      dst[2] = cast_weight<WT>((n0 + col_base + 2u < n) ? gemm_poisson31(c.z) : 0);
      dst[3] = cast_weight<WT>((n0 + col_base + 3u < n) ? gemm_poisson31(c.w) : 0);
    }
  } else {
    (void)rad_words;
    unsigned q_base = (unsigned)((col0 + (uint64_t)n0) / 8ull);
#pragma unroll
    for (unsigned step = 0u; step < 2u; ++step) {
      unsigned id = tid + step * 256u; /* 0..511 -> 64 rows x 8 Philox blocks */
      unsigned row_loc = id >> 3;
      unsigned q_loc = id & 7u;
      unsigned row = (unsigned)(row0 + (uint64_t)b_block_base + (uint64_t)row_loc);
      uint4 c = philox_r(make_uint4(q_base + q_loc, row, 0u, 0u), key, rounds);
      unsigned col_base = q_loc * 8u;
      WT* dst = w_s + row_loc * W_STRIDE + col_base;
      unsigned ws[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
      for (unsigned e = 0u; e < 4u; ++e) {
        unsigned c0 = col_base + 2u * e;
        unsigned c1 = c0 + 1u;
        dst[2u * e + 0u] =
            cast_weight<WT>((n0 + c0 < n) ? gemm_poisson16(ws[e] & 0xFFFFu) : 0);
        dst[2u * e + 1u] =
            cast_weight<WT>((n0 + c1 < n) ? gemm_poisson16((ws[e] >> 16) & 0xFFFFu) : 0);
      }
    }
  }
}

/* Compute per-column max(|phi[:, c]|) ignoring non-finite values. */
extern "C" __global__ void gb_col_amax_kernel(const float* phi, unsigned n, unsigned k,
                                              float* col_scale_f32) {
  unsigned col = blockIdx.x;
  if (col >= k) return;
  float local_max = 0.0f;
  size_t stride = (size_t)gridDim.y * (size_t)blockDim.x;
  for (size_t row = (size_t)blockIdx.y * (size_t)blockDim.x + (size_t)threadIdx.x; row < (size_t)n;
       row += stride) {
    float v = fabsf(phi[row * (size_t)k + (size_t)col]);
    if (isfinite(v) && v > local_max) local_max = v;
  }

  unsigned lane = threadIdx.x & 31u;
  unsigned warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float other = __shfl_down_sync(0xffffffffu, local_max, offset);
    if (other > local_max) local_max = other;
  }
  __shared__ float warp_max[8];
  if (lane == 0u) warp_max[warp] = local_max;
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < (blockDim.x >> 5)) ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      float other = __shfl_down_sync(0xffffffffu, v, offset);
      if (other > v) v = other;
    }
    if (lane == 0u && v > 0.0f) {
      atomicMax(reinterpret_cast<int*>(&col_scale_f32[col]), __float_as_int(v));
    }
  }
}

/* Normalize phi by dynamic per-column max and split into fp16 (hi, lo) pairs. */
extern "C" __global__ void gb_split_fp16_kernel(const float* phi, unsigned n, unsigned k,
                                                const float* col_scale_f32, double* col_scale_f64,
                                                half* hi, half* lo) {
  size_t total = (size_t)n * (size_t)k;
  size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
  for (size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x; idx < total;
       idx += stride) {
    if (idx < (size_t)k) {
      float m = col_scale_f32[idx];
      col_scale_f64[idx] = (m > 0.0f) ? (double)m : 1.0;
    }
    unsigned col = (unsigned)(idx % (size_t)k);
    float m = col_scale_f32[col];
    double s = (m > 0.0f) ? (double)m : 1.0;
    double v = (double)phi[idx] / s;
    half h = __float2half_rn((float)v);
    half l = __float2half_rn((float)(v - (double)__half2float(h)));
    hi[idx] = h;
    lo[idx] = l;
  }
}

/*
 * Portable WMMA Tensor Core implicit GEMM kernel (256 threads = 8 warps per CTA).
 * Each CTA computes BM = 64 replicates across N_KSTRIPS * 64 output columns, reusing
 * each generated W tile across all N_KSTRIPS strips.
 */
template <int SCHEME, int BITS, int COMPENSATED, int N_KSTRIPS>
__global__ void gb_implicit_gemm_wmma_kernel(const half* hi, const half* lo,
                                             const double* col_scale, unsigned n, unsigned k,
                                             unsigned B, uint64_t row0, uint64_t col0, unsigned k0,
                                             unsigned k1, int rounds, int accumulate_into_out,
                                             double* out) {
  constexpr unsigned BN = (SCHEME == GEMM_SCHEME_RADEMACHER) ? 128u : 64u;
  constexpr unsigned SUBTILES = BN / 64u;
  constexpr int W_STRIDE = (SCHEME == GEMM_SCHEME_RADEMACHER) ? 136 : 72;
  constexpr int PHI_STRIDE = 72;

  extern __shared__ uint4 smem_vec[];
  unsigned char* smem_raw = reinterpret_cast<unsigned char*>(smem_vec);
  half* w_s = reinterpret_cast<half*>(smem_raw);
  half* phi_hi_s = w_s + 64 * W_STRIDE;
  half* phi_lo_s = phi_hi_s + 64 * PHI_STRIDE;
  uint4* rad_words = reinterpret_cast<uint4*>(phi_lo_s + 64 * PHI_STRIDE);

  unsigned tid = threadIdx.x;
  unsigned b_block_base = blockIdx.x * 64u;
  unsigned k_block_base = blockIdx.y * (unsigned)(N_KSTRIPS * 64);
  if (b_block_base >= B || k_block_base >= k) return;

  uint2 key = make_uint2(k0, k1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  using namespace nvcuda;
  unsigned warp_id = tid >> 5;
  unsigned wy = warp_id >> 1; /* 0..3 -> 16 rows each */
  unsigned wx = warp_id & 1u; /* 0..1 -> 32 cols each (two 16x16 fragments) */

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[N_KSTRIPS][2];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> comp[N_KSTRIPS][2];
#pragma unroll
  for (int s = 0; s < N_KSTRIPS; ++s) {
    wmma::fill_fragment(acc[s][0], 0.0f);
    wmma::fill_fragment(acc[s][1], 0.0f);
    if constexpr (COMPENSATED) {
      wmma::fill_fragment(comp[s][0], 0.0f);
      wmma::fill_fragment(comp[s][1], 0.0f);
    }
  }

  for (unsigned n0 = 0u; n0 < n; n0 += BN) {
    generate_w_tile<half, SCHEME, BITS, W_STRIDE>(w_s, rad_words, tid, b_block_base, n0, n, row0,
                                                  col0, key, rounds);
    __syncthreads();

#pragma unroll
    for (unsigned sub = 0u; sub < SUBTILES; ++sub) {
      unsigned sub_n0 = n0 + sub * 64u;
      if (sub_n0 >= n) break;
      unsigned w_col_off = sub * 64u;

#pragma unroll
      for (int s = 0; s < N_KSTRIPS; ++s) {
        unsigned k_strip_base = k_block_base + (unsigned)s * 64u;
        if (k_strip_base >= k) break;

        /* Cooperatively load (64 x 64) Phi_hi and Phi_lo tiles into SMEM. */
        const half zero_h = __float2half(0.0f);
#pragma unroll
        for (unsigned step = 0u; step < 16u; ++step) {
          unsigned idx = tid + step * 256u; /* 0..4095 */
          unsigned r_loc = idx >> 6;
          unsigned c_loc = idx & 63u;
          unsigned g_row = sub_n0 + r_loc;
          unsigned g_col = k_strip_base + c_loc;
          if (g_row < n && g_col < k) {
            size_t g_off = (size_t)g_row * (size_t)k + (size_t)g_col;
            phi_hi_s[r_loc * PHI_STRIDE + c_loc] = hi[g_off];
            phi_lo_s[r_loc * PHI_STRIDE + c_loc] = lo[g_off];
          } else {
            phi_hi_s[r_loc * PHI_STRIDE + c_loc] = zero_h;
            phi_lo_s[r_loc * PHI_STRIDE + c_loc] = zero_h;
          }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> frag_b0;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> frag_b1;

        if constexpr (COMPENSATED) {
          wmma::fragment<wmma::accumulator, 16, 16, 16, float> delta[2];
          wmma::fill_fragment(delta[0], 0.0f);
          wmma::fill_fragment(delta[1], 0.0f);
#pragma unroll
          for (unsigned ks = 0u; ks < 4u; ++ks) {
            wmma::load_matrix_sync(frag_a, w_s + (wy * 16u) * W_STRIDE + (w_col_off + ks * 16u),
                                   W_STRIDE);
            wmma::load_matrix_sync(frag_b0, phi_hi_s + (ks * 16u) * PHI_STRIDE + (wx * 32u),
                                   PHI_STRIDE);
            wmma::load_matrix_sync(frag_b1, phi_hi_s + (ks * 16u) * PHI_STRIDE + (wx * 32u + 16u),
                                   PHI_STRIDE);
            wmma::mma_sync(delta[0], frag_a, frag_b0, delta[0]);
            wmma::mma_sync(delta[1], frag_a, frag_b1, delta[1]);

            wmma::load_matrix_sync(frag_b0, phi_lo_s + (ks * 16u) * PHI_STRIDE + (wx * 32u),
                                   PHI_STRIDE);
            wmma::load_matrix_sync(frag_b1, phi_lo_s + (ks * 16u) * PHI_STRIDE + (wx * 32u + 16u),
                                   PHI_STRIDE);
            wmma::mma_sync(delta[0], frag_a, frag_b0, delta[0]);
            wmma::mma_sync(delta[1], frag_a, frag_b1, delta[1]);
          }
#pragma unroll
          for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int e = 0; e < delta[m].num_elements; ++e) {
              float a = acc[s][m].x[e];
              float d = delta[m].x[e];
              float t = a + d;
              if (isfinite(t)) {
                comp[s][m].x[e] += (fabsf(a) >= fabsf(d)) ? ((a - t) + d) : ((d - t) + a);
              }
              acc[s][m].x[e] = t;
            }
          }
        } else {
#pragma unroll
          for (unsigned ks = 0u; ks < 4u; ++ks) {
            wmma::load_matrix_sync(frag_a, w_s + (wy * 16u) * W_STRIDE + (w_col_off + ks * 16u),
                                   W_STRIDE);
            wmma::load_matrix_sync(frag_b0, phi_hi_s + (ks * 16u) * PHI_STRIDE + (wx * 32u),
                                   PHI_STRIDE);
            wmma::load_matrix_sync(frag_b1, phi_hi_s + (ks * 16u) * PHI_STRIDE + (wx * 32u + 16u),
                                   PHI_STRIDE);
            wmma::mma_sync(acc[s][0], frag_a, frag_b0, acc[s][0]);
            wmma::mma_sync(acc[s][1], frag_a, frag_b1, acc[s][1]);

            wmma::load_matrix_sync(frag_b0, phi_lo_s + (ks * 16u) * PHI_STRIDE + (wx * 32u),
                                   PHI_STRIDE);
            wmma::load_matrix_sync(frag_b1, phi_lo_s + (ks * 16u) * PHI_STRIDE + (wx * 32u + 16u),
                                   PHI_STRIDE);
            wmma::mma_sync(acc[s][0], frag_a, frag_b0, acc[s][0]);
            wmma::mma_sync(acc[s][1], frag_a, frag_b1, acc[s][1]);
          }
        }
        __syncthreads();
      }
    }
  }

  /* Epilogue: promote (acc + comp) to IEEE-754 float64, rescale, and write/accumulate. */
  float* out_acc_s = reinterpret_cast<float*>(smem_raw);
  float* out_comp_s = out_acc_s + 64 * 64;

#pragma unroll
  for (int s = 0; s < N_KSTRIPS; ++s) {
    unsigned k_strip_base = k_block_base + (unsigned)s * 64u;
    if (k_strip_base >= k) break;
    __syncthreads();
    wmma::store_matrix_sync(out_acc_s + (wy * 16u) * 64u + (wx * 32u), acc[s][0], 64,
                            wmma::mem_row_major);
    wmma::store_matrix_sync(out_acc_s + (wy * 16u) * 64u + (wx * 32u + 16u), acc[s][1], 64,
                            wmma::mem_row_major);
    if constexpr (COMPENSATED) {
      wmma::store_matrix_sync(out_comp_s + (wy * 16u) * 64u + (wx * 32u), comp[s][0], 64,
                              wmma::mem_row_major);
      wmma::store_matrix_sync(out_comp_s + (wy * 16u) * 64u + (wx * 32u + 16u), comp[s][1], 64,
                              wmma::mem_row_major);
    }
    __syncthreads();

    for (unsigned idx = tid; idx < 64u * 64u; idx += 256u) {
      unsigned br = idx >> 6;
      unsigned kc = idx & 63u;
      unsigned b_glob = b_block_base + br;
      unsigned k_glob = k_strip_base + kc;
      if (b_glob < B && k_glob < k) {
        double sum = (double)out_acc_s[idx];
        if constexpr (COMPENSATED) sum += (double)out_comp_s[idx];
        double val = sum * col_scale[k_glob];
        size_t out_off = (size_t)b_glob * (size_t)k + (size_t)k_glob;
        if (accumulate_into_out) {
          out[out_off] += val;
        } else {
          out[out_off] = val;
        }
      }
    }
  }
#else
  /* Portable scalar shared-memory fallback for pre-Volta architectures (< sm_70). */
  unsigned ty = tid >> 4; /* 0..15 */
  unsigned tx = tid & 15u; /* 0..15 */
  float acc[N_KSTRIPS][4][4];
  float comp[N_KSTRIPS][4][4];
#pragma unroll
  for (int s = 0; s < N_KSTRIPS; ++s) {
    for (int mr = 0; mr < 4; ++mr) {
      for (int mc = 0; mc < 4; ++mc) {
        acc[s][mr][mc] = 0.0f;
        comp[s][mr][mc] = 0.0f;
      }
    }
  }

  for (unsigned n0 = 0u; n0 < n; n0 += BN) {
    generate_w_tile<half, SCHEME, BITS, W_STRIDE>(w_s, rad_words, tid, b_block_base, n0, n, row0,
                                                  col0, key, rounds);
    __syncthreads();
    for (unsigned sub = 0u; sub < SUBTILES; ++sub) {
      unsigned sub_n0 = n0 + sub * 64u;
      if (sub_n0 >= n) break;
      unsigned w_col_off = sub * 64u;
      for (int s = 0; s < N_KSTRIPS; ++s) {
        unsigned k_strip_base = k_block_base + (unsigned)s * 64u;
        if (k_strip_base >= k) break;
        const half zero_h = __float2half(0.0f);
        for (unsigned idx = tid; idx < 64u * 64u; idx += 256u) {
          unsigned r_loc = idx >> 6;
          unsigned c_loc = idx & 63u;
          unsigned g_row = sub_n0 + r_loc;
          unsigned g_col = k_strip_base + c_loc;
          if (g_row < n && g_col < k) {
            size_t g_off = (size_t)g_row * (size_t)k + (size_t)g_col;
            phi_hi_s[r_loc * PHI_STRIDE + c_loc] = hi[g_off];
            phi_lo_s[r_loc * PHI_STRIDE + c_loc] = lo[g_off];
          } else {
            phi_hi_s[r_loc * PHI_STRIDE + c_loc] = zero_h;
            phi_lo_s[r_loc * PHI_STRIDE + c_loc] = zero_h;
          }
        }
        __syncthreads();
        for (int mr = 0; mr < 4; ++mr) {
          unsigned br = ty + (unsigned)mr * 16u;
          for (int mc = 0; mc < 4; ++mc) {
            unsigned kc = tx + (unsigned)mc * 16u;
            float d_hi = 0.0f, d_lo = 0.0f;
            for (unsigned j = 0u; j < 64u; ++j) {
              float wv = __half2float(w_s[br * W_STRIDE + w_col_off + j]);
              d_hi += wv * __half2float(phi_hi_s[j * PHI_STRIDE + kc]);
              d_lo += wv * __half2float(phi_lo_s[j * PHI_STRIDE + kc]);
            }
            float d = d_hi + d_lo;
            if constexpr (COMPENSATED) {
              float a = acc[s][mr][mc];
              float t = a + d;
              if (isfinite(t)) {
                comp[s][mr][mc] += (fabsf(a) >= fabsf(d)) ? ((a - t) + d) : ((d - t) + a);
              }
              acc[s][mr][mc] = t;
            } else {
              acc[s][mr][mc] += d;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  for (int s = 0; s < N_KSTRIPS; ++s) {
    unsigned k_strip_base = k_block_base + (unsigned)s * 64u;
    if (k_strip_base >= k) break;
    for (int mr = 0; mr < 4; ++mr) {
      unsigned b_glob = b_block_base + ty + (unsigned)mr * 16u;
      if (b_glob >= B) continue;
      for (int mc = 0; mc < 4; ++mc) {
        unsigned k_glob = k_strip_base + tx + (unsigned)mc * 16u;
        if (k_glob >= k) continue;
        double sum = (double)acc[s][mr][mc];
        if constexpr (COMPENSATED) sum += (double)comp[s][mr][mc];
        double val = sum * col_scale[k_glob];
        size_t out_off = (size_t)b_glob * (size_t)k + (size_t)k_glob;
        if (accumulate_into_out) {
          out[out_off] += val;
        } else {
          out[out_off] = val;
        }
      }
    }
  }
#endif
}

/*
 * Exact IEEE-754 float64 implicit GEMM kernel (reuses each W tile across 32 K columns).
 * When hi != nullptr, simulates fp16 (hi + lo) inputs accumulated in float64.
 */
template <int SCHEME, int BITS>
__global__ void gb_implicit_gemm_fp64_kernel(const float* phi, const half* hi, const half* lo,
                                             const double* col_scale, unsigned n, unsigned k,
                                             unsigned B, uint64_t row0, uint64_t col0, unsigned k0,
                                             unsigned k1, int rounds, int accumulate_into_out,
                                             double* out) {
  constexpr unsigned BN = (SCHEME == GEMM_SCHEME_RADEMACHER) ? 128u : 64u;
  constexpr unsigned SUBTILES = BN / 64u;
  constexpr int W_STRIDE = (SCHEME == GEMM_SCHEME_RADEMACHER) ? 128 : 64;
  constexpr int PHI_STRIDE = 33; /* +1 double padding eliminates 32-bank conflicts */

  extern __shared__ uint4 smem_vec[];
  unsigned char* smem_raw = reinterpret_cast<unsigned char*>(smem_vec);
  int8_t* w_s = reinterpret_cast<int8_t*>(smem_raw);
  double* phi_s = reinterpret_cast<double*>(w_s + 64 * W_STRIDE);
  uint4* rad_words = reinterpret_cast<uint4*>(phi_s + 64 * PHI_STRIDE);

  unsigned tid = threadIdx.x;
  unsigned ty = tid >> 4;  /* 0..15 -> 4 rows per thread */
  unsigned tx = tid & 15u; /* 0..15 -> 2 cols per thread */
  unsigned b_block_base = blockIdx.x * 64u;
  unsigned k_block_base = blockIdx.y * 32u;
  if (b_block_base >= B || k_block_base >= k) return;

  uint2 key = make_uint2(k0, k1);
  double acc[4][2] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};

  for (unsigned n0 = 0u; n0 < n; n0 += BN) {
    generate_w_tile<int8_t, SCHEME, BITS, W_STRIDE>(w_s, rad_words, tid, b_block_base, n0, n, row0,
                                                    col0, key, rounds);
    __syncthreads();

#pragma unroll
    for (unsigned sub = 0u; sub < SUBTILES; ++sub) {
      unsigned sub_n0 = n0 + sub * 64u;
      if (sub_n0 >= n) break;
      unsigned w_col_off = sub * 64u;

#pragma unroll
      for (unsigned step = 0u; step < 8u; ++step) {
        unsigned idx = tid + step * 256u; /* 0..2047 = 64 x 32 */
        unsigned r_loc = idx >> 5;
        unsigned c_loc = idx & 31u;
        unsigned g_row = sub_n0 + r_loc;
        unsigned g_col = k_block_base + c_loc;
        double pv = 0.0;
        if (g_row < n && g_col < k) {
          size_t g_off = (size_t)g_row * (size_t)k + (size_t)g_col;
          if (hi != nullptr) {
            pv = (double)__half2float(hi[g_off]) + (double)__half2float(lo[g_off]);
          } else {
            pv = (double)phi[g_off];
          }
        }
        phi_s[r_loc * PHI_STRIDE + c_loc] = pv;
      }
      __syncthreads();

      for (unsigned j = 0u; j < 64u; ++j) {
        double p0 = phi_s[j * PHI_STRIDE + tx];
        double p1 = phi_s[j * PHI_STRIDE + tx + 16u];
#pragma unroll
        for (int mr = 0; mr < 4; ++mr) {
          double wv = (double)w_s[(ty + (unsigned)mr * 16u) * W_STRIDE + w_col_off + j];
          acc[mr][0] += wv * p0;
          acc[mr][1] += wv * p1;
        }
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int mr = 0; mr < 4; ++mr) {
    unsigned b_glob = b_block_base + ty + (unsigned)mr * 16u;
    if (b_glob >= B) continue;
#pragma unroll
    for (int mc = 0; mc < 2; ++mc) {
      unsigned k_glob = k_block_base + tx + (unsigned)mc * 16u;
      if (k_glob >= k) continue;
      double val = acc[mr][mc] * ((col_scale != nullptr) ? col_scale[k_glob] : 1.0);
      size_t out_off = (size_t)b_glob * (size_t)k + (size_t)k_glob;
      if (accumulate_into_out) {
        out[out_off] += val;
      } else {
        out[out_off] = val;
      }
    }
  }
}

#ifndef __CUDACC_RTC__

#include "gpu_bootstrap.h"

#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>

static_assert((int)GB_WEIGHT_POISSON == GEMM_SCHEME_POISSON, "scheme enum mismatch");
static_assert((int)GB_WEIGHT_RADEMACHER == GEMM_SCHEME_RADEMACHER, "scheme enum mismatch");

#define CUDA_TRY(expr, err_status)                                                         \
  do {                                                                                     \
    if ((expr) != cudaSuccess) {                                                           \
      status = (err_status);                                                               \
      goto cleanup;                                                                        \
    }                                                                                      \
  } while (0)

static cudaError_t launch_wmma_dispatch(int scheme, int bits, int compensated, uint32_t n,
                                        uint32_t k, uint32_t B, uint64_t row0, uint64_t col0,
                                        uint32_t k0, uint32_t k1, int rounds,
                                        int accumulate_into_out, const half* d_hi, const half* d_lo,
                                        const double* d_col_scale, double* d_out,
                                        cudaStream_t stream) {
  int n_kstrips = (k > 64u) ? 2 : 1;
  unsigned grid_x = (B + 63u) / 64u;
  unsigned grid_y = (k + (unsigned)(n_kstrips * 64) - 1u) / (unsigned)(n_kstrips * 64);
  dim3 grid(grid_x, grid_y);

  size_t w_stride = (scheme == GEMM_SCHEME_RADEMACHER) ? 136u : 72u;
  size_t smem_tile =
      (64u * w_stride + 2u * 64u * 72u) * sizeof(half) + 64u * sizeof(uint4);
  size_t smem_out = (compensated ? 2u : 1u) * 64u * 64u * sizeof(float);
  size_t smem_bytes = (smem_tile > smem_out) ? smem_tile : smem_out;

#define LAUNCH_WMMA(SC, BT, CP, KS)                                                                \
  gb_implicit_gemm_wmma_kernel<SC, BT, CP, KS><<<grid, 256, smem_bytes, stream>>>(                 \
      d_hi, d_lo, d_col_scale, n, k, B, row0, col0, k0, k1, rounds, accumulate_into_out, d_out)

  if (scheme == GEMM_SCHEME_RADEMACHER) {
    if (compensated) {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_RADEMACHER, 16, 1, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_RADEMACHER, 16, 1, 1);
      }
    } else {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_RADEMACHER, 16, 0, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_RADEMACHER, 16, 0, 1);
      }
    }
  } else if (bits == 32) {
    if (compensated) {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 32, 1, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 32, 1, 1);
      }
    } else {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 32, 0, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 32, 0, 1);
      }
    }
  } else {
    if (compensated) {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 16, 1, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 16, 1, 1);
      }
    } else {
      if (n_kstrips == 2) {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 16, 0, 2);
      } else {
        LAUNCH_WMMA(GEMM_SCHEME_POISSON, 16, 0, 1);
      }
    }
  }
#undef LAUNCH_WMMA
  return cudaGetLastError();
}

static cudaError_t launch_fp64_dispatch(int scheme, int bits, uint32_t n, uint32_t k, uint32_t B,
                                        uint64_t row0, uint64_t col0, uint32_t k0, uint32_t k1,
                                        int rounds, int accumulate_into_out, const float* d_phi,
                                        const half* d_hi, const half* d_lo,
                                        const double* d_col_scale, double* d_out,
                                        cudaStream_t stream) {
  dim3 grid((B + 63u) / 64u, (k + 31u) / 32u);
  size_t w_stride = (scheme == GEMM_SCHEME_RADEMACHER) ? 128u : 64u;
  size_t smem_bytes =
      64u * w_stride * sizeof(int8_t) + 64u * 33u * sizeof(double) + 64u * sizeof(uint4);

  if (scheme == GEMM_SCHEME_RADEMACHER) {
    gb_implicit_gemm_fp64_kernel<GEMM_SCHEME_RADEMACHER, 16><<<grid, 256, smem_bytes, stream>>>(
        d_phi, d_hi, d_lo, d_col_scale, n, k, B, row0, col0, k0, k1, rounds, accumulate_into_out,
        d_out);
  } else if (bits == 32) {
    gb_implicit_gemm_fp64_kernel<GEMM_SCHEME_POISSON, 32><<<grid, 256, smem_bytes, stream>>>(
        d_phi, d_hi, d_lo, d_col_scale, n, k, B, row0, col0, k0, k1, rounds, accumulate_into_out,
        d_out);
  } else {
    gb_implicit_gemm_fp64_kernel<GEMM_SCHEME_POISSON, 16><<<grid, 256, smem_bytes, stream>>>(
        d_phi, d_hi, d_lo, d_col_scale, n, k, B, row0, col0, k0, k1, rounds, accumulate_into_out,
        d_out);
  }
  return cudaGetLastError();
}

static cudaError_t launch_fp16_prep(const float* d_phi, uint32_t n, uint32_t k,
                                    float* d_col_scale_f32, double* d_col_scale_f64, half* d_hi,
                                    half* d_lo, cudaStream_t stream) {
  cudaError_t err = cudaMemsetAsync(d_col_scale_f32, 0, (size_t)k * sizeof(float), stream);
  if (err != cudaSuccess) return err;

  unsigned blocks_y = (n + 255u) / 256u;
  if (blocks_y > 256u) blocks_y = 256u;
  if (blocks_y == 0u) blocks_y = 1u;
  dim3 amax_grid(k, blocks_y);
  gb_col_amax_kernel<<<amax_grid, 256, 0, stream>>>(d_phi, n, k, d_col_scale_f32);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  size_t total = (size_t)n * (size_t)k;
  size_t split_blocks = (total + 255u) / 256u;
  if (split_blocks > 65535u) split_blocks = 65535u;
  if (split_blocks == 0u) split_blocks = 1u;
  gb_split_fp16_kernel<<<(unsigned)split_blocks, 256, 0, stream>>>(
      d_phi, n, k, d_col_scale_f32, d_col_scale_f64, d_hi, d_lo);
  return cudaGetLastError();
}

extern "C" gb_status_t gb_cuda_implicit_gemm(const float* phi, uint32_t n, uint32_t k, uint32_t B,
                                             uint64_t seed, const gb_gemm_opts_t* opts,
                                             double* out, double* kernel_ms) {
  if (!phi || !out || n == 0u || k == 0u || B == 0u) return GB_ERR_INVALID_ARG;

  gb_gemm_opts_t o = opts ? *opts : gb_gemm_opts_default();
  if (o.scheme != GB_WEIGHT_POISSON && o.scheme != GB_WEIGHT_RADEMACHER) {
    return GB_ERR_INVALID_ARG;
  }
  if (o.accum != GB_ACCUM_FP64 && o.accum != GB_ACCUM_FP32 && o.accum != GB_ACCUM_COMPENSATED) {
    return GB_ERR_INVALID_ARG;
  }
  if (o.scheme == GB_WEIGHT_POISSON && o.bits != 16 && o.bits != 32) {
    return GB_ERR_INVALID_ARG;
  }
  if (o.rounds < 1 || o.row0 < 0 || o.col0 < 0 || (o.col0 % 128 != 0)) {
    return GB_ERR_INVALID_ARG;
  }
  if (!gb_cuda_available()) return GB_ERR_NO_DEVICE;

  uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
  uint32_t k1 = (uint32_t)((seed >> 32) & 0xFFFFFFFFu);
  bool use_fp64_kernel = (o.accum == GB_ACCUM_FP64);
  bool need_fp16_split = (!use_fp64_kernel) || (o.simulate_fp16_split != 0);
  int compensated = (o.accum == GB_ACCUM_COMPENSATED) ? 1 : 0;

  size_t out_bytes = (size_t)B * (size_t)k * sizeof(double);
  size_t bytes_per_row = (size_t)k * (need_fp16_split ? 8u : 4u);
  const uint32_t max_single_rows = 4194304u; /* 4M rows shard threshold */
  const size_t max_single_bytes = (256ull << 20);
  bool sharded = (n > max_single_rows) || ((size_t)n * bytes_per_row > max_single_bytes);

  gb_status_t status = GB_OK;
  double* d_out = NULL;

  /* Single-shot fast path for datasets that fit comfortably in VRAM. */
  if (!sharded) {
    float *d_phi = NULL, *d_col_scale_f32 = NULL;
    double* d_col_scale_f64 = NULL;
    half *d_hi = NULL, *d_lo = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    size_t nk = (size_t)n * (size_t)k;

    CUDA_TRY(cudaMalloc(&d_phi, nk * sizeof(float)), GB_ERR_ALLOC);
    CUDA_TRY(cudaMalloc(&d_out, out_bytes), GB_ERR_ALLOC);
    if (need_fp16_split) {
      CUDA_TRY(cudaMalloc(&d_hi, nk * sizeof(half)), GB_ERR_ALLOC);
      CUDA_TRY(cudaMalloc(&d_lo, nk * sizeof(half)), GB_ERR_ALLOC);
      CUDA_TRY(cudaMalloc(&d_col_scale_f32, (size_t)k * sizeof(float)), GB_ERR_ALLOC);
      CUDA_TRY(cudaMalloc(&d_col_scale_f64, (size_t)k * sizeof(double)), GB_ERR_ALLOC);
    }

    CUDA_TRY(cudaMemcpy(d_phi, phi, nk * sizeof(float), cudaMemcpyHostToDevice), GB_ERR_RUNTIME);
    if (o.accumulate_into_out) {
      CUDA_TRY(cudaMemcpy(d_out, out, out_bytes, cudaMemcpyHostToDevice), GB_ERR_RUNTIME);
    }
    CUDA_TRY(cudaEventCreate(&ev_start), GB_ERR_RUNTIME);
    CUDA_TRY(cudaEventCreate(&ev_stop), GB_ERR_RUNTIME);

    CUDA_TRY(cudaEventRecord(ev_start, 0), GB_ERR_RUNTIME);
    if (need_fp16_split) {
      CUDA_TRY(launch_fp16_prep(d_phi, n, k, d_col_scale_f32, d_col_scale_f64, d_hi, d_lo, 0),
               GB_ERR_RUNTIME);
    }
    if (use_fp64_kernel) {
      CUDA_TRY(launch_fp64_dispatch((int)o.scheme, o.bits, n, k, B, (uint64_t)o.row0,
                                    (uint64_t)o.col0, k0, k1, o.rounds, o.accumulate_into_out,
                                    d_phi, d_hi, d_lo, d_col_scale_f64, d_out, 0),
               GB_ERR_RUNTIME);
    } else {
      CUDA_TRY(launch_wmma_dispatch((int)o.scheme, o.bits, compensated, n, k, B, (uint64_t)o.row0,
                                    (uint64_t)o.col0, k0, k1, o.rounds, o.accumulate_into_out, d_hi,
                                    d_lo, d_col_scale_f64, d_out, 0),
               GB_ERR_RUNTIME);
    }
    CUDA_TRY(cudaEventRecord(ev_stop, 0), GB_ERR_RUNTIME);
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
    cudaFree(d_phi);
    cudaFree(d_hi);
    cudaFree(d_lo);
    cudaFree(d_col_scale_f32);
    cudaFree(d_col_scale_f64);
    cudaFree(d_out);
    return status;
  }

  /* Double-buffered 2-stream sharded async pipeline for out-of-core / billion-row datasets. */
  {
    const size_t slot_budget = (64ull << 20);
    size_t rows_calc = slot_budget / (bytes_per_row > 0u ? bytes_per_row : 1u);
    if (rows_calc > (size_t)max_single_rows) rows_calc = (size_t)max_single_rows;
    uint32_t shard_rows = (uint32_t)((rows_calc / 128u) * 128u);
    if (shard_rows < 128u) shard_rows = 128u;

    size_t slot_elems = (size_t)shard_rows * (size_t)k;
    float* h_stage[2] = {NULL, NULL};
    float* d_phi[2] = {NULL, NULL};
    float* d_col_scale_f32[2] = {NULL, NULL};
    double* d_col_scale_f64[2] = {NULL, NULL};
    half* d_hi[2] = {NULL, NULL};
    half* d_lo[2] = {NULL, NULL};
    cudaStream_t streams[2] = {NULL, NULL};
    cudaEvent_t compute_done[2] = {NULL, NULL};
    cudaEvent_t k_start[2] = {NULL, NULL};
    bool slot_active[2] = {false, false};
    double total_ms = 0.0;
    uint32_t shard_idx = 0u;

    if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
      status = GB_ERR_ALLOC;
      goto shard_cleanup;
    }
    if (o.accumulate_into_out) {
      if (cudaMemcpy(d_out, out, out_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        status = GB_ERR_RUNTIME;
        goto shard_cleanup;
      }
    }

    for (int s = 0; s < 2; ++s) {
      if (cudaStreamCreate(&streams[s]) != cudaSuccess ||
          cudaEventCreate(&compute_done[s]) != cudaSuccess ||
          cudaEventCreate(&k_start[s]) != cudaSuccess) {
        status = GB_ERR_ALLOC;
        goto shard_cleanup;
      }
      if (cudaMallocHost(&h_stage[s], slot_elems * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_phi[s], slot_elems * sizeof(float)) != cudaSuccess) {
        status = GB_ERR_ALLOC;
        goto shard_cleanup;
      }
      if (need_fp16_split) {
        if (cudaMalloc(&d_hi[s], slot_elems * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_lo[s], slot_elems * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_col_scale_f32[s], (size_t)k * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_col_scale_f64[s], (size_t)k * sizeof(double)) != cudaSuccess) {
          status = GB_ERR_ALLOC;
          goto shard_cleanup;
        }
      }
    }

    for (uint32_t row_start = 0u; row_start < n; row_start += shard_rows, ++shard_idx) {
      uint32_t cur_rows = n - row_start;
      if (cur_rows > shard_rows) cur_rows = shard_rows;
      int slot = (int)(shard_idx & 1u);
      int prev_slot = 1 - slot;

      if (slot_active[slot]) {
        if (cudaEventSynchronize(compute_done[slot]) != cudaSuccess) {
          status = GB_ERR_RUNTIME;
          goto shard_cleanup;
        }
        if (kernel_ms) {
          float ms = 0.0f;
          if (cudaEventElapsedTime(&ms, k_start[slot], compute_done[slot]) != cudaSuccess) {
            status = GB_ERR_RUNTIME;
            goto shard_cleanup;
          }
          total_ms += (double)ms;
        }
        slot_active[slot] = false;
      }

      size_t cur_bytes = (size_t)cur_rows * (size_t)k * sizeof(float);
      memcpy(h_stage[slot], phi + (size_t)row_start * (size_t)k, cur_bytes);

      if (cudaMemcpyAsync(d_phi[slot], h_stage[slot], cur_bytes, cudaMemcpyHostToDevice,
                          streams[slot]) != cudaSuccess) {
        status = GB_ERR_RUNTIME;
        goto shard_cleanup;
      }

      if (need_fp16_split) {
        if (launch_fp16_prep(d_phi[slot], cur_rows, k, d_col_scale_f32[slot],
                             d_col_scale_f64[slot], d_hi[slot], d_lo[slot],
                             streams[slot]) != cudaSuccess) {
          status = GB_ERR_RUNTIME;
          goto shard_cleanup;
        }
      }

      /* Serialize only the d_out accumulation against the immediately prior shard. */
      if (shard_idx > 0u) {
        if (cudaStreamWaitEvent(streams[slot], compute_done[prev_slot], 0) != cudaSuccess) {
          status = GB_ERR_RUNTIME;
          goto shard_cleanup;
        }
      }
      if (cudaEventRecord(k_start[slot], streams[slot]) != cudaSuccess) {
        status = GB_ERR_RUNTIME;
        goto shard_cleanup;
      }

      uint64_t col0_shard = (uint64_t)o.col0 + (uint64_t)row_start;
      int accum_flag = (shard_idx > 0u || o.accumulate_into_out) ? 1 : 0;
      cudaError_t launch_err;
      if (use_fp64_kernel) {
        launch_err = launch_fp64_dispatch((int)o.scheme, o.bits, cur_rows, k, B, (uint64_t)o.row0,
                                          col0_shard, k0, k1, o.rounds, accum_flag, d_phi[slot],
                                          d_hi[slot], d_lo[slot], d_col_scale_f64[slot], d_out,
                                          streams[slot]);
      } else {
        launch_err = launch_wmma_dispatch((int)o.scheme, o.bits, compensated, cur_rows, k, B,
                                          (uint64_t)o.row0, col0_shard, k0, k1, o.rounds,
                                          accum_flag, d_hi[slot], d_lo[slot],
                                          d_col_scale_f64[slot], d_out, streams[slot]);
      }
      if (launch_err != cudaSuccess ||
          cudaEventRecord(compute_done[slot], streams[slot]) != cudaSuccess) {
        status = GB_ERR_RUNTIME;
        goto shard_cleanup;
      }
      slot_active[slot] = true;
    }

    for (int s = 0; s < 2; ++s) {
      if (slot_active[s]) {
        if (cudaEventSynchronize(compute_done[s]) != cudaSuccess) {
          status = GB_ERR_RUNTIME;
          goto shard_cleanup;
        }
        if (kernel_ms) {
          float ms = 0.0f;
          if (cudaEventElapsedTime(&ms, k_start[s], compute_done[s]) != cudaSuccess) {
            status = GB_ERR_RUNTIME;
            goto shard_cleanup;
          }
          total_ms += (double)ms;
        }
      }
    }

    if (kernel_ms) *kernel_ms = total_ms;
    if (cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      status = GB_ERR_RUNTIME;
      goto shard_cleanup;
    }

  shard_cleanup:
    for (int s = 0; s < 2; ++s) {
      if (k_start[s]) cudaEventDestroy(k_start[s]);
      if (compute_done[s]) cudaEventDestroy(compute_done[s]);
      if (streams[s]) cudaStreamDestroy(streams[s]);
      if (h_stage[s]) cudaFreeHost(h_stage[s]);
      cudaFree(d_phi[s]);
      cudaFree(d_hi[s]);
      cudaFree(d_lo[s]);
      cudaFree(d_col_scale_f32[s]);
      cudaFree(d_col_scale_f64[s]);
    }
    cudaFree(d_out);
    return status;
  }
}

#undef CUDA_TRY
#endif /* __CUDACC_RTC__ */
