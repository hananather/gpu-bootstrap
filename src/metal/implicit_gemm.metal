/*
 * High-throughput Apple Silicon Metal compute shaders for matrix-free T = W Phi
 * using hardware simdgroup_float8x8 MMA (`simdgroup_multiply_accumulate`),
 * 16-bit ushort4 Poisson16 decoding, Split-N grid parallelism, hoisted Phi loads
 * (overlapping L2/HBM reads with Philox ALU), shared W_tile across 64 columns,
 * and periodic Neumaier compensation.
 *
 * Measured M4 Pro 20-core GPU SMEM+MMA hardware ceiling: 6.29 TFLOP/s (7.37 TF/s reg-only).
 *
 * Kernels:
 *   - implicit_gemm_mma_k8:  BM=64, BN=64, BK=8  (4 simdgroups, 2 8x8 tiles/sg, 18.5 KB SMEM)
 *   - implicit_gemm_mma_k32: BM=32, BN=32, BK=32 (4 simdgroups 2x2, 4 8x8 tiles/sg, 9.7 KB SMEM)
 *   - implicit_gemm_mma_k64: BM=32, BN=32, BK=64 (8 simdgroups 2x4, 4 8x8 tiles/sg, 13.5 KB SMEM)
 *   - implicit_gemm_reduce_splits: Neumaier reduction across Split-N partial sums
 */

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmCfg {
  uint n;
  uint k;
  uint B;
  uint k0;
  uint k1;
  uint row0;
  uint q_offset;
  uint scheme;       /* 0 = Poisson, 1 = Rademacher */
  uint bits;         /* 16 or 32 for Poisson */
  uint rounds;       /* >= 1 */
  uint use_comp;     /* 1 = Neumaier compensated every 1024 rows, 0 = direct fp32 */
  uint n_chunk;      /* rows per Split-N slice (multiple of 128; >= n when n_splits == 1) */
};

/* Fully unrolled Philox4x32-10 fast path (Salmon et al., 2011). */
inline uint4 philox10(uint4 c, uint2 k) {
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

inline uint4 philox_r(uint4 c, uint2 k, uint rounds) {
  if (rounds == 10u) return philox10(c, k);
  for (uint r = 0u; r < rounds; ++r) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

/* Native 16-bit ushort4 branchless 3-step binary search Poisson(1) CDF inversion. */
inline float4 poisson16_f4(ushort4 u) {
  bool4 b1 = (u >= ushort4(64292u));
  ushort4 t2_thr = select(ushort4(48219u), ushort4(65497u), b1);
  bool4 b2 = (u >= t2_thr);
  ushort4 t3_lo = select(ushort4(24109u), ushort4(60273u), b2);
  ushort4 t3_hi = select(ushort4(65296u), ushort4(65531u), b2);
  bool4 b3 = (u >= select(t3_lo, t3_hi, b1));
  ushort4 w = (ushort4(b1) << 2) | (ushort4(b2) << 1) | ushort4(b3);
  return float4(w);
}

/* 31-bit Poisson(1) CDF inversion (matches GB_CDF31). */
inline float poisson31_f(uint r) {
  int u = int(r >> 1);
  int w = int(u >= 790015084) + int(u >= 1580030169) + int(u >= 1975037711) +
          int(u >= 2106706892) + int(u >= 2139624187) + int(u >= 2146207646) +
          int(u >= 2147304889) + int(u >= 2147461638) + int(u >= 2147481232);
  return float(w);
}

/* Fast select-based Rademacher (+/-1.0f) decode from 4 low bits. */
inline float4 rad4_f(uint bits) {
  return float4(select(-1.0f, 1.0f, (bits & 1u) != 0u),
                select(-1.0f, 1.0f, (bits & 2u) != 0u),
                select(-1.0f, 1.0f, (bits & 4u) != 0u),
                select(-1.0f, 1.0f, (bits & 8u) != 0u));
}

/* Neumaier compensated update (compiled with MTLMathModeSafe). */
inline void neumaier_add(thread float& acc, thread float& comp, float delta) {
  float t = acc + delta;
  if (isfinite(t)) {
    comp += (fabs(acc) >= fabs(delta)) ? ((acc - t) + delta) : ((delta - t) + acc);
  }
  acc = t;
}

/* Load 8 contiguous floats from phi_s[gj, c0 + kc_off .. +7] into registers (latency-hoisted). */
inline void load_phi8_reg(device const float* phi_s, uint gj, uint n_len, uint k, uint c0,
                          uint kc_off, bool fast_phi, thread float4& p0, thread float4& p1) {
  if (fast_phi && gj < n_len) {
    device const float4* src4 =
        reinterpret_cast<device const float4*>(phi_s + ulong(gj) * ulong(k) + ulong(c0 + kc_off));
    p0 = src4[0];
    p1 = src4[1];
  } else if (gj < n_len) {
    ulong row_off = ulong(gj) * ulong(k) + ulong(c0 + kc_off);
    uint gc = c0 + kc_off;
    p0 = float4((gc + 0u < k) ? phi_s[row_off + 0ul] : 0.0f,
                (gc + 1u < k) ? phi_s[row_off + 1ul] : 0.0f,
                (gc + 2u < k) ? phi_s[row_off + 2ul] : 0.0f,
                (gc + 3u < k) ? phi_s[row_off + 3ul] : 0.0f);
    p1 = float4((gc + 4u < k) ? phi_s[row_off + 4ul] : 0.0f,
                (gc + 5u < k) ? phi_s[row_off + 5ul] : 0.0f,
                (gc + 6u < k) ? phi_s[row_off + 6ul] : 0.0f,
                (gc + 7u < k) ? phi_s[row_off + 7ul] : 0.0f);
  } else {
    p0 = float4(0.0f);
    p1 = float4(0.0f);
  }
}

/* =========================================================================
 * Specialized MMA kernel for k <= 8:
 *   BM = 64 replicates, BN = 32 observations, BK = 8 columns
 *   4 simdgroups (128 threads), each computing 16 x 8 via 2 simdgroup_float8x8
 *   10.5 KB SMEM -> 3 threadgroups/core on Apple GPU (3x occupancy vs BN=64).
 *   Hoists Phi loads before Philox ALU + supports Split-N via tg_pos.z.
 * ========================================================================= */
kernel void implicit_gemm_mma_k8(device const float* phi      [[buffer(0)]],
                                 device float2*      out_pair [[buffer(1)]],
                                 constant GemmCfg&   cfg      [[buffer(2)]],
                                 uint3 tg_pos [[threadgroup_position_in_grid]],
                                 uint  tid    [[thread_index_in_threadgroup]],
                                 uint  sg     [[simdgroup_index_in_threadgroup]],
                                 uint  lane   [[thread_index_in_simdgroup]]) {
  constexpr uint WS = 36u;
  constexpr uint PS = 8u;
  constexpr uint CS = 8u;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  threadgroup float W_tile[64u * WS];
  threadgroup float P_tile[32u * PS];
  threadgroup uint4 rad_smem[64u];

  const uint b0 = tg_pos.x * 64u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const bool use_comp = (cfg.use_comp != 0u);
  const bool aligned_k8 = (cfg.k == 8u);
  const uint wpb = (cfg.scheme == 1u) ? 128u : ((cfg.bits == 32u) ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  simdgroup_float8x8 d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float comp[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const uint lr0 = sg * 16u + (lane >> 3);
  const uint lc = lane & 7u;

  if (cfg.scheme == 1u) {
    for (uint n_big = 0u; n_big < n_len; n_big += 128u) {
      if (tid < 64u) {
        uint q = q_base_split + (n_big >> 7);
        rad_smem[tid] = philox_r(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= n_len) break;

        float4 p_reg = float4(0.0f);
        if (tid < 64u) {
          if (aligned_k8 && n0 + 32u <= n_len) {
            device const float4* phi4 =
                reinterpret_cast<device const float4*>(phi_s + ulong(n0) * 8ul);
            p_reg = phi4[tid];
          } else {
            uint jr = tid >> 1;
            uint kc0 = (tid & 1u) * 4u;
            uint gj = n0 + jr;
            if (gj < n_len) {
              ulong row_off = ulong(gj) * ulong(cfg.k) + ulong(kc0);
              p_reg = float4((kc0 + 0u < cfg.k) ? phi_s[row_off + 0ul] : 0.0f,
                             (kc0 + 1u < cfg.k) ? phi_s[row_off + 1ul] : 0.0f,
                             (kc0 + 2u < cfg.k) ? phi_s[row_off + 2ul] : 0.0f,
                             (kc0 + 3u < cfg.k) ? phi_s[row_off + 3ul] : 0.0f);
            }
          }
        }

        /* 128 threads unpack 64 x 32 weights = 16 floats/thr (4 x float4). */
        uint row = tid >> 1;
        uint half_id = tid & 1u;
        uint4 rv = rad_smem[row];
        uint word = (sub == 0u) ? rv.x : ((sub == 1u) ? rv.y : ((sub == 2u) ? rv.z : rv.w));
        uint bits16 = (half_id == 0u) ? (word & 0xFFFFu) : (word >> 16);
        threadgroup float4* wdst4 =
            reinterpret_cast<threadgroup float4*>(W_tile + row * WS + half_id * 16u);
        wdst4[0] = rad4_f(bits16);
        wdst4[1] = rad4_f(bits16 >> 4);
        wdst4[2] = rad4_f(bits16 >> 8);
        wdst4[3] = rad4_f(bits16 >> 12);

        if (tid < 64u) reinterpret_cast<threadgroup float4*>(P_tile)[tid] = p_reg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint s = 0u; s < 32u; s += 8u) {
          simdgroup_float8x8 mA0, mA1, mB;
          simdgroup_load(mB, P_tile + s * PS, PS);
          simdgroup_load(mA0, W_tile + (sg * 16u + 0u) * WS + s, WS);
          simdgroup_load(mA1, W_tile + (sg * 16u + 8u) * WS + s, WS);
          simdgroup_multiply_accumulate(d0, mA0, mB, d0);
          simdgroup_multiply_accumulate(d1, mA1, mB, d1);
        }

        if (use_comp && ((((n0 + 32u) & 1023u) == 0u) || (n0 + 32u >= n_len))) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
          simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          neumaier_add(acc[0], comp[0], W_tile[(lr0 + 0u) * CS + lc]);
          neumaier_add(acc[1], comp[1], W_tile[(lr0 + 4u) * CS + lc]);
          neumaier_add(acc[2], comp[2], W_tile[(lr0 + 8u) * CS + lc]);
          neumaier_add(acc[3], comp[3], W_tile[(lr0 + 12u) * CS + lc]);
          d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint n0 = 0u; n0 < n_len; n0 += 32u) {
      float4 p_reg = float4(0.0f);
      if (tid < 64u) {
        if (aligned_k8 && n0 + 32u <= n_len) {
          device const float4* phi4 =
              reinterpret_cast<device const float4*>(phi_s + ulong(n0) * 8ul);
          p_reg = phi4[tid];
        } else {
          uint jr = tid >> 1;
          uint kc0 = (tid & 1u) * 4u;
          uint gj = n0 + jr;
          if (gj < n_len) {
            ulong row_off = ulong(gj) * ulong(cfg.k) + ulong(kc0);
            p_reg = float4((kc0 + 0u < cfg.k) ? phi_s[row_off + 0ul] : 0.0f,
                           (kc0 + 1u < cfg.k) ? phi_s[row_off + 1ul] : 0.0f,
                           (kc0 + 2u < cfg.k) ? phi_s[row_off + 2ul] : 0.0f,
                           (kc0 + 3u < cfg.k) ? phi_s[row_off + 3ul] : 0.0f);
          }
        }
      }

      if (cfg.bits == 32u) {
        uint q_base = q_base_split + (n0 >> 2);
        for (uint idx = tid; idx < 512u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
          wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        }
      } else {
        uint q_base = q_base_split + (n0 >> 3);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 2;
          uint q_loc = idx & 3u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 8u);
          wdst4[0] = poisson16_f4(as_type<ushort4>(w.xy));
          wdst4[1] = poisson16_f4(as_type<ushort4>(w.zw));
        }
      }

      if (tid < 64u) reinterpret_cast<threadgroup float4*>(P_tile)[tid] = p_reg;
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint s = 0u; s < 32u; s += 8u) {
        simdgroup_float8x8 mA0, mA1, mB;
        simdgroup_load(mB, P_tile + s * PS, PS);
        simdgroup_load(mA0, W_tile + (sg * 16u + 0u) * WS + s, WS);
        simdgroup_load(mA1, W_tile + (sg * 16u + 8u) * WS + s, WS);
        simdgroup_multiply_accumulate(d0, mA0, mB, d0);
        simdgroup_multiply_accumulate(d1, mA1, mB, d1);
      }

      if (use_comp && ((((n0 + 32u) & 1023u) == 0u) || (n0 + 32u >= n_len))) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
        simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        neumaier_add(acc[0], comp[0], W_tile[(lr0 + 0u) * CS + lc]);
        neumaier_add(acc[1], comp[1], W_tile[(lr0 + 4u) * CS + lc]);
        neumaier_add(acc[2], comp[2], W_tile[(lr0 + 8u) * CS + lc]);
        neumaier_add(acc[3], comp[3], W_tile[(lr0 + 12u) * CS + lc]);
        d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!use_comp) {
    simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
    simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    acc[0] = W_tile[(lr0 + 0u) * CS + lc];
    acc[1] = W_tile[(lr0 + 4u) * CS + lc];
    acc[2] = W_tile[(lr0 + 8u) * CS + lc];
    acc[3] = W_tile[(lr0 + 12u) * CS + lc];
  }

  if (lc < cfg.k) {
    for (uint u = 0u; u < 4u; ++u) {
      uint gb = b0 + lr0 + u * 4u;
      if (gb < cfg.B) out_s[ulong(gb) * ulong(cfg.k) + ulong(lc)] = float2(acc[u], comp[u]);
    }
  }
}

/* =========================================================================
 * High-occupancy MMA kernel for 8 < k < 64:
 *   BM = 32 replicates, BN = 32 observations, BK = 32 columns
 *   4 simdgroups (128 threads) arranged 2 x 2, each computing 16 x 16 (4 tiles)
 *   Single-buffered 9.7 KB SMEM -> 3 threadgroups/core on Apple GPU (32 KB SMEM).
 *   Hoists Phi loads into registers before Philox ALU + supports Split-N.
 * ========================================================================= */
kernel void implicit_gemm_mma_k32(device const float* phi      [[buffer(0)]],
                                  device float2*      out_pair [[buffer(1)]],
                                  constant GemmCfg&   cfg      [[buffer(2)]],
                                  uint3 tg_pos [[threadgroup_position_in_grid]],
                                  uint  tid    [[thread_index_in_threadgroup]],
                                  uint  sg     [[simdgroup_index_in_threadgroup]],
                                  uint  lane   [[thread_index_in_simdgroup]]) {
  constexpr uint WS = 36u;
  constexpr uint PS = 36u;
  constexpr uint CS = 32u;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  threadgroup float W_tile[32u * WS];
  threadgroup float P_tile[32u * PS];
  threadgroup uint4 rad_smem[32u];

  const uint b0 = tg_pos.x * 32u;
  const uint c0 = tg_pos.y * 32u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const bool use_comp = (cfg.use_comp != 0u);
  const bool fast_phi = ((cfg.k & 3u) == 0u) && (c0 + 32u <= cfg.k);
  const uint wpb = (cfg.scheme == 1u) ? 128u : ((cfg.bits == 32u) ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  const uint sg_m = sg >> 1;
  const uint sg_k = sg & 1u;

  simdgroup_float8x8 d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float comp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const uint row_base = sg_m * 16u + (lane >> 4) * 8u;
  const uint col_loc = sg_k * 16u + (lane & 15u);

  const uint p_jr = tid >> 2;
  const uint p_kc_off = (tid & 3u) * 8u;

  if (cfg.scheme == 1u) {
    for (uint n_big = 0u; n_big < n_len; n_big += 128u) {
      if (tid < 32u) {
        uint q = q_base_split + (n_big >> 7);
        rad_smem[tid] = philox_r(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= n_len) break;

        float4 p0, p1;
        load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, fast_phi, p0, p1);

        uint row = tid >> 2;
        uint j_off = (tid & 3u) * 8u;
        uint4 rv = rad_smem[row];
        uint word = (sub == 0u) ? rv.x : ((sub == 1u) ? rv.y : ((sub == 2u) ? rv.z : rv.w));
        uint bits8 = (word >> j_off) & 0xFFu;
        threadgroup float4* wdst4 =
            reinterpret_cast<threadgroup float4*>(W_tile + row * WS + j_off);
        wdst4[0] = rad4_f(bits8);
        wdst4[1] = rad4_f(bits8 >> 4);

        threadgroup float4* pdst4 =
            reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
        pdst4[0] = p0;
        pdst4[1] = p1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint s = 0u; s < 32u; s += 8u) {
          simdgroup_float8x8 mA0, mA1, mB0, mB1;
          simdgroup_load(mA0, W_tile + (sg_m * 16u + 0u) * WS + s, WS);
          simdgroup_load(mA1, W_tile + (sg_m * 16u + 8u) * WS + s, WS);
          simdgroup_load(mB0, P_tile + s * PS + sg_k * 16u + 0u, PS);
          simdgroup_load(mB1, P_tile + s * PS + sg_k * 16u + 8u, PS);
          simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
          simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
          simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
          simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
        }

        if (use_comp && ((((n0 + 32u) & 1023u) == 0u) || (n0 + 32u >= n_len))) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_store(d00, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d01, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_store(d10, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d11, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = 0u; u < 8u; ++u) {
            neumaier_add(acc[u], comp[u], W_tile[(row_base + u) * CS + col_loc]);
          }
          d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint n0 = 0u; n0 < n_len; n0 += 32u) {
      float4 p0, p1;
      load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, fast_phi, p0, p1);

      if (cfg.bits == 32u) {
        uint q_base = q_base_split + (n0 >> 2);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
          wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        }
      } else {
        uint q_base = q_base_split + (n0 >> 3);
        uint row = tid >> 2;
        uint q_loc = tid & 3u;
        uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
        threadgroup float4* wdst4 =
            reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 8u);
        wdst4[0] = poisson16_f4(as_type<ushort4>(w.xy));
        wdst4[1] = poisson16_f4(as_type<ushort4>(w.zw));
      }

      threadgroup float4* pdst4 =
          reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
      pdst4[0] = p0;
      pdst4[1] = p1;
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint s = 0u; s < 32u; s += 8u) {
        simdgroup_float8x8 mA0, mA1, mB0, mB1;
        simdgroup_load(mA0, W_tile + (sg_m * 16u + 0u) * WS + s, WS);
        simdgroup_load(mA1, W_tile + (sg_m * 16u + 8u) * WS + s, WS);
        simdgroup_load(mB0, P_tile + s * PS + sg_k * 16u + 0u, PS);
        simdgroup_load(mB1, P_tile + s * PS + sg_k * 16u + 8u, PS);
        simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
        simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
        simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
        simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
      }

      if (use_comp && ((((n0 + 32u) & 1023u) == 0u) || (n0 + 32u >= n_len))) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(d00, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d01, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_store(d10, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d11, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 8u; ++u) {
          neumaier_add(acc[u], comp[u], W_tile[(row_base + u) * CS + col_loc]);
        }
        d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!use_comp) {
    simdgroup_store(d00, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d01, W_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d10, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d11, W_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < 8u; ++u) {
      acc[u] = W_tile[(row_base + u) * CS + col_loc];
    }
  }

  uint gc = c0 + col_loc;
  if (gc < cfg.k) {
    for (uint u = 0u; u < 8u; ++u) {
      uint gb = b0 + row_base + u;
      if (gb < cfg.B) {
        out_s[ulong(gb) * ulong(cfg.k) + ulong(gc)] = float2(acc[u], comp[u]);
      }
    }
  }
}

/* =========================================================================
 * Wide-K Poisson MMA kernel for k >= 64 (reuses 1 W_tile across 64 columns):
 *   BM = 32 replicates, BN = 32 observations, BK = 64 columns
 *   8 simdgroups (256 threads) arranged 2 x 4, each computing 16 x 16 (4 tiles = ZERO spills!)
 *   SMEM: W_tile (4.5 KB) + P_tile (8.5 KB) = 13.0 KB -> 2 TGs/core (512 thr/core!)
 *   ALL 256 threads hoist 8 floats of P_tile before W-gen to hide L2/HBM latency.
 * ========================================================================= */
kernel void implicit_gemm_mma_k64(device const float* phi      [[buffer(0)]],
                                  device float2*      out_pair [[buffer(1)]],
                                  constant GemmCfg&   cfg      [[buffer(2)]],
                                  uint3 tg_pos [[threadgroup_position_in_grid]],
                                  uint  tid    [[thread_index_in_threadgroup]],
                                  uint  sg     [[simdgroup_index_in_threadgroup]],
                                  uint  lane   [[thread_index_in_simdgroup]]) {
  constexpr uint WS = 36u;
  constexpr uint PS = 68u;
  constexpr uint CS = 64u;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  threadgroup float W_tile[32u * WS];
  threadgroup float P_tile[32u * PS];

  const uint b0 = tg_pos.x * 32u;
  const uint c0 = tg_pos.y * 64u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const bool use_comp = (cfg.use_comp != 0u);
  const bool fast_phi = ((cfg.k & 3u) == 0u) && (c0 + 64u <= cfg.k);
  const uint wpb = (cfg.bits == 32u) ? 4u : 8u;
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  const uint sg_m = sg >> 2;  /* 0..1 (rows 0..15, 16..31) */
  const uint sg_k = sg & 3u;  /* 0..3 (cols 0..15, 16..31, 32..47, 48..63) */

  simdgroup_float8x8 d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float comp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const uint row_base = sg_m * 16u + (lane >> 4) * 8u;
  const uint col_loc = sg_k * 16u + (lane & 15u);

  /* All 256 threads load 32x64 P_tile = 8 floats (2 x float4) per thread, coalesced. */
  const uint p_jr = tid >> 3;          /* 0..31 */
  const uint p_kc_off = (tid & 7u) * 8u;

  for (uint n0 = 0u; n0 < n_len; n0 += 32u) {
    float4 p0, p1;
    load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, fast_phi, p0, p1);

    if (cfg.bits == 32u) {
      uint q_base = q_base_split + (n0 >> 2);
      uint row = tid >> 3;
      uint q_loc = tid & 7u;
      uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
      threadgroup float4* wdst4 =
          reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
      wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
    } else if (tid < 128u) {
      uint q_base = q_base_split + (n0 >> 3);
      uint row = tid >> 2;
      uint q_loc = tid & 3u;
      uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
      threadgroup float4* wdst4 =
          reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 8u);
      wdst4[0] = poisson16_f4(as_type<ushort4>(w.xy));
      wdst4[1] = poisson16_f4(as_type<ushort4>(w.zw));
    }

    threadgroup float4* pdst4 =
        reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
    pdst4[0] = p0;
    pdst4[1] = p1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint s = 0u; s < 32u; s += 8u) {
      simdgroup_float8x8 mA0, mA1, mB0, mB1;
      simdgroup_load(mA0, W_tile + (sg_m * 16u + 0u) * WS + s, WS);
      simdgroup_load(mA1, W_tile + (sg_m * 16u + 8u) * WS + s, WS);
      simdgroup_load(mB0, P_tile + s * PS + sg_k * 16u + 0u, PS);
      simdgroup_load(mB1, P_tile + s * PS + sg_k * 16u + 8u, PS);
      simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
      simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
      simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
      simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
    }

    if (use_comp && ((((n0 + 32u) & 1023u) == 0u) || (n0 + 32u >= n_len))) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_store(d00, P_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
      simdgroup_store(d01, P_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
      simdgroup_store(d10, P_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
      simdgroup_store(d11, P_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint u = 0u; u < 8u; ++u) {
        neumaier_add(acc[u], comp[u], P_tile[(row_base + u) * CS + col_loc]);
      }
      d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!use_comp) {
    simdgroup_store(d00, P_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d01, P_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d10, P_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d11, P_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < 8u; ++u) {
      acc[u] = P_tile[(row_base + u) * CS + col_loc];
    }
  }

  uint gc = c0 + col_loc;
  if (gc < cfg.k) {
    for (uint u = 0u; u < 8u; ++u) {
      uint gb = b0 + row_base + u;
      if (gb < cfg.B) {
        out_s[ulong(gb) * ulong(cfg.k) + ulong(gc)] = float2(acc[u], comp[u]);
      }
    }
  }
}

/* =========================================================================
 * Split-N Neumaier reduction across n_splits partial float2 tiles.
 * ========================================================================= */
struct ReduceCfg {
  uint out_elems;
  uint n_splits;
  uint use_comp;
  uint pad;
};

kernel void implicit_gemm_reduce_splits(device const float2* partial [[buffer(0)]],
                                        device float2*       out     [[buffer(1)]],
                                        constant ReduceCfg&  rcfg    [[buffer(2)]],
                                        uint idx [[thread_position_in_grid]]) {
  if (idx >= rcfg.out_elems) return;
  float acc = 0.0f;
  float comp = 0.0f;
  ulong stride = ulong(rcfg.out_elems);
  if (rcfg.use_comp != 0u) {
    for (uint s = 0u; s < rcfg.n_splits; ++s) {
      float2 p = partial[ulong(s) * stride + ulong(idx)];
      neumaier_add(acc, comp, p.x);
      neumaier_add(acc, comp, p.y);
    }
  } else {
    for (uint s = 0u; s < rcfg.n_splits; ++s) {
      acc += partial[ulong(s) * stride + ulong(idx)].x;
    }
  }
  out[idx] = float2(acc, comp);
}
