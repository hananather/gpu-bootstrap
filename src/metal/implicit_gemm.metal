/*
 * Apple Silicon Metal compute shaders for matrix-free T = W Phi using hardware
 * simdgroup_float8x8 MMA (`simdgroup_multiply_accumulate`) and Neumaier
 * compensated summation across n-tiles.
 *
 * Weight generation matches the CPU and CUDA 2D Philox4x32-r counter layout
 * (q_offset + q, row0 + b, 0, 0) bit-for-bit across Poisson16, Poisson32, and
 * Rademacher 1-bit schemes, including sharded execution via col0.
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
  uint scheme;   /* 0 = Poisson, 1 = Rademacher */
  uint bits;     /* 16 or 32 for Poisson */
  uint rounds;   /* >= 1 */
  uint use_comp; /* 1 = Neumaier compensated every 64 rows, 0 = direct fp32 */
  uint pad;
};

/* Parameterized Philox4x32-r (Salmon et al., 2011). */
inline uint4 philox_r(uint4 c, uint2 k, uint rounds) {
  for (uint round = 0u; round < rounds; ++round) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

/* 16-bit 3-step binary search Poisson(1) CDF inversion (matches GB_CDF16). */
inline float poisson16_f(uint u16) {
  int u = int(u16);
  int t1 = int(u >= 64292);
  int t2 = int(u >= (t1 ? 65497 : 48219));
  int t3 = int(u >= (t1 ? (t2 ? 65531 : 65296) : (t2 ? 60273 : 24109)));
  return float(4 * t1 + 2 * t2 + t3);
}

/* 31-bit Poisson(1) CDF inversion (matches GB_CDF31). */
inline float poisson31_f(uint r) {
  int u = int(r >> 1);
  int w = int(u >= 790015084) + int(u >= 1580030169) + int(u >= 1975037711) +
          int(u >= 2106706892) + int(u >= 2139624187) + int(u >= 2146207646) +
          int(u >= 2147304889) + int(u >= 2147461638) + int(u >= 2147481232);
  return float(w);
}

/* Neumaier compensated update (compiled with MTLMathModeSafe / fastMathEnabled=NO). */
inline void neumaier_add(thread float& acc, thread float& comp, float delta) {
  float t = acc + delta;
  if (isfinite(t)) {
    comp += (fabs(acc) >= fabs(delta)) ? ((acc - t) + delta) : ((delta - t) + acc);
  }
  acc = t;
}

/*
 * Specialized MMA kernel for k <= 8:
 *   - Threadgroup tile: BM = 32 replicates, BN = 64 observations, BK = 8 columns
 *   - 4 simdgroups (128 threads), each computing 8 x 8 via simdgroup_float8x8
 *   - 1 Neumaier flush per 64-row tile, only 2 (acc, comp) pairs per thread
 */
kernel void implicit_gemm_mma_k8(device const float* phi      [[buffer(0)]],
                                 device float2*      out_pair [[buffer(1)]],
                                 constant GemmCfg&   cfg      [[buffer(2)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]],
                                 uint  tid    [[thread_index_in_threadgroup]],
                                 uint  sg     [[simdgroup_index_in_threadgroup]],
                                 uint  lane   [[thread_index_in_simdgroup]]) {
  constexpr uint WS = 68u;
  constexpr uint PS = 8u;
  constexpr uint CS = 8u;

  threadgroup float W_tile[32u * WS];
  threadgroup float P_tile[64u * PS];
  threadgroup float C_tile[32u * CS];
  threadgroup uint4 rad_smem[32u];

  const uint b0 = tg_pos.x * 32u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const bool use_comp = (cfg.use_comp != 0u);

  simdgroup_float8x8 d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  float acc[2] = {0.0f, 0.0f};
  float comp[2] = {0.0f, 0.0f};

  const uint lr0 = sg * 8u + (lane >> 3);
  const uint lc = lane & 7u;

  if (cfg.scheme == 1u) {
    /* Rademacher 1-bit: 1 Philox block per 128 columns per row (2 sub-tiles of 64). */
    for (uint n_big = 0u; n_big < cfg.n; n_big += 128u) {
      if (tid < 32u) {
        uint q = cfg.q_offset + (n_big >> 7);
        rad_smem[tid] = philox_r(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 2u; ++sub) {
        uint n0 = n_big + sub * 64u;
        if (n0 >= cfg.n) break;

        uint row = tid >> 2;
        uint q4 = tid & 3u;
        uint4 rv = rad_smem[row];
        uint word = (sub == 0u) ? ((q4 < 2u) ? rv.x : rv.y) : ((q4 < 2u) ? rv.z : rv.w);
        uint bits16 = (word >> ((q4 & 1u) * 16u)) & 0xFFFFu;
        threadgroup float* wdst = W_tile + row * WS + q4 * 16u;
        for (uint m = 0u; m < 16u; ++m) {
          wdst[m] = ((bits16 >> m) & 1u) ? 1.0f : -1.0f;
        }

        for (uint i = tid; i < 512u; i += 128u) {
          uint jr = i >> 3;
          uint kc = i & 7u;
          uint gj = n0 + jr;
          P_tile[i] = (gj < cfg.n && kc < cfg.k) ? phi[ulong(gj) * ulong(cfg.k) + ulong(kc)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < 64u; s += 8u) {
          simdgroup_float8x8 mA, mB;
          simdgroup_load(mB, P_tile + s * PS, PS);
          simdgroup_load(mA, W_tile + sg * 8u * WS + s, WS);
          simdgroup_multiply_accumulate(d0, mA, mB, d0);
        }

        if (use_comp) {
          simdgroup_store(d0, C_tile + sg * 8u * CS, CS);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          neumaier_add(acc[0], comp[0], C_tile[(lr0 + 0u) * CS + lc]);
          neumaier_add(acc[1], comp[1], C_tile[(lr0 + 4u) * CS + lc]);
          d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    /* Poisson(1): 16-bit (8 weights/block) or 32-bit (4 weights/block). */
    for (uint n0 = 0u; n0 < cfg.n; n0 += 64u) {
      if (cfg.bits == 32u) {
        uint q_base = cfg.q_offset + (n0 >> 2);
        for (uint idx = tid; idx < 512u; idx += 128u) {
          uint row = idx >> 4;
          uint q_loc = idx & 15u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float* wdst = W_tile + row * WS + q_loc * 4u;
          wdst[0] = poisson31_f(w.x);
          wdst[1] = poisson31_f(w.y);
          wdst[2] = poisson31_f(w.z);
          wdst[3] = poisson31_f(w.w);
        }
      } else {
        uint q_base = cfg.q_offset + (n0 >> 3);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float* wdst = W_tile + row * WS + q_loc * 8u;
          wdst[0] = poisson16_f(w.x & 0xFFFFu);
          wdst[1] = poisson16_f(w.x >> 16);
          wdst[2] = poisson16_f(w.y & 0xFFFFu);
          wdst[3] = poisson16_f(w.y >> 16);
          wdst[4] = poisson16_f(w.z & 0xFFFFu);
          wdst[5] = poisson16_f(w.z >> 16);
          wdst[6] = poisson16_f(w.w & 0xFFFFu);
          wdst[7] = poisson16_f(w.w >> 16);
        }
      }

      for (uint i = tid; i < 512u; i += 128u) {
        uint jr = i >> 3;
        uint kc = i & 7u;
        uint gj = n0 + jr;
        P_tile[i] = (gj < cfg.n && kc < cfg.k) ? phi[ulong(gj) * ulong(cfg.k) + ulong(kc)] : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint s = 0u; s < 64u; s += 8u) {
        simdgroup_float8x8 mA, mB;
        simdgroup_load(mB, P_tile + s * PS, PS);
        simdgroup_load(mA, W_tile + sg * 8u * WS + s, WS);
        simdgroup_multiply_accumulate(d0, mA, mB, d0);
      }

      if (use_comp) {
        simdgroup_store(d0, C_tile + sg * 8u * CS, CS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        neumaier_add(acc[0], comp[0], C_tile[(lr0 + 0u) * CS + lc]);
        neumaier_add(acc[1], comp[1], C_tile[(lr0 + 4u) * CS + lc]);
        d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!use_comp) {
    simdgroup_store(d0, C_tile + sg * 8u * CS, CS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    acc[0] = C_tile[(lr0 + 0u) * CS + lc];
    acc[1] = C_tile[(lr0 + 4u) * CS + lc];
    comp[0] = 0.0f;
    comp[1] = 0.0f;
  }

  if (lc < cfg.k) {
    uint gb0 = b0 + lr0;
    uint gb1 = gb0 + 4u;
    if (gb0 < cfg.B) out_pair[ulong(gb0) * ulong(cfg.k) + ulong(lc)] = float2(acc[0], comp[0]);
    if (gb1 < cfg.B) out_pair[ulong(gb1) * ulong(cfg.k) + ulong(lc)] = float2(acc[1], comp[1]);
  }
}

/*
 * General MMA kernel for k > 8:
 *   - Threadgroup tile: BM = 32 replicates, BN = 32 observations, BK = 32 columns
 *   - 4 simdgroups (128 threads) arranged 2 x 2, each computing 16 x 16 via four
 *     simdgroup_float8x8 accumulators
 */
kernel void implicit_gemm_mma_k32(device const float* phi      [[buffer(0)]],
                                  device float2*      out_pair [[buffer(1)]],
                                  constant GemmCfg&   cfg      [[buffer(2)]],
                                  uint2 tg_pos [[threadgroup_position_in_grid]],
                                  uint  tid    [[thread_index_in_threadgroup]],
                                  uint  sg     [[simdgroup_index_in_threadgroup]],
                                  uint  lane   [[thread_index_in_simdgroup]]) {
  constexpr uint WS = 36u;
  constexpr uint PS = 36u;
  constexpr uint CS = 32u;

  threadgroup float W_tile[32u * WS];
  threadgroup float P_tile[32u * PS];
  threadgroup float C_tile[32u * CS];
  threadgroup uint4 rad_smem[32u];

  const uint b0 = tg_pos.x * 32u;
  const uint c0 = tg_pos.y * 32u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const bool use_comp = (cfg.use_comp != 0u);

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
    for (uint n_big = 0u; n_big < cfg.n; n_big += 128u) {
      if (tid < 32u) {
        uint q = cfg.q_offset + (n_big >> 7);
        rad_smem[tid] = philox_r(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= cfg.n) break;

        uint row = tid >> 2;
        uint j_off = (tid & 3u) * 8u;
        uint4 rv = rad_smem[row];
        uint word = (sub == 0u) ? rv.x : ((sub == 1u) ? rv.y : ((sub == 2u) ? rv.z : rv.w));
        uint bits8 = (word >> j_off) & 0xFFu;
        threadgroup float* wdst = W_tile + row * WS + j_off;
        for (uint m = 0u; m < 8u; ++m) {
          wdst[m] = ((bits8 >> m) & 1u) ? 1.0f : -1.0f;
        }

        uint gj = n0 + p_jr;
        threadgroup float* pdst = P_tile + p_jr * PS + p_kc_off;
        if (gj < cfg.n) {
          ulong row_off = ulong(gj) * ulong(cfg.k) + ulong(c0 + p_kc_off);
          for (uint u = 0u; u < 8u; ++u) {
            pdst[u] = (c0 + p_kc_off + u < cfg.k) ? phi[row_off + ulong(u)] : 0.0f;
          }
        } else {
          for (uint u = 0u; u < 8u; ++u) pdst[u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        if (use_comp && (((n0 & 32u) != 0u) || (n0 + 32u >= cfg.n))) {
          simdgroup_store(d00, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d01, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_store(d10, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d11, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          for (uint u = 0u; u < 8u; ++u) {
            neumaier_add(acc[u], comp[u], C_tile[(row_base + u) * CS + col_loc]);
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
    for (uint n0 = 0u; n0 < cfg.n; n0 += 32u) {
      if (cfg.bits == 32u) {
        uint q_base = cfg.q_offset + (n0 >> 2);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float* wdst = W_tile + row * WS + q_loc * 4u;
          wdst[0] = poisson31_f(w.x);
          wdst[1] = poisson31_f(w.y);
          wdst[2] = poisson31_f(w.z);
          wdst[3] = poisson31_f(w.w);
        }
      } else {
        uint q_base = cfg.q_offset + (n0 >> 3);
        uint row = tid >> 2;
        uint q_loc = tid & 3u;
        uint4 w = philox_r(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
        threadgroup float* wdst = W_tile + row * WS + q_loc * 8u;
        wdst[0] = poisson16_f(w.x & 0xFFFFu);
        wdst[1] = poisson16_f(w.x >> 16);
        wdst[2] = poisson16_f(w.y & 0xFFFFu);
        wdst[3] = poisson16_f(w.y >> 16);
        wdst[4] = poisson16_f(w.z & 0xFFFFu);
        wdst[5] = poisson16_f(w.z >> 16);
        wdst[6] = poisson16_f(w.w & 0xFFFFu);
        wdst[7] = poisson16_f(w.w >> 16);
      }

      uint gj = n0 + p_jr;
      threadgroup float* pdst = P_tile + p_jr * PS + p_kc_off;
      if (gj < cfg.n) {
        ulong row_off = ulong(gj) * ulong(cfg.k) + ulong(c0 + p_kc_off);
        for (uint u = 0u; u < 8u; ++u) {
          pdst[u] = (c0 + p_kc_off + u < cfg.k) ? phi[row_off + ulong(u)] : 0.0f;
        }
      } else {
        for (uint u = 0u; u < 8u; ++u) pdst[u] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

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

      if (use_comp && (((n0 & 32u) != 0u) || (n0 + 32u >= cfg.n))) {
        simdgroup_store(d00, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d01, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_store(d10, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d11, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 8u; ++u) {
          neumaier_add(acc[u], comp[u], C_tile[(row_base + u) * CS + col_loc]);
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
    simdgroup_store(d00, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d01, C_tile + (sg_m * 16u + 0u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d10, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d11, C_tile + (sg_m * 16u + 8u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint u = 0u; u < 8u; ++u) {
      acc[u] = C_tile[(row_base + u) * CS + col_loc];
      comp[u] = 0.0f;
    }
  }

  uint gc = c0 + col_loc;
  if (gc < cfg.k) {
    for (uint u = 0u; u < 8u; ++u) {
      uint gb = b0 + row_base + u;
      if (gb < cfg.B) {
        out_pair[ulong(gb) * ulong(cfg.k) + ulong(gc)] = float2(acc[u], comp[u]);
      }
    }
  }
}
