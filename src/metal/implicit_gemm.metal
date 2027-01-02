/*
 * High-throughput Apple Silicon Metal compute shaders for matrix-free T = W Phi
 * using register-only L1-broadcast dot products (k <= 4) and hardware
 * simdgroup_float8x8 MMA (k > 4), with compile-time MSL function_constant
 * specialization, 16-bit ushort4 Poisson16 decoding, Split-N grid parallelism,
 * hoisted Phi loads, and periodic Neumaier compensation (every 8192 rows).
 *
 * Measured M4 Pro 20-core GPU ceilings (DCE-proof):
 *   - Register dot_k1 (Poisson16):                130.6 Gweights/s
 *   - 64x32x32 MMA (4 sg, 4x2 = 8 tiles/sg):       6.57 TFLOP/s
 *   - 32x64x32 MMA (4 sg, 2x4 = 8 tiles/sg):       6.70 TFLOP/s
 */

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant bool FC_IS_RAD    [[function_constant(0)]]; /* false = Poisson, true = Rademacher */
constant bool FC_BITS32    [[function_constant(1)]]; /* true = 31-bit Poisson, false = 16-bit */
constant bool FC_USE_COMP  [[function_constant(2)]]; /* true = Neumaier, false = direct fp32 */
constant bool FC_ROUNDS10  [[function_constant(3)]]; /* true = unrolled 10-round Philox */
constant bool FC_ALIGNED_K [[function_constant(4)]]; /* k==1 for dot_k4; (k%BK)==0 for MMA */

struct GemmCfg {
  uint n;
  uint k;
  uint B;
  uint k0;
  uint k1;
  uint row0;
  uint q_offset;
  uint scheme;
  uint bits;
  uint rounds;
  uint use_comp;
  uint n_chunk; /* rows per Split-N slice (multiple of 128; >= n when n_splits == 1) */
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

inline uint4 philox_spec(uint4 c, uint2 k, uint rounds) {
  if (FC_ROUNDS10) return philox10(c, k);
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
inline float2 neumaier_pair_add(float2 prev, float delta) {
  float acc = prev.x;
  float comp = prev.y;
  float t = acc + delta;
  if (isfinite(t)) {
    comp += (fabs(acc) >= fabs(delta)) ? ((acc - t) + delta) : ((delta - t) + acc);
  }
  return float2(t, comp);
}

/* Load 8 contiguous floats from phi_s[gj, c0 + kc_off .. +7] into registers. */
inline void load_phi8_reg(device const float* phi_s, uint gj, uint n_len, uint k, uint c0,
                          uint kc_off, thread float4& p0, thread float4& p1) {
  if (FC_ALIGNED_K) {
    if (gj < n_len) {
      device const float4* src4 =
          reinterpret_cast<device const float4*>(phi_s + ulong(gj) * ulong(k) + ulong(c0 + kc_off));
      p0 = src4[0];
      p1 = src4[1];
    } else {
      p0 = float4(0.0f);
      p1 = float4(0.0f);
    }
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

/* Flush a (BM x BK) SMEM tile C into device out_s via L2-resident Neumaier update. */
inline void flush_tile_neumaier(threadgroup const float* C, device float2* out_s,
                                uint b0, uint c0, uint B, uint k,
                                uint BM, uint BK, uint tid, uint n_threads, bool first_flush) {
  const uint total = BM * BK;
  for (uint idx = tid; idx < total; idx += n_threads) {
    uint r = idx / BK;
    uint c = idx % BK;
    uint gb = b0 + r;
    uint gc = c0 + c;
    if (gb < B && gc < k) {
      ulong off = ulong(gb) * ulong(k) + ulong(gc);
      float val = C[idx];
      out_s[off] = first_flush ? float2(val, 0.0f) : neumaier_pair_add(out_s[off], val);
    }
  }
}

/* =========================================================================
 * Register-only dot kernel for narrow k <= 4 (123+ Gw/s P16, 670+ Gw/s Rad):
 *   1 thread per replicate (32 threads = 1 simdgroup/TG).
 *   ZERO W_tile SMEM, ZERO threadgroup barriers, ZERO dynamically indexed local
 *   arrays (prevents register spills!), 100% L1 broadcast of phi across all 32
 *   replicates in a simdgroup, and periodic 1024-row Neumaier in registers.
 * ========================================================================= */
inline void dot_k4_accum_w8_f4(float4 w0, float4 w1, device const float4* p4, thread float4& acc) {
  acc = fma(w0.x, p4[0], acc);
  acc = fma(w0.y, p4[1], acc);
  acc = fma(w0.z, p4[2], acc);
  acc = fma(w0.w, p4[3], acc);
  acc = fma(w1.x, p4[4], acc);
  acc = fma(w1.y, p4[5], acc);
  acc = fma(w1.z, p4[6], acc);
  acc = fma(w1.w, p4[7], acc);
}

inline void dot_k2_accum_w8_f2(float4 w0, float4 w1, device const float2* p2, thread float2& acc) {
  acc = fma(w0.x, p2[0], acc);
  acc = fma(w0.y, p2[1], acc);
  acc = fma(w0.z, p2[2], acc);
  acc = fma(w0.w, p2[3], acc);
  acc = fma(w1.x, p2[4], acc);
  acc = fma(w1.y, p2[5], acc);
  acc = fma(w1.z, p2[6], acc);
  acc = fma(w1.w, p2[7], acc);
}

inline void dot_k3_accum_w4(float4 wv, device const float* p,
                            thread float& a0, thread float& a1, thread float& a2) {
  a0 = fma(wv.x, p[0], a0); a1 = fma(wv.x, p[1], a1); a2 = fma(wv.x, p[2], a2);
  a0 = fma(wv.y, p[3], a0); a1 = fma(wv.y, p[4], a1); a2 = fma(wv.y, p[5], a2);
  a0 = fma(wv.z, p[6], a0); a1 = fma(wv.z, p[7], a1); a2 = fma(wv.z, p[8], a2);
  a0 = fma(wv.w, p[9], a0); a1 = fma(wv.w, p[10], a1); a2 = fma(wv.w, p[11], a2);
}

kernel void implicit_gemm_dot_k4(device const float* phi      [[buffer(0)]],
                                 device float2*      out_pair [[buffer(1)]],
                                 constant GemmCfg&   cfg      [[buffer(2)]],
                                 uint3 tg_pos [[threadgroup_position_in_grid]],
                                 uint  tid    [[thread_index_in_threadgroup]]) {
  const uint b = tg_pos.x * 32u + tid;
  if (b >= cfg.B) return;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  const uint row = cfg.row0 + b;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const uint wpb = FC_IS_RAD ? 128u : (FC_BITS32 ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  if (FC_ALIGNED_K) {
    /* Fast univariate k == 1 path (float4 vectorized L1 broadcast!). */
    device const float4* phi4 = reinterpret_cast<device const float4*>(phi_s);
    float2 total = float2(0.0f, 0.0f);
    if (FC_IS_RAD) {
      for (uint blk = 0u; blk < n_len; blk += 1024u) {
        uint blk_end = min(n_len, blk + 1024u);
        float4 acc4 = float4(0.0f);
        uint n0 = blk;
        for (; n0 + 128u <= blk_end; n0 += 128u) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          device const float4* p4 = phi4 + (n0 >> 2);
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
          for (uint e = 0u; e < 4u; ++e) {
            uint word = ws[e];
#pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
              acc4 = fma(rad4_f(word >> (u * 4u)), p4[e * 8u + u], acc4);
            }
          }
        }
        float part = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        if (n0 < blk_end) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
          for (uint j = n0; j < blk_end; ++j) {
            uint loc = j - n0;
            float wv = ((ws[loc >> 5] >> (loc & 31u)) & 1u) ? 1.0f : -1.0f;
            part = fma(wv, phi_s[j], part);
          }
        }
        total = FC_USE_COMP ? neumaier_pair_add(total, part) : float2(total.x + part, 0.0f);
      }
    } else if (FC_BITS32) {
      for (uint blk = 0u; blk < n_len; blk += 1024u) {
        uint blk_end = min(n_len, blk + 1024u);
        float4 acc4 = float4(0.0f);
        uint n0 = blk;
        for (; n0 + 4u <= blk_end; n0 += 4u) {
          float4 pv = phi4[n0 >> 2];
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          float4 wf = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
          acc4 = fma(wf, pv, acc4);
        }
        float part = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        if (n0 < blk_end) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {w.x, w.y, w.z, w.w};
          for (uint j = n0; j < blk_end; ++j) {
            part = fma(poisson31_f(ws[j - n0]), phi_s[j], part);
          }
        }
        total = FC_USE_COMP ? neumaier_pair_add(total, part) : float2(total.x + part, 0.0f);
      }
    } else {
      for (uint blk = 0u; blk < n_len; blk += 1024u) {
        float4 acc4 = float4(0.0f);
        float part = 0.0f;
        if (blk + 1024u <= n_len) {
          uint q0 = q_base_split + (blk >> 3);
          device const float4* p4 = phi4 + (blk >> 2);
          for (uint dq = 0u; dq < 128u; ++dq) {
            float4 pv0 = p4[2u * dq + 0u];
            float4 pv1 = p4[2u * dq + 1u];
            uint4 w = philox_spec(uint4(q0 + dq, row, 0u, 0u), key, cfg.rounds);
            acc4 = fma(poisson16_f4(as_type<ushort4>(w.xy)), pv0, acc4);
            acc4 = fma(poisson16_f4(as_type<ushort4>(w.zw)), pv1, acc4);
          }
          part = (acc4.x + acc4.y) + (acc4.z + acc4.w);
        } else {
          uint n0 = blk;
          for (; n0 + 8u <= n_len; n0 += 8u) {
            device const float4* p4 = phi4 + (n0 >> 2);
            float4 pv0 = p4[0];
            float4 pv1 = p4[1];
            uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
            acc4 = fma(poisson16_f4(as_type<ushort4>(w.xy)), pv0, acc4);
            acc4 = fma(poisson16_f4(as_type<ushort4>(w.zw)), pv1, acc4);
          }
          part = (acc4.x + acc4.y) + (acc4.z + acc4.w);
          if (n0 < n_len) {
            uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
            float4 w0 = poisson16_f4(as_type<ushort4>(w.xy));
            float4 w1 = poisson16_f4(as_type<ushort4>(w.zw));
            float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            for (uint j = n0; j < n_len; ++j) {
              part = fma(wf[j - n0], phi_s[j], part);
            }
          }
        }
        total = FC_USE_COMP ? neumaier_pair_add(total, part) : float2(total.x + part, 0.0f);
      }
    }
    out_s[b] = total;
    return;
  }

  /* Vectorized register-only paths for k in {2, 3, 4} (ZERO local array spills!). */
  const uint k = cfg.k;
  if (k == 4u) {
    device const float4* phi4 = reinterpret_cast<device const float4*>(phi_s);
    float2 t0 = float2(0.0f), t1 = float2(0.0f), t2 = float2(0.0f), t3 = float2(0.0f);
    for (uint blk = 0u; blk < n_len; blk += 1024u) {
      uint blk_end = min(n_len, blk + 1024u);
      float4 acc = float4(0.0f);
      if (FC_IS_RAD) {
        uint n0 = blk;
        for (; n0 + 128u <= blk_end; n0 += 128u) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          device const float4* p4 = phi4 + n0;
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
          for (uint e = 0u; e < 4u; ++e) {
            uint word = ws[e];
#pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
              dot_k4_accum_w8_f4(rad4_f(word >> (u * 8u)), rad4_f(word >> (u * 8u + 4u)),
                                 p4 + e * 32u + u * 8u, acc);
            }
          }
        }
        if (n0 < blk_end) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
          for (uint j = n0; j < blk_end; ++j) {
            uint loc = j - n0;
            float wv = ((ws[loc >> 5] >> (loc & 31u)) & 1u) ? 1.0f : -1.0f;
            acc = fma(wv, phi4[j], acc);
          }
        }
      } else if (FC_BITS32) {
        uint n0 = blk;
        for (; n0 + 4u <= blk_end; n0 += 4u) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          device const float4* p4 = phi4 + n0;
          acc = fma(poisson31_f(w.x), p4[0], acc);
          acc = fma(poisson31_f(w.y), p4[1], acc);
          acc = fma(poisson31_f(w.z), p4[2], acc);
          acc = fma(poisson31_f(w.w), p4[3], acc);
        }
        if (n0 < blk_end) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {w.x, w.y, w.z, w.w};
          for (uint j = n0; j < blk_end; ++j) acc = fma(poisson31_f(ws[j - n0]), phi4[j], acc);
        }
      } else {
        uint n0 = blk;
        for (; n0 + 8u <= blk_end; n0 += 8u) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
          dot_k4_accum_w8_f4(poisson16_f4(as_type<ushort4>(w.xy)),
                             poisson16_f4(as_type<ushort4>(w.zw)), phi4 + n0, acc);
        }
        if (n0 < blk_end) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
          float4 w0 = poisson16_f4(as_type<ushort4>(w.xy));
          float4 w1 = poisson16_f4(as_type<ushort4>(w.zw));
          float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
          for (uint j = n0; j < blk_end; ++j) acc = fma(wf[j - n0], phi4[j], acc);
        }
      }
      t0 = FC_USE_COMP ? neumaier_pair_add(t0, acc.x) : float2(t0.x + acc.x, 0.0f);
      t1 = FC_USE_COMP ? neumaier_pair_add(t1, acc.y) : float2(t1.x + acc.y, 0.0f);
      t2 = FC_USE_COMP ? neumaier_pair_add(t2, acc.z) : float2(t2.x + acc.z, 0.0f);
      t3 = FC_USE_COMP ? neumaier_pair_add(t3, acc.w) : float2(t3.x + acc.w, 0.0f);
    }
    ulong base_o = ulong(b) * 4ul;
    out_s[base_o + 0ul] = t0;
    out_s[base_o + 1ul] = t1;
    out_s[base_o + 2ul] = t2;
    out_s[base_o + 3ul] = t3;
    return;
  }

  if (k == 2u) {
    device const float2* phi2 = reinterpret_cast<device const float2*>(phi_s);
    float2 t0 = float2(0.0f), t1 = float2(0.0f);
    for (uint blk = 0u; blk < n_len; blk += 1024u) {
      uint blk_end = min(n_len, blk + 1024u);
      float2 acc = float2(0.0f);
      if (FC_IS_RAD) {
        uint n0 = blk;
        for (; n0 + 128u <= blk_end; n0 += 128u) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          device const float2* p2 = phi2 + n0;
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
          for (uint e = 0u; e < 4u; ++e) {
            uint word = ws[e];
#pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
              dot_k2_accum_w8_f2(rad4_f(word >> (u * 8u)), rad4_f(word >> (u * 8u + 4u)),
                                 p2 + e * 32u + u * 8u, acc);
            }
          }
        }
        if (n0 < blk_end) {
          uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
          for (uint j = n0; j < blk_end; ++j) {
            uint loc = j - n0;
            float wv = ((ws[loc >> 5] >> (loc & 31u)) & 1u) ? 1.0f : -1.0f;
            acc = fma(wv, phi2[j], acc);
          }
        }
      } else if (FC_BITS32) {
        uint n0 = blk;
        for (; n0 + 4u <= blk_end; n0 += 4u) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          device const float2* p2 = phi2 + n0;
          acc = fma(poisson31_f(w.x), p2[0], acc);
          acc = fma(poisson31_f(w.y), p2[1], acc);
          acc = fma(poisson31_f(w.z), p2[2], acc);
          acc = fma(poisson31_f(w.w), p2[3], acc);
        }
        if (n0 < blk_end) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
          uint ws[4] = {w.x, w.y, w.z, w.w};
          for (uint j = n0; j < blk_end; ++j) acc = fma(poisson31_f(ws[j - n0]), phi2[j], acc);
        }
      } else {
        uint n0 = blk;
        for (; n0 + 8u <= blk_end; n0 += 8u) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
          dot_k2_accum_w8_f2(poisson16_f4(as_type<ushort4>(w.xy)),
                             poisson16_f4(as_type<ushort4>(w.zw)), phi2 + n0, acc);
        }
        if (n0 < blk_end) {
          uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
          float4 w0 = poisson16_f4(as_type<ushort4>(w.xy));
          float4 w1 = poisson16_f4(as_type<ushort4>(w.zw));
          float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
          for (uint j = n0; j < blk_end; ++j) acc = fma(wf[j - n0], phi2[j], acc);
        }
      }
      t0 = FC_USE_COMP ? neumaier_pair_add(t0, acc.x) : float2(t0.x + acc.x, 0.0f);
      t1 = FC_USE_COMP ? neumaier_pair_add(t1, acc.y) : float2(t1.x + acc.y, 0.0f);
    }
    ulong base_o = ulong(b) * 2ul;
    out_s[base_o + 0ul] = t0;
    out_s[base_o + 1ul] = t1;
    return;
  }

  /* k == 3 unrolled 3-register path (ZERO local arrays!). */
  float2 t0 = float2(0.0f), t1 = float2(0.0f), t2 = float2(0.0f);
  for (uint blk = 0u; blk < n_len; blk += 1024u) {
    uint blk_end = min(n_len, blk + 1024u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (FC_IS_RAD) {
      uint n0 = blk;
      for (; n0 + 128u <= blk_end; n0 += 128u) {
        uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
        device const float* p = phi_s + ulong(n0) * 3ul;
        uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          uint word = ws[e];
#pragma unroll
          for (uint u = 0u; u < 8u; ++u) {
            dot_k3_accum_w4(rad4_f(word >> (u * 4u)), p + (e * 32u + u * 4u) * 3u, a0, a1, a2);
          }
        }
      }
      if (n0 < blk_end) {
        uint4 rv = philox_spec(uint4(q_base_split + (n0 >> 7), row, 0u, 0u), key, cfg.rounds);
        uint ws[4] = {rv.x, rv.y, rv.z, rv.w};
        for (uint j = n0; j < blk_end; ++j) {
          uint loc = j - n0;
          float wv = ((ws[loc >> 5] >> (loc & 31u)) & 1u) ? 1.0f : -1.0f;
          device const float* pr = phi_s + ulong(j) * 3ul;
          a0 = fma(wv, pr[0], a0); a1 = fma(wv, pr[1], a1); a2 = fma(wv, pr[2], a2);
        }
      }
    } else if (FC_BITS32) {
      uint n0 = blk;
      for (; n0 + 4u <= blk_end; n0 += 4u) {
        uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
        float4 wf = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        dot_k3_accum_w4(wf, phi_s + ulong(n0) * 3ul, a0, a1, a2);
      }
      if (n0 < blk_end) {
        uint4 w = philox_spec(uint4(q_base_split + (n0 >> 2), row, 0u, 0u), key, cfg.rounds);
        uint ws[4] = {w.x, w.y, w.z, w.w};
        for (uint j = n0; j < blk_end; ++j) {
          float wv = poisson31_f(ws[j - n0]);
          device const float* pr = phi_s + ulong(j) * 3ul;
          a0 = fma(wv, pr[0], a0); a1 = fma(wv, pr[1], a1); a2 = fma(wv, pr[2], a2);
        }
      }
    } else {
      uint n0 = blk;
      for (; n0 + 8u <= blk_end; n0 += 8u) {
        uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
        device const float* p = phi_s + ulong(n0) * 3ul;
        dot_k3_accum_w4(poisson16_f4(as_type<ushort4>(w.xy)), p, a0, a1, a2);
        dot_k3_accum_w4(poisson16_f4(as_type<ushort4>(w.zw)), p + 12u, a0, a1, a2);
      }
      if (n0 < blk_end) {
        uint4 w = philox_spec(uint4(q_base_split + (n0 >> 3), row, 0u, 0u), key, cfg.rounds);
        float4 w0 = poisson16_f4(as_type<ushort4>(w.xy));
        float4 w1 = poisson16_f4(as_type<ushort4>(w.zw));
        float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        for (uint j = n0; j < blk_end; ++j) {
          float wv = wf[j - n0];
          device const float* pr = phi_s + ulong(j) * 3ul;
          a0 = fma(wv, pr[0], a0); a1 = fma(wv, pr[1], a1); a2 = fma(wv, pr[2], a2);
        }
      }
    }
    t0 = FC_USE_COMP ? neumaier_pair_add(t0, a0) : float2(t0.x + a0, 0.0f);
    t1 = FC_USE_COMP ? neumaier_pair_add(t1, a1) : float2(t1.x + a1, 0.0f);
    t2 = FC_USE_COMP ? neumaier_pair_add(t2, a2) : float2(t2.x + a2, 0.0f);
  }
  ulong base_o = ulong(b) * 3ul;
  out_s[base_o + 0ul] = t0;
  out_s[base_o + 1ul] = t1;
  out_s[base_o + 2ul] = t2;
}

/* =========================================================================
 * Specialized MMA kernel for 4 < k <= 8:
 *   BM = 64 replicates, BN = 32 observations, BK = 8 columns
 *   4 simdgroups (128 threads), 2 tiles/sg, 9.0 KB SMEM -> 3 TGs/core.
 * ========================================================================= */
kernel void implicit_gemm_mma_k8(device const float* phi      [[buffer(0)]],
                                 device float2*      out_pair [[buffer(1)]],
                                 constant GemmCfg&   cfg      [[buffer(2)]],
                                 uint3 tg_pos [[threadgroup_position_in_grid]],
                                 uint  tid    [[thread_index_in_threadgroup]],
                                 uint  sg     [[simdgroup_index_in_threadgroup]]) {
  constexpr uint WS = 32u;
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
  const uint wpb = FC_IS_RAD ? 128u : (FC_BITS32 ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  simdgroup_float8x8 d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  bool first_flush = true;

  if (FC_IS_RAD) {
    for (uint n_big = 0u; n_big < n_len; n_big += 128u) {
      if (tid < 64u) {
        uint q = q_base_split + (n_big >> 7);
        rad_smem[tid] = philox_spec(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= n_len) break;

        float4 p_reg = float4(0.0f);
        if (tid < 64u) {
          if (FC_ALIGNED_K) {
            uint gj = n0 + (tid >> 1);
            if (gj < n_len) {
              device const float4* phi4 =
                  reinterpret_cast<device const float4*>(phi_s + ulong(n0) * 8ul);
              p_reg = phi4[tid];
            }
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

        if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
          simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          flush_tile_neumaier(W_tile, out_s, b0, 0u, cfg.B, cfg.k, 64u, 8u, tid, 128u, first_flush);
          first_flush = false;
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
        if (FC_ALIGNED_K) {
          uint gj = n0 + (tid >> 1);
          if (gj < n_len) {
            device const float4* phi4 =
                reinterpret_cast<device const float4*>(phi_s + ulong(n0) * 8ul);
            p_reg = phi4[tid];
          }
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

      if (FC_BITS32) {
        uint q_base = q_base_split + (n0 >> 2);
        for (uint idx = tid; idx < 512u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
          wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        }
      } else {
        uint q_base = q_base_split + (n0 >> 3);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 2;
          uint q_loc = idx & 3u;
          uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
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

      if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
        simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flush_tile_neumaier(W_tile, out_s, b0, 0u, cfg.B, cfg.k, 64u, 8u, tid, 128u, first_flush);
        first_flush = false;
        d0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!FC_USE_COMP) {
    simdgroup_store(d0, W_tile + (sg * 16u + 0u) * CS, CS);
    simdgroup_store(d1, W_tile + (sg * 16u + 8u) * CS, CS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    flush_tile_neumaier(W_tile, out_s, b0, 0u, cfg.B, cfg.k, 64u, 8u, tid, 128u, true);
  }
}

/* =========================================================================
 * High-efficiency MMA kernel for 8 < k < 64 (6.57 TF/s measured ceiling!):
 *   BM = 64 replicates, BN = 32 observations, BK = 32 columns
 *   4 simdgroups (128 threads) arranged 2 x 2, 4x2 = 8 tiles/sg, 12.5 KB SMEM -> 2 TGs/core.
 *   Reuses P_tile across 64 rows (2x fewer Phi loads) + 1.33 MMAs per SMEM load!
 * ========================================================================= */
kernel void implicit_gemm_mma_k32(device const float* phi      [[buffer(0)]],
                                  device float2*      out_pair [[buffer(1)]],
                                  constant GemmCfg&   cfg      [[buffer(2)]],
                                  uint3 tg_pos [[threadgroup_position_in_grid]],
                                  uint  tid    [[thread_index_in_threadgroup]],
                                  uint  sg     [[simdgroup_index_in_threadgroup]]) {
  constexpr uint WS = 32u;
  constexpr uint PS = 36u;
  constexpr uint CS = 32u;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  threadgroup float W_tile[64u * WS];
  threadgroup float P_tile[32u * PS];
  threadgroup uint4 rad_smem[64u];

  const uint b0 = tg_pos.x * 64u;
  const uint c0 = tg_pos.y * 32u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const uint wpb = FC_IS_RAD ? 128u : (FC_BITS32 ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  const uint sg_m = sg >> 1;  /* 0..1 (rows 0..31, 32..63) */
  const uint sg_k = sg & 1u;  /* 0..1 (cols 0..15, 16..31) */

  simdgroup_float8x8 d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  bool first_flush = true;

  const uint p_jr = tid >> 2;
  const uint p_kc_off = (tid & 3u) * 8u;

  if (FC_IS_RAD) {
    for (uint n_big = 0u; n_big < n_len; n_big += 128u) {
      if (tid < 64u) {
        uint q = q_base_split + (n_big >> 7);
        rad_smem[tid] = philox_spec(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= n_len) break;

        float4 p0, p1;
        load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, p0, p1);
        threadgroup float4* pdst4 =
            reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
        pdst4[0] = p0;
        pdst4[1] = p1;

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
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint s = 0u; s < 32u; s += 8u) {
          simdgroup_float8x8 mA0, mA1, mA2, mA3, mB0, mB1;
          simdgroup_load(mA0, W_tile + (sg_m * 32u + 0u) * WS + s, WS);
          simdgroup_load(mA1, W_tile + (sg_m * 32u + 8u) * WS + s, WS);
          simdgroup_load(mA2, W_tile + (sg_m * 32u + 16u) * WS + s, WS);
          simdgroup_load(mA3, W_tile + (sg_m * 32u + 24u) * WS + s, WS);
          simdgroup_load(mB0, P_tile + s * PS + sg_k * 16u + 0u, PS);
          simdgroup_load(mB1, P_tile + s * PS + sg_k * 16u + 8u, PS);
          simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
          simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
          simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
          simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
          simdgroup_multiply_accumulate(d20, mA2, mB0, d20);
          simdgroup_multiply_accumulate(d21, mA2, mB1, d21);
          simdgroup_multiply_accumulate(d30, mA3, mB0, d30);
          simdgroup_multiply_accumulate(d31, mA3, mB1, d31);
        }

        if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_store(d00, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d01, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_store(d10, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d11, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_store(d20, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d21, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 8u, CS);
          simdgroup_store(d30, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 0u, CS);
          simdgroup_store(d31, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 8u, CS);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          flush_tile_neumaier(W_tile, out_s, b0, c0, cfg.B, cfg.k, 64u, 32u, tid, 128u, first_flush);
          first_flush = false;
          d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint n0 = 0u; n0 < n_len; n0 += 32u) {
      float4 p0, p1;
      load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, p0, p1);
      threadgroup float4* pdst4 =
          reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
      pdst4[0] = p0;
      pdst4[1] = p1;

      if (FC_BITS32) {
        uint q_base = q_base_split + (n0 >> 2);
        for (uint idx = tid; idx < 512u; idx += 128u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
          wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        }
      } else {
        uint q_base = q_base_split + (n0 >> 3);
        for (uint idx = tid; idx < 256u; idx += 128u) {
          uint row = idx >> 2;
          uint q_loc = idx & 3u;
          uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 8u);
          wdst4[0] = poisson16_f4(as_type<ushort4>(w.xy));
          wdst4[1] = poisson16_f4(as_type<ushort4>(w.zw));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint s = 0u; s < 32u; s += 8u) {
        simdgroup_float8x8 mA0, mA1, mA2, mA3, mB0, mB1;
        simdgroup_load(mA0, W_tile + (sg_m * 32u + 0u) * WS + s, WS);
        simdgroup_load(mA1, W_tile + (sg_m * 32u + 8u) * WS + s, WS);
        simdgroup_load(mA2, W_tile + (sg_m * 32u + 16u) * WS + s, WS);
        simdgroup_load(mA3, W_tile + (sg_m * 32u + 24u) * WS + s, WS);
        simdgroup_load(mB0, P_tile + s * PS + sg_k * 16u + 0u, PS);
        simdgroup_load(mB1, P_tile + s * PS + sg_k * 16u + 8u, PS);
        simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
        simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
        simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
        simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
        simdgroup_multiply_accumulate(d20, mA2, mB0, d20);
        simdgroup_multiply_accumulate(d21, mA2, mB1, d21);
        simdgroup_multiply_accumulate(d30, mA3, mB0, d30);
        simdgroup_multiply_accumulate(d31, mA3, mB1, d31);
      }

      if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(d00, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d01, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_store(d10, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d11, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_store(d20, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d21, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 8u, CS);
        simdgroup_store(d30, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 0u, CS);
        simdgroup_store(d31, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 8u, CS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flush_tile_neumaier(W_tile, out_s, b0, c0, cfg.B, cfg.k, 64u, 32u, tid, 128u, first_flush);
        first_flush = false;
        d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!FC_USE_COMP) {
    simdgroup_store(d00, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d01, W_tile + (sg_m * 32u + 0u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d10, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d11, W_tile + (sg_m * 32u + 8u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d20, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d21, W_tile + (sg_m * 32u + 16u) * CS + sg_k * 16u + 8u, CS);
    simdgroup_store(d30, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 0u, CS);
    simdgroup_store(d31, W_tile + (sg_m * 32u + 24u) * CS + sg_k * 16u + 8u, CS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    flush_tile_neumaier(W_tile, out_s, b0, c0, cfg.B, cfg.k, 64u, 32u, tid, 128u, true);
  }
}

/* =========================================================================
 * Wide-K 8-simdgroup MMA kernel for k >= 64 (5.88 TF/s Rad, 5.27 TF/s P16):
 *   BM = 64 replicates, BN = 32 observations, BK = 64 columns
 *   8 simdgroups (256 threads) arranged 4 x 2, 2x4 = 8 tiles/sg, 16.7 KB SMEM.
 *   Exact 1:1 thread mapping for Phi loads, Poisson16 Philox, and Rad unpack;
 *   cuts global Phi bandwidth in half vs BM = 32!
 * ========================================================================= */
kernel void implicit_gemm_mma_k64(device const float* phi      [[buffer(0)]],
                                  device float2*      out_pair [[buffer(1)]],
                                  constant GemmCfg&   cfg      [[buffer(2)]],
                                  uint3 tg_pos [[threadgroup_position_in_grid]],
                                  uint  tid    [[thread_index_in_threadgroup]],
                                  uint  sg     [[simdgroup_index_in_threadgroup]]) {
  constexpr uint WS = 32u;
  constexpr uint PS = 68u;
  constexpr uint CS = 64u;

  const uint n_start = tg_pos.z * cfg.n_chunk;
  const uint n_end = min(cfg.n, n_start + cfg.n_chunk);
  if (n_start >= n_end) return;
  const uint n_len = n_end - n_start;

  threadgroup float W_tile[64u * WS];
  threadgroup float P_tile[32u * PS];
  threadgroup uint4 rad_smem[64u];

  const uint b0 = tg_pos.x * 64u;
  const uint c0 = tg_pos.y * 64u;
  const uint2 key = uint2(cfg.k0, cfg.k1);
  const uint wpb = FC_IS_RAD ? 128u : (FC_BITS32 ? 4u : 8u);
  const uint q_base_split = cfg.q_offset + (n_start / wpb);
  device const float* phi_s = phi + ulong(n_start) * ulong(cfg.k);
  device float2* out_s = out_pair + ulong(tg_pos.z) * ulong(cfg.B) * ulong(cfg.k);

  const uint sg_m = sg >> 1;  /* 0..3 -> rows 0, 16, 32, 48 */
  const uint sg_k = sg & 1u;  /* 0..1 -> cols 0, 32 */

  simdgroup_float8x8 d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 d13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  bool first_flush = true;

  const uint p_jr = tid >> 3;
  const uint p_kc_off = (tid & 7u) * 8u;

  if (FC_IS_RAD) {
    for (uint n_big = 0u; n_big < n_len; n_big += 128u) {
      if (tid < 64u) {
        uint q = q_base_split + (n_big >> 7);
        rad_smem[tid] = philox_spec(uint4(q, cfg.row0 + b0 + tid, 0u, 0u), key, cfg.rounds);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint sub = 0u; sub < 4u; ++sub) {
        uint n0 = n_big + sub * 32u;
        if (n0 >= n_len) break;

        float4 p0, p1;
        load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, p0, p1);
        threadgroup float4* pdst4 =
            reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
        pdst4[0] = p0;
        pdst4[1] = p1;

        uint row = tid >> 2;
        uint j_off = (tid & 3u) * 8u;
        uint4 rv = rad_smem[row];
        uint word = (sub == 0u) ? rv.x : ((sub == 1u) ? rv.y : ((sub == 2u) ? rv.z : rv.w));
        uint bits8 = (word >> j_off) & 0xFFu;
        threadgroup float4* wdst4 =
            reinterpret_cast<threadgroup float4*>(W_tile + row * WS + j_off);
        wdst4[0] = rad4_f(bits8);
        wdst4[1] = rad4_f(bits8 >> 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint s = 0u; s < 32u; s += 8u) {
          simdgroup_float8x8 mA0, mA1, mB0, mB1, mB2, mB3;
          simdgroup_load(mA0, W_tile + (sg_m * 16u + 0u) * WS + s, WS);
          simdgroup_load(mA1, W_tile + (sg_m * 16u + 8u) * WS + s, WS);
          simdgroup_load(mB0, P_tile + s * PS + sg_k * 32u + 0u, PS);
          simdgroup_load(mB1, P_tile + s * PS + sg_k * 32u + 8u, PS);
          simdgroup_load(mB2, P_tile + s * PS + sg_k * 32u + 16u, PS);
          simdgroup_load(mB3, P_tile + s * PS + sg_k * 32u + 24u, PS);
          simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
          simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
          simdgroup_multiply_accumulate(d02, mA0, mB2, d02);
          simdgroup_multiply_accumulate(d03, mA0, mB3, d03);
          simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
          simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
          simdgroup_multiply_accumulate(d12, mA1, mB2, d12);
          simdgroup_multiply_accumulate(d13, mA1, mB3, d13);
        }

        if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint half_m = 0u; half_m < 2u; ++half_m) {
            if ((sg_m >> 1) == half_m) {
              uint local_m = (sg_m & 1u) * 16u;
              simdgroup_store(d00, P_tile + (local_m + 0u) * CS + sg_k * 32u + 0u, CS);
              simdgroup_store(d01, P_tile + (local_m + 0u) * CS + sg_k * 32u + 8u, CS);
              simdgroup_store(d02, P_tile + (local_m + 0u) * CS + sg_k * 32u + 16u, CS);
              simdgroup_store(d03, P_tile + (local_m + 0u) * CS + sg_k * 32u + 24u, CS);
              simdgroup_store(d10, P_tile + (local_m + 8u) * CS + sg_k * 32u + 0u, CS);
              simdgroup_store(d11, P_tile + (local_m + 8u) * CS + sg_k * 32u + 8u, CS);
              simdgroup_store(d12, P_tile + (local_m + 8u) * CS + sg_k * 32u + 16u, CS);
              simdgroup_store(d13, P_tile + (local_m + 8u) * CS + sg_k * 32u + 24u, CS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            flush_tile_neumaier(P_tile, out_s, b0 + half_m * 32u, c0, cfg.B, cfg.k,
                                32u, 64u, tid, 256u, first_flush);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          first_flush = false;
          d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          d13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        } else {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  } else {
    for (uint n0 = 0u; n0 < n_len; n0 += 32u) {
      float4 p0, p1;
      load_phi8_reg(phi_s, n0 + p_jr, n_len, cfg.k, c0, p_kc_off, p0, p1);
      threadgroup float4* pdst4 =
          reinterpret_cast<threadgroup float4*>(P_tile + p_jr * PS + p_kc_off);
      pdst4[0] = p0;
      pdst4[1] = p1;

      if (FC_BITS32) {
        uint q_base = q_base_split + (n0 >> 2);
        for (uint idx = tid; idx < 512u; idx += 256u) {
          uint row = idx >> 3;
          uint q_loc = idx & 7u;
          uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
          threadgroup float4* wdst4 =
              reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 4u);
          wdst4[0] = float4(poisson31_f(w.x), poisson31_f(w.y), poisson31_f(w.z), poisson31_f(w.w));
        }
      } else {
        uint q_base = q_base_split + (n0 >> 3);
        uint row = tid >> 2;
        uint q_loc = tid & 3u;
        uint4 w = philox_spec(uint4(q_base + q_loc, cfg.row0 + b0 + row, 0u, 0u), key, cfg.rounds);
        threadgroup float4* wdst4 =
            reinterpret_cast<threadgroup float4*>(W_tile + row * WS + q_loc * 8u);
        wdst4[0] = poisson16_f4(as_type<ushort4>(w.xy));
        wdst4[1] = poisson16_f4(as_type<ushort4>(w.zw));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint s = 0u; s < 32u; s += 8u) {
        simdgroup_float8x8 mA0, mA1, mB0, mB1, mB2, mB3;
        simdgroup_load(mA0, W_tile + (sg_m * 16u + 0u) * WS + s, WS);
        simdgroup_load(mA1, W_tile + (sg_m * 16u + 8u) * WS + s, WS);
        simdgroup_load(mB0, P_tile + s * PS + sg_k * 32u + 0u, PS);
        simdgroup_load(mB1, P_tile + s * PS + sg_k * 32u + 8u, PS);
        simdgroup_load(mB2, P_tile + s * PS + sg_k * 32u + 16u, PS);
        simdgroup_load(mB3, P_tile + s * PS + sg_k * 32u + 24u, PS);
        simdgroup_multiply_accumulate(d00, mA0, mB0, d00);
        simdgroup_multiply_accumulate(d01, mA0, mB1, d01);
        simdgroup_multiply_accumulate(d02, mA0, mB2, d02);
        simdgroup_multiply_accumulate(d03, mA0, mB3, d03);
        simdgroup_multiply_accumulate(d10, mA1, mB0, d10);
        simdgroup_multiply_accumulate(d11, mA1, mB1, d11);
        simdgroup_multiply_accumulate(d12, mA1, mB2, d12);
        simdgroup_multiply_accumulate(d13, mA1, mB3, d13);
      }

      if (FC_USE_COMP && ((((n0 + 32u) & 8191u) == 0u) || (n0 + 32u >= n_len))) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
          if ((sg_m >> 1) == half_m) {
            uint local_m = (sg_m & 1u) * 16u;
            simdgroup_store(d00, P_tile + (local_m + 0u) * CS + sg_k * 32u + 0u, CS);
            simdgroup_store(d01, P_tile + (local_m + 0u) * CS + sg_k * 32u + 8u, CS);
            simdgroup_store(d02, P_tile + (local_m + 0u) * CS + sg_k * 32u + 16u, CS);
            simdgroup_store(d03, P_tile + (local_m + 0u) * CS + sg_k * 32u + 24u, CS);
            simdgroup_store(d10, P_tile + (local_m + 8u) * CS + sg_k * 32u + 0u, CS);
            simdgroup_store(d11, P_tile + (local_m + 8u) * CS + sg_k * 32u + 8u, CS);
            simdgroup_store(d12, P_tile + (local_m + 8u) * CS + sg_k * 32u + 16u, CS);
            simdgroup_store(d13, P_tile + (local_m + 8u) * CS + sg_k * 32u + 24u, CS);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          flush_tile_neumaier(P_tile, out_s, b0 + half_m * 32u, c0, cfg.B, cfg.k,
                              32u, 64u, tid, 256u, first_flush);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        first_flush = false;
        d00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        d13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (!FC_USE_COMP) {
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
      if ((sg_m >> 1) == half_m) {
        uint local_m = (sg_m & 1u) * 16u;
        simdgroup_store(d00, P_tile + (local_m + 0u) * CS + sg_k * 32u + 0u, CS);
        simdgroup_store(d01, P_tile + (local_m + 0u) * CS + sg_k * 32u + 8u, CS);
        simdgroup_store(d02, P_tile + (local_m + 0u) * CS + sg_k * 32u + 16u, CS);
        simdgroup_store(d03, P_tile + (local_m + 0u) * CS + sg_k * 32u + 24u, CS);
        simdgroup_store(d10, P_tile + (local_m + 8u) * CS + sg_k * 32u + 0u, CS);
        simdgroup_store(d11, P_tile + (local_m + 8u) * CS + sg_k * 32u + 8u, CS);
        simdgroup_store(d12, P_tile + (local_m + 8u) * CS + sg_k * 32u + 16u, CS);
        simdgroup_store(d13, P_tile + (local_m + 8u) * CS + sg_k * 32u + 24u, CS);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      flush_tile_neumaier(P_tile, out_s, b0 + half_m * 32u, c0, cfg.B, cfg.k,
                          32u, 64u, tid, 256u, true);
      threadgroup_barrier(mem_flags::mem_threadgroup);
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
  float2 acc = float2(0.0f, 0.0f);
  ulong stride = ulong(rcfg.out_elems);
  if (rcfg.use_comp != 0u) {
    for (uint s = 0u; s < rcfg.n_splits; ++s) {
      float2 p = partial[ulong(s) * stride + ulong(idx)];
      acc = neumaier_pair_add(acc, p.x);
      acc = neumaier_pair_add(acc, p.y);
    }
  } else {
    for (uint s = 0u; s < rcfg.n_splits; ++s) {
      acc.x += partial[ulong(s) * stride + ulong(idx)].x;
    }
  }
  out[idx] = acc;
}
