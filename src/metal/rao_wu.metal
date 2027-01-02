/*
 * Apple Silicon Metal compute shaders for the stratified Rao-Wu survey bootstrap.
 *
 * Kernels:
 *   - rao_wu_philox_thread / _rec:    1 thread per replicate (B >= 8192, 100% lane efficiency)
 *   - rao_wu_philox_sub4 / _rec:      4 lanes per replicate via register simd_shuffle_down
 *                                     (1024 <= B < 8192: saturates 20-40 cores at ~94% efficiency)
 *   - rao_wu_philox_simdgroup / _rec: 32 lanes per replicate (small B < 1024)
 *   - rao_wu_philox:                  legacy one-threadgroup-per-replicate kernel
 */

#include <metal_stdlib>
using namespace metal;

constant uint CFG_H = 0;
constant uint CFG_START = 1;
constant uint CFG_K0 = 2;
constant uint CFG_K1 = 3;
constant uint CFG_DRAWS = 4;
constant uint CFG_RECORD = 5;
constant uint CFG_B = 6;

/* Fully unrolled Philox4x32-10 (Salmon et al., 2011). */
inline uint4 philox(uint4 c, uint2 k) {
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

/* 2-way ILP interleaved Philox4x32-10 to saturate 32-bit mul/mulhi pipes. */
inline void philox_x2(thread uint4& c0, thread uint4& c1, uint2 k) {
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    uint hi0a = mulhi(0xD2511F53u, c0.x), lo0a = 0xD2511F53u * c0.x;
    uint hi1a = mulhi(0xCD9E8D57u, c0.z), lo1a = 0xCD9E8D57u * c0.z;
    uint hi0b = mulhi(0xD2511F53u, c1.x), lo0b = 0xD2511F53u * c1.x;
    uint hi1b = mulhi(0xCD9E8D57u, c1.z), lo1b = 0xCD9E8D57u * c1.z;
    c0 = uint4(hi1a ^ c0.y ^ k.x, lo1a, hi0a ^ c0.w ^ k.y, lo0a);
    c1 = uint4(hi1b ^ c1.y ^ k.x, lo1b, hi0b ^ c1.w ^ k.y, lo0b);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
}

/* Exact Lemire bounded draw using native 32-bit mul + mulhi with cold retry loop. */
inline uint lemire_word(uint w, uint q, uint e, uint replicate, uint h, uint n_h,
                        uint threshold, uint2 key) {
  uint lo = w * n_h;
  uint hi = mulhi(w, n_h);
  if (lo < threshold) {
    for (uint r = 1u; lo < threshold; ++r) {
      uint4 again = philox(uint4(q, replicate, h, r), key);
      uint we = (e == 0u) ? again.x : ((e == 1u) ? again.y : ((e == 2u) ? again.z : again.w));
      lo = we * n_h;
      hi = mulhi(we, n_h);
    }
  }
  return hi;
}

/* Fused 4-word Lemire draw: 1 single cold branch instead of 4 per Philox block. */
inline uint4 lemire_block4(uint4 w, uint q, uint replicate, uint h, uint n_h,
                           uint threshold, uint2 key) {
  uint4 hi = uint4(mulhi(w.x, n_h), mulhi(w.y, n_h), mulhi(w.z, n_h), mulhi(w.w, n_h));
  uint lo0 = w.x * n_h;
  uint lo1 = w.y * n_h;
  uint lo2 = w.z * n_h;
  uint lo3 = w.w * n_h;
  if (min(min(lo0, lo1), min(lo2, lo3)) < threshold) {
    if (lo0 < threshold) hi.x = lemire_word(w.x, q, 0u, replicate, h, n_h, threshold, key);
    if (lo1 < threshold) hi.y = lemire_word(w.y, q, 1u, replicate, h, n_h, threshold, key);
    if (lo2 < threshold) hi.z = lemire_word(w.z, q, 2u, replicate, h, n_h, threshold, key);
    if (lo3 < threshold) hi.w = lemire_word(w.w, q, 3u, replicate, h, n_h, threshold, key);
  }
  return hi;
}

/* Fused 8-word Lemire draw: 1 single cold branch across two interleaved Philox blocks. */
inline void lemire_block8(uint4 w0, uint4 w1, uint q0, uint q1, uint replicate, uint h,
                          uint n_h, uint threshold, uint2 key,
                          thread uint4& hi0, thread uint4& hi1) {
  hi0 = uint4(mulhi(w0.x, n_h), mulhi(w0.y, n_h), mulhi(w0.z, n_h), mulhi(w0.w, n_h));
  hi1 = uint4(mulhi(w1.x, n_h), mulhi(w1.y, n_h), mulhi(w1.z, n_h), mulhi(w1.w, n_h));
  uint a0 = w0.x * n_h, a1 = w0.y * n_h, a2 = w0.z * n_h, a3 = w0.w * n_h;
  uint b0 = w1.x * n_h, b1 = w1.y * n_h, b2 = w1.z * n_h, b3 = w1.w * n_h;
  uint m0 = min(min(a0, a1), min(a2, a3));
  uint m1 = min(min(b0, b1), min(b2, b3));
  if (min(m0, m1) < threshold) {
    if (a0 < threshold) hi0.x = lemire_word(w0.x, q0, 0u, replicate, h, n_h, threshold, key);
    if (a1 < threshold) hi0.y = lemire_word(w0.y, q0, 1u, replicate, h, n_h, threshold, key);
    if (a2 < threshold) hi0.z = lemire_word(w0.z, q0, 2u, replicate, h, n_h, threshold, key);
    if (a3 < threshold) hi0.w = lemire_word(w0.w, q0, 3u, replicate, h, n_h, threshold, key);
    if (b0 < threshold) hi1.x = lemire_word(w1.x, q1, 0u, replicate, h, n_h, threshold, key);
    if (b1 < threshold) hi1.y = lemire_word(w1.y, q1, 1u, replicate, h, n_h, threshold, key);
    if (b2 < threshold) hi1.z = lemire_word(w1.z, q1, 2u, replicate, h, n_h, threshold, key);
    if (b3 < threshold) hi1.w = lemire_word(w1.w, q1, 3u, replicate, h, n_h, threshold, key);
  }
}

/*
 * One thread per replicate: all 32 lanes in a simdgroup walk the exact same
 * stratum h and block q in lockstep (100% lane utilization, zero reductions).
 */
template <bool kRecord>
inline void rao_wu_thread_impl(device const float* y,
                               device const uint*  offset,
                               device const float* scale,
                               device const uint*  cfg,
                               device float*       out,
                               device uint*        index,
                               device const uint*  threshold,
                               uint b) {
  if (b >= cfg[CFG_B]) return;

  uint H = cfg[CFG_H];
  uint replicate = cfg[CFG_START] + b;
  uint2 key = uint2(cfg[CFG_K0], cfg[CFG_K1]);
  bool rec_row = kRecord && (b < cfg[CFG_RECORD]);
  ulong row_base = kRecord ? ulong(b) * ulong(cfg[CFG_DRAWS]) : 0ul;

  float acc = 0.0f;
  for (uint h = 0u; h < H; ++h) {
    uint first = offset[h];
    uint n_h = offset[h + 1u] - first;
    if (n_h < 2u) continue;
    uint m = n_h - 1u;
    uint thresh = threshold[h];
    uint full_blocks = m >> 2;
    uint rem = m & 3u;
    ulong rec_h = rec_row ? (row_base + ulong(first - h)) : 0ul;
    device const float* y_h = y + first;

    float part0 = 0.0f;
    float part1 = 0.0f;
    uint q = 0u;
    for (; q + 1u < full_blocks; q += 2u) {
      uint4 w0 = uint4(q, replicate, h, 0u);
      uint4 w1 = uint4(q + 1u, replicate, h, 0u);
      philox_x2(w0, w1, key);
      uint4 idx0, idx1;
      lemire_block8(w0, w1, q, q + 1u, replicate, h, n_h, thresh, key, idx0, idx1);
      part0 += (y_h[idx0.x] + y_h[idx0.y]) + (y_h[idx0.z] + y_h[idx0.w]);
      part1 += (y_h[idx1.x] + y_h[idx1.y]) + (y_h[idx1.z] + y_h[idx1.w]);
      if (rec_row) {
        ulong dst0 = rec_h + 4ul * ulong(q);
        index[dst0 + 0ul] = idx0.x;
        index[dst0 + 1ul] = idx0.y;
        index[dst0 + 2ul] = idx0.z;
        index[dst0 + 3ul] = idx0.w;
        index[dst0 + 4ul] = idx1.x;
        index[dst0 + 5ul] = idx1.y;
        index[dst0 + 6ul] = idx1.z;
        index[dst0 + 7ul] = idx1.w;
      }
    }
    float part = part0 + part1;
    if (q < full_blocks) {
      uint4 w = philox(uint4(q, replicate, h, 0u), key);
      uint4 idx = lemire_block4(w, q, replicate, h, n_h, thresh, key);
      part += (y_h[idx.x] + y_h[idx.y]) + (y_h[idx.z] + y_h[idx.w]);
      if (rec_row) {
        ulong dst = rec_h + 4ul * ulong(q);
        index[dst + 0ul] = idx.x;
        index[dst + 1ul] = idx.y;
        index[dst + 2ul] = idx.z;
        index[dst + 3ul] = idx.w;
      }
    }
    if (rem > 0u) {
      uint4 w = philox(uint4(full_blocks, replicate, h, 0u), key);
      ulong dst = rec_h + 4ul * ulong(full_blocks);
      uint i0 = lemire_word(w.x, full_blocks, 0u, replicate, h, n_h, thresh, key);
      part += y_h[i0];
      if (rec_row) index[dst + 0ul] = i0;
      if (rem > 1u) {
        uint i1 = lemire_word(w.y, full_blocks, 1u, replicate, h, n_h, thresh, key);
        part += y_h[i1];
        if (rec_row) index[dst + 1ul] = i1;
      }
      if (rem > 2u) {
        uint i2 = lemire_word(w.z, full_blocks, 2u, replicate, h, n_h, thresh, key);
        part += y_h[i2];
        if (rec_row) index[dst + 2ul] = i2;
      }
    }
    acc += scale[h] * part;
  }
  out[b] = acc;
}

kernel void rao_wu_philox_thread(device const float* y         [[buffer(0)]],
                                 device const uint*  offset    [[buffer(1)]],
                                 device const float* scale     [[buffer(2)]],
                                 device const uint*  cfg       [[buffer(3)]],
                                 device float*       out       [[buffer(4)]],
                                 device uint*        index     [[buffer(5)]],
                                 device const uint*  threshold [[buffer(6)]],
                                 uint b [[thread_position_in_grid]]) {
  rao_wu_thread_impl<false>(y, offset, scale, cfg, out, index, threshold, b);
}

kernel void rao_wu_philox_thread_rec(device const float* y         [[buffer(0)]],
                                     device const uint*  offset    [[buffer(1)]],
                                     device const float* scale     [[buffer(2)]],
                                     device const uint*  cfg       [[buffer(3)]],
                                     device float*       out       [[buffer(4)]],
                                     device uint*        index     [[buffer(5)]],
                                     device const uint*  threshold [[buffer(6)]],
                                     uint b [[thread_position_in_grid]]) {
  rao_wu_thread_impl<true>(y, offset, scale, cfg, out, index, threshold, b);
}

/*
 * Cooperative sub-warp kernel: kSubW lanes (4 or 32) per replicate with
 * lockstep stratum traversal, 2-way ILP Philox4x32-10, and register-only
 * simd_shuffle_down reduction (zero threadgroup memory, zero barriers).
 */
template <uint kSubW, bool kRecord>
inline void rao_wu_sub_impl(device const float* y,
                            device const uint*  offset,
                            device const float* scale,
                            device const uint*  cfg,
                            device float*       out,
                            device uint*        index,
                            device const uint*  threshold,
                            uint tg_id,
                            uint lane,
                            uint simd_w,
                            uint group,
                            uint num_groups) {
  uint subs_per_sg = (kSubW == 32u) ? 1u : (simd_w / kSubW);
  uint sub_id = (kSubW == 32u) ? 0u : (lane / kSubW);
  uint sub_lane = (kSubW == 32u) ? lane : (lane & (kSubW - 1u));
  uint sub_stride = (kSubW == 32u) ? simd_w : kSubW;

  uint b = (tg_id * num_groups + group) * subs_per_sg + sub_id;
  if (b >= cfg[CFG_B]) return;

  uint H = cfg[CFG_H];
  uint replicate = cfg[CFG_START] + b;
  uint2 key = uint2(cfg[CFG_K0], cfg[CFG_K1]);
  bool rec_row = kRecord && (b < cfg[CFG_RECORD]);
  ulong row_base = kRecord ? ulong(b) * ulong(cfg[CFG_DRAWS]) : 0ul;

  float acc = 0.0f;
  for (uint h = 0u; h < H; ++h) {
    uint first = offset[h];
    uint n_h = offset[h + 1u] - first;
    if (n_h < 2u) continue;
    uint m = n_h - 1u;
    uint thresh = threshold[h];
    uint full_blocks = m >> 2;
    uint rem = m & 3u;
    ulong rec_h = rec_row ? (row_base + ulong(first - h)) : 0ul;
    device const float* y_h = y + first;

    float part0 = 0.0f;
    float part1 = 0.0f;
    uint q = sub_lane;
    uint stride2 = sub_stride * 2u;
    for (; q + sub_stride < full_blocks; q += stride2) {
      uint q1 = q + sub_stride;
      uint4 w0 = uint4(q, replicate, h, 0u);
      uint4 w1 = uint4(q1, replicate, h, 0u);
      philox_x2(w0, w1, key);
      uint4 idx0, idx1;
      lemire_block8(w0, w1, q, q1, replicate, h, n_h, thresh, key, idx0, idx1);
      part0 += (y_h[idx0.x] + y_h[idx0.y]) + (y_h[idx0.z] + y_h[idx0.w]);
      part1 += (y_h[idx1.x] + y_h[idx1.y]) + (y_h[idx1.z] + y_h[idx1.w]);
      if (rec_row) {
        ulong dst0 = rec_h + 4ul * ulong(q);
        index[dst0 + 0ul] = idx0.x;
        index[dst0 + 1ul] = idx0.y;
        index[dst0 + 2ul] = idx0.z;
        index[dst0 + 3ul] = idx0.w;
        ulong dst1 = rec_h + 4ul * ulong(q1);
        index[dst1 + 0ul] = idx1.x;
        index[dst1 + 1ul] = idx1.y;
        index[dst1 + 2ul] = idx1.z;
        index[dst1 + 3ul] = idx1.w;
      }
    }
    float part = part0 + part1;
    if (q < full_blocks) {
      uint4 w = philox(uint4(q, replicate, h, 0u), key);
      uint4 idx = lemire_block4(w, q, replicate, h, n_h, thresh, key);
      part += (y_h[idx.x] + y_h[idx.y]) + (y_h[idx.z] + y_h[idx.w]);
      if (rec_row) {
        ulong dst = rec_h + 4ul * ulong(q);
        index[dst + 0ul] = idx.x;
        index[dst + 1ul] = idx.y;
        index[dst + 2ul] = idx.z;
        index[dst + 3ul] = idx.w;
      }
    }
    if (rem > 0u && sub_lane == 0u) {
      uint4 w = philox(uint4(full_blocks, replicate, h, 0u), key);
      ulong dst = rec_h + 4ul * ulong(full_blocks);
      uint i0 = lemire_word(w.x, full_blocks, 0u, replicate, h, n_h, thresh, key);
      part += y_h[i0];
      if (rec_row) index[dst + 0ul] = i0;
      if (rem > 1u) {
        uint i1 = lemire_word(w.y, full_blocks, 1u, replicate, h, n_h, thresh, key);
        part += y_h[i1];
        if (rec_row) index[dst + 1ul] = i1;
      }
      if (rem > 2u) {
        uint i2 = lemire_word(w.z, full_blocks, 2u, replicate, h, n_h, thresh, key);
        part += y_h[i2];
        if (rec_row) index[dst + 2ul] = i2;
      }
    }
    acc += scale[h] * part;
  }

  if (kSubW == 32u) {
    acc = simd_sum(acc);
  } else {
    if (kSubW >= 16u) acc += simd_shuffle_down(acc, 8u);
    if (kSubW >= 8u)  acc += simd_shuffle_down(acc, 4u);
    if (kSubW >= 4u)  acc += simd_shuffle_down(acc, 2u);
    if (kSubW >= 2u)  acc += simd_shuffle_down(acc, 1u);
  }
  if (sub_lane == 0u) out[b] = acc;
}

kernel void rao_wu_philox_sub4(device const float* y         [[buffer(0)]],
                               device const uint*  offset    [[buffer(1)]],
                               device const float* scale     [[buffer(2)]],
                               device const uint*  cfg       [[buffer(3)]],
                               device float*       out       [[buffer(4)]],
                               device uint*        index     [[buffer(5)]],
                               device const uint*  threshold [[buffer(6)]],
                               uint tg_id      [[threadgroup_position_in_grid]],
                               uint lane       [[thread_index_in_simdgroup]],
                               uint simd_w     [[threads_per_simdgroup]],
                               uint group      [[simdgroup_index_in_threadgroup]],
                               uint num_groups [[simdgroups_per_threadgroup]]) {
  rao_wu_sub_impl<4u, false>(y, offset, scale, cfg, out, index, threshold,
                             tg_id, lane, simd_w, group, num_groups);
}

kernel void rao_wu_philox_sub4_rec(device const float* y         [[buffer(0)]],
                                   device const uint*  offset    [[buffer(1)]],
                                   device const float* scale     [[buffer(2)]],
                                   device const uint*  cfg       [[buffer(3)]],
                                   device float*       out       [[buffer(4)]],
                                   device uint*        index     [[buffer(5)]],
                                   device const uint*  threshold [[buffer(6)]],
                                   uint tg_id      [[threadgroup_position_in_grid]],
                                   uint lane       [[thread_index_in_simdgroup]],
                                   uint simd_w     [[threads_per_simdgroup]],
                                   uint group      [[simdgroup_index_in_threadgroup]],
                                   uint num_groups [[simdgroups_per_threadgroup]]) {
  rao_wu_sub_impl<4u, true>(y, offset, scale, cfg, out, index, threshold,
                            tg_id, lane, simd_w, group, num_groups);
}

kernel void rao_wu_philox_simdgroup(device const float* y         [[buffer(0)]],
                                    device const uint*  offset    [[buffer(1)]],
                                    device const float* scale     [[buffer(2)]],
                                    device const uint*  cfg       [[buffer(3)]],
                                    device float*       out       [[buffer(4)]],
                                    device uint*        index     [[buffer(5)]],
                                    device const uint*  threshold [[buffer(6)]],
                                    uint tg_id      [[threadgroup_position_in_grid]],
                                    uint lane       [[thread_index_in_simdgroup]],
                                    uint simd_w     [[threads_per_simdgroup]],
                                    uint group      [[simdgroup_index_in_threadgroup]],
                                    uint num_groups [[simdgroups_per_threadgroup]]) {
  rao_wu_sub_impl<32u, false>(y, offset, scale, cfg, out, index, threshold,
                              tg_id, lane, simd_w, group, num_groups);
}

kernel void rao_wu_philox_simdgroup_rec(device const float* y         [[buffer(0)]],
                                        device const uint*  offset    [[buffer(1)]],
                                        device const float* scale     [[buffer(2)]],
                                        device const uint*  cfg       [[buffer(3)]],
                                        device float*       out       [[buffer(4)]],
                                        device uint*        index     [[buffer(5)]],
                                        device const uint*  threshold [[buffer(6)]],
                                        uint tg_id      [[threadgroup_position_in_grid]],
                                        uint lane       [[thread_index_in_simdgroup]],
                                        uint simd_w     [[threads_per_simdgroup]],
                                        uint group      [[simdgroup_index_in_threadgroup]],
                                        uint num_groups [[simdgroups_per_threadgroup]]) {
  rao_wu_sub_impl<32u, true>(y, offset, scale, cfg, out, index, threshold,
                             tg_id, lane, simd_w, group, num_groups);
}

/*
 * Legacy one-threadgroup-per-replicate kernel.
 * Host validates num_groups <= min(32, threadExecutionWidth).
 */
kernel void rao_wu_philox(device const float* y      [[buffer(0)]],
                          device const uint*  offset [[buffer(1)]],
                          device const float* scale  [[buffer(2)]],
                          device const uint*  cfg    [[buffer(3)]],
                          device float*       out    [[buffer(4)]],
                          device uint*        index  [[buffer(5)]],
                          uint b          [[threadgroup_position_in_grid]],
                          uint t          [[thread_position_in_threadgroup]],
                          uint T          [[threads_per_threadgroup]],
                          uint lane       [[thread_index_in_simdgroup]],
                          uint group      [[simdgroup_index_in_threadgroup]],
                          uint num_groups [[simdgroups_per_threadgroup]]) {
  uint H = cfg[CFG_H], replicate = cfg[CFG_START] + b, draws = cfg[CFG_DRAWS];
  bool record = b < cfg[CFG_RECORD];
  uint2 key = uint2(cfg[CFG_K0], cfg[CFG_K1]);
  float acc = 0.0f;
  for (uint h = 0u; h < H; ++h) {
    uint first = offset[h], n_h = offset[h + 1u] - first;
    if (n_h < 2u) continue;
    uint m = n_h - 1u, thresh = (0u - n_h) % n_h;
    float part = 0.0f;
    for (uint q = t; 4ul * ulong(q) < ulong(m); q += T) {
      uint4 words = philox(uint4(q, replicate, h, 0u), key);
      for (uint e = 0u; e < 4u && 4ul * ulong(q) + ulong(e) < ulong(m); ++e) {
        uint i = lemire_word(words[e], q, e, replicate, h, n_h, thresh, key);
        part += y[first + i];
        if (record) {
          index[ulong(b) * ulong(draws) + ulong(first - h) + 4ul * ulong(q) + ulong(e)] = i;
        }
      }
    }
    acc += scale[h] * part;
  }
  threadgroup float partial[32];
  acc = simd_sum(acc);
  if (lane == 0u) partial[group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0u) {
    acc = simd_sum(lane < num_groups ? partial[lane] : 0.0f);
    if (lane == 0u) out[b] = acc;
  }
}
