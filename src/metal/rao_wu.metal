/*
 * Apple Silicon Metal compute shaders for the stratified Rao-Wu survey bootstrap.
 *
 * Kernels:
 *   - rao_wu_philox_thread / _rec:    one thread per replicate (100% SIMT-uniform
 *     control flow across strata of any size, zero barriers, optimal for B >= 4096
 *     or many small strata)
 *   - rao_wu_philox_simdgroup / _rec: one 32-lane simdgroup per replicate with
 *     straight-line unrolled Lemire draws (optimal for small/moderate B)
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

/* Philox4x32-10 (Salmon et al., 2011). */
inline uint4 philox(uint4 c, uint2 k) {
  for (int round = 0; round < 10; ++round) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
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

/*
 * One thread per replicate: all 32 lanes in a simdgroup walk the exact same
 * stratum h and block q in lockstep (100% lane utilization even at small n_h,
 * zero simd_sum, zero threadgroup barriers).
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

    float part = 0.0f;
    for (uint q = 0u; q < full_blocks; ++q) {
      uint4 w = philox(uint4(q, replicate, h, 0u), key);
      uint i0 = lemire_word(w.x, q, 0u, replicate, h, n_h, thresh, key);
      uint i1 = lemire_word(w.y, q, 1u, replicate, h, n_h, thresh, key);
      uint i2 = lemire_word(w.z, q, 2u, replicate, h, n_h, thresh, key);
      uint i3 = lemire_word(w.w, q, 3u, replicate, h, n_h, thresh, key);
      part += (y_h[i0] + y_h[i1]) + (y_h[i2] + y_h[i3]);
      if (rec_row) {
        ulong dst = rec_h + 4ul * ulong(q);
        index[dst + 0ul] = i0;
        index[dst + 1ul] = i1;
        index[dst + 2ul] = i2;
        index[dst + 3ul] = i3;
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

/* One 32-lane simdgroup per replicate with straight-line unrolled Lemire draws. */
template <bool kRecord>
inline void rao_wu_simdgroup_impl(device const float* y,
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
  uint b = tg_id * num_groups + group;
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

    float part = 0.0f;
    for (uint q = lane; q < full_blocks; q += simd_w) {
      uint4 w = philox(uint4(q, replicate, h, 0u), key);
      uint i0 = lemire_word(w.x, q, 0u, replicate, h, n_h, thresh, key);
      uint i1 = lemire_word(w.y, q, 1u, replicate, h, n_h, thresh, key);
      uint i2 = lemire_word(w.z, q, 2u, replicate, h, n_h, thresh, key);
      uint i3 = lemire_word(w.w, q, 3u, replicate, h, n_h, thresh, key);
      part += (y_h[i0] + y_h[i1]) + (y_h[i2] + y_h[i3]);
      if (rec_row) {
        ulong dst = rec_h + 4ul * ulong(q);
        index[dst + 0ul] = i0;
        index[dst + 1ul] = i1;
        index[dst + 2ul] = i2;
        index[dst + 3ul] = i3;
      }
    }
    if (rem > 0u && lane == 0u) {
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

  acc = simd_sum(acc);
  if (lane == 0u) out[b] = acc;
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
  rao_wu_simdgroup_impl<false>(y, offset, scale, cfg, out, index, threshold,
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
  rao_wu_simdgroup_impl<true>(y, offset, scale, cfg, out, index, threshold,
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
