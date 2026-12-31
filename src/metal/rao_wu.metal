/*
 * Apple Silicon Metal compute shader for the stratified Rao-Wu survey bootstrap.
 */

#include <metal_stdlib>
using namespace metal;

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

/*
 * One threadgroup per replicate. cfg holds [H, start, k0, k1, n - H, record, B].
 */
kernel void rao_wu_philox(device const float* y      [[buffer(0)]],
                          device const uint*  offset [[buffer(1)]],
                          device const float* scale  [[buffer(2)]],
                          device const uint*  cfg    [[buffer(3)]],
                          device float*       out    [[buffer(4)]],
                          device uint*        index  [[buffer(5)]],
                          uint b     [[threadgroup_position_in_grid]],
                          uint t     [[thread_position_in_threadgroup]],
                          uint T     [[threads_per_threadgroup]],
                          uint lane  [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
  uint H = cfg[0], replicate = cfg[1] + b, draws = cfg[4];
  bool record = b < cfg[5];
  uint2 key = uint2(cfg[2], cfg[3]);
  float acc = 0.0f;
  for (uint h = 0; h < H; ++h) {
    uint first = offset[h], n_h = offset[h + 1] - first;
    if (n_h < 2) continue;
    uint m = n_h - 1, threshold = (0u - n_h) % n_h; /* (2^32 - n_h) mod n_h */
    float part = 0.0f;
    for (uint q = t; 4 * q < m; q += T) {
      uint4 words = philox(uint4(q, replicate, h, 0u), key);
      for (uint e = 0; e < 4 && 4 * q + e < m; ++e) {
        ulong product = ulong(words[e]) * n_h;
        for (uint r = 1; uint(product) < threshold; ++r) {
          product = ulong(philox(uint4(q, replicate, h, r), key)[e]) * n_h;
        }
        uint i = uint(product >> 32);
        part += y[first + i];
        if (record) index[b * draws + first - h + 4 * q + e] = i;
      }
    }
    acc += scale[h] * part;
  }
  threadgroup float partial[32];
  acc = simd_sum(acc);
  if (lane == 0) partial[group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    acc = simd_sum(lane < (T + 31) / 32 ? partial[lane] : 0.0f);
    if (lane == 0) out[b] = acc;
  }
}
