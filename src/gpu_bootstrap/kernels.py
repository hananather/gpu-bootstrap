"""The kernels of the scheme rao_wu_philox: C for the CPU, Metal for Apple GPUs, CUDA for NVIDIA.

Every kernel computes the index form of ``gpu_bootstrap``,

    t*_b - t = sum_h N_h c_h / (n_h - 1) sum_{j=1}^{n_h - 1} ytilde_{I_bj},

with draw j of replicate b in stratum h taken from word j mod 4 of Philox4x32-10 at the
counter (j div 4, b, h, r), and Lemire's exact rejection turning the word into an index. That
is the rule of ``draw_indices``, so the draws of every kernel equal the reference bit for bit,
and each kernel can write the draws of its first ``record`` replicates to prove it.

- ``fused_deviations_cpu``: C, one replicate per loop iteration, split over the cores by
  OpenMP, accumulating in float64. The strong CPU baseline: the same algorithm, compiled. In
  two variants: "scalar" (one Philox block at a time) and "simd" (16 blocks side by side, in
  AVX-512 intrinsics where the CPU has them).
- ``fused_deviations_mps``: Metal, one threadgroup per replicate, through PyTorch.
- ``fused_deviations_cuda``: CUDA, through CuPy, in three variants (the ladder): "block" (one
  block of threads per replicate), "warp" (one warp of 32 threads per replicate) and
  "warp_shared" (as "warp", with ytilde staged in shared memory). ``ResidentLaunch`` is the
  same call with its inputs kept on the device, also as a CUDA Graph.
- ``library_deviations_torch``: the library port, ``torch.randint`` then a gather and a sum.
  A speed baseline only: it uses PyTorch's own generator, not the scheme.

The kernels read ytilde and the scales in float32 on the GPUs, in float64 on the CPU.

References

    Lemire, D. (2019). Fast random integer generation in an interval. ACM Transactions on
        Modeling and Computer Simulation 29(1), 3.
    Salmon, J. K., Moraes, M. A., Dror, R. O. and Shaw, D. E. (2011). Parallel random numbers:
        as easy as 1, 2, 3. Proceedings of SC11, 1-12.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


class KernelResult(NamedTuple):
    """A kernel's t*_b - t, and the draws of the replicates it recorded, strata side by side."""

    deviations: np.ndarray
    indices: np.ndarray


_compiled: dict[str, Any] = {}  # each kernel, compiled at its first use


def kernel_inputs(sample, B: int, key: tuple[int, int], start: int, record: int, dtype=np.float32):
    """The kernel's arrays: ytilde and the scales in ``dtype``, the offsets and cfg in uint32.

    cfg holds H, start, k0, k1, n - H, the number of leading replicates whose draws are
    recorded, and B.
    """

    H = sample.N_h.size
    draws = int(sample.y.size - H)
    cfg = np.array([H, start, key[0], key[1], draws, min(record, B), B], dtype=np.uint32)
    arrays = (
        sample.centred.astype(dtype),
        sample.offset.astype(np.uint32),
        sample.scale.astype(dtype),
        cfg,
    )
    return arrays, draws, int(cfg[5])


CPU_KERNEL = r"""
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011), in place on the counter c.
static void philox(uint32_t c[4], uint32_t k0, uint32_t k1) {
  for (int round = 0; round < 10; ++round) {
    uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
    uint32_t c0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0, c2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
    c[0] = c0, c[1] = (uint32_t)p1, c[2] = c2, c[3] = (uint32_t)p0;
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
}

int threads_available(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// One replicate per iteration of the outer loop; the threads split the replicates.
void rao_wu_philox(const double* y, const int64_t* offset, const double* scale, int64_t H,
                   int64_t B, int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                   int threads, double* out, uint32_t* index) {
  int64_t draws = offset[H] - H;
  #pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t b = 0; b < B; ++b) {
    uint32_t replicate = (uint32_t)(start + b);
    double acc = 0.0;
    for (int64_t h = 0; h < H; ++h) {
      int64_t first = offset[h];
      uint32_t n_h = (uint32_t)(offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1, threshold = (0u - n_h) % n_h;  // (2^32 - n_h) mod n_h
      double part = 0.0;
      for (uint32_t q = 0; 4 * (uint64_t)q < m; ++q) {
        uint32_t words[4] = {q, replicate, (uint32_t)h, 0u};
        philox(words, k0, k1);
        for (uint32_t e = 0; e < 4 && 4 * q + e < m; ++e) {
          uint64_t product = (uint64_t)words[e] * n_h;
          for (uint32_t r = 1; (uint32_t)product < threshold; ++r) {  // Lemire's rejection
            uint32_t again[4] = {q, replicate, (uint32_t)h, r};
            philox(again, k0, k1);
            product = (uint64_t)again[e] * n_h;
          }
          uint32_t i = (uint32_t)(product >> 32);
          part += y[first + i];
          if (b < record) index[b * draws + first - h + 4 * q + e] = i;
        }
      }
      acc += scale[h] * part;
    }
    out[b] = acc;
  }
}

// The vector form: L = 16 Philox blocks side by side, one per vector lane, as on the GPU's
// threads. With AVX-512, `blocks` and `gather_add` are written in intrinsics: one 512-bit
// register holds word e of all 16 blocks. Elsewhere they are plain loops over the lanes,
// which a compiler may vectorize. Both forms add in the same order.
#define L 16

#if defined(__AVX512F__)
#include <immintrin.h>

int simd_bits(void) { return 512; }

// The high and low words of a b in each of 16 lanes. vpmuludq multiplies the even lanes; a
// shift by 32 bits brings the odd lanes to the even places.
static inline void mulhilo(__m512i a, __m512i b, __m512i* hi, __m512i* lo) {
  __m512i even = _mm512_mul_epu32(a, b);
  __m512i odd = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
  *lo = _mm512_mask_blend_epi32(0xAAAA, even, _mm512_slli_epi64(odd, 32));
  *hi = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(even, 32), odd);
}

// i[e][l]: the index of word e of block q + l by Lemire's multiply. Returns 1 if a draw of
// the step needs Lemire's retry.
static int blocks(uint32_t q, uint32_t replicate, uint32_t h, uint32_t n_h, uint32_t threshold,
                  uint32_t k0, uint32_t k1, uint32_t i[4][L]) {
  const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m512i c[4] = {_mm512_add_epi32(_mm512_set1_epi32((int)q), lanes),
                  _mm512_set1_epi32((int)replicate), _mm512_set1_epi32((int)h),
                  _mm512_setzero_si512()};
  for (int round = 0; round < 10; ++round) {  // Philox4x32-10, as in `philox`
    __m512i hi0, lo0, hi1, lo1;
    mulhilo(c[0], _mm512_set1_epi32((int)0xD2511F53u), &hi0, &lo0);
    mulhilo(c[2], _mm512_set1_epi32((int)0xCD9E8D57u), &hi1, &lo1);
    c[0] = _mm512_xor_si512(_mm512_xor_si512(hi1, c[1]), _mm512_set1_epi32((int)k0));
    c[2] = _mm512_xor_si512(_mm512_xor_si512(hi0, c[3]), _mm512_set1_epi32((int)k1));
    c[1] = lo1, c[3] = lo0;
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  __mmask16 rejected = 0;
  for (int e = 0; e < 4; ++e) {
    __m512i hi, lo;
    mulhilo(c[e], _mm512_set1_epi32((int)n_h), &hi, &lo);
    rejected |= _mm512_cmplt_epu32_mask(lo, _mm512_set1_epi32((int)threshold));
    _mm512_storeu_si512(i[e], hi);
  }
  return rejected != 0;
}

// lane[l] += y_h[i[e][l]] for the 4 words of a step, by 8-wide gathers. The gathers read the
// indices as signed 32-bit integers, so n_h must stay below 2^31.
static void gather_add(double lane[L], const double* y_h, uint32_t i[4][L]) {
  __m512d low = _mm512_loadu_pd(lane), high = _mm512_loadu_pd(lane + 8);
  for (int e = 0; e < 4; ++e) {
    __m512i v = _mm512_loadu_si512(i[e]);
    low = _mm512_add_pd(low, _mm512_i32gather_pd(_mm512_castsi512_si256(v), y_h, 8));
    high = _mm512_add_pd(high, _mm512_i32gather_pd(_mm512_extracti64x4_epi64(v, 1), y_h, 8));
  }
  _mm512_storeu_pd(lane, low), _mm512_storeu_pd(lane + 8, high);
}

#else
int simd_bits(void) { return 0; }

static int blocks(uint32_t q, uint32_t replicate, uint32_t h, uint32_t n_h, uint32_t threshold,
                  uint32_t k0, uint32_t k1, uint32_t i[4][L]) {
  uint32_t c[4][L], rejected = 0;
  for (int l = 0; l < L; ++l) c[0][l] = q + l, c[1][l] = replicate, c[2][l] = h, c[3][l] = 0;
  for (int round = 0; round < 10; ++round) {  // Philox4x32-10, as in `philox`
    for (int l = 0; l < L; ++l) {
      uint64_t p0 = (uint64_t)0xD2511F53u * c[0][l], p1 = (uint64_t)0xCD9E8D57u * c[2][l];
      uint32_t c0 = (uint32_t)(p1 >> 32) ^ c[1][l] ^ k0, c2 = (uint32_t)(p0 >> 32) ^ c[3][l] ^ k1;
      c[0][l] = c0, c[1][l] = (uint32_t)p1, c[2][l] = c2, c[3][l] = (uint32_t)p0;
    }
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < L; ++l) {
      uint64_t product = (uint64_t)c[e][l] * n_h;
      i[e][l] = (uint32_t)(product >> 32);
      rejected |= (uint32_t)product < threshold;
    }
  }
  return rejected != 0;
}

static void gather_add(double lane[L], const double* y_h, uint32_t i[4][L]) {
  for (int e = 0; e < 4; ++e)
    for (int l = 0; l < L; ++l) lane[l] += y_h[i[e][l]];
}
#endif

// Word w, at place e of counter (q, replicate, h, 0), as an index by Lemire's rule.
static uint32_t lemire(uint32_t w, uint32_t q, uint32_t e, uint32_t replicate, uint32_t h,
                       uint32_t n_h, uint32_t threshold, uint32_t k0, uint32_t k1) {
  uint64_t product = (uint64_t)w * n_h;
  for (uint32_t r = 1; (uint32_t)product < threshold; ++r) {  // Lemire's rejection
    uint32_t again[4] = {q, replicate, h, r};
    philox(again, k0, k1);
    product = (uint64_t)again[e] * n_h;
  }
  return (uint32_t)(product >> 32);
}

// The draws of block q by the scalar rule: `count` of its 4 words, into i[0], i[s], ...
static void scalar_block(uint32_t q, uint32_t count, uint32_t replicate, uint32_t h,
                         uint32_t n_h, uint32_t threshold, uint32_t k0, uint32_t k1,
                         uint32_t* i, int s) {
  uint32_t words[4] = {q, replicate, h, 0u};
  philox(words, k0, k1);
  for (uint32_t e = 0; e < count; ++e)
    i[e * s] = lemire(words[e], q, e, replicate, h, n_h, threshold, k0, k1);
}

// As rao_wu_philox, L Philox blocks (4 L draws) per step, with a float64 sum per lane. A step
// with a rejected draw redoes its draws by the scalar rule; the stratum's tail is scalar.
void rao_wu_philox_simd(const double* y, const int64_t* offset, const double* scale, int64_t H,
                        int64_t B, int64_t start, uint32_t k0, uint32_t k1, int64_t record,
                        int threads, double* out, uint32_t* index) {
  int64_t draws = offset[H] - H;
  #pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t b = 0; b < B; ++b) {
    uint32_t replicate = (uint32_t)(start + b);
    double acc = 0.0;
    for (int64_t h = 0; h < H; ++h) {
      int64_t first = offset[h];
      uint32_t n_h = (uint32_t)(offset[h + 1] - first);
      if (n_h < 2) continue;
      uint32_t m = n_h - 1, threshold = (0u - n_h) % n_h;  // (2^32 - n_h) mod n_h
      const double* y_h = y + first;
      uint32_t* kept = b < record ? index + b * draws + first - h : 0;
      double lane[L] = {0.0};
      uint32_t q = 0;
      for (; 4 * ((uint64_t)q + L) <= m; q += L) {  // L whole blocks
        uint32_t i[4][L];
        // A step needs Lemire's retry with a probability of at most 4 L n_h / 2^32.
        if (blocks(q, replicate, h, n_h, threshold, k0, k1, i)) {
          for (int l = 0; l < L; ++l)
            scalar_block(q + l, 4, replicate, h, n_h, threshold, k0, k1, &i[0][l], L);
        }
        gather_add(lane, y_h, i);
        if (kept) {
          for (int e = 0; e < 4; ++e)
            for (int l = 0; l < L; ++l) kept[4 * (q + l) + e] = i[e][l];
        }
      }
      double part = 0.0;
      for (int l = 0; l < L; ++l) part += lane[l];
      for (; 4 * (uint64_t)q < m; ++q) {  // the tail: fewer than L blocks
        uint32_t count = m - 4 * q < 4 ? m - 4 * q : 4, i[4];
        scalar_block(q, count, replicate, h, n_h, threshold, k0, k1, i, 1);
        for (uint32_t e = 0; e < count; ++e) {
          part += y_h[i[e]];
          if (kept) kept[4 * q + e] = i[e];
        }
      }
      acc += scale[h] * part;
    }
    out[b] = acc;
  }
}
"""

CPU_VARIANTS = {"scalar": "rao_wu_philox", "simd": "rao_wu_philox_simd"}


def _cpu_library():
    """Compile ``CPU_KERNEL`` once into a cache folder and load it.

    The flags are ``-O3 -march=native -fopenmp -shared -fPIC``. A compiler without OpenMP
    (Apple's clang) gets the same flags without ``-fopenmp``; the kernel then runs on one
    thread, and ``cpu_kernel_info`` says so.
    """

    if "cpu" in _compiled:
        return _compiled["cpu"]
    compiler = os.environ.get("CC", "cc")
    folder = Path(tempfile.gettempdir()) / "rao-wu-philox"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256((compiler + CPU_KERNEL).encode()).hexdigest()[:16]
    for openmp in (["-fopenmp"], []):
        flags = ["-O3", "-march=native", *openmp, "-shared", "-fPIC"]
        path = folder / f"rao_wu_philox-{digest}{'-openmp' if openmp else ''}.so"
        if not path.exists():
            partial = path.with_suffix(f".{os.getpid()}.part")
            command = [compiler, *flags, "-x", "c", "-", "-o", str(partial)]
            done = subprocess.run(command, input=CPU_KERNEL, text=True, capture_output=True)
            if done.returncode != 0:
                continue
            os.replace(partial, path)
        library = ctypes.CDLL(str(path))
        for function in CPU_VARIANTS.values():
            getattr(library, function).restype = None
            getattr(library, function).argtypes = (
                [ctypes.c_void_p] * 3
                + [ctypes.c_int64] * 3
                + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int]
                + [ctypes.c_void_p] * 2
            )
        library.threads_available.restype = library.simd_bits.restype = ctypes.c_int
        _compiled["cpu"] = library
        _compiled["cpu flags"] = " ".join([compiler, *flags])
        return library
    raise RuntimeError(f"{compiler} could not compile CPU_KERNEL")


def _output(command, source=None) -> str:
    """The standard output and error of a command, or an empty string if it cannot run."""

    try:
        done = subprocess.run(command, input=source, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout + done.stderr


def vectorized_loops() -> dict:
    """The loops that the compiler vectorized in each variant, from the compiler's own report.

    - Each variant is compiled again with the kernel's flags and a report flag: gcc's
      ``-fopt-info-vec-optimized``, or clang's ``-Rpass=loop-vectorize -Rpass=slp-vectorizer``.
    - "scalar" compiles the source up to the vector form; "simd" keeps the remarks on lines
      of the vector form. A remark gives its line in ``CPU_KERNEL``.
    - An empty "scalar" list means that the scalar variant is scalar code.
    """

    _cpu_library()
    compiler, *flags = _compiled["cpu flags"].split()
    clang = "clang" in _output([compiler, "--version"])
    report = (
        ["-Rpass=loop-vectorize", "-Rpass=slp-vectorizer"]
        if clang
        else ["-fopt-info-vec-optimized"]
    )
    command = [compiler, *flags, *report, "-x", "c", "-", "-o", os.devnull]
    scalar = CPU_KERNEL[: CPU_KERNEL.index("// The vector form")]
    border = scalar.count("\n") + 1  # the first line of the vector form
    loops: dict[str, list[str]] = {}
    for variant, source in (("scalar", scalar), ("simd", CPU_KERNEL)):
        loops[variant] = []
        for line in _output(command, source).splitlines():
            place, _, remark = line.partition(": ")
            number = place.split(":")[1] if place.count(":") >= 1 else ""
            if "vectoriz" not in remark or not number.isdigit():
                continue
            if variant == "simd" and int(number) < border:
                continue
            remark = f"line {number}: {remark.split(' [-R')[0].strip()}"
            if remark not in loops[variant]:
                loops[variant].append(remark)
    return loops


def cpu_kernel_info() -> dict:
    """The C kernel's compiler and flags, OpenMP or not, its default threads, and the CPU.

    - ``march_native`` is the target that ``-march=native`` chose (gcc only; empty otherwise),
      so the record says which vector instructions the compiler could use.
    - ``simd_bits``: 512 if the "simd" variant was built with its AVX-512 intrinsics, 0 if
      with its plain loops.
    - ``vectorized`` lists the loops that the compiler vectorized in each variant.
    """

    library = _cpu_library()
    flags = _compiled["cpu flags"]
    text = _output([flags.split()[0], "-march=native", "-Q", "--help=target"])
    march = [line.split() for line in text.splitlines() if line.strip().startswith("-march=")]
    march = [words[1] for words in march if len(words) == 2]
    return {
        "flags": flags,
        "openmp": "-fopenmp" in flags,
        "threads": library.threads_available(),
        "march_native": march[0] if march else "",
        "simd_bits": library.simd_bits(),
        "vectorized": vectorized_loops(),
    }


def fused_deviations_cpu(
    sample,
    B: int,
    key: tuple[int, int],
    start: int = 0,
    threads: int | None = None,
    record: int = 0,
    variant: str = "scalar",
) -> KernelResult:
    """t*_b - t for replicates ``start`` to ``start + B - 1``, by the C kernel, in float64.

    Each replicate is one iteration of a loop that OpenMP splits over ``threads`` cores
    (all of them by default; one without OpenMP). Inside, the loop over Philox blocks, Lemire's
    rule and the gather are those of the GPU kernels, so the draws equal ``draw_indices`` bit
    for bit. The sums run in float64. Called through ``ctypes`` on NumPy arrays. Two variants:

    - "scalar": one Philox block at a time.
    - "simd": 16 Philox blocks side by side, one per vector lane, with a float64 sum per lane.
      With AVX-512, the Philox rounds and Lemire's multiply are intrinsics on 512-bit
      registers; elsewhere they are plain loops over the lanes. The draws are the same; only
      the order of the additions differs.
    """

    library = _cpu_library()
    (y, _, scale, cfg), draws, record = kernel_inputs(sample, B, key, start, record, np.float64)
    offset = np.ascontiguousarray(sample.offset, dtype=np.int64)
    out = np.empty(B)
    index = np.zeros(max(record * draws, 1), dtype=np.uint32)
    threads = library.threads_available() if threads is None else threads
    getattr(library, CPU_VARIANTS[variant])(
        y.ctypes.data, offset.ctypes.data, scale.ctypes.data, sample.N_h.size, B, start,
        key[0], key[1], record, threads, out.ctypes.data, index.ctypes.data,
    )  # fmt: skip
    return KernelResult(out, index[: record * draws].reshape(record, draws))


METAL_KERNEL = r"""
#include <metal_stdlib>
using namespace metal;

// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011).
inline uint4 philox(uint4 c, uint2 k) {
  for (int round = 0; round < 10; ++round) {
    uint hi0 = mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    uint hi1 = mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

// One threadgroup per replicate. cfg holds H, start, k0, k1, n - H, and the number of
// leading replicates whose draws go to `index`.
kernel void rao_wu_philox(device const float* y      [[buffer(0)]],  // ytilde, strata in order
                          device const uint*  offset [[buffer(1)]],  // H + 1 stratum offsets
                          device const float* scale  [[buffer(2)]],  // N_h c_h / (n_h - 1)
                          device const uint*  cfg    [[buffer(3)]],
                          device float*       out    [[buffer(4)]],  // t*_b - t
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
    uint m = n_h - 1, threshold = (0u - n_h) % n_h;  // (2^32 - n_h) mod n_h
    float part = 0.0f;
    for (uint q = t; 4 * q < m; q += T) {  // the threads stride over Philox blocks
      uint4 words = philox(uint4(q, replicate, h, 0u), key);
      for (uint e = 0; e < 4 && 4 * q + e < m; ++e) {
        ulong product = ulong(words[e]) * n_h;
        for (uint r = 1; uint(product) < threshold; ++r)  // Lemire's rejection: rare
          product = ulong(philox(uint4(q, replicate, h, r), key)[e]) * n_h;
        uint i = uint(product >> 32);
        part += y[first + i];
        if (record) index[b * draws + first - h + 4 * q + e] = i;
      }
    }
    acc += scale[h] * part;
  }
  threadgroup float partial[32];  // one sum per SIMD group of 32 threads
  acc = simd_sum(acc);
  if (lane == 0) partial[group] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    acc = simd_sum(lane < (T + 31) / 32 ? partial[lane] : 0.0f);
    if (lane == 0) out[b] = acc;
  }
}
"""


def fused_deviations_mps(
    sample, B: int, key: tuple[int, int], start: int = 0, group_size: int = 256, record: int = 0
) -> KernelResult:
    """t*_b - t for replicates ``start`` to ``start + B - 1``, by a Metal kernel without W.

    One threadgroup of ``group_size`` threads (a multiple of 32, at most 1,024) computes one
    replicate. Its threads stride over Philox blocks, map words to indices by Lemire's rule,
    as in ``draw_indices``, and add the gathered ytilde in float32. Each stratum's sum is
    multiplied by N_h c_h / (n_h - 1); ``simd_sum`` adds the 32 lanes of a SIMD group, and a
    second ``simd_sum`` adds the groups' partial sums. Memory traffic: ytilde in, B numbers
    out. The draws of the first ``record`` replicates come back too, for checks.
    """

    import torch

    if "mps" not in _compiled:
        _compiled["mps"] = torch.mps.compile_shader(METAL_KERNEL)
    arrays, draws, record = kernel_inputs(sample, B, key, start, record)
    # PyTorch has few uint32 operations on "mps": the uint32 words travel as int32 bits.
    inputs = [torch.from_numpy(a.view(np.int32) if a.dtype == np.uint32 else a) for a in arrays]
    inputs = [x.to("mps") for x in inputs]
    out = torch.empty(B, dtype=torch.float32, device="mps")
    index = torch.zeros(max(record * draws, 1), dtype=torch.int32, device="mps")
    kernel = _compiled["mps"].rao_wu_philox
    kernel(*inputs, out, index, threads=B * group_size, group_size=group_size)
    indices = index.cpu().numpy().view(np.uint32)[: record * draws].reshape(record, draws)
    return KernelResult(out.cpu().numpy().astype(np.float64), indices)


CUDA_KERNEL = r"""
// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011).
__device__ inline uint4 philox(uint4 c, uint2 k) {
  for (int round = 0; round < 10; ++round) {
    unsigned hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    unsigned hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
    k.x += 0x9E3779B9u;
    k.y += 0xBB67AE85u;
  }
  return c;
}

__device__ inline unsigned word(uint4 c, unsigned e) {
  return e == 0 ? c.x : e == 1 ? c.y : e == 2 ? c.z : c.w;
}

__device__ inline float warp_sum(float v) {
  for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;  // the sum, in lane 0
}

// Thread t of the T threads that share replicate b: its part of t*_b - t. The threads stride
// over Philox blocks. cfg holds H, start, k0, k1, n - H, the number of leading replicates
// whose draws go to `index`, and B. `y` is ytilde, in global or in shared memory.
__device__ __forceinline__ float thread_sum(const float* y, const unsigned* offset,
                                            const float* scale, const unsigned* cfg,
                                            unsigned b, unsigned t, unsigned T, unsigned* index) {
  unsigned H = cfg[0], replicate = cfg[1] + b, draws = cfg[4];
  bool record = b < cfg[5];
  uint2 key = make_uint2(cfg[2], cfg[3]);
  float acc = 0.0f;
  for (unsigned h = 0; h < H; ++h) {
    unsigned first = offset[h], n_h = offset[h + 1] - first;
    if (n_h < 2) continue;
    unsigned m = n_h - 1, threshold = (0u - n_h) % n_h;  // (2^32 - n_h) mod n_h
    float part = 0.0f;
    for (unsigned q = t; 4 * q < m; q += T) {
      uint4 words = philox(make_uint4(q, replicate, h, 0u), key);
      for (unsigned e = 0; e < 4 && 4 * q + e < m; ++e) {
        unsigned long long product = (unsigned long long)word(words, e) * n_h;
        for (unsigned r = 1; (unsigned)product < threshold; ++r)  // Lemire's rejection: rare
          product = (unsigned long long)word(philox(make_uint4(q, replicate, h, r), key), e) * n_h;
        unsigned i = (unsigned)(product >> 32);
        part += y[first + i];
        if (record) index[b * draws + first - h + 4 * q + e] = i;
      }
    }
    acc += scale[h] * part;
  }
  return acc;
}

// "block": one block per replicate; a warp sum, one partial per warp in shared memory, and a
// second warp sum.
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

// "warp": one warp per replicate, blockDim.x / 32 replicates per block, one warp sum.
extern "C" __global__ void rao_wu_philox_warp(const float* y, const unsigned* offset,
                                              const float* scale, const unsigned* cfg,
                                              float* out, unsigned* index) {
  unsigned lane = threadIdx.x % 32, b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= cfg[6]) return;  // the whole warp leaves together
  float acc = warp_sum(thread_sum(y, offset, scale, cfg, b, lane, 32, index));
  if (lane == 0) out[b] = acc;
}

// "warp_shared": as "warp", but the block first copies ytilde into shared memory, and its
// warps gather from there.
extern "C" __global__ void rao_wu_philox_warp_shared(const float* y, const unsigned* offset,
                                                     const float* scale, const unsigned* cfg,
                                                     float* out, unsigned* index) {
  extern __shared__ float ys[];
  for (unsigned i = threadIdx.x; i < cfg[4] + cfg[0]; i += blockDim.x) ys[i] = y[i];
  __syncthreads();
  unsigned lane = threadIdx.x % 32, b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= cfg[6]) return;
  float acc = warp_sum(thread_sum(ys, offset, scale, cfg, b, lane, 32, index));
  if (lane == 0) out[b] = acc;
}
"""

CUDA_VARIANTS = {
    "block": "rao_wu_philox",
    "warp": "rao_wu_philox_warp",
    "warp_shared": "rao_wu_philox_warp_shared",
}


def cuda_kernel(variant: str):
    """The CuPy ``RawKernel`` of a variant of ``CUDA_KERNEL``, compiled at its first use."""

    import cupy as cp

    if variant not in _compiled:
        _compiled[variant] = cp.RawKernel(CUDA_KERNEL, CUDA_VARIANTS[variant])
    return _compiled[variant]


@functools.cache  # the query takes milliseconds: once per GPU, never inside a launch
def shared_limit(device: int = 0) -> int:
    """The most shared memory one block may use on GPU ``device``, in bytes, with the opt-in."""

    import cupy as cp

    return int(cp.cuda.runtime.getDeviceProperties(device)["sharedMemPerBlockOptin"])


def cuda_launch(variant: str, inputs, out, index, B: int, group_size: int = 256) -> str:
    """Launch a variant on device arrays (ytilde, offsets, scales, cfg); return the one launched.

    - "block": B blocks of ``group_size`` threads.
    - "warp" and "warp_shared": ``group_size / 32`` replicates per block of ``group_size``.
    - "warp_shared" asks for 4 n bytes of shared memory, above 48 KB through the opt-in
      attribute. It falls back to "warp" when 4 n bytes exceed the GPU's limit.
    """

    shared = 4 * int(inputs[0].size)
    if variant == "warp_shared" and shared > shared_limit(inputs[0].device.id):
        variant = "warp"
    kernel = cuda_kernel(variant)
    if variant == "block":
        kernel((B,), (group_size,), (*inputs, out, index))
        return variant
    grid = (-(-B // (group_size // 32)),)
    if variant == "warp":
        kernel(grid, (group_size,), (*inputs, out, index))
        return variant
    if shared > 48 * 1024 and kernel.max_dynamic_shared_size_bytes < shared:
        kernel.max_dynamic_shared_size_bytes = shared
    kernel(grid, (group_size,), (*inputs, out, index), shared_mem=shared)
    return variant


def cuda_attributes(variant: str, group_size: int = 256, shared: int = 0) -> dict:
    """Registers per thread, local memory, and occupancy of a variant at ``group_size``.

    Occupancy is the share of an SM's resident warps that the variant keeps busy: active
    blocks per SM (from the CUDA occupancy calculator) times warps per block, over the
    maximum warps per SM.
    """

    import cupy as cp

    kernel = cuda_kernel(variant)
    if shared > 48 * 1024 and kernel.max_dynamic_shared_size_bytes < shared:
        kernel.max_dynamic_shared_size_bytes = shared
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    blocks = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        kernel.kernel.ptr, group_size, shared
    )
    warps = properties["maxThreadsPerMultiProcessor"] // 32
    return {
        "variant": variant,
        "group_size": group_size,
        "shared_bytes": shared,
        "registers_per_thread": kernel.num_regs,
        "local_bytes_per_thread": kernel.local_size_bytes,
        "static_shared_bytes": kernel.shared_size_bytes,
        "blocks_per_sm": blocks,
        "occupancy": blocks * (group_size // 32) / warps,
    }


def fused_deviations_cuda(
    sample,
    B: int,
    key: tuple[int, int],
    start: int = 0,
    group_size: int = 256,
    record: int = 0,
    variant: str = "block",
) -> KernelResult:
    """The kernel of ``fused_deviations_mps`` for NVIDIA GPUs, through CuPy's ``RawKernel``.

    The same body: ``mulhi`` becomes ``__umulhi``, ``simd_sum`` a reduction by
    ``__shfl_down_sync`` over a warp of 32 threads. Three ways to map replicates to threads:

    - "block": one block of ``group_size`` threads per replicate, as on the Apple GPU. In a
      small stratum most of the block's threads have no Philox block to compute.
    - "warp": one warp per replicate, 8 replicates per block of 256 threads. The 32 lanes
      stride over the Philox blocks; one warp sum; no shared memory.
    - "warp_shared": "warp", with ytilde copied once per block into shared memory, so the 8
      replicates of a block gather from there. It runs as "warp" when ytilde does not fit.

    The whole call: ytilde in, the kernel, B numbers out. ``cuda_launch`` runs the kernel
    alone on arrays already on the device.
    """

    import cupy as cp

    arrays, draws, record = kernel_inputs(sample, B, key, start, record)
    inputs = tuple(cp.asarray(a) for a in arrays)
    out = cp.empty(B, dtype=cp.float32)
    index = cp.zeros(max(record * draws, 1), dtype=cp.uint32)
    cuda_launch(variant, inputs, out, index, B, group_size)
    indices = cp.asnumpy(index)[: record * draws].reshape(record, draws)
    return KernelResult(cp.asnumpy(out).astype(np.float64), indices)


class ResidentLaunch:
    """The call of ``fused_deviations_cuda`` with its inputs resident: one launch, one copy back.

    - At construction, ytilde, the offsets, the scales and cfg go to the device once, with a
      preallocated output, a stream of its own, and a pinned host buffer for the B results.
    - ``__call__``: one launch of the variant on that stream, one copy of the B float32
      deviations t*_b - t into the pinned buffer, and one wait for the stream.
    - ``capture`` records the same launch and copy once in a CUDA Graph (CuPy's stream
      capture); ``replay`` launches the graph and waits.

    Both return the pinned buffer, which the next call overwrites. Its values equal
    ``fused_deviations_cuda(...).deviations`` bit for bit: the same kernel on the same inputs.
    """

    def __init__(self, sample, B: int, key, start: int = 0, variant="warp", group_size=256):
        import cupy as cp
        import cupyx

        arrays, _, _ = kernel_inputs(sample, B, key, start, 0)
        self.inputs = tuple(cp.asarray(a) for a in arrays)
        self.out = cp.empty(B, dtype=cp.float32)
        self.index = cp.zeros(1, dtype=cp.uint32)
        self.host = cupyx.empty_pinned((B,), dtype=np.float32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.B, self.variant, self.group_size, self.graph = B, variant, group_size, None
        cp.cuda.Device().synchronize()  # the inputs are on the device before the first launch

    def _enqueue(self):
        import cupy as cp

        with self.stream:
            cuda_launch(self.variant, self.inputs, self.out, self.index, self.B, self.group_size)
        cp.cuda.runtime.memcpyAsync(
            self.host.ctypes.data, self.out.data.ptr, self.out.nbytes,
            cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr,
        )  # fmt: skip

    def __call__(self) -> np.ndarray:
        self._enqueue()
        self.stream.synchronize()
        return self.host

    def capture(self):
        """Record the launch and the copy in a CUDA Graph, after one call outside the capture
        (which compiles the kernel and sets its attributes)."""

        self()
        self.stream.begin_capture()
        self._enqueue()
        self.graph = self.stream.end_capture()
        return self

    def replay(self) -> np.ndarray:
        self.graph.launch(self.stream)
        self.stream.synchronize()
        return self.host


def library_deviations_torch(
    sample, B: int, seed: int, device: str, chunk: int = 2**27
) -> np.ndarray:
    """t*_b - t by PyTorch's own library calls: ``torch.randint``, a gather, a sum.

    Per stratum, ``torch.randint(n_h, (rows, n_h - 1))`` writes the indices as int64, the
    gather reads them and writes the values, and the sum reads those:

        t*_b - t = sum_h N_h c_h / (n_h - 1) sum_j ytilde[I_bj]

    - About 20 bytes of device memory traffic per draw, which the fused kernels never move.
    - Rows go in chunks of at most ``chunk`` draws, to bound memory.
    - PyTorch's generator, seeded with ``seed``, makes the draws. They have the law of
      ``rao_wu_bootstrap`` up to the modulo bias of ``torch.randint`` (of order n_h / 2^32),
      and they are neither the draws of rao_wu_philox nor invariant to the chunks. A speed
      baseline only, never the scheme.
    - The whole call: ytilde in, B numbers out. ``library_on_device`` is the work alone.
    """

    import torch

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    y = torch.as_tensor(sample.centred, dtype=torch.float32, device=device)
    return library_on_device(sample, y, B, generator, chunk).cpu().numpy().astype(np.float64)


def library_on_device(sample, y, B: int, generator, chunk: int = 2**27):
    """The device work of ``library_deviations_torch`` on a ytilde ``y`` already there.

    It returns the B deviations as a float32 tensor on that device, without a copy back.
    """

    import torch

    out = torch.zeros(B, dtype=torch.float32, device=y.device)
    for h, (first, n_h) in enumerate(zip(sample.offset[:-1], sample.n_h, strict=True)):
        if n_h < 2:
            continue
        y_h, scale, rows = (
            y[first : first + n_h],
            float(sample.scale[h]),
            max(1, chunk // (n_h - 1)),
        )
        for b in range(0, B, rows):
            size = (min(rows, B - b), int(n_h) - 1)
            draws = torch.randint(int(n_h), size, generator=generator, device=y.device)
            out[b : b + size[0]] += scale * y_h[draws].sum(dim=1)
    return out
