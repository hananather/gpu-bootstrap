"""The iid bootstrap on a GPU: two loops, five sums and three intervals.

A replicate draws n units with replacement from the n units of a dataset (CASI 10.13) and
evaluates the statistic on them (10.14); B replicates (10.15) give the standard error (10.16)
and the intervals of CASI Chapter 11. So the bootstrap is two loops, over the B replicates and,
inside, over the n draws. The statistic is the correlation (CASI 10.9) of centred pairs
(x_i, y_i), which needs five sums over the drawn units I_1, ..., I_m:

    r* = (Sxy - Sx Sy / m) / sqrt((Sxx - Sx^2 / m)(Syy - Sy^2 / m)),
    Sx = sum_j x_{I_j},  Sxx = sum_j x_{I_j}^2,  Sxy = sum_j x_{I_j} y_{I_j},  ...

with m = n draws. The mean of one column needs one sum.

Draw j of replicate b of dataset r is word j mod 4 of Philox4x32-10 at the counter
(j div 4, b, r, t), and Lemire's rule maps the word to an index in 0, ..., n - 1. A rejected
word (probability below n / 2^32) retries at t + 1. It is the rule of
``gpu_bootstrap.draw_indices``, with the dataset r in the place of the stratum and n draws from
n units. Each draw depends only on its counter, so every kernel below draws the same indices.

- Data: ``kidney`` (CASI Section 1.1), ``centre``, ``bivariate_normal``, ``resample``.
- The statistic: ``five_sums``, ``correlation``, ``statistic``, ``jackknife``.
- Intervals: ``standard``, ``percentile``, ``bca``; ``coverage`` and ``paired_difference`` for
  a simulation study.
- NumPy reference: ``draw_indices``, ``moments_reference``, ``poisson_weights``,
  ``poisson_reference``.
- Kernels that never write the B x n draws: ``moments_cuda`` (CUDA, "plain" or "unrolled"),
  ``poisson_cuda`` (CUDA, Poisson weights), ``moments_cpu`` (C with OpenMP, "scalar" or
  "simd"), and ``Resident`` (the CUDA call with its inputs on the device, also as a CUDA Graph).

References

    Efron, B. and Hastie, T. (2016). Computer Age Statistical Inference (CASI). Cambridge
        University Press. Chapters 10 and 11.
    Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and
        Hall. Equation 14.15.
    Hanley, J. A. and MacGibbon, B. (2006). Creating non-parametric bootstrap samples using
        Poisson frequencies. Computer Methods and Programs in Biomedicine 83(1), 57-62.
    Lemire, D. (2019). Fast random integer generation in an interval. ACM Transactions on
        Modeling and Computer Simulation 29(1), 3.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import kernels, seeds
from . import survey as gb

DATA = Path(__file__).resolve().parent / "data"
NAME = seeds.name_key("workshop advanced gpu bootstrap v4")


def stream(*path: int) -> np.random.Generator:
    """The NumPy generator of a named stream of this module, for data and seeds."""

    return seeds.stream(seeds.DEFAULT_MASTER_SEED, NAME, *path)


def key(seed: int) -> tuple[int, int]:
    """The two Philox key words for ``seed``, one draw of a named stream."""

    return gb.stream_key(4, seed)


def array_module(a: Any):
    """NumPy, or CuPy for a CuPy array."""

    return sys.modules["cupy"] if type(a).__module__.split(".")[0] == "cupy" else np


# Data


def kidney() -> np.ndarray:
    """CASI's kidney data (Section 1.1, used on p. 157): 157 rows of (age, tot), float64."""

    return np.loadtxt(DATA / "kidney.txt", skiprows=1)


def centre(pairs: Any) -> np.ndarray:
    """Each dataset's columns minus their own means, computed in float64, then cast to float32.

    A correlation does not change under a shift, and centring keeps float32 sums accurate.
    """

    pairs = np.asarray(pairs, dtype=np.float64)
    return (pairs - pairs.mean(axis=-2, keepdims=True)).astype(np.float32)


def bivariate_normal(n: int, rho: float, rng: np.random.Generator, R: int | None = None):
    """n pairs (x, y) of standard normals with correlation rho: (n, 2), or (R, n, 2)."""

    z = rng.standard_normal((n, 2) if R is None else (R, n, 2))
    y = rho * z[..., 0] + np.sqrt(1.0 - rho**2) * z[..., 1]
    return np.stack([z[..., 0], y], axis=-1)


def resample(pairs: np.ndarray, R: int, rng: np.random.Generator) -> np.ndarray:
    """R datasets of n rows drawn with replacement from the n rows of ``pairs``: (R, n, 2)."""

    return pairs[rng.integers(0, pairs.shape[0], size=(R, pairs.shape[0]))]


def as_datasets(F: Any):
    """F as a contiguous float32 (R, n, C) array: (n,) is one column, (n, C) one dataset."""

    xp = array_module(F)
    F = xp.asarray(F, dtype=xp.float32)
    F = F[None, :, None] if F.ndim == 1 else F[None] if F.ndim == 2 else F
    return xp.ascontiguousarray(F)


# The statistic


def five_sums(x: Any, y: Any, stack, axis: int = -1):
    """Sx, Sy, Sxx, Syy, Sxy along ``axis``, stacked on a last axis by the library's ``stack``."""

    terms = [x, y, x * x, y * y, x * y]
    return stack([t.sum(axis) for t in terms], -1)


def correlation(S: Any, m: Any):
    """r = (Sxy - Sx Sy / m) / sqrt((Sxx - Sx^2 / m)(Syy - Sy^2 / m)) (CASI 10.9).

    S[..., :5] holds the five sums, m the number of draws (or the total weight). The same
    formula serves every method and every array library.
    """

    Sx, Sy, Sxx, Syy, Sxy = (S[..., c] for c in range(5))
    return (Sxy - Sx * Sy / m) / ((Sxx - Sx * Sx / m) * (Syy - Sy * Sy / m)) ** 0.5


def statistic(S: Any, m: Any):
    """A replicate from its sums: the correlation from five sums, the mean from one."""

    return correlation(S, m) if S.shape[-1] == 5 else S[..., 0] / m


def monte_carlo_se(replicates: Any) -> float:
    """The Monte Carlo standard error of se_boot from B replicates, by the delta method:

        se(se_boot) = se_boot sqrt((kurtosis - 1) / (4 B)),

    which is se_boot / sqrt(2 B) for normal replicates (kurtosis 3).
    """

    v = np.asarray(replicates, dtype=np.float64)
    d = v - v.mean()
    kurtosis = np.mean(d**4) / np.mean(d**2) ** 2
    return float(v.std(ddof=1) * np.sqrt((kurtosis - 1) / (4 * v.size)))


def moments(F: Any):
    """The five sums of each dataset's own units, in float64: a (R, 5) array (NumPy or CuPy)."""

    xp = array_module(F)
    F = F.astype(xp.float64)
    return five_sums(F[..., 0], F[..., 1], xp.stack)


def jackknife(F: Any):
    """theta_(i), the correlation without unit i, for every unit of each dataset: (R, n).

    From the leave-one-out sums S - s_i with m = n - 1 (CASI 10.4 and 10.28), in float64:
    O(n) work per dataset, with no n x (n - 1) array.
    """

    xp = array_module(F)
    F = F.astype(xp.float64)
    x, y = F[..., 0], F[..., 1]
    terms = xp.stack([x, y, x * x, y * y, x * y], axis=-1)
    return correlation(terms.sum(axis=-2, keepdims=True) - terms, F.shape[-2] - 1)


# Intervals


def _special(xp):
    """ndtr and ndtri for NumPy (SciPy) or CuPy (cupyx)."""

    if xp is np:
        from scipy import special
    else:
        from cupyx.scipy import special
    return special


def quantile(ordered: Any, p: Any):
    """The p quantiles of each row of ``ordered`` (sorted on its last axis), by SciPy's rule.

    ``scipy.stats.quantile`` 1.18.1 with its default method "linear" (Hyndman and Fan's type
    7), which ``scipy.stats.bootstrap`` uses for every interval, in its own arithmetic:

        jg = p B + (1 - p),  j = floor(jg) - 1,  g = jg mod 1,  q = (1 - g) y_(j) + g y_(j + 1)

    with 0-based order statistics y_(0) <= ... <= y_(B - 1), j and j + 1 clipped to them.
    """

    xp = array_module(ordered)
    B = ordered.shape[-1]
    p = xp.asarray(p, dtype=xp.float64)
    p = xp.broadcast_to(p, ordered.shape[:-1] + p.shape[-1:])
    jg = p * B + (1 - p)
    j = jg // 1 - 1
    g = xp.where(j < 0, 0.0, jg % 1)
    low = xp.clip(j, 0, B - 1).astype(xp.int64)
    high = xp.clip(j + 1, 0, B - 1).astype(xp.int64)
    take = xp.take_along_axis
    return (1 - g) * take(ordered, low, axis=-1) + g * take(ordered, high, axis=-1)


def standard(theta: Any, ordered: Any, level: float = 0.95):
    """The standard interval theta +- z se_boot, z = Phi^-1(0.975) = 1.96 (CASI 11.1)."""

    z = float(_special(np).ndtri((1 + level) / 2))
    se = ordered.std(axis=-1, ddof=1)
    return theta - z * se, theta + z * se


def percentile(ordered: Any, level: float = 0.95):
    """The percentile interval (CASI 11.19): the (1 - level)/2 and (1 + level)/2 quantiles."""

    alpha = (1 - level) / 2
    q = quantile(ordered, [alpha, 1 - alpha])
    return q[..., 0], q[..., 1]


def bca(theta: Any, ordered: Any, jack: Any, level: float = 0.95):
    """The BCa interval (CASI 11.39): quantiles of the replicates at corrected levels.

        z0 = Phi^-1(p0),  p0 = (#{theta* < theta} + #{theta* <= theta}) / (2 B)
        a = sum_i d_i^3 / (6 (sum_i d_i^2)^(3/2)),  d_i = theta_(.) - theta_(i)
        level_k = Phi(z0 + (z0 + z_k) / (1 - a (z0 + z_k))),  z_k = Phi^-1(alpha), Phi^-1(1 - alpha)

    p0 counts ties by half, as ``scipy.stats.bootstrap`` 1.18.1 does (``_percentile_of_score``).
    The acceleration is Efron and Tibshirani's (1993, eq. 14.15): the numerator sums
    (theta_(.) - theta_(i))^3, the sign SciPy uses; CASI (11.40) prints the opposite sign.
    ``jack`` holds the n jackknife values of each dataset (``jackknife``).
    """

    xp = array_module(ordered)
    special = _special(xp)
    B = ordered.shape[-1]
    t = xp.asarray(theta)[..., None]
    p0 = ((ordered < t).sum(axis=-1) + (ordered <= t).sum(axis=-1)) / (2 * B)
    z0 = special.ndtri(p0)
    d = jack.mean(axis=-1, keepdims=True) - jack
    a = (d**3).sum(axis=-1) / (6 * (d**2).sum(axis=-1) ** 1.5)
    z = float(_special(np).ndtri((1 - level) / 2))
    levels = [special.ndtr(z0 + (z0 + zk) / (1 - a * (z0 + zk))) for zk in (z, -z)]
    q = quantile(ordered, xp.stack(levels, axis=-1))
    return q[..., 0], q[..., 1]


class Coverage(NamedTuple):
    """For each interval: how many datasets it covers, its limits, and each dataset's flag."""

    counts: dict
    limits: dict
    covered: dict


def coverage(F: Any, sums: Any, truth: float, level: float = 0.95) -> Coverage:
    """Which datasets have intervals that cover ``truth``, for each of the three intervals.

    ``F`` holds the R datasets (R, n, 2) and ``sums`` their replicates' five sums (R, B, 5).
    The work runs where ``sums`` is (NumPy or CuPy): the replicates in float64, one sort, the
    jackknife, the three intervals, the flags and their counts.
    """

    xp = array_module(sums)
    F = xp.asarray(F)
    n = F.shape[-2]
    ordered = xp.sort(correlation(sums.astype(xp.float64, copy=False), n), axis=-1)
    theta = correlation(moments(F), n)
    limits = {
        "standard": standard(theta, ordered, level),
        "percentile": percentile(ordered, level),
        "BCa": bca(theta, ordered, jackknife(F), level),
    }
    covered = {k: (lo <= truth) & (truth <= hi) for k, (lo, hi) in limits.items()}
    return Coverage({k: int(c.sum()) for k, c in covered.items()}, limits, covered)


def paired_difference(a: Any, b: Any) -> dict:
    """The coverage of interval a minus that of interval b on the same R datasets, and its SE.

    With a_only = #{a covers, b does not} and b_only = #{b covers, a does not}, the difference
    is (a_only - b_only) / R. Its standard error is that of the mean of the R paired
    differences d_r = a_r - b_r in {-1, 0, 1}, sd(d) / sqrt(R) with divisor R:

        se = sqrt(a_only + b_only - (a_only - b_only)^2 / R) / R.
    """

    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    R, a_only, b_only = a.size, int(np.sum(a & ~b)), int(np.sum(~a & b))
    se = np.sqrt(a_only + b_only - (a_only - b_only) ** 2 / R) / R
    return {
        "difference": (a_only - b_only) / R,
        "se": float(se),
        "a_only": a_only,
        "b_only": b_only,
    }


# NumPy reference


def draw_indices(n: int, B: int, key: tuple[int, int], dataset: int = 0, start: int = 0):
    """The draws of replicates ``start`` to ``start + B - 1`` of a dataset: (B, n) uint32.

    Word j mod 4 of philox4x32((j div 4, b, dataset, t), key), by Lemire's rule with retries at
    t + 1: ``gpu_bootstrap.draw_indices`` with n draws from n.
    """

    return gb.draw_indices(n, B, dataset, key, start, draws=n)


def moments_reference(F: Any, B: int, key: tuple[int, int], start: int = 0) -> np.ndarray:
    """The K sums of every replicate, (R, B, K), from ``draw_indices``, in float64."""

    F = as_datasets(F).astype(np.float64)
    R, n, C = F.shape
    out = []
    for r in range(R):
        drawn = F[r][draw_indices(n, B, key, r, start)]  # (B, n, C)
        if C == 1:
            out.append(drawn[..., 0].sum(axis=1)[:, None])
        else:
            out.append(five_sums(drawn[..., 0], drawn[..., 1], np.stack, axis=1))
    return np.stack(out)


def _poisson_thresholds(count: int = 12) -> list[int]:
    """floor(2^32 F(k)) for k = 0, ..., count - 1, with F the CDF of Poisson(1), to 50 digits."""

    with localcontext() as context:
        context.prec = 50
        e, term, total, out = Decimal(-1).exp(), Decimal(1), Decimal(0), []
        for k in range(count):
            total += term
            out.append(int(e * total * 2**32))
            term /= k + 1
    return out


POISSON = np.array(_poisson_thresholds(), dtype=np.uint64)


def poisson_weights(n: int, B: int, key: tuple[int, int], dataset: int = 0, start: int = 0):
    """The Poisson(1) weights w_bi of replicates ``start`` to ``start + B - 1``: (B, n).

    Word b mod 4 of philox4x32((i, b div 4, dataset, 0), key) is a uniform 32-bit u; the
    weight is the number of thresholds floor(2^32 F(k)), k = 0, ..., 11, at or below u
    (inversion of the CDF F). It truncates at 12, which has probability below 2^-32 to exceed.
    ``start`` is a multiple of 4.
    """

    groups = np.arange(start // 4, (start + B + 3) // 4, dtype=np.uint64)[:, None]
    units = np.arange(n, dtype=np.uint64)[None, :]
    words = np.stack(gb.philox4x32((units, groups, dataset, 0), key), axis=1)  # (G, 4, n)
    u = words.reshape(-1, n)[:B].astype(np.uint64)
    return (u[..., None] >= POISSON).sum(axis=-1)


def poisson_reference(F: Any, B: int, key: tuple[int, int], start: int = 0) -> np.ndarray:
    """The total weight and the weighted sums of every Poisson replicate, (R, B, 1 + K)."""

    F = as_datasets(F).astype(np.float64)
    R, n, C = F.shape
    out = []
    for r in range(R):
        x = F[r, :, 0]
        terms = [x] if C == 1 else [x, F[r, :, 1], x * x, F[r, :, 1] ** 2, x * F[r, :, 1]]
        W = poisson_weights(n, B, key, r, start).astype(np.float64)
        out.append(W @ np.column_stack([np.ones(n), *terms]))
    return np.stack(out)


class Moments(NamedTuple):
    """A kernel's K sums of each replicate (R, B, K), and the draws (R, record, n) it recorded."""

    sums: Any
    indices: Any


# CUDA: the survey kernels' philox, word and warp_sum, then the iid kernels.

CUDA_SOURCE = (
    kernels.CUDA_KERNEL[: kernels.CUDA_KERNEL.index("// Thread t of the T threads")]
    + r"""
// R datasets of n units with C float32 columns (C = 2: centred pairs; C = 1: one column).
// K sums per replicate: x for one column; x, y, x^2, y^2, x y for pairs.

// Lemire's rule for word w at place e of Philox block q of replicate b of dataset r.
__device__ __forceinline__ unsigned lemire(unsigned w, unsigned q, unsigned e, unsigned b,
                                           unsigned r, unsigned n, unsigned threshold,
                                           uint2 key) {
  unsigned long long product = (unsigned long long)w * n;
  for (unsigned t = 1; (unsigned)product < threshold; ++t)  // Lemire's rejection: rare
    product = (unsigned long long)word(philox(make_uint4(q, b, r, t), key), e) * n;
  return (unsigned)(product >> 32);
}

// The retries of a rejected word, out of line: the unrolled kernel calls it for that word only.
__device__ __noinline__ unsigned retry(unsigned q, unsigned e, unsigned b, unsigned r,
                                       unsigned n, unsigned threshold, uint2 key) {
  unsigned long long product;
  unsigned t = 0;
  do {
    product = (unsigned long long)word(philox(make_uint4(q, b, r, ++t), key), e) * n;
  } while ((unsigned)product < threshold);
  return (unsigned)(product >> 32);
}

// Unit i's terms, added to the K sums.
template <int C>
__device__ __forceinline__ void add(float* s, const float* f, unsigned i) {
  if constexpr (C == 1) {
    s[0] += f[i];
  } else {
    float2 v = reinterpret_cast<const float2*>(f)[i];
    s[0] += v.x;
    s[1] += v.y;
    s[2] += v.x * v.x;
    s[3] += v.y * v.y;
    s[4] += v.x * v.y;
  }
}

// One warp per replicate (r, b), 8 replicates of dataset r per block of 256 threads; the 32
// lanes stride over the Philox blocks. SHARED: the block first copies dataset r into shared
// memory. UNROLLED: the 4 words of a block in straight-line code, the retry out of line.
// out[(r B + b) K + c] is sum c of replicate b. RECORD (the checks' kernels only): the draws
// of the replicates b < record also go to index.
template <int C, bool SHARED, bool UNROLLED, bool RECORD>
__device__ __forceinline__ void multinomial(const float* F, unsigned n, unsigned B,
                                            unsigned start, unsigned k0, unsigned k1,
                                            unsigned record, float* out, unsigned* index) {
  constexpr int K = C == 2 ? 5 : 1;
  extern __shared__ float staged[];
  unsigned r = blockIdx.y, lane = threadIdx.x % 32;
  unsigned b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const float* f = F + (size_t)r * n * C;
  if (SHARED) {
    for (unsigned k = threadIdx.x; k < C * n; k += blockDim.x) staged[k] = f[k];
    __syncthreads();
    f = staged;
  }
  if (b >= B) return;  // the whole warp leaves together
  uint2 key = make_uint2(k0, k1);
  unsigned replicate = start + b, threshold = (0u - n) % n;  // (2^32 - n) mod n
  bool kept = RECORD && b < record;
  unsigned* draws = index + ((size_t)r * record + b) * n;
  float s[K] = {};
  if (!UNROLLED) {
    for (unsigned q = lane; 4 * q < n; q += 32) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      for (unsigned e = 0; e < 4 && 4 * q + e < n; ++e) {
        unsigned i = lemire(word(w, e), q, e, replicate, r, n, threshold, key);
        add<C>(s, f, i);
        if (kept) draws[4 * q + e] = i;
      }
    }
  } else {
    unsigned blocks = n / 4;  // whole blocks of 4 draws
    for (unsigned q = lane; q < blocks; q += 32) {
      uint4 w = philox(make_uint4(q, replicate, r, 0u), key);
      unsigned i[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (unsigned e = 0; e < 4; ++e) {
        unsigned long long product = (unsigned long long)i[e] * n;
        i[e] = (unsigned)(product >> 32);
        if ((unsigned)product < threshold) i[e] = retry(q, e, replicate, r, n, threshold, key);
      }
#pragma unroll
      for (unsigned e = 0; e < 4; ++e) add<C>(s, f, i[e]);
      if (kept) {
#pragma unroll
        for (unsigned e = 0; e < 4; ++e) draws[4 * q + e] = i[e];
      }
    }
    if (lane == blocks % 32 && 4 * blocks < n) {  // the last 1 to 3 draws, by the plain rule
      uint4 w = philox(make_uint4(blocks, replicate, r, 0u), key);
      for (unsigned e = 0; 4 * blocks + e < n; ++e) {
        unsigned i = lemire(word(w, e), blocks, e, replicate, r, n, threshold, key);
        add<C>(s, f, i);
        if (kept) draws[4 * blocks + e] = i;
      }
    }
  }
#pragma unroll
  for (int c = 0; c < K; ++c) {
    float v = warp_sum(s[c]);
    if (lane == 0) out[((size_t)r * B + b) * K + c] = v;
  }
}

// floor(2^32 F(k)) for k = 0, ..., 11, with F the CDF of Poisson(1).
__constant__ unsigned POISSON[12] = {POISSON_THRESHOLDS};

// The thresholds at or below u when u passes the sixth (probability 6.0e-4), out of line.
__device__ __noinline__ unsigned poisson_tail(unsigned u) {
  unsigned w = 6;
  while (w < 12 && u >= POISSON[w]) ++w;
  return w;
}

// A Poisson(1) count from a uniform word u, by inversion: the thresholds at or below u. The
// first 6 are compared without a branch, the rest in the rare tail.
__device__ __forceinline__ float poisson1(unsigned u) {
  unsigned w = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) w += u >= POISSON[k];
  return (float)(u >= POISSON[5] ? poisson_tail(u) : w);
}

// One warp per 4 replicates 4 g, ..., 4 g + 3 of dataset r, 8 warps per block. The lanes read
// the units in order, and one Philox call at (i, start / 4 + g, r, 0) gives the 4 weights of
// unit i. out[(r B + b) K + c]: the total weight, then the K - 1 weighted sums.
template <int C>
__device__ __forceinline__ void poisson(const float* F, unsigned n, unsigned B, unsigned start,
                                        unsigned k0, unsigned k1, float* out) {
  constexpr int K = C == 2 ? 6 : 2;
  unsigned r = blockIdx.y, lane = threadIdx.x % 32;
  unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (4 * g >= B) return;
  const float* f = F + (size_t)r * n * C;
  uint2 key = make_uint2(k0, k1);
  float s[4][K] = {};
  for (unsigned i = lane; i < n; i += 32) {
    uint4 u = philox(make_uint4(i, start / 4 + g, r, 0u), key);
    float w[4] = {poisson1(u.x), poisson1(u.y), poisson1(u.z), poisson1(u.w)};
    float t[K - 1];
    if constexpr (C == 1) {
      t[0] = f[i];
    } else {
      float2 v = reinterpret_cast<const float2*>(f)[i];
      t[0] = v.x, t[1] = v.y, t[2] = v.x * v.x, t[3] = v.y * v.y, t[4] = v.x * v.y;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s[e][0] += w[e];
#pragma unroll
      for (int c = 1; c < K; ++c) s[e][c] += w[e] * t[c - 1];
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) {
#pragma unroll
    for (int c = 0; c < K; ++c) {
      float v = warp_sum(s[e][c]);
      if (lane == 0 && 4 * g + e < B) out[((size_t)r * B + 4 * g + e) * K + c] = v;
    }
  }
}

#define ENTRY(C, NAME, SHARED, UNROLLED, RECORD)                                            \
  extern "C" __global__ void iid_##NAME(const float* F, unsigned n, unsigned B,             \
                                        unsigned start, unsigned k0, unsigned k1,           \
                                        unsigned record, float* out, unsigned* index) {     \
    multinomial<C, SHARED, UNROLLED, RECORD>(F, n, B, start, k0, k1, record, out, index);   \
  }
#define MULTINOMIAL(C, NAME, SHARED, UNROLLED)                                              \
  ENTRY(C, NAME, SHARED, UNROLLED, false) ENTRY(C, NAME##_record, SHARED, UNROLLED, true)
MULTINOMIAL(2, pairs_plain_global, false, false)
MULTINOMIAL(2, pairs_plain_shared, true, false)
MULTINOMIAL(2, pairs_unrolled_global, false, true)
MULTINOMIAL(2, pairs_unrolled_shared, true, true)
MULTINOMIAL(1, mean_plain_global, false, false)
MULTINOMIAL(1, mean_plain_shared, true, false)
MULTINOMIAL(1, mean_unrolled_global, false, true)
MULTINOMIAL(1, mean_unrolled_shared, true, true)

#define POISSON_KERNEL(C, NAME)                                                             \
  extern "C" __global__ void iid_##NAME(const float* F, unsigned n, unsigned B,             \
                                        unsigned start, unsigned k0, unsigned k1,           \
                                        float* out) {                                       \
    poisson<C>(F, n, B, start, k0, k1, out);                                                \
  }
POISSON_KERNEL(2, pairs_poisson)
POISSON_KERNEL(1, mean_poisson)
""".replace("POISSON_THRESHOLDS", ", ".join(f"{t}u" for t in _poisson_thresholds()))
)

_compiled: dict[str, Any] = {}  # each kernel, compiled at its first use


def cuda_kernel(name: str):
    """The CuPy ``RawKernel`` of the function ``name`` of ``CUDA_SOURCE``."""

    import cupy as cp

    if name not in _compiled:
        _compiled[name] = cp.RawKernel(CUDA_SOURCE, name)
    return _compiled[name]


def kernel_name(C: int, variant: str, shared: bool, record: bool = False) -> str:
    """The function of ``CUDA_SOURCE`` for C columns, a variant, the place of the data, and
    whether it records the draws."""

    place = "shared" if shared else "global"
    return f"iid_{'pairs' if C == 2 else 'mean'}_{variant}_{place}{'_record' if record else ''}"


def launch(F, B: int, key, out, index, start=0, record=0, variant="plain", shared=None) -> str:
    """Launch the multinomial kernel on device arrays; return the name of the function launched.

    F is a float32 (R, n, C) CuPy array, ``out`` a float32 (R, B, K) one. The grid has
    ceil(B / 8) x R blocks of 256 threads. ``shared=None`` stages each dataset in shared
    memory when its 4 C n bytes fit the GPU's opt-in limit, and reads global memory otherwise.
    ``record > 0`` launches the kernel that also writes the draws of the first ``record``
    replicates; it computes the same sums as the kernel without it, bit for bit.
    """

    R, n, C = F.shape
    size = 4 * C * n
    if shared is None:
        shared = size <= kernels.shared_limit(F.device.id)
    name = kernel_name(C, variant, shared, record > 0)
    kernel = cuda_kernel(name)
    if shared and size > 48 * 1024 and kernel.max_dynamic_shared_size_bytes < size:
        kernel.max_dynamic_shared_size_bytes = size
    words = (n, B, start, key[0], key[1], record)
    args = (F, *(np.uint32(w) for w in words), out, index)
    kernel((-(-B // 8), R), (256,), args, shared_mem=size if shared else 0)
    return name


def moments_cuda(F, B: int, key, start=0, record=0, variant="plain", shared=None) -> Moments:
    """The K sums of every replicate by the CUDA kernel, in float32, never writing the draws.

    One warp per replicate: Philox, Lemire's rule, the gather and five float32 sums per lane,
    five warp sums. "plain" loops over the 4 words of a Philox block; "unrolled" writes them
    out, with Lemire's rare retry out of line: the same draws, bit for bit. A NumPy ``F`` (the
    whole call) returns NumPy arrays; a CuPy ``F`` (resident) returns CuPy arrays.
    """

    import cupy as cp

    host = array_module(F) is np
    F = cp.asarray(as_datasets(F))
    R, n, C = F.shape
    out = cp.empty((R, B, 5 if C == 2 else 1), dtype=cp.float32)
    index = cp.zeros(max(R * record * n, 1), dtype=cp.uint32)
    launch(F, B, key, out, index, start, record, variant, shared)
    indices = index[: R * record * n].reshape(R, record, n)
    return Moments(cp.asnumpy(out), cp.asnumpy(indices)) if host else Moments(out, indices)


def poisson_cuda(F, B: int, key, start: int = 0):
    """The total weight and the weighted sums of every Poisson replicate, (R, B, 1 + K).

    Each unit gets an independent Poisson(1) weight in each replicate (Hanley and MacGibbon,
    2006), so the lanes read the units in order and nothing is gathered; one Philox call
    serves 4 replicates. It is a different bootstrap: the total weight m = sum_i w_i varies
    around n, and the statistic uses it (``statistic(S[..., 1:], S[..., 0])``). Its standard
    error agrees with the multinomial one to first order. ``start`` is a multiple of 4.
    """

    import cupy as cp

    host = array_module(F) is np
    F = cp.asarray(as_datasets(F))
    R, n, C = F.shape
    out = cp.empty((R, B, 6 if C == 2 else 2), dtype=cp.float32)
    kernel = cuda_kernel(f"iid_{'pairs' if C == 2 else 'mean'}_poisson")
    args = (F, *(np.uint32(w) for w in (n, B, start, key[0], key[1])), out)
    kernel((-(-B // 32), R), (256,), args)
    return cp.asnumpy(out) if host else out


class Resident:
    """The CUDA call with its inputs on the device: one launch, one copy of the sums back.

    - At construction, F goes to the device once, with a preallocated output, a stream of its
      own and a pinned host buffer for the R B K sums.
    - ``__call__``: one launch on that stream, one copy into the pinned buffer, one wait.
    - ``capture`` records the launch and the copy once in a CUDA Graph; ``replay`` runs it.

    Both return the pinned buffer, which the next call overwrites.
    """

    def __init__(self, F, B: int, key, variant: str = "plain"):
        import cupy as cp
        import cupyx

        self.F = cp.asarray(as_datasets(F))
        R, n, C = self.F.shape
        self.out = cp.empty((R, B, 5 if C == 2 else 1), dtype=cp.float32)
        self.index = cp.zeros(1, dtype=cp.uint32)
        self.host = cupyx.empty_pinned(self.out.shape, dtype=np.float32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.B, self.key, self.variant, self.graph = B, key, variant, None
        cp.cuda.Device().synchronize()

    def _enqueue(self):
        import cupy as cp

        with self.stream:
            launch(self.F, self.B, self.key, self.out, self.index, variant=self.variant)
        cp.cuda.runtime.memcpyAsync(
            self.host.ctypes.data, self.out.data.ptr, self.out.nbytes,
            cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr,
        )  # fmt: skip

    def __call__(self) -> np.ndarray:
        self._enqueue()
        self.stream.synchronize()
        return self.host

    def capture(self) -> Resident:
        """Record the launch and the copy in a CUDA Graph, after one call outside the capture."""

        self()
        self.stream.begin_capture()
        self._enqueue()
        self.graph = self.stream.end_capture()
        return self

    def replay(self) -> np.ndarray:
        self.graph.launch(self.stream)
        self.stream.synchronize()
        return self.host


# C: the survey kernel's philox, blocks, lemire and scalar_block (kernels.CPU_KERNEL), then the
# iid kernels.

C_SOURCE = r"""
// R datasets of n units with C = 1 or 2 float32 columns, B replicates each, with the draws of
// the CUDA kernels (the dataset r in the place of the stratum h of the functions above) and
// K sums in float64: x; or x, y, x^2, y^2, x y.

static void add_unit(double* s, const float* f, int64_t C, uint32_t i) {
  double x = f[C * (int64_t)i];
  s[0] += x;
  if (C == 2) {
    double y = f[2 * (int64_t)i + 1];
    s[1] += y, s[2] += x * x, s[3] += y * y, s[4] += x * y;
  }
}

// The draws of Philox blocks q, q + 1, ... to the n-th draw, by the scalar rule, added to s.
static void scalar_from(uint32_t q, uint32_t n, uint32_t replicate, uint32_t r,
                        uint32_t threshold, uint32_t k0, uint32_t k1, const float* f, int64_t C,
                        double* s, uint32_t* kept) {
  for (; 4 * (uint64_t)q < n; ++q) {
    uint32_t count = n - 4 * q < 4 ? n - 4 * q : 4, i[4];
    scalar_block(q, count, replicate, r, n, threshold, k0, k1, i, 1);
    for (uint32_t e = 0; e < count; ++e) {
      add_unit(s, f, C, i[e]);
      if (kept) kept[4 * q + e] = i[e];
    }
  }
}

// One replicate (r, b) per iteration of the outer loop; the threads split the R B replicates.
void iid_moments(const float* F, int64_t R, int64_t n, int64_t C, int64_t B, int64_t start,
                 uint32_t k0, uint32_t k1, int64_t record, int threads, double* out,
                 uint32_t* index) {
  int64_t K = C == 2 ? 5 : 1;
  uint32_t threshold = (0u - (uint32_t)n) % (uint32_t)n;  // (2^32 - n) mod n
  #pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t k = 0; k < R * B; ++k) {
    int64_t r = k / B, b = k % B;
    double s[5] = {0.0};
    uint32_t* kept = b < record ? index + (r * record + b) * n : 0;
    scalar_from(0, (uint32_t)n, (uint32_t)(start + b), (uint32_t)r, threshold, k0, k1,
                F + r * n * C, C, s, kept);
    for (int64_t c = 0; c < K; ++c) out[k * K + c] = s[c];
  }
}

#if defined(__AVX512F__)
// The low (h = 0) or high (h = 1) 8 floats of v, as doubles.
static inline __m512d half_pd(__m512 v, int h) {
  __m256 part = h ? _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))
                  : _mm512_castps512_ps256(v);
  return _mm512_cvtps_pd(part);
}

// lane[c][l] += term c of the 4 units that lane l drew in a step, by 16-wide gathers. The
// gathers read the 32-bit offsets C i as signed integers, so C n must stay below 2^31.
static void gather_moments(double lane[5][L], const float* f, int64_t C, uint32_t i[4][L]) {
  int K = C == 2 ? 5 : 1;
  __m512d a[5][2];
  for (int c = 0; c < K; ++c) {
    a[c][0] = _mm512_loadu_pd(lane[c]);
    a[c][1] = _mm512_loadu_pd(lane[c] + 8);
  }
  for (int e = 0; e < 4; ++e) {
    __m512i v = _mm512_loadu_si512(i[e]);
    if (C == 2) v = _mm512_add_epi32(v, v);
    __m512 x = _mm512_i32gather_ps(v, f, 4);
    __m512 y = C == 2 ? _mm512_i32gather_ps(v, f + 1, 4) : x;
    for (int h = 0; h < 2; ++h) {
      __m512d xd = half_pd(x, h);
      a[0][h] = _mm512_add_pd(a[0][h], xd);
      if (C == 2) {
        __m512d yd = half_pd(y, h);
        a[1][h] = _mm512_add_pd(a[1][h], yd);
        a[2][h] = _mm512_fmadd_pd(xd, xd, a[2][h]);
        a[3][h] = _mm512_fmadd_pd(yd, yd, a[3][h]);
        a[4][h] = _mm512_fmadd_pd(xd, yd, a[4][h]);
      }
    }
  }
  for (int c = 0; c < K; ++c) {
    _mm512_storeu_pd(lane[c], a[c][0]);
    _mm512_storeu_pd(lane[c] + 8, a[c][1]);
  }
}
#else
static void gather_moments(double lane[5][L], const float* f, int64_t C, uint32_t i[4][L]) {
  for (int e = 0; e < 4; ++e) {
    for (int l = 0; l < L; ++l) {
      double x = f[C * (int64_t)i[e][l]];
      lane[0][l] += x;
      if (C == 2) {
        double y = f[2 * (int64_t)i[e][l] + 1];
        lane[1][l] += y, lane[2][l] += x * x, lane[3][l] += y * y, lane[4][l] += x * y;
      }
    }
  }
}
#endif

// As iid_moments, with L Philox blocks (4 L draws) per step and K float64 sums per lane. A step
// with a rejected draw redoes its draws by the scalar rule; the last draws are scalar.
void iid_moments_simd(const float* F, int64_t R, int64_t n, int64_t C, int64_t B,
                      int64_t start, uint32_t k0, uint32_t k1, int64_t record, int threads,
                      double* out, uint32_t* index) {
  int64_t K = C == 2 ? 5 : 1;
  uint32_t m = (uint32_t)n, threshold = (0u - m) % m;  // (2^32 - n) mod n
  #pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t k = 0; k < R * B; ++k) {
    int64_t r = k / B, b = k % B;
    uint32_t replicate = (uint32_t)(start + b);
    const float* f = F + r * n * C;
    uint32_t* kept = b < record ? index + (r * record + b) * n : 0;
    double lane[5][L] = {{0.0}}, s[5] = {0.0};
    uint32_t q = 0;
    for (; 4 * ((uint64_t)q + L) <= m; q += L) {  // L whole blocks
      uint32_t i[4][L];
      if (blocks(q, replicate, (uint32_t)r, m, threshold, k0, k1, i)) {
        for (int l = 0; l < L; ++l)
          scalar_block(q + l, 4, replicate, (uint32_t)r, m, threshold, k0, k1, &i[0][l], L);
      }
      gather_moments(lane, f, C, i);
      if (kept) {
        for (int e = 0; e < 4; ++e)
          for (int l = 0; l < L; ++l) kept[4 * (q + l) + e] = i[e][l];
      }
    }
    for (int64_t c = 0; c < K; ++c)
      for (int l = 0; l < L; ++l) s[c] += lane[c][l];
    scalar_from(q, m, replicate, (uint32_t)r, threshold, k0, k1, f, C, s, kept);
    for (int64_t c = 0; c < K; ++c) out[k * K + c] = s[c];
  }
}
"""

CPU_VARIANTS = {"scalar": "iid_moments", "simd": "iid_moments_simd"}


def cpu_library():
    """Compile ``kernels.CPU_KERNEL`` with ``C_SOURCE`` once into a cache folder and load it.

    The flags are those of ``kernels``: ``-O3 -march=native -fopenmp -shared -fPIC``, and the
    same without ``-fopenmp`` for a compiler without OpenMP (one thread).
    """

    if "cpu" in _compiled:
        return _compiled["cpu"]
    compiler, source = os.environ.get("CC", "cc"), kernels.CPU_KERNEL + C_SOURCE
    folder = Path(tempfile.gettempdir()) / "iid-bootstrap"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256((compiler + source).encode()).hexdigest()[:16]
    for openmp in (["-fopenmp"], []):
        flags = ["-O3", "-march=native", *openmp, "-shared", "-fPIC"]
        path = folder / f"iid-{digest}{'-openmp' if openmp else ''}.so"
        if not path.exists():
            partial = path.with_suffix(f".{os.getpid()}.part")
            command = [compiler, *flags, "-x", "c", "-", "-o", str(partial)]
            done = subprocess.run(command, input=source, text=True, capture_output=True)
            if done.returncode != 0:
                continue
            os.replace(partial, path)
        library = ctypes.CDLL(str(path))
        for function in CPU_VARIANTS.values():
            getattr(library, function).restype = None
            getattr(library, function).argtypes = (
                [ctypes.c_void_p] + [ctypes.c_int64] * 5 + [ctypes.c_uint32] * 2
                + [ctypes.c_int64, ctypes.c_int] + [ctypes.c_void_p] * 2
            )  # fmt: skip
        library.threads_available.restype = library.simd_bits.restype = ctypes.c_int
        _compiled["cpu"], _compiled["cpu flags"] = library, " ".join([compiler, *flags])
        return library
    raise RuntimeError(f"{compiler} could not compile the C kernels")


def moments_cpu(
    F, B: int, key, start=0, record=0, threads: int | None = None, variant="scalar"
) -> Moments:
    """The K sums of every replicate by the C kernel, in float64, through ``ctypes``.

    The strong CPU baseline: the same draws as the CUDA kernels, bit for bit; OpenMP splits
    the R B replicates over ``threads`` cores (all by default). "scalar" draws one Philox
    block at a time; "simd" draws 16 side by side, in AVX-512 intrinsics where the CPU has
    them, and gathers 16 units at a time. The data are the float32 values the GPU reads.
    """

    library = cpu_library()
    F = as_datasets(F)
    R, n, C = F.shape
    K = 5 if C == 2 else 1
    out = np.empty((R, B, K))
    index = np.zeros(max(R * record * n, 1), dtype=np.uint32)
    threads = library.threads_available() if threads is None else threads
    getattr(library, CPU_VARIANTS[variant])(
        F.ctypes.data, R, n, C, B, start, key[0], key[1], record, threads,
        out.ctypes.data, index.ctypes.data,
    )  # fmt: skip
    return Moments(out, index[: R * record * n].reshape(R, record, n))
