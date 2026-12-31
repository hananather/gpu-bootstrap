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

import sys
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import _native, kernels, seeds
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


# Native CUDA kernels live in csrc/cuda/iid.cu (with shared csrc/include/philox_cuda.cuh).


def cuda_kernel(name: str):
    """Return the compiled CuPy RawKernel for ``name`` from csrc/cuda/iid.cu."""
    return _native.load_cuda_kernel("cuda/iid.cu", name)


def kernel_name(C: int, variant: str, shared: bool, record: bool = False) -> str:
    """Return the entry-point symbol in csrc/cuda/iid.cu for a kernel configuration."""
    place = "shared" if shared else "global"
    return f"iid_{'pairs' if C == 2 else 'mean'}_{variant}_{place}{'_record' if record else ''}"


def launch(F, B: int, key, out, index, start=0, record=0, variant="plain", shared=None) -> str:
    """Launch the multinomial kernel on device arrays; return the symbol launched."""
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
    """Compute the K sums of every replicate on CUDA (csrc/cuda/iid.cu), in float32."""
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
    """Compute Poisson(1) total weights and weighted sums on CUDA (csrc/cuda/iid.cu)."""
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
    """Resident-input CUDA launch with pinned host output and optional CUDA Graph capture."""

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
            self.host.ctypes.data,
            self.out.data.ptr,
            self.out.nbytes,
            cp.cuda.runtime.memcpyDeviceToHost,
            self.stream.ptr,
        )

    def __call__(self) -> np.ndarray:
        self._enqueue()
        self.stream.synchronize()
        return self.host

    def capture(self) -> Resident:
        """Capture the launch and device-to-host copy into a CUDA Graph."""
        self()
        self.stream.begin_capture()
        self._enqueue()
        self.graph = self.stream.end_capture()
        return self

    def replay(self) -> np.ndarray:
        self.graph.launch(self.stream)
        self.stream.synchronize()
        return self.host


# Native CPU OpenMP/AVX-512 kernels live in csrc/cpu/iid.c (compiled into _cpu_kernels).

CPU_VARIANTS = {"scalar": "iid_moments", "simd": "iid_moments_simd"}


def cpu_library():
    """Return the compiled C/OpenMP/AVX-512 kernel library."""
    return _native.load_cpu_library()


def moments_cpu(
    F, B: int, key, start=0, record=0, threads: int | None = None, variant="scalar"
) -> Moments:
    """Compute the K sums of every replicate in float64 via csrc/cpu/iid.c."""
    library = cpu_library()
    F = as_datasets(F)
    R, n, C = F.shape
    K = 5 if C == 2 else 1
    out = np.empty((R, B, K), dtype=np.float64)
    index = np.zeros(max(R * record * n, 1), dtype=np.uint32)
    n_threads = library.threads_available() if threads is None else threads
    getattr(library, CPU_VARIANTS[variant])(
        F.ctypes.data,
        R,
        n,
        C,
        B,
        start,
        key[0],
        key[1],
        record,
        n_threads,
        out.ctypes.data,
        index.ctypes.data,
    )
    return Moments(out, index[: R * record * n].reshape(R, record, n))
