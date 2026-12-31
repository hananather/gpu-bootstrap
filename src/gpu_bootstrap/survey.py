"""The Rao-Wu bootstrap on a GPU: draws that every thread makes on its own.

A Rao-Wu replicate draws n_h - 1 units with replacement in each stratum h and reweights the
sample (Rao-Wu-Yue-Beaumont survey bootstrap). Its total minus the estimate has an
index form, a sum over the drawn units I_b1, ..., I_b,n_h-1 of the centred values
ytilde_i = y_i - ybar_h:

    t*_b - t = sum_h N_h c_h / (n_h - 1) sum_{j=1}^{n_h - 1} ytilde_{I_bj},    c_h = sqrt(1 - f_h)

with f_h = n_h / N_h, the sampling fraction of stratum h.

So a GPU can compute each replicate from y alone, without the matrix W of replicate weights.
This module holds the scheme ``rao_wu_philox``: the same law as ``rao_wu_bootstrap``, with
other draws. Draw j of replicate b in stratum h comes from the counter (j div 4, b, h, r) of
the Philox4x32-10 generator, and Lemire's rejection turns the 32-bit word into an index that
is exactly uniform. Each draw depends only on its counter, so any split of the draws over
threads gives the same indices. Each draw is reproducible across CPU, Apple Metal, and CUDA backends.

- NumPy reference: ``philox4x32``, ``draw_indices``, ``deviations_reference``.
- The bridge to the weight form: ``counts_from_indices``, ``weights_from_counts``,
  ``replicate_totals`` (t* = W ytilde + t, one matrix product).
- Kernels that never write W, in ``kernels`` and imported here: ``fused_deviations_cpu`` (C
  with OpenMP, the strong CPU baseline, scalar or vectorized), ``fused_deviations_mps``
  (Metal, through PyTorch) and ``fused_deviations_cuda`` (CUDA, through CuPy, in three
  variants). The library port ``library_deviations_torch`` is a speed baseline only.
- Refitted models: ``batched_wls`` and ``model_assisted_replicates`` turn the B weighted
  least-squares fits into one product [A | z] = W Z and B small solves.
  ``batched_wls_device`` and ``model_assisted_replicates_device`` keep both products and the
  solves on the device of W, in float64. ``model_assisted_replicates_one_product`` is the
  same one-product refit in NumPy.

References

    Lemire, D. (2019). Fast random integer generation in an interval. ACM Transactions on
        Modeling and Computer Simulation 29(1), 3.
    Mashreghi, Z., Haziza, D. and Leger, C. (2016). A survey of bootstrap methods in finite
        population sampling. Statistics Surveys 10, 1-52.
    Rao, J. N. K., Wu, C. F. J. and Yue, K. (1992). Some recent work on resampling methods for
        complex surveys. Survey Methodology 18(2), 209-217.
    Salmon, J. K., Moraes, M. A., Dror, R. O. and Shaw, D. E. (2011). Parallel random numbers:
        as easy as 1, 2, 3. Proceedings of SC11, 1-12.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from .kernels import (  # noqa: F401 (the kernels, re-exported)
    CPU_KERNEL,
    CPU_VARIANTS,
    CUDA_KERNEL,
    CUDA_VARIANTS,
    METAL_KERNEL,
    KernelResult,
    ResidentLaunch,
    cpu_kernel_info,
    cuda_attributes,
    cuda_launch,
    fused_deviations_cpu,
    fused_deviations_cuda,
    fused_deviations_mps,
    library_deviations_torch,
)
from numpy.typing import ArrayLike

from . import seeds
from .philox import M0, M1, MASK, W0, W1, draw_indices, philox4x32, stream_key  # noqa: F401

Array = np.ndarray
IntArray = np.ndarray


def _describe(name: str, **fields: object) -> str:
    body = ", ".join(f"{k}={v}" for k, v in fields.items())
    return f"{name}({body})"


SCHEME = "rao_wu_philox"

@dataclass(frozen=True, eq=False)
class StratifiedSample:
    """A stratified sample, units sorted by stratum: stratum h is ``y[offset[h]:offset[h + 1]]``.

    ``y`` holds the sampled y_i, ``offset`` the H + 1 stratum offsets, and ``N_h`` the
    stratum sizes. Every sampled unit of stratum h has the design weight d_i = N_h / n_h.
    """

    y: Array
    offset: IntArray
    N_h: IntArray

    def __repr__(self) -> str:
        return _describe(
            "StratifiedSample", n=self.y.size, strata=self.N_h.size, N=int(self.N_h.sum())
        )

    @classmethod
    def from_strata(
        cls, y: ArrayLike, strata: ArrayLike, stratum_sizes: ArrayLike
    ) -> StratifiedSample:
        """Build a ``StratifiedSample`` by sorting sampled units ``y`` by stratum code."""

        code = np.asarray(strata, dtype=np.int64)
        N_h = np.asarray(stratum_sizes, dtype=np.int64)
        order = np.argsort(code, kind="stable")
        n_h = np.bincount(code, minlength=N_h.size)
        offset = np.concatenate([[0], np.cumsum(n_h)]).astype(np.int64)
        y_sorted = np.asarray(y, dtype=np.float64)[order]
        return cls(y_sorted, offset, N_h)

    @property
    def n_h(self) -> IntArray:
        """n_h, the number of sampled units in each stratum."""

        return np.diff(self.offset)

    @property
    def f_h(self) -> Array:
        """f_h = n_h / N_h, the sampling fractions."""

        return self.n_h / self.N_h

    @property
    def c_h(self) -> Array:
        """c_h = sqrt(1 - f_h), the finite-population factor of the Rao-Wu bootstrap."""

        return np.sqrt(1.0 - self.f_h)

    @property
    def stratum(self) -> IntArray:
        """The stratum code of each unit, 0 to H - 1."""

        return np.repeat(np.arange(self.N_h.size), self.n_h)

    @property
    def weights(self) -> Array:
        """The design weights d_i = N_h / n_h."""

        return np.repeat(self.N_h / self.n_h, self.n_h)

    @property
    def scale(self) -> Array:
        """N_h c_h / (n_h - 1), the factor of each stratum's sum in the index form; 0 if n_h < 2."""

        n_h = self.n_h
        return np.where(n_h > 1, self.N_h * self.c_h / np.maximum(n_h - 1, 1), 0.0)

    @property
    def estimate(self) -> float:
        """The Horvitz-Thompson total t = sum_S d_i y_i."""

        return float(np.sum(self.weights * self.y))

    @property
    def centred(self) -> Array:
        """ytilde_i = y_i - ybar_h. A replicate's deviation t*_b - t is linear in it."""

        means = np.bincount(self.stratum, weights=self.y, minlength=self.N_h.size) / self.n_h
        return self.y - np.repeat(means, self.n_h)

    @property
    def exact_variance(self) -> float:
        """The bootstrap variance of t*, exactly: sum_h N_h^2 (1 - f_h) s_h^2 / n_h.

        The stratified SRSWOR variance estimator, Horvitz-Thompson variance estimator.
        A stratum of one unit keeps factor 1 in every replicate so it adds
        0; a warning says so unless the stratum is a census.
        """

        n_h = self.n_h
        s2 = np.bincount(self.stratum, weights=self.centred**2, minlength=n_h.size)
        s2 = s2 / np.maximum(n_h - 1, 1)
        if np.any((n_h == 1) & (self.f_h < 1)):
            warnings.warn("a stratum of one unit adds 0 to the bootstrap variance", stacklevel=2)
        return float(np.sum(self.N_h**2 * (1.0 - self.f_h) * s2 / n_h))


def deviations_reference(
    sample: StratifiedSample, B: int, key: tuple[int, int], start: int = 0
) -> Array:
    """t*_b - t for replicates ``start`` to ``start + B - 1``, by the index form, in float64.

    t*_b - t = sum_h N_h c_h / (n_h - 1) sum_j ytilde_{I_bj}
    """

    out = np.zeros(B)
    centred, scale = sample.centred, sample.scale
    for h, (first, n_h) in enumerate(zip(sample.offset[:-1], sample.n_h, strict=True)):
        if n_h > 1:
            out += scale[h] * centred[first + draw_indices(n_h, B, h, key, start)].sum(axis=1)
    return out


def counts_from_indices(indices: np.ndarray, n_h: int) -> IntArray:
    """m_bi, the number of times replicate b draws unit i: a ``(B, n_h)`` array."""

    B = indices.shape[0]
    cell = np.arange(B)[:, None] * n_h + indices.astype(np.int64)
    return np.bincount(cell.ravel(), minlength=B * n_h).reshape(B, n_h)


def weights_from_counts(counts: ArrayLike, sample: StratifiedSample) -> Array:
    """W, with d*_bi = d_i g_bi and g_bi = 1 + c_h (n_h m_bi / (n_h - 1) - 1).

    ``counts`` holds m_bi for every unit, strata side by side: a ``(B, n)`` array. A stratum
    of one unit keeps g = 1, as in ``rao_wu_bootstrap``.
    """

    counts = np.asarray(counts, dtype=np.float64)
    n_h = np.repeat(sample.n_h, sample.n_h)
    c = np.repeat(np.where(sample.n_h > 1, sample.c_h, 0.0), sample.n_h)
    return sample.weights * (1.0 + c * (n_h * counts / np.maximum(n_h - 1, 1) - 1.0))


def _product(W: Any, M: Array) -> Array:
    """W @ M in the library, device and precision of W (NumPy or PyTorch), as float64 NumPy."""

    if isinstance(W, np.ndarray):
        return (W @ M.astype(W.dtype)).astype(np.float64)
    import torch

    out = W @ torch.as_tensor(M, dtype=W.dtype, device=W.device)
    return out.cpu().numpy().astype(np.float64)


def replicate_totals(W: Any, sample: StratifiedSample) -> Array:
    """t* = W ytilde + t: every replicate total in one matrix-vector product.

    Since the factors of stratum h sum to n_h, W y = W ytilde + t exactly. The centred
    product keeps float32's digits for the deviations; t is added in float64. W is a NumPy
    array or a PyTorch tensor; the product runs where W is.
    """

    return _product(W, sample.centred) + sample.estimate


def batched_wls(W: Any, X: ArrayLike, y: ArrayLike, solve: str = "pinv") -> Array:
    """The weighted least-squares coefficients beta_b of every replicate: a ``(B, p)`` array.

    Row i of Z holds the p(p + 1)/2 products x_ij x_ik (j <= k) and the p products x_ij y_i.
    One product gives every replicate's normal equations:

        [A | z] = W Z,    A_b = X' diag(w_b) X,    z_b = X' (w_b * y),    beta_b = pinv(A_b) z_b

    - W Z runs in the library, device and precision of W; the B small solves run on the CPU
      in float64, with NumPy's ``pinv`` cutoff (1e-15 times the largest singular value), as
      in ``WeightedLinearLearner``. ``solve="solve"`` uses NumPy's batched LU solve instead:
      faster, but it needs every A_b to be nonsingular.
    - With a float32 W and a constant column (the intercept), the other columns and y are
      first centred at their sample means, and the shift goes back into the intercept. This
      is an exact reparametrization; it keeps float32's digits in A and z.
    - If X is rank-deficient, float32 rounding can lift A_b's zero singular values above the
      cutoff. The fitted values and the model-assisted totals still agree with float64 to
      float32's rounding; the coefficients along the null space of X do not.
    """

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    p = X.shape[1]
    constant = np.all(X == X[0], axis=0) & (X[0] != 0)  # an intercept column, if any
    shift, centre = np.zeros(p), 0.0
    if W.itemsize == 4 and constant.any():
        shift, centre = np.where(constant, 0.0, X.mean(axis=0)), float(y.mean())
    Xc, yc = X - shift, y - centre
    j, k = np.triu_indices(p)
    Az = _product(W, np.column_stack([Xc[:, j] * Xc[:, k], Xc * yc[:, None]]))
    A = np.empty((Az.shape[0], p, p))
    A[:, j, k] = A[:, k, j] = Az[:, : j.size]
    z = Az[:, j.size :, None]
    beta = (np.linalg.pinv(A) @ z if solve == "pinv" else np.linalg.solve(A, z))[..., 0]
    if centre or shift.any():  # y - centre = (X - shift) gamma, so beta moves the intercept
        intercept = np.argmax(constant)
        beta[:, intercept] += (centre - beta @ shift) / X[0, intercept]
    return beta


def model_assisted_replicates(
    W: Any, X: ArrayLike, y: ArrayLike, t_x: ArrayLike, solve: str = "pinv"
) -> Array:
    """The replicate totals of t_MA = t_x' beta + sum_S d_i (y_i - x_i' beta), refitted each time.

        t*_b = t_x' beta_b + (W y)_b - (W X)_b beta_b,    beta_b from ``batched_wls(..., solve)``

    It is ``difference_total`` with the predictions x_i' beta_b of ``WeightedLinearLearner``
    fitted with replicate b's weights. The residual sum is computed from centred columns,
    (W y)_b - (W X)_b beta_b = (W yc)_b - (W Xc)_b beta_b + (W 1)_b (ybar - xbar' beta_b),
    an exact identity that keeps float32's digits.
    """

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    beta = batched_wls(W, X, y, solve)
    xbar, ybar = X.mean(axis=0), float(y.mean())
    R = _product(W, np.column_stack([X - xbar, y - ybar, np.ones(y.size)]))
    p = X.shape[1]
    residual = R[:, p] - np.sum(R[:, :p] * beta, axis=1) + R[:, p + 1] * (ybar - beta @ xbar)
    return beta @ np.asarray(t_x, dtype=np.float64) + residual


def model_assisted_replicates_one_product(
    W: Array, X: ArrayLike, y: ArrayLike, t_x: ArrayLike
) -> Array:
    """``model_assisted_replicates`` in NumPy with one product, as the device refit does it.

        [A | z | W Xc | W yc | W 1] = W M,    M = [Z | X - xbar | y - ybar | 1]
        A_b beta_b = z_b  (B systems, by NumPy's batched LU solve)
        t*_b = t_x' beta_b + (W yc)_b - (W Xc)_b beta_b + (W 1)_b (ybar - xbar' beta_b)

    - M is formed on the host in float64; W is a float64 NumPy array, read once.
    - The solve needs every A_b to be nonsingular, as the "solve" path of
      ``batched_wls``. It is the CPU form of ``model_assisted_replicates_device``.
    """

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    p = X.shape[1]
    j, k = np.triu_indices(p)
    q = j.size + p
    xbar, ybar = X.mean(axis=0), float(y.mean())
    M = np.column_stack([X[:, j] * X[:, k], X * y[:, None], X - xbar, y - ybar, np.ones(y.size)])
    R = np.asarray(W, dtype=np.float64) @ M
    A = np.empty((R.shape[0], p, p))
    A[:, j, k] = A[:, k, j] = R[:, : j.size]
    beta = np.linalg.solve(A, R[:, j.size : q, None])[..., 0]
    r = R[:, q:]
    residual = r[:, p] - np.sum(r[:, :p] * beta, axis=1) + r[:, p + 1] * (ybar - beta @ xbar)
    return beta @ np.asarray(t_x, dtype=np.float64) + residual


def refit_matrix_full(X: ArrayLike, y: ArrayLike) -> Array:
    """M = [Z | X - xbar | y - ybar | 1] with all p^2 products x_ij x_ik, formed with no gather.

    One broadcast multiply writes the products straight into a preallocated M, so forming M
    reads X a few times and writes M once. ``model_assisted_replicates_one_product`` forms
    only the p(p + 1)/2 products with j <= k, by a gather of columns, then copies the blocks
    into M: fewer columns for the product, more work to form them.
    """

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n, p = X.shape
    m = p * p
    M = np.empty((n, m + 2 * p + 2))
    products = M[:, :m].reshape(n, p, p)  # a view: the last axis of M[:, :m] is contiguous
    assert np.shares_memory(products, M)
    np.multiply(X[:, :, None], X[:, None, :], out=products)
    np.multiply(X, y[:, None], out=M[:, m : m + p])
    np.subtract(X, X.mean(axis=0), out=M[:, m + p : m + 2 * p])
    M[:, m + 2 * p] = y - y.mean()
    M[:, m + 2 * p + 1] = 1.0
    return M


def model_assisted_replicates_full_products(
    W: Array, X: ArrayLike, y: ArrayLike, t_x: ArrayLike
) -> Array:
    """``model_assisted_replicates_one_product`` with M from ``refit_matrix_full``.

    The product W M has p^2 + 2p + 2 columns (122 for p = 10, against 77), and A_b is read
    as its full p x p block. The solves and the totals are those of the one-product refit.
    """

    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    p = X.shape[1]
    m = p * p
    R = np.asarray(W, dtype=np.float64) @ refit_matrix_full(X, y)
    A = R[:, :m].reshape(-1, p, p)
    beta = np.linalg.solve(A, R[:, m : m + p, None])[..., 0]
    r = R[:, m + p :]
    xbar, ybar = X.mean(axis=0), float(y.mean())
    residual = r[:, p] - np.sum(r[:, :p] * beta, axis=1) + r[:, p + 1] * (ybar - beta @ xbar)
    return beta @ np.asarray(t_x, dtype=np.float64) + residual


def refit_columns(X: Any, y: Any) -> Any:
    """[Z | X - xbar | y - ybar | 1]: the columns of both refit products, as PyTorch tensors.

    Z holds the p(p + 1)/2 products x_ij x_ik (j <= k) and the p products x_ij y_i, as in
    ``batched_wls``; the last p + 2 columns give the residual sum of
    ``model_assisted_replicates``. X and y are float64 tensors; the columns are formed on
    their device.
    """

    import torch

    j, k = torch.triu_indices(X.shape[1], X.shape[1], device=X.device)
    centred = [X - X.mean(dim=0), (y - y.mean())[:, None], torch.ones_like(y)[:, None]]
    return torch.cat([X[:, j] * X[:, k], X * y[:, None], *centred], dim=1)


def solve_normal_equations(Az: Any, p: int, solve: str = "pinv") -> Any:
    """beta_b from the packed rows [A_b | z_b] of a tensor ``Az``, on its device, in batches.

        A_b beta_b = z_b,    A_b unpacked from its p(p + 1)/2 upper-triangle entries

    - "pinv": beta_b = pinv(A_b) z_b with NumPy's cutoff (1e-15 times the largest singular
      value), the contract of ``WeightedLinearLearner``. It handles a rank-deficient X.
    - "solve": one Cholesky factorization of each A_b and two triangular solves. Faster, but
      A_b must be positive definite; a replicate where it is not gets NaN.
    """

    import torch

    j, k = torch.triu_indices(p, p, device=Az.device)
    A = Az.new_empty((Az.shape[0], p, p))
    A[:, j, k] = A[:, k, j] = Az[:, : j.shape[0]]
    z = Az[:, j.shape[0] :, None]
    if solve == "pinv":
        return (torch.linalg.pinv(A, rtol=1e-15) @ z)[..., 0]
    factor, info = torch.linalg.cholesky_ex(A)
    beta = torch.cholesky_solve(z, factor)[..., 0]
    return torch.where((info == 0)[:, None], beta, torch.nan)


def batched_wls_device(W: Any, X: ArrayLike, y: ArrayLike, solve: str = "pinv") -> Any:
    """``batched_wls`` with the product and the B small solves on the device of W, in float64.

        [A | z] = W Z,    beta_b = pinv(A_b) z_b  (or a Cholesky solve)

    W is a float64 PyTorch tensor. X and y go to the device once; Z is formed there.
    Returns the ``(B, p)`` coefficients as a tensor on that device.
    """

    import torch

    X = torch.as_tensor(np.asarray(X, dtype=np.float64), device=W.device)
    y = torch.as_tensor(np.asarray(y, dtype=np.float64), device=W.device)
    p = X.shape[1]
    q = p * (p + 1) // 2 + p
    return solve_normal_equations(W @ refit_columns(X, y)[:, :q], p, solve)


def model_assisted_replicates_device(
    W: Any, X: ArrayLike, y: ArrayLike, t_x: ArrayLike, solve: str = "pinv"
) -> Array:
    """``model_assisted_replicates`` on the device of W, in float64, with one copy back.

        [A | z | W Xc | W yc | W 1] = W [Z | X - xbar | y - ybar | 1]
        t*_b = t_x' beta_b + (W yc)_b - (W Xc)_b beta_b + (W 1)_b (ybar - xbar' beta_b)

    - One product reads W once for both the normal equations and the residual sums.
    - ``solve_normal_equations`` solves the B small systems on the device.
    - Only the B totals come back to the host, as float64 NumPy.
    """

    import torch

    X = torch.as_tensor(np.asarray(X, dtype=np.float64), device=W.device)
    y = torch.as_tensor(np.asarray(y, dtype=np.float64), device=W.device)
    t_x = torch.as_tensor(np.asarray(t_x, dtype=np.float64), device=W.device)
    p = X.shape[1]
    q = p * (p + 1) // 2 + p
    R = W @ refit_columns(X, y)
    beta = solve_normal_equations(R[:, :q], p, solve)
    r = R[:, q:]
    xbar, ybar = X.mean(dim=0), y.mean()
    residual = r[:, p] - (r[:, :p] * beta).sum(dim=1) + r[:, p + 1] * (ybar - beta @ xbar)
    return (beta @ t_x + residual).cpu().numpy()


class Timing(NamedTuple):
    """The median time of a call and its quartiles, in seconds."""

    median: float
    lower: float
    upper: float


def time_call(
    fn: Callable[[], object], sync: Callable[[], object], repeats: int = 7, warmup: int = 3
) -> Timing:
    """Time ``fn`` ``repeats`` times after ``warmup`` untimed calls.

    ``sync`` waits for the device (``torch.mps.synchronize``, ``torch.cuda.synchronize``, or
    a no-op on the CPU). It runs before the clock starts and before it stops, since a GPU
    returns before its work is done.
    """

    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    lower, median, upper = np.percentile(times, [25, 50, 75])
    return Timing(float(median), float(lower), float(upper))
