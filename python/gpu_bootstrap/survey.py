"""Thin Python wrapper for stratified Rao-Wu survey bootstrap and batched WLS refits."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._lib import (
    GB_CUDA_RAO_WU_BLOCK,
    GB_CUDA_RAO_WU_WARP,
    GB_CUDA_RAO_WU_WARP_SHARED,
    check_status,
    load_lib,
)

__all__ = ["StratifiedSample", "rao_wu", "batched_wls", "model_assisted_replicates"]

_CUDA_VARIANTS = {
    "block": GB_CUDA_RAO_WU_BLOCK,
    "warp": GB_CUDA_RAO_WU_WARP,
    "warp_shared": GB_CUDA_RAO_WU_WARP_SHARED,
}


def _normalize_seed(seed: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(seed, tuple):
        if len(seed) != 2:
            raise ValueError(f"seed key tuple must have length 2, got {len(seed)}")
        return (int(seed[0]) & 0xFFFFFFFF, int(seed[1]) & 0xFFFFFFFF)
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


@dataclass(frozen=True, eq=False)
class StratifiedSample:
    """Stratified sample with units sorted by stratum: stratum h is y[offset[h]:offset[h+1]]."""

    y: np.ndarray
    offset: np.ndarray
    N_h: np.ndarray

    def __post_init__(self) -> None:
        if self.y.ndim != 1 or self.offset.ndim != 1 or self.N_h.ndim != 1:
            raise ValueError("y, offset, and N_h must be 1D arrays")
        if self.offset.size != self.N_h.size + 1 or self.N_h.size == 0:
            raise ValueError("offset must have length H + 1 with H >= 1")
        if int(self.offset[0]) != 0 or int(self.offset[-1]) != self.y.size:
            raise ValueError("offset must start at 0 and end at len(y)")
        n_h = np.diff(self.offset)
        if np.any(n_h < 1):
            raise ValueError("every stratum must contain at least 1 sampled unit")
        if np.any(n_h > self.N_h):
            raise ValueError("stratum sample sizes n_h cannot exceed population sizes N_h")

    @classmethod
    def from_strata(
        cls, y: ArrayLike, strata: ArrayLike, stratum_sizes: ArrayLike
    ) -> StratifiedSample:
        y_arr = np.asarray(y, dtype=np.float64)
        code = np.asarray(strata, dtype=np.int64)
        N_h = np.asarray(stratum_sizes, dtype=np.int64)
        if y_arr.ndim != 1 or code.ndim != 1 or y_arr.size != code.size:
            raise ValueError("y and strata must be 1D arrays of equal length")
        if N_h.ndim != 1 or N_h.size == 0:
            raise ValueError("stratum_sizes must be a non-empty 1D array")
        if np.any(code < 0) or np.any(code >= N_h.size):
            raise ValueError(f"strata codes must lie in [0, {N_h.size - 1}]")
        order = np.argsort(code, kind="stable")
        n_h = np.bincount(code, minlength=N_h.size)
        offset = np.concatenate([[0], np.cumsum(n_h)]).astype(np.int64)
        return cls(y_arr[order], offset, N_h)

    @property
    def n_h(self) -> np.ndarray:
        return np.diff(self.offset)

    @property
    def f_h(self) -> np.ndarray:
        return self.n_h / self.N_h

    @property
    def weights(self) -> np.ndarray:
        return np.repeat(self.N_h / self.n_h, self.n_h)

    @property
    def estimate(self) -> float:
        return float(np.dot(self.weights, self.y))

    @property
    def exact_variance(self) -> float:
        out = 0.0
        for h in range(self.N_h.size):
            yh = self.y[self.offset[h] : self.offset[h + 1]]
            n_h, N_h = yh.size, int(self.N_h[h])
            if n_h < 2:
                continue
            out += N_h**2 * (1.0 - n_h / N_h) * float(np.var(yh, ddof=1)) / n_h
        return out

    @property
    def ytilde(self) -> np.ndarray:
        means = np.add.reduceat(self.y, self.offset[:-1]) / self.n_h
        return self.y - np.repeat(means, self.n_h)

    @property
    def scale(self) -> np.ndarray:
        n_h = self.n_h
        m = np.where(n_h > 1, n_h - 1, 1)
        return np.where(n_h > 1, self.N_h * np.sqrt(1.0 - self.f_h) / m, 0.0)


def rao_wu(
    sample: StratifiedSample,
    B: int,
    seed: int | tuple[int, int],
    *,
    start: int = 0,
    record: int = 0,
    backend: Literal["auto", "cpu-simd", "cpu-scalar", "metal", "cuda"] = "cpu-simd",
    cuda_variant: Literal["block", "warp", "warp_shared"] = "warp_shared",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute B stratified Rao-Wu replicate deviations via native C, Metal, or CUDA."""
    if B <= 0:
        raise ValueError(f"B must be >= 1, got {B}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    if record < 0:
        raise ValueError(f"record must be >= 0, got {record}")
    if threads < 0:
        raise ValueError(f"threads must be >= 0, got {threads}")

    lib = load_lib()
    if backend == "auto":
        if lib.gb_cuda_available():
            backend = "cuda"
        elif lib.gb_metal_available():
            backend = "metal"
        else:
            backend = "cpu-simd"

    H = int(sample.N_h.size)
    draws = int(sample.y.size - H)
    k0, k1 = _normalize_seed(seed)
    rec = min(int(record), int(B)) if draws > 0 else 0
    idx = np.empty((rec, draws), dtype=np.uint32) if rec > 0 else None
    idx_ptr = idx.ctypes.data if idx is not None else 0

    if backend in ("cpu-simd", "cpu-scalar"):
        y = np.ascontiguousarray(sample.ytilde, dtype=np.float64)
        off = np.ascontiguousarray(sample.offset, dtype=np.int64)
        sc = np.ascontiguousarray(sample.scale, dtype=np.float64)
        out = np.empty(B, dtype=np.float64)
        fn = lib.gb_rao_wu_cpu_simd if backend == "cpu-simd" else lib.gb_rao_wu_cpu
        rc = fn(
            y.ctypes.data, off.ctypes.data, sc.ctypes.data, H, B, start, k0, k1,
            rec, threads, out.ctypes.data, idx_ptr,
        )
        check_status(rc, "gb_rao_wu_cpu")
        return out, idx

    if B > 0xFFFFFFFF or start > 0xFFFFFFFF or sample.y.size > 0xFFFFFFFF:
        raise ValueError("GPU Rao-Wu requires B, start, and n <= 2^32 - 1")

    y32 = np.ascontiguousarray(sample.ytilde, dtype=np.float32)
    off32 = np.ascontiguousarray(sample.offset, dtype=np.uint32)
    sc32 = np.ascontiguousarray(sample.scale, dtype=np.float32)
    out32 = np.empty(B, dtype=np.float32)
    ms = ctypes.c_double(0.0)

    if backend == "metal":
        rc = lib.gb_metal_rao_wu(
            y32.ctypes.data, off32.ctypes.data, sc32.ctypes.data, H, B, start, k0, k1,
            rec, 0, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        check_status(rc, "gb_metal_rao_wu")
        return out32, idx

    if backend == "cuda":
        if cuda_variant not in _CUDA_VARIANTS:
            raise ValueError(f"unknown cuda_variant: {cuda_variant!r}")
        rc = lib.gb_cuda_rao_wu(
            y32.ctypes.data, off32.ctypes.data, sc32.ctypes.data, H, B, start, k0, k1,
            rec, _CUDA_VARIANTS[cuda_variant], 0, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        check_status(rc, "gb_cuda_rao_wu")
        return out32, idx

    raise ValueError(f"unknown backend: {backend!r}")


def batched_wls(X: ArrayLike, y: ArrayLike, W: ArrayLike) -> np.ndarray:
    """Solve B weighted least-squares fits (X^T diag(w_b) X) beta_b = X^T diag(w_b) y in one GEMM."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or W_arr.ndim != 2:
        raise ValueError("expected X (n, p), y (n,), W (B, n)")
    n, p = X_arr.shape
    if y_arr.shape[0] != n or W_arr.shape[1] != n:
        raise ValueError("dimension mismatch across X, y, and W")

    Z = np.empty((n, p * p + p), dtype=np.float64)
    Z[:, : p * p] = (X_arr[:, :, None] * X_arr[:, None, :]).reshape(n, p * p)
    Z[:, p * p :] = X_arr * y_arr[:, None]
    AZ = np.dot(W_arr, Z)
    A = AZ[:, : p * p].reshape(-1, p, p)
    z = AZ[:, p * p :]
    return np.linalg.solve(A, z[..., None])[..., 0]


def model_assisted_replicates(
    X: ArrayLike, y: ArrayLike, W: ArrayLike, X_pop_total: ArrayLike
) -> np.ndarray:
    """Compute B GREG / model-assisted survey replicates via one product [A | z | t_x | t_y] = W Z."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    t_X = np.asarray(X_pop_total, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or W_arr.ndim != 2 or t_X.ndim != 1:
        raise ValueError("expected X (n, p), y (n,), W (B, n), X_pop_total (p,)")
    n, p = X_arr.shape
    if y_arr.shape[0] != n or W_arr.shape[1] != n or t_X.shape[0] != p:
        raise ValueError("dimension mismatch across X, y, W, and X_pop_total")

    Z = np.empty((n, p * p + 2 * p + 1), dtype=np.float64)
    Z[:, : p * p] = (X_arr[:, :, None] * X_arr[:, None, :]).reshape(n, p * p)
    Z[:, p * p : p * p + p] = X_arr * y_arr[:, None]
    Z[:, p * p + p : p * p + 2 * p] = X_arr
    Z[:, -1] = y_arr

    P = np.dot(W_arr, Z)
    A = P[:, : p * p].reshape(-1, p, p)
    z = P[:, p * p : p * p + p]
    t_x_hat = P[:, p * p + p : p * p + 2 * p]
    t_y_hat = P[:, -1]
    betas = np.linalg.solve(A, z[..., None])[..., 0]
    return t_y_hat + np.einsum("bp,bp->b", t_X[None, :] - t_x_hat, betas)
