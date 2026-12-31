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
    GB_OK,
    load_lib,
)

__all__ = ["StratifiedSample", "rao_wu", "batched_wls", "model_assisted_replicates"]

_CUDA_VARIANTS = {
    "block": GB_CUDA_RAO_WU_BLOCK,
    "warp": GB_CUDA_RAO_WU_WARP,
    "warp_shared": GB_CUDA_RAO_WU_WARP_SHARED,
}


@dataclass(frozen=True, eq=False)
class StratifiedSample:
    """Stratified sample with units sorted by stratum: stratum h is y[offset[h]:offset[h+1]]."""

    y: np.ndarray
    offset: np.ndarray
    N_h: np.ndarray

    @classmethod
    def from_strata(
        cls, y: ArrayLike, strata: ArrayLike, stratum_sizes: ArrayLike
    ) -> StratifiedSample:
        code = np.asarray(strata, dtype=np.int64)
        N_h = np.asarray(stratum_sizes, dtype=np.int64)
        order = np.argsort(code, kind="stable")
        n_h = np.bincount(code, minlength=N_h.size)
        offset = np.concatenate([[0], np.cumsum(n_h)]).astype(np.int64)
        return cls(np.asarray(y, dtype=np.float64)[order], offset, N_h)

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
    key: tuple[int, int],
    *,
    start: int = 0,
    record: int = 0,
    backend: Literal["cpu-simd", "cpu-scalar", "metal", "cuda"] = "cpu-simd",
    cuda_variant: Literal["block", "warp", "warp_shared"] = "warp_shared",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute B stratified Rao-Wu replicate deviations via native C, Metal, or CUDA."""
    lib = load_lib()
    H = int(sample.N_h.size)
    draws = int(sample.y.size - H)
    k0, k1 = int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF
    rec = min(int(record), int(B))
    idx = np.empty((rec, draws), dtype=np.uint32) if rec > 0 else None
    idx_ptr = idx.ctypes.data if idx is not None else 0

    if backend in ("cpu-simd", "cpu-scalar"):
        y = np.ascontiguousarray(sample.ytilde, dtype=np.float64)
        off = np.ascontiguousarray(sample.offset, dtype=np.int64)
        sc = np.ascontiguousarray(sample.scale, dtype=np.float64)
        out = np.empty(B, dtype=np.float64)
        fn = lib.gb_rao_wu_cpu_simd if backend == "cpu-simd" else lib.gb_rao_wu_cpu
        fn(y.ctypes.data, off.ctypes.data, sc.ctypes.data, H, B, start, k0, k1, rec, threads,
           out.ctypes.data, idx_ptr)
        return out, idx

    y32 = np.ascontiguousarray(sample.ytilde, dtype=np.float32)
    off32 = np.ascontiguousarray(sample.offset, dtype=np.uint32)
    sc32 = np.ascontiguousarray(sample.scale, dtype=np.float32)
    out32 = np.empty(B, dtype=np.float32)
    ms = ctypes.c_double(0.0)

    if backend == "metal":
        rc = lib.gb_metal_rao_wu(
            y32.ctypes.data, off32.ctypes.data, sc32.ctypes.data, H, B, start, k0, k1,
            rec, 128, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        if rc != GB_OK:
            raise RuntimeError(f"gb_metal_rao_wu failed with status {rc}")
        return out32, idx

    if backend == "cuda":
        rc = lib.gb_cuda_rao_wu(
            y32.ctypes.data, off32.ctypes.data, sc32.ctypes.data, H, B, start, k0, k1,
            rec, _CUDA_VARIANTS[cuda_variant], 0, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        if rc != GB_OK:
            raise RuntimeError(f"gb_cuda_rao_wu failed with status {rc}")
        return out32, idx

    raise ValueError(f"unknown backend: {backend!r}")


def batched_wls(X: ArrayLike, y: ArrayLike, W: ArrayLike) -> np.ndarray:
    """Solve B weighted least-squares fits (X^T diag(w_b) X) beta_b = X^T diag(w_b) y in one GEMM."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    n, p = X_arr.shape
    Z = np.empty((n, p * p + p), dtype=np.float64)
    Z[:, : p * p] = (X_arr[:, :, None] * X_arr[:, None, :]).reshape(n, p * p)
    Z[:, p * p :] = X_arr * y_arr[:, None]
    AZ = W_arr @ Z
    A = AZ[:, : p * p].reshape(-1, p, p)
    z = AZ[:, p * p :]
    return np.linalg.solve(A, z[..., None])[..., 0]


def model_assisted_replicates(
    X: ArrayLike, y: ArrayLike, W: ArrayLike, X_pop_total: ArrayLike
) -> np.ndarray:
    """Compute B GREG / model-assisted survey replicates via one product [A | z | t_y] = W Z."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    W_arr = np.asarray(W, dtype=np.float64)
    t_X = np.asarray(X_pop_total, dtype=np.float64)
    betas = batched_wls(X_arr, y_arr, W_arr)
    t_y_hat = W_arr @ y_arr
    t_x_hat = W_arr @ X_arr
    return t_y_hat + np.einsum("bp,bp->b", t_X[None, :] - t_x_hat, betas)
