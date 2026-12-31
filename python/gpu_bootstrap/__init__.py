"""Thin Python bindings for gpu-bootstrap (C11/OpenMP/AVX-512 + CUDA + Metal + Triton)."""

from __future__ import annotations

import ctypes
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._lib import (
    GB_CUDA_IID_PLAIN_GLOBAL,
    GB_CUDA_IID_PLAIN_SHARED,
    GB_CUDA_IID_UNROLLED_GLOBAL,
    GB_CUDA_IID_UNROLLED_SHARED,
    GB_OK,
    lib_origin,
    load_lib,
)
from .survey import StratifiedSample, batched_wls, model_assisted_replicates, rao_wu
from .triton_gemm import bootstrap_sums, bootstrap_sums_cpu, weights, weights_cpu

__all__ = [
    "runtime_info",
    "philox4x32",
    "draw_indices",
    "seed_to_key",
    "StratifiedSample",
    "rao_wu",
    "batched_wls",
    "model_assisted_replicates",
    "iid_moments",
    "correlation_from_sums",
    "jackknife_correlation",
    "intervals",
    "bootstrap_sums",
    "bootstrap_sums_cpu",
    "weights",
    "weights_cpu",
]

_CUDA_IID_VARIANTS = {
    "plain_global": GB_CUDA_IID_PLAIN_GLOBAL,
    "plain_shared": GB_CUDA_IID_PLAIN_SHARED,
    "unrolled_global": GB_CUDA_IID_UNROLLED_GLOBAL,
    "unrolled_shared": GB_CUDA_IID_UNROLLED_SHARED,
}


def runtime_info() -> dict[str, Any]:
    """Report compiled native backend capabilities (CPU OpenMP/AVX-512, Metal, CUDA)."""
    lib = load_lib()
    cuda_buf = ctypes.create_string_buffer(128)
    has_cuda = bool(lib.gb_cuda_available())
    if has_cuda:
        lib.gb_cuda_device_name(cuda_buf, 128)
    metal_name = lib.gb_metal_device_name()
    return {
        "library": lib_origin(),
        "openmp": bool(lib.gb_openmp_enabled()),
        "threads": int(lib.gb_threads_available()),
        "simd_bits": int(lib.gb_simd_bits()),
        "metal": bool(lib.gb_metal_available()),
        "metal_device": metal_name.decode("utf-8") if metal_name else "",
        "cuda": has_cuda,
        "cuda_device": cuda_buf.value.decode("utf-8") if has_cuda else "",
    }


def seed_to_key(seed: int) -> tuple[int, int]:
    """Split a 64-bit integer seed into Philox key words (k0, k1)."""
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


def philox4x32(
    counter: tuple[int, int, int, int],
    key: tuple[int, int],
    rounds: int = 10,
) -> tuple[int, int, int, int]:
    """Evaluate Philox4x32-r via libgpubootstrap on a 4-word counter and 2-word key."""
    buf = np.array([int(c) & 0xFFFFFFFF for c in counter], dtype=np.uint32)
    load_lib().gb_philox4x32_r(
        buf.ctypes.data, int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF, int(rounds)
    )
    return (int(buf[0]), int(buf[1]), int(buf[2]), int(buf[3]))


def draw_indices(
    n_h: int,
    B: int,
    key: tuple[int, int],
    *,
    group: int = 0,
    start: int = 0,
    draws: int | None = None,
) -> np.ndarray:
    """Draw B x draws exact uniform indices in [0, n_h) via C11 Philox + Lemire."""
    m = (n_h - 1) if draws is None else int(draws)
    out = np.empty((B, m), dtype=np.uint32)
    load_lib().gb_draw_indices_cpu(
        int(n_h), int(B), m, int(group) & 0xFFFFFFFF, int(start),
        int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF, out.ctypes.data,
    )
    return out


def iid_moments(
    F: ArrayLike,
    B: int,
    key: tuple[int, int],
    *,
    start: int = 0,
    record: int = 0,
    backend: Literal["cpu-simd", "cpu-scalar", "cuda"] = "cpu-simd",
    cuda_variant: Literal[
        "plain_global", "plain_shared", "unrolled_global", "unrolled_shared"
    ] = "unrolled_shared",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute B i.i.d. bootstrap moment sums for R datasets (R, n, C) via C or CUDA."""
    arr = np.ascontiguousarray(F, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    R, n, C = arr.shape
    K = 5 if C == 2 else 1
    rec = min(int(record), int(B))
    idx = np.empty((R, rec, n), dtype=np.uint32) if rec > 0 else None
    idx_ptr = idx.ctypes.data if idx is not None else 0
    k0, k1 = int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF
    lib = load_lib()

    if backend in ("cpu-simd", "cpu-scalar"):
        out = np.empty((R, B, K), dtype=np.float64)
        fn = lib.gb_iid_moments_cpu_simd if backend == "cpu-simd" else lib.gb_iid_moments_cpu
        fn(arr.ctypes.data, R, n, C, B, start, k0, k1, rec, threads, out.ctypes.data, idx_ptr)
        return out, idx

    if backend == "cuda":
        out32 = np.empty((R, B, K), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = lib.gb_cuda_iid_moments(
            arr.ctypes.data, R, n, C, B, start, k0, k1, rec,
            _CUDA_IID_VARIANTS[cuda_variant], 256, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        if rc != GB_OK:
            raise RuntimeError(f"gb_cuda_iid_moments failed with status {rc}")
        return out32, idx

    raise ValueError(f"unknown backend: {backend!r}")


def correlation_from_sums(sums: ArrayLike, n: int) -> np.ndarray:
    """Compute Pearson correlations from rows of 5 sums [sx, sy, sxx, syy, sxy] in C11."""
    arr = np.ascontiguousarray(sums, dtype=np.float64)
    shape = arr.shape[:-1]
    count = int(np.prod(shape)) if shape else 1
    out = np.empty(count, dtype=np.float64)
    load_lib().gb_correlation_from_sums(arr.ctypes.data, count, int(n), out.ctypes.data)
    return out.reshape(shape) if shape else float(out[0])


def jackknife_correlation(F: ArrayLike) -> np.ndarray:
    """Compute O(n) leave-one-out jackknife correlations for an n x 2 sample in C11."""
    arr = np.ascontiguousarray(F, dtype=np.float32)
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    load_lib().gb_jackknife_correlation(arr.ctypes.data, n, out.ctypes.data)
    return out


def intervals(
    replicates: ArrayLike,
    theta: float,
    jackknife: ArrayLike,
    level: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Compute standard, percentile, and BCa two-sided confidence intervals in C11."""
    reps = np.ascontiguousarray(replicates, dtype=np.float64)
    jack = np.ascontiguousarray(jackknife, dtype=np.float64)
    ci_std = np.empty(2, dtype=np.float64)
    ci_pct = np.empty(2, dtype=np.float64)
    ci_bca = np.empty(2, dtype=np.float64)
    rc = load_lib().gb_intervals_from_replicates(
        reps.ctypes.data, reps.size, float(theta), jack.ctypes.data, jack.size,
        1.0 - float(level), ci_std.ctypes.data, ci_pct.ctypes.data, ci_bca.ctypes.data,
    )
    if rc != GB_OK:
        raise RuntimeError(f"gb_intervals_from_replicates failed with status {rc}")
    return {
        "standard": (float(ci_std[0]), float(ci_std[1])),
        "percentile": (float(ci_pct[0]), float(ci_pct[1])),
        "BCa": (float(ci_bca[0]), float(ci_bca[1])),
    }
