"""Thin Python bindings for gpu-bootstrap (C11/OpenMP/GCD + CUDA + Metal + Triton)."""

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
    check_status,
    lib_origin,
    load_lib,
)
from .survey import (
    StratifiedSample,
    _normalize_seed,
    batched_wls,
    model_assisted_replicates,
    rao_wu,
)
from .triton_gemm import bootstrap_sums, bootstrap_sums_stream, weights

__all__ = [
    "runtime_info",
    "philox4x32",
    "draw_indices",
    "seed_to_key",
    "bootstrap_sums",
    "bootstrap_sums_stream",
    "weights",
    "StratifiedSample",
    "rao_wu",
    "batched_wls",
    "model_assisted_replicates",
    "iid_moments",
    "correlation_from_sums",
    "jackknife_correlation",
    "intervals",
]

_CUDA_IID_VARIANTS = {
    "plain_global": GB_CUDA_IID_PLAIN_GLOBAL,
    "plain_shared": GB_CUDA_IID_PLAIN_SHARED,
    "unrolled_global": GB_CUDA_IID_UNROLLED_GLOBAL,
    "unrolled_shared": GB_CUDA_IID_UNROLLED_SHARED,
}


def runtime_info() -> dict[str, Any]:
    """Report compiled native backend capabilities (CPU threading/SIMD, Metal, CUDA)."""
    lib = load_lib()
    cuda_buf = ctypes.create_string_buffer(128)
    has_cuda = bool(lib.gb_cuda_available())
    if has_cuda:
        lib.gb_cuda_device_name(cuda_buf, 128)
    metal_name = lib.gb_metal_device_name()
    threading_name = lib.gb_threading_backend()
    return {
        "library": lib_origin(),
        "threading": threading_name.decode("utf-8") if threading_name else "serial",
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
    key: int | tuple[int, int],
    rounds: int = 10,
) -> tuple[int, int, int, int]:
    """Evaluate Philox4x32-r via libgpubootstrap on a 4-word counter and key."""
    if len(counter) != 4:
        raise ValueError(f"counter must have length 4, got {len(counter)}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    k0, k1 = _normalize_seed(key)
    buf = np.array([int(c) & 0xFFFFFFFF for c in counter], dtype=np.uint32)
    rc = load_lib().gb_philox4x32_r(buf.ctypes.data, k0, k1, int(rounds))
    check_status(rc, "gb_philox4x32_r")
    return (int(buf[0]), int(buf[1]), int(buf[2]), int(buf[3]))


def draw_indices(
    n_h: int,
    B: int,
    seed: int | tuple[int, int],
    *,
    group: int = 0,
    start: int = 0,
    draws: int | None = None,
) -> np.ndarray:
    """Draw B x draws exact uniform indices in [0, n_h) via C11 Philox + Lemire."""
    m = (n_h - 1) if draws is None else int(draws)
    if n_h < 1 or n_h > 0xFFFFFFFF:
        raise ValueError(f"n_h must be in [1, 2^32 - 1], got {n_h}")
    if B <= 0:
        raise ValueError(f"B must be >= 1, got {B}")
    if m <= 0:
        raise ValueError(f"draws must be >= 1, got {m}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    k0, k1 = _normalize_seed(seed)
    out = np.empty((B, m), dtype=np.uint32)
    rc = load_lib().gb_draw_indices_cpu(
        int(n_h), int(B), m, int(group) & 0xFFFFFFFF, int(start), k0, k1, out.ctypes.data
    )
    check_status(rc, "gb_draw_indices_cpu")
    return out


def iid_moments(
    F: ArrayLike,
    B: int,
    seed: int | tuple[int, int],
    *,
    start: int = 0,
    record: int = 0,
    backend: Literal["auto", "cpu-simd", "cpu-scalar", "cuda"] = "cpu-simd",
    cuda_variant: Literal[
        "plain_global", "plain_shared", "unrolled_global", "unrolled_shared"
    ] = "unrolled_shared",
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute B i.i.d. bootstrap moment sums for R datasets (R, n, C) via C or CUDA."""
    if B <= 0:
        raise ValueError(f"B must be >= 1, got {B}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    if record < 0:
        raise ValueError(f"record must be >= 0, got {record}")
    if threads < 0:
        raise ValueError(f"threads must be >= 0, got {threads}")

    arr = np.ascontiguousarray(F, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"F must have shape (n, C) or (R, n, C), got ndim={arr.ndim}")
    R, n, C = arr.shape
    if R <= 0 or n <= 0 or C not in (1, 2):
        raise ValueError(f"invalid F shape {arr.shape}: require R>=1, n>=1, C in {{1, 2}}")

    lib = load_lib()
    if backend == "auto":
        backend = "cuda" if lib.gb_cuda_available() else "cpu-simd"

    K = 5 if C == 2 else 1
    rec = min(int(record), int(B))
    idx = np.empty((R, rec, n), dtype=np.uint32) if rec > 0 else None
    idx_ptr = idx.ctypes.data if idx is not None else 0
    k0, k1 = _normalize_seed(seed)

    if backend in ("cpu-simd", "cpu-scalar"):
        out = np.empty((R, B, K), dtype=np.float64)
        fn = lib.gb_iid_moments_cpu_simd if backend == "cpu-simd" else lib.gb_iid_moments_cpu
        rc = fn(arr.ctypes.data, R, n, C, B, start, k0, k1, rec, threads, out.ctypes.data, idx_ptr)
        check_status(rc, "gb_iid_moments_cpu")
        return out, idx

    if backend == "cuda":
        if cuda_variant not in _CUDA_IID_VARIANTS:
            raise ValueError(f"unknown cuda_variant: {cuda_variant!r}")
        if R > 65535 or n > 0xFFFFFFFF or B > 0xFFFFFFFF or start > 0xFFFFFFFF:
            raise ValueError("CUDA i.i.d. requires R <= 65535 and n, B, start <= 2^32 - 1")
        out32 = np.empty((R, B, K), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        rc = lib.gb_cuda_iid_moments(
            arr.ctypes.data, R, n, C, B, start, k0, k1, rec,
            _CUDA_IID_VARIANTS[cuda_variant], 256, out32.ctypes.data, idx_ptr, ctypes.byref(ms),
        )
        check_status(rc, "gb_cuda_iid_moments")
        return out32, idx

    raise ValueError(f"unknown backend: {backend!r}")


def correlation_from_sums(sums: ArrayLike, n: int) -> np.ndarray | float:
    """Compute Pearson correlations from rows of 5 sums [sx, sy, sxx, syy, sxy] in C11."""
    arr = np.ascontiguousarray(sums, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 5:
        raise ValueError(f"sums must have trailing dimension 5, got shape {arr.shape}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    shape = arr.shape[:-1]
    count = int(np.prod(shape)) if shape else 1
    if count <= 0:
        raise ValueError("sums must be non-empty")
    out = np.empty(count, dtype=np.float64)
    rc = load_lib().gb_correlation_from_sums(arr.ctypes.data, count, int(n), out.ctypes.data)
    check_status(rc, "gb_correlation_from_sums")
    return out.reshape(shape) if shape else float(out[0])


def jackknife_correlation(F: ArrayLike) -> np.ndarray:
    """Compute O(n) leave-one-out jackknife correlations for an n x 2 sample in C11."""
    arr = np.ascontiguousarray(F, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"F must have shape (n, 2) with n >= 3, got {arr.shape}")
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    rc = load_lib().gb_jackknife_correlation(arr.ctypes.data, n, out.ctypes.data)
    check_status(rc, "gb_jackknife_correlation")
    return out


def intervals(
    replicates: ArrayLike,
    theta: float,
    jackknife: ArrayLike,
    level: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """Compute standard, percentile, and BCa two-sided confidence intervals in C11."""
    reps = np.ascontiguousarray(replicates, dtype=np.float64).ravel()
    jack = np.ascontiguousarray(jackknife, dtype=np.float64).ravel()
    if reps.size < 2:
        raise ValueError(f"replicates must have at least 2 values, got {reps.size}")
    if jack.size < 2:
        raise ValueError(f"jackknife must have at least 2 values, got {jack.size}")
    if not (0.0 < float(level) < 1.0):
        raise ValueError(f"level must lie in (0, 1), got {level}")

    ci_std = np.empty(2, dtype=np.float64)
    ci_pct = np.empty(2, dtype=np.float64)
    ci_bca = np.empty(2, dtype=np.float64)
    rc = load_lib().gb_intervals_from_replicates(
        reps.ctypes.data, reps.size, float(theta), jack.ctypes.data, jack.size,
        1.0 - float(level), ci_std.ctypes.data, ci_pct.ctypes.data, ci_bca.ctypes.data,
    )
    check_status(rc, "gb_intervals_from_replicates")
    return {
        "standard": (float(ci_std[0]), float(ci_std[1])),
        "percentile": (float(ci_pct[0]), float(ci_pct[1])),
        "BCa": (float(ci_bca[0]), float(ci_bca[1])),
    }
