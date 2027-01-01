"""Matrix-free weighted sums T = W Phi: C11/OpenMP CPU twin + CUDA/Metal + Triton Tensor Core kernel.

The CPU path calls compiled C11/OpenMP (src/cpu/implicit_gemm.c) directly via ctypes;
the native CUDA and Metal paths call gb_cuda_implicit_gemm / gb_metal_implicit_gemm;
the Triton path launches the fused @triton.jit Tensor Core implicit GEMM kernel on CUDA.

All backends share the identical 2D Philox4x32-r counter (q_offset + q, row0 + b, 0, 0)
with 128-row shard alignment (col0 % 128 == 0), guaranteeing bit-identical weights across
unsharded and billion-row out-of-core streaming runs.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._lib import (
    GB_ACCUM_COMPENSATED,
    GB_ACCUM_FP32,
    GB_ACCUM_FP64,
    GB_WEIGHT_POISSON,
    GB_WEIGHT_RADEMACHER,
    GBGemmOpts,
    check_status,
    load_lib,
)

__all__ = [
    "CDF31",
    "CDF16",
    "weights_cpu",
    "bootstrap_sums_cpu",
    "weights",
    "bootstrap_sums",
    "bootstrap_sums_stream",
]

CDF31 = [
    round(sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) * 2**31)
    for k in range(9)
]
CDF16 = [
    round(sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) * 2**16)
    for k in range(7)
]

_SCHEME_ID = {"poisson": GB_WEIGHT_POISSON, "rademacher": GB_WEIGHT_RADEMACHER}
_ACCUM_ID = {"fp64": GB_ACCUM_FP64, "fp32": GB_ACCUM_FP32, "compensated": GB_ACCUM_COMPENSATED}


def _split_seed(seed: int) -> tuple[int, int]:
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


def _validate_common(
    scheme: str, bits: int, rounds: int, row0: int, B: int, col0: int = 0
) -> None:
    if scheme not in _SCHEME_ID:
        raise ValueError(f"unknown weight scheme: {scheme!r} (expected 'poisson' or 'rademacher')")
    if scheme == "poisson" and bits not in (16, 32):
        raise ValueError(f"bits must be 16 or 32 for Poisson weights, got {bits!r}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if row0 < 0:
        raise ValueError(f"row0 must be >= 0, got {row0}")
    if col0 < 0 or (col0 % 128) != 0:
        raise ValueError(f"col0 must be >= 0 and a multiple of 128, got {col0}")
    if B <= 0:
        raise ValueError(f"B must be >= 1, got {B}")


def _prepare_host_out(
    out: np.ndarray | None, B: int, k: int, squeeze: bool, accumulate_into_out: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Validate or allocate a C-contiguous float64 output array for host/native calls."""
    if out is None:
        if accumulate_into_out:
            raise ValueError("accumulate_into_out=True requires an existing float64 out array")
        buf = np.empty((B, k), dtype=np.float64)
        return buf, (buf[:, 0] if squeeze else buf)

    if not isinstance(out, np.ndarray) or out.dtype != np.float64 or not out.flags["C_CONTIGUOUS"]:
        raise ValueError("out must be a C-contiguous float64 numpy.ndarray")
    expected = (B,) if squeeze else (B, k)
    if out.shape != expected:
        raise ValueError(f"out has shape {out.shape}, expected {expected}")
    view2d = out[:, None] if squeeze else out
    return view2d, out


def weights_cpu(
    n: int,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    col0: int = 0,
    threads: int = 0,
) -> np.ndarray:
    """Materialize B x n on-chip weights via C11/OpenMP (bit-identical to GPU kernels)."""
    _validate_common(scheme, bits, rounds, row0, B, col0)
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if threads < 0:
        raise ValueError(f"threads must be >= 0, got {threads}")

    opts = GBGemmOpts(
        scheme=_SCHEME_ID[scheme],
        accum=GB_ACCUM_FP64,
        bits=int(bits),
        rounds=int(rounds),
        row0=int(row0),
        col0=int(col0),
        block_n=64,
        threads=int(threads),
        simulate_fp16_split=0,
        accumulate_into_out=0,
    )
    out = np.empty((B, n), dtype=np.int32)
    rc = load_lib().gb_weights_cpu(
        int(n), int(B), int(seed) & 0xFFFFFFFFFFFFFFFF, ctypes.byref(opts), out.ctypes.data
    )
    check_status(rc, "gb_weights_cpu")
    return out.astype(np.int8) if scheme == "rademacher" else out


def bootstrap_sums_cpu(
    Phi: ArrayLike,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    col0: int = 0,
    accumulate: Literal["fp32", "compensated", "fp64"] = "fp64",
    block_n: int = 64,
    simulate_fp16_split: bool = False,
    threads: int = 0,
    out: np.ndarray | None = None,
    accumulate_into_out: bool = False,
) -> np.ndarray:
    """Compute (or accumulate) matrix-free T = W Phi via C11/OpenMP (never allocates B x n W)."""
    _validate_common(scheme, bits, rounds, row0, B, col0)
    if accumulate not in _ACCUM_ID:
        raise ValueError(f"unknown accumulate mode: {accumulate!r}")
    if block_n <= 0:
        raise ValueError(f"block_n must be >= 1, got {block_n}")
    if threads < 0:
        raise ValueError(f"threads must be >= 0, got {threads}")

    P = np.ascontiguousarray(Phi, dtype=np.float64)
    if P.ndim not in (1, 2):
        raise ValueError(f"Phi must be 1D or 2D, got ndim={P.ndim}")
    squeeze = P.ndim == 1
    if squeeze:
        P = P[:, None]
    n, k = P.shape
    if n <= 0 or k <= 0:
        raise ValueError(f"Phi must be non-empty, got shape {P.shape}")

    out2d, ret = _prepare_host_out(out, B, k, squeeze, accumulate_into_out)
    opts = GBGemmOpts(
        scheme=_SCHEME_ID[scheme],
        accum=_ACCUM_ID[accumulate],
        bits=int(bits),
        rounds=int(rounds),
        row0=int(row0),
        col0=int(col0),
        block_n=int(block_n),
        threads=int(threads),
        simulate_fp16_split=int(bool(simulate_fp16_split)),
        accumulate_into_out=int(bool(accumulate_into_out)),
    )
    rc = load_lib().gb_implicit_gemm_cpu(
        P.ctypes.data,
        int(n),
        int(k),
        int(B),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        ctypes.byref(opts),
        out2d.ctypes.data,
    )
    check_status(rc, "gb_implicit_gemm_cpu")
    return ret


# ---------------------------------------------------------------------------
# Triton fused GPU Tensor Core kernel (torch and triton imported separately)
# ---------------------------------------------------------------------------

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = _HAS_TORCH
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:  # pragma: no cover
    A0, A1, A2, A3, A4, A5, A6, A7, A8 = (tl.constexpr(c) for c in CDF31)
    H0, H1, H2, H3, H4, H5, H6 = (tl.constexpr(c) for c in CDF16)
    _M0: tl.constexpr = 0xD2511F53
    _M1: tl.constexpr = 0xCD9E8D57
    _W0: tl.constexpr = 0x9E3779B9
    _W1: tl.constexpr = 0xBB67AE85

    @triton.jit
    def _philox4x32(c0, c1, k0, k1, ROUNDS: tl.constexpr):
        x0, x1 = c0.to(tl.uint32), c1.to(tl.uint32)
        x2, x3 = tl.zeros_like(x0), tl.zeros_like(x0)
        key0, key1 = k0.to(tl.uint32), k1.to(tl.uint32)
        for _ in tl.static_range(ROUNDS):
            hi0, lo0 = tl.umulhi(x0, _M0), x0 * _M0
            hi1, lo1 = tl.umulhi(x2, _M1), x2 * _M1
            x0, x1, x2, x3 = hi1 ^ x1 ^ key0, lo1, hi0 ^ x3 ^ key1, lo0
            key0, key1 = key0 + _W0, key1 + _W1
        return x0, x1, x2, x3

    @triton.jit
    def _poisson31(r):
        u = (r >> 1).to(tl.int32)
        w = (u >= A0).to(tl.int32) + (u >= A1).to(tl.int32) + (u >= A2).to(tl.int32)
        w += (u >= A3).to(tl.int32) + (u >= A4).to(tl.int32) + (u >= A5).to(tl.int32)
        return w + (u >= A6).to(tl.int32) + (u >= A7).to(tl.int32) + (u >= A8).to(tl.int32)

    @triton.jit
    def _poisson16(u):
        t1 = u >= H3
        t2 = u >= tl.where(t1, H5, H1)
        t3 = u >= tl.where(t1, tl.where(t2, H6, H4), tl.where(t2, H2, H0))
        return 4 * t1.to(tl.int32) + 2 * t2.to(tl.int32) + t3.to(tl.int32)

    @triton.jit
    def _half16(r, SHIFT: tl.constexpr):
        return _poisson16(((r >> SHIFT) & 0xFFFF).to(tl.int32))

    @triton.jit
    def _neumaier_step(acc, comp, delta):
        t = acc + delta
        comp = comp + tl.where(
            tl.abs(acc) >= tl.abs(delta), (acc - t) + delta, (delta - t) + acc
        )
        return t, comp

    @triton.jit
    def _weight_tile(
        k0, k1, rows, n0, col0, n,
        BB: tl.constexpr, BN: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
    ):
        cols = n0 + tl.arange(0, BN)
        g_n0 = col0.to(tl.int64) + n0
        if SCHEME == 1:
            # Strictly require BN == 128 so all 128 bits of every Philox block are used.
            tl.static_assert(BN == 128, "Rademacher weight tiles require BN == 128")
            q_val = tl.zeros((BB,), dtype=tl.uint32) + (g_n0 // 128).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q_val, rows, k0, k1, ROUNDS)
            c_loc = tl.arange(0, BN)
            bit_idx = (c_loc & 31).to(tl.uint32)
            w_idx = c_loc // 32
            word = tl.where(
                w_idx[None, :] == 0,
                r0[:, None],
                tl.where(
                    w_idx[None, :] == 1,
                    r1[:, None],
                    tl.where(w_idx[None, :] == 2, r2[:, None], r3[:, None]),
                ),
            )
            w = (2 * ((word >> bit_idx[None, :]) & 1).to(tl.int32) - 1).to(tl.float16)
        elif BITS == 32:
            q = ((g_n0 // 4) + tl.arange(0, BN // 4).to(tl.int64)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None], k0, k1, ROUNDS)
            w = tl.reshape(
                tl.join(
                    tl.join(_poisson31(r0), _poisson31(r2)),
                    tl.join(_poisson31(r1), _poisson31(r3)),
                ),
                (BB, BN),
            ).to(tl.float16)
        else:
            q = ((g_n0 // 8) + tl.arange(0, BN // 8).to(tl.int64)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None], k0, k1, ROUNDS)
            low = tl.join(
                tl.join(_half16(r0, 0), _half16(r2, 0)),
                tl.join(_half16(r1, 0), _half16(r3, 0)),
            )
            high = tl.join(
                tl.join(_half16(r0, 16), _half16(r2, 16)),
                tl.join(_half16(r1, 16), _half16(r3, 16)),
            )
            w = tl.reshape(tl.join(low, high), (BB, BN)).to(tl.float16)
        return tl.where(cols[None, :] < n, w, 0.0)

    @triton.jit
    def _product_fp16_split_impl(
        hi, lo, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, K_STRIPS: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = row0.to(tl.uint32) + local_rows.to(tl.uint32)
        k_base = tl.program_id(1).to(tl.int64) * (KB * K_STRIPS)
        kk0 = k_base + tl.arange(0, KB).to(tl.int64)
        acc0 = tl.zeros((BB, KB), dtype=tl.float32)
        comp0 = tl.zeros((BB, KB), dtype=tl.float32)

        if K_STRIPS == 2:
            kk1 = k_base + KB + tl.arange(0, KB).to(tl.int64)
            acc1 = tl.zeros((BB, KB), dtype=tl.float32)
            comp1 = tl.zeros((BB, KB), dtype=tl.float32)
            for n0 in range(0, n, BN):
                cols = n0 + tl.arange(0, BN).to(tl.int64)
                # Generate W once and reuse it across both K strips.
                w = _weight_tile(k0, k1, rows, n0, col0, n, BB, BN, SCHEME, BITS, ROUNDS)
                mask = cols[:, None] < n

                offs0 = cols[:, None] * K + kk0[None, :]
                ph0 = tl.load(hi + offs0, mask=mask, other=0.0)
                pl0 = tl.load(lo + offs0, mask=mask, other=0.0)
                if COMPENSATED:
                    delta0 = tl.dot(w, ph0) + tl.dot(w, pl0)
                    acc0, comp0 = _neumaier_step(acc0, comp0, delta0)
                else:
                    acc0 = tl.dot(w, ph0, acc0)
                    acc0 = tl.dot(w, pl0, acc0)

                offs1 = cols[:, None] * K + kk1[None, :]
                ph1 = tl.load(hi + offs1, mask=mask, other=0.0)
                pl1 = tl.load(lo + offs1, mask=mask, other=0.0)
                if COMPENSATED:
                    delta1 = tl.dot(w, ph1) + tl.dot(w, pl1)
                    acc1, comp1 = _neumaier_step(acc1, comp1, delta1)
                else:
                    acc1 = tl.dot(w, ph1, acc1)
                    acc1 = tl.dot(w, pl1, acc1)

            final0 = (acc0.to(tl.float64) + comp0.to(tl.float64)) if COMPENSATED else acc0
            final1 = (acc1.to(tl.float64) + comp1.to(tl.float64)) if COMPENSATED else acc1
            rmask = local_rows[:, None] < B
            tl.store(out + local_rows[:, None] * K + kk0[None, :], final0, mask=rmask)
            tl.store(out + local_rows[:, None] * K + kk1[None, :], final1, mask=rmask)
        else:
            for n0 in range(0, n, BN):
                cols = n0 + tl.arange(0, BN).to(tl.int64)
                w = _weight_tile(k0, k1, rows, n0, col0, n, BB, BN, SCHEME, BITS, ROUNDS)
                mask = cols[:, None] < n
                offs0 = cols[:, None] * K + kk0[None, :]
                ph0 = tl.load(hi + offs0, mask=mask, other=0.0)
                pl0 = tl.load(lo + offs0, mask=mask, other=0.0)
                if COMPENSATED:
                    delta0 = tl.dot(w, ph0) + tl.dot(w, pl0)
                    acc0, comp0 = _neumaier_step(acc0, comp0, delta0)
                else:
                    acc0 = tl.dot(w, ph0, acc0)
                    acc0 = tl.dot(w, pl0, acc0)
            final0 = (acc0.to(tl.float64) + comp0.to(tl.float64)) if COMPENSATED else acc0
            tl.store(
                out + local_rows[:, None] * K + kk0[None, :], final0, mask=local_rows[:, None] < B
            )

    _AUTOTUNE_KEY = ["n", "K", "KB", "K_STRIPS", "SCHEME", "BITS", "ROUNDS", "COMPENSATED"]

    _CONFIGS_POISSON = [
        triton.Config({"BB": bb, "BN": bn}, num_warps=w, num_stages=s)
        for bb in (64, 128)
        for bn in (64, 128)
        for w in (4, 8)
        for s in (2, 3, 4)
    ]
    # Cap BB = 64 when COMPENSATED=1 and K_STRIPS=2 (20,480 regs/CTA -> zero spills on SM90).
    _CONFIGS_POISSON_COMP_WIDE = [
        triton.Config({"BB": 64, "BN": bn}, num_warps=w, num_stages=s)
        for bn in (64, 128)
        for w in (4, 8)
        for s in (2, 3, 4)
    ]
    # Enforce BN = 128 for Rademacher so every Philox call produces 128 used weights.
    _CONFIGS_RADEMACHER = [
        triton.Config({"BB": bb, "BN": 128}, num_warps=w, num_stages=s)
        for bb in (64, 128)
        for w in (4, 8)
        for s in (2, 3, 4)
    ]
    _CONFIGS_RADEMACHER_COMP_WIDE = [
        triton.Config({"BB": 64, "BN": 128}, num_warps=w, num_stages=s)
        for w in (4, 8)
        for s in (2, 3, 4)
    ]

    @triton.autotune(configs=_CONFIGS_POISSON, key=_AUTOTUNE_KEY)
    @triton.jit
    def _product_fp16_split_poisson(
        hi, lo, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, K_STRIPS: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        _product_fp16_split_impl(
            hi, lo, out, n, B, row0, col0, k0, k1,
            K, KB, K_STRIPS, SCHEME, BITS, ROUNDS, COMPENSATED, BB, BN,
        )

    @triton.autotune(configs=_CONFIGS_POISSON_COMP_WIDE, key=_AUTOTUNE_KEY)
    @triton.jit
    def _product_fp16_split_poisson_comp_wide(
        hi, lo, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, K_STRIPS: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        _product_fp16_split_impl(
            hi, lo, out, n, B, row0, col0, k0, k1,
            K, KB, K_STRIPS, SCHEME, BITS, ROUNDS, COMPENSATED, BB, BN,
        )

    @triton.autotune(configs=_CONFIGS_RADEMACHER, key=_AUTOTUNE_KEY)
    @triton.jit
    def _product_fp16_split_rademacher(
        hi, lo, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, K_STRIPS: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        _product_fp16_split_impl(
            hi, lo, out, n, B, row0, col0, k0, k1,
            K, KB, K_STRIPS, SCHEME, BITS, ROUNDS, COMPENSATED, BB, BN,
        )

    @triton.autotune(configs=_CONFIGS_RADEMACHER_COMP_WIDE, key=_AUTOTUNE_KEY)
    @triton.jit
    def _product_fp16_split_rademacher_comp_wide(
        hi, lo, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, K_STRIPS: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        _product_fp16_split_impl(
            hi, lo, out, n, B, row0, col0, k0, k1,
            K, KB, K_STRIPS, SCHEME, BITS, ROUNDS, COMPENSATED, BB, BN,
        )

    @triton.jit
    def _product_fp64(
        phi_ptr, out, n, B, row0, col0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, SCHEME: tl.constexpr, BITS: tl.constexpr,
        ROUNDS: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = row0.to(tl.uint32) + local_rows.to(tl.uint32)
        kk = tl.program_id(1).to(tl.int64) * KB + tl.arange(0, KB).to(tl.int64)
        acc = tl.zeros((BB, KB), dtype=tl.float64)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN).to(tl.int64)
            w = _weight_tile(k0, k1, rows, n0, col0, n, BB, BN, SCHEME, BITS, ROUNDS).to(tl.float64)
            p = tl.load(phi_ptr + cols[:, None] * K + kk[None, :], mask=cols[:, None] < n, other=0.0)
            acc = tl.dot(w, p, acc)
        tl.store(out + local_rows[:, None] * K + kk[None, :], acc, mask=local_rows[:, None] < B)

    @triton.jit
    def _write_weights(
        W, n, B, row0, col0, k0, k1,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = row0.to(tl.uint32) + local_rows.to(tl.uint32)
        n0 = tl.program_id(1).to(tl.int64) * BN
        w = _weight_tile(k0, k1, rows, n0, col0, n, BB, BN, SCHEME, BITS, ROUNDS)
        cols = n0 + tl.arange(0, BN).to(tl.int64)
        tl.store(
            W + local_rows[:, None] * n + cols[None, :],
            w,
            mask=(local_rows[:, None] < B) & (cols[None, :] < n),
        )


def _bootstrap_sums_native_gpu(
    Phi: ArrayLike,
    B: int,
    seed: int,
    *,
    scheme: str,
    bits: int,
    rounds: int,
    row0: int,
    col0: int,
    accumulate: str,
    backend: Literal["cuda", "metal"],
    out: np.ndarray | None,
    accumulate_into_out: bool,
) -> np.ndarray:
    """Invoke native gb_cuda_implicit_gemm or gb_metal_implicit_gemm via ctypes."""
    arr = Phi.detach().cpu().numpy() if (_HAS_TORCH and isinstance(Phi, torch.Tensor)) else Phi
    P = np.ascontiguousarray(arr, dtype=np.float32)
    if P.ndim not in (1, 2):
        raise ValueError(f"Phi must be 1D or 2D, got ndim={P.ndim}")
    squeeze = P.ndim == 1
    if squeeze:
        P = P[:, None]
    n, k = P.shape
    if n <= 0 or k <= 0:
        raise ValueError(f"Phi must be non-empty, got shape {P.shape}")
    if n > 0xFFFFFFFF or k > 0xFFFFFFFF or B > 0xFFFFFFFF:
        raise ValueError("native GPU implicit GEMM requires n, k, B <= 2^32 - 1 per shard")

    lib = load_lib()
    fn_name = "gb_cuda_implicit_gemm" if backend == "cuda" else "gb_metal_implicit_gemm"
    fn = getattr(lib, fn_name, None)
    if fn is None:
        raise RuntimeError(f"native library does not expose {fn_name}")

    out2d, ret = _prepare_host_out(out, B, k, squeeze, accumulate_into_out)
    opts = GBGemmOpts(
        scheme=_SCHEME_ID[scheme],
        accum=_ACCUM_ID[accumulate],
        bits=int(bits),
        rounds=int(rounds),
        row0=int(row0),
        col0=int(col0),
        block_n=64,
        threads=0,
        simulate_fp16_split=0,
        accumulate_into_out=int(bool(accumulate_into_out)),
    )
    elapsed_ms = ctypes.c_double(0.0)
    rc = fn(
        P.ctypes.data,
        int(n),
        int(k),
        int(B),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        ctypes.byref(opts),
        out2d.ctypes.data,
        ctypes.byref(elapsed_ms),
    )
    check_status(rc, fn_name)
    return ret


def bootstrap_sums(
    Phi: Any,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    col0: int = 0,
    accumulate: Literal["auto", "fp32", "compensated", "fp64"] = "auto",
    threads: int = 0,
    backend: Literal["auto", "triton", "cpu", "cuda", "metal"] = "auto",
    out: Any | None = None,
    accumulate_into_out: bool = False,
) -> Any:
    """Compute (or accumulate) matrix-free T = W Phi via Triton, native CUDA/Metal, or C11 CPU.

    ``accumulate="auto"`` selects exact ``"fp64"`` on CPU and Neumaier ``"compensated"``
    on GPU backends. Set ``col0`` (a multiple of 128) and ``accumulate_into_out=True`` to
    reduce arbitrarily large datasets across shards in exact IEEE-754 float64.
    """
    if backend not in ("auto", "triton", "cpu", "cuda", "metal"):
        raise ValueError(
            f"unknown backend: {backend!r} (expected 'auto', 'triton', 'cpu', 'cuda', or 'metal')"
        )
    if accumulate != "auto" and accumulate not in _ACCUM_ID:
        raise ValueError(f"unknown accumulate mode: {accumulate!r}")
    _validate_common(scheme, bits, rounds, row0, B, col0)

    if backend in ("cuda", "metal"):
        eff_accum = "compensated" if accumulate == "auto" else accumulate
        return _bootstrap_sums_native_gpu(
            Phi,
            B,
            seed,
            scheme=scheme,
            bits=bits,
            rounds=rounds,
            row0=row0,
            col0=col0,
            accumulate=eff_accum,
            backend=backend,
            out=out,
            accumulate_into_out=accumulate_into_out,
        )

    is_cuda_tensor = _HAS_TORCH and isinstance(Phi, torch.Tensor) and Phi.is_cuda
    use_triton = (backend == "triton") or (backend == "auto" and _HAS_TRITON and is_cuda_tensor)

    if not use_triton:
        eff_accum = "fp64" if accumulate == "auto" else accumulate
        arr = Phi.detach().cpu().numpy() if (_HAS_TORCH and isinstance(Phi, torch.Tensor)) else Phi
        return bootstrap_sums_cpu(
            arr,
            B,
            seed,
            scheme=scheme,
            bits=bits,
            rounds=rounds,
            row0=row0,
            col0=col0,
            accumulate=eff_accum,
            threads=threads,
            out=out,
            accumulate_into_out=accumulate_into_out,
        )

    if not (_HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("Triton backend requires torch with CUDA and triton installed.")

    tensor = Phi if isinstance(Phi, torch.Tensor) else torch.as_tensor(Phi, device="cuda")
    if not tensor.is_cuda:
        tensor = tensor.to(device="cuda")
    if tensor.ndim not in (1, 2):
        raise ValueError(f"Phi must be 1D or 2D, got ndim={tensor.ndim}")

    eff_accum = "compensated" if accumulate == "auto" else accumulate
    k0, k1 = _split_seed(seed)
    scheme_id = _SCHEME_ID[scheme]
    squeeze = tensor.ndim == 1
    P64 = tensor.to(torch.float64)
    if squeeze:
        P64 = P64[:, None]
    n_rows, k_orig = P64.shape
    if n_rows <= 0 or k_orig <= 0:
        raise ValueError(f"Phi must be non-empty, got shape {tuple(P64.shape)}")

    if accumulate_into_out:
        if out is None or not isinstance(out, torch.Tensor) or out.dtype != torch.float64:
            raise ValueError("accumulate_into_out=True on Triton requires a float64 torch.Tensor")
        expected_shape = (B,) if squeeze else (B, k_orig)
        if tuple(out.shape) != expected_shape:
            raise ValueError(f"out has shape {tuple(out.shape)}, expected {expected_shape}")

    K = max(16, triton.next_power_of_2(k_orig))

    if eff_accum == "fp64":
        P_pad = torch.zeros((n_rows, K), device=tensor.device, dtype=torch.float64)
        P_pad[:, :k_orig] = P64
        KB = min(K, 64)
        BN = 128 if scheme_id == GB_WEIGHT_RADEMACHER else 64
        out_buf = torch.empty((B, K), device=tensor.device, dtype=torch.float64)
        _product_fp64[(triton.cdiv(B, 64), K // KB)](
            P_pad,
            out_buf,
            n_rows,
            B,
            int(row0),
            int(col0),
            k0,
            k1,
            K=K,
            KB=KB,
            SCHEME=scheme_id,
            BITS=bits,
            ROUNDS=rounds,
            BB=64,
            BN=BN,
        )
        res = out_buf[:, :k_orig]
        res_out = res[:, 0] if squeeze else res
        if accumulate_into_out:
            out.add_(res_out)
            return out
        if out is not None:
            out.copy_(res_out)
            return out
        return res_out

    col_scale = P64.abs().amax(dim=0)
    col_scale = torch.where(col_scale > 0.0, col_scale, torch.ones_like(col_scale))
    P_norm = torch.zeros((n_rows, K), device=tensor.device, dtype=torch.float64)
    P_norm[:, :k_orig] = P64 / col_scale[None, :]
    hi = P_norm.half()
    lo = (P_norm - hi.to(torch.float64)).half()

    comp = eff_accum == "compensated"
    # Cap KB <= 64 (eliminates H100 register spill storm) and reuse W across 2 K-strips when K > 64.
    KB = min(K, 64)
    k_strips = 2 if K > 64 else 1
    out_buf = torch.empty(
        (B, K), device=tensor.device, dtype=torch.float64 if comp else torch.float32
    )

    if scheme_id == GB_WEIGHT_RADEMACHER:
        kernel = (
            _product_fp16_split_rademacher_comp_wide
            if (comp and k_strips == 2)
            else _product_fp16_split_rademacher
        )
    else:
        kernel = (
            _product_fp16_split_poisson_comp_wide
            if (comp and k_strips == 2)
            else _product_fp16_split_poisson
        )

    kernel[lambda meta: (triton.cdiv(B, meta["BB"]), K // (KB * k_strips))](
        hi,
        lo,
        out_buf,
        n_rows,
        B,
        int(row0),
        int(col0),
        k0,
        k1,
        K=K,
        KB=KB,
        K_STRIPS=k_strips,
        SCHEME=scheme_id,
        BITS=bits,
        ROUNDS=rounds,
        COMPENSATED=int(comp),
    )
    res = out_buf[:, :k_orig].to(torch.float64) * col_scale[None, :]
    res_out = res[:, 0] if squeeze else res
    if accumulate_into_out:
        out.add_(res_out)
        return out
    if out is not None:
        out.copy_(res_out)
        return out
    return res_out


def bootstrap_sums_stream(
    shards: Iterable[Any],
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    col0: int = 0,
    accumulate: Literal["auto", "fp32", "compensated", "fp64"] = "auto",
    threads: int = 0,
    backend: Literal["auto", "triton", "cpu", "cuda", "metal"] = "auto",
) -> Any:
    """Stream arbitrarily large datasets shard-by-shard in constant memory into float64 T = W Phi.

    Every non-final shard must have row count divisible by 128 so 2D Philox counters align
    bit-for-bit with an unsharded run. The final shard may have any positive length.
    """
    _validate_common(scheme, bits, rounds, row0, B, col0)

    offset = int(col0)
    acc: Any = None
    prev_unaligned = False

    for shard_idx, shard in enumerate(shards):
        if prev_unaligned:
            raise ValueError(
                f"non-final shard ended at offset {offset}, which is not a multiple of 128"
            )
        if _HAS_TORCH and isinstance(shard, torch.Tensor):
            n_s = int(shard.shape[0])
        else:
            shard = np.asarray(shard)
            n_s = int(shard.shape[0])
        if n_s <= 0:
            raise ValueError(f"shard {shard_idx} is empty")

        if shard_idx == 0:
            acc = bootstrap_sums(
                shard,
                B,
                seed,
                scheme=scheme,
                bits=bits,
                rounds=rounds,
                row0=row0,
                col0=offset,
                accumulate=accumulate,
                threads=threads,
                backend=backend,
            )
        else:
            acc = bootstrap_sums(
                shard,
                B,
                seed,
                scheme=scheme,
                bits=bits,
                rounds=rounds,
                row0=row0,
                col0=offset,
                accumulate=accumulate,
                threads=threads,
                backend=backend,
                out=acc,
                accumulate_into_out=True,
            )

        offset += n_s
        prev_unaligned = (offset % 128) != 0

    if acc is None:
        raise ValueError("shards iterable must yield at least one shard")
    return acc


def weights(
    n: int,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    col0: int = 0,
    threads: int = 0,
    backend: Literal["auto", "triton", "cpu"] = "auto",
) -> Any:
    """Materialize B x n weights via Triton (CUDA) or C11/OpenMP (CPU)."""
    if backend not in ("auto", "triton", "cpu"):
        raise ValueError(f"unknown backend: {backend!r} (expected 'auto', 'triton', or 'cpu')")
    _validate_common(scheme, bits, rounds, row0, B, col0)
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")

    use_triton = (backend == "triton") or (
        backend == "auto" and _HAS_TRITON and torch.cuda.is_available()
    )
    if not use_triton:
        return weights_cpu(
            n,
            B,
            seed,
            scheme=scheme,
            bits=bits,
            rounds=rounds,
            row0=row0,
            col0=col0,
            threads=threads,
        )
    if not (_HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("Triton backend requires torch with CUDA and triton installed.")

    k0, k1 = _split_seed(seed)
    scheme_id = _SCHEME_ID[scheme]
    BN = 128 if scheme_id == GB_WEIGHT_RADEMACHER else 64
    W = torch.empty((B, n), device="cuda", dtype=torch.float16)
    _write_weights[(triton.cdiv(B, 64), triton.cdiv(n, BN))](
        W,
        n,
        B,
        int(row0),
        int(col0),
        k0,
        k1,
        SCHEME=scheme_id,
        BITS=bits,
        ROUNDS=rounds,
        BB=64,
        BN=BN,
    )
    return W
