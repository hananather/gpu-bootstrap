"""Matrix-free weighted sums T = W Phi: C11/OpenMP CPU twin + Triton Tensor Core kernel.

The CPU path calls compiled C11/OpenMP (src/cpu/implicit_gemm.c) directly via ctypes;
the GPU path launches the fused @triton.jit Tensor Core implicit GEMM kernel on CUDA.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._lib import (
    GB_ACCUM_COMPENSATED,
    GB_ACCUM_FP32,
    GB_ACCUM_FP64,
    GB_WEIGHT_POISSON,
    GB_WEIGHT_RADEMACHER,
    load_lib,
)

__all__ = ["CDF31", "CDF16", "weights_cpu", "bootstrap_sums_cpu", "weights", "bootstrap_sums"]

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


def _seed_to_key(seed: int) -> tuple[int, int]:
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


def weights_cpu(
    n: int,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    threads: int = 0,
) -> np.ndarray:
    """Materialize B x n on-chip weights via C11/OpenMP (bit-identical to Triton GPU)."""
    if scheme not in _SCHEME_ID:
        raise ValueError(f"unknown weight scheme: {scheme!r}")
    if scheme == "poisson" and bits not in (16, 32):
        raise ValueError(f"bits must be 16 or 32, got {bits!r}")
    out = np.empty((B, n), dtype=np.int32)
    load_lib().gb_weights_cpu(
        int(n), int(B), int(seed) & 0xFFFFFFFFFFFFFFFF,
        _SCHEME_ID[scheme], int(bits), int(rounds), int(row0), int(threads),
        out.ctypes.data,
    )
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
    accumulate: Literal["fp32", "compensated", "fp64"] = "fp64",
    block_n: int = 64,
    simulate_fp16_split: bool = False,
    threads: int = 0,
) -> np.ndarray:
    """Compute matrix-free T = W Phi via C11/OpenMP (never allocates B x n W)."""
    if scheme not in _SCHEME_ID:
        raise ValueError(f"unknown weight scheme: {scheme!r}")
    if accumulate not in _ACCUM_ID:
        raise ValueError(f"unknown accumulate mode: {accumulate!r}")
    P = np.ascontiguousarray(Phi, dtype=np.float64)
    squeeze = P.ndim == 1
    if squeeze:
        P = P[:, None]
    n, k = P.shape
    out = np.empty((B, k), dtype=np.float64)
    load_lib().gb_implicit_gemm_cpu(
        P.ctypes.data, int(n), int(k), int(B), int(seed) & 0xFFFFFFFFFFFFFFFF,
        _SCHEME_ID[scheme], int(bits), int(rounds), int(row0),
        _ACCUM_ID[accumulate], int(block_n), int(bool(simulate_fp16_split)),
        int(threads), out.ctypes.data,
    )
    return out[:, 0] if squeeze else out


# ---------------------------------------------------------------------------
# Triton fused GPU Tensor Core kernel (active when torch + triton are installed)
# ---------------------------------------------------------------------------

try:
    import torch
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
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
    def _weight_tile(
        k0, k1, rows, n0, n,
        BB: tl.constexpr, BN: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
    ):
        cols = n0 + tl.arange(0, BN)
        if SCHEME == 1:
            q_val = tl.full((BB,), n0 // 128, dtype=tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q_val, rows.to(tl.uint32), k0, k1, ROUNDS)
            c_loc = tl.arange(0, BN)
            bit_idx = (c_loc & 31).to(tl.uint32)
            w_idx = c_loc // 32
            if BN == 128:
                word = tl.where(
                    w_idx[None, :] == 0, r0[:, None],
                    tl.where(w_idx[None, :] == 1, r1[:, None],
                             tl.where(w_idx[None, :] == 2, r2[:, None], r3[:, None])),
                )
            else:
                lo_pair = tl.where(w_idx[None, :] == 0, r0[:, None], r1[:, None])
                hi_pair = tl.where(w_idx[None, :] == 0, r2[:, None], r3[:, None])
                word = tl.where(((n0 // 64) & 1) == 0, lo_pair, hi_pair)
            w = (2 * ((word >> bit_idx[None, :]) & 1).to(tl.int32) - 1).to(tl.float16)
        elif BITS == 32:
            q = (n0 // 4 + tl.arange(0, BN // 4)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None].to(tl.uint32), k0, k1, ROUNDS)
            w = tl.reshape(
                tl.join(tl.join(_poisson31(r0), _poisson31(r2)),
                        tl.join(_poisson31(r1), _poisson31(r3))),
                (BB, BN),
            ).to(tl.float16)
        else:
            q = (n0 // 8 + tl.arange(0, BN // 8)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None].to(tl.uint32), k0, k1, ROUNDS)
            low = tl.join(tl.join(_half16(r0, 0), _half16(r2, 0)),
                          tl.join(_half16(r1, 0), _half16(r3, 0)))
            high = tl.join(tl.join(_half16(r0, 16), _half16(r2, 16)),
                           tl.join(_half16(r1, 16), _half16(r3, 16)))
            w = tl.reshape(tl.join(low, high), (BB, BN)).to(tl.float16)
        return tl.where(cols[None, :] < n, w, 0.0)

    _CONFIGS = [
        triton.Config({"BB": bb, "BN": bn}, num_warps=w, num_stages=s)
        for bb in (64, 128) for bn in (64, 128) for w in (4, 8) for s in (1, 2)
    ]

    @triton.autotune(configs=_CONFIGS, key=["n", "K", "KB", "SCHEME", "BITS", "ROUNDS", "COMPENSATED"])
    @triton.jit
    def _product_fp16_split(
        hi, lo, out, n, B, row0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, SCHEME: tl.constexpr, BITS: tl.constexpr,
        ROUNDS: tl.constexpr, COMPENSATED: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        kk = tl.program_id(1) * KB + tl.arange(0, KB)
        acc = tl.zeros((BB, KB), dtype=tl.float32)
        comp = tl.zeros((BB, KB), dtype=tl.float32)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN)
            w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
            mask = cols[:, None] < n
            ph = tl.load(hi + cols[:, None] * K + kk[None, :], mask=mask, other=0.0)
            pl = tl.load(lo + cols[:, None] * K + kk[None, :], mask=mask, other=0.0)
            if COMPENSATED:
                delta = tl.dot(w, ph) + tl.dot(w, pl)
                t = acc + delta
                comp += tl.where(tl.abs(acc) >= tl.abs(delta), (acc - t) + delta, (delta - t) + acc)
                acc = t
            else:
                acc = tl.dot(w, ph, acc)
                acc = tl.dot(w, pl, acc)
        final = (acc.to(tl.float64) + comp.to(tl.float64)) if COMPENSATED else acc
        tl.store(out + local_rows[:, None] * K + kk[None, :], final, mask=local_rows[:, None] < B)

    @triton.jit
    def _product_fp64(
        phi_ptr, out, n, B, row0, k0, k1,
        K: tl.constexpr, KB: tl.constexpr, SCHEME: tl.constexpr, BITS: tl.constexpr,
        ROUNDS: tl.constexpr, BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        kk = tl.program_id(1) * KB + tl.arange(0, KB)
        acc = tl.zeros((BB, KB), dtype=tl.float64)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN)
            w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS).to(tl.float64)
            p = tl.load(phi_ptr + cols[:, None] * K + kk[None, :], mask=cols[:, None] < n, other=0.0)
            acc = tl.dot(w, p, acc)
        tl.store(out + local_rows[:, None] * K + kk[None, :], acc, mask=local_rows[:, None] < B)

    @triton.jit
    def _write_weights(
        W, n, B, row0, k0, k1,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
        BB: tl.constexpr, BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        n0 = tl.program_id(1) * BN
        w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
        cols = n0 + tl.arange(0, BN)
        tl.store(W + local_rows[:, None] * n + cols[None, :], w,
                 mask=(local_rows[:, None] < B) & (cols[None, :] < n))


def bootstrap_sums(
    Phi: Any,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    accumulate: Literal["fp32", "compensated", "fp64"] = "compensated",
    backend: Literal["auto", "triton", "cpu"] = "auto",
):
    """Compute matrix-free T = W Phi via Triton (CUDA) or C11/OpenMP (CPU)."""
    use_triton = backend == "triton" or (
        backend == "auto" and _HAS_TRITON and isinstance(Phi, torch.Tensor) and Phi.is_cuda
    )
    if not use_triton:
        if backend == "triton":
            raise RuntimeError("Triton backend requires torch with CUDA and triton installed.")
        arr = Phi.detach().cpu().numpy() if (_HAS_TRITON and isinstance(Phi, torch.Tensor)) else Phi
        return bootstrap_sums_cpu(
            arr, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0, accumulate=accumulate
        )

    k0, k1 = _seed_to_key(seed)
    scheme_id = _SCHEME_ID[scheme]
    squeeze = Phi.ndim == 1
    P64 = Phi.to(torch.float64)
    if squeeze:
        P64 = P64[:, None]
    k_orig = P64.shape[1]
    K = max(16, triton.next_power_of_2(k_orig))

    if accumulate == "fp64":
        P_pad = torch.zeros((P64.shape[0], K), device=Phi.device, dtype=torch.float64)
        P_pad[:, :k_orig] = P64
        KB = min(K, 64)
        out = torch.empty((B, K), device=Phi.device, dtype=torch.float64)
        _product_fp64[(triton.cdiv(B, 64), K // KB)](
            P_pad, out, P64.shape[0], B, row0, k0, k1,
            K=K, KB=KB, SCHEME=scheme_id, BITS=bits, ROUNDS=rounds, BB=64, BN=64,
        )
        res = out[:, :k_orig]
        return res[:, 0] if squeeze else res

    col_scale = P64.abs().amax(dim=0)
    col_scale = torch.where(col_scale > 0.0, col_scale, torch.ones_like(col_scale))
    P_norm = torch.zeros((P64.shape[0], K), device=Phi.device, dtype=torch.float64)
    P_norm[:, :k_orig] = P64 / col_scale[None, :]
    hi = P_norm.half()
    lo = (P_norm - hi.to(torch.float64)).half()
    KB = min(K, 256)
    comp = accumulate == "compensated"
    out = torch.empty((B, K), device=Phi.device, dtype=torch.float64 if comp else torch.float32)
    _product_fp16_split[lambda meta: (triton.cdiv(B, meta["BB"]), K // KB)](
        hi, lo, out, hi.shape[0], B, row0, k0, k1,
        K=K, KB=KB, SCHEME=scheme_id, BITS=bits, ROUNDS=rounds, COMPENSATED=int(comp),
    )
    res = out[:, :k_orig].to(torch.float64) * col_scale[None, :]
    return res[:, 0] if squeeze else res


def weights(
    n: int,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
    backend: Literal["auto", "triton", "cpu"] = "auto",
):
    """Materialize B x n weights via Triton (CUDA) or C11/OpenMP (CPU)."""
    use_triton = backend == "triton" or (
        backend == "auto" and _HAS_TRITON and torch.cuda.is_available()
    )
    if not use_triton:
        return weights_cpu(n, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0)
    k0, k1 = _seed_to_key(seed)
    W = torch.zeros((B, n), device="cuda", dtype=torch.float16)
    _write_weights[(triton.cdiv(B, 64), triton.cdiv(n, 64))](
        W, n, B, row0, k0, k1, SCHEME=_SCHEME_ID[scheme], BITS=bits, ROUNDS=rounds, BB=64, BN=64
    )
    return W
