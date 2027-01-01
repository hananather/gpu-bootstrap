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
    GBGemmOpts,
    check_status,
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


def _split_seed(seed: int) -> tuple[int, int]:
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


def _validate_common(scheme: str, bits: int, rounds: int, row0: int, B: int) -> None:
    if scheme not in _SCHEME_ID:
        raise ValueError(f"unknown weight scheme: {scheme!r} (expected 'poisson' or 'rademacher')")
    if scheme == "poisson" and bits not in (16, 32):
        raise ValueError(f"bits must be 16 or 32 for Poisson weights, got {bits!r}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    if row0 < 0:
        raise ValueError(f"row0 must be >= 0, got {row0}")
    if B <= 0:
        raise ValueError(f"B must be >= 1, got {B}")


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
    _validate_common(scheme, bits, rounds, row0, B)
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
        block_n=64,
        threads=int(threads),
        simulate_fp16_split=0,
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
    accumulate: Literal["fp32", "compensated", "fp64"] = "fp64",
    block_n: int = 64,
    simulate_fp16_split: bool = False,
    threads: int = 0,
) -> np.ndarray:
    """Compute matrix-free T = W Phi via C11/OpenMP (never allocates B x n W)."""
    _validate_common(scheme, bits, rounds, row0, B)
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

    opts = GBGemmOpts(
        scheme=_SCHEME_ID[scheme],
        accum=_ACCUM_ID[accumulate],
        bits=int(bits),
        rounds=int(rounds),
        row0=int(row0),
        block_n=int(block_n),
        threads=int(threads),
        simulate_fp16_split=int(bool(simulate_fp16_split)),
    )
    out = np.empty((B, k), dtype=np.float64)
    rc = load_lib().gb_implicit_gemm_cpu(
        P.ctypes.data, int(n), int(k), int(B),
        int(seed) & 0xFFFFFFFFFFFFFFFF, ctypes.byref(opts), out.ctypes.data,
    )
    check_status(rc, "gb_implicit_gemm_cpu")
    return out[:, 0] if squeeze else out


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
    def _weight_tile(
        k0, k1, rows, n0, n,
        BB: tl.constexpr, BN: tl.constexpr,
        SCHEME: tl.constexpr, BITS: tl.constexpr, ROUNDS: tl.constexpr,
    ):
        cols = n0 + tl.arange(0, BN)
        if SCHEME == 1:
            tl.static_assert(BN == 64 or BN == 128, "Rademacher weight tiles require BN in {64, 128}")
            q_val = tl.full((BB,), n0 // 128, dtype=tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q_val, rows, k0, k1, ROUNDS)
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
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None], k0, k1, ROUNDS)
            w = tl.reshape(
                tl.join(tl.join(_poisson31(r0), _poisson31(r2)),
                        tl.join(_poisson31(r1), _poisson31(r3))),
                (BB, BN),
            ).to(tl.float16)
        else:
            q = (n0 // 8 + tl.arange(0, BN // 8)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None], k0, k1, ROUNDS)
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
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = (row0.to(tl.uint32) + local_rows.to(tl.uint32))
        kk = tl.program_id(1).to(tl.int64) * KB + tl.arange(0, KB).to(tl.int64)
        acc = tl.zeros((BB, KB), dtype=tl.float32)
        comp = tl.zeros((BB, KB), dtype=tl.float32)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN).to(tl.int64)
            w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
            mask = cols[:, None] < n
            offs = cols[:, None] * K + kk[None, :]
            ph = tl.load(hi + offs, mask=mask, other=0.0)
            pl = tl.load(lo + offs, mask=mask, other=0.0)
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
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = (row0.to(tl.uint32) + local_rows.to(tl.uint32))
        kk = tl.program_id(1).to(tl.int64) * KB + tl.arange(0, KB).to(tl.int64)
        acc = tl.zeros((BB, KB), dtype=tl.float64)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN).to(tl.int64)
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
        local_rows = tl.program_id(0).to(tl.int64) * BB + tl.arange(0, BB).to(tl.int64)
        rows = (row0.to(tl.uint32) + local_rows.to(tl.uint32))
        n0 = tl.program_id(1) * BN
        w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
        cols = n0 + tl.arange(0, BN).to(tl.int64)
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
    accumulate: Literal["auto", "fp32", "compensated", "fp64"] = "auto",
    threads: int = 0,
    backend: Literal["auto", "triton", "cpu"] = "auto",
) -> Any:
    """Compute matrix-free T = W Phi via Triton (CUDA) or C11/OpenMP (CPU).

    ``accumulate="auto"`` selects exact ``"fp64"`` on CPU and Neumaier ``"compensated"``
    on Triton/CUDA.
    """
    if backend not in ("auto", "triton", "cpu"):
        raise ValueError(f"unknown backend: {backend!r} (expected 'auto', 'triton', or 'cpu')")
    if accumulate != "auto" and accumulate not in _ACCUM_ID:
        raise ValueError(f"unknown accumulate mode: {accumulate!r}")
    _validate_common(scheme, bits, rounds, row0, B)

    is_cuda_tensor = _HAS_TORCH and isinstance(Phi, torch.Tensor) and Phi.is_cuda
    use_triton = (backend == "triton") or (backend == "auto" and _HAS_TRITON and is_cuda_tensor)

    if not use_triton:
        eff_accum = "fp64" if accumulate == "auto" else accumulate
        arr = Phi.detach().cpu().numpy() if (_HAS_TORCH and isinstance(Phi, torch.Tensor)) else Phi
        return bootstrap_sums_cpu(
            arr, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0,
            accumulate=eff_accum, threads=threads,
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
    K = max(16, triton.next_power_of_2(k_orig))

    if eff_accum == "fp64":
        P_pad = torch.zeros((n_rows, K), device=tensor.device, dtype=torch.float64)
        P_pad[:, :k_orig] = P64
        KB = min(K, 64)
        out = torch.empty((B, K), device=tensor.device, dtype=torch.float64)
        _product_fp64[(triton.cdiv(B, 64), K // KB)](
            P_pad, out, n_rows, B, int(row0), k0, k1,
            K=K, KB=KB, SCHEME=scheme_id, BITS=bits, ROUNDS=rounds, BB=64, BN=64,
        )
        res = out[:, :k_orig]
        return res[:, 0] if squeeze else res

    col_scale = P64.abs().amax(dim=0)
    col_scale = torch.where(col_scale > 0.0, col_scale, torch.ones_like(col_scale))
    P_norm = torch.zeros((n_rows, K), device=tensor.device, dtype=torch.float64)
    P_norm[:, :k_orig] = P64 / col_scale[None, :]
    hi = P_norm.half()
    lo = (P_norm - hi.to(torch.float64)).half()
    KB = min(K, 256)
    comp = eff_accum == "compensated"
    out = torch.empty((B, K), device=tensor.device, dtype=torch.float64 if comp else torch.float32)
    _product_fp16_split[lambda meta: (triton.cdiv(B, meta["BB"]), K // KB)](
        hi, lo, out, n_rows, B, int(row0), k0, k1,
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
    threads: int = 0,
    backend: Literal["auto", "triton", "cpu"] = "auto",
) -> Any:
    """Materialize B x n weights via Triton (CUDA) or C11/OpenMP (CPU)."""
    if backend not in ("auto", "triton", "cpu"):
        raise ValueError(f"unknown backend: {backend!r} (expected 'auto', 'triton', or 'cpu')")
    _validate_common(scheme, bits, rounds, row0, B)
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")

    use_triton = (backend == "triton") or (
        backend == "auto" and _HAS_TRITON and torch.cuda.is_available()
    )
    if not use_triton:
        return weights_cpu(
            n, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0, threads=threads
        )
    if not (_HAS_TRITON and torch.cuda.is_available()):
        raise RuntimeError("Triton backend requires torch with CUDA and triton installed.")

    k0, k1 = _split_seed(seed)
    W = torch.empty((B, n), device="cuda", dtype=torch.float16)
    _write_weights[(triton.cdiv(B, 64), triton.cdiv(n, 64))](
        W, n, B, int(row0), k0, k1, SCHEME=_SCHEME_ID[scheme], BITS=bits, ROUNDS=rounds, BB=64, BN=64
    )
    return W
