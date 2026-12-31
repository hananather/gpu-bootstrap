"""Matrix-free weighted sums (implicit GEMM): T = W Phi with on-chip weight generation.

A bootstrap resample is a weight vector (Efron & Hastie, CASI Section 10.3). For any
smooth function g of weighted sums—including moments, ratios, weighted quantiles, WLS
normal equations, and one-step score/multiplier bootstraps—all B replicates reduce to
one matrix product

    T = W Phi    (B x n  times  n x k)   followed by   theta*_b = g(T_b),

where W is a B x n random weight matrix independent of the data and Phi is the n x k
matrix of unit features (e.g., [1, x, y, x^2, y^2, xy] for correlation, per-unit score
vectors for the one-step bootstrap, or indicator columns for weighted quantiles).

``bootstrap_sums`` computes T as an implicit GEMM without materializing W in device
HBM: each Triton program generates a (BB, BN) tile of W on chip from a 2D counter-based
Philox4x32 PRNG and multiplies it by a tile of Phi on the Tensor Cores.

Improvements over the initial prototype:
1. Per-column dynamic scaling before the float16 hi/lo split prevents overflow for
   |Phi_ij| > 65,504 and subnormal underflow for tiny magnitudes.
2. 2D uint32 Philox counter ``(c0 = q, c1 = b, c2 = 0, c3 = 0)`` eliminates 32-bit
   linear-index wrap-around for large B * n.
3. Optional Neumaier compensated float32 accumulation (``accumulate="compensated"``)
   and ``accumulate="fp64"`` prevent float32 summation drift at large n (e.g. n >= 10^7).
4. Supports both ``poisson`` (Poisson(1) weights, 16-bit or 32-bit CDF inversion) and
   ``rademacher`` (wild bootstrap +/-1 weights, 1 random bit per weight: 128 weights per
   Philox4x32 call) with a bit-identical NumPy CPU twin.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from .philox import philox4x32, seed_to_key

__all__ = [
    "CDF31",
    "CDF16",
    "split_scaled_numpy",
    "weights_cpu",
    "bootstrap_sums_cpu",
    "bootstrap_sums",
    "weights",
]

CDF31 = [
    round(sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) * 2**31)
    for k in range(9)
]
CDF16 = [
    round(sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) * 2**16)
    for k in range(7)
]


# ---------------------------------------------------------------------------
# Pure-NumPy bit-identical CPU reference (runs anywhere, no GPU required)
# ---------------------------------------------------------------------------


def _poisson31_np(r: np.ndarray) -> np.ndarray:
    """Poisson(1) from the top 31 bits of uint32 words by CDF inversion."""

    u = (r.astype(np.uint32) >> np.uint32(1)).astype(np.int32)
    w = np.zeros_like(u, dtype=np.int32)
    for thr in CDF31:
        w += (u >= thr).astype(np.int32)
    return w


def _poisson16_search_np(u: np.ndarray) -> np.ndarray:
    """Poisson(1) from 16-bit uniform u in [0, 65536) via 3-step binary search, capped at 7."""

    u32 = u.astype(np.int32)
    t1 = u32 >= CDF16[3]
    t2 = u32 >= np.where(t1, CDF16[5], CDF16[1])
    t3 = u32 >= np.where(
        t1,
        np.where(t2, CDF16[6], CDF16[4]),
        np.where(t2, CDF16[2], CDF16[0]),
    )
    return 4 * t1.astype(np.int32) + 2 * t2.astype(np.int32) + t3.astype(np.int32)


def split_scaled_numpy(Phi: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale each column of Phi to [-1, 1] and split into float16 (hi, lo) halves.

    Returns ``(hi, lo, col_scale)`` where ``col_scale`` has shape ``(k,)`` in float64 and
    ``(hi.astype(float64) + lo.astype(float64)) * col_scale`` approximates ``Phi`` to ~22
    mantissa bits without float16 overflow or underflow.
    """

    P = np.asarray(Phi, dtype=np.float64)
    if P.ndim == 1:
        P = P[:, None]
    col_scale = np.max(np.abs(P), axis=0)
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    P_norm = P / col_scale[None, :]
    hi = P_norm.astype(np.float16)
    lo = (P_norm - hi.astype(np.float64)).astype(np.float16)
    return hi, lo, col_scale


def weights_cpu(
    n: int,
    B: int,
    seed: int,
    *,
    scheme: Literal["poisson", "rademacher"] = "poisson",
    bits: Literal[16, 32] = 16,
    rounds: int = 10,
    row0: int = 0,
) -> np.ndarray:
    """Exact CPU twin of the on-chip weight tiles: returns ``(B, n)`` int8/int32 weights.

    Counter coordinates are 2D ``(c0 = q, c1 = row0 + b, c2 = 0, c3 = 0)``, matching the
    Triton kernel bit for bit for any ``row0``, ``B``, and ``n`` up to 2^32.
    """

    key = seed_to_key(seed)
    rows = np.arange(row0, row0 + B, dtype=np.uint64)[:, None]

    if scheme == "rademacher":
        n_blocks = (n + 127) // 128
        q = np.arange(n_blocks, dtype=np.uint64)[None, :]
        r0, r1, r2, r3 = philox4x32((q, rows, 0, 0), key, rounds=rounds)
        words = np.stack([r0, r1, r2, r3], axis=-1)  # (B, n_blocks, 4)
        bit_shifts = np.arange(32, dtype=np.uint32)[None, None, None, :]
        bits_arr = ((words[..., None] >> bit_shifts) & np.uint32(1)).reshape(B, n_blocks * 128)
        return (2 * bits_arr[:, :n].astype(np.int8) - np.int8(1))

    if scheme != "poisson":
        raise ValueError(f"unknown weight scheme: {scheme!r}")

    if bits == 32:
        n_blocks = (n + 3) // 4
        q = np.arange(n_blocks, dtype=np.uint64)[None, :]
        r0, r1, r2, r3 = philox4x32((q, rows, 0, 0), key, rounds=rounds)
        w = np.stack(
            [_poisson31_np(r0), _poisson31_np(r1), _poisson31_np(r2), _poisson31_np(r3)],
            axis=-1,
        ).reshape(B, n_blocks * 4)
        return w[:, :n].astype(np.int32)

    if bits == 16:
        n_blocks = (n + 7) // 8
        q = np.arange(n_blocks, dtype=np.uint64)[None, :]
        r0, r1, r2, r3 = philox4x32((q, rows, 0, 0), key, rounds=rounds)
        parts = []
        for r in (r0, r1, r2, r3):
            parts.append(_poisson16_search_np(r & np.uint32(0xFFFF)))
            parts.append(_poisson16_search_np((r >> np.uint32(16)) & np.uint32(0xFFFF)))
        w = np.stack(parts, axis=-1).reshape(B, n_blocks * 8)
        return w[:, :n].astype(np.int32)

    raise ValueError(f"bits must be 16 or 32, got {bits!r}")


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
) -> np.ndarray:
    """Reference CPU implementation of ``T = W Phi`` matching the Triton generator bit for bit.

    When ``accumulate="fp64"`` (default on CPU), computes exact float64 sums. Setting
    ``accumulate="compensated"`` or ``"fp32"`` with ``simulate_fp16_split=True`` mirrors
    the exact numerical behavior of the GPU Tensor Core tiled accumulator.
    """

    P = np.asarray(Phi, dtype=np.float64)
    squeeze = P.ndim == 1
    if squeeze:
        P = P[:, None]
    n, k = P.shape
    W = weights_cpu(n, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0)

    if accumulate == "fp64" and not simulate_fp16_split:
        out = W.astype(np.float64) @ P
        return out[:, 0] if squeeze else out

    if simulate_fp16_split:
        hi, lo, col_scale = split_scaled_numpy(P)
        hi_f = hi.astype(np.float32)
        lo_f = lo.astype(np.float32)
    else:
        col_scale = np.ones(k, dtype=np.float64)
        hi_f = P.astype(np.float32)
        lo_f = None

    Wf = W.astype(np.float32)
    acc = np.zeros((B, k), dtype=np.float32)
    comp = np.zeros((B, k), dtype=np.float32)

    for n0 in range(0, n, block_n):
        n1 = min(n0 + block_n, n)
        wt = Wf[:, n0:n1]
        delta = wt @ hi_f[n0:n1]
        if lo_f is not None:
            delta = delta + (wt @ lo_f[n0:n1])
        if accumulate == "compensated":
            t = acc + delta
            cond = np.abs(acc) >= np.abs(delta)
            comp = comp + np.where(cond, (acc - t) + delta, (delta - t) + acc)
            acc = t
        else:
            acc = acc + delta

    out_norm = (
        acc.astype(np.float64) + comp.astype(np.float64)
        if accumulate == "compensated"
        else acc.astype(np.float64)
    )
    out = out_norm * col_scale[None, :]
    return out[:, 0] if squeeze else out


# ---------------------------------------------------------------------------
# Triton fused GPU kernel (available when torch + triton are installed)
# ---------------------------------------------------------------------------

try:
    import torch
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU/macOS environments without Triton
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:  # pragma: no cover - exercised on CUDA GPUs
    A0, A1, A2, A3, A4, A5, A6, A7, A8 = (tl.constexpr(c) for c in CDF31)
    H0, H1, H2, H3, H4, H5, H6 = (tl.constexpr(c) for c in CDF16)
    _M0: tl.constexpr = 0xD2511F53
    _M1: tl.constexpr = 0xCD9E8D57
    _W0: tl.constexpr = 0x9E3779B9
    _W1: tl.constexpr = 0xBB67AE85

    @triton.jit
    def _philox4x32(c0, c1, k0, k1, ROUNDS: tl.constexpr):
        """Philox4x32-r with 2D uint32 counter (c0, c1, 0, 0) and key (k0, k1)."""

        x0 = c0.to(tl.uint32)
        x1 = c1.to(tl.uint32)
        x2 = tl.zeros_like(x0)
        x3 = tl.zeros_like(x0)
        key0 = k0.to(tl.uint32)
        key1 = k1.to(tl.uint32)
        for _ in tl.static_range(ROUNDS):
            hi0 = tl.umulhi(x0, _M0)
            lo0 = x0 * _M0
            hi1 = tl.umulhi(x2, _M1)
            lo1 = x2 * _M1
            x0, x1, x2, x3 = hi1 ^ x1 ^ key0, lo1, hi0 ^ x3 ^ key1, lo0
            key0 = key0 + _W0
            key1 = key1 + _W1
        return x0, x1, x2, x3

    @triton.jit
    def _poisson31(r):
        u = (r >> 1).to(tl.int32)
        w = (u >= A0).to(tl.int32) + (u >= A1).to(tl.int32) + (u >= A2).to(tl.int32)
        w += (u >= A3).to(tl.int32) + (u >= A4).to(tl.int32) + (u >= A5).to(tl.int32)
        return w + (u >= A6).to(tl.int32) + (u >= A7).to(tl.int32) + (u >= A8).to(tl.int32)

    @triton.jit
    def _poisson16_search(u):
        t1 = u >= H3
        t2 = u >= tl.where(t1, H5, H1)
        t3 = u >= tl.where(t1, tl.where(t2, H6, H4), tl.where(t2, H2, H0))
        return 4 * t1.to(tl.int32) + 2 * t2.to(tl.int32) + t3.to(tl.int32)

    @triton.jit
    def _half16(r, SHIFT: tl.constexpr):
        u = ((r >> SHIFT) & 0xFFFF).to(tl.int32)
        return _poisson16_search(u)

    @triton.jit
    def _weight_tile(
        k0,
        k1,
        rows,
        n0,
        n,
        BB: tl.constexpr,
        BN: tl.constexpr,
        SCHEME: tl.constexpr,
        BITS: tl.constexpr,
        ROUNDS: tl.constexpr,
    ):
        """Generate a (BB, BN) weight tile in float16 with 2D (q, row) Philox counters.

        SCHEME 0: Poisson(1) (BITS=16 or 32).
        SCHEME 1: Rademacher +/-1 (1 bit per weight, 128 weights per Philox4x32 call).
        """

        cols = n0 + tl.arange(0, BN)
        if SCHEME == 1:
            # 128 weights per Philox call (BN must be 64 or 128)
            q_val = tl.full((BB,), n0 // 128, dtype=tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q_val, rows.to(tl.uint32), k0, k1, ROUNDS)
            c_loc = tl.arange(0, BN)
            bit_idx = (c_loc & 31).to(tl.uint32)
            if BN == 128:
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
            else:
                half_sel = (n0 // 64) & 1
                w_idx = c_loc // 32
                lo_pair = tl.where(w_idx[None, :] == 0, r0[:, None], r1[:, None])
                hi_pair = tl.where(w_idx[None, :] == 0, r2[:, None], r3[:, None])
                word = tl.where(half_sel == 0, lo_pair, hi_pair)
            bits_val = ((word >> bit_idx[None, :]) & 1).to(tl.int32)
            w = (2 * bits_val - 1).to(tl.float16)
        elif BITS == 32:
            q = (n0 // 4 + tl.arange(0, BN // 4)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None].to(tl.uint32), k0, k1, ROUNDS)
            w = tl.join(
                tl.join(_poisson31(r0), _poisson31(r2)),
                tl.join(_poisson31(r1), _poisson31(r3)),
            )
            w = tl.reshape(w, (BB, BN)).to(tl.float16)
        else:
            q = (n0 // 8 + tl.arange(0, BN // 8)).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32(q[None, :], rows[:, None].to(tl.uint32), k0, k1, ROUNDS)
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

    _CONFIGS = [
        triton.Config({"BB": bb, "BN": bn}, num_warps=w, num_stages=s)
        for bb in (64, 128)
        for bn in (64, 128)
        for w in (4, 8)
        for s in (1, 2)
    ]

    @triton.autotune(
        configs=_CONFIGS,
        key=["n", "K", "KB", "SCHEME", "BITS", "MODE", "ROUNDS", "COMPENSATED"],
    )
    @triton.jit
    def _product_fp16_split(
        hi,
        lo,
        out,
        n,
        B,
        row0,
        k0,
        k1,
        K: tl.constexpr,
        KB: tl.constexpr,
        SCHEME: tl.constexpr,
        BITS: tl.constexpr,
        MODE: tl.constexpr,
        ROUNDS: tl.constexpr,
        COMPENSATED: tl.constexpr,
        BB: tl.constexpr,
        BN: tl.constexpr,
    ):
        """T = W Phi with scaled float16 hi/lo Tensor Core dots and optional Neumaier compensation."""

        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        kk = tl.program_id(1) * KB + tl.arange(0, KB)
        acc = tl.zeros((BB, KB), dtype=tl.float32)
        comp = tl.zeros((BB, KB), dtype=tl.float32)
        row_sum = tl.zeros((BB,), dtype=tl.float32)

        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN)
            if MODE == 1:
                w = tl.where(cols[None, :] < n, 1.0, 0.0).to(tl.float16) + tl.zeros(
                    (BB, BN), tl.float16
                )
            else:
                w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
            if MODE == 2:
                row_sum += tl.sum(w.to(tl.float32), axis=1)
            else:
                mask = cols[:, None] < n
                ph = tl.load(hi + cols[:, None] * K + kk[None, :], mask=mask, other=0.0)
                pl = tl.load(lo + cols[:, None] * K + kk[None, :], mask=mask, other=0.0)
                if COMPENSATED:
                    delta = tl.dot(w, ph) + tl.dot(w, pl)
                    t = acc + delta
                    comp += tl.where(
                        tl.abs(acc) >= tl.abs(delta),
                        (acc - t) + delta,
                        (delta - t) + acc,
                    )
                    acc = t
                else:
                    acc = tl.dot(w, ph, acc)
                    acc = tl.dot(w, pl, acc)

        if MODE == 2:
            final = acc + row_sum[:, None]
            tl.store(out + local_rows[:, None] * K + kk[None, :], final, mask=local_rows[:, None] < B)
        elif COMPENSATED:
            # Add acc and comp in float64 at store time so the recovered low bits are not rounded away
            final64 = acc.to(tl.float64) + comp.to(tl.float64)
            tl.store(out + local_rows[:, None] * K + kk[None, :], final64, mask=local_rows[:, None] < B)
        else:
            tl.store(out + local_rows[:, None] * K + kk[None, :], acc, mask=local_rows[:, None] < B)

    @triton.jit
    def _product_fp64(
        phi_ptr,
        out,
        n,
        B,
        row0,
        k0,
        k1,
        K: tl.constexpr,
        KB: tl.constexpr,
        SCHEME: tl.constexpr,
        BITS: tl.constexpr,
        ROUNDS: tl.constexpr,
        BB: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Exact IEEE-754 float64 T = W Phi accumulation on GPU (no fp16 split)."""

        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        kk = tl.program_id(1) * KB + tl.arange(0, KB)
        acc = tl.zeros((BB, KB), dtype=tl.float64)
        for n0 in range(0, n, BN):
            cols = n0 + tl.arange(0, BN)
            w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS).to(tl.float64)
            mask = cols[:, None] < n
            p = tl.load(phi_ptr + cols[:, None] * K + kk[None, :], mask=mask, other=0.0)
            acc = tl.dot(w, p, acc)
        tl.store(out + local_rows[:, None] * K + kk[None, :], acc, mask=local_rows[:, None] < B)

    @triton.jit
    def _write_weights(
        W,
        n,
        B,
        row0,
        k0,
        k1,
        SCHEME: tl.constexpr,
        BITS: tl.constexpr,
        ROUNDS: tl.constexpr,
        BB: tl.constexpr,
        BN: tl.constexpr,
    ):
        local_rows = tl.program_id(0) * BB + tl.arange(0, BB)
        rows = row0 + local_rows
        n0 = tl.program_id(1) * BN
        w = _weight_tile(k0, k1, rows, n0, n, BB, BN, SCHEME, BITS, ROUNDS)
        cols = n0 + tl.arange(0, BN)
        keep = (local_rows[:, None] < B) & (cols[None, :] < n)
        tl.store(W + local_rows[:, None] * n + cols[None, :], w, mask=keep)

    def _split_scaled_torch(Phi: Any):
        """Per-column dynamic scaling into [-1, 1] followed by float16 hi/lo split."""

        P64 = Phi.to(torch.float64)
        if P64.ndim == 1:
            P64 = P64[:, None]
        k_orig = P64.shape[1]
        K = max(16, triton.next_power_of_2(k_orig))
        col_scale = P64.abs().amax(dim=0)
        col_scale = torch.where(col_scale > 0.0, col_scale, torch.ones_like(col_scale))
        P_norm = torch.zeros((P64.shape[0], K), device=Phi.device, dtype=torch.float64)
        P_norm[:, :k_orig] = P64 / col_scale[None, :]
        hi = P_norm.half()
        lo = (P_norm - hi.to(torch.float64)).half()
        return hi, lo, col_scale, k_orig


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
    mode: int = 0,
    backend: Literal["auto", "triton", "cpu"] = "auto",
):
    """Compute ``T = W Phi`` for ``B`` replicates with on-chip generated weights.

    Automatically dispatches to the fused Triton kernel when ``Phi`` is a CUDA
    ``torch.Tensor`` (and Triton is installed), or to the bit-identical NumPy CPU
    reference otherwise.

    Parameters
    ----------
    Phi : array-like or torch.Tensor
        Feature matrix of shape ``(n, k)`` (or ``(n,)``).
    B : int
        Number of bootstrap replicates.
    seed : int
        64-bit integer seed split into Philox4x32 key ``(k0, k1)``.
    scheme : {"poisson", "rademacher"}, default "poisson"
        Weight distribution: ``"poisson"`` for Poisson(1) weights, or ``"rademacher"``
        for +/-1 wild bootstrap weights (1 bit per weight, 128 weights per Philox call).
    bits : {16, 32}, default 16
        Random bits per Poisson weight (ignored for ``scheme="rademacher"``).
    rounds : int, default 10
        Philox4x32 rounds (10 is the Salmon et al. standard; 7 is the fewest passing BigCrush).
    row0 : int, default 0
        Starting replicate index (for chunked or multi-GPU execution).
    accumulate : {"fp32", "compensated", "fp64"}, default "compensated"
        Accumulator precision: ``"compensated"`` uses Neumaier float32 summation across tiles
        to prevent large-n drift; ``"fp64"`` computes exact double-precision dots.
    mode : {0, 1, 2}, default 0
        Triton ablation mode: 0 = full product, 1 = Tensor Core dots only (weights = 1),
        2 = PRNG weight generator only.
    backend : {"auto", "triton", "cpu"}, default "auto"
        Execution backend.
    """

    use_triton = (
        backend == "triton"
        or (
            backend == "auto"
            and _HAS_TRITON
            and isinstance(Phi, torch.Tensor)
            and Phi.is_cuda
        )
    )
    if not use_triton:
        if backend == "triton":
            raise RuntimeError("Triton backend requires torch with CUDA and triton installed.")
        arr = Phi.detach().cpu().numpy() if (_HAS_TRITON and isinstance(Phi, torch.Tensor)) else Phi
        return bootstrap_sums_cpu(
            arr,
            B,
            seed,
            scheme=scheme,
            bits=bits,
            rounds=rounds,
            row0=row0,
            accumulate=accumulate,
        )

    k0, k1 = seed_to_key(seed)
    scheme_id = 1 if scheme == "rademacher" else 0
    squeeze = Phi.ndim == 1

    if accumulate == "fp64":
        P64 = Phi.to(torch.float64)
        if squeeze:
            P64 = P64[:, None]
        k_orig = P64.shape[1]
        K = max(16, triton.next_power_of_2(k_orig))
        P_pad = torch.zeros((P64.shape[0], K), device=Phi.device, dtype=torch.float64)
        P_pad[:, :k_orig] = P64
        KB = min(K, 64)
        out = torch.empty((B, K), device=Phi.device, dtype=torch.float64)
        grid = (triton.cdiv(B, 64), K // KB)
        _product_fp64[grid](
            P_pad, out, P64.shape[0], B, row0, k0, k1,
            K=K, KB=KB, SCHEME=scheme_id, BITS=bits, ROUNDS=rounds, BB=64, BN=64,
        )
        res = out[:, :k_orig]
        return res[:, 0] if squeeze else res

    hi, lo, col_scale, k_orig = _split_scaled_torch(Phi)
    K = hi.shape[1]
    KB = min(K, 256)
    compensated = accumulate == "compensated" and mode != 2
    out = torch.empty(
        (B, K), device=Phi.device, dtype=torch.float64 if compensated else torch.float32
    )
    grid = lambda meta: (triton.cdiv(B, meta["BB"]), K // KB)  # noqa: E731
    _product_fp16_split[grid](
        hi, lo, out, hi.shape[0], B, row0, k0, k1,
        K=K, KB=KB, SCHEME=scheme_id, BITS=bits, MODE=mode, ROUNDS=rounds,
        COMPENSATED=int(compensated),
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
    """Materialize rows ``row0 .. row0 + B - 1`` of W for verification and debugging."""

    use_triton = backend == "triton" or (
        backend == "auto" and _HAS_TRITON and torch.cuda.is_available()
    )
    if not use_triton:
        return weights_cpu(n, B, seed, scheme=scheme, bits=bits, rounds=rounds, row0=row0)

    k0, k1 = seed_to_key(seed)
    scheme_id = 1 if scheme == "rademacher" else 0
    W = torch.zeros((B, n), device="cuda", dtype=torch.float16)
    grid = (triton.cdiv(B, 64), triton.cdiv(n, 64))
    _write_weights[grid](
        W, n, B, row0, k0, k1,
        SCHEME=scheme_id, BITS=bits, ROUNDS=rounds, BB=64, BN=64,
    )
    return W
