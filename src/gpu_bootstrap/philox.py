"""Counter-based Philox4x32-r PRNG and Lemire's exact bounded-integer rejection.

Every random draw is a pure function of its counter coordinates and key, so any split of
draws across CPU threads, GPU warps, or Triton tiles produces bit-identical random words.

References
----------
Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011).
    Parallel random numbers: as easy as 1, 2, 3. *Proceedings of SC11*, 1–12.
Lemire, D. (2019).
    Fast random integer generation in an interval. *ACM TOMACS*, 29(1), 3.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from . import seeds

__all__ = ["philox4x32", "stream_key", "seed_to_key", "draw_indices"]

# Philox4x32 multipliers and Weyl key increments (Salmon et al., 2011).
M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
W0, W1 = np.uint64(0x9E3779B9), np.uint64(0xBB67AE85)
MASK = np.uint64(0xFFFFFFFF)


def philox4x32(
    counter: tuple[ArrayLike, ...],
    key: tuple[int, int],
    rounds: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Philox4x32-r: four uint32 words from counter ``(c0, c1, c2, c3)`` and key ``(k0, k1)``.

    Uses exact 64-bit integer arithmetic in NumPy so the high and low 32-bit halves match
    the Random123 specification and the CUDA/Metal/Triton kernels bit for bit.
    """

    c0, c1, c2, c3 = (np.asarray(c, dtype=np.uint64) & MASK for c in counter)
    k0, k1 = np.uint64(int(key[0])) & MASK, np.uint64(int(key[1])) & MASK
    for _ in range(rounds):
        p0, p1 = M0 * c0, M1 * c2
        c0, c1, c2, c3 = (
            (p1 >> np.uint64(32)) ^ c1 ^ k0,
            p1 & MASK,
            (p0 >> np.uint64(32)) ^ c3 ^ k1,
            p0 & MASK,
        )
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return (
        c0.astype(np.uint32),
        c1.astype(np.uint32),
        c2.astype(np.uint32),
        c3.astype(np.uint32),
    )


def seed_to_key(seed: int) -> tuple[int, int]:
    """Split a 64-bit integer seed into Philox key words ``(k0, k1)``."""

    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    return (s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF)


def stream_key(*path: int, scheme: str = "rao_wu_philox") -> tuple[int, int]:
    """Derive two deterministic uint32 Philox key words from a named stream path."""

    name = seeds.name_key(scheme)
    words = seeds.stream(seeds.DEFAULT_MASTER_SEED, name, *path).integers(
        0, 2**32, size=2, dtype=np.uint64
    )
    return int(words[0]), int(words[1])


def draw_indices(
    n_h: int,
    B: int,
    h: int,
    key: tuple[int, int],
    start: int = 0,
    draws: int | None = None,
) -> np.ndarray:
    """Draw ``B x draws`` uniform indices in ``{0, ..., n_h - 1}`` using Lemire's rejection.

    Draw ``j`` of replicate ``start + b`` in stratum ``h`` uses counter
    ``(j // 4, start + b, h, r)`` with ``r = 0`` first; rejected words increment ``r``.
    """

    draws = n_h - 1 if draws is None else draws
    n = np.uint64(n_h)
    q = np.arange((draws + 3) // 4, dtype=np.uint64)
    b = np.arange(start, start + B, dtype=np.uint64)[:, None]
    words = np.stack(philox4x32((q, b, h, 0), key), axis=-1).reshape(B, -1)[:, :draws]
    product = words.astype(np.uint64) * n
    threshold = np.uint64((2**32 - n_h) % n_h)
    retry = (product & MASK) < threshold
    r = 0
    while retry.any():
        r += 1
        rows, cols = np.nonzero(retry)
        blocks = np.stack(philox4x32((cols // 4, start + rows, h, r), key))
        product[rows, cols] = blocks[cols % 4, np.arange(cols.size)].astype(np.uint64) * n
        retry[rows, cols] = (product[rows, cols] & MASK) < threshold
    return (product >> np.uint64(32)).astype(np.uint32)
