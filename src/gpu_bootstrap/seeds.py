"""Deterministic named random streams addressed by integer paths.

A stream is ``PCG64(SeedSequence(master_seed, spawn_key=path))``, where ``path`` is a tuple
of non-negative integers. Independent callers produce identical streams regardless of call
order.
"""

from __future__ import annotations

import zlib

import numpy as np

__all__ = ["DEFAULT_MASTER_SEED", "stream", "name_key"]

DEFAULT_MASTER_SEED = 20260907


def stream(master_seed: int, *path: int) -> np.random.Generator:
    """Return a fresh PCG64 generator for ``path`` under ``master_seed``."""

    sequence = np.random.SeedSequence(int(master_seed), spawn_key=tuple(int(v) for v in path))
    return np.random.Generator(np.random.PCG64(sequence))


def name_key(name: str) -> int:
    """Deterministic CRC-32 integer key for ``name`` (unlike Python's salted ``hash``)."""

    return int(zlib.crc32(name.encode()))
