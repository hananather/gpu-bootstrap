"""Tests for the generic matrix-free T = W Phi bootstrap (generated.py).

Specifically verifies the three numerical/systems audit fixes plus the Rademacher wild
weight scheme and statistical laws:
1. Dynamic per-column scaling before fp16 hi/lo split (no overflow at 1e12, no underflow at 1e-12).
2. 2D uint32 Philox counter ``(q, b)`` with arbitrary ``row0`` chunking and large row indices > 2^31.
3. Neumaier compensated float32 accumulation reduces large-n drift vs naive float32.
4. Poisson(1) (16-bit and 32-bit) and Rademacher (+/-1, 1-bit) moments, distributions, and
   bootstrap standard errors match theory.
5. When CUDA + Triton are present, Triton tiles and products match the NumPy CPU twin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gpu_bootstrap import generated as gen
from gpu_bootstrap import iid


def _has_triton_cuda() -> bool:
    try:
        import torch
        import triton  # noqa: F401

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def test_dynamic_fp16_column_scaling_handles_extreme_magnitudes():
    """Original unscaled fp16 split overflowed above 65,504 and underflowed below 6e-5."""

    rng = np.random.default_rng(42)
    n = 256
    base = rng.standard_normal((n, 4))
    scales = np.array([1e12, 1e-12, 1e5, 0.0])
    Phi = base * scales[None, :]

    hi, lo, col_scale = gen.split_scaled_numpy(Phi)
    assert np.all(np.isfinite(hi)) and np.all(np.isfinite(lo))
    reconstructed = (hi.astype(np.float64) + lo.astype(np.float64)) * col_scale[None, :]

    # Non-zero columns retain ~22 bits of precision (~1e-6 relative error) across 24 orders of magnitude
    for col in (0, 1, 2):
        rel = np.max(np.abs(reconstructed[:, col] - Phi[:, col])) / np.max(np.abs(Phi[:, col]))
        assert rel < 1e-5
    assert np.all(reconstructed[:, 3] == 0.0)

    # End-to-end simulated fp16-split bootstrap matches float64 reference tightly
    T_ref = gen.bootstrap_sums_cpu(Phi, B=64, seed=7, accumulate="fp64")
    T_sim = gen.bootstrap_sums_cpu(
        Phi, B=64, seed=7, accumulate="compensated", simulate_fp16_split=True
    )
    assert np.all(np.isfinite(T_sim))
    for col in (0, 1, 2):
        rel = np.max(np.abs(T_sim[:, col] - T_ref[:, col])) / np.max(np.abs(T_ref[:, col]))
        assert rel < 1e-5
    assert np.all(T_sim[:, 3] == 0.0)


def test_2d_philox_counter_chunking_and_no_32bit_wraparound():
    """Chunking by row0 gives identical weights, and large row0 > 2^31 stays distinct (no wrap)."""

    n, B, seed = 200, 32, 123456789
    for scheme, bits in (("poisson", 16), ("poisson", 32), ("rademacher", 16)):
        W_full = gen.weights_cpu(n, B, seed, scheme=scheme, bits=bits)
        W_top = gen.weights_cpu(n, 13, seed, scheme=scheme, bits=bits, row0=0)
        W_bot = gen.weights_cpu(n, B - 13, seed, scheme=scheme, bits=bits, row0=13)
        np.testing.assert_array_equal(W_full, np.vstack([W_top, W_bot]))

        # Large replicate offset past 2^31 (where 32-bit linear b * ceil(n/8) + q wrapped)
        W_high = gen.weights_cpu(n, 8, seed, scheme=scheme, bits=bits, row0=2**31 + 17)
        assert not np.array_equal(W_high, W_full[:8])


def test_neumaier_compensated_accumulation_beats_naive_fp32_on_large_offset():
    """Compensated float32 accumulation eliminates tile-level drift on exact fp32 inputs."""

    n = 32_768
    # Exact in float32 (zero input quantization error), large leading tile + many small tiles
    y = np.ones(n, dtype=np.float32)
    y[:64] = np.float32(1.0e6)
    Phi = y[:, None]

    T_f64 = gen.bootstrap_sums_cpu(Phi, B=16, seed=11, accumulate="fp64")
    T_naive = gen.bootstrap_sums_cpu(Phi, B=16, seed=11, accumulate="fp32", block_n=64)
    T_comp = gen.bootstrap_sums_cpu(Phi, B=16, seed=11, accumulate="compensated", block_n=64)

    err_naive = float(np.max(np.abs(T_naive - T_f64)))
    err_comp = float(np.max(np.abs(T_comp - T_f64)))
    assert err_naive > 50.0  # naive fp32 drops low bits on every small tile
    assert err_comp < 1e-6  # Neumaier recovers the exact float64 sum


def test_poisson_weight_distribution_matches_exact_pmf():
    """Both 16-bit and 32-bit Poisson(1) weights match mean=1, var=1, and PMF."""

    n, B = 512, 1000  # 512,000 independent draws
    for bits in (16, 32):
        W = gen.weights_cpu(n, B, seed=2026, scheme="poisson", bits=bits)
        assert abs(W.mean() - 1.0) < 0.01
        assert abs(W.var() - 1.0) < 0.02
        counts = np.bincount(W.ravel(), minlength=8) / W.size
        for k in range(5):
            pmf = math.exp(-1.0) / math.factorial(k)
            assert abs(counts[k] - pmf) < 0.004


def test_rademacher_wild_weights_distribution_and_variance():
    """1-bit Rademacher weights are +/-1 with mean 0, variance 1, matching wild bootstrap SE."""

    n, B = 512, 2000
    W = gen.weights_cpu(n, B, seed=2026, scheme="rademacher")
    assert set(np.unique(W).tolist()) == {-1, 1}
    assert abs(W.mean()) < 0.005
    assert abs(W.var() - 1.0) < 0.005

    # Wild bootstrap variance of sum_i w_i e_i equals sum_i e_i^2 exactly in expectation
    rng = np.random.default_rng(7)
    e = rng.standard_normal(n)
    T = gen.bootstrap_sums_cpu(e[:, None], B=B, seed=2026, scheme="rademacher")[:, 0]
    exact_var = float(np.sum(e**2))
    assert T.var(ddof=1) == pytest.approx(exact_var, rel=0.06)


def test_generic_poisson_bootstrap_matches_kidney_correlation_se():
    """T = W Phi reproduces the CASI kidney correlation bootstrap SE."""

    pairs = iid.centre(iid.kidney()).astype(np.float64)
    x, y = pairs[:, 0], pairs[:, 1]
    Phi = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
    T = gen.bootstrap_sums(Phi, B=4000, seed=42, scheme="poisson", bits=16, backend="cpu")
    m = T[:, 0]
    sx, sy, sxx, syy, sxy = T[:, 1], T[:, 2], T[:, 3], T[:, 4], T[:, 5]
    r_star = (sxy - sx * sy / m) / np.sqrt((sxx - sx**2 / m) * (syy - sy**2 / m))
    se = float(r_star.std(ddof=1))
    # CASI p. 157 kidney correlation bootstrap SE is ~0.060
    assert 0.055 < se < 0.066


@pytest.mark.skipif(not _has_triton_cuda(), reason="CUDA + Triton required")
@pytest.mark.parametrize("scheme", ["poisson", "rademacher"])
def test_triton_matches_cpu_twin_bit_for_bit(scheme):
    """On a CUDA GPU, Triton weights and T = W Phi match the NumPy CPU twin."""

    import torch

    n, B, k, seed = 257, 130, 6, 987654321
    W_cpu = gen.weights_cpu(n, B, seed, scheme=scheme, bits=16)
    W_gpu = gen.weights(n, B, seed, scheme=scheme, bits=16, backend="triton").cpu().numpy()
    np.testing.assert_array_equal(W_gpu, W_cpu.astype(np.float16))

    rng = np.random.default_rng(0)
    Phi = rng.standard_normal((n, k)) * np.array([1e9, 1e-9, 1.0, 1e4, 1e-4, 50.0])
    T_cpu = gen.bootstrap_sums_cpu(Phi, B, seed, scheme=scheme, accumulate="fp64")
    T_gpu = gen.bootstrap_sums(
        torch.tensor(Phi, device="cuda", dtype=torch.float64),
        B,
        seed,
        scheme=scheme,
        accumulate="compensated",
        backend="triton",
    ).cpu().numpy()
    np.testing.assert_allclose(T_gpu, T_cpu, rtol=1e-4, atol=1e-12)
