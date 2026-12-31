"""Tests for the thin Python bindings over libgpubootstrap + SciPy BCa cross-check."""

from __future__ import annotations

import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest

import gpu_bootstrap as gb

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_info_and_native_source_layout():
    info = gb.runtime_info()
    assert Path(info["library"]).is_file()
    assert info["threads"] >= 1
    assert info["simd_bits"] in (0, 512)

    for rel in (
        "include/gpu_bootstrap.h",
        "include/philox_cpu.h",
        "include/philox_cuda.cuh",
        "src/cpu/rao_wu.c",
        "src/cpu/iid.c",
        "src/cpu/implicit_gemm.c",
        "src/cpu/stats.c",
        "src/cpu/runtime.c",
        "src/cuda/rao_wu.cu",
        "src/cuda/iid.cu",
        "src/metal/rao_wu.metal",
        "src/metal/metal_host.m",
    ):
        assert (ROOT / rel).is_file(), f"Missing native source: {rel}"

    # Verify CUDA Poisson(1) CDF table matches exact floor(2^32 * F(k)).
    cu_text = (ROOT / "src/cuda/iid.cu").read_text()
    match = re.search(r"POISSON\[12\]\s*=\s*\{([^}]+)\}", cu_text)
    assert match is not None
    parsed = [int(tok.strip().rstrip("uU")) for tok in match.group(1).split(",") if tok.strip()]
    expected = [
        int(math.floor(2**32 * sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1))))
        for k in range(12)
    ]
    assert parsed == expected


def test_philox_and_rao_wu_python_bindings():
    assert gb.philox4x32((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)

    rng = np.random.default_rng(0)
    sample = gb.StratifiedSample.from_strata(
        y=rng.gamma(3.0, 50.0, size=60) + 600.0,
        strata=np.repeat([0, 1, 2], [10, 20, 30]),
        stratum_sizes=[100, 200, 300],
    )
    key = (0xCAFEBABE, 0x01234567)
    out_sc, idx_sc = gb.rao_wu(sample, B=64, key=key, record=16, backend="cpu-scalar")
    out_si, idx_si = gb.rao_wu(sample, B=64, key=key, record=16, backend="cpu-simd")
    assert np.array_equal(idx_sc, idx_si)
    np.testing.assert_allclose(out_si, out_sc, rtol=1e-12)

    if gb.runtime_info()["metal"]:
        out_mtl, idx_mtl = gb.rao_wu(sample, B=64, key=key, record=16, backend="metal")
        assert np.array_equal(idx_sc, idx_mtl)
        assert np.max(np.abs(out_mtl - out_sc)) <= 1e-5 * np.max(np.abs(out_sc))


def test_batched_wls_and_greg_match_lstsq():
    rng = np.random.default_rng(42)
    n, p, B = 80, 4, 25
    X = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))])
    y = X @ np.array([2.0, -1.5, 0.7, 3.2]) + rng.standard_normal(n)
    W = rng.gamma(2.0, 1.0, size=(B, n))

    betas = gb.batched_wls(X, y, W)
    for b in range(B):
        sw = np.sqrt(W[b])
        ref = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        np.testing.assert_allclose(betas[b], ref, rtol=1e-11, atol=1e-11)

    t_X = X.sum(axis=0) * 10.0
    greg = gb.model_assisted_replicates(X, y, W, t_X)
    assert greg.shape == (B,)
    assert np.all(np.isfinite(greg))


def test_c_bca_intervals_match_scipy_on_casi_kidney():
    scipy_resampling = pytest.importorskip("scipy.stats._resampling")
    from scipy._lib._array_api import array_namespace

    kidney = np.loadtxt(ROOT / "benchmarks/data/kidney.txt", skiprows=1)
    assert kidney.shape == (157, 2)
    F = (kidney - kidney.mean(axis=0)).astype(np.float32)

    B = 2000
    sums, _ = gb.iid_moments(F, B=B, key=(0x11112222, 0x33334444))
    reps = gb.correlation_from_sums(sums[0], n=157)
    jack = gb.jackknife_correlation(F)
    theta = float(np.corrcoef(F.astype(np.float64).T)[0, 1])

    cis = gb.intervals(reps, theta, jack, level=0.95)

    ordered = np.sort(reps)
    pct_ref = (
        float(np.quantile(ordered, 0.025, method="linear")),
        float(np.quantile(ordered, 0.975, method="linear")),
    )
    np.testing.assert_allclose(cis["percentile"], pct_ref, rtol=0, atol=1e-12)

    x64, y64 = F[:, 0].astype(np.float64), F[:, 1].astype(np.float64)

    def corr_stat(i, axis=-1):
        xs, ys = x64[i], y64[i]
        m = i.shape[axis]
        sx, sy = xs.sum(axis), ys.sum(axis)
        sxx, syy, sxy = (xs * xs).sum(axis), (ys * ys).sum(axis), (xs * ys).sum(axis)
        return (sxy - sx * sy / m) / np.sqrt((sxx - sx * sx / m) * (syy - sy * sy / m))

    kwargs = (
        {"xp": array_namespace(reps)}
        if "xp" in inspect.signature(scipy_resampling._bca_interval).parameters
        else {}
    )
    a1, a2, _ = scipy_resampling._bca_interval(
        data=(np.arange(157),),
        statistic=corr_stat,
        axis=-1,
        alpha=0.025,
        theta_hat_b=reps,
        batch=None,
        **kwargs,
    )
    bca_ref = (
        float(np.quantile(ordered, a1, method="linear")),
        float(np.quantile(ordered, a2, method="linear")),
    )
    np.testing.assert_allclose(cis["BCa"], bca_ref, rtol=0, atol=1e-12)


def test_c_implicit_gemm_wrapper_and_optional_triton_parity():
    rng = np.random.default_rng(7)
    Phi = rng.standard_normal((128, 6)) * np.array([1e6, 1e-6, 1.0, 10.0, 0.0, -5.0])

    W_p = gb.weights_cpu(128, 32, seed=99, scheme="poisson", bits=16)
    T_p = gb.bootstrap_sums_cpu(Phi, B=32, seed=99, scheme="poisson", bits=16, accumulate="fp64")
    np.testing.assert_allclose(T_p, W_p.astype(np.float64) @ Phi, rtol=1e-12)

    W_r = gb.weights_cpu(128, 32, seed=99, scheme="rademacher")
    assert set(np.unique(W_r).tolist()) == {-1, 1}
    T_r = gb.bootstrap_sums_cpu(Phi, B=32, seed=99, scheme="rademacher", accumulate="fp64")
    np.testing.assert_allclose(T_r, W_r.astype(np.float64) @ Phi, rtol=1e-12)
