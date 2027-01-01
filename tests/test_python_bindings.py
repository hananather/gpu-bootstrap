"""Tests for thin Python bindings, sharded streaming, SciPy BCa parity, and verification tools."""

from __future__ import annotations

import inspect
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gpu_bootstrap as gb
from gpu_bootstrap.triton_gemm import bootstrap_sums_cpu

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_info_and_native_source_layout():
    info = gb.runtime_info()
    assert Path(info["library"]).is_file()
    assert info["threads"] >= 1
    assert info["threading"] in ("openmp", "gcd", "pthreads", "serial")
    assert info["simd_bits"] in (0, 128, 256, 512)

    for rel in (
        "include/gpu_bootstrap.h",
        "include/philox_cpu.h",
        "include/philox_cuda.cuh",
        "src/cpu/parallel.h",
        "src/cpu/rao_wu.c",
        "src/cpu/iid.c",
        "src/cpu/implicit_gemm.c",
        "src/cpu/stats.c",
        "src/cpu/runtime.c",
        "src/cuda/rao_wu.cu",
        "src/cuda/iid.cu",
        "src/cuda/implicit_gemm.cu",
        "src/metal/rao_wu.metal",
        "src/metal/implicit_gemm.metal",
        "src/metal/metal_host.m",
        "benchmarks/native/bench_main.c",
        "benchmarks/native/bench_cuda.cu",
        "benchmarks/verify_suite.py",
        "tools/roofline_sim.py",
        "tools/sass_audit.py",
    ):
        assert (ROOT / rel).is_file(), f"Missing file: {rel}"

    # Verify CUDA 16-bit Poisson CDF table matches exact round(2^16 * F(k)).
    cu_text = (ROOT / "src/cuda/iid.cu").read_text()
    match = re.search(r"CDF16\[7\]\s*=\s*\{([^}]+)\}", cu_text)
    assert match is not None
    parsed = [int(tok.strip().rstrip("uU")) for tok in match.group(1).split(",") if tok.strip()]
    expected = [
        round(sum(math.exp(-1.0) / math.factorial(j) for j in range(k + 1)) * 2**16)
        for k in range(7)
    ]
    assert parsed == expected


def test_philox_draw_indices_and_rao_wu_bindings():
    assert gb.seed_to_key(0x0000000200000001) == (1, 2)
    assert gb.philox4x32((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    assert gb.philox4x32((0, 0, 0, 0), 0) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)

    draws = gb.draw_indices(10, B=16, seed=42, group=1, start=5, draws=9)
    assert draws.shape == (16, 9) and draws.dtype == np.uint32
    assert draws.max() < 10

    rng = np.random.default_rng(0)
    sample = gb.StratifiedSample.from_strata(
        y=rng.gamma(3.0, 50.0, size=60) + 600.0,
        strata=np.repeat([0, 1, 2], [10, 20, 30]),
        stratum_sizes=[100, 200, 300],
    )
    out_sc, idx_sc = gb.rao_wu(sample, B=64, seed=42, start=7, record=16, backend="cpu-scalar")
    out_si, idx_si = gb.rao_wu(sample, B=64, seed=42, start=7, record=16, backend="cpu-simd")
    assert np.array_equal(idx_sc, idx_si)
    np.testing.assert_allclose(out_si, out_sc, rtol=1e-12)

    if gb.runtime_info()["metal"]:
        out_mtl, idx_mtl = gb.rao_wu(sample, B=64, seed=42, start=7, record=16, backend="metal")
        assert np.array_equal(idx_sc, idx_mtl)
        assert np.max(np.abs(out_mtl - out_sc)) <= 1e-5 * np.max(np.abs(out_sc))


def test_batched_wls_and_greg_match_exact_lstsq():
    rng = np.random.default_rng(42)
    n, p, B = 80, 4, 25
    X = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))])
    y = np.dot(X, np.array([2.0, -1.5, 0.7, 3.2])) + rng.standard_normal(n)
    W = rng.gamma(2.0, 1.0, size=(B, n))

    betas = gb.batched_wls(X, y, W)
    t_X = X.sum(axis=0) * 10.0
    greg = gb.model_assisted_replicates(X, y, W, t_X)

    for b in range(B):
        sw = np.sqrt(W[b])
        ref_beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        np.testing.assert_allclose(betas[b], ref_beta, rtol=1e-11, atol=1e-11)
        ref_greg = float(np.dot(W[b], y) + np.dot(t_X - np.dot(W[b], X), ref_beta))
        assert abs(greg[b] - ref_greg) <= 1e-10 * abs(ref_greg)


def test_c_iid_moments_and_bca_match_scipy_on_casi_kidney():
    scipy_resampling = pytest.importorskip("scipy.stats._resampling")

    kidney = np.loadtxt(ROOT / "benchmarks/data/kidney.txt", skiprows=1)
    assert kidney.shape == (157, 2)
    F = (kidney - kidney.mean(axis=0)).astype(np.float32)

    sums_c1, _ = gb.iid_moments(F[:, :1], B=128, seed=99)
    assert sums_c1.shape == (1, 128, 1)

    B = 2000
    sums, _ = gb.iid_moments(F, B=B, seed=(0x11112222, 0x33334444))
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

    kwargs = {}
    if "xp" in inspect.signature(scipy_resampling._bca_interval).parameters:
        from scipy._lib._array_api import array_namespace

        kwargs["xp"] = array_namespace(reps)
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


def test_implicit_gemm_streaming_metal_and_validation():
    rng = np.random.default_rng(7)
    Phi = rng.standard_normal((384, 6)) * np.array([1e6, 1e-6, 1.0, 10.0, 0.0, -5.0])

    W_p = gb.weights(384, 32, seed=99, scheme="poisson", bits=16, row0=5, backend="cpu")
    T_p = gb.bootstrap_sums(Phi, B=32, seed=99, scheme="poisson", bits=16, row0=5, backend="cpu")
    np.testing.assert_allclose(T_p, np.dot(W_p.astype(np.float64), Phi), rtol=1e-12)

    # Sharded streaming matches unsharded execution to fp64 precision.
    T_stream = gb.bootstrap_sums_stream(
        [Phi[:128], Phi[128:256], Phi[256:]],
        B=32,
        seed=99,
        scheme="poisson",
        bits=16,
        row0=5,
        backend="cpu",
    )
    np.testing.assert_allclose(T_stream, T_p, rtol=1e-12)

    T_split = bootstrap_sums_cpu(
        Phi, B=32, seed=99, row0=5, accumulate="compensated", simulate_fp16_split=True
    )
    for col in (0, 1, 2, 3, 5):
        rel = np.max(np.abs(T_split[:, col] - T_p[:, col])) / np.max(np.abs(T_p[:, col]))
        assert rel < 1e-5
    assert np.all(T_split[:, 4] == 0.0)

    W_r = gb.weights(384, 32, seed=99, scheme="rademacher", backend="cpu")
    assert set(np.unique(W_r).tolist()) == {-1, 1}
    T_r = gb.bootstrap_sums(Phi, B=32, seed=99, scheme="rademacher", backend="cpu")
    np.testing.assert_allclose(T_r, np.dot(W_r.astype(np.float64), Phi), rtol=1e-12)

    if gb.runtime_info()["metal"]:
        Phi32 = rng.standard_normal((384, 8)).astype(np.float32)
        T_cpu = gb.bootstrap_sums(Phi32, B=48, seed=77, scheme="rademacher", backend="cpu")
        T_mtl = gb.bootstrap_sums(Phi32, B=48, seed=77, scheme="rademacher", backend="metal")
        T_mtl_s = gb.bootstrap_sums_stream(
            [Phi32[:128], Phi32[128:]], B=48, seed=77, scheme="rademacher", backend="metal"
        )
        assert np.max(np.abs(T_mtl - T_cpu)) <= 1e-5 * np.max(np.abs(T_cpu))
        assert np.max(np.abs(T_mtl_s - T_cpu)) <= 1e-5 * np.max(np.abs(T_cpu))

    with pytest.raises(ValueError):
        gb.bootstrap_sums(Phi, B=0, seed=1, backend="cpu")
    with pytest.raises(ValueError):
        gb.bootstrap_sums(Phi, B=4, seed=1, col0=64, backend="cpu")
    with pytest.raises(ValueError):
        gb.bootstrap_sums(Phi, B=4, seed=1, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gb.bootstrap_sums(Phi, B=4, seed=1, bits=8, backend="cpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gb.iid_moments(np.zeros((10, 3), dtype=np.float32), B=4, seed=1)
    with pytest.raises(ValueError):
        gb.iid_moments(np.zeros((0, 2), dtype=np.float32), B=4, seed=1)
    with pytest.raises(ValueError):
        gb.intervals([1.0, 2.0, 3.0], 2.0, [1.0])
    with pytest.raises(ValueError):
        gb.philox4x32((0, 0), 1)  # type: ignore[arg-type]
    if not gb.runtime_info()["cuda"]:
        with pytest.raises(RuntimeError):
            gb.bootstrap_sums(Phi, B=4, seed=1, backend="triton")


def test_roofline_simulator_and_sass_audit_offline():
    res = subprocess.run(
        [sys.executable, str(ROOT / "tools/roofline_sim.py"), "--validate"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "Median APE" in res.stdout

    res2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/sass_audit.py"),
            "--parse-saved",
            str(ROOT / "benchmarks/results/v4-sass-sm90.txt"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, res2.stderr
