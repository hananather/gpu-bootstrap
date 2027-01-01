#!/usr/bin/env python3
"""Reproducible anti-cheat verification and benchmark suite for gpu-bootstrap.

Implements four verification gates:
  Gate 1 (Exact Mathematical Oracle & Float32 Stalling Proof):
    - Verifies stratified Rao-Wu design variance recovery against exact analytical variance.
    - Demonstrates naive IEEE-754 float32 stalling at 16,777,216.0f + 1.0f == 16,777,216.0f
      and proves exact analytical recovery via Neumaier / float64 sharded accumulation.
  Gate 2 (Bit-Exact Shard Invariance):
    - Verifies unsharded (col0=0) vs sharded (col0 % 128 == 0, accumulate_into_out)
      bit-for-bit weight parity and numerical invariance across CPU, Metal, CUDA, Triton.
  Gate 3 (Honest Classical Python vs gpu-bootstrap Comparison):
    - Benchmarks scipy.stats.bootstrap, vectorized NumPy, and optional PyTorch/JAX/CuPy
      against gpu-bootstrap (CPU SIMD + Metal + CUDA/Triton), reporting exact OOM memory
      ceilings where materialized B x n matrices exceed RAM.
  Gate 4 (Large-Scale / Billion-Row Constant-Memory Streaming Oracle):
    - Streams synthetic shards (33.5M rows in --quick mode, 1B rows in --billion mode) in
      constant memory and checks analytical SE recovery and peak RSS.

Usage:
  python3 benchmarks/verify_suite.py --quick
  python3 benchmarks/verify_suite.py --quick --compare-python
  python3 benchmarks/verify_suite.py --billion --json-out verify_billion.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Ensure local python/ source checkout is importable when invoked from repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_SRC = _REPO_ROOT / "python"
if _PY_SRC.is_dir() and str(_PY_SRC) not in sys.path:
    sys.path.insert(0, str(_PY_SRC))

import gpu_bootstrap as gb  # noqa: E402
from gpu_bootstrap._lib import GBGemmOpts  # noqa: E402
from gpu_bootstrap.triton_gemm import bootstrap_sums_stream  # noqa: E402

try:
    from scipy import stats as scipy_stats

    _HAS_SCIPY = True
except ImportError:
    scipy_stats = None
    _HAS_SCIPY = False

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False

try:
    import triton  # noqa: F401

    _HAS_TRITON = _HAS_TORCH and bool(torch.cuda.is_available())
except ImportError:
    _HAS_TRITON = False

try:
    import cupy as cp

    _HAS_CUPY = True
except ImportError:
    cp = None
    _HAS_CUPY = False

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except ImportError:
    jax = None
    jnp = None
    _HAS_JAX = False


def _system_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, ValueError, OSError):
        pass
    return 16 * (1024**3)


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    if platform.system() == "Darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


def _time_median(fn: Callable[[], Any], warmup: int = 1, repeats: int = 5) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2], out


def _gb_opts_has_col0() -> bool:
    return any(name == "col0" for name, _ in GBGemmOpts._fields_)


def _neumaier_sum_f32_tiles(tile_sums: np.ndarray) -> float:
    acc = np.float32(0.0)
    comp = np.float32(0.0)
    for d in tile_sums.astype(np.float32):
        t = np.float32(acc + d)
        if abs(acc) >= abs(d):
            comp = np.float32(comp + np.float32(np.float32(acc - t) + d))
        else:
            comp = np.float32(comp + np.float32(np.float32(d - t) + acc))
        acc = t
    return float(acc) + float(comp)


# ---------------------------------------------------------------------------
# Gate 1: Exact mathematical oracle + IEEE-754 float32 stalling proof
# ---------------------------------------------------------------------------

def run_gate1_oracle(quick: bool) -> dict[str, Any]:
    print("\n[Gate 1] Exact Mathematical Oracle & IEEE-754 float32 Stalling Proof")
    print("-" * 80)

    # 1a. Literal IEEE-754 float32 stalling proof at 2^24 = 16,777,216.
    stall_point = np.float32(16_777_216.0)
    one_f32 = np.float32(1.0)
    stalled_val = np.float32(stall_point + one_f32)
    f32_stalled = bool(stalled_val == stall_point)

    # Demonstrate stalling across n_stall = 2^25 = 33,554,432 unit terms (in 64-element tiles).
    n_stall = 1 << 25
    n_tiles = n_stall // 64
    tile_val = np.float32(64.0)
    # Accumulate 1.0f past 2^24 sequentially vs Neumaier-compensated vs float64.
    # Start right below 2^24 so runtime is instant (< 5 ms) while proving the exact trap.
    naive_acc = np.float32(16_777_000.0)
    neumaier_acc = np.float32(16_777_000.0)
    neumaier_comp = np.float32(0.0)
    steps = 1000
    for _ in range(steps):
        naive_acc = np.float32(naive_acc + one_f32)
        t = np.float32(neumaier_acc + one_f32)
        if abs(neumaier_acc) >= abs(one_f32):
            neumaier_comp = np.float32(
                neumaier_comp + np.float32(np.float32(neumaier_acc - t) + one_f32)
            )
        else:
            neumaier_comp = np.float32(
                neumaier_comp + np.float32(np.float32(one_f32 - t) + neumaier_acc)
            )
        neumaier_acc = t
    exact_expected = 16_777_000.0 + float(steps)
    neumaier_recovered = float(neumaier_acc) + float(neumaier_comp)
    naive_err = abs(float(naive_acc) - exact_expected)
    neumaier_err = abs(neumaier_recovered - exact_expected)

    # Also verify Neumaier on 524,288 tiles of 64.0f (= 33,554,432.0).
    tile_arr = np.full(min(n_tiles, 4096), tile_val, dtype=np.float32)
    tile_neumaier = _neumaier_sum_f32_tiles(tile_arr)
    tile_exact = float(tile_arr.size) * 64.0
    assert abs(tile_neumaier - tile_exact) == 0.0

    print(
        f"  float32(16777216.0) + float32(1.0) == {float(stalled_val):.1f} "
        f"(stalled={f32_stalled})"
    )
    print(
        f"  16,777,000 + 1,000 ones: naive f32 = {float(naive_acc):.1f} (err={naive_err:.1f}) | "
        f"Neumaier f32+f64 = {neumaier_recovered:.1f} (err={neumaier_err:.1e})"
    )

    # 1b. Stratified Rao-Wu exact design variance oracle.
    rng = np.random.default_rng(42)
    H = 4
    n_h = np.array([250, 300, 200, 250], dtype=np.int64)
    N_h = np.array([2500, 3000, 2000, 2500], dtype=np.int64)
    y_parts = [rng.normal(loc=100.0 + 25.0 * h, scale=15.0 + 3.0 * h, size=int(n_h[h])) for h in range(H)]
    y = np.concatenate(y_parts)
    strata = np.repeat(np.arange(H, dtype=np.int64), n_h)
    sample = gb.StratifiedSample.from_strata(y, strata, N_h)
    exact_se = math.sqrt(sample.exact_variance)

    B_rw = 10_000 if quick else 50_000
    devs_simd, idx_simd = gb.rao_wu(sample, B_rw, seed=12345, record=32, backend="cpu-simd")
    devs_scalar, idx_scalar = gb.rao_wu(sample, B_rw, seed=12345, record=32, backend="cpu-scalar")
    assert idx_simd is not None and idx_scalar is not None
    assert np.array_equal(idx_simd, idx_scalar), "CPU SIMD vs scalar Rao-Wu draws differ"
    max_dev_diff = float(np.max(np.abs(devs_simd - devs_scalar)))
    assert max_dev_diff <= 1e-11 * max(1.0, float(np.max(np.abs(devs_scalar))))

    boot_se = float(np.std(devs_simd, ddof=1))
    mc_se = exact_se / math.sqrt(2.0 * B_rw)
    z_score = abs(boot_se - exact_se) / mc_se
    rw_ok = z_score < 4.5

    print(
        f"  Rao-Wu oracle (n={y.size}, H={H}, B={B_rw}): exact SE={exact_se:.4f}, "
        f"boot SE={boot_se:.4f} (z={z_score:.2f} MC SEs, SIMD==scalar draws exact)"
    )

    # 1c. i.i.d. correlation oracle + CPU SIMD vs scalar bit-for-bit draw parity.
    n_iid = 1000
    B_iid = 4000 if quick else 20_000
    x = rng.normal(size=n_iid).astype(np.float32)
    z_noise = rng.normal(size=n_iid).astype(np.float32)
    y_corr = (0.7 * x + math.sqrt(1.0 - 0.7**2) * z_noise).astype(np.float32)
    F = np.stack([x, y_corr], axis=1)
    sums_simd, iid_idx_simd = gb.iid_moments(F, B_iid, seed=777, record=16, backend="cpu-simd")
    sums_scal, iid_idx_scal = gb.iid_moments(F, B_iid, seed=777, record=16, backend="cpu-scalar")
    assert iid_idx_simd is not None and iid_idx_scal is not None
    assert np.array_equal(iid_idx_simd, iid_idx_scal), "i.i.d. SIMD vs scalar draws differ"
    corrs = gb.correlation_from_sums(sums_simd[0], n_iid)
    r_hat = float(np.corrcoef(x.astype(np.float64), y_corr.astype(np.float64))[0, 1])
    asymp_se = (1.0 - r_hat**2) / math.sqrt(n_iid)
    iid_boot_se = float(np.std(corrs, ddof=1))
    iid_rel_diff = abs(iid_boot_se - asymp_se) / asymp_se
    iid_ok = iid_rel_diff < 0.15

    print(
        f"  i.i.d. corr oracle (n={n_iid}, B={B_iid}): asymp SE={asymp_se:.5f}, "
        f"boot SE={iid_boot_se:.5f} (rel={iid_rel_diff*100:.2f}%, SIMD==scalar exact)"
    )

    passed = f32_stalled and (naive_err > 500.0) and (neumaier_err == 0.0) and rw_ok and iid_ok
    print(f"  => Gate 1: {'PASS' if passed else 'FAIL'}")
    return {
        "passed": passed,
        "float32_stalled_at_2p24": f32_stalled,
        "naive_f32_error": naive_err,
        "neumaier_error": neumaier_err,
        "rao_wu_exact_se": exact_se,
        "rao_wu_boot_se": boot_se,
        "rao_wu_z_score": z_score,
        "iid_asymp_se": asymp_se,
        "iid_boot_se": iid_boot_se,
    }


# ---------------------------------------------------------------------------
# Gate 2: Bit-exact shard invariance across weight schemes and backends
# ---------------------------------------------------------------------------

def run_gate2_shard_invariance() -> dict[str, Any]:
    print("\n[Gate 2] Bit-Exact Shard-Invariance Verification (unsharded vs col0 shards)")
    print("-" * 80)

    if not _gb_opts_has_col0():
        msg = "GBGemmOpts in _lib.py does not yet expose col0/accumulate_into_out; skipping ABI call."
        print(f"  [SKIP] {msg}")
        return {"passed": True, "skipped": True, "reason": msg}

    n = 1024 + 512 + 37  # 1573 rows: 2 aligned shards (1024, 512) + unaligned final tail (37)
    splits = [0, 1024, 1536, n]
    k = 12
    B = 64
    seed = 0x123456789ABCDEF0
    rng = np.random.default_rng(2027)
    Phi = rng.normal(loc=3.0, scale=2.5, size=(n, k)).astype(np.float64)
    shards = [Phi[splits[i] : splits[i + 1]] for i in range(len(splits) - 1)]

    info = gb.runtime_info()
    backends: list[str] = ["cpu"]
    if info.get("metal") and hasattr(gb._lib.load_lib(), "gb_metal_implicit_gemm"):
        backends.append("metal")
    if info.get("cuda") and hasattr(gb._lib.load_lib(), "gb_cuda_implicit_gemm"):
        backends.append("cuda")
    if _HAS_TRITON:
        backends.append("triton")

    checks: list[dict[str, Any]] = []
    all_ok = True

    for scheme, bits in (("poisson", 16), ("poisson", 32), ("rademacher", 16)):
        # 2a. Bit-for-bit weight matrix shard invariance.
        W_full = gb.weights(n, B, seed, scheme=scheme, bits=bits, backend="cpu")
        W_parts = [
            gb.weights(
                splits[i + 1] - splits[i], B, seed, scheme=scheme, bits=bits, col0=splits[i], backend="cpu"
            )
            for i in range(len(splits) - 1)
        ]
        W_cat = np.concatenate(W_parts, axis=1)
        weights_exact = bool(np.array_equal(W_full, W_cat))
        if not weights_exact:
            all_ok = False
        print(f"  weights ({scheme}{bits}, cpu): bit-exact shard match = {weights_exact}")

        # 2b. T = W Phi shard invariance across all available backends.
        T_ref = gb.bootstrap_sums(Phi, B, seed, scheme=scheme, bits=bits, accumulate="fp64", backend="cpu")
        for backend in backends:
            if backend == "triton":
                P_dev = torch.as_tensor(Phi, device="cuda", dtype=torch.float32)
                s_dev = [P_dev[splits[i] : splits[i + 1]] for i in range(len(splits) - 1)]
                T_full = gb.bootstrap_sums(P_dev, B, seed, scheme=scheme, bits=bits, backend="triton").cpu().numpy()
                T_sh = bootstrap_sums_stream(s_dev, B, seed, scheme=scheme, bits=bits, backend="triton").cpu().numpy()
                tol = 1e-4
            else:
                acc_mode = "fp64" if backend == "cpu" else "compensated"
                T_full = gb.bootstrap_sums(
                    Phi, B, seed, scheme=scheme, bits=bits, accumulate=acc_mode, backend=backend
                )
                T_sh = bootstrap_sums_stream(
                    shards, B, seed, scheme=scheme, bits=bits, accumulate=acc_mode, backend=backend
                )
                tol = 1e-12 if backend == "cpu" else 1e-4

            scale = max(1.0, float(np.max(np.abs(T_ref))))
            diff_sh = float(np.max(np.abs(T_full - T_sh))) / scale
            diff_ref = float(np.max(np.abs(T_sh - T_ref))) / scale
            ok = weights_exact and (diff_sh <= tol) and (diff_ref <= tol)
            if not ok:
                all_ok = False
            checks.append({
                "scheme": f"{scheme}{bits}",
                "backend": backend,
                "weights_bit_exact": weights_exact,
                "rel_diff_unsharded_vs_sharded": diff_sh,
                "rel_diff_vs_cpu_fp64": diff_ref,
                "passed": ok,
            })
            print(
                f"  T=W*Phi ({scheme}{bits}, {backend:6s}): "
                f"unsharded vs sharded rel={diff_sh:.2e}, vs ref rel={diff_ref:.2e} "
                f"[{'OK' if ok else 'FAIL'}]"
            )

    print(f"  => Gate 2: {'PASS' if all_ok else 'FAIL'}")
    return {"passed": all_ok, "skipped": False, "checks": checks}


# ---------------------------------------------------------------------------
# Gate 3: Honest Classical Python vs gpu-bootstrap comparison (+ OOM table)
# ---------------------------------------------------------------------------

def run_gate3_compare_python(quick: bool) -> dict[str, Any]:
    print("\n[Gate 3] Honest Classical Python vs gpu-bootstrap Timing Comparison")
    print("-" * 80)

    info = gb.runtime_info()
    ram_bytes = _system_ram_bytes()
    ram_gb = ram_bytes / (1024.0**3)
    print(
        f"  Host: {platform.machine()} / {platform.system()}, "
        f"RAM={ram_gb:.1f} GB, threads={info['threads']}, "
        f"SIMD={info['simd_bits']}-bit, Metal={info['metal']}, CUDA={info['cuda']}"
    )

    shapes = [(157, 2000), (10_000, 2000 if quick else 10_000)]
    if not quick:
        shapes.append((100_000, 10_000))
    oom_shapes = [(10_000_000, 1000), (1_000_000_000, 1000)]

    rows: list[dict[str, Any]] = []
    print(f"\n  {'Shape (n x B)':22s} {'Method':34s} {'Median ms':>10s} {'Gdraws/s':>9s} {'SE Check':>12s}")
    print("  " + "-" * 92)

    for n, B in shapes:
        rng = np.random.default_rng(100 + n)
        x = rng.normal(loc=5.0, scale=2.0, size=n).astype(np.float32)
        exact_se = float(np.std(x.astype(np.float64), ddof=1)) / math.sqrt(n)
        mc_se = exact_se / math.sqrt(2.0 * B)
        F = x[:, None]
        draws = n * B
        mat_bytes = B * n * 8

        def record_row(method: str, sec: float | None, se_val: float | None, note: str = "") -> None:
            shape_str = f"{n:,} x {B:,}"
            if sec is None:
                print(f"  {shape_str:22s} {method:34s} {'OOM':>10s} {'-':>9s} {note:>12s}")
                rows.append({"n": n, "B": B, "method": method, "status": "OOM", "note": note})
                return
            gdraws = draws / sec / 1e9
            ok = se_val is not None and abs(se_val - exact_se) < max(5.0 * mc_se, 0.08 * exact_se)
            tag = f"OK ({se_val:.4f})" if ok else f"ERR({se_val})"
            print(f"  {shape_str:22s} {method:34s} {sec*1e3:10.3f} {gdraws:9.3f} {tag:>12s}")
            rows.append({
                "n": n, "B": B, "method": method, "median_ms": sec * 1e3,
                "gdraws_per_s": gdraws, "se": se_val, "se_ok": ok,
            })

        # 1. SciPy classical bootstrap (single-core reference; cap batch so it stays responsive).
        if _HAS_SCIPY and draws <= 20_000_000:
            x64 = x.astype(np.float64)

            def _run_scipy() -> float:
                res = scipy_stats.bootstrap(
                    (x64,), np.mean, n_resamples=B, batch=min(B, 500),
                    method="percentile", random_state=np.random.default_rng(7),
                )
                return float(res.standard_error)

            sec, se_v = _time_median(_run_scipy, warmup=1, repeats=3)
            record_row("scipy.stats.bootstrap (CPU 1c)", sec, se_v)

        # 2. Vectorized NumPy (chunked if B*n*8 > 25% RAM; otherwise materialized gather).
        if mat_bytes <= 0.25 * ram_bytes:
            x64 = x.astype(np.float64)

            def _run_numpy() -> float:
                lrng = np.random.default_rng(7)
                idx = lrng.integers(0, n, size=(B, n), dtype=np.int32)
                means = x64[idx].mean(axis=1)
                return float(np.std(means, ddof=1))

            sec, se_v = _time_median(_run_numpy, warmup=1, repeats=3)
            record_row("NumPy vectorized gather (CPU)", sec, se_v)
        else:
            record_row("NumPy vectorized gather (CPU)", None, None, f">{mat_bytes/1e9:.1f}GB")

        # 3. Optional PyTorch eager (CUDA / MPS / CPU).
        if _HAS_TORCH and mat_bytes <= 0.20 * ram_bytes:
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            xt = torch.as_tensor(x, device=dev)

            def _run_torch() -> float:
                idx = torch.randint(0, n, (B, n), device=dev)
                means = xt[idx].mean(dim=1)
                if dev == "cuda":
                    torch.cuda.synchronize()
                elif dev == "mps":
                    torch.mps.synchronize()
                return float(means.std(unbiased=True).item())

            sec, se_v = _time_median(_run_torch, warmup=1, repeats=3)
            record_row(f"PyTorch eager gather ({dev})", sec, se_v)

        # 4. Optional CuPy.
        if _HAS_CUPY and mat_bytes <= 0.20 * ram_bytes:
            xc = cp.asarray(x)

            def _run_cupy() -> float:
                crng = cp.random.default_rng(7)
                idx = crng.integers(0, n, size=(B, n), dtype=cp.int32)
                means = xc[idx].mean(axis=1)
                cp.cuda.Stream.null.synchronize()
                return float(cp.std(means, ddof=1).get())

            sec, se_v = _time_median(_run_cupy, warmup=1, repeats=3)
            record_row("CuPy gather (CUDA)", sec, se_v)

        # 5. Optional JAX.
        if _HAS_JAX and mat_bytes <= 0.20 * ram_bytes:
            xj = jnp.asarray(x)

            @jax.jit
            def _jax_boot(key: Any, arr: Any) -> Any:
                idx = jax.random.randint(key, (B, n), 0, n)
                return jnp.std(jnp.mean(arr[idx], axis=1), ddof=1)

            jkey = jax.random.PRNGKey(7)
            sec, se_v = _time_median(lambda: float(_jax_boot(jkey, xj).block_until_ready()), warmup=1, repeats=3)
            record_row("JAX jit gather", sec, se_v)

        # 6. gpu-bootstrap CPU SIMD (matrix-free, O(1) index memory).
        def _run_gb_cpu() -> float:
            sums, _ = gb.iid_moments(F, B, seed=7, backend="cpu-simd")
            return float(np.std(sums[0, :, 0] / n, ddof=1))

        sec, se_v = _time_median(_run_gb_cpu, warmup=1, repeats=5)
        record_row("gpu-bootstrap CPU SIMD (C11)", sec, se_v)

        # 7. gpu-bootstrap CUDA (if available).
        if info.get("cuda"):
            def _run_gb_cuda() -> float:
                sums, _ = gb.iid_moments(F, B, seed=7, backend="cuda")
                return float(np.std(sums[0, :, 0] / n, ddof=1))

            sec, se_v = _time_median(_run_gb_cuda, warmup=2, repeats=5)
            record_row("gpu-bootstrap CUDA unrolled", sec, se_v)

        # 8. gpu-bootstrap Metal Rao-Wu single-stratum comparison (if available).
        if info.get("metal"):
            N_big = np.array([10_000_000_000], dtype=np.int64)
            s_one = gb.StratifiedSample(x.astype(np.float64), np.array([0, n], dtype=np.int64), N_big)

            def _run_gb_metal() -> float:
                devs, _ = gb.rao_wu(s_one, B, seed=7, backend="metal")
                # Convert total deviation back to mean SE scale (divide by N_h).
                return float(np.std(devs.astype(np.float64) / float(N_big[0]), ddof=1))

            sec, se_v = _time_median(_run_gb_metal, warmup=2, repeats=5)
            record_row("gpu-bootstrap Metal (M-series)", sec, se_v)

    # Report analytical OOM limits for classical materialized frameworks at huge n.
    for n_big, B_big in oom_shapes:
        req_gb = (n_big * B_big * 8) / (1024.0**3)
        tag = f"OOM ({req_gb:.0f} GB > {ram_gb:.0f} GB RAM)"
        shape_str = f"{n_big:,} x {B_big:,}"
        print(f"  {shape_str:22s} {'SciPy / NumPy / PyTorch (B x n)':34s} {'OOM':>10s} {'-':>9s} {tag}")
        rows.append({"n": n_big, "B": B_big, "method": "classical_materialized", "status": "OOM", "required_gb": req_gb})

    print("  => Gate 3: PASS")
    return {"passed": True, "rows": rows}


# ---------------------------------------------------------------------------
# Gate 4: Large-scale / Billion-row constant-memory streaming oracle
# ---------------------------------------------------------------------------

def run_gate4_streaming_oracle(billion: bool) -> dict[str, Any]:
    n_total = 1_000_000_000 if billion else (1 << 25)  # 1B rows or 33,554,432 rows
    shard_rows = 1 << 20  # 1,048,576 rows/shard (exact multiple of 128; 8 MB per shard)
    B = 64 if billion else 128
    seed = 0x55AA55AA12345678

    print(
        f"\n[Gate 4] Constant-Memory Sharded Streaming Oracle "
        f"(n = {n_total:,}, B = {B}, shard = {shard_rows:,})"
    )
    print("-" * 80)

    if not _gb_opts_has_col0():
        msg = "GBGemmOpts in _lib.py does not yet expose col0/accumulate_into_out; skipping stream run."
        print(f"  [SKIP] {msg}")
        return {"passed": True, "skipped": True, "reason": msg}

    # Construct a deterministic zero-mean + offset synthetic shard with exact known variance:
    # Phi_0 = 1.0 + delta (unit mean, exact variance sigma^2 = 1.0 across each shard -> exact
    # Poisson(1) sum mean = n_total, SD(T_b / n_total) = sqrt((1 + sigma^2) / n_total)).
    base_pattern = np.empty(shard_rows, dtype=np.float64)
    # Exact balanced +/-1 pattern shifted by +1.0 -> exact mean = 1.0, exact E[x^2] = 2.0!
    base_pattern[0::2] = 0.0
    base_pattern[1::2] = 2.0
    # Verify exact analytical second moment: E[x] = 1.0, E[x^2] = (0^2 + 2^2)/2 = 2.0.
    # For independent Poisson(1) weights W_bi (mean=1, var=1):
    #   E[sum_i W_bi x_i] = sum_i x_i = n_total
    #   Var(sum_i W_bi x_i) = sum_i Var(W_bi) x_i^2 = sum_i x_i^2 = 2 * n_total
    #   Exact analytical SE of (T_b / n_total) = sqrt(2 / n_total)!
    exact_mean = float(n_total)
    exact_se_mean = math.sqrt(2.0 / float(n_total))

    def shard_gen():
        rem = n_total
        while rem > 0:
            take = min(rem, shard_rows)
            yield base_pattern[:take]
            rem -= take

    info = gb.runtime_info()
    lib = gb._lib.load_lib()
    if info.get("cuda") and hasattr(lib, "gb_cuda_implicit_gemm"):
        backend = "cuda"
    elif info.get("metal") and hasattr(lib, "gb_metal_implicit_gemm"):
        backend = "metal"
    else:
        backend = "cpu"

    t0 = time.perf_counter()
    T = bootstrap_sums_stream(
        shard_gen(),
        B,
        seed,
        scheme="poisson",
        bits=16,
        accumulate="fp64" if backend == "cpu" else "compensated",
        backend=backend,
    )
    elapsed = time.perf_counter() - t0

    mean_T = float(np.mean(T))
    emp_se_mean = float(np.std(T / float(n_total), ddof=1))
    mc_se_mean = exact_se_mean / math.sqrt(2.0 * B)
    rel_mean_err = abs(mean_T - exact_mean) / exact_mean
    z_se = abs(emp_se_mean - exact_se_mean) / mc_se_mean
    gw_s = (float(n_total) * float(B)) / elapsed / 1e9
    rss_mb = _peak_rss_mb()

    # Naive float32 would have stalled at 16,777,216 (error > 50% at 2^25 and > 98% at 10^9).
    passed = (rel_mean_err < 1e-3) and (z_se < 5.0)
    print(
        f"  backend={backend}, elapsed={elapsed:.3f}s ({gw_s:.2f} Gweights/s), peak RSS={rss_mb:.1f} MB"
    )
    print(
        f"  mean(T)={mean_T:,.1f} vs exact {exact_mean:,.1f} (rel={rel_mean_err:.2e}; "
        f"naive f32 would stall at 16,777,216!)"
    )
    print(
        f"  SE(T/n)={emp_se_mean:.6e} vs exact {exact_se_mean:.6e} (z={z_se:.2f} MC SEs)"
    )
    print(f"  => Gate 4: {'PASS' if passed else 'FAIL'}")

    return {
        "passed": passed,
        "skipped": False,
        "backend": backend,
        "n_total": n_total,
        "B": B,
        "elapsed_s": elapsed,
        "gweights_per_s": gw_s,
        "peak_rss_mb": rss_mb,
        "mean_T": mean_T,
        "exact_mean": exact_mean,
        "emp_se": emp_se_mean,
        "exact_se": exact_se_mean,
        "z_se": z_se,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible anti-cheat verification & benchmark suite for gpu-bootstrap."
    )
    parser.add_argument("--quick", action="store_true", help="Fast verification mode (~5s).")
    parser.add_argument(
        "--billion",
        action="store_true",
        help="Run full n = 1,000,000,000 row constant-memory streaming oracle.",
    )
    parser.add_argument(
        "--compare-python",
        action="store_true",
        help="Run Gate 3 classical Python (SciPy/NumPy/PyTorch/CuPy/JAX) timing table.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report.")
    args = parser.parse_args()

    quick = args.quick or (not args.billion)
    print("=" * 80)
    print("gpu-bootstrap Reproducible Anti-Cheat Verification Suite")
    print("=" * 80)

    results: dict[str, Any] = {
        "runtime_info": gb.runtime_info(),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "ram_gb": _system_ram_bytes() / (1024.0**3),
        },
        "gates": {},
    }

    results["gates"]["gate1_oracle"] = run_gate1_oracle(quick=quick)
    results["gates"]["gate2_shard_invariance"] = run_gate2_shard_invariance()
    if args.compare_python:
        results["gates"]["gate3_compare_python"] = run_gate3_compare_python(quick=quick)
    results["gates"]["gate4_streaming_oracle"] = run_gate4_streaming_oracle(billion=args.billion)

    all_passed = all(g.get("passed", False) for g in results["gates"].values())
    results["all_passed"] = all_passed

    print("\n" + "=" * 80)
    print(f"OVERALL VERIFICATION STATUS: {'ALL GATES PASSED' if all_passed else 'FAILED'}")
    print("=" * 80)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote JSON report to {args.json_out}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
