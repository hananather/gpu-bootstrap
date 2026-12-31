"""Verification tests for the native csrc/ layout, C build, and shader constants."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

from gpu_bootstrap import _native, iid


def test_csrc_files_exist_and_share_headers():
    root = _native.csrc_dir()
    expected = [
        "include/philox_cpu.h",
        "include/philox_cuda.cuh",
        "cpu/rao_wu.c",
        "cpu/iid.c",
        "cpu/module.c",
        "cuda/rao_wu.cu",
        "cuda/iid.cu",
        "metal/rao_wu.metal",
    ]
    for rel in expected:
        assert (root / rel).is_file(), f"Missing native kernel source: {rel}"

    assert '#include "philox_cpu.h"' in (root / "cpu/rao_wu.c").read_text()
    assert '#include "philox_cpu.h"' in (root / "cpu/iid.c").read_text()
    assert '#include "philox_cuda.cuh"' in (root / "cuda/rao_wu.cu").read_text()
    assert '#include "philox_cuda.cuh"' in (root / "cuda/iid.cu").read_text()


def test_cuda_poisson_thresholds_match_exact_python_cdf():
    cu_text = _native.read_shader("cuda/iid.cu")
    match = re.search(r"POISSON\[12\]\s*=\s*\{([^}]+)\}", cu_text)
    assert match is not None
    parsed = [int(tok.strip().rstrip("uU")) for tok in match.group(1).split(",") if tok.strip()]
    expected = [int(t) for t in iid._poisson_thresholds()]
    assert parsed == expected


def test_cpu_c_sources_compile_cleanly_with_strict_warnings():
    root = _native.csrc_dir()
    compiler = os.environ.get("CC", "cc")
    info = _native.cpu_kernel_info()
    omp_flags = [["-fopenmp"], []] if info["openmp"] else [[]]
    for extra in omp_flags:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "libtest.so"
            cmd = [
                compiler,
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                *extra,
                "-shared",
                "-fPIC",
                f"-I{root / 'include'}",
                str(root / "cpu/rao_wu.c"),
                str(root / "cpu/iid.c"),
                str(root / "cpu/module.c"),
                "-o",
                str(out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"Strict C compile ({extra}) failed:\n{res.stderr}"


def test_cpu_kernel_info_reports_loaded_library():
    info = _native.cpu_kernel_info()
    assert Path(info["origin"]).exists()
    assert info["threads"] >= 1
    assert info["simd_bits"] in (0, 512)
