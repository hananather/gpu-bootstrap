"""Minimal ctypes loader for the native C/OpenMP/Metal/CUDA library (libgpubootstrap)."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_cache: dict[str, Any] = {}

_CPU_SOURCES = (
    "cpu/rao_wu.c",
    "cpu/iid.c",
    "cpu/implicit_gemm.c",
    "cpu/stats.c",
    "cpu/runtime.c",
)

GB_OK = 0
GB_WEIGHT_POISSON = 0
GB_WEIGHT_RADEMACHER = 1
GB_ACCUM_FP64 = 0
GB_ACCUM_FP32 = 1
GB_ACCUM_COMPENSATED = 2

GB_CUDA_RAO_WU_BLOCK = 0
GB_CUDA_RAO_WU_WARP = 1
GB_CUDA_RAO_WU_WARP_SHARED = 2

GB_CUDA_IID_PLAIN_GLOBAL = 0
GB_CUDA_IID_PLAIN_SHARED = 1
GB_CUDA_IID_UNROLLED_GLOBAL = 2
GB_CUDA_IID_UNROLLED_SHARED = 3


def repo_root() -> Path | None:
    """Return the repository root when running from a source checkout, else None."""
    root = Path(__file__).resolve().parents[2]
    if (root / "include" / "gpu_bootstrap.h").is_file() and (root / "src" / "cpu").is_dir():
        return root
    return None


def native_root() -> Path:
    """Locate native headers/shaders in a source checkout or wheel (_native/)."""
    root = repo_root()
    if root is not None:
        return root
    wheel_native = Path(__file__).resolve().parent / "_native"
    if wheel_native.is_dir():
        return wheel_native
    raise FileNotFoundError("Could not locate native sources (include/, src/).")


def _configure_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_p, c_i, c_i64, c_u32, c_u64, c_d = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_double,
    )

    lib.gb_threads_available.restype = c_i
    lib.gb_simd_bits.restype = c_i
    lib.gb_openmp_enabled.restype = c_i
    lib.gb_metal_available.restype = c_i
    lib.gb_metal_device_name.restype = ctypes.c_char_p
    lib.gb_cuda_available.restype = c_i
    lib.gb_cuda_device_name.argtypes = [ctypes.c_char_p, c_i]
    lib.gb_cuda_device_name.restype = c_i

    lib.gb_philox4x32_r.argtypes = [c_p, c_u32, c_u32, c_i]
    lib.gb_philox4x32_r.restype = None

    lib.gb_draw_indices_cpu.argtypes = [c_i64, c_i64, c_i64, c_u32, c_i64, c_u32, c_u32, c_p]
    lib.gb_draw_indices_cpu.restype = None

    rw_args = [c_p, c_p, c_p, c_i64, c_i64, c_i64, c_u32, c_u32, c_i64, c_i, c_p, c_p]
    for fn in ("gb_rao_wu_cpu", "gb_rao_wu_cpu_simd"):
        getattr(lib, fn).argtypes = rw_args
        getattr(lib, fn).restype = None

    iid_args = [c_p, c_i64, c_i64, c_i64, c_i64, c_i64, c_u32, c_u32, c_i64, c_i, c_p, c_p]
    for fn in ("gb_iid_moments_cpu", "gb_iid_moments_cpu_simd"):
        getattr(lib, fn).argtypes = iid_args
        getattr(lib, fn).restype = None

    lib.gb_weights_cpu.argtypes = [c_i64, c_i64, c_u64, c_i, c_i, c_i, c_i64, c_i, c_p]
    lib.gb_weights_cpu.restype = None

    lib.gb_implicit_gemm_cpu.argtypes = [
        c_p, c_i64, c_i64, c_i64, c_u64, c_i, c_i, c_i, c_i64, c_i, c_i, c_i, c_i, c_p
    ]
    lib.gb_implicit_gemm_cpu.restype = None

    lib.gb_correlation_from_sums.argtypes = [c_p, c_i64, c_i64, c_p]
    lib.gb_correlation_from_sums.restype = None

    lib.gb_jackknife_correlation.argtypes = [c_p, c_i64, c_p]
    lib.gb_jackknife_correlation.restype = None

    lib.gb_intervals_from_replicates.argtypes = [c_p, c_i64, c_d, c_p, c_i64, c_d, c_p, c_p, c_p]
    lib.gb_intervals_from_replicates.restype = c_i

    lib.gb_metal_rao_wu.argtypes = [
        c_p, c_p, c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_p, c_p, c_p
    ]
    lib.gb_metal_rao_wu.restype = c_i

    lib.gb_cuda_rao_wu.argtypes = [
        c_p, c_p, c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_i, c_u32, c_p, c_p, c_p
    ]
    lib.gb_cuda_rao_wu.restype = c_i

    lib.gb_cuda_iid_moments.argtypes = [
        c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_i, c_u32, c_p, c_p, c_p
    ]
    lib.gb_cuda_iid_moments.restype = c_i

    lib.gb_cuda_iid_poisson.argtypes = [
        c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_p, c_p
    ]
    lib.gb_cuda_iid_poisson.restype = c_i

    return lib


def _compile_fallback() -> Path:
    root = repo_root()
    if root is None:
        raise RuntimeError("Prebuilt native library not found and source checkout unavailable.")
    compiler = os.environ.get("CC", "cc")
    include = root / "include"
    sources = [root / "src" / rel for rel in _CPU_SOURCES]
    is_macos = platform.system() == "Darwin"
    if is_macos:
        sources.append(root / "src" / "metal" / "metal_host.m")

    hasher = hashlib.sha256(compiler.encode())
    for p in [include / "gpu_bootstrap.h", include / "philox_cpu.h", *sources]:
        hasher.update(p.read_bytes())
    digest = hasher.hexdigest()[:16]

    folder = Path(tempfile.gettempdir()) / "gpu-bootstrap-lib"
    folder.mkdir(exist_ok=True)
    ext = ".dylib" if is_macos else ".so"

    for omp in (["-fopenmp"], []):
        out = folder / f"libgpubootstrap-{digest}{'-omp' if omp else ''}{ext}"
        if out.exists():
            return out
        cmd = [compiler, "-O3", "-fPIC", "-march=native", *omp, f"-I{include}"]
        if is_macos:
            shader = root / "src" / "metal" / "rao_wu.metal"
            cmd += [
                "-dynamiclib",
                "-fobjc-arc",
                "-DGPU_BOOTSTRAP_HAS_METAL",
                f'-DGPU_BOOTSTRAP_METAL_SHADER_PATH="{shader}"',
                *(str(s) for s in sources),
                "-lm",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
            ]
        else:
            cmd += ["-shared", *(str(s) for s in sources), "-lm"]
        tmp = out.with_suffix(f".{os.getpid()}.part")
        res = subprocess.run([*cmd, "-o", str(tmp)], capture_output=True, text=True)
        if res.returncode == 0:
            os.replace(tmp, out)
            return out
    raise RuntimeError(f"Failed to compile native library with {compiler}")


def load_lib() -> ctypes.CDLL:
    """Load libgpubootstrap from the installed wheel, Makefile build/, or fallback build."""
    if "lib" in _cache:
        return _cache["lib"]

    candidates: list[Path] = []
    spec = importlib.util.find_spec("gpu_bootstrap._native_lib")
    if spec is not None and spec.origin is not None:
        candidates.append(Path(spec.origin))
    root = repo_root()
    if root is not None:
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        candidates.append(root / "build" / f"libgpubootstrap{ext}")

    for path in candidates:
        if path.is_file():
            lib = _configure_abi(ctypes.CDLL(str(path)))
            _cache["lib"] = lib
            _cache["origin"] = str(path)
            return lib

    built = _compile_fallback()
    lib = _configure_abi(ctypes.CDLL(str(built)))
    _cache["lib"] = lib
    _cache["origin"] = str(built)
    return lib


def lib_origin() -> str:
    load_lib()
    return str(_cache["origin"])
