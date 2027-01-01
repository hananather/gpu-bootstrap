"""Minimal ctypes loader for the native C/OpenMP/GCD/Metal/CUDA library (libgpubootstrap)."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import platform
import shlex
import subprocess
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_cache: dict[str, Any] = {}

_CPU_SOURCES = (
    "cpu/rao_wu.c",
    "cpu/iid.c",
    "cpu/implicit_gemm.c",
    "cpu/stats.c",
    "cpu/runtime.c",
)

GB_OK = 0
GB_ERR_INVALID_ARG = -1
GB_ERR_NO_DEVICE = -2
GB_ERR_ALLOC = -3
GB_ERR_RUNTIME = -4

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


class GBGemmOpts(ctypes.Structure):
    """ctypes mirror of gb_gemm_opts_t in include/gpu_bootstrap.h."""

    _fields_ = [
        ("scheme", ctypes.c_int),
        ("accum", ctypes.c_int),
        ("bits", ctypes.c_int),
        ("rounds", ctypes.c_int),
        ("row0", ctypes.c_int64),
        ("col0", ctypes.c_int64),
        ("block_n", ctypes.c_int),
        ("threads", ctypes.c_int),
        ("simulate_fp16_split", ctypes.c_int),
        ("accumulate_into_out", ctypes.c_int),
    ]


def repo_root() -> Path | None:
    """Return the repository root when running from a source checkout, else None."""
    root = Path(__file__).resolve().parents[2]
    if (root / "include" / "gpu_bootstrap.h").is_file() and (root / "src" / "cpu").is_dir():
        return root
    return None


def _configure_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_p, c_i, c_i64, c_u32, c_u64, c_d = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_double,
    )

    for fn in (
        "gb_threads_available",
        "gb_simd_bits",
        "gb_openmp_enabled",
        "gb_metal_available",
        "gb_cuda_available",
    ):
        getattr(lib, fn).argtypes = []
        getattr(lib, fn).restype = c_i

    lib.gb_threading_backend.argtypes = []
    lib.gb_threading_backend.restype = ctypes.c_char_p
    lib.gb_metal_device_name.argtypes = []
    lib.gb_metal_device_name.restype = ctypes.c_char_p
    lib.gb_cuda_device_name.argtypes = [ctypes.c_char_p, c_i]
    lib.gb_cuda_device_name.restype = c_i

    lib.gb_philox4x32_r.argtypes = [c_p, c_u32, c_u32, c_i]
    lib.gb_philox4x32_r.restype = c_i

    lib.gb_draw_indices_cpu.argtypes = [c_i64, c_i64, c_i64, c_u32, c_i64, c_u32, c_u32, c_p]
    lib.gb_draw_indices_cpu.restype = c_i

    rw_args = [c_p, c_p, c_p, c_i64, c_i64, c_i64, c_u32, c_u32, c_i64, c_i, c_p, c_p]
    for fn in ("gb_rao_wu_cpu", "gb_rao_wu_cpu_simd"):
        getattr(lib, fn).argtypes = rw_args
        getattr(lib, fn).restype = c_i

    iid_args = [c_p, c_i64, c_i64, c_i64, c_i64, c_i64, c_u32, c_u32, c_i64, c_i, c_p, c_p]
    for fn in ("gb_iid_moments_cpu", "gb_iid_moments_cpu_simd"):
        getattr(lib, fn).argtypes = iid_args
        getattr(lib, fn).restype = c_i

    lib.gb_weights_cpu.argtypes = [c_i64, c_i64, c_u64, ctypes.POINTER(GBGemmOpts), c_p]
    lib.gb_weights_cpu.restype = c_i

    lib.gb_implicit_gemm_cpu.argtypes = [
        c_p, c_i64, c_i64, c_i64, c_u64, ctypes.POINTER(GBGemmOpts), c_p
    ]
    lib.gb_implicit_gemm_cpu.restype = c_i

    lib.gb_correlation_from_sums.argtypes = [c_p, c_i64, c_i64, c_p]
    lib.gb_correlation_from_sums.restype = c_i

    lib.gb_jackknife_correlation.argtypes = [c_p, c_i64, c_p]
    lib.gb_jackknife_correlation.restype = c_i

    lib.gb_intervals_from_replicates.argtypes = [c_p, c_i64, c_d, c_p, c_i64, c_d, c_p, c_p, c_p]
    lib.gb_intervals_from_replicates.restype = c_i

    lib.gb_metal_implicit_gemm.argtypes = [
        c_p, c_u32, c_u32, c_u32, c_u64, ctypes.POINTER(GBGemmOpts), c_p, c_p
    ]
    lib.gb_metal_implicit_gemm.restype = c_i

    lib.gb_metal_rao_wu.argtypes = [
        c_p, c_p, c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_p, c_p, c_p
    ]
    lib.gb_metal_rao_wu.restype = c_i

    lib.gb_metal_rao_wu_create.argtypes = [
        c_p, c_p, c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_p
    ]
    lib.gb_metal_rao_wu_create.restype = c_i
    lib.gb_metal_rao_wu_run.argtypes = [c_p, c_p, c_p]
    lib.gb_metal_rao_wu_run.restype = c_i
    lib.gb_metal_rao_wu_destroy.argtypes = [c_p]
    lib.gb_metal_rao_wu_destroy.restype = None

    lib.gb_cuda_implicit_gemm.argtypes = [
        c_p, c_u32, c_u32, c_u32, c_u64, ctypes.POINTER(GBGemmOpts), c_p, c_p
    ]
    lib.gb_cuda_implicit_gemm.restype = c_i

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

    lib.gb_cuda_rao_wu_create.argtypes = [
        c_p, c_p, c_p, c_u32, c_u32, c_u32, c_u32, c_u32, c_i, c_u32, c_i, c_p
    ]
    lib.gb_cuda_rao_wu_create.restype = c_i
    lib.gb_cuda_rao_wu_run.argtypes = [c_p, c_p, c_p]
    lib.gb_cuda_rao_wu_run.restype = c_i
    lib.gb_cuda_rao_wu_destroy.argtypes = [c_p]
    lib.gb_cuda_rao_wu_destroy.restype = None

    return lib


def check_status(rc: int, call_name: str) -> None:
    """Translate a non-zero gb_status_t code into a descriptive Python exception."""
    if rc == GB_OK:
        return
    if rc == GB_ERR_INVALID_ARG:
        raise ValueError(f"{call_name} rejected invalid arguments (status={rc})")
    if rc == GB_ERR_NO_DEVICE:
        raise RuntimeError(f"{call_name}: requested GPU backend is unavailable (status={rc})")
    if rc == GB_ERR_ALLOC:
        raise MemoryError(f"{call_name}: native allocation failed (status={rc})")
    raise RuntimeError(f"{call_name}: native runtime failure (status={rc})")


def _compile_fallback() -> Path:
    root = repo_root()
    if root is None:
        raise RuntimeError("Prebuilt native library not found and source checkout unavailable.")

    raw_cc = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    compiler = shlex.split(raw_cc)
    include = root / "include"
    c_sources = [root / "src" / rel for rel in _CPU_SOURCES]
    is_macos = platform.system() == "Darwin"
    metal_src = (root / "src" / "metal" / "metal_host.m") if is_macos else None

    hasher = hashlib.sha256(raw_cc.encode())
    for p in [include / "gpu_bootstrap.h", include / "philox_cpu.h", root / "src" / "cpu" / "parallel.h", *c_sources]:
        hasher.update(p.read_bytes())
    if metal_src is not None:
        hasher.update(metal_src.read_bytes())
    digest = hasher.hexdigest()[:16]

    uid = getattr(os, "getuid", lambda: 0)()
    folder = Path(tempfile.gettempdir()) / f"gpu-bootstrap-lib-{uid}"
    folder.mkdir(mode=0o700, exist_ok=True)
    ext = ".dylib" if is_macos else ".so"

    for suffix in ("-omp", ""):
        cached = folder / f"libgpubootstrap-{digest}{suffix}{ext}"
        if cached.is_file():
            return cached

    last_err = ""
    for omp, suffix in ((["-fopenmp"], "-omp"), ([], "")):
        out = folder / f"libgpubootstrap-{digest}{suffix}{ext}"
        with tempfile.TemporaryDirectory(dir=folder) as workdir:
            objs: list[Path] = []
            failed = False
            for idx, src in enumerate(c_sources):
                obj = Path(workdir) / f"c_{idx}.o"
                cmd = [*compiler, "-std=c11", "-O3", "-fPIC", *omp, f"-I{include}"]
                if is_macos:
                    cmd.append("-DGPU_BOOTSTRAP_HAS_METAL")
                cmd += ["-c", str(src), "-o", str(obj)]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    last_err = res.stderr
                    failed = True
                    break
                objs.append(obj)

            if not failed and metal_src is not None:
                m_obj = Path(workdir) / "metal.o"
                cmd = [*compiler, "-O3", "-fPIC", "-fobjc-arc", f"-I{include}", "-c", str(metal_src), "-o", str(m_obj)]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    last_err = res.stderr
                    failed = True
                else:
                    objs.append(m_obj)

            if failed:
                continue

            tmp = out.with_suffix(f".{os.getpid()}.part")
            link_cmd = [*compiler, *omp, *(str(o) for o in objs)]
            if is_macos:
                link_cmd += ["-dynamiclib", "-lm", "-framework", "Metal", "-framework", "Foundation"]
            else:
                link_cmd += ["-shared", "-lm"]
            res = subprocess.run([*link_cmd, "-o", str(tmp)], capture_output=True, text=True)
            if res.returncode == 0:
                os.replace(tmp, out)
                return out
            last_err = res.stderr
            tmp.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to compile native library with {raw_cc}:\n{last_err}")


def load_lib() -> ctypes.CDLL:
    """Load libgpubootstrap (honors GPU_BOOTSTRAP_LIB, prefers CUDA-enabled builds)."""
    if "lib" in _cache:
        return _cache["lib"]

    with _lock:
        if "lib" in _cache:
            return _cache["lib"]

        env_lib = os.environ.get("GPU_BOOTSTRAP_LIB")
        if env_lib:
            path = Path(env_lib).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"GPU_BOOTSTRAP_LIB does not exist: {path}")
            lib = _configure_abi(ctypes.CDLL(str(path)))
            _cache["lib"] = lib
            _cache["origin"] = str(path)
            return lib

        candidates: list[Path] = []
        root = repo_root()
        if root is not None:
            ext = ".dylib" if platform.system() == "Darwin" else ".so"
            candidates.append(root / "build" / f"libgpubootstrap{ext}")
        spec = importlib.util.find_spec("gpu_bootstrap._native_lib")
        if spec is not None and spec.origin is not None:
            candidates.append(Path(spec.origin))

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
