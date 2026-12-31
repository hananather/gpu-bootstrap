"""Native kernel loader for C/OpenMP/AVX-512, CUDA, and Metal sources under csrc/."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_cache: dict[str, Any] = {}

_CPU_SOURCES = ("cpu/rao_wu.c", "cpu/iid.c", "cpu/module.c")


def csrc_dir() -> Path:
    """Locate csrc/ in a source checkout or _csrc/ inside an installed wheel."""
    pkg_dir = Path(__file__).resolve().parent
    repo_csrc = pkg_dir.parents[1] / "csrc"
    if repo_csrc.is_dir():
        return repo_csrc
    wheel_csrc = pkg_dir / "_csrc"
    if wheel_csrc.is_dir():
        return wheel_csrc
    raise FileNotFoundError("Could not locate native kernel sources (csrc/).")


def read_shader(rel_path: str) -> str:
    """Read a native CUDA (.cu) or Metal (.metal) source file from csrc/."""
    return (csrc_dir() / rel_path).read_text(encoding="utf-8")


def _configure_cpu_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Declare C ABI signatures for every exported CPU kernel."""
    rao_wu_args = (
        [ctypes.c_void_p] * 3
        + [ctypes.c_int64] * 3
        + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int]
        + [ctypes.c_void_p] * 2
    )
    for fn in ("rao_wu_philox", "rao_wu_philox_simd"):
        getattr(lib, fn).restype = None
        getattr(lib, fn).argtypes = rao_wu_args

    iid_args = (
        [ctypes.c_void_p]
        + [ctypes.c_int64] * 5
        + [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int]
        + [ctypes.c_void_p] * 2
    )
    for fn in ("iid_moments", "iid_moments_simd"):
        getattr(lib, fn).restype = None
        getattr(lib, fn).argtypes = iid_args

    lib.threads_available.restype = ctypes.c_int
    lib.simd_bits.restype = ctypes.c_int
    lib.openmp_enabled.restype = ctypes.c_int
    return lib


def _compile_cpu_fallback() -> tuple[Path, str]:
    """Compile csrc/cpu/*.c directly when running from an unbuilt source tree."""
    root = csrc_dir()
    include = root / "include"
    sources = [root / rel for rel in _CPU_SOURCES]
    compiler = os.environ.get("CC", "cc")

    hasher = hashlib.sha256(compiler.encode())
    for p in [include / "philox_cpu.h", *sources]:
        hasher.update(p.read_bytes())
    digest = hasher.hexdigest()[:16]

    folder = Path(tempfile.gettempdir()) / "gpu-bootstrap-native"
    folder.mkdir(exist_ok=True)

    for openmp in (["-fopenmp"], []):
        flags = ["-O3", "-march=native", *openmp, "-shared", "-fPIC", f"-I{include}"]
        out_path = folder / f"cpu_kernels-{digest}{'-openmp' if openmp else ''}.so"
        if not out_path.exists():
            partial = out_path.with_suffix(f".{os.getpid()}.part")
            cmd = [compiler, *flags, *(str(s) for s in sources), "-o", str(partial)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode != 0:
                continue
            os.replace(partial, out_path)
        return out_path, " ".join([compiler, *flags])

    raise RuntimeError(f"{compiler} could not compile {sources}")


def load_cpu_library() -> ctypes.CDLL:
    """Load the compiled C/OpenMP/AVX-512 kernel library (built by setup.py or fallback)."""
    if "cpu" in _cache:
        return _cache["cpu"]

    spec = importlib.util.find_spec("gpu_bootstrap._cpu_kernels")
    if spec is not None and spec.origin is not None and Path(spec.origin).exists():
        lib = _configure_cpu_abi(ctypes.CDLL(spec.origin))
        _cache["cpu"] = lib
        _cache["cpu_origin"] = spec.origin
        _cache["cpu_flags"] = (
            f"{os.environ.get('CC', 'cc')} -O3 -march=native"
            + (" -fopenmp" if lib.openmp_enabled() else "")
            + f" -I{csrc_dir() / 'include'}"
        )
        return lib

    out_path, flags = _compile_cpu_fallback()
    lib = _configure_cpu_abi(ctypes.CDLL(str(out_path)))
    _cache["cpu"] = lib
    _cache["cpu_origin"] = str(out_path)
    _cache["cpu_flags"] = flags
    return lib


def load_cuda_kernel(rel_path: str, func_name: str):
    """Compile and cache a CuPy RawKernel from a real .cu file with -I csrc/include."""
    import cupy as cp

    key = f"cuda:{rel_path}:{func_name}"
    if key not in _cache:
        source = read_shader(rel_path)
        include = csrc_dir() / "include"
        _cache[key] = cp.RawKernel(source, func_name, options=(f"-I{include}",))
    return _cache[key]


def load_metal_shader(rel_path: str):
    """Compile and cache an Apple Metal shader library from a real .metal file."""
    import torch

    key = f"metal:{rel_path}"
    if key not in _cache:
        _cache[key] = torch.mps.compile_shader(read_shader(rel_path))
    return _cache[key]


def _run_output(cmd: list[str]) -> str:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout + done.stderr


def cpu_kernel_info() -> dict[str, Any]:
    """Report compiler flags, OpenMP support, thread count, and AVX-512 status."""
    lib = load_cpu_library()
    flags = _cache["cpu_flags"]
    compiler = flags.split()[0]
    target_out = _run_output([compiler, "-march=native", "-Q", "--help=target"])
    march = [
        words[1]
        for line in target_out.splitlines()
        if line.strip().startswith("-march=") and len(words := line.split()) == 2
    ]
    return {
        "origin": _cache["cpu_origin"],
        "flags": flags,
        "openmp": bool(lib.openmp_enabled()),
        "threads": int(lib.threads_available()),
        "march_native": march[0] if march else "",
        "simd_bits": int(lib.simd_bits()),
    }
