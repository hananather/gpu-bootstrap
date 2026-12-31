"""Build configuration for gpu-bootstrap's thin Python bindings over libgpubootstrap."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def _supports_openmp(compiler: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "omp_check.c"
        out = Path(tmp) / "omp_check.so"
        src.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads(); }\n")
        res = subprocess.run(
            [compiler, "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out)],
            capture_output=True,
        )
        return res.returncode == 0


def _native_extension() -> Extension:
    compiler = os.environ.get("CC", "cc")
    is_macos = platform.system() == "Darwin"

    sources = [
        "src/cpu/rao_wu.c",
        "src/cpu/iid.c",
        "src/cpu/implicit_gemm.c",
        "src/cpu/stats.c",
        "src/cpu/runtime.c",
    ]
    macros = [("GPU_BOOTSTRAP_PYTHON_EXT", "1")]
    compile_args = ["-O3", "-fPIC"]
    link_args: list[str] = []

    if not os.environ.get("GPU_BOOTSTRAP_PORTABLE"):
        compile_args.append("-march=native")
    if _supports_openmp(compiler):
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")
    if is_macos:
        sources.append("src/metal/metal_host.m")
        macros.append(("GPU_BOOTSTRAP_HAS_METAL", "1"))
        macros.append(
            ("GPU_BOOTSTRAP_METAL_SHADER_PATH", f'"{ROOT / "src" / "metal" / "rao_wu.metal"}"')
        )
        compile_args.append("-fobjc-arc")
        link_args.extend(["-framework", "Metal", "-framework", "Foundation"])
    else:
        link_args.append("-lm")

    return Extension(
        name="gpu_bootstrap._native_lib",
        sources=sources,
        include_dirs=["include"],
        define_macros=macros,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


class build_py(_build_py):
    """Bundle headers and CUDA/Metal shader sources into wheels."""

    def run(self) -> None:
        super().run()
        dst = Path(self.build_lib) / "gpu_bootstrap" / "_native"
        for src_rel, dst_rel in (
            ("include", "include"),
            ("src/cuda", "cuda"),
            ("src/metal", "metal"),
        ):
            target = dst / dst_rel
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(ROOT / src_rel, target)


setup(
    ext_modules=[_native_extension()],
    cmdclass={"build_py": build_py},
)
