"""Build configuration for gpu-bootstrap's native C/OpenMP/AVX-512 CPU extension."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def _supports_openmp(compiler: str) -> bool:
    """Return True if the active C compiler accepts -fopenmp."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "omp_check.c"
        out = Path(tmp) / "omp_check.so"
        src.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads(); }\n")
        res = subprocess.run(
            [compiler, "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out)],
            capture_output=True,
        )
        return res.returncode == 0


def _cpu_extension() -> Extension:
    compiler = os.environ.get("CC", "cc")
    compile_args = ["-O3", "-fPIC"]
    link_args: list[str] = []
    if not os.environ.get("GPU_BOOTSTRAP_PORTABLE"):
        compile_args.append("-march=native")
    if _supports_openmp(compiler):
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")
    return Extension(
        name="gpu_bootstrap._cpu_kernels",
        sources=[
            "csrc/cpu/rao_wu.c",
            "csrc/cpu/iid.c",
            "csrc/cpu/module.c",
        ],
        include_dirs=["csrc/include"],
        define_macros=[("GPU_BOOTSTRAP_PYTHON_EXT", "1")],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )


class build_py(_build_py):
    """Bundle CUDA/Metal shader sources into wheels while keeping csrc/ single-sourced in git."""

    def run(self) -> None:
        super().run()
        dst_root = Path(self.build_lib) / "gpu_bootstrap" / "_csrc"
        for sub in ("include", "cuda", "metal"):
            src_dir = ROOT / "csrc" / sub
            dst_dir = dst_root / sub
            if dst_dir.exists():
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir)


setup(
    ext_modules=[_cpu_extension()],
    cmdclass={"build_py": build_py},
)
