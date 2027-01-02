"""Build configuration for gpu-bootstrap's thin Python bindings over libgpubootstrap."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent


def _compiler_cmd() -> list[str]:
    raw = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    return shlex.split(raw)


def _supports_openmp() -> bool:
    cmd = _compiler_cmd()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "omp_check.c"
        out = Path(tmp) / "omp_check"
        src.write_text("#include <omp.h>\nint main(void) { return omp_get_max_threads(); }\n")
        try:
            res = subprocess.run([*cmd, "-fopenmp", str(src), "-o", str(out)], capture_output=True)
        except OSError:
            return False
        return res.returncode == 0


def _use_march_native() -> bool:
    portable = os.environ.get("GPU_BOOTSTRAP_PORTABLE", "").strip().lower()
    if portable in ("1", "true", "yes"):
        return False
    native = os.environ.get("GPU_BOOTSTRAP_NATIVE", "").strip().lower()
    return native in ("1", "true", "yes")


class build_ext(_build_ext):
    """Apply language-specific flags (-std=c11 for .c, -fobjc-arc for .m) cleanly."""

    def build_extensions(self) -> None:
        orig_compile = self.compiler._compile

        def _compile_with_lang_flags(obj, src, ext, cc_args, extra_postargs, pp_opts):
            post = list(extra_postargs or [])
            if src.endswith(".m"):
                post.append("-fobjc-arc")
            elif src.endswith(".c"):
                post.append("-std=c11")
            return orig_compile(obj, src, ext, cc_args, post, pp_opts)

        self.compiler._compile = _compile_with_lang_flags
        try:
            super().build_extensions()
        finally:
            self.compiler._compile = orig_compile


class build_py(_build_py):
    """Bundle headers and CUDA/Metal shader sources into wheels."""

    def run(self) -> None:
        super().run()
        dst = Path(self.build_lib) / "gpu_bootstrap" / "_native"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ROOT / "include", dst / "include")
        shutil.copytree(ROOT / "src" / "cuda", dst / "cuda")
        metal_dst = dst / "metal"
        metal_dst.mkdir(parents=True, exist_ok=True)
        for shader in ("rao_wu.metal", "implicit_gemm.metal"):
            shutil.copy2(ROOT / "src" / "metal" / shader, metal_dst / shader)


def _native_extension() -> Extension:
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

    if _use_march_native():
        compile_args.append("-march=native")
    if _supports_openmp():
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")
    if is_macos:
        sources.append("src/metal/metal_host.m")
        macros.extend(
            [
                ("GPU_BOOTSTRAP_HAS_METAL", "1"),
                ("GPU_BOOTSTRAP_HAS_ACCELERATE", "1"),
                ("ACCELERATE_NEW_LAPACK", "1"),
            ]
        )
        link_args.extend(
            ["-framework", "Metal", "-framework", "Foundation", "-framework", "Accelerate"]
        )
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


setup(
    ext_modules=[_native_extension()],
    cmdclass={"build_ext": build_ext, "build_py": build_py},
)
