"""Framework comparison harness for i.i.d. bootstrap benchmarks.

Fair ports written in each Python array framework (NumPy, PyTorch eager,
torch.compile, CuPy, JAX jit, and SciPy) used to collect the audited H100/H200
comparison numbers in benchmarks/results/.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np


def _five_sums(x: Any, y: Any, stack: Any, axis: int = -1) -> Any:
    return stack(
        [x.sum(axis), y.sum(axis), (x * x).sum(axis), (y * y).sum(axis), (x * y).sum(axis)],
        axis=-1,
    )


def _correlation(sums: Any, n: int) -> Any:
    sx, sy, sxx, syy, sxy = (sums[..., i] for i in range(5))
    dx = sxx - sx * sx / n
    dy = syy - sy * sy / n
    denom = (dx * dy) ** 0.5
    return (sxy - sx * sy / n) / denom


def numpy_index(x: np.ndarray, y: np.ndarray | None, B: int, rng: np.random.Generator) -> np.ndarray:
    """Eager NumPy index-gather bootstrap."""
    i = rng.integers(0, x.shape[0], size=(B, x.shape[0]))
    if y is None:
        return x[i].mean(axis=1)
    return _correlation(_five_sums(x[i], y[i], np.stack, axis=1), x.shape[0])


def torch_index(
    x: Any,
    y: Any | None,
    B: int,
    dtype: Any = None,
    gather: Literal["index", "select"] = "index",
) -> Any:
    """Eager PyTorch index-gather bootstrap."""
    import torch

    if gather not in ("index", "select"):
        raise ValueError(f"gather must be 'index' or 'select', got {gather!r}")

    n = x.shape[0]
    i = torch.randint(0, n, (B, n), device=x.device, dtype=dtype or torch.int64)

    def _take(v: Any) -> Any:
        if gather == "select":
            return v.index_select(0, i.reshape(-1)).reshape(B, n)
        return v[i]

    if y is None:
        return _take(x).mean(1)
    return _correlation(_five_sums(_take(x), _take(y), torch.stack, axis=1), n)


_compiled: dict[str, Any] = {}


def torch_compiled() -> Any:
    """Return a statically compiled torch.compile version of torch_index."""
    import torch

    if "torch" not in _compiled:
        _compiled["torch"] = torch.compile(torch_index, dynamic=False)
    return _compiled["torch"]


def inductor_code(x: Any, y: Any | None, B: int) -> dict[str, Any]:
    """Inspect Inductor's generated kernels and materialized buffers for torch_index."""
    import torch
    from torch._inductor.utils import run_and_get_code

    fresh = torch.compile(torch_index, dynamic=False)
    _, codes = run_and_get_code(fresh, x, y, B)
    code = "\n".join(codes)
    kernels = re.findall(r"async_compile\.(?:triton|cpp_pybinding|cpp)\('(\w+)'", code)
    shapes = [
        tuple(int(d) for d in found.split(",") if d.strip())
        for found in re.findall(r"empty_strided_\w+\(\(([\d, ]*)\)", code)
    ]
    big = [s for s in shapes if int(np.prod(s)) >= B * x.shape[0]]
    return {"code": code, "kernels": kernels, "buffers": shapes, "bxn_buffers": big}


def cupy_index(x: Any, y: Any | None, B: int, rng: Any) -> Any:
    """Eager CuPy index-gather bootstrap."""
    import cupy as cp

    n = x.shape[0]
    i = rng.integers(0, n, size=(B, n))
    if y is None:
        return cp.take(x, i).mean(axis=1)
    return _correlation(_five_sums(cp.take(x, i), cp.take(y, i), cp.stack, axis=1), n)


def jax_index() -> Any:
    """Return a jax.jit compiled index-gather bootstrap."""
    import jax
    import jax.numpy as jnp

    def _fn(key: Any, x: Any, y: Any | None, B: int) -> Any:
        n = x.shape[0]
        i = jax.random.randint(key, (B, n), 0, n)
        if y is None:
            return jnp.take(x, i).mean(axis=1)
        return _correlation(_five_sums(jnp.take(x, i), jnp.take(y, i), jnp.stack, axis=1), n)

    if "jax" not in _compiled:
        _compiled["jax"] = jax.jit(_fn, static_argnums=(3,))
    return _compiled["jax"]


def scipy_bootstrap(
    x: np.ndarray,
    y: np.ndarray | None,
    B: int,
    seed: int = 0,
    method: str = "BCa",
) -> Any:
    """Run scipy.stats.bootstrap using dynamic slice length (safe for BCa jackknife)."""
    from scipy.stats import bootstrap

    def _mean_stat(a: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.mean(a, axis=axis)

    def _corr_stat(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
        m = a.shape[axis]
        return _correlation(_five_sums(a, b, np.stack, axis=axis), m)

    if y is None:
        return bootstrap((x,), _mean_stat, n_resamples=B, method=method, random_state=seed)
    return bootstrap((x, y), _corr_stat, n_resamples=B, paired=True, method=method, random_state=seed)
