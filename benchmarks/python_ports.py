"""Framework comparison harness for i.i.d. bootstrap benchmarks.

Fair ports written in each Python array framework (NumPy, PyTorch eager,
torch.compile, CuPy, JAX jit, and SciPy) used to collect the audited H100/H200
comparison numbers in benchmarks/results/.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def _five_sums(x, y, stack, axis: int = -1):
    return stack([x.sum(axis), y.sum(axis), (x * x).sum(axis), (y * y).sum(axis), (x * y).sum(axis)], axis=-1)


def _correlation(sums, n: int):
    sx, sy, sxx, syy, sxy = (sums[..., i] for i in range(5))
    return (sxy - sx * sy / n) / ((sxx - sx * sx / n) * (syy - sy * sy / n)) ** 0.5


def numpy_index(x, y, B: int, rng: np.random.Generator):
    i = rng.integers(0, x.shape[0], size=(B, x.shape[0]))
    if y is None:
        return x[i].mean(axis=1)
    return _correlation(_five_sums(x[i], y[i], np.stack, axis=1), x.shape[0])


def torch_index(x, y, B: int, dtype=None, gather: str = "index"):
    import torch

    n = x.shape[0]
    i = torch.randint(0, n, (B, n), device=x.device, dtype=dtype or torch.int64)
    take = (lambda v: v.index_select(0, i.reshape(-1)).reshape(B, n)) if gather == "select" else (lambda v: v[i])
    if y is None:
        return take(x).mean(1)
    return _correlation(_five_sums(take(x), take(y), torch.stack, axis=1), n)


_compiled: dict[str, Any] = {}


def torch_compiled():
    import torch

    if "torch" not in _compiled:
        _compiled["torch"] = torch.compile(torch_index, dynamic=False)
    return _compiled["torch"]


def inductor_code(x, y, B: int) -> dict[str, Any]:
    from torch._inductor.utils import run_and_get_code

    _, codes = run_and_get_code(torch_compiled(), x, y, B)
    code = "\n".join(codes)
    kernels = re.findall(r"async_compile\.(?:triton|cpp_pybinding|cpp)\('(\w+)'", code)
    shapes = [
        tuple(int(d) for d in found.split(",") if d.strip())
        for found in re.findall(r"empty_strided_\w+\(\(([\d, ]*)\)", code)
    ]
    big = [s for s in shapes if int(np.prod(s)) >= B * x.shape[0]]
    return {"code": code, "kernels": kernels, "buffers": shapes, "bxn_buffers": big}


def cupy_index(x, y, B: int, rng):
    import cupy as cp

    n = x.shape[0]
    i = rng.integers(0, n, size=(B, n))
    if y is None:
        return cp.take(x, i).mean(axis=1)
    return _correlation(_five_sums(cp.take(x, i), cp.take(y, i), cp.stack, axis=1), n)


def jax_index():
    import jax
    import jax.numpy as jnp

    def _fn(key, x, y, B: int):
        n = x.shape[0]
        i = jax.random.randint(key, (B, n), 0, n)
        if y is None:
            return jnp.take(x, i).mean(axis=1)
        return _correlation(_five_sums(jnp.take(x, i), jnp.take(y, i), jnp.stack, axis=1), n)

    if "jax" not in _compiled:
        _compiled["jax"] = jax.jit(_fn, static_argnums=(3,))
    return _compiled["jax"]


def scipy_bootstrap(x, y, B: int, seed: int = 0, method: str = "BCa"):
    from scipy.stats import bootstrap

    n = x.shape[0]
    if y is None:
        stat = lambda a, axis=-1: np.mean(a, axis=axis)  # noqa: E731
        data = (x,)
    else:
        stat = lambda a, b, axis=-1: _correlation(_five_sums(a, b, np.stack, axis=axis), n)  # noqa: E731
        data = (x, y)
    return bootstrap(data, stat, n_resamples=B, paired=(y is not None), method=method, random_state=seed)
