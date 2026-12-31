"""Library ports of the iid bootstrap: what a practitioner writes with each array library.

Each port takes the centred pairs as two arrays x, y of the library (or one column x, with
y = None for the mean), the number of replicates B, and the library's random state. It returns
the B replicates of the correlation (from five sums, by ``iid.correlation``) or of the mean,
where its inputs are, using only the library's own calls. Each eager port writes the B x n
draws to memory; ``inductor_code`` and ``xla_fusions`` show what each compiler keeps of them.

1. ``torch_index``: ``torch.randint`` (int64, or int32 as 1b), a gather, five sums. The
   gather is ``x[i]``; ``gather="select"`` uses ``index_select``, which takes int32 indices
   as they are, while ``x[i]`` first converts them to int64.
2. The same function under ``torch.compile`` (``torch_compiled``); ``inductor_code`` returns
   Inductor's generated code, its number of kernels and its buffers of B x n elements.
3. ``cupy_index``: ``cupy.random.default_rng().integers``, ``take``, sums.
4. ``jax_index``: ``jax.random.randint``, ``take``, sums, under ``jax.jit``; ``xla_fusions``
   counts the fusions of the compiled HLO.
5. The weights form, CASI's resampling vectors (10.29 to 10.31): weights W (B x n), then one
   product W M with M = [1, x, y, x^2, y^2, xy]. ``torch_poisson`` draws W ~ Poisson(1)
   (``torch.poisson``); ``torch_counts`` (5b) counts multinomial draws by ``scatter_add_``.
6. ``scipy_bootstrap``: ``scipy.stats.bootstrap`` on NumPy arrays, or on torch CUDA tensors
   when ``SCIPY_ARRAY_API=1`` was set before SciPy was imported.
7. ``statgpu_bootstrap``: ``statgpu.bootstrap_statistic`` with its torch backend.

``numpy_index`` is the vectorized NumPy form, the CPU baseline of the same three lines.
"""

from __future__ import annotations

import re
from typing import Any

from . import iid
import numpy as np


def numpy_index(x, y, B: int, rng: np.random.Generator):
    """NumPy: ``rng.integers`` (int64), a gather, five sums (or the mean)."""

    i = rng.integers(0, x.shape[0], size=(B, x.shape[0]))
    if y is None:
        return x[i].mean(axis=1)
    return iid.correlation(iid.five_sums(x[i], y[i], np.stack, axis=1), x.shape[0])


def torch_index(x, y, B: int, dtype=None, gather: str = "index"):
    """PyTorch eager: ``torch.randint`` from the global generator, a gather, five sums."""

    import torch

    n = x.shape[0]
    i = torch.randint(0, n, (B, n), device=x.device, dtype=dtype or torch.int64)
    if gather == "select":
        take = lambda v: v.index_select(0, i.reshape(-1)).reshape(B, n)  # noqa: E731
    else:
        take = lambda v: v[i]  # noqa: E731
    if y is None:
        return take(x).mean(1)
    return iid.correlation(iid.five_sums(take(x), take(y), torch.stack, axis=1), n)


_compiled: dict[str, Any] = {}


def torch_compiled():
    """``torch_index`` under ``torch.compile`` (default mode, static shapes)."""

    import torch

    if "torch" not in _compiled:
        _compiled["torch"] = torch.compile(torch_index, dynamic=False)
    return _compiled["torch"]


def inductor_code(x, y, B: int) -> dict:
    """Inductor's generated code for ``torch_compiled()(x, y, B)``, its kernels and buffers.

    A kernel is one ``async_compile`` entry (Triton on CUDA, C++ on the CPU). A buffer is one
    ``empty_strided`` allocation; ``bxn_buffers`` lists those with at least B n elements.
    """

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
    """CuPy: ``rng.integers`` (a ``cupy.random.default_rng``, XORWOW), ``take``, sums."""

    import cupy as cp

    n = x.shape[0]
    i = rng.integers(0, n, size=(B, n))
    if y is None:
        return cp.take(x, i).mean(axis=1)
    return iid.correlation(iid.five_sums(cp.take(x, i), cp.take(y, i), cp.stack, axis=1), n)


def _jax_index(key, x, y, B: int):
    import jax
    import jax.numpy as jnp

    n = x.shape[0]
    i = jax.random.randint(key, (B, n), 0, n)
    if y is None:
        return jnp.take(x, i).mean(axis=1)
    return iid.correlation(iid.five_sums(jnp.take(x, i), jnp.take(y, i), jnp.stack, axis=1), n)


def jax_index():
    """JAX: ``jax.random.randint`` (Threefry), ``take``, five sums, under ``jax.jit``.

    Returns the jitted function f(key, x, y, B), with B static.
    """

    import jax

    if "jax" not in _compiled:
        _compiled["jax"] = jax.jit(_jax_index, static_argnums=3)
    return _compiled["jax"]


def xla_fusions(key, x, y, B: int) -> dict:
    """The compiled HLO of ``jax_index()`` and the fusions and buffers of its entry computation.

    ``fusions`` lists the fusion instructions of the entry computation (each one kernel);
    ``bxn_buffers`` lists the entry instructions with a result of at least B n elements.
    ``entry`` is the entry computation without its metadata.
    """

    text = jax_index().lower(key, x, y, B).compile().as_text()
    entry = text[text.index("ENTRY") :]
    entry = entry[: entry.index("\n}") + 2]
    entry = re.sub(r", metadata=\{[^}]*\}", "", entry)
    entry = re.sub(r", backend_config=.*$", "", entry, flags=re.M)
    lines = [line.strip() for line in entry.splitlines()[1:-1]]
    fusions = [line.split(" = ")[0] for line in lines if " fusion(" in line]
    big = []
    for line in lines:  # each array in the result of an instruction, tuples included
        name, _, rest = line.partition(" = ")
        result = rest.split(" fusion(")[0] if " fusion(" in rest else rest.split(" ")[0]
        for dims in re.findall(r"\w+\[([\d,]+)\]", result):
            if int(np.prod([int(d) for d in dims.split(",")])) >= B * x.shape[0]:
                big.append(name)
    return {"hlo": text, "entry": entry, "fusions": fusions, "bxn_buffers": sorted(set(big))}


def _weights_form(x, y, W):
    """Replicates from weights: one product W M; the first column is the total weight m."""

    import torch

    one = torch.ones_like(x)
    M = torch.stack([one, x] if y is None else [one, x, y, x * x, y * y, x * y], 1)
    P = W @ M
    return iid.statistic(P[:, 1:], P[:, 0])


def torch_poisson(x, y, B: int):
    """The weights form with W ~ Poisson(1) by ``torch.poisson`` (a different bootstrap)."""

    import torch

    return _weights_form(x, y, torch.poisson(torch.ones(B, x.shape[0], device=x.device)))


def torch_counts(x, y, B: int):
    """The weights form with multinomial counts: ``torch.randint`` then ``scatter_add_``."""

    import torch

    n = x.shape[0]
    i = torch.randint(0, n, (B, n), device=x.device)
    ones = torch.ones(B, n, device=x.device)
    return _weights_form(x, y, torch.zeros(B, n, device=x.device).scatter_add_(1, i, ones))


def scipy_bootstrap(x, y, B: int, rng: np.random.Generator, method="BCa", batch=None):
    """``scipy.stats.bootstrap``: paired for the correlation, with the statistic by hand.

    SciPy draws the (B, n) int64 indices on the CPU with ``rng`` and copies them to the
    arrays' device. ``batch`` bounds the replicates per step and the jackknife's rows.
    Returns SciPy's result; its ``bootstrap_distribution`` holds the B replicates.
    """

    from scipy import stats

    stack = np.stack
    if type(x).__module__.startswith("torch"):
        import torch

        stack = torch.stack

    def statistic(*data, axis=-1):
        if len(data) == 1:
            return data[0].mean(axis)
        return iid.correlation(iid.five_sums(*data, stack, axis), data[0].shape[axis])

    data = (x,) if y is None else (x, y)
    return stats.bootstrap(
        data, statistic, n_resamples=B, batch=batch, vectorized=True, paired=y is not None,
        method=method, rng=rng,
    )  # fmt: skip


def statgpu_bootstrap(x, y, B: int, seed: int):
    """``statgpu.bootstrap_statistic``, torch backend: its replicates, a float64 tensor."""

    import statgpu
    import torch

    if y is None:
        return statgpu.bootstrap_statistic(
            lambda s: s.mean(dim=-1), x, n_resamples=B, backend="torch", random_state=seed,
            statistic_hint="mean",
        ).samples  # fmt: skip

    def statistic(a, b):
        return iid.correlation(iid.five_sums(a, b, torch.stack), a.shape[-1])

    return statgpu.bootstrap_statistic(
        statistic, x, y, n_resamples=B, backend="torch", random_state=seed, force_vectorized=True
    ).samples
