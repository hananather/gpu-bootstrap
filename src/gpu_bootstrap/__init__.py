"""Matrix-free GPU bootstrap: resampling as a tiled matrix product on Tensor Cores.

Public entry points:
- ``bootstrap_sums`` / ``bootstrap_sums_cpu`` / ``weights`` / ``weights_cpu``:
  generic matrix-free ``T = W Phi`` for any statistic of weighted sums (Poisson(1) or
  1-bit Rademacher wild weights, with dynamic fp16 scaling, 2D Philox counters, and
  Neumaier-compensated / fp64 accumulation).
- ``StratifiedSample``, ``deviations_reference``, ``replicate_totals``, ``batched_wls``:
  design-based Rao-Wu stratified survey bootstrap and batched WLS refits.
- ``iid``: i.i.d. correlation/mean bootstrap, jackknife, standard/percentile/BCa intervals.
- ``kernels``: multi-backend C/OpenMP/AVX-512, Apple Metal, and CUDA fused index kernels.
"""

from . import generated, iid, kernels, philox, ports, seeds, survey
from .generated import bootstrap_sums, bootstrap_sums_cpu, weights, weights_cpu
from .philox import draw_indices, philox4x32, seed_to_key, stream_key
from .survey import (
    StratifiedSample,
    batched_wls,
    deviations_reference,
    model_assisted_replicates,
    replicate_totals,
)

__all__ = [
    "generated",
    "iid",
    "kernels",
    "philox",
    "ports",
    "seeds",
    "survey",
    "bootstrap_sums",
    "bootstrap_sums_cpu",
    "weights",
    "weights_cpu",
    "philox4x32",
    "seed_to_key",
    "stream_key",
    "draw_indices",
    "StratifiedSample",
    "deviations_reference",
    "replicate_totals",
    "batched_wls",
    "model_assisted_replicates",
]
