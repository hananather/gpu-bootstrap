"""Matrix-free weighted sums (implicit GEMM) on GPUs with on-chip weight generation.

Public entry points:
- ``bootstrap_sums`` / ``bootstrap_sums_cpu`` / ``weights`` / ``weights_cpu``:
  matrix-free weighted sums ``T = W Phi`` (implicit GEMM on Tensor Cores) for smooth
  functions of weighted sums, one-step score bootstraps, permutation tests, and random
  sketching. Supports Poisson(1) and 1-bit Rademacher wild weights with dynamic fp16
  scaling, 2D Philox counters, and Neumaier-compensated / fp64 accumulation.
- ``StratifiedSample``, ``deviations_reference``, ``replicate_totals``, ``batched_wls``:
  design-based Rao-Wu stratified survey bootstrap and exact one-pass batched WLS refits.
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
