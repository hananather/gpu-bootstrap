# GPU Bootstrap

**The bootstrap on a GPU, formulated as one matrix-free product $T = W\Phi$ with on-chip weight generation.**

A bootstrap looks like two nested loops—over $B$ replicates and $n$ observations. Porting those loops naively to a GPU (`torch.randint` + gather) runs 15–20× slower than the hardware allows, and materializing the $B \times n$ replicate weight matrix $W$ in memory loses to copying it over PCIe before a single multiply runs.

This repository approaches statistical resampling from first principles across both **statistics** ([Efron & Hastie, *CASI* Ch. 10–11](https://hastie.su.domains/CASI/); [Rao, Wu & Yue's survey bootstrap](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/1992002/article/14486-eng.pdf)) and **GPU architecture** ([NVIDIA H100](https://dam-cdn.nvd.orangelogic.com/AssetLink/705n6ur546g0uk43w0117r17n8042d73.pdf)/H200 SXM5, Apple M4 Pro, and 32-thread AVX-512 CPU baselines). It combines a clean, testable Python/Triton/CUDA/Metal library with audited hardware measurements, SM90 SASS counts, and a quantitative [roofline guide](docs/roofline-guide.md).

## Contents

1. [The Core Abstraction: $T = W\Phi$](#1-the-core-abstraction-t--wphi)
2. [Why Naive GPU Ports Stall: The Memory Hierarchy](#2-why-naive-gpu-ports-stall-the-memory-hierarchy)
3. [Making $W$ on Chip: Tiled Philox + Tensor Cores](#3-making-w-on-chip-tiled-philox--tensor-cores)
4. [Audited Benchmarks (Where the GPU Wins—and Where It Loses)](#4-audited-benchmarks-where-the-gpu-winsand-where-it-loses)
5. [Numerical & Systems Pitfalls Fixed in `src/gpu_bootstrap/`](#5-numerical--systems-pitfalls-fixed-in-srcgpu_bootstrap)
6. [Quickstart & API](#6-quickstart--api)
7. [Repository Layout & Further Reading](#7-repository-layout--further-reading)

---

## 1. The Core Abstraction: $T = W\Phi$

Every bootstrap resample is a weight vector over the $n$ sample units (as in [Efron & Hastie, *CASI* §10.3](https://hastie.su.domains/CASI/)). Stacking $B$ replicates gives a $B \times n$ random weight matrix $W$ that **does not depend on the data**.

For any statistic $g$ built from weighted sums—means, ratios, variances, correlations, weighted quantiles, or the normal equations of a weighted least-squares refit—all $B$ replicates reduce to a single matrix product followed by an elementwise map:

$$T = W\Phi \quad (B \times n \text{ times } n \times k), \qquad \hat{\theta}^*_b = g(T_b)$$

For sample correlation on centred pairs $(x_i, y_i)$, $\Phi = [1,\; x,\; y,\; x^2,\; y^2,\; xy]$ ($k = 6$), and $g$ maps each row of $T$ to $r^*_b$. For a quantile, $\Phi$ holds indicator columns over the sorted data. **One kernel serves every weighted-sum statistic; the statistic is an input, never a new kernel.**

![Bootstrap replicates as a random weight matrix T = W Phi](docs/figures/gpu-replicate-matrix.png)

<details>
<summary><strong>Index form vs. weight-matrix form: how the two loops map onto warps</strong></summary>

When each replicate draws $n$ indices with replacement via counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) and [Lemire's exact bounded-integer rejection](https://doi.org/10.1145/3230636), one warp of 32 lanes runs one replicate with zero shared-memory conflicts and a 5-step warp shuffle reduction (`__shfl_down_sync`):

![Two loops mapped onto CUDA blocks, warps, and 32 lanes](docs/figures/gpu-two-loops.png)

Because every draw depends solely on its counter `(j // 4, b, stratum, retry)` and key, NumPy, C/OpenMP, Metal, and CUDA generate **bit-identical draws** across all tested configurations (144/144 checks in [v4-check-h100.json](benchmarks/results/v4-check-h100.json)).

</details>

---

## 2. Why Naive GPU Ports Stall: The Memory Hierarchy

A GPU is not a fast CPU: an [H100 SXM5](https://dam-cdn.nvd.orangelogic.com/AssetLink/705n6ur546g0uk43w0117r17n8042d73.pdf) has 132 Streaming Multiprocessors (SMs), 16,896 fp32 lanes, 989.4 TFLOP/s of dense fp16/bf16 Tensor Core throughput, and 3.35 TB/s of HBM3 bandwidth—behind a 64 GB/s PCIe Gen5 link (see the GPU chapter of [How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)).

Moving data across the wrong level of that hierarchy dominates runtime:

![H100 memory hierarchy and measured bootstrap timings](docs/figures/gpu-memory-hierarchy.png)

- **Never copy a stored $W$ from the host.** At $B = n = 10^4$ in `float64` (800 MB), copying $W$ over PCIe takes **14.4 ms pinned** (97.0 ms pageable)—nearly **3× slower than computing the replicate totals on CPU (5.17 ms)** ([benchmark-h100.csv](benchmarks/results/benchmark-h100.csv)).
- **Never materialize $W$ in HBM either.** At $n = 10^4, B = 10^5$ ($10^9$ weights), writing and reading a materialized fp16 $W$ moves 2 GB through HBM (at least 0.60 ms of raw bandwidth before any compute), pushing arithmetic intensity down to 32 FLOP/byte—far below the H100 fp16 Tensor Core [roofline](https://doi.org/10.1145/1498765.1498785) ridge point of 295 FLOP/byte.

<details>
<summary><strong>Inside one H100 SM: why warps hide latency and where the bootstrap instructions run</strong></summary>

An SM hides hundreds of cycles of memory latency by holding up to 64 resident warps across 4 partitions and switching between ready warps in zero cycles (no register save/restore like a CPU context switch—see [Volkov's dissertation on GPU latency hiding](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html)):

![Warp scheduler latency hiding vs CPU context switching](docs/figures/gpu-latency-hiding.png)

Mapping the fused kernel's SM90 SASS instructions ([sass-block-sm90.txt](benchmarks/results/sass-block-sm90.txt)) onto an H100 SM shows why the kernel hits the integer/ALU **instruction-issue** wall before HBM bandwidth or Tensor Core compute:

![One H100 SM showing where the fused bootstrap kernel executes](docs/figures/gpu-h100-sm.png)

</details>

---

## 3. Making $W$ on Chip: Tiled Philox + Tensor Cores

To avoid materializing $W$ in HBM—the same tiling principle behind [FlashAttention](https://arxiv.org/abs/2205.14135)—[generated.py](src/gpu_bootstrap/generated.py) generates each `(BB, BN)` tile of $W$ directly in registers/SRAM from counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) using [Poisson(1) bootstrap weights](https://doi.org/10.1016/j.cmpb.2006.04.006), multiplies it against a tile of $\Phi$ on the Tensor Cores, and discards $W$:

![Tiled on-chip weight generation and Tensor Core product](docs/figures/gpu-generated-product.png)

- **Arithmetic intensity jumps from 32 to ~9,100 FLOP/byte** because only $\Phi$ ($n \times K$) and the output $T$ ($B \times K$) ever touch HBM.
- **Per-column scaled `float16` `hi`/`lo` split** preserves ~22 bits of mantissa while keeping both matrix products on fp16 Tensor Cores (`acc += W @ Phi_hi + W @ Phi_lo`).
- **Built-in ablation modes (`mode=0, 1, 2`)** isolate total runtime vs. Tensor Core products alone vs. PRNG weight generation alone—proving quantitatively that **generating random bits (instruction issue), not FLOPs or HBM bandwidth, is the true bottleneck**.

---

## 4. Audited Benchmarks (Where the GPU Wins—and Where It Loses)

All numbers below come from measured runs in [benchmarks/results/](benchmarks/results) on Modal H100 SXM5, H200 SXM5, and Apple M4 Pro (total Modal spend: \$3.24, logged in [modal-cost.json](benchmarks/results/modal-cost.json)), compared against **fair multi-threaded AVX-512 C baselines**—following [Lee et al.'s warning against untuned CPU comparisons](https://doi.org/10.1145/1815961.1816021).

### Correlation bootstrap at $10^9$ weights ($n = 10{,}000,\; B = 100{,}000$, H100 SXM5)

| Implementation | Device Time | Whole Call | Notes | Source |
| :--- | :---: | :---: | :--- | :--- |
| CuPy (`integers` + `take`) | 37.92 ms | 38.09 ms | Materializes indices in HBM | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| PyTorch eager (`x[i]`) | 28.54 ms | 28.68 ms | Materializes indices + gather | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| `torch.compile` | 4.05 ms | 4.26 ms | Fuses gather + sum | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| Hand-written CUDA (unrolled index) | **1.59 ms** | 3.69 ms | Single statistic only; same draws | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Generic Triton $T = W\Phi$ (7-round Philox)** | **1.80 ms** | — | Any weighted-sum stat; **271 TFLOP/s** at $K=1024$ | [v5-explore-generator-h100.json](benchmarks/results/v5-explore-generator-h100.json) |
| AVX-512 C (16 threads, same draws) | — | 92.21 ms | ~13× whole-call GPU lead at 32 threads | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

### Fair CPU comparison, bandwidth ablation, and failure modes

| Experiment | Measured Result | Engineering Takeaway | Source |
| :--- | :--- | :--- | :--- |
| **Survey Rao–Wu** ($n=10^4, B=10^5$) | H100 **2.39 ms** vs. 32-thread AVX-512 C **30.62 ms** | **12.8× wall-clock**, **2.5–3.1× equal-price**. Against 1-thread scalar C (452.7 ms at $B=10^4$), CPU threading + AVX-512 alone gave **149×** first. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [modal-cost.json](benchmarks/results/modal-cost.json) |
| **H100 → H200** (1.44× HBM bandwidth, same SMs) | Stored $Wy$: **0.286 → 0.204 ms (1.40×)**; Fused kernel: **2.00 → 2.00 ms (1.00×)** | Proves stored $Wy$ is HBM-bandwidth bound (3.92 TB/s on H200) while the fused kernel is **instruction-issue bound on Philox**. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h200.csv](benchmarks/results/benchmark-h200.csv) |
| **Small isolated call** ([kidney](benchmarks/data/kidney.txt), $n=157, B=2{,}000$) | H100 whole call **122 µs** vs. 16-thread AVX-512 C **103 µs** | **GPU loses** (93% fixed PCIe/launch cost). Keeping inputs resident + [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) drops H100 to **26.4 µs**. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Large-$n$ `float32` accumulation** ($n=10^7$) | Error **9.26×** tolerance (−0.25 SE bias; −0.72 pp BCa/percentile coverage) | Naive `float32` sums silently break coverage at $n=10^7$; compensated or `float64` accumulation is required. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Batched WLS refit** ($n=10^5, B=1{,}000, p=10$) | One-product $[A\mid z] = WZ$ + batched Cholesky: **18.7×** (resident) | Drops to **2.1×** if $W$ must be copied across PCIe; refit-heavy workloads pay only when $W$ stays on device. | [benchmark-h100-refit-parts.csv](benchmarks/results/benchmark-h100-refit-parts.csv) |

---

## 5. Numerical & Systems Pitfalls Fixed in `src/gpu_bootstrap/`

An adversarial code and numerical audit of the initial prototype identified three concrete failure modes plus a natural next architectural optimization—all four are now implemented and unit-tested in [generated.py](src/gpu_bootstrap/generated.py) and [test_generated.py](tests/test_generated.py):

1. **Per-column dynamic scaling before `float16` `hi`/`lo` split:** Eliminates `float16` overflow ($|\Phi_{ij}| > 65{,}504$) and subnormal underflow ($|\Phi_{ij}| < 6 \times 10^{-5}$), preserving ~22 mantissa bits across 24+ orders of magnitude.
2. **2D `uint32` Philox counter `(c0 = q, c1 = b, c2 = 0, c3 = 0)`:** Eliminates 32-bit linear-counter wrap-around when $B \lceil n/8 \rceil > 2^{32}$, supports chunked `row0` execution, and provides a **bit-identical NumPy CPU twin** (`weights_cpu` / `bootstrap_sums_cpu`).
3. **[Neumaier-compensated](https://doi.org/10.1002/zamm.19740540106) `float32` & exact `float64` accumulation:** Defaults to `accumulate="compensated"` across tile steps (added in `float64` at store time so recovered low bits are never truncated) and provides `accumulate="fp64"` for full IEEE-754 double precision.
4. **1-bit Rademacher ([wild bootstrap](https://doi.org/10.1016/j.jeconom.2008.08.003)) weights (`scheme="rademacher"`):** Packs **128 $\pm 1$ weights per Philox4x32 call** (16× fewer PRNG calls than 16-bit Poisson), directly targeting the Philox instruction-issue ceiling identified in the H100/H200 ablation.

---

## 6. Quickstart & API

Works out of the box on CPU (macOS/Linux, NumPy/SciPy only) and dispatches automatically to Triton when given a CUDA `torch.Tensor`.

```bash
pip install -e ".[dev]"        # CPU reference, intervals, C/OpenMP kernels, tests
pip install -e ".[cuda]"       # + PyTorch, Triton, CuPy on NVIDIA GPUs
pytest
```

### Generic matrix-free bootstrap ($T = W\Phi$)

```python
import numpy as np
from gpu_bootstrap import bootstrap_sums, iid

pairs = iid.centre(iid.kidney())
x, y = pairs[:, 0], pairs[:, 1]
Phi = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])

# On CPU: exact bit-identical NumPy twin; pass a CUDA torch.Tensor to run the fused Triton kernel
T = bootstrap_sums(Phi, B=10_000, seed=42, scheme="poisson", accumulate="compensated")
m, sx, sy, sxx, syy, sxy = T.T
r_star = (sxy - sx * sy / m) / np.sqrt((sxx - sx**2 / m) * (syy - sy**2 / m))
print(f"Bootstrap SE: {r_star.std(ddof=1):.4f}")

# Wild bootstrap (+/-1 weights, 1 random bit per weight)
T_wild = bootstrap_sums(Phi, B=10_000, seed=42, scheme="rademacher")
```

### Design-based stratified Rao–Wu survey bootstrap & batched WLS refit

```python
import numpy as np
from gpu_bootstrap import StratifiedSample, deviations_reference, stream_key

sample = StratifiedSample.from_strata(
    y=np.array([10.0, 14.0, 12.0, 50.0, 62.0, 55.0]),
    strata=np.array([0, 0, 0, 1, 1, 1]),
    stratum_sizes=np.array([100, 200]),
)
devs = deviations_reference(sample, B=20_000, key=stream_key(0))
print(f"Exact HT var: {sample.exact_variance:.2f} | Bootstrap var: {devs.var(ddof=1):.2f}")
```

---

## 7. Repository Layout & Further Reading

- **[docs/roofline-guide.md](docs/roofline-guide.md)** — *Which algorithms gain on a GPU, and how to tell*: a primary-source-cited, 9-question quantitative checklist (Little's law, Brent's bound, roofline ridge points, Tensor Core formats, warp divergence, memory coalescing, PCIe/launch costs, Amdahl's law, instruction issue) applied step-by-step to the bootstrap.
- **[src/gpu_bootstrap/](src/gpu_bootstrap)**
  - [generated.py](src/gpu_bootstrap/generated.py) — Fused Triton on-chip $T = W\Phi$ kernel + bit-identical NumPy CPU twin (`poisson` & `rademacher`, scaled fp16 split, 2D Philox counters, Neumaier/`fp64` accumulation).
  - [philox.py](src/gpu_bootstrap/philox.py) & [seeds.py](src/gpu_bootstrap/seeds.py) — Verified Philox4x32-r (Random123 known-answer vectors), Lemire rejection, and deterministic PCG64 streams.
  - [survey.py](src/gpu_bootstrap/survey.py) — Stratified Rao–Wu bootstrap and one-product batched WLS refits.
  - [iid.py](src/gpu_bootstrap/iid.py) — I.I.D. correlation/mean bootstrap, jackknife, standard/percentile/BCa intervals, and coverage pipelines.
  - [kernels.py](src/gpu_bootstrap/kernels.py) — Multi-backend fused index kernels (C/OpenMP/AVX-512, Apple Metal, CUDA/CuPy).
  - [ports.py](src/gpu_bootstrap/ports.py) — Fair comparison ports across NumPy, PyTorch eager, `torch.compile`, CuPy, JAX, and SciPy.
- **[benchmarks/results/](benchmarks/results)** — Full raw H100, H200, and Apple M4 Pro CSV/JSON runs, SM90 SASS dumps, Inductor/XLA outputs, and Modal billing records.
- **[tests/](tests)** — Bit-exactness, Random123 vectors, Lemire uniformity, scaling/counter/Neumaier regression tests, SciPy BCa agreement, and optional MPS/CUDA/Triton device tests.

## License

MIT
