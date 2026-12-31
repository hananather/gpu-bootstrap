# GPU Bootstrap

**Statistical resampling on a GPU, formulated as matrix-free weighted sums $T = W\Phi$ (an implicit GEMM) with on-chip weight generation.**

## Motivation

- In practice, we observe a single sample of $n$ observations and want to know how much an estimate would vary if we could collect new data. Resampling methods ([the bootstrap](https://doi.org/10.1214/aos/1176344552), [wild](https://doi.org/10.1214/aos/1176350142) and [multiplier](https://doi.org/10.1214/13-AOS1161) bootstraps, [permutation tests](https://doi.org/10.1214/088342304000000396), and [survey replicate weights](https://doi.org/10.1080/01621459.1988.10478591)) approximate that uncertainty by holding the sample fixed, forming $B$ synthetic copies (**replicates**) through random resampling, reweighting, or permuting, and recomputing the statistic on each one.

- A multi-core CPU finishes a single one-pass scalar statistic (such as a mean or correlation, $O(n)$ arithmetic per replicate) in milliseconds when $n$ and $B$ are small or moderate. The CPU becomes a bottleneck in any of four situations (which also multiply when combined): when both $n$ and $B$ are large, in a Monte Carlo simulation study ($R$ datasets, each bootstrapped $B$ times), for high-dimensional outputs such as multi-domain tables, simultaneous confidence bands, or large parameter vectors ($K \gg 1$), or when each replicate refits a multi-parameter or nonlinear model ($O(np^2)$ linear algebra per iteration).

- In computer architecture terms, a workload is either **memory-bound** (limited by moving bytes between RAM/HBM and the processor) or **compute-bound** (limited by how fast the processor executes arithmetic). Standard resampling code gets stuck as memory-bound because it gathers random indices or stores a $B \times n$ weight matrix in memory, whereas the main reason to use a GPU is its **dense matrix compute throughput** (Tensor Cores, backed by high-bandwidth memory when data stays on device).

- This repository reframes resampling around **matrix-free weighted sums ($T = W\Phi$)**, an [implicit GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) ([General Matrix Multiply](https://doi.org/10.1145/77626.79170), from Level 3 BLAS) that generates random weights on chip in registers, multiplies them against the shared $n$-row data matrix on Tensor Cores, and discards the weights without touching HBM. That single primitive turns memory-bound resampling loops into Tensor Core math for closed-form statistics, wide multi-outcome evaluations, coverage studies, one-step score bootstraps, and exact linear refits, with a roadmap to **fused batched IRLS** for nonlinear iterative refits. Every implementation is checked for numerical accuracy and benchmarked against tuned multi-threaded CPU baselines, including the cases where a CPU is still the better choice.

## Contents

1. [Matrix-Free Weighted Sums: $T = W\Phi$](#1-matrix-free-weighted-sums-t--wphi)
2. [Why Naive GPU Ports Stall: The Memory Hierarchy](#2-why-naive-gpu-ports-stall-the-memory-hierarchy)
3. [Implicit GEMM: Making $W$ on Chip with Philox + Tensor Cores](#3-implicit-gemm-making-w-on-chip-with-philox--tensor-cores)
4. [Scope & Roadmap: From Weighted Sums to Fused Batched IRLS](#4-scope--roadmap-from-weighted-sums-to-fused-batched-irls)
5. [Audited Benchmarks (Where the GPU Wins and Where It Loses)](#5-audited-benchmarks-where-the-gpu-wins-and-where-it-loses)
6. [Numerical & Systems Pitfalls Fixed in `src/gpu_bootstrap/`](#6-numerical--systems-pitfalls-fixed-in-srcgpu_bootstrap)
7. [Quickstart & API](#7-quickstart--api)
8. [Repository Layout & Further Reading](#8-repository-layout--further-reading)

---

## 1. Matrix-Free Weighted Sums: $T = W\Phi$

Every bootstrap resample is a weight vector over the $n$ sample units ([Efron & Hastie, *CASI* §10.3](https://hastie.su.domains/CASI/)). Stacking $B$ replicates gives a $B \times n$ random weight matrix $W$ that **does not depend on the data**.

For any statistic $g$ of weighted sums (a **smooth function of weighted sums** in statistics, or a linear estimating equation solved in one pass), all $B$ replicates reduce to one matrix product followed by an elementwise map:

$$T = W\Phi \quad (B \times n \text{ times } n \times k), \qquad \hat{\theta}^*_b = g(T_b)$$

For sample correlation on centred pairs $(x_i, y_i)$, $\Phi = [1,\; x,\; y,\; x^2,\; y^2,\; xy]$ ($k = 6$), and $g$ maps each row of $T$ to $r^*_b$. For a quantile, $\Phi$ holds indicator columns over the sorted data. **One kernel serves every weighted-sum statistic; the statistic is an input, never a new kernel.**

This single primitive reaches well beyond sample means and correlations. Only the distribution of $W$ and the feature matrix $\Phi$ change:

- **Resampling & variance estimation:** [Poisson(1)](https://doi.org/10.1016/j.cmpb.2006.04.006) (`scheme="poisson"`), [Rademacher ($\pm 1$) wild bootstrap](https://doi.org/10.1016/j.jeconom.2008.08.003) (`scheme="rademacher"`), and [Rao–Wu stratified survey weights](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/1992002/article/14486-eng.pdf) are implemented today; [Bayesian bootstrap](https://doi.org/10.1214/aos/1176345338) ($\mathrm{Exponential}(1)$) and clustered/block weights fit the same interface.
- **One-step (score / multiplier) bootstrap:** Given per-unit score or influence vectors $\psi_i(\hat{\theta}) \in \mathbb{R}^p$ for a fitted nonlinear model, setting $\Phi_{i\cdot} = \psi_i(\hat{\theta})$ computes $B$ asymptotic bootstrap replicates in one $W\Phi$ pass without refitting ([Kline & Santos](https://doi.org/10.1515/2156-6674.1006); [Chernozhukov, Chetverikov & Kato](https://doi.org/10.1214/13-AOS1161)).
- **Exact one-pass linear refits:** Batched weighted least squares (WLS), ridge, and GREG pack $x_i x_i^\top$ and $x_i y_i$ into $\Phi$, form all $B$ normal equations in one matrix product, and finish with $B$ small $p \times p$ solves ([survey.py](src/gpu_bootstrap/survey.py)).
- **Non-bootstrap linear projections:** Permutation / sign-flip tests (Rademacher $W$) and randomized sketching ($SA$ with $S$ generated on chip) reduce to the same multiply.

![Bootstrap replicates as a random weight matrix T = W Phi](docs/figures/gpu-replicate-matrix.png)

<details>
<summary><strong>Index form vs. weight-matrix form: how the two loops map onto warps</strong></summary>

When each replicate draws $n$ indices with replacement via counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) and [Lemire's exact bounded-integer rejection](https://doi.org/10.1145/3230636), one warp of 32 lanes runs one replicate with zero shared-memory conflicts and a 5-step warp shuffle reduction (`__shfl_down_sync`):

![Two loops mapped onto CUDA blocks, warps, and 32 lanes](docs/figures/gpu-two-loops.png)

Because every draw depends solely on its counter `(j // 4, b, stratum, retry)` and key, NumPy, C/OpenMP, Metal, and CUDA generate **bit-identical draws** across all tested configurations (144/144 checks in [v4-check-h100.json](benchmarks/results/v4-check-h100.json)).

</details>

---

## 2. Why Naive GPU Ports Stall: The Memory Hierarchy

A GPU is not a fast CPU: an [H100 SXM5](https://dam-cdn.nvd.orangelogic.com/AssetLink/705n6ur546g0uk43w0117r17n8042d73.pdf) has 132 Streaming Multiprocessors (SMs), 16,896 fp32 lanes, 989.4 TFLOP/s of dense fp16/bf16 Tensor Core throughput, and 3.35 TB/s of HBM3 bandwidth behind a 64 GB/s PCIe Gen5 link (see the GPU chapter of [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/gpus/)).

For a small or moderate scalar bootstrap, a multi-core CPU runs within cache and without saturating memory bandwidth. On a GPU, moving data across the wrong level of the memory hierarchy dominates runtime:

![H100 memory hierarchy and measured bootstrap timings](docs/figures/gpu-memory-hierarchy.png)

- **Never copy a stored $W$ from the host.** At $B = n = 10^4$ in `float64` (800 MB), copying $W$ over PCIe takes **14.4 ms pinned** (97.0 ms pageable), nearly **3× slower than computing the replicate totals on CPU (5.17 ms)** ([benchmark-h100.csv](benchmarks/results/benchmark-h100.csv)).
- **Never materialize $W$ in HBM either.** At $n = 10^4, B = 10^5$ ($10^9$ weights), writing and reading a materialized fp16 $W$ moves 2 GB through HBM (at least 0.60 ms of raw bandwidth before any compute), pushing arithmetic intensity down to 32 FLOP/byte, far below the H100 fp16 Tensor Core [roofline](https://doi.org/10.1145/1498765.1498785) ridge point of 295 FLOP/byte.

<details>
<summary><strong>Inside one H100 SM: why warps hide latency and where the bootstrap instructions run</strong></summary>

An SM hides hundreds of cycles of memory latency by holding up to 64 resident warps across 4 partitions and switching between ready warps in zero cycles (no register save/restore like a CPU context switch; see [Volkov's dissertation on GPU latency hiding](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html)):

![Warp scheduler latency hiding vs CPU context switching](docs/figures/gpu-latency-hiding.png)

Mapping the fused kernel's SM90 SASS instructions ([sass-block-sm90.txt](benchmarks/results/sass-block-sm90.txt)) onto an H100 SM shows why the kernel hits the integer/ALU **instruction-issue** wall before HBM bandwidth or Tensor Core compute:

![One H100 SM showing where the fused bootstrap kernel executes](docs/figures/gpu-h100-sm.png)

</details>

---

## 3. Implicit GEMM: Making $W$ on Chip with Philox + Tensor Cores

In numerical linear algebra, applying an operator $W$ without explicitly forming it in memory is called **matrix-free**; in GPU kernel design, generating one operand's tiles on the fly inside a Tensor Core multiply is called an **implicit GEMM** (the pattern used for convolutions in [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) and extended to multi-stage attention in [FlashAttention](https://arxiv.org/abs/2205.14135)).

[generated.py](src/gpu_bootstrap/generated.py) applies this pattern to $T = W\Phi$: each Triton program generates a `(BB, BN)` tile of $W$ directly in registers/SRAM from counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405), multiplies it against a tile of $\Phi$ on Tensor Cores, and discards $W$:

![Tiled on-chip weight generation and Tensor Core product](docs/figures/gpu-generated-product.png)

- **Arithmetic intensity jumps from 32 to ~9,100 FLOP/byte** because only $\Phi$ ($n \times K$) and the output $T$ ($B \times K$) ever touch HBM.
- **Per-column scaled `float16` `hi`/`lo` split** preserves ~22 mantissa bits while keeping both matrix products on fp16 Tensor Cores (`acc += W @ Phi_hi + W @ Phi_lo`).
- **Built-in ablation modes (`mode=0, 1, 2`)** isolate total runtime vs. Tensor Core products alone vs. PRNG weight generation alone, showing quantitatively that for narrow $K$, **generating random bits (instruction issue), not FLOPs or HBM bandwidth, is the bottleneck**.

---

## 4. Scope & Roadmap: From Weighted Sums to Fused Batched IRLS

Through the lens of estimating equations, **matrix-free weighted sums** cover linear (and one-step linearized) problems in a single pass. Nonlinear estimators refitted to convergence inside every replicate solve weighted estimating equations

$$\sum_{i=1}^n w_{bi}\,\psi(z_i;\,\theta_b) = 0 \qquad (b = 1, \dots, B)$$

via [Iteratively Reweighted Least Squares (IRLS)](https://doi.org/10.1111/j.2517-6161.1984.tb01288.x) or Newton–Raphson, and cannot factor into a single shared $\Phi$ because each replicate's residual and link weight depend on its own iterate $\theta_b^{(t)}$. Extending the same on-chip weight engine to that setting gives **fused batched IRLS** (*weighted M-estimation* in statistics; *IO-aware fused Newton–Raphson* on GPU): computing tiles of $\eta_{bi} = x_i^\top \theta_b^{(t)}$ in SRAM, applying the link/residual and on-chip weight $w_{bi}$, and accumulating all $B$ gradients and $p \times p$ Hessians without writing any $B \times n$ intermediate matrix to HBM, repeated across the sequential Newton steps ([Hyafil & Kung](https://www.eecs.harvard.edu/htk/static/files/Bounds%20on%20the%20speed-up%20of%20parallel%20evaluation%20of%20rec.pdf)).

| Component | Status | Problem Class | GPU Execution Pattern |
| :--- | :---: | :--- | :--- |
| **On-chip weight engine** (`_philox4x32`, `_weight_tile`) | Implemented | `poisson`, `rademacher`, `rao_wu` *(planned: `exponential`, clustered/block)* | Counter-based PRNG in registers; zero HBM reads/writes for $W$ |
| **Matrix-free weighted sums** (*implicit GEMM*, $T = W\Phi$) | Implemented | Means, ratios, correlations, quantiles, WLS/ridge/GREG, permutation tests, sketching, one-step score bootstrap | Single-pass tiled Tensor Core multiply; scales to wide $K$ |
| **Fused batched IRLS** (*weighted M-estimation*) | Planned | Exact refits for logistic/Poisson GLMs, survey calibration/raking ([Deville & Särndal](https://doi.org/10.1080/01621459.1992.10475217)), robust [M-estimators](https://doi.org/10.1214/aoms/1177703732) | Multi-stage SRAM fusion (two matmuls + SFU + $O(p^2)$ Hessian state) + batched Cholesky across Newton steps |
| **Irregular / data-dependent estimators** | Out of scope | Decision trees, random forests, nearest neighbors | Data-dependent branching & scattered gathers (Questions 5–6 in [roofline-guide.md](docs/roofline-guide.md)) |

**Fused batched IRLS does not make matrix-free weighted sums obsolete**, just as [FlashAttention](https://arxiv.org/abs/2205.14135) does not make cuBLAS matrix multiplication obsolete. Closed-form statistics, one-step score bootstraps, wide feature sets ($K = 256\text{–}1024$), and sketching need no Newton iterations, no Special Function Units (`exp`/`sigmoid`), and no $O(p^2)$ Hessian state per replicate. Keeping both primitives on the same Philox weight generator also allows direct comparisons between the fast one-step score bootstrap and exact nonlinear refits under identical random weights $W$.

---

## 5. Audited Benchmarks (Where the GPU Wins and Where It Loses)

All numbers below come from measured runs of the **matrix-free weighted sums** and **fused index** kernels in [benchmarks/results/](benchmarks/results) on H100 SXM5, H200 SXM5, and Apple M4 Pro, compared against **tuned multi-threaded AVX-512 C baselines** (following [Lee et al.'s warning against untuned CPU comparisons](https://doi.org/10.1145/1815961.1816021)). Fused batched IRLS is planned and not yet benchmarked.

### Correlation bootstrap at $10^9$ weights ($n = 10{,}000,\; B = 100{,}000$, H100 SXM5)

| Implementation | Device Time | Whole Call | Notes | Source |
| :--- | :---: | :---: | :--- | :--- |
| CuPy (`integers` + `take`) | 37.92 ms | 38.09 ms | Materializes indices in HBM | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| PyTorch eager (`x[i]`) | 28.54 ms | 28.68 ms | Materializes indices + gather | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| `torch.compile` | 4.05 ms | 4.26 ms | Fuses gather + sum | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| Hand-written CUDA (unrolled index) | **1.59 ms** | 3.69 ms | Single statistic only; same draws | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Implicit GEMM Triton $T = W\Phi$ (7-round Philox)** | **1.80 ms** | - | Any weighted-sum stat; **271 TFLOP/s** at $K=1024$ | [v5-explore-generator-h100.json](benchmarks/results/v5-explore-generator-h100.json) |
| AVX-512 C (16 threads, same draws) | - | 92.21 ms | ~13× whole-call GPU lead at 32 threads (est. from 1.88× Rao–Wu scaling) | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

### End-to-end workloads, bandwidth ablation, and failure modes

| Experiment | Measured Result | Engineering Takeaway | Source |
| :--- | :--- | :--- | :--- |
| **Monte Carlo coverage study** ($R=10^4$ datasets, $n=157, B=2{,}000$, standard/percentile/BCa) | H100 whole call **25.6 ms** (independent) / **8.0 ms** (shared $W$) vs. 16-thread AVX-512 C + NumPy **1.88–2.78 s** (single-core SciPy: 59.4 s extrap.) | **73×** (independent) to **240–340×** (shared $W$, verified identical coverage) whole-call speedup over 16-thread C + NumPy. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv), [v5-explore-study-h100.json](benchmarks/results/v5-explore-study-h100.json) |
| **Batched WLS refit** ($n=10^5, B=1{,}000, p=10$, `float64`) | One-product $[A\mid z] = WZ$ + batched Cholesky: H100 **1.84 ms** (resident) vs. 16-thread NumPy **34.5 ms** (`W M + LU`) / **120–148 ms** (full refit) | **18.7×** over CPU `W M + LU` (**65–80×** full refit) when resident; drops to **2.1×** if $W$ crosses PCIe. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h100-refit-parts.csv](benchmarks/results/benchmark-h100-refit-parts.csv) |
| **Survey Rao–Wu** ($n=10^4, B=10^5$, scalar) | H100 **2.39 ms** vs. 32-thread AVX-512 C **30.62 ms** | **12.8× wall-clock** on a single scalar statistic; against 1-thread scalar C (452.7 ms at $B=10^4$), CPU threading + AVX-512 alone gave **149×** first. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv) |
| **H100 → H200** (1.44× HBM bandwidth, same SMs) | Stored $Wy$: **0.286 → 0.204 ms (1.40×)**; Fused kernel: **2.00 → 2.00 ms (1.00×)** | Proves stored $Wy$ is HBM-bandwidth bound (3.92 TB/s on H200) while the narrow-$K$ fused kernel is **instruction-issue bound on Philox**. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h200.csv](benchmarks/results/benchmark-h200.csv) |
| **Small isolated call** ([kidney](benchmarks/data/kidney.txt), $n=157, B=2{,}000$) | H100 whole call **122 µs** vs. 16-thread AVX-512 C **103 µs** | **A multi-core CPU is already sufficient and wins** (93% of H100 time is fixed PCIe/launch overhead). Resident inputs + [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) drop H100 to **26.4 µs**. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Large-$n$ `float32` accumulation** ($n=10^7$) | Error **9.26×** tolerance (−0.25 SE bias; −0.72 pp BCa/percentile coverage) | Naive `float32` sums silently break coverage at $n=10^7$; compensated or `float64` accumulation is required. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

---

## 6. Numerical & Systems Pitfalls Fixed in `src/gpu_bootstrap/`

An adversarial code and numerical audit of the initial prototype identified three concrete failure modes plus a natural next architectural optimization. All four are now implemented and unit-tested in [generated.py](src/gpu_bootstrap/generated.py) and [test_generated.py](tests/test_generated.py):

1. **Per-column dynamic scaling before `float16` `hi`/`lo` split:** Eliminates `float16` overflow ($|\Phi_{ij}| > 65{,}504$) and subnormal underflow ($|\Phi_{ij}| < 6 \times 10^{-5}$), preserving ~22 mantissa bits across column scales (tested from $10^{-12}$ to $10^{12}$).
2. **2D `uint32` Philox counter `(c0 = q, c1 = b, c2 = 0, c3 = 0)`:** Eliminates 32-bit linear-counter wrap-around when $B \lceil n/8 \rceil > 2^{32}$, supports chunked `row0` execution, and provides a **bit-identical NumPy CPU twin** (`weights_cpu` / `bootstrap_sums_cpu`).
3. **[Neumaier-compensated](https://doi.org/10.1002/zamm.19740540106) `float32` & exact `float64` accumulation:** Defaults to `accumulate="compensated"` across tile steps (added in `float64` at store time so recovered low bits are never truncated) and provides `accumulate="fp64"` for full IEEE-754 double precision.
4. **1-bit Rademacher ([wild bootstrap](https://doi.org/10.1016/j.jeconom.2008.08.003)) weights (`scheme="rademacher"`):** Packs **128 $\pm 1$ weights per Philox4x32 call** (16× fewer PRNG calls than 16-bit Poisson), directly targeting the Philox instruction-issue ceiling identified in the H100/H200 ablation. *(Note: the new `rademacher`, scaling, 2D-counter, and compensated-accumulation paths are unit-tested on CPU and await an H100 benchmark run.)*

---

## 7. Quickstart & API

Works out of the box on CPU (macOS/Linux, NumPy/SciPy only) and dispatches automatically to Triton when given a CUDA `torch.Tensor`.

```bash
pip install -e ".[dev]"        # CPU reference, intervals, C/OpenMP kernels, tests
pip install -e ".[cuda]"       # + PyTorch, Triton, CuPy on NVIDIA GPUs
pytest
```

### Matrix-free weighted sums ($T = W\Phi$)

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

## 8. Repository Layout & Further Reading

- **[docs/roofline-guide.md](docs/roofline-guide.md)**: *Which algorithms gain on a GPU, and how to tell*, a primary-source-cited, 9-question quantitative checklist (Little's law, Brent's bound, roofline ridge points, Tensor Core formats, warp divergence, memory coalescing, PCIe/launch costs, Amdahl's law, instruction issue) applied step-by-step to the bootstrap.
- **[src/gpu_bootstrap/](src/gpu_bootstrap)**
  - [generated.py](src/gpu_bootstrap/generated.py): Implicit GEMM Triton kernel for matrix-free weighted sums ($T = W\Phi$) + bit-identical NumPy CPU twin (`poisson` & `rademacher`, scaled fp16 split, 2D Philox counters, Neumaier/`fp64` accumulation).
  - [philox.py](src/gpu_bootstrap/philox.py) & [seeds.py](src/gpu_bootstrap/seeds.py): Verified Philox4x32-r (Random123 known-answer vectors), Lemire rejection, and deterministic PCG64 streams.
  - [survey.py](src/gpu_bootstrap/survey.py): Stratified Rao–Wu bootstrap and one-product batched WLS refits.
  - [iid.py](src/gpu_bootstrap/iid.py): I.I.D. correlation/mean bootstrap, jackknife, standard/percentile/BCa intervals, and coverage pipelines.
  - [kernels.py](src/gpu_bootstrap/kernels.py): Multi-backend fused index kernels (C/OpenMP/AVX-512, Apple Metal, CUDA/CuPy).
  - [ports.py](src/gpu_bootstrap/ports.py): Fair comparison ports across NumPy, PyTorch eager, `torch.compile`, CuPy, JAX, and SciPy.
- **[benchmarks/results/](benchmarks/results)**: Full raw H100, H200, and Apple M4 Pro CSV/JSON runs, SM90 SASS dumps, Inductor/XLA outputs, and Modal run logs.
- **[tests/](tests)**: Bit-exactness, Random123 vectors, Lemire uniformity, scaling/counter/Neumaier regression tests, SciPy BCa agreement, and optional MPS/CUDA/Triton device tests.

## License

MIT
