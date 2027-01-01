# GPU Bootstrap

**Statistical resampling on a GPU, formulated as matrix-free weighted sums $T = W\Phi$ (an implicit GEMM) with on-chip weight generation.**

## Motivation

- In practice, we observe a single sample of $n$ observations and want to know how much an estimate would vary if we could collect new data. Resampling methods ([the bootstrap](https://doi.org/10.1214/aos/1176344552), [wild](https://doi.org/10.1214/aos/1176350142) and [multiplier](https://doi.org/10.1214/13-AOS1161) bootstraps, [permutation tests](https://doi.org/10.1214/088342304000000396), and [survey replicate weights](https://doi.org/10.1080/01621459.1988.10478591)) approximate that uncertainty by holding the sample fixed, forming $B$ synthetic copies (**replicates**) through random resampling, reweighting, or permuting, and recomputing the statistic on each one.

- A multi-core CPU finishes a single one-pass scalar statistic (such as a mean or correlation, $O(n)$ arithmetic per replicate) in milliseconds when $n$ and $B$ are small or moderate. The CPU becomes a bottleneck in any of four situations (which also compound when combined): when both $n$ and $B$ are large, in a Monte Carlo simulation study ($R$ datasets, each bootstrapped $B$ times), for high-dimensional outputs such as multi-domain tables, simultaneous confidence bands, or large parameter vectors ($K \gg 1$), or when each replicate refits a multi-parameter or nonlinear model ($O(np^2)$ linear algebra per iteration).

- In computer architecture terms, a workload is either **memory-bound** (limited by moving bytes between RAM/HBM and the processor) or **compute-bound** (limited by how fast the processor executes arithmetic). Standard resampling code gets stuck as memory-bound because it either gathers random indices or stores a $B \times n$ matrix of **resampling weights** (explained in [Step 2 below](#step-2-replace-random-indices-with-resampling-weights)) in memory, whereas the main reason to use a GPU is its **dense matrix compute throughput** (Tensor Cores, backed by high-bandwidth memory when data stays on device; see [Section 2](#2-why-naive-gpu-ports-stall-the-memory-hierarchy)).

- This repository reframes resampling around **matrix-free weighted sums ($T = W\Phi$)**, an [implicit GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) ([General Matrix Multiply](https://doi.org/10.1145/77626.79170), from Level 3 BLAS) that generates each tile of resampling weights on chip in registers, multiplies them against the shared $n$-row data matrix on Tensor Cores, and discards them without touching HBM (see [Section 3](#3-implicit-gemm-making-w-on-chip-with-philox-and-tensor-cores)). This formulation turns memory-bound resampling loops into Tensor Core math for closed-form statistics, wide multi-outcome evaluations, coverage studies, one-step score bootstraps, and exact linear refits, with a roadmap to **fused batched IRLS** for nonlinear iterative refits (see [Section 4](#4-scope-and-roadmap-from-weighted-sums-to-fused-batched-irls)). Every implementation is checked for numerical accuracy and benchmarked against tuned multi-threaded CPU baselines, including the cases where a CPU is still the better choice (see [Section 5](#5-audited-benchmarks-where-the-gpu-wins-and-where-it-loses)).

![What resampling does: fixed observed sample to B synthetic replicates and uncertainty spread](docs/figures/resampling-overview.png)

## Contents

1. [How a Bootstrap Runs on a Computer: From Index Loops to Implicit GEMM](#1-how-a-bootstrap-runs-on-a-computer-from-index-loops-to-implicit-gemm)
2. [Why Naive GPU Ports Stall: The Memory Hierarchy](#2-why-naive-gpu-ports-stall-the-memory-hierarchy)
3. [Implicit GEMM: Making $W$ on Chip with Philox and Tensor Cores](#3-implicit-gemm-making-w-on-chip-with-philox-and-tensor-cores)
4. [Scope and Roadmap: From Weighted Sums to Fused Batched IRLS](#4-scope-and-roadmap-from-weighted-sums-to-fused-batched-irls)
5. [Audited Benchmarks (Where the GPU Wins and Where It Loses)](#5-audited-benchmarks-where-the-gpu-wins-and-where-it-loses)
6. [Numerical and Systems Pitfalls Fixed in the Implementation](#6-numerical-and-systems-pitfalls-fixed-in-the-implementation)
7. [Quickstart and API](#7-quickstart-and-api)
8. [Repository Layout and Further Reading](#8-repository-layout-and-further-reading)

---

## 1. How a Bootstrap Runs on a Computer: From Index Loops to Implicit GEMM

To see why a GPU needs a different algorithm for resampling, start from the simplest way to code a bootstrap and fix one hardware bottleneck at a time.

### Step 1: Draw random indices and copy

Standard statistical packages such as [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) (including its experimental Array API GPU path, which still generates `int64` indices on the CPU host) and R's [`boot`](https://cran.r-project.org/package=boot), as well as eager NumPy, PyTorch, and CuPy code, implement the textbook definition directly. Given a fixed sample $x_1, \dots, x_n$, for each replicate $b = 1, \dots, B$:

1. Draw $n$ random integers $j_1, \dots, j_n \in \{1, \dots, n\}$ with replacement from a pseudorandom number generator (PRNG).
2. Gather the selected observations $x_{j_1}, \dots, x_{j_n}$ into a new array.
3. Evaluate the statistic on that copied array.

![Step 1 animation: drawing random indices and copying values from a fixed sample](docs/figures/index-gather-animation.gif)

This works for any black-box function `stat(x)`, which is why general-purpose libraries use it. On modern hardware, however, it creates two bottlenecks. First, looking up $x_{j_k}$ jumps to unpredictable memory addresses instead of reading data in order, which wastes cache lines (our H100 index kernel slowed down 2.6 to 2.8× once $n$ outgrew fast on-chip memory; see Question 6 in [roofline-guide.md](docs/roofline-guide.md)). Second, eager vectorized ports materialize a $B \times n$ integer index array or copied data array in RAM or HBM before computing the statistic, leaving the entire job memory-bound. Modern GPU compilers (`torch.compile` with Inductor and `jax.jit` with XLA) do fuse the gather and sum automatically, cutting eager H100 runtime by 3 to 7× ([Section 5](#5-audited-benchmarks-where-the-gpu-wins-and-where-it-loses)), though they still execute scalar gathers rather than dense matrix math on Tensor Cores.

### Step 2: Replace random indices with resampling weights

Suppose the fixed sample has $n = 4$ observations $[x_1, x_2, x_3, x_4]$, and replicate $b$ draws the four indices $[2, 2, 4, 2]$. Observation 1 was picked zero times, observation 2 three times, observation 3 zero times, and observation 4 once. Summing the resampled values is algebraically identical to taking a weighted sum over the original sample in sequential order:

$$x_2 + x_2 + x_4 + x_2 \;=\; 0 \cdot x_1 + 3 \cdot x_2 + 0 \cdot x_3 + 1 \cdot x_4 \;=\; \sum_{i=1}^4 w_{bi}\,x_i$$

![Random index gathers versus resampling weights on the same 4-element sample](docs/figures/indices-vs-weights.png)

The entries $w_{bi}$ are **resampling weights** ([Efron & Hastie, *CASI* §10.3](https://hastie.su.domains/CASI/)). They are neither raw uniform pseudorandom numbers nor fixed survey design weights $d_i$; they record how each observation enters replicate $b$:

- In Efron's nonparametric bootstrap, $(w_{b1}, \dots, w_{bn}) \sim \mathrm{Multinomial}(n; 1/n, \dots, 1/n)$ counts how many times each observation was drawn.
- In the [Poisson bootstrap](https://doi.org/10.1016/j.cmpb.2006.04.006), each count is drawn independently as $w_{bi} \sim \mathrm{Poisson}(1)$, the large-$n$ limit of the multinomial counts. Google's [streaming Poisson bootstrap](https://research.google/pubs/estimating-uncertainty-for-massive-data-streams/) ([Chamandy et al., 2012](https://pub-tools-public-publication-data.storage.googleapis.com/pdf/43157.pdf)) popularized this exact trick for massive distributed data streams because independent weights require zero coordination across shards.
- In the [wild](https://doi.org/10.1016/j.jeconom.2008.08.003) and [Bayesian](https://doi.org/10.1214/aos/1176345338) bootstraps, $w_{bi}$ is a random multiplier such as $\pm 1$ (Rademacher) or $\mathrm{Exponential}(1)$. In econometrics, high-performance packages like [`boottest`](https://doi.org/10.1177/1536867X19830877) ([Roodman et al., 2019](https://doi.org/10.1177/1536867X19830877)), `WildBootTests.jl`, and `fwildclusterboot` rewrite wild cluster bootstraps into matrix products on multi-threaded CPU BLAS/Julia rather than refitting one replicate at a time.
- In [Rao–Wu survey bootstraps](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/1992002/article/14486-eng.pdf), $w_{bi}$ rescales the fixed design weight $d_i$ by a random stratum-level factor.

Stacking all $B$ weight vectors into a $B \times n$ matrix $W$ (which **does not depend on the data**) and stacking per-observation features into an $n \times K$ matrix $\Phi$ turns every smooth function of weighted sums into one dense matrix multiply followed by an elementwise map:

$$T = W\Phi \quad (B \times n \text{ times } n \times K), \qquad \hat{\theta}^*_b = g(T_b)$$

For sample correlation on centred pairs $(x_i, y_i)$, $\Phi = [1,\; x,\; y,\; x^2,\; y^2,\; xy]$ ($K = 6$), and $g$ maps each row of $T$ to $r^*_b$. For a quantile, $\Phi$ holds indicator columns over the sorted data. Random gathers disappear because every replicate scans $\Phi$ in sequential order. Yet storing $W$ explicitly in RAM or HBM is still memory-bound (measured in [Section 2](#2-why-naive-gpu-ports-stall-the-memory-hierarchy)): at $n = 10^4$ and $B = 10^5$, a `float16` weight matrix $W$ requires 2 GB of memory traffic before a single multiply runs.

<details>
<summary><strong>See the full real-data matrix: kidney correlation ($n = 157$, $B = 2{,}000$)</strong></summary>

![Bootstrap replicates as a random weight matrix T = W Phi](docs/figures/gpu-replicate-matrix.png)

</details>

### Step 3: The fastest classical CPU algorithm (fused streaming with SIMD)

High-performance CPU code avoids storing $W$ completely. It splits the $B$ replicates across CPU cores (OpenMP threads), uses a counter-based PRNG such as [Philox4x32](https://doi.org/10.1145/2063384.2063405), and streams sequentially through the $n$ observations in cache. Each weight $w_{bi}$ is generated on the fly in SIMD (AVX-512) registers, multiplied into the running sums, and immediately discarded.

This fused CPU streaming loop is the baseline we benchmark against in this repository. On 32 threads with AVX-512, it runs **149×** faster than single-threaded scalar C and orders of magnitude faster than `scipy.stats.bootstrap` (see [Section 5](#5-audited-benchmarks-where-the-gpu-wins-and-where-it-loses)).

<details>
<summary><strong>Why a counter-based PRNG (Philox4x32) matters for parallel code</strong></summary>

Classical PRNGs (such as Mersenne Twister or PCG) advance a mutable internal state step by step, so parallel threads must either synchronize or manage separate state streams. A counter-based PRNG like [Philox4x32](https://doi.org/10.1145/2063384.2063405) works like a tiny cryptographic block cipher: given `(replicate b, observation i, seed)`, it hashes the counter directly into four independent 32-bit random integers with zero mutable state. Any CPU thread, GPU warp, or tile schedule can evaluate `(b, i)` in any order and get **bit-identical** draws (verified in 144/144 cross-backend checks in [v4-check-h100.json](benchmarks/results/v4-check-h100.json)).

</details>

### Step 4: Our GPU algorithm (tiled on-chip weights on Tensor Cores)

Porting Step 3 straight to a GPU (assigning one 32-thread warp per replicate to stream through $n$ in registers, which we also implement in CUDA) removes the $B \times n$ HBM traffic and beats eager PyTorch and CuPy by 15 to 24×. Even so, it leaves two things on the table: it runs on scalar CUDA cores instead of **Tensor Cores**, and every new statistic requires a separate hand-written CUDA kernel.

Our **implicit GEMM** kernel ([triton_gemm.py](python/gpu_bootstrap/triton_gemm.py) and its native C11/OpenMP twin [implicit_gemm.c](src/cpu/implicit_gemm.c)) reorganizes Step 3 into small tiles (`BB × BN`, such as `64 × 64`) that fit in on-chip registers and SRAM (detailed in [Section 3](#3-implicit-gemm-making-w-on-chip-with-philox-and-tensor-cores)):

1. Generate one `(BB, BN)` tile of resampling weights $W_{\text{tile}}$ directly in registers using counter-based Philox, so $W$ never touches HBM.
2. Load the matching `(BN, K)` tile of the fixed sample features $\Phi_{\text{tile}}$ once and reuse it across all `BB` replicates in the tile.
3. Multiply $W_{\text{tile}} \Phi_{\text{tile}}$ on Tensor Cores, accumulate into $T$, and discard $W_{\text{tile}}$ before advancing to the next tile along $n$.

![Step 4 animation: implicit GEMM generates weight tiles on chip for Tensor Cores without writing W to HBM](docs/figures/implicit-gemm-animation.gif)

**The same kernel serves every weighted-sum statistic; the statistic is an input ($\Phi$ and $g$), not a new kernel.** Only the distribution of $W$ and the columns of $\Phi$ change across problem classes:

- **Resampling and variance estimation:** `scheme="poisson"`, `scheme="rademacher"`, and Rao–Wu stratified survey weights are implemented today; Bayesian ($\mathrm{Exponential}(1)$) and clustered/block weights fit the same interface.
- **One-step (score / multiplier) bootstrap:** Given per-unit score or influence vectors $\psi_i(\hat{\theta}) \in \mathbb{R}^p$ for a fitted nonlinear model, setting $\Phi_{i\cdot} = \psi_i(\hat{\theta})$ computes $B$ asymptotic bootstrap replicates in one $W\Phi$ pass without refitting ([Kline & Santos](https://doi.org/10.1515/2156-6674.1006); [Chernozhukov, Chetverikov & Kato](https://doi.org/10.1214/13-AOS1161)).
- **Exact one-pass linear refits:** Batched weighted least squares (WLS) and GREG pack $x_i x_i^\top$ and $x_i y_i$ into $\Phi$, form all $B$ normal equations in one matrix product, and finish with $B$ small $p \times p$ solves ([survey.py](python/gpu_bootstrap/survey.py)); ridge regression adds $\lambda I$ to the same $p \times p$ diagonal.
- **Non-bootstrap linear projections:** Permutation and sign-flip tests (Rademacher $W$) and randomized sketching ($SA$ with $S$ generated on chip) reduce to the same product.

<details>
<summary><strong>Warp-level index kernel: how the fused CUDA baseline maps draws onto warps</strong></summary>

When each replicate draws $n$ indices with replacement via counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) and [Lemire's exact bounded-integer rejection](https://doi.org/10.1145/3230636), one warp of 32 lanes runs one replicate with zero shared-memory conflicts and a 5-step warp shuffle reduction (`__shfl_down_sync`):

![Two loops mapped onto CUDA blocks, warps, and 32 lanes](docs/figures/gpu-two-loops.png)

Because every draw depends solely on its counter `(j // 4, b, group, retry)` and key, C/OpenMP, Metal, and CUDA generate **bit-identical draws** across all tested configurations (144/144 i.i.d. CPU/CUDA checks in [v4-check-h100.json](benchmarks/results/v4-check-h100.json), stratified Rao–Wu CPU/CUDA checks in [check-h100.json](benchmarks/results/check-h100.json), and live Apple Metal parity in [test_core.c](tests/test_core.c)).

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

## 3. Implicit GEMM: Making $W$ on Chip with Philox and Tensor Cores

In numerical linear algebra, applying an operator $W$ without explicitly forming it in memory is called **matrix-free**; in GPU kernel design, generating one operand's tiles on the fly inside a Tensor Core multiply is called an **implicit GEMM** (the pattern used for convolutions in [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) and extended to multi-stage attention in [FlashAttention](https://arxiv.org/abs/2205.14135)).

[triton_gemm.py](python/gpu_bootstrap/triton_gemm.py) applies this pattern to $T = W\Phi$: each Triton program generates a `(BB, BN)` tile of $W$ directly in registers/SRAM from counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405), multiplies it against a tile of $\Phi$ on Tensor Cores, and discards $W$:

![Tiled on-chip weight generation and Tensor Core product](docs/figures/gpu-generated-product.png)

- **Arithmetic intensity jumps from 32 to ~9,100 FLOP/byte** because only $\Phi$ ($n \times K$) and the output $T$ ($B \times K$) ever touch HBM.
- **Per-column scaled `float16` `hi`/`lo` split** preserves ~22 mantissa bits while keeping both matrix products on fp16 Tensor Cores (`acc += W @ Phi_hi + W @ Phi_lo`).
- **Hardware ablation ([v5-explore-tune-h100.json](benchmarks/results/v5-explore-tune-h100.json)):** Isolating Tensor Core products alone (0.328 ms) vs. total kernel runtime (2.697 ms at 32-bit Poisson) shows quantitatively that for narrow $K$, **generating random bits (instruction issue), not FLOPs or HBM bandwidth, is the bottleneck**.

---

## 4. Scope and Roadmap: From Weighted Sums to Fused Batched IRLS

Through the lens of estimating equations, **matrix-free weighted sums** cover linear (and one-step linearized) problems in a single pass. Nonlinear estimators refitted to convergence inside every replicate solve weighted estimating equations

$$\sum_{i=1}^n w_{bi}\,\psi(z_i;\,\theta_b) = 0 \qquad (b = 1, \dots, B)$$

via [Iteratively Reweighted Least Squares (IRLS)](https://doi.org/10.1111/j.2517-6161.1984.tb01288.x) or Newton–Raphson, and cannot factor into a single shared $\Phi$ because each replicate's residual and link weight depend on its own iterate $\theta_b^{(t)}$. Extending the same on-chip weight engine to that setting gives **fused batched IRLS** (*weighted M-estimation* in statistics; *IO-aware fused Newton–Raphson* on GPU): computing tiles of $\eta_{bi} = x_i^\top \theta_b^{(t)}$ in SRAM, applying the link/residual and on-chip weight $w_{bi}$, and accumulating all $B$ gradients and $p \times p$ Hessians without writing any $B \times n$ intermediate matrix to HBM, repeated across the sequential Newton steps ([Hyafil & Kung](https://www.eecs.harvard.edu/htk/static/files/Bounds%20on%20the%20speed-up%20of%20parallel%20evaluation%20of%20rec.pdf)).

| Component | Status | Problem Class | GPU Execution Pattern |
| :--- | :---: | :--- | :--- |
| **Philox4x32 on-chip generator** | Implemented | Implicit GEMM weights (`poisson`, `rademacher`) and Lemire index draws (`rao_wu`, `iid_moments`) *(planned: `exponential`, clustered/block)* | Counter-based PRNG in registers; zero HBM reads/writes for $W$ |
| **Matrix-free weighted sums** (*implicit GEMM*, $T = W\Phi$) | Implemented | Means, ratios, correlations, quantiles, WLS/GREG, permutation tests, sketching, one-step score bootstrap | Single-pass tiled Tensor Core multiply; scales to wide $K$ |
| **Fused batched IRLS** (*weighted M-estimation*) | Planned | Exact refits for logistic/Poisson GLMs, survey calibration/raking ([Deville & Särndal](https://doi.org/10.1080/01621459.1992.10475217)), robust [M-estimators](https://doi.org/10.1214/aoms/1177703732) | Multi-stage SRAM fusion (two matmuls + SFU + $O(p^2)$ Hessian state) + batched Cholesky across Newton steps |
| **Irregular / data-dependent estimators** | Out of scope | Decision trees, random forests, nearest neighbors | Data-dependent branching & scattered gathers (Questions 5–6 in [roofline-guide.md](docs/roofline-guide.md)) |

### Backend Support Matrix

| Primitive | C11 / OpenMP / AVX-512 | NVIDIA CUDA (`nvcc`) | Apple Metal (Obj-C) | Triton (CUDA) | NumPy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Implicit GEMM ($T = W\Phi$)** | `src/cpu/implicit_gemm.c` | *planned (`mma.sync`)* | - | `python/.../triton_gemm.py` | - |
| **Stratified Rao–Wu** | `src/cpu/rao_wu.c` | `src/cuda/rao_wu.cu` (+ Graphs) | `src/metal/rao_wu.metal` | - | - |
| **i.i.d. Moments (Multinomial / Poisson)** | `src/cpu/iid.c` | `src/cuda/iid.cu` | - | - | - |
| **Jackknife & Standard / Percentile / BCa CIs** | `src/cpu/stats.c` | - | - | - | - |
| **Batched WLS & GREG Refits** | - | - | - | - | `python/.../survey.py` |

**Fused batched IRLS does not make matrix-free weighted sums obsolete**, just as [FlashAttention](https://arxiv.org/abs/2205.14135) does not make cuBLAS matrix multiplication obsolete. Closed-form statistics, one-step score bootstraps, wide feature sets ($K = 256\text{–}1024$), and sketching need no Newton iterations, no Special Function Units (`exp`/`sigmoid`), and no $O(p^2)$ Hessian state per replicate. Keeping both primitives on the same Philox weight generator also allows direct comparisons between the fast one-step score bootstrap and exact nonlinear refits under identical random weights $W$.

---

## 5. Audited Benchmarks (Where the GPU Wins and Where It Loses)

All numbers below come from measured runs of the **matrix-free weighted sums** and **fused index** kernels in [benchmarks/results/](benchmarks/results) on H100 SXM5, H200 SXM5, and Apple M4 Pro, compared against **tuned multi-threaded AVX-512 C baselines** (following [Lee et al.'s warning against untuned CPU comparisons](https://doi.org/10.1145/1815961.1816021)). Fused batched IRLS is planned and not yet benchmarked.

### Correlation bootstrap at $10^9$ weights ($n = 10{,}000,\; B = 100{,}000$, H100 SXM5)

| Implementation | Device Time | Whole Call | Notes | Source |
| :--- | :---: | :---: | :--- | :--- |
| CuPy (`integers` + `take`) | 37.92 ms | 38.09 ms | Materializes indices in HBM | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| PyTorch eager (`x[i]`) | 28.54 ms | 28.68 ms | Materializes indices + gather | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| `jax.jit` (Threefry + `take`) | - | 9.93 ms | XLA fuses gather + sum | [v4-jax-h100.csv](benchmarks/results/v4-jax-h100.csv) |
| `torch.compile` | 4.05 ms | 4.26 ms | Inductor fuses gather + sum | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| Hand-written CUDA (unrolled index) | **1.59 ms** | 3.69 ms | Single statistic only; same draws | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Implicit GEMM Triton $T = W\Phi$ (7-round Philox)** | **1.80 ms** | - | Any weighted-sum stat (**1.91 ms** at default 10 rounds, uncompensated); **271 TFLOP/s** at $K=1024$ | [v5-explore-generator-h100.json](benchmarks/results/v5-explore-generator-h100.json) |
| AVX-512 C (16 threads, same draws) | - | 92.21 ms | ~13× whole-call GPU lead at 32 threads (est. from 1.88× Rao–Wu scaling) | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

### End-to-end workloads, bandwidth ablation, and failure modes

| Experiment | Measured Result | Engineering Takeaway | Source |
| :--- | :--- | :--- | :--- |
| **Monte Carlo coverage study** ($R=10^4$ datasets, $n=157, B=2{,}000$, standard/percentile/BCa) | H100 whole call **25.6 ms** (independent) / **8.0 ms** (shared $W$) vs. 16-thread AVX-512 C + NumPy **1.88–2.78 s** (single-core SciPy: 59.4 s extrap.) | **73×** (independent) to **240–340×** (shared $W$, verified identical coverage) whole-call speedup over 16-thread C + NumPy. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv), [v5-explore-study-h100.json](benchmarks/results/v5-explore-study-h100.json) |
| **Batched WLS refit** ($n=10^5, B=1{,}000, p=10$, `float64`) | One-product $[A\mid z] = WZ$ + batched Cholesky: H100 **1.84 ms** (resident) vs. 16-thread NumPy **34.5 ms** (`W M + LU`) / **120–148 ms** (full refit) | **18.7×** over CPU `W M + LU` (**65–80×** full refit) when resident; drops to **2.1×** if $W$ crosses PCIe. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h100-refit-parts.csv](benchmarks/results/benchmark-h100-refit-parts.csv) |
| **Survey Rao–Wu** ($n=10^4, B=10^5$, scalar) | H100 **2.39 ms** vs. 32-thread AVX-512 C **30.62 ms** | **12.8× wall-clock** on a single scalar statistic; against 1-thread scalar C (452.7 ms at $B=10^4$), CPU threading + AVX-512 alone gave **149×** first. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv) |
| **H100 → H200** (1.44× HBM bandwidth, same SMs) | Stored $Wy$: **0.286 → 0.204 ms (1.40×)**; Fused kernel: **2.00 → 2.00 ms (1.00×)** | Proves stored $Wy$ is HBM-bandwidth bound (3.92 TB/s on H200) while the narrow-$K$ fused kernel is **instruction-issue bound on Philox**. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h200.csv](benchmarks/results/benchmark-h200.csv) |
| **Small isolated call** ([kidney](benchmarks/data/kidney.txt), $n=157, B=2{,}000$) | H100 whole call **122 µs** vs. 16-thread AVX-512 C **103 µs** | **A multi-core CPU is already sufficient and wins** (93% of H100 time is fixed PCIe/launch overhead). Resident inputs + [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) drop H100 to **26.4 µs**. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |
| **Large-$n$ `float32` accumulation** ($n=10^7$) | Error **9.26×** tolerance (`iid_pairs_plain_global`) / **5.13×** (`iid_pairs_poisson`) | Naive `float32` sums drift well beyond tolerance at $n=10^7$; compensated or `float64` accumulation is required. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

---

## 6. Numerical and Systems Pitfalls Fixed in the Implementation

An adversarial code and numerical audit of the initial prototype identified three concrete failure modes plus a natural next architectural optimization. All four are implemented and unit-tested in [implicit_gemm.c](src/cpu/implicit_gemm.c), [triton_gemm.py](python/gpu_bootstrap/triton_gemm.py), and [test_core.c](tests/test_core.c):

1. **Per-column dynamic scaling before `float16` `hi`/`lo` split:** Eliminates `float16` overflow ($|\Phi_{ij}| > 65{,}504$) and subnormal underflow ($|\Phi_{ij}| < 6 \times 10^{-5}$), preserving ~22 mantissa bits across column scales (tested from $10^{-12}$ to $10^{12}$).
2. **2D `uint32` Philox counter `(c0 = q, c1 = b, c2 = 0, c3 = 0)`:** Eliminates 32-bit linear-counter wrap-around when $B \lceil n/8 \rceil > 2^{32}$, supports chunked `row0` execution, and provides a **bit-identical C11/OpenMP CPU twin** (`gb_weights_cpu` / `gb_implicit_gemm_cpu`).
3. **[Neumaier-compensated](https://doi.org/10.1002/zamm.19740540106) `float32` & exact `float64` accumulation:** `accumulate="auto"` defaults to exact `float64` on CPU and Neumaier-compensated `float32` across tiles on Triton/CUDA (added in `float64` at store time so recovered low bits are never truncated), with `accumulate="fp64"` available on GPU as well.
4. **1-bit Rademacher ([wild bootstrap](https://doi.org/10.1016/j.jeconom.2008.08.003)) weights (`scheme="rademacher"`):** Packs **128 $\pm 1$ weights per Philox4x32 call** (16× fewer PRNG calls than 16-bit Poisson), directly targeting the Philox instruction-issue ceiling identified in the H100/H200 ablation. *(Note: the new `rademacher`, scaling, 2D-counter, and compensated-accumulation paths are unit-tested on CPU and await an H100 benchmark run.)*

---

## 7. Quickstart and API

### Native C / Metal / CUDA (zero Python required)

```bash
make test                 # Build libgpubootstrap and run native C11 (+ Apple Metal on macOS) tests
make bench                # Run native CPU / Metal benchmark CLI
make test USE_CUDA=1      # Compile CUDA kernels with nvcc and run native CUDA + CUDA Graph tests
make bench USE_CUDA=1     # Run native CUDA benchmark CLI
```

All core kernels expose a single C11 header ([include/gpu_bootstrap.h](include/gpu_bootstrap.h)) returning `gb_status_t`:

```c
#include "gpu_bootstrap.h"

/* Matrix-free T = W Phi in C11/OpenMP (pass NULL for default exact fp64 Poisson(1)). */
gb_gemm_opts_t opts = gb_gemm_opts_default();
opts.scheme = GB_WEIGHT_POISSON;
opts.accum = GB_ACCUM_FP64;
gb_status_t st = gb_implicit_gemm_cpu(phi, n, k, B, 42ULL, &opts, out);

/* Stratified Rao-Wu bootstrap on Apple Metal or NVIDIA CUDA (same Philox draws). */
st = gb_metal_rao_wu(ytilde32, offset32, scale32, H, B_u32, 0, k0, k1, 0, 0, out32, NULL, &gpu_ms);
st = gb_cuda_rao_wu(ytilde32, offset32, scale32, H, B_u32, 0, k0, k1, 0,
                    GB_CUDA_RAO_WU_WARP_SHARED, 256, out32, NULL, &gpu_ms);
```

### Thin Python Bindings

With Python 3.11 or later and a C11 compiler, run these commands from the repository root in an active virtual environment. The installation builds the native extension and installs the test dependencies.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The NumPy example below runs `bootstrap_sums` on the CPU. To use the Triton kernel on a supported NVIDIA GPU, install PyTorch and Triton with `python -m pip install -e ".[cuda]"` and pass a CUDA tensor to `bootstrap_sums`.

```python
import numpy as np
import gpu_bootstrap as gb

# Matrix-free weighted sums T = W Phi: C11/OpenMP fp64 on CPU, fused Triton kernel on CUDA tensor
kidney = np.loadtxt("benchmarks/data/kidney.txt", skiprows=1)
pairs = kidney - kidney.mean(axis=0)
x, y = pairs[:, 0], pairs[:, 1]
Phi = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])

T = gb.bootstrap_sums(Phi, B=10_000, seed=42, scheme="poisson")
m, sx, sy, sxx, syy, sxy = T.T
r_star = (sxy - sx * sy / m) / np.sqrt((sxx - sx**2 / m) * (syy - sy**2 / m))
print(f"Bootstrap SE: {r_star.std(ddof=1):.4f}")

# Stratified Rao-Wu bootstrap (dispatches to native C/OpenMP, Apple Metal, or CUDA)
sample = gb.StratifiedSample.from_strata(
    y=np.array([10.0, 14.0, 12.0, 50.0, 62.0, 55.0]),
    strata=np.array([0, 0, 0, 1, 1, 1]),
    stratum_sizes=np.array([100, 200]),
)
devs, _ = gb.rao_wu(sample, B=20_000, seed=42, backend="auto")
print(f"Exact HT var: {sample.exact_variance:.2f} | Bootstrap var: {devs.var(ddof=1):.2f}")
```

---

## 8. Repository Layout and Further Reading

- **[include/](include)**: Public C11 API ([gpu_bootstrap.h](include/gpu_bootstrap.h)) and shared Philox4x32 headers ([philox_cpu.h](include/philox_cpu.h) with 16-lane AVX-512 SIMD + Lemire rejection; [philox_cuda.cuh](include/philox_cuda.cuh) with warp shuffle reduction).
- **[src/](src)**: Native C11, CUDA, and Apple Metal implementations built via [Makefile](Makefile) or [CMakeLists.txt](CMakeLists.txt).
  - [src/cpu/](src/cpu): OpenMP + AVX-512 kernels ([rao_wu.c](src/cpu/rao_wu.c), [iid.c](src/cpu/iid.c)), matrix-free C11/OpenMP implicit GEMM ([implicit_gemm.c](src/cpu/implicit_gemm.c)), exact jackknife and BCa/percentile/standard intervals ([stats.c](src/cpu/stats.c)), and runtime introspection ([runtime.c](src/cpu/runtime.c)).
  - [src/cuda/](src/cuda): CUDA device kernels and native `nvcc` host launchers + CUDA Graph handles ([rao_wu.cu](src/cuda/rao_wu.cu), [iid.cu](src/cuda/iid.cu)).
  - [src/metal/](src/metal): Apple Silicon Metal compute shader ([rao_wu.metal](src/metal/rao_wu.metal)) and native Objective-C Metal runtime host ([metal_host.m](src/metal/metal_host.m), zero PyTorch required).
- **[tests/](tests)**: Zero-Python native test suites ([test_core.c](tests/test_core.c), [test_cuda.cu](tests/test_cuda.cu)) plus thin Python binding and SciPy BCa verification ([test_python_bindings.py](tests/test_python_bindings.py)).
- **[python/gpu_bootstrap/](python/gpu_bootstrap)**: Thin Python wrapper over `libgpubootstrap` ([_lib.py](python/gpu_bootstrap/_lib.py), [__init__.py](python/gpu_bootstrap/__init__.py), [survey.py](python/gpu_bootstrap/survey.py)) and the `@triton.jit` Tensor Core implicit GEMM kernel ([triton_gemm.py](python/gpu_bootstrap/triton_gemm.py)).
- **[benchmarks/](benchmarks)**: Standalone native C/Metal/CUDA benchmark CLIs ([benchmarks/native/](benchmarks/native): [bench_main.c](benchmarks/native/bench_main.c), [bench_cuda.cu](benchmarks/native/bench_cuda.cu)), fair framework comparison ports ([python_ports.py](benchmarks/python_ports.py)), [CASI kidney data](benchmarks/data/kidney.txt), and audited H100, H200, and Apple M4 Pro CSV/JSON/SASS runs in [benchmarks/results/](benchmarks/results).
- **[docs/roofline-guide.md](docs/roofline-guide.md)**: *Which algorithms gain on a GPU, and how to tell*, a primary-source-cited, 9-question quantitative checklist applied step-by-step to the bootstrap.

## License

MIT
