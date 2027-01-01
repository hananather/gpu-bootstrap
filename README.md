# GPU Bootstrap

**High-performance statistical resampling in C11, CUDA, Metal, and Triton, formulated as matrix-free weighted sums $T = W\Phi$ (an implicit GEMM) with on-chip weight generation and constant-memory billion-row streaming.**

> **Interactive Visual Showcase:** Open [docs/index.html](docs/index.html) (GitHub Pages ready from `main` -> `/docs`) for interactive Classical Python vs. `gpu-bootstrap` benchmark tables, an animated memory-tape simulator, a live IEEE-754 `float32` stalling demonstration, and a cross-GPU 5-regime bottleneck explorer.

## Project Summary

- **The problem:** In practice, we observe a single sample of $n$ observations and want to quantify how much an estimate would vary under repeated sampling. Resampling methods ([the bootstrap](https://doi.org/10.1214/aos/1176344552), [wild](https://doi.org/10.1214/aos/1176350142) and [multiplier](https://doi.org/10.1214/13-AOS1161) bootstraps, [permutation tests](https://doi.org/10.1214/088342304000000396), and [survey replicate weights](https://doi.org/10.1080/01621459.1988.10478591)) approximate that uncertainty by holding the sample fixed, forming $B$ synthetic copies (**replicates**) via random resampling or reweighting, and recomputing the statistic on each replicate.
- **When classical Python stalls:** A multi-core CPU finishes a small one-pass scalar statistic in milliseconds. Classical Python (`scipy.stats.bootstrap`, vectorized NumPy, eager PyTorch, CuPy) becomes a bottleneck under four compounding conditions: large $(n, B)$, Monte Carlo coverage studies ($R$ datasets each bootstrapped $B$ times), high-dimensional outputs ($K \gg 1$ features, domains, or simultaneous bands), or per-replicate model refits. At $n = 10^9$ rows and $B = 1{,}000$ replicates, materializing an `int64` index matrix requires **8 TB** of RAM/HBM (instant OOM), and even streaming random gathers `x[idx]` wastes **31 of 32 lanes per 128-byte cache line**.
- **Core architecture:** This library is built as a **native C11, CUDA, and Apple Metal engine** with a thin Python wrapper. Rather than gathering random indices or materializing a $B \times n$ weight matrix $W$, we compute **matrix-free weighted sums** $T = W\Phi$ via an [implicit GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) ([Level 3 BLAS](https://doi.org/10.1145/77626.79170)) that generates tiles of $W$ on chip from counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405), multiplies them against sequential tiles of $\Phi$ on matrix units (NVIDIA Tensor Cores / Apple `simdgroup_matrix` / CPU SIMD), and discards $W$ with **0 bytes of HBM traffic**.
- **What we verified:** Every backend is checked against exact mathematical oracles, bit-exact cross-backend and cross-shard parity, and tuned multi-core SIMD C11 baselines (including the small-$n$ regime where the CPU still wins). Across audited H100/H200 runs, `gpu-bootstrap` reaches **271 TFLOP/s** on wide-$K$ resampling, runs **73× to 340×** faster than 16-thread AVX-512 C + NumPy on 10,000-dataset BCa coverage studies, and on a local Apple M4 Pro achieves **2.45 TFLOP/s** in Metal (`simdgroup_float8x8`) while cutting native CPU runtime **28× to 89×** via multi-ISA SIMD + Apple GCD.

![What resampling does: fixed observed sample to B synthetic replicates and uncertainty spread](docs/figures/resampling-overview.png)

## Contents

1. [From Classical Python Index Loops to Matrix-Free Implicit GEMM](#1-from-classical-python-index-loops-to-matrix-free-implicit-gemm)
2. [Five Hardware Bottleneck Regimes Across Scale](#2-five-hardware-bottleneck-regimes-across-scale)
3. [Billion-Row Streaming, IEEE-754 Precision, and the BLB Question](#3-billion-row-streaming-ieee-754-precision-and-the-blb-question)
4. [System Architecture, Scope, and Roadmap](#4-system-architecture-scope-and-roadmap)
5. [Audited Silicon Benchmarks (H100, H200, and Apple M4 Pro)](#5-audited-silicon-benchmarks-h100-h200-and-apple-m4-pro)
6. [Zero-Cost Verification and Cross-GPU Modeling Harness](#6-zero-cost-verification-and-cross-gpu-modeling-harness)
7. [Quickstart and API](#7-quickstart-and-api)
8. [Repository Layout and Further Reading](#8-repository-layout-and-further-reading)

---

## 1. From Classical Python Index Loops to Matrix-Free Implicit GEMM

To understand where hardware gains actually come from, start from the textbook Python bootstrap and remove one memory-hierarchy bottleneck at a time.

### Step 1: Classical Python draws random indices and copies

Standard Python packages such as [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) (even its experimental Array API path still draws `int64` indices on the host CPU), vectorized NumPy, eager PyTorch, and CuPy implement the definition directly. Given a fixed sample $x_1, \dots, x_n$, for each replicate $b = 1, \dots, B$:

1. Draw $n$ random integers $j_1, \dots, j_n \in \{1, \dots, n\}$ with replacement.
2. Gather the selected observations $x_{j_1}, \dots, x_{j_n}$ into a new array.
3. Evaluate the statistic on that copied array.

![Step 1 animation: drawing random indices and copying values from a fixed sample](docs/figures/index-gather-animation.gif)

This works for any black-box Python callable `stat(x)`, but it creates two hardware walls. First, `x[idx]` reads unpredictable memory addresses: once $n$ outgrows on-chip shared memory or L2 cache, every random 4-byte fetch pulls an entire 128-byte cache line and discards 31 of 32 lanes (our H100 index kernel dropped 2.6× to 2.8× past shared memory; see Question 6 in [docs/roofline-guide.md](docs/roofline-guide.md)). Second, eager frameworks materialize the full $B \times n$ integer index array in RAM or HBM before running a single arithmetic operation. Modern GPU compilers (`torch.compile` via Inductor and `jax.jit` via XLA) fuse the gather and sum to cut eager H100 time by 3× to 7× ([Section 5](#5-audited-silicon-benchmarks-h100-h200-and-apple-m4-pro)), yet they still execute scalar random gathers rather than dense matrix math.

### Step 2: Replace random indices with resampling weights ($T = W\Phi$)

Suppose the fixed sample has $n = 4$ observations $[x_1, x_2, x_3, x_4]$, and replicate $b$ draws the four indices $[2, 2, 4, 2]$. Observation 1 was drawn zero times, observation 2 three times, observation 3 zero times, and observation 4 once. Summing the resampled values is algebraically identical to a sequential weighted sum over the original sample:

$$x_2 + x_2 + x_4 + x_2 \;=\; 0 \cdot x_1 + 3 \cdot x_2 + 0 \cdot x_3 + 1 \cdot x_4 \;=\; \sum_{i=1}^4 w_{bi}\,x_i$$

![Random index gathers versus resampling weights on the same 4-element sample](docs/figures/indices-vs-weights.png)

The entries $w_{bi}$ are **resampling weights** ([Efron & Hastie, *CASI* §10.3](https://hastie.su.domains/CASI/)). They are neither raw uniform PRNG outputs nor fixed survey design weights $d_i$; they encode how each observation enters replicate $b$:

- **Nonparametric / Poisson bootstrap:** Efron's counts follow $(w_{b1}, \dots, w_{bn}) \sim \mathrm{Multinomial}(n; 1/n, \dots, 1/n)$. Its large-$n$ limit is the independent [Poisson(1) bootstrap](https://doi.org/10.1016/j.cmpb.2006.04.006), popularized for massive streams by Google's [streaming Poisson bootstrap](https://research.google/pubs/estimating-uncertainty-for-massive-data-streams/) ([Chamandy et al., 2012](https://pub-tools-public-publication-data.storage.googleapis.com/pdf/43157.pdf)) because independent weights require zero coordination across shards.
- **Wild / multiplier bootstrap:** $w_{bi} \in \{-1, +1\}$ (Rademacher; [Davidson & Flachaire, 2008](https://doi.org/10.1016/j.jeconom.2008.08.003)) or $w_{bi} \sim \mathrm{Exponential}(1)$ ([Bayesian bootstrap](https://doi.org/10.1214/aos/1176345338)). Econometrics libraries such as [`boottest`](https://doi.org/10.1177/1536867X19830877) ([Roodman et al., 2019](https://doi.org/10.1177/1536867X19830877)) use the same matrix-product structure on multi-threaded CPU BLAS.
- **Stratified survey bootstrap:** [Rao-Wu replicate weights](https://www150.statcan.gc.ca/n1/en/pub/12-001-x/1992002/article/14486-eng.pdf) rescale fixed design weights by random stratum-level factors.

Stacking all $B$ weight vectors into a $B \times n$ matrix $W$ (which **does not depend on the data**) and stacking per-observation features into an $n \times K$ matrix $\Phi$ turns every smooth function of weighted sums into one dense matrix multiply followed by an elementwise map:

$$T = W\Phi \quad (B \times n \text{ times } n \times K), \qquad \hat{\theta}^*_b = g(T_b)$$

For sample correlation on centred pairs $(x_i, y_i)$, $\Phi = [1,\; x,\; y,\; x^2,\; y^2,\; xy]$ ($K = 6$) and $g$ maps each row of $T$ to $r^*_b$. Random gathers disappear because every replicate scans $\Phi$ in coalesced sequential order. However, **materializing $W$ in RAM or HBM is still memory-bound**: at $n = 10^4, B = 10^5$, a stored `float16` weight matrix moves 2 GB through HBM (arithmetic intensity 32 FLOP/byte, far below the H100 fp16 Tensor Core ridge point of 295 FLOP/byte), and at $n = 10^9, B = 1{,}000$, even `float16` $W$ requires **2 TB**.

<details>
<summary><strong>See the real-data replicate matrix: kidney correlation ($n = 157$, $B = 2{,}000$)</strong></summary>

![Bootstrap replicates as a random weight matrix T = W Phi](docs/figures/gpu-replicate-matrix.png)

</details>

### Step 3: Tuned classical CPU baseline (fused streaming with SIMD)

Before comparing any GPU kernel against Python, we build the strongest honest CPU baseline: split replicates across all cores (OpenMP on Linux, Apple Grand Central Dispatch on macOS), generate counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) weights inside SIMD registers (16-lane AVX-512, 8-lane AVX2, or 4-lane ARM64 NEON), and accumulate into L1-tiled `float64` sums without ever writing $W$ to RAM. On 32 x86 threads with AVX-512, this runs **149×** faster than single-threaded scalar C; on a 14-core Apple M4 Pro, adding NEON + GCD + cache tiling cut CPU runtime **28× to 89×** ([Section 5](#5-audited-silicon-benchmarks-h100-h200-and-apple-m4-pro)).

### Step 4: Matrix-free implicit GEMM on GPU matrix units

Our primary kernel ([triton_gemm.py](python/gpu_bootstrap/triton_gemm.py), portable native CUDA [implicit_gemm.cu](src/cuda/implicit_gemm.cu), Apple Metal [implicit_gemm.metal](src/metal/implicit_gemm.metal), and bit-exact C11 twin [implicit_gemm.c](src/cpu/implicit_gemm.c)) applies the [implicit GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) pattern to $T = W\Phi$:

1. Generate one `(BB, BN)` tile of $W_{\text{tile}}$ directly in registers using a 2D `uint32` Philox counter `(q, b, 0, 0)`, writing **0 bytes of $W$** to HBM.
2. Stream the matching `(BN, KB)` tile of $\Phi_{\text{tile}}$ via coalesced 128-byte reads and reuse it across all `BB` replicates (and reuse $W_{\text{tile}}$ across multiple `K` strips when $K > K_B$).
3. Multiply $W_{\text{tile}}\Phi_{\text{tile}}$ on Tensor Cores (`fp16` dynamically scaled `hi`/`lo` split) or Apple `simdgroup_float8x8` units, accumulate with Neumaier compensation or `float64`, and discard $W_{\text{tile}}$.

![Step 4 animation: implicit GEMM generates weight tiles on chip for Tensor Cores without writing W to HBM](docs/figures/implicit-gemm-animation.gif)

Arithmetic intensity jumps from **32 FLOP/byte** (materialized $W$) to **~9,100 FLOP/byte** because only $\Phi$ and the small output $T$ ever cross HBM. **One kernel serves every weighted-sum estimator**; changing the statistical problem changes only $\Phi$ and $g$:

- **Closed-form & multi-domain statistics:** Means, ratios, variances, correlations, indicator-column quantiles, and simultaneous confidence bands.
- **One-step (score / multiplier) bootstrap:** Setting $\Phi_{i\cdot} = \psi_i(\hat{\theta}) \in \mathbb{R}^p$ computes $B$ asymptotic replicates for nonlinear models in one $W\Phi$ pass without iterative refitting ([Kline & Santos, 2012](https://doi.org/10.1515/2156-6674.1006); [Chernozhukov, Chetverikov & Kato, 2013](https://doi.org/10.1214/13-AOS1161)).
- **Exact one-pass linear refits:** Batched weighted least squares (WLS), ridge regression, and GREG pack $x_i x_i^\top$ and $x_i y_i$ into $\Phi$, form all $B$ normal equations in one matrix product, and finish with $B$ small $p \times p$ Cholesky solves ([survey.py](python/gpu_bootstrap/survey.py)).

![Tiled on-chip weight generation and Tensor Core product](docs/figures/gpu-generated-product.png)

<details>
<summary><strong>Why counter-based Philox4x32 keeps every backend bit-identical (and how the warp-level index baseline works)</strong></summary>

Unlike mutable-state PRNGs (Mersenne Twister, PCG), counter-based [Philox4x32](https://doi.org/10.1145/2063384.2063405) hashes `(tile_q, replicate_b, 0, 0)` directly into four independent `uint32` words. Any CPU thread, SIMD lane, Metal threadgroup, CUDA warp, or billion-row shard schedule evaluates `(q, b)` independently and obtains **bit-identical weights** (verified in Gate 2 of [benchmarks/verify_suite.py](benchmarks/verify_suite.py) and 144/144 CPU/CUDA checks in [v4-check-h100.json](benchmarks/results/v4-check-h100.json)).

For exact multinomial and stratified Rao-Wu draws, our fused CUDA baseline maps one warp of 32 lanes per replicate using [Lemire's exact bounded-integer rejection](https://doi.org/10.1145/3230636) and a 5-step warp shuffle reduction:

![Two loops mapped onto CUDA blocks, warps, and 32 lanes](docs/figures/gpu-two-loops.png)

</details>

---

## 2. Five Hardware Bottleneck Regimes Across Scale

A central thesis finding is that **"accelerating the bootstrap on a GPU" does not hit a single bottleneck.** As $(n, B, K)$ scale from $n = 157$ to $n = 10^9$, five distinct hardware limits take turns binding runtime (following the [Roofline model](https://doi.org/10.1145/1498765.1498785), [Volkov's latency-hiding model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html), and the GPU chapter of [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/gpus/)). See the interactive $(n, B, K, \text{GPU})$ explorer in [docs/index.html](docs/index.html#regimes) to sweep these boundaries live.

![H100 memory hierarchy and measured bootstrap timings](docs/figures/gpu-memory-hierarchy.png)

| Regime | Scale Example | Dominant Hardware Limit | Measured Evidence & Mitigation |
| :--- | :--- | :--- | :--- |
| **1. Small isolated call** | $n = 157, B = 2{,}000$ ([kidney](benchmarks/data/kidney.txt)) | PCIe copy + kernel launch overhead (< 1 GPU wave) | **Tuned multi-core CPU wins:** 103 µs (16t AVX-512 C) vs. 122 µs H100 whole call (93% fixed overhead). Resident inputs + [CUDA Graph](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) drop H100 to 26.4 µs. |
| **2. Large-$n$ random index gather** | $n \ge 10^5$, random `x[idx]` | 32× cache-line waste + L2/HBM random latency | H100 index kernel drops 2.6× to 2.8× once $n$ exceeds SMEM. Eliminated by switching to sequential $T = W\Phi$. |
| **3. HBM-resident, narrow $K$** | $n = 10^4\text{–}10^7, K \le 16$ | **Integer instruction issue** (weight unpacking + CDF search + Philox) | H100 -> H200 (+44% HBM BW) gave **1.40×** on stored $Wy$ but **1.00×** on fused kernels. Measured H100 ablation at $10^9$ weights ($K=16$, 1.91 ms): **19% Philox (0.37 ms), 62% unpack/CDF/layout (1.19 ms), 19% Tensor Cores (0.35 ms)**. Addressed by 1-bit Rademacher (128 weights/Philox call, 16× fewer PRNG calls) and 16-bit 3-step binary search. |
| **4. HBM-resident, wide $K$** | $K = 64\text{–}1024$ (tables, WLS, score) | **Tensor Core FLOPs** | On-chip $W_{\text{tile}}$ cost amortizes over $K$: H100 climbs from 34.6 TFLOP/s ($K=16$) to **271.1 TFLOP/s** ($K=1024$). Reusing one $W_{\text{tile}}$ across adjacent `K` strips cuts duplicate weight generation in half. |
| **5. Out-of-core ($n = 10^9$, wide $\Phi > \text{HBM}$)** | $n = 10^9, K = 6\text{–}64$ ($\Phi$ = 24 to 256 GB) | **PCIe / Host-RAM streaming bandwidth** (55.5 GB/s pinned Gen5) | **Shard-outer double-buffered streaming:** $T = \sum_{s=1}^S W^{(s)}\Phi^{(s)}$. At $K = 6$ (24 GB `fp32`), 0.44 s PCIe transfer hides completely behind ~1.9 s GPU compute; at $K = 64$ (238 GB), PCIe streaming dominates (~4.7 s projected on H100). |

<details>
<summary><strong>Deep dive: PCIe cost, warp latency hiding, and SM90 SASS mapping</strong></summary>

- **Never copy stored $W$ over PCIe:** At $B = n = 10^4$ in `float64` (800 MB), pinned H2D copy took **14.4 ms** (97.0 ms pageable), nearly 3× slower than computing the entire bootstrap on CPU (5.17 ms; [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv)).
- **Why narrow-$K$ kernels hit instruction issue:** An H100 SM hides memory latency by zero-cycle switching across up to 64 resident warps across 4 schedulers, but integer `IMAD`/unpack instructions execute at half the fp32 issue rate ([sass-block-sm90.txt](benchmarks/results/sass-block-sm90.txt), [v4-sass-sm90.txt](benchmarks/results/v4-sass-sm90.txt)).

![Warp scheduler latency hiding vs CPU context switching](docs/figures/gpu-latency-hiding.png)

![One H100 SM showing where the fused bootstrap kernel executes](docs/figures/gpu-h100-sm.png)

</details>

---

## 3. Billion-Row Streaming, IEEE-754 Precision, and the BLB Question

Scaling to $n = 10^9$ observations ($10^{12}$ resampled weights at $B = 1{,}000$) breaks both memory capacity and naive floating-point arithmetic, and raises an immediate statistical question.

### Shard-additive streaming and trivial multi-GPU scaling

Because $T = W\Phi$ is linearly additive along the observation axis and our 2D Philox counter `(col0 / step + q, row0 + b, 0, 0)` is stateless across shards (for any shard boundary `col0 % 128 == 0`), we partition $n = 10^9$ into HBM-sized shards $\Phi^{(1)}, \dots, \Phi^{(S)}$:

$$T \;=\; W\Phi \;=\; \sum_{s=1}^S W^{(s)}\Phi^{(s)}$$

Every shard streams over PCIe **once**, computes all $B$ replicates' partial sums $T^{(s)}$ on GPU while double-buffered `cudaMemcpyAsync` transfers shard $s+1$ on a second stream ([src/cuda/implicit_gemm.cu](src/cuda/implicit_gemm.cu)), and merges $T^{(s)}$ into a single `float64` output accumulator (`accumulate_into_out = 1`). Peak GPU VRAM stays constant (~130 MB regardless of $n$). Across $G$ GPUs, each GPU processes $n/G$ rows with **zero communication during resampling** and a single final `AllReduce` of $B \times K$ doubles (only 128 KB for $B = 1{,}000, K = 16$).

### Why naive `float32` freezes at $2^{24}$ (1.7% of a billion rows)

IEEE-754 `float32` has a 24-bit mantissa ($2^{24} = 16{,}777{,}216$). At that threshold, unit-in-the-last-place (`ULP`) jumps to `2.0`, so **`float32(16777216.0) + float32(1.0) == float32(16777216.0)`**. A naive `float32` accumulator silently drops the remaining **98.3%** of a billion-row dataset (and already failed by **9.26× tolerance** at $n = 10^7$ in our audited H100 run [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv)). You can scrub this freeze live in [docs/index.html](docs/index.html#fp32-bug).

Our fix solves three numerical pitfalls simultaneously (unit-tested in [tests/test_core.c](tests/test_core.c) and Gate 1/4 of [benchmarks/verify_suite.py](benchmarks/verify_suite.py)):

1. **Per-column dynamic scaling before `float16` `hi`/`lo` split:** Prevents `float16` overflow ($|\Phi_{ij}| > 65{,}504$) and subnormal underflow ($|\Phi_{ij}| < 6 \times 10^{-5}$), preserving ~22 mantissa bits across scales from $10^{-12}$ to $10^{12}$.
2. **Tile-level [Neumaier compensation](https://doi.org/10.1002/zamm.19740540106) + `float64` shard accumulation:** Recovers low-order rounding bits at every tile boundary on GPU and merges across shards in exact IEEE-754 `float64`, crossing the $2^{24}$ wall with zero dropped observations (Gate 4 verified on $n = 33{,}554{,}432$ rows on Metal: `mean(T) = 33,556,033.8` vs. exact `33,554,432.0`, `rel = 4.77e-5`, `z = 1.35` MC SEs).
3. **Bit-exact 2D `uint32` counters:** Eliminates 32-bit linear-counter wrap-around when $B\lceil n/8\rceil > 2^{32}$ and guarantees `unsharded == sharded` bit-for-bit across `poisson16`, `poisson32`, and `rademacher`.

### Statistical perspective: why full-$n$ streaming vs. Bag of Little Bootstraps (BLB)?

A natural methodological question at $n = 10^9$ is: *why run a full-$n$ bootstrap instead of the [Bag of Little Bootstraps (BLB; Kleiner et al., 2014)](https://doi.org/10.1111/rssb.12050) or $m$-out-of-$n$ subsampling?*

- For a single global smooth statistic on homogeneous i.i.d. data, BLB is asymptotically consistent and computationally much cheaper ($O(s \cdot n^\gamma)$ unique units per subsample, $\gamma \in [0.6, 0.8]$).
- Full-$n$ streaming $T = W\Phi$ remains necessary in three common regimes: (1) **rare subgroups, fine strata, or heavy-tailed finite populations** where subsamples of size $n^\gamma$ miss rare units or induce severe finite-sample bias; (2) workflows that need **zero subsample-size tuning parameter $\gamma$** and exact finite-sample parity with the full-sample bootstrap; and (3) **accelerating BLB itself**, since BLB's inner loop draws $B$ multinomial weight vectors of total mass $n$ over each $n^\gamma$-row subset, which executes on the exact same matrix-free $T = W\Phi$ kernel.

---

## 4. System Architecture, Scope, and Roadmap

`gpu-bootstrap` is structured as a **zero-Python native C11 / CUDA / Metal library** (`libgpubootstrap`) with a thin `ctypes` Python wrapper and an optional Triton Tensor Core backend.

- **Primary primitive (`T = W Phi`):** Matrix-free implicit GEMM across all four compute backends (CPU SIMD, Apple Metal `simdgroup_matrix`, portable CUDA WMMA `sm_75+`, and Triton).
- **Random-gather baseline (`rao_wu`, `iid_moments`):** Fused warp/simdgroup-per-replicate Lemire index kernels retained for exact multinomial/stratified Rao-Wu resampling and as a controlled baseline showing where random gathers stall past on-chip memory.
- **Planned next primitive (Fused Batched IRLS):** Nonlinear estimators refitted to convergence inside every replicate solve weighted estimating equations $\sum_{i=1}^n w_{bi}\psi(z_i;\theta_b) = 0$ via [IRLS](https://doi.org/10.1111/j.2517-6161.1984.tb01288.x) or Newton-Raphson. Because residuals depend on each replicate's iterate $\theta_b^{(t)}$, they cannot factor into a single shared $\Phi$ and instead require [FlashAttention](https://arxiv.org/abs/2205.14135)-style SRAM fusion across sequential Newton steps ([Hyafil & Kung, 1975](https://www.eecs.harvard.edu/htk/static/files/Bounds%20on%20the%20speed-up%20of%20parallel%20evaluation%20of%20rec.pdf)). Just as FlashAttention does not make cuBLAS GEMM obsolete, fused batched IRLS complements rather than replaces single-pass $T = W\Phi$.

### Backend Support Matrix

| Primitive | C11 + OpenMP/GCD + AVX-512/AVX2/NEON | Apple Metal (Obj-C) | NVIDIA CUDA (`nvcc`, `sm_75+`) | Triton (CUDA) |
| :--- | :---: | :---: | :---: | :---: |
| **Implicit GEMM ($T = W\Phi$, sharded)** | `src/cpu/implicit_gemm.c` (L1-tiled, `fp64`) | `src/metal/implicit_gemm.metal` (`simdgroup_float8x8`) | `src/cuda/implicit_gemm.cu` (WMMA + 2-stream async) | `python/.../triton_gemm.py` (autotuned, `W_tile` reuse) |
| **Stratified Rao-Wu (Lemire exact)** | `src/cpu/rao_wu.c` | `src/metal/rao_wu.metal` (unrolled + resident handle) | `src/cuda/rao_wu.cu` (unrolled + CUDA Graphs) | - |
| **i.i.d. Moments (Multinomial / Poisson)** | `src/cpu/iid.c` | - | `src/cuda/iid.cu` (unrolled + 16-bit 8-rep/warp) | - |
| **Jackknife & Std / Pct / BCa CIs** | `src/cpu/stats.c` ($O(B)$ Quickselect) | - | - | - |
| **Batched WLS & GREG Refits** | via `T = W Phi` + `survey.py` | via `T = W Phi` + `survey.py` | via `T = W Phi` + `survey.py` | via `T = W Phi` + `survey.py` |
| **Fused Batched IRLS (GLMs / Raking)** | *planned* | *planned* | *planned* | *planned* |

---

## 5. Audited Silicon Benchmarks (H100, H200, and Apple M4 Pro)

Every number below is **measured on real silicon** (zero synthetic extrapolations in tables, following [Lee et al.'s warning against untuned CPU comparisons](https://doi.org/10.1145/1815961.1816021)). Full CSVs, manifests, and SM90 SASS listings are cataloged in [benchmarks/results/README.md](benchmarks/results/README.md), with interactive suite tabs in [docs/index.html](docs/index.html#benchmarks).

### A. NVIDIA H100 SXM5 & H200 SXM5 (Audited Runs)

| Workload | Classical Python / Baseline | `gpu-bootstrap` | Speedup & Bottleneck Takeaway | Source |
| :--- | :--- | :--- | :--- | :--- |
| **Correlation ($10^9$ weights, $n=10^4, B=10^5$)** | CuPy **38.09 ms**, PyTorch eager **28.68 ms**, `jax.jit` **9.93 ms**, `torch.compile` **4.26 ms**, 16t AVX-512 C **92.21 ms** | Triton $T=W\Phi$: **1.80 ms** (7r) / **1.91 ms** (10r); hand-written CUDA: **1.59 ms** dev (**3.69 ms** whole call) | **21× vs. CuPy**, **16× vs. PyTorch eager**, **5.5× vs. JAX**, **2.2× vs. `torch.compile`**, **~13× vs. 32t AVX-512 C**. Scales to **271.1 TFLOP/s** at $K=1024$. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv), [v4-jax-h100.csv](benchmarks/results/v4-jax-h100.csv), [v5-explore-generator-h100.json](benchmarks/results/v5-explore-generator-h100.json) |
| **Monte Carlo BCa study ($R=10^4, n=157, B=2{,}000$)** | 16t AVX-512 C + NumPy **1.88 to 2.78 s** (1-core SciPy: **59.4 s** extrap.) | H100 whole call **25.6 ms** (indep. $W$) / **8.0 ms** (shared $W$) | **73×** (indep.) to **240–340×** (shared $W$, verified identical 95.0% coverage across 20 seeds) whole-call speedup over tuned 16-thread C. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv), [v5-explore-study-h100.json](benchmarks/results/v5-explore-study-h100.json) |
| **Batched WLS refit ($n=10^5, B=1{,}000, p=10$, `fp64`)** | 16t NumPy `W M + LU` **34.5 ms** (full refit **120 to 148 ms**) | H100 one-product + batched Cholesky **1.84 ms** (resident) | **18.7×** over CPU `W M + LU` (**65–80×** full refit) when resident; drops to **2.1×** if $W$ crosses PCIe. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h100-refit-parts.csv](benchmarks/results/benchmark-h100-refit-parts.csv) |
| **H100 -> H200 bandwidth ablation (+44% HBM BW)** | Stored $Wy$: **0.286 -> 0.204 ms (1.40×)** | Fused Rao-Wu: **2.00 -> 2.00 ms (1.00×)** | Confirms stored $Wy$ is HBM-bound (3.92 TB/s on H200) while narrow-$K$ fused kernels are **SM instruction-issue bound**. | [benchmark-h100.csv](benchmarks/results/benchmark-h100.csv), [benchmark-h200.csv](benchmarks/results/benchmark-h200.csv) |
| **Honest counterexample: tiny isolated call ($n=157, B=2{,}000$)** | 16t AVX-512 C **103 µs** (CuPy 485 µs, PyTorch 225 µs, `torch.compile` 152 µs) | H100 whole call **122 µs** (resident + CUDA Graph: **26.4 µs**) | **Multi-core CPU wins whole call by 1.19×** because 93% of H100 time is fixed PCIe + launch latency. | [v4-bench-h100.csv](benchmarks/results/v4-bench-h100.csv) |

### B. Local Apple M4 Pro (14-Core CPU + 20-Core Metal GPU, Unified Memory)

Measured directly via `make bench` (`./build/bench_cpu`) and `benchmarks/verify_suite.py --quick --compare-python` on the current repository tree:

| Benchmark | Classical Python / Previous Baseline | Current `gpu-bootstrap` (CPU NEON+GCD) | Current `gpu-bootstrap` (Apple Metal) |
| :--- | :--- | :--- | :--- |
| **i.i.d. mean ($n=157, B=2{,}000$)** | `scipy` **0.936 ms** \| NumPy **0.781 ms** \| PyTorch MPS **0.451 ms** | **0.137 ms** (**6.8×** vs. SciPy; beats Metal at tiny $n$) | **0.188 ms** (launch overhead dominates) |
| **i.i.d. mean ($n=10^4, B=2{,}000$)** | `scipy` **50.29 ms** \| NumPy **51.50 ms** \| PyTorch MPS **4.68 ms** | **2.11 ms** (**23.8×** vs. SciPy) | **0.609 ms** (**82.6×** vs. SciPy, **7.7×** vs. PyTorch MPS) |
| **Stratified Rao-Wu ($n=10^4, H=20, B=10^4$)** | Scalar C (1t): **241 ms** (before GCD/NEON) | **8.53 ms** (**11.7 Gd/s**, **28×** speedup; NEON 2.4× faster than GCD scalar) | **2.06 ms** (**48.5 Gd/s**, resident Metal handle) |
| **$T = W\Phi$ ($n=16{,}384, K=8, B=1{,}024$)** | Single-core naive C: **80.0 ms** (P16) / **65.6 ms** (Rad) | **1.38 ms** P16 (**195 GF/s**, **58×**) \| **0.74 ms** Rad (**365 GF/s**, **89×**) | **0.58 ms** P16 (**462 GF/s**) \| **0.45 ms** Rad (**602 GF/s**) |
| **$T = W\Phi$ ($n=65{,}536, K=32, B=2{,}048$)** | Classical Python `B x n` materialized | **24.46 ms** P16 (**351 GF/s**) \| **19.26 ms** Rad (**446 GF/s**) | **4.39 ms** P16 (**1.96 TF/s**) \| **3.50 ms** Rad (**2.45 TF/s** `simdgroup_float8x8`) |
| **Streaming $n = 33.55\text{M}, B = 128$** | Classical Python (`B x n` int64): **32 GB** | Sharded `col0` streaming in `fp64` | **1.325 s** (**3.24 Gweights/s**), **647 MB peak RSS**, `z = 1.35` MC SEs |
| **Large-$n$ memory ceiling ($n=10^9, B=1{,}000$)** | SciPy / NumPy / PyTorch (`B x n` int64): **OOM (7,451 GiB)** | Constant-RAM `col0` shard stream (~8 MB/shard) | Constant-VRAM `col0` shard stream (~130 MB) |

---

## 6. Zero-Cost Verification and Cross-GPU Modeling Harness

Before spending GPU cluster budget on new architectures, every kernel change passes a three-part zero-cost verification harness (following NVIDIA CUTLASS / Triton CI engineering practice):

1. **Four-Gate Anti-Cheat Oracle Suite ([benchmarks/verify_suite.py](benchmarks/verify_suite.py)):**
   - *Gate 1:* Exact Rao-Wu design variance oracle, i.i.d. correlation asymptotic SE oracle, and literal proof of IEEE-754 `float32` stalling (`16777216.0f + 1.0f == 16777216.0f`) vs. zero-error Neumaier + `float64` recovery.
   - *Gate 2:* Bit-exact shard-invariance verification (`unsharded` vs. `col0 % 128 == 0` shards) across `poisson16`, `poisson32`, and `rademacher` on every active backend (CPU, Metal, CUDA, Triton).
   - *Gate 3:* Live Classical Python (`scipy`, NumPy, PyTorch, CuPy, JAX) vs. `gpu-bootstrap` timings with SE checks and analytical OOM reporting.
   - *Gate 4:* Constant-memory streaming oracle (`--quick` runs $n = 33{,}554{,}432$ past the $2^{24}$ barrier in ~1.3 s; `--billion` streams all $n = 10^9$ rows).
2. **Calibrated Cross-GPU Roofline + Volkov Occupancy Simulator ([tools/roofline_sim.py](tools/roofline_sim.py)):**
   - Validated against all **71 audited H100 and H200 measurements** with **9.12% overall median APE** (**3.31% median APE** on the Triton implicit GEMM suite [v5-explore-generator-h100.json](benchmarks/results/v5-explore-generator-h100.json)).
   - Projects billion-row ($n = 10^9, B = 1{,}000$, Poisson16) runtime and dominant bottleneck across **T4, L4, RTX 4090, A100, H100, H200, and Apple M4 Pro** (for example, projecting H100 at **1.99 s** for $K = 6$ in `Philox-Gen` vs. **4.70 s** for $K = 64$ in `PCIe-Stream`, and L4 at **4.86 s** / **10.59 s**).
3. **Static `nvcc` / `ptxas` / `nvdisasm` Spill Gate ([tools/sass_audit.py](tools/sass_audit.py) + GitHub Actions `cuda-static` CI):**
   - Compiles all three CUDA translation units ([rao_wu.cu](src/cuda/rao_wu.cu), [iid.cu](src/cuda/iid.cu), [implicit_gemm.cu](src/cuda/implicit_gemm.cu)) with real `nvcc --ptxas-options=-v` on free Linux CI across `sm_80` and `sm_90`, failing automatically on any register spill (`spill_store_bytes > 0` or `LDL`/`STL` SASS instructions).

> **Verification discipline:** Static SASS audits and Roofline models catch register spills, occupancy cliffs, and cross-GPU regime shifts at zero cost during daily iteration, but never replace real silicon benchmarks. Whenever a new CUDA kernel is added (such as the portable `sm_75+` WMMA `src/cuda/implicit_gemm.cu` and 1-bit Rademacher paths), we validate its modeled vs. measured runtime on two distinct NVIDIA GPUs (for example, L4 and H100) before adding those numbers to Section 5.

```bash
# Run all 4 anti-cheat verification gates + live Classical Python comparison
python3 benchmarks/verify_suite.py --quick --compare-python

# Validate cross-GPU Roofline model against 71 H100/H200 measurements + billion-row table
python3 tools/roofline_sim.py --validate --billion

# Audit saved SM90 SASS listings (or run live nvcc + nvdisasm when CUDA toolkit is installed)
python3 tools/sass_audit.py --parse-saved benchmarks/results/v4-sass-sm90.txt benchmarks/results/sass-block-sm90.txt
```

---

## 7. Quickstart and API

### Native C11 / Apple Metal / NVIDIA CUDA (Zero Python Required)

```bash
make test                 # Build libgpubootstrap and run native C11 (+ Apple Metal on macOS) tests
make bench                # Run native CPU / Metal benchmark CLI
make test USE_CUDA=1      # Compile CUDA kernels with nvcc and run native CUDA + CUDA Graph tests
make bench USE_CUDA=1     # Run native CUDA benchmark CLI
```

All kernels expose a single C11 header ([include/gpu_bootstrap.h](include/gpu_bootstrap.h)) returning `gb_status_t`:

```c
#include "gpu_bootstrap.h"

/* Matrix-free T = W Phi with constant-memory sharded billion-row streaming. */
gb_gemm_opts_t opts = gb_gemm_opts_default();
opts.scheme = GB_WEIGHT_POISSON;   /* or GB_WEIGHT_RADEMACHER (1-bit wild) */
opts.accum  = GB_ACCUM_FP64;       /* exact IEEE-754 double shard merge    */

for (int64_t col0 = 0; col0 < n_total; col0 += shard_rows) {
  opts.col0 = col0;                /* multiple of 128 -> bit-exact shards  */
  opts.accumulate_into_out = (col0 > 0);
  gb_status_t st = gb_implicit_gemm_cpu(phi_shard, shard_rows, k, B, 42ULL, &opts, out);
  /* Same opts + bit-exact weights on Apple Metal or portable CUDA WMMA:
   *   gb_metal_implicit_gemm(phi_f32, shard_rows, k, B, 42ULL, &opts, out, &gpu_ms);
   *   gb_cuda_implicit_gemm(phi_f32, shard_rows, k, B, 42ULL, &opts, out, &gpu_ms);
   */
}
```

### Thin Python Bindings

With Python 3.11+ and a C11 compiler, install in editable mode (add `".[cuda]"` on an NVIDIA GPU machine for PyTorch + Triton):

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

```python
import numpy as np
import gpu_bootstrap as gb

# 1. In-memory matrix-free T = W Phi (dispatches to Triton/CUDA, Apple Metal, or C11 SIMD)
kidney = np.loadtxt("benchmarks/data/kidney.txt", skiprows=1)
pairs = kidney - kidney.mean(axis=0)
x, y = pairs[:, 0], pairs[:, 1]
Phi = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])

T = gb.bootstrap_sums(Phi, B=10_000, seed=42, scheme="poisson")
m, sx, sy, sxx, syy, sxy = T.T
r_star = (sxy - sx * sy / m) / np.sqrt((sxx - sx**2 / m) * (syy - sy**2 / m))
print(f"Bootstrap SE: {r_star.std(ddof=1):.4f}")

# 2. Constant-memory billion-row streaming across row shards (bit-exact with full dataset)
shards = (Phi_shard for Phi_shard in [Phi[:128], Phi[128:]])  # any iterator of (n_s, k) shards
T_stream = gb.bootstrap_sums_stream(shards, B=10_000, seed=42, scheme="poisson")
assert np.allclose(T, T_stream)

# 3. Stratified Rao-Wu bootstrap (native C11 SIMD, Apple Metal, or NVIDIA CUDA)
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

- **[include/](include)**: Public C11 ABI ([gpu_bootstrap.h](include/gpu_bootstrap.h)) and shared Philox4x32 headers ([philox_cpu.h](include/philox_cpu.h) with AVX-512 / AVX2 / ARM64 NEON SIMD + Lemire rejection; [philox_cuda.cuh](include/philox_cuda.cuh) with warp shuffle reductions).
- **[src/](src)**: Native C11, CUDA, and Apple Metal engine built via [Makefile](Makefile) or [CMakeLists.txt](CMakeLists.txt).
  - [src/cpu/](src/cpu): Unified threading layer ([parallel.h](src/cpu/parallel.h): OpenMP / Apple GCD / pthreads), L1-tiled branchless implicit GEMM ([implicit_gemm.c](src/cpu/implicit_gemm.c)), SIMD Rao-Wu and i.i.d. kernels ([rao_wu.c](src/cpu/rao_wu.c), [iid.c](src/cpu/iid.c)), $O(B)$ Quickselect BCa/percentile/standard CIs ([stats.c](src/cpu/stats.c)), and runtime introspection ([runtime.c](src/cpu/runtime.c)).
  - [src/cuda/](src/cuda): Portable WMMA `sm_75+` double-buffered implicit GEMM ([implicit_gemm.cu](src/cuda/implicit_gemm.cu)), unrolled Rao-Wu + CUDA Graphs ([rao_wu.cu](src/cuda/rao_wu.cu)), and unrolled multinomial + 16-bit 8-rep/warp Poisson i.i.d. kernels ([iid.cu](src/cuda/iid.cu)).
  - [src/metal/](src/metal): Apple Silicon `simdgroup_float8x8` implicit GEMM ([implicit_gemm.metal](src/metal/implicit_gemm.metal)), unrolled simdgroup Rao-Wu ([rao_wu.metal](src/metal/rao_wu.metal)), and native Objective-C ARC host runtime ([metal_host.m](src/metal/metal_host.m)).
- **[python/gpu_bootstrap/](python/gpu_bootstrap)**: Thin `ctypes` wrapper ([_lib.py](python/gpu_bootstrap/_lib.py), [__init__.py](python/gpu_bootstrap/__init__.py), [survey.py](python/gpu_bootstrap/survey.py)) and `@triton.jit` implicit GEMM + streaming API ([triton_gemm.py](python/gpu_bootstrap/triton_gemm.py)).
- **[tools/](tools)**: Zero-cost cross-GPU Roofline + Volkov simulator ([roofline_sim.py](tools/roofline_sim.py)) and `nvcc`/`ptxas`/`nvdisasm` register-spill auditor ([sass_audit.py](tools/sass_audit.py)).
- **[tests/](tests)**: Native C11 + Metal tests ([test_core.c](tests/test_core.c)), CUDA + CUDA Graph tests ([test_cuda.cu](tests/test_cuda.cu)), and Python binding + SciPy BCa parity tests ([test_python_bindings.py](tests/test_python_bindings.py)).
- **[benchmarks/](benchmarks)**: Four-gate anti-cheat verification harness ([verify_suite.py](benchmarks/verify_suite.py)), standalone native C/Metal/CUDA CLIs ([bench_main.c](benchmarks/native/bench_main.c), [bench_cuda.cu](benchmarks/native/bench_cuda.cu)), Classical Python comparison ports ([python_ports.py](benchmarks/python_ports.py)), [CASI kidney data](benchmarks/data/kidney.txt), and the indexed H100/H200/M4 Pro artifact ledger ([benchmarks/results/README.md](benchmarks/results/README.md)).
- **[docs/](docs)**: Interactive GitHub Pages showcase ([docs/index.html](docs/index.html)) and primary-source 9-question GPU Roofline monograph ([docs/roofline-guide.md](docs/roofline-guide.md)).

## License

MIT
