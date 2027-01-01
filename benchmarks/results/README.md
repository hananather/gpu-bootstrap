# Audited Benchmark & SASS Artifacts (`benchmarks/results/`)

Every file in this directory is an audited measurement, correctness check, machine manifest,
or disassembled SM90 SASS listing captured on NVIDIA H100 (80 GB HBM3), NVIDIA H200 (141 GB
HBM3e), and Apple M4 Pro (20-core GPU, 48 GB unified memory). These files serve as the ground
truth for `tools/roofline_sim.py --validate` and offline `tools/sass_audit.py --parse-saved`.

## 1. Stratified Rao-Wu, Dense `W y`, PCIe Transfers, and Batched WLS Refits

| File | Description |
| --- | --- |
| `benchmark-h100.csv` | H100 timings (wall + CUDA-event device median/IQR) for fused Rao-Wu (`block`, `warp`, `warp_shared`), PyTorch `randint`, dense `W y`, pageable vs pinned PCIe H2D/D2H, batched WLS refits (Cholesky/pinv), and OpenMP scalar/AVX-512 C kernels (`n=200..1,000,000`, `B=100..100,000`). |
| `benchmark-h200.csv` | Identical suite on H200 (4800 GB/s HBM3e, 60 MB L2), isolating HBM-bound dense `W y` speedup (~1.4x) vs SM-issue-bound fused Rao-Wu parity (~1.0x). |
| `benchmark-apple-m4-pro.csv` | Apple M4 Pro suite comparing CPU NumPy, PyTorch MPS, and fused Metal Rao-Wu across `n=200..1,000,000` and `B=100..10,000`. |
| `benchmark-h100-supplement.csv` | H100 low-latency supplement comparing cold launch, resident-input launch, and CUDA Graph capture (17.3 us wall time for `n=200, B=1000`). |
| `benchmark-h100-refit-parts.csv` | Component breakdown of one-product WLS refits (design matrix `M` construction, `W M` GEMM, and batched `10 x 10` LU/Cholesky solves) at `n=10k` and `n=100k`. |
| `machine-h100.json`, `machine-h200.json`, `machine-apple-m4-pro.json` | Hardware, clock, L2/SMEM, driver, BLAS, compiler, and thermal/power manifests for the three main benchmark runs. |
| `machine-h100-supplement.json`, `machine-h100-refit-parts.json` | Machine manifests for the supplement and refit-breakdown runs. |
| `check-h100.json`, `check-h200.json` | Bit-for-bit draw parity, float32-vs-float64 tolerance audits, and cubin code-section verification logs. |

## 2. i.i.d. Multinomial & Poisson(1) Moments, Coverage Studies, and Compiler Dumps (`v4-*`)

| File | Description |
| --- | --- |
| `v4-bench-h100.csv` | H100 i.i.d. correlation and mean benchmarks (`n=157..10,000,000`, `B=2,000..100,000`, `R=1..10,000`) comparing fused CUDA (`plain`/`unrolled`, `global`/`shared`, `poisson`), C11 SIMD/scalar, PyTorch eager/`torch.compile`, CuPy, `statgpu`, and SciPy. Includes the `n=10^7` float32 failure check motivating compensated/fp64 reduction. |
| `v4-jax-h100.csv` | Companion H100 timings for `jax.jit` Threefry `randint` + `take` on the kidney (`n=157`) and synthetic (`n=10,000, B=100,000`) workloads. |
| `v4-bench-h100-machine.json`, `v4-jax-h100-machine.json` | Machine and software manifests for `v4-bench-h100.csv` and `v4-jax-h100.csv`. |
| `v4-bench-h100-study.json` | 10,000-dataset BCa/percentile/standard interval coverage study summary on H100. |
| `v4-check-h100.json` | Full per-experiment numerical and bit-parity verification ledger for `v4-bench-h100.csv`. |
| `v4-inductor.txt`, `v4-xla.txt` | Generated TorchInductor kernel code and JAX/XLA HLO IR dumps explaining why framework compilers still materialize intermediate index/gather traffic. |

## 3. Matrix-Free Implicit GEMM (`T = W Phi`) Exploration (`v5-*`)

| File | Description |
| --- | --- |
| `v5-explore-generator-h100.json` | H100 Triton implicit GEMM (`n=10,000, B=100,000`): 10-round vs 7-round Philox, linear compares vs 3-step binary search, and feature-width sweep `K=16..1024` (34.6 to 271.1 TFLOPS). |
| `v5-explore-tune-h100.json` | H100 16-bit vs 32-bit Poisson weight frequency distribution checks, relative error (`< 3e-5`), and autotuned tile configurations (`BB`, `BN`, `num_warps`, `num_stages`). |
| `v5-explore-single-h100.json` | Initial Triton prototype comparing 1-call-per-weight vs 4-weights-per-call against materialized cuBLAS `W @ Phi` and fused v4 kernels. |
| `v5-explore-weights-h100.json` | Detailed statistical moments and precision checks for generated Poisson/Rademacher weights and fp16 `(hi, lo)` splitting. |
| `v5-explore-median-h100.json` | Windowed order-statistic (bootstrap median) exploration on H100 (`window=254, 510`) vs index-gather `torch.median` and count-searchsorted baselines. |
| `v5-explore-study-h100.json`, `v5-coverage-seeds.json` | Multi-seed (`20` seeds, `R=10,000`) shared-vs-independent weight coverage study comparing GPU pipelines (`5.5 ms`) against 16-thread CPU (`1.94 s`). |

## 4. Static SM90 SASS Disassemblies & Instruction Counts

| File | Description |
| --- | --- |
| `sass-block-sm90.txt`, `sass-h100.json` | Raw `nvdisasm -c` SM90 SASS disassembly and steady-state loop instruction breakdown for `rao_wu_philox` (`41.75 ins/draw`, `36 regs`, `0 spills`) before straight-line 4-draw unrolling. |
| `v4-sass-sm90.txt`, `v4-sass-h100.json` | Raw `nvdisasm -c` SM90 SASS disassembly and ptxas resource ledger for `iid_pairs_plain_shared` (`47.5 ins/draw`), `iid_pairs_unrolled_shared` (`26.25 ins/draw`), `iid_pairs_poisson` (`40.5 ins/draw`), and `mean` variants (`0` spills across all 18 kernels). |

## Reproducing Audits Locally ($0, No GPU Required)

```bash
# 1. Validate Roofline + Volkov model against H100/H200/v4/v5 audited artifacts
python3 tools/roofline_sim.py --validate --billion

# 2. Audit saved SM90 SASS dumps and pipe into cross-GPU Roofline predictions
python3 tools/sass_audit.py --parse-saved benchmarks/results/v4-sass-sm90.txt benchmarks/results/sass-block-sm90.txt

# 3. Run reproducible verification gates and classical Python comparison
python3 benchmarks/verify_suite.py --quick --compare-python
```
