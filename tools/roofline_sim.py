#!/usr/bin/env python3
"""Calibrated cross-GPU Williams Roofline + Volkov occupancy performance simulator.

Models NVIDIA GPUs (T4, L4, RTX 4090, A100, H100, H200) and Apple M4 Pro using:
  1. Williams Roofline (HBM/GDDR/LPDDR bandwidth + SM instruction issue + Tensor Core MMA)
  2. Volkov occupancy latency hiding (Little's Law active warps vs memory-hierarchy latency)
  3. Partial-wave quantization across SMs (tail-wave rounding)
  4. L2 32-byte sector amplification for uncoalesced random gathers exceeding L1/SMEM
  5. Double-buffered PCIe / unified-memory streaming for out-of-core billion-row shards

CLI usage:
  python3 tools/roofline_sim.py --validate
  python3 tools/roofline_sim.py --billion
  python3 tools/roofline_sim.py --gpu h100 --kernel rao_wu --n 10000 --B 100000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GPUSpec:
    """Published architectural parameters for a target GPU."""

    key: str
    name: str
    arch: str
    sm_count: int
    clock_ghz: float
    schedulers_per_sm: int
    warp_size: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    regs_per_sm: int
    max_smem_per_sm_bytes: int
    l1_bytes_per_sm: int
    l2_bytes: int
    l2_bw_gb_s: float
    hbm_bw_gb_s: float
    vram_gb: float
    fp16_tc_tflops: float  # Dense FP16 inputs -> FP32 accumulate Tensor Core / MMA peak
    pcie_bw_gb_s: float    # Sustained pinned H2D streaming bandwidth (or unified BW)
    launch_overhead_us: float
    unified_memory: bool = False

    @property
    def peak_thread_ins_per_s(self) -> float:
        """Peak scalar/vector thread-instructions issued per second across all SMs."""
        return (
            self.sm_count
            * (self.clock_ghz * 1e9)
            * self.schedulers_per_sm
            * self.warp_size
        )


GPUS: dict[str, GPUSpec] = {
    "t4": GPUSpec(
        key="t4",
        name="NVIDIA Tesla T4 (16GB GDDR6)",
        arch="sm_75",
        sm_count=40,
        clock_ghz=1.59,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=65536,
        l1_bytes_per_sm=65536,
        l2_bytes=4 * 1024 * 1024,
        l2_bw_gb_s=1100.0,
        hbm_bw_gb_s=320.0,
        vram_gb=16.0,
        fp16_tc_tflops=65.0,
        pcie_bw_gb_s=12.0,
        launch_overhead_us=8.0,
    ),
    "l4": GPUSpec(
        key="l4",
        name="NVIDIA L4 (24GB GDDR6)",
        arch="sm_89",
        sm_count=58,
        clock_ghz=2.04,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=102400,
        l1_bytes_per_sm=128 * 1024,
        l2_bytes=48 * 1024 * 1024,
        l2_bw_gb_s=2400.0,
        hbm_bw_gb_s=300.0,
        vram_gb=24.0,
        fp16_tc_tflops=121.0,
        pcie_bw_gb_s=25.0,
        launch_overhead_us=6.5,
    ),
    "rtx4090": GPUSpec(
        key="rtx4090",
        name="NVIDIA RTX 4090 (24GB GDDR6X)",
        arch="sm_89",
        sm_count=128,
        clock_ghz=2.52,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=102400,
        l1_bytes_per_sm=128 * 1024,
        l2_bytes=72 * 1024 * 1024,
        l2_bw_gb_s=5200.0,
        hbm_bw_gb_s=1008.0,
        vram_gb=24.0,
        # GeForce AD102 FP16->FP32 accumulate dense TC is half of FP16->FP16 (330 -> 165.2 TFLOPS).
        fp16_tc_tflops=165.2,
        pcie_bw_gb_s=26.0,
        launch_overhead_us=6.0,
    ),
    "a100": GPUSpec(
        key="a100",
        name="NVIDIA A100 SXM4 (80GB HBM2e)",
        arch="sm_80",
        sm_count=108,
        clock_ghz=1.41,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=167936,
        l1_bytes_per_sm=192 * 1024,
        l2_bytes=40 * 1024 * 1024,
        l2_bw_gb_s=3600.0,
        hbm_bw_gb_s=2039.0,
        vram_gb=80.0,
        fp16_tc_tflops=312.0,
        pcie_bw_gb_s=26.0,
        launch_overhead_us=6.5,
    ),
    "h100": GPUSpec(
        key="h100",
        name="NVIDIA H100 SXM5 (80GB HBM3)",
        arch="sm_90",
        sm_count=132,
        clock_ghz=1.98,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=232448,
        l1_bytes_per_sm=256 * 1024,
        l2_bytes=50 * 1024 * 1024,
        l2_bw_gb_s=4700.0,
        hbm_bw_gb_s=3352.0,
        vram_gb=80.0,
        fp16_tc_tflops=989.0,
        pcie_bw_gb_s=55.5,
        launch_overhead_us=6.0,
    ),
    "h200": GPUSpec(
        key="h200",
        name="NVIDIA H200 SXM (141GB HBM3e)",
        arch="sm_90",
        sm_count=132,
        clock_ghz=1.98,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=232448,
        l1_bytes_per_sm=256 * 1024,
        l2_bytes=60 * 1024 * 1024,
        l2_bw_gb_s=5400.0,
        hbm_bw_gb_s=4800.0,
        vram_gb=141.0,
        fp16_tc_tflops=989.0,
        pcie_bw_gb_s=55.5,
        launch_overhead_us=6.0,
    ),
    "m4_pro": GPUSpec(
        key="m4_pro",
        name="Apple M4 Pro (20-core GPU, 48GB Unified)",
        arch="apple9_metal",
        sm_count=20,
        clock_ghz=1.58,
        schedulers_per_sm=4,
        warp_size=32,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        regs_per_sm=65536,
        max_smem_per_sm_bytes=32768,
        l1_bytes_per_sm=128 * 1024,
        l2_bytes=24 * 1024 * 1024,
        l2_bw_gb_s=900.0,
        hbm_bw_gb_s=273.0,
        vram_gb=48.0,
        fp16_tc_tflops=18.4,
        pcie_bw_gb_s=273.0,  # Unified LPDDR5X memory: zero PCIe transfer
        launch_overhead_us=45.0,
        unified_memory=True,
    ),
}


@dataclass(frozen=True)
class OccupancyResult:
    blocks_per_sm: int
    warps_per_sm: int
    occupancy: float
    limiting_factor: str


def compute_occupancy(
    gpu: GPUSpec, block_size: int, regs_per_thread: int, smem_bytes: int
) -> OccupancyResult:
    """Compute resident CTAs/SM and occupancy from register, SMEM, warp, and block limits."""
    warps_per_block = max(1, math.ceil(block_size / gpu.warp_size))
    by_warps = gpu.max_warps_per_sm // warps_per_block
    by_blocks = gpu.max_blocks_per_sm

    if regs_per_thread > 0:
        # NVIDIA register allocation granularity is 256 regs per warp (8 regs per thread).
        aligned_regs = math.ceil(regs_per_thread / 8) * 8
        regs_per_block = aligned_regs * warps_per_block * gpu.warp_size
        by_regs = gpu.regs_per_sm // max(1, regs_per_block)
    else:
        by_regs = by_blocks

    if smem_bytes > 0:
        # SMEM allocation granularity is 128 B on Hopper/Ampere/Ada.
        aligned_smem = math.ceil(smem_bytes / 128) * 128
        by_smem = gpu.max_smem_per_sm_bytes // aligned_smem
    else:
        by_smem = by_blocks

    limits = {
        "warps": by_warps,
        "blocks": by_blocks,
        "registers": by_regs,
        "smem": by_smem,
    }
    limiting_factor = min(limits, key=lambda k: limits[k])
    blocks_per_sm = max(1, limits[limiting_factor]) if limits[limiting_factor] > 0 else 0
    warps_per_sm = blocks_per_sm * warps_per_block
    occ = warps_per_sm / gpu.max_warps_per_sm if gpu.max_warps_per_sm > 0 else 0.0
    return OccupancyResult(blocks_per_sm, warps_per_sm, occ, limiting_factor)


def volkov_efficiency(active_warps_per_sm: float, w_half: float, eff_peak: float = 0.84) -> float:
    """Volkov / Little's Law latency-hiding issue efficiency as a function of active warps/SM."""
    w = max(0.25, active_warps_per_sm)
    return eff_peak * (w / (w + w_half))


@dataclass(frozen=True)
class KernelPrediction:
    gpu: str
    kernel: str
    time_s: float
    bottleneck: str
    occupancy: float
    waves: float
    details: dict[str, float]


def predict_from_sass_metrics(
    gpu_key: str,
    kernel_name: str,
    *,
    n: int,
    B: int,
    R: int = 1,
    H: int = 1,
    ins_per_draw: float,
    regs_per_thread: int,
    smem_bytes: int,
    block_size: int,
    blocks: int,
    draws: int,
    elem_bytes: int = 4,
    random_gather: bool = True,
    uses_shared_table: bool = False,
    overhead_ins_per_stratum: float = 0.0,
) -> KernelPrediction:
    """Predict device kernel latency from static SASS counts, occupancy, and memory hierarchy."""
    gpu = GPUS[gpu_key]
    occ = compute_occupancy(gpu, block_size, regs_per_thread, smem_bytes)
    blocks_per_sm = max(1, occ.blocks_per_sm)
    blocks_per_wave = blocks_per_sm * gpu.sm_count
    waves = blocks / blocks_per_wave
    warps_per_block = max(1, math.ceil(block_size / gpu.warp_size))

    # GigaThread round-robin scheduling: compute exact full waves + busiest-SM tail wave.
    full_waves = blocks // blocks_per_wave
    rem_blocks = blocks % blocks_per_wave
    tail_blocks_on_busiest_sm = math.ceil(rem_blocks / gpu.sm_count) if rem_blocks > 0 else 0
    draws_per_block = draws / max(1, blocks)

    working_bytes = n * elem_bytes
    if not random_gather:
        l1_miss_rate = 0.0
        l2_miss_rate = 0.0
    elif uses_shared_table and smem_bytes <= gpu.max_smem_per_sm_bytes:
        l1_miss_rate = 0.0
        l2_miss_rate = 0.0
    else:
        # Uniform random gather cache miss rate from effective L1 (~70% usable after tags/SMEM) and L2.
        l1_eff = max(16384.0, 0.70 * (gpu.l1_bytes_per_sm - smem_bytes))
        l2_eff = 0.85 * gpu.l2_bytes
        l1_miss_rate = max(0.0, 1.0 - l1_eff / max(1.0, float(working_bytes)))
        l2_miss_rate = max(0.0, 1.0 - l2_eff / max(1.0, float(working_bytes)))

    # Latency-hiding half-saturation warp count scales with cache miss penalty.
    w_half = 9.0 + 11.0 * l1_miss_rate + 18.0 * l2_miss_rate
    eff_peak = 0.84 - 0.06 * l1_miss_rate
    sm_peak_ins_per_s = (gpu.clock_ghz * 1e9) * gpu.schedulers_per_sm * gpu.warp_size

    # Extra per-stratum loop setup / reduction thread-instructions per block.
    block_overhead_ins = H * overhead_ins_per_stratum * warps_per_block * gpu.warp_size
    block_ins = draws_per_block * ins_per_draw + block_overhead_ins

    # 1. Instruction-issue time summed over full waves + tail wave on the busiest SM.
    t_issue = 0.0
    if full_waves > 0:
        w_full = float(blocks_per_sm * warps_per_block)
        eff_full = volkov_efficiency(w_full, w_half=w_half, eff_peak=eff_peak)
        t_issue += (full_waves * blocks_per_sm * block_ins) / (sm_peak_ins_per_s * eff_full)
    if tail_blocks_on_busiest_sm > 0:
        w_tail = float(tail_blocks_on_busiest_sm * warps_per_block)
        eff_tail = volkov_efficiency(w_tail, w_half=w_half, eff_peak=eff_peak)
        t_issue += (tail_blocks_on_busiest_sm * block_ins) / (sm_peak_ins_per_s * eff_tail)

    eff_warps_per_sm = (
        float(blocks_per_sm * warps_per_block)
        if full_waves > 0
        else float(max(1, tail_blocks_on_busiest_sm) * warps_per_block)
    )
    issue_eff = volkov_efficiency(eff_warps_per_sm, w_half=w_half, eff_peak=eff_peak)

    # 2. Cache / memory bandwidth roof (32-byte sector traffic for L1-missing random gathers).
    t_l2 = 0.0
    t_hbm = 0.0
    if random_gather and l1_miss_rate > 0.0:
        l2_sector_bytes = draws * l1_miss_rate * 32.0
        tlb_factor = 1.0 + 0.06 * max(0.0, math.log2(max(1.0, working_bytes / (1024 * 1024))))
        t_l2 = (l2_sector_bytes * tlb_factor) / (gpu.l2_bw_gb_s * 1e9)
        if l2_miss_rate > 0.0:
            t_hbm = (draws * l2_miss_rate * 32.0) / (gpu.hbm_bw_gb_s * 1e9 * 0.78)
    else:
        cold_bytes = R * working_bytes + B * R * 24.0
        t_hbm = cold_bytes / (gpu.hbm_bw_gb_s * 1e9 * 0.80)

    # 3. Kernel dispatch / prologue floor (CUDA event overhead / empty grid latency).
    t_launch = gpu.launch_overhead_us * 1e-6

    # Combine issue + memory roof (L2/HBM random gather stalls partially overlap with Philox ALU).
    if random_gather and l1_miss_rate > 0.0:
        t_mem_active = max(t_l2, t_hbm)
        t_body = max(t_issue, t_mem_active) + 0.30 * min(t_issue, t_mem_active)
        bottleneck = (
            "HBM-RandomGather"
            if (t_hbm >= t_l2 and t_hbm >= t_issue)
            else ("L2-RandomGather" if t_l2 >= t_issue else "SM-Issue")
        )
    else:
        t_body = max(t_issue, t_hbm)
        bottleneck = "SM-Issue" if t_issue >= t_hbm else "HBM-BW"

    t_total = t_launch + t_body
    if t_launch > 0.45 * t_total:
        bottleneck = "Launch/Prologue"

    return KernelPrediction(
        gpu=gpu_key,
        kernel=kernel_name,
        time_s=t_total,
        bottleneck=bottleneck,
        occupancy=occ.occupancy,
        waves=waves,
        details={
            "t_issue_ms": t_issue * 1e3,
            "t_l2_ms": t_l2 * 1e3,
            "t_hbm_ms": t_hbm * 1e3,
            "t_launch_ms": t_launch * 1e3,
            "issue_eff": issue_eff,
            "eff_warps_per_sm": eff_warps_per_sm,
            "l1_miss_rate": l1_miss_rate,
        },
    )


def predict_rao_wu(
    gpu_key: str,
    variant: str,
    n: int,
    B: int,
    H: int = 4,
    *,
    upgraded_sass: bool = False,
) -> KernelPrediction:
    """Predict stratified Rao-Wu CUDA kernel device latency.

    Uses audited SM90 SASS counts from benchmarks/results/sass-h100.json by default
    (41.75 / 49.25 / 51.0 ins/draw), or ~22 ins/draw when upgraded_sass=True.
    """
    gpu = GPUS[gpu_key]
    draws = B * max(0, n - H)
    smem_req = n * 4

    if variant == "block":
        block_size = 128
        blocks = B
        regs = 36
        smem = 128
        ins = 22.0 if upgraded_sass else 41.75
        uses_shared = False
    elif variant == "warp":
        block_size = 256
        blocks = math.ceil(B / (block_size // 32))
        regs = 37
        smem = 0
        ins = 23.0 if upgraded_sass else 49.25
        uses_shared = False
    elif variant == "warp_shared":
        if smem_req <= gpu.max_smem_per_sm_bytes:
            block_size = 512 if (upgraded_sass and smem_req > 49152) else 256
            blocks = math.ceil(B / (block_size // 32))
            regs = 39
            smem = smem_req
            ins = 23.5 if upgraded_sass else 51.0
            uses_shared = True
        else:
            # Automatically falls back to global warp kernel when y exceeds SMEM limit.
            block_size = 256
            blocks = math.ceil(B / (block_size // 32))
            regs = 37
            smem = 0
            ins = 23.0 if upgraded_sass else 49.25
            uses_shared = False
    else:
        raise ValueError(f"unknown Rao-Wu variant: {variant!r}")

    return predict_from_sass_metrics(
        gpu_key,
        f"rao_wu_{variant}",
        n=n,
        B=B,
        H=H,
        ins_per_draw=ins,
        regs_per_thread=regs,
        smem_bytes=smem,
        block_size=block_size,
        blocks=blocks,
        draws=draws,
        elem_bytes=4,
        random_gather=True,
        uses_shared_table=uses_shared,
        overhead_ins_per_stratum=18.0,
    )


def predict_iid(
    gpu_key: str,
    kernel_name: str,
    n: int,
    B: int,
    R: int = 1,
    *,
    upgraded_sass: bool = False,
) -> KernelPrediction:
    """Predict i.i.d. CUDA kernel device latency from audited v4-sass-h100.json metrics."""
    # Audited SM90 SASS counts and ptxas register counts from v4-sass-h100.json.
    table: dict[str, tuple[float, int, int, bool, bool, int]] = {
        # name: (ins_per_draw, regs, C, is_shared, is_random, reps_per_warp)
        "iid_pairs_plain_shared": (47.5, 50, 2, True, True, 1),
        "iid_pairs_unrolled_shared": (22.5 if upgraded_sass else 26.25, 64 if upgraded_sass else 80, 2, True, True, 1),
        "iid_pairs_plain_global": (50.5, 51, 2, False, True, 1),
        "iid_pairs_unrolled_global": (22.0 if upgraded_sass else 25.5, 64 if upgraded_sass else 80, 2, False, True, 1),
        "iid_pairs_poisson": (23.0 if upgraded_sass else 40.5, 68 if upgraded_sass else 64, 2, False, False, 8 if upgraded_sass else 4),
        "iid_mean_plain_shared": (43.5, 46, 1, True, True, 1),
        "iid_mean_unrolled_shared": (19.0 if upgraded_sass else 22.25, 60 if upgraded_sass else 78, 1, True, True, 1),
        "iid_mean_plain_global": (46.0, 45, 1, False, True, 1),
        "iid_mean_unrolled_global": (19.0 if upgraded_sass else 22.0, 60 if upgraded_sass else 76, 1, False, True, 1),
        "iid_mean_poisson": (19.5 if upgraded_sass else 36.5, 44 if upgraded_sass else 52, 1, False, False, 8 if upgraded_sass else 4),
    }
    if kernel_name not in table:
        raise ValueError(f"unknown i.i.d. kernel: {kernel_name!r}")
    ins, regs, C, is_shared, is_random, reps_per_warp = table[kernel_name]
    smem = (n * C * 4) if is_shared else 0
    block_size = 512 if (upgraded_sass and smem > 49152) else 256
    warps_per_block = block_size // 32
    groups = math.ceil(B / reps_per_warp)
    blocks = math.ceil(groups / warps_per_block) * R
    draws = R * B * n

    return predict_from_sass_metrics(
        gpu_key,
        kernel_name,
        n=n,
        B=B,
        R=R,
        ins_per_draw=ins,
        regs_per_thread=regs,
        smem_bytes=smem,
        block_size=block_size,
        blocks=blocks,
        draws=draws,
        elem_bytes=C * 4,
        random_gather=is_random,
        uses_shared_table=is_shared,
    )


def predict_dense_matvec(
    gpu_key: str, n: int, B: int, dtype_bytes: int = 8
) -> KernelPrediction:
    """Predict materialized dense W @ y HBM bandwidth Roofline latency."""
    gpu = GPUS[gpu_key]
    total_bytes = float(B * n * dtype_bytes + (B + n) * dtype_bytes)
    # Large fp64/fp32 GEMV achieves ~77% of peak HBM bandwidth on Hopper.
    bw_eff = 0.80 if dtype_bytes == 8 else 0.72
    t_hbm = total_bytes / (gpu.hbm_bw_gb_s * 1e9 * bw_eff)
    t_total = gpu.launch_overhead_us * 1e-6 + t_hbm
    return KernelPrediction(
        gpu=gpu_key,
        kernel=f"dense_Wy_fp{dtype_bytes * 8}",
        time_s=t_total,
        bottleneck="HBM-BW",
        occupancy=1.0,
        waves=max(1.0, B / (gpu.sm_count * 4.0)),
        details={"t_hbm_ms": t_hbm * 1e3, "bytes": total_bytes},
    )


def predict_implicit_gemm(
    gpu_key: str,
    n: int,
    B: int,
    K: int,
    *,
    scheme: str = "poisson",
    bits: int = 16,
    rounds: int = 10,
    search: bool = True,
    fp16_split: bool = True,
    kb_per_cta: int = 128,
    host_resident: bool = False,
) -> KernelPrediction:
    """Predict matrix-free T = W Phi (Tensor Core / WMMA / Metal MMA) latency.

    Models on-chip Philox + weight mapping, Tensor Core MMA, HBM tile reads, and
    double-buffered PCIe streaming when Phi is host-resident or exceeds VRAM.
    """
    gpu = GPUS[gpu_key]
    weights = float(n) * float(B)
    k_pad = max(16, 1 << (K - 1).bit_length()) if K > 1 else 16
    k_regen = max(1, math.ceil(k_pad / max(16, kb_per_cta)))

    # 1. On-chip weight generator issue slots per weight (calibrated from SM90 SASS + v5-explore).
    if scheme == "rademacher":
        # 128 weights per Philox block (1 bit/weight) + bit unpack -> ~12 slots/weight at 10 rounds.
        ins_per_weight = 6.5 + 0.55 * rounds
    elif bits == 32:
        # 4 weights per Philox block + 9 CDF comparisons -> ~88 slots/weight at 10 rounds.
        ins_per_weight = 52.0 + 3.6 * rounds
    else:
        # 8 weights per Philox block + 3-step binary search (or 7 linear compares) + tile staging.
        cdf_extra = 0.0 if search else 4.6
        ins_per_weight = 48.0 + cdf_extra + 1.55 * rounds

    t_gen = (weights * k_regen * ins_per_weight) / gpu.peak_thread_ins_per_s

    # 2. Tensor Core MMA roof (fp16-split executes two HMMA passes: W @ Phi_hi + W @ Phi_lo).
    split_passes = 2.0 if fp16_split else 1.0
    flops = split_passes * 2.0 * weights * float(k_pad)
    # Sustained fused implicit-GEMM Tensor Core utilization (~29% of peak dense TC due to
    # interleaved INT32 Philox generation, fp16-split loads, and Neumaier epilogue).
    tc_eff = 0.295 if not gpu.unified_memory else 0.40
    t_mma = flops / (gpu.fp16_tc_tflops * 1e12 * tc_eff)

    # 3. Device HBM traffic: Phi read across B-waves (L2-cached when Phi fits in L2) + output write.
    phi_bytes = float(n) * float(K) * 4.0
    phi_fp16_split_bytes = float(n) * float(K) * (4.0 if fp16_split else 2.0)
    b_tiles = max(1.0, math.ceil(B / 64.0))
    if phi_fp16_split_bytes <= 0.75 * gpu.l2_bytes:
        hbm_bytes = phi_fp16_split_bytes + float(B) * float(K) * 8.0
    else:
        # Out of L2: each wave of B-tiles re-reads Phi tiles from HBM (amortized across ~8 CTAs/wave).
        hbm_passes = max(1.0, b_tiles / max(1.0, min(b_tiles, gpu.sm_count / 4.0)))
        hbm_bytes = phi_fp16_split_bytes * hbm_passes + float(B) * float(K) * 8.0
    t_hbm = hbm_bytes / (gpu.hbm_bw_gb_s * 1e9 * 0.75)

    # 4. PCIe out-of-core shard streaming roof (automatically active if Phi > 60% VRAM or host_resident).
    needs_stream = host_resident or (phi_bytes > 0.60 * gpu.vram_gb * (1024.0**3))
    if needs_stream and not gpu.unified_memory:
        # Pinned double-buffered H2D transfer of float32 Phi (overlaps with GPU compute).
        t_pcie = phi_bytes / (gpu.pcie_bw_gb_s * 1e9)
    elif needs_stream and gpu.unified_memory:
        # Unified memory reads directly from LPDDR5X without PCIe copy.
        t_pcie = phi_bytes / (gpu.hbm_bw_gb_s * 1e9 * 0.75)
    else:
        t_pcie = 0.0

    # Combine INT32 Philox pipe and Tensor Core pipe (partially overlapping inside the CTA).
    t_compute = max(t_gen, t_mma) + 0.35 * min(t_gen, t_mma)
    t_gpu = max(t_compute, t_hbm) + gpu.launch_overhead_us * 1e-6

    # Double-buffered 2-stream sharding overlaps PCIe H2D with GPU compute.
    t_total = max(t_gpu, t_pcie) + (0.04 * min(t_gpu, t_pcie) if t_pcie > 0 else 0.0)

    if t_pcie > 0 and t_pcie >= t_gpu:
        bottleneck = "Unified-Mem" if gpu.unified_memory else "PCIe-Stream"
    elif t_hbm >= t_compute:
        bottleneck = "HBM-BW"
    elif t_mma >= t_gen:
        bottleneck = "TensorCore-MMA"
    else:
        bottleneck = "Philox-Gen"

    return KernelPrediction(
        gpu=gpu_key,
        kernel=f"implicit_gemm_{scheme}{bits}_r{rounds}_K{K}",
        time_s=t_total,
        bottleneck=bottleneck,
        occupancy=0.50,
        waves=(B / 64.0) * k_regen / (gpu.sm_count * 2.0),
        details={
            "t_gen_ms": t_gen * 1e3,
            "t_mma_ms": t_mma * 1e3,
            "t_hbm_ms": t_hbm * 1e3,
            "t_pcie_ms": t_pcie * 1e3,
            "t_gpu_ms": t_gpu * 1e3,
            "phi_gb": phi_bytes / (1024.0**3),
            "needs_stream": 1.0 if needs_stream else 0.0,
        },
    )


def run_validation(results_dir: Path) -> dict[str, Any]:
    """Validate simulator predictions directly against audited H100/H200 benchmark files."""
    records: list[dict[str, Any]] = []

    def add_record(source: str, label: str, meas_s: float, pred: KernelPrediction) -> None:
        ape = abs(pred.time_s - meas_s) / meas_s * 100.0
        records.append({
            "source": source,
            "label": label,
            "measured_ms": meas_s * 1e3,
            "predicted_ms": pred.time_s * 1e3,
            "ape_pct": ape,
            "bottleneck": pred.bottleneck,
        })

    # 1 & 2. benchmark-h100.csv and benchmark-h200.csv (Rao-Wu fused + dense W y).
    for gpu_key, fname in (("h100", "benchmark-h100.csv"), ("h200", "benchmark-h200.csv")):
        path = results_dir / fname
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["device"] != "cuda" or not row["device_median_s"]:
                    continue
                meas_s = float(row["device_median_s"])
                n, B = int(row["n"]), int(row["B"])
                H = int(row["H"]) if row["H"] else 4
                method = row["method"]
                if method.startswith("fused kernel, "):
                    variant = method.split(", ", 1)[1]
                    pred = predict_rao_wu(gpu_key, variant, n, B, H, upgraded_sass=False)
                    add_record(fname, f"{gpu_key} rw-{variant} n={n} B={B}", meas_s, pred)
                elif method == "torch W y":
                    dbytes = 8 if row["precision"] == "float64" else 4
                    pred = predict_dense_matvec(gpu_key, n, B, dtype_bytes=dbytes)
                    add_record(fname, f"{gpu_key} W@y fp{dbytes*8} n={n} B={B}", meas_s, pred)

    # 3. v4-bench-h100.csv (all fused i.i.d. CUDA kernels).
    v4_path = results_dir / "v4-bench-h100.csv"
    with v4_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["device"] != "cuda" or not row["kernel"] or not row["device_median_s"]:
                continue
            meas_s = float(row["device_median_s"])
            n, B, R = int(row["n"]), int(row["B"]), int(row["R"])
            kern = row["kernel"]
            pred = predict_iid("h100", kern, n, B, R, upgraded_sass=False)
            add_record("v4-bench-h100.csv", f"h100 {kern} n={n} B={B}", meas_s, pred)

    # 4. v5-explore-generator-h100.json (implicit GEMM variants + K=16..1024 feature scaling).
    v5_path = results_dir / "v5-explore-generator-h100.json"
    v5 = json.loads(v5_path.read_text())
    n5, B5 = int(v5["n"]), int(v5["B"])
    for vname, info in v5["variants"].items():
        rounds = 10 if "10 rounds" in vname else 7
        search = "search" in vname
        pred = predict_implicit_gemm(
            "h100", n5, B5, 16, scheme="poisson", bits=16, rounds=rounds, search=search,
            fp16_split=True, kb_per_cta=64,
        )
        add_record("v5-explore-generator-h100.json", f"h100 gemm {vname}", info["device_s"], pred)
    for k_str, info in v5["features"].items():
        K = int(k_str)
        # In v5-explore-generator-h100.json configs, KB was capped at 256 for K >= 256.
        pred = predict_implicit_gemm(
            "h100", n5, B5, K, scheme="poisson", bits=16, rounds=7, search=True,
            fp16_split=True, kb_per_cta=256,
        )
        add_record("v5-explore-generator-h100.json", f"h100 gemm K={K}", info["device_s"], pred)

    apes = [r["ape_pct"] for r in records]
    by_source: dict[str, list[float]] = {}
    for r in records:
        by_source.setdefault(r["source"], []).append(r["ape_pct"])

    return {
        "count": len(records),
        "median_ape_pct": statistics.median(apes),
        "mean_ape_pct": statistics.mean(apes),
        "p90_ape_pct": sorted(apes)[int(0.9 * (len(apes) - 1))],
        "by_source_median_ape_pct": {k: statistics.median(v) for k, v in by_source.items()},
        "records": records,
    }


def print_validation_report(res: dict[str, Any]) -> None:
    print("Cross-GPU Roofline + Volkov Occupancy Validation (vs Audited H100/H200 Runs)")
    print("=" * 107)
    print(f"{'Source':31s} {'Benchmark':49s} {'Meas ms':>9s} {'Pred ms':>9s} {'APE%':>6s}")
    print("-" * 107)
    for r in res["records"]:
        print(
            f"{r['source']:31s} {r['label']:49s} "
            f"{r['measured_ms']:9.4f} {r['predicted_ms']:9.4f} {r['ape_pct']:5.1f}%"
        )
    print("=" * 107)
    print(f"Benchmarks validated : {res['count']}")
    print(f"Overall Median APE   : {res['median_ape_pct']:.2f}%")
    print(f"Overall Mean APE     : {res['mean_ape_pct']:.2f}%")
    print(f"90th Percentile APE  : {res['p90_ape_pct']:.2f}%")
    print("Per-source Median APE:")
    for src, med in res["by_source_median_ape_pct"].items():
        print(f"  {src:34s}: {med:.2f}%")


def print_billion_report(n: int = 1_000_000_000, B: int = 1000) -> None:
    ks = (1, 6, 16, 64)
    gpu_order = ("t4", "l4", "rtx4090", "a100", "h100", "h200", "m4_pro")
    print(
        f"Billion-Row Matrix-Free Bootstrap Projection "
        f"(n = {n:,}, B = {B:,}, Poisson16, 10 rounds, fp16-split + fp64 shard accum)"
    )
    print("Note: Classical materialized W (B x n float64) would require "
          f"{n * B * 8 / (1024**4):.2f} TB RAM; sharded streaming uses ~130 MB VRAM.")
    print("=" * 108)
    print(
        f"{'GPU':10s} {'K':>3s} {'Phi GB':>7s} {'Stream?':>7s} "
        f"{'Gen s':>8s} {'MMA s':>8s} {'PCIe s':>8s} {'Total s':>9s} {'Regime':>16s}"
    )
    print("-" * 108)
    for gkey in gpu_order:
        for K in ks:
            pred = predict_implicit_gemm(
                gkey, n, B, K, scheme="poisson", bits=16, rounds=10, search=True,
                fp16_split=True, kb_per_cta=128, host_resident=True,
            )
            d = pred.details
            stream_flag = "Unified" if GPUS[gkey].unified_memory else "PCIe"
            print(
                f"{gkey:10s} {K:3d} {d['phi_gb']:7.1f} {stream_flag:>7s} "
                f"{d['t_gen_ms']/1e3:8.3f} {d['t_mma_ms']/1e3:8.3f} "
                f"{d['t_pcie_ms']/1e3:8.3f} {pred.time_s:9.3f} {pred.bottleneck:>16s}"
            )
        print("-" * 108)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrated cross-GPU Roofline + Volkov occupancy simulator."
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Validate predictions against benchmarks/results/{benchmark-h100,h200,v4,v5}.",
    )
    parser.add_argument(
        "--billion", action="store_true",
        help="Print cross-GPU billion-row (n=1e9, B=1000, K in {1,6,16,64}) projections.",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks" / "results",
        help="Directory containing audited CSV/JSON benchmark artifacts.",
    )
    parser.add_argument("--gpu", choices=sorted(GPUS.keys()), default="h100")
    parser.add_argument("--kernel", choices=("rao_wu", "iid", "implicit_gemm"), default=None)
    parser.add_argument("--variant", default="block")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--B", type=int, default=100000)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    payload: dict[str, Any] = {}
    ran = False

    if args.validate:
        val = run_validation(args.results_dir)
        print_validation_report(val)
        payload["validation"] = val
        ran = True

    if args.billion:
        if ran:
            print()
        print_billion_report()
        ran = True

    if args.kernel is not None:
        if args.kernel == "rao_wu":
            pred = predict_rao_wu(args.gpu, args.variant, args.n, args.B)
        elif args.kernel == "iid":
            pred = predict_iid(args.gpu, args.variant, args.n, args.B)
        else:
            pred = predict_implicit_gemm(args.gpu, args.n, args.B, args.K)
        print(
            f"{pred.gpu} | {pred.kernel} | pred={pred.time_s*1e3:.4f} ms | "
            f"bottleneck={pred.bottleneck} | occ={pred.occupancy*100:.1f}% | waves={pred.waves:.2f}"
        )
        payload["single"] = pred.__dict__
        ran = True

    if not ran:
        val = run_validation(args.results_dir)
        print_validation_report(val)
        print()
        print_billion_report()
        payload["validation"] = val

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
