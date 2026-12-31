"""Python wrappers for the native Rao-Wu survey bootstrap kernels in csrc/.

Each backend computes the index form of the stratified Rao-Wu bootstrap,

    t*_b - t = sum_h N_h c_h / (n_h - 1) sum_{j=1}^{n_h - 1} ytilde_{I_bj},

using bit-identical Philox4x32-10 + Lemire draws across CPU, Apple Metal, and CUDA:

- ``fused_deviations_cpu``: C/OpenMP/AVX-512 (``csrc/cpu/rao_wu.c``), float64 accumulation.
- ``fused_deviations_mps``: Apple Metal compute shader (``csrc/metal/rao_wu.metal``).
- ``fused_deviations_cuda``: CUDA kernels (``csrc/cuda/rao_wu.cu``) in ``block``, ``warp``,
  and ``warp_shared`` variants, plus ``ResidentLaunch`` with CUDA Graph capture/replay.
- ``library_deviations_torch``: PyTorch eager ``torch.randint`` + gather speed baseline.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

from ._native import cpu_kernel_info, load_cpu_library, load_cuda_kernel, load_metal_shader

__all__ = [
    "CPU_VARIANTS",
    "CUDA_VARIANTS",
    "KernelResult",
    "ResidentLaunch",
    "cpu_kernel_info",
    "cuda_attributes",
    "cuda_kernel",
    "cuda_launch",
    "fused_deviations_cpu",
    "fused_deviations_cuda",
    "fused_deviations_mps",
    "kernel_inputs",
    "library_deviations_torch",
    "library_on_device",
    "shared_limit",
]

CPU_VARIANTS = {"scalar": "rao_wu_philox", "simd": "rao_wu_philox_simd"}

CUDA_VARIANTS = {
    "block": "rao_wu_philox",
    "warp": "rao_wu_philox_warp",
    "warp_shared": "rao_wu_philox_warp_shared",
}


class KernelResult(NamedTuple):
    """A kernel's t*_b - t deviations and optional recorded draws (record, n - H)."""

    deviations: np.ndarray
    indices: np.ndarray


def kernel_inputs(sample, B: int, key: tuple[int, int], start: int, record: int, dtype=np.float32):
    """Pack sample arrays and uint32 cfg = [H, start, k0, k1, n - H, record, B]."""
    H = sample.N_h.size
    draws = int(sample.y.size - H)
    cfg = np.array([H, start, key[0], key[1], draws, min(record, B), B], dtype=np.uint32)
    arrays = (
        sample.centred.astype(dtype),
        sample.offset.astype(np.uint32),
        sample.scale.astype(dtype),
        cfg,
    )
    return arrays, draws, int(cfg[5])


def fused_deviations_cpu(
    sample,
    B: int,
    key: tuple[int, int],
    start: int = 0,
    threads: int | None = None,
    record: int = 0,
    variant: str = "scalar",
) -> KernelResult:
    """Compute t*_b - t in float64 via the compiled C/OpenMP/AVX-512 kernel (csrc/cpu/rao_wu.c)."""
    library = load_cpu_library()
    (y, _, scale, _), draws, record = kernel_inputs(sample, B, key, start, record, np.float64)
    offset = np.ascontiguousarray(sample.offset, dtype=np.int64)
    out = np.empty(B, dtype=np.float64)
    index = np.zeros(max(record * draws, 1), dtype=np.uint32)
    n_threads = library.threads_available() if threads is None else threads
    getattr(library, CPU_VARIANTS[variant])(
        y.ctypes.data,
        offset.ctypes.data,
        scale.ctypes.data,
        sample.N_h.size,
        B,
        start,
        key[0],
        key[1],
        record,
        n_threads,
        out.ctypes.data,
        index.ctypes.data,
    )
    return KernelResult(out, index[: record * draws].reshape(record, draws))


def fused_deviations_mps(
    sample, B: int, key: tuple[int, int], start: int = 0, group_size: int = 256, record: int = 0
) -> KernelResult:
    """Compute t*_b - t on Apple Silicon GPUs via csrc/metal/rao_wu.metal."""
    import torch

    shader = load_metal_shader("metal/rao_wu.metal")
    arrays, draws, record = kernel_inputs(sample, B, key, start, record)
    # PyTorch MPS passes uint32 buffers via int32 views (identical bit layout).
    inputs = [
        torch.from_numpy(a.view(np.int32) if a.dtype == np.uint32 else a).to("mps") for a in arrays
    ]
    out = torch.empty(B, dtype=torch.float32, device="mps")
    index = torch.zeros(max(record * draws, 1), dtype=torch.int32, device="mps")
    shader.rao_wu_philox(*inputs, out, index, threads=B * group_size, group_size=group_size)
    indices = index.cpu().numpy().view(np.uint32)[: record * draws].reshape(record, draws)
    return KernelResult(out.cpu().numpy().astype(np.float64), indices)


def cuda_kernel(variant: str):
    """Return the compiled CuPy RawKernel for a variant of csrc/cuda/rao_wu.cu."""
    return load_cuda_kernel("cuda/rao_wu.cu", CUDA_VARIANTS[variant])


@functools.cache
def shared_limit(device: int = 0) -> int:
    """Maximum dynamic shared memory per block on CUDA device (with opt-in)."""
    import cupy as cp

    return int(cp.cuda.runtime.getDeviceProperties(device)["sharedMemPerBlockOptin"])


def cuda_launch(variant: str, inputs, out, index, B: int, group_size: int = 256) -> str:
    """Launch a Rao-Wu CUDA kernel variant on device arrays; return the launched variant."""
    shared = 4 * int(inputs[0].size)
    if variant == "warp_shared" and shared > shared_limit(inputs[0].device.id):
        variant = "warp"
    kernel = cuda_kernel(variant)
    if variant == "block":
        kernel((B,), (group_size,), (*inputs, out, index))
        return variant
    grid = (-(-B // (group_size // 32)),)
    if variant == "warp":
        kernel(grid, (group_size,), (*inputs, out, index))
        return variant
    if shared > 48 * 1024 and kernel.max_dynamic_shared_size_bytes < shared:
        kernel.max_dynamic_shared_size_bytes = shared
    kernel(grid, (group_size,), (*inputs, out, index), shared_mem=shared)
    return variant


def cuda_attributes(variant: str, group_size: int = 256, shared: int = 0) -> dict:
    """Query registers per thread, local memory, and occupancy for a CUDA kernel variant."""
    import cupy as cp

    kernel = cuda_kernel(variant)
    if shared > 48 * 1024 and kernel.max_dynamic_shared_size_bytes < shared:
        kernel.max_dynamic_shared_size_bytes = shared
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    blocks = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        kernel.kernel.ptr, group_size, shared
    )
    warps = properties["maxThreadsPerMultiProcessor"] // 32
    return {
        "variant": variant,
        "group_size": group_size,
        "shared_bytes": shared,
        "registers_per_thread": kernel.num_regs,
        "local_bytes_per_thread": kernel.local_size_bytes,
        "static_shared_bytes": kernel.shared_size_bytes,
        "blocks_per_sm": blocks,
        "occupancy": blocks * (group_size // 32) / warps,
    }


def fused_deviations_cuda(
    sample,
    B: int,
    key: tuple[int, int],
    start: int = 0,
    group_size: int = 256,
    record: int = 0,
    variant: str = "block",
) -> KernelResult:
    """Compute t*_b - t on NVIDIA GPUs via csrc/cuda/rao_wu.cu."""
    import cupy as cp

    arrays, draws, record = kernel_inputs(sample, B, key, start, record)
    inputs = tuple(cp.asarray(a) for a in arrays)
    out = cp.empty(B, dtype=cp.float32)
    index = cp.zeros(max(record * draws, 1), dtype=cp.uint32)
    cuda_launch(variant, inputs, out, index, B, group_size)
    indices = cp.asnumpy(index)[: record * draws].reshape(record, draws)
    return KernelResult(cp.asnumpy(out).astype(np.float64), indices)


class ResidentLaunch:
    """Resident-input CUDA launch with pinned host output and optional CUDA Graph capture."""

    def __init__(self, sample, B: int, key, start: int = 0, variant="warp", group_size=256):
        import cupy as cp
        import cupyx

        arrays, _, _ = kernel_inputs(sample, B, key, start, 0)
        self.inputs = tuple(cp.asarray(a) for a in arrays)
        self.out = cp.empty(B, dtype=cp.float32)
        self.index = cp.zeros(1, dtype=cp.uint32)
        self.host = cupyx.empty_pinned((B,), dtype=np.float32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.B, self.variant, self.group_size, self.graph = B, variant, group_size, None
        cp.cuda.Device().synchronize()

    def _enqueue(self):
        import cupy as cp

        with self.stream:
            cuda_launch(self.variant, self.inputs, self.out, self.index, self.B, self.group_size)
        cp.cuda.runtime.memcpyAsync(
            self.host.ctypes.data,
            self.out.data.ptr,
            self.out.nbytes,
            cp.cuda.runtime.memcpyDeviceToHost,
            self.stream.ptr,
        )

    def __call__(self) -> np.ndarray:
        self._enqueue()
        self.stream.synchronize()
        return self.host

    def capture(self) -> ResidentLaunch:
        """Capture the launch and device-to-host copy into a CUDA Graph."""
        self()
        self.stream.begin_capture()
        self._enqueue()
        self.graph = self.stream.end_capture()
        return self

    def replay(self) -> np.ndarray:
        self.graph.launch(self.stream)
        self.stream.synchronize()
        return self.host


def library_deviations_torch(
    sample, B: int, seed: int, device: str, chunk: int = 2**27
) -> np.ndarray:
    """Eager PyTorch baseline (torch.randint + gather + sum) for speed comparisons."""
    import torch

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    y = torch.as_tensor(sample.centred, dtype=torch.float32, device=device)
    return library_on_device(sample, y, B, generator, chunk).cpu().numpy().astype(np.float64)


def library_on_device(sample, y, B: int, generator, chunk: int = 2**27):
    """Device-only portion of library_deviations_torch on a resident ytilde tensor."""
    import torch

    out = torch.zeros(B, dtype=torch.float32, device=y.device)
    for h, (first, n_h) in enumerate(zip(sample.offset[:-1], sample.n_h, strict=True)):
        if n_h < 2:
            continue
        y_h = y[first : first + n_h]
        scale = float(sample.scale[h])
        rows = max(1, chunk // (n_h - 1))
        for b in range(0, B, rows):
            size = (min(rows, B - b), int(n_h) - 1)
            draws = torch.randint(int(n_h), size, generator=generator, device=y.device)
            out[b : b + size[0]] += scale * y_h[draws].sum(dim=1)
    return out
