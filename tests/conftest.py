"""Pytest fixtures for gpu-bootstrap."""

from __future__ import annotations

import pytest


@pytest.fixture
def one_torch_thread():
    """Run PyTorch on one CPU thread to avoid OpenMP runtime deadlocks alongside compiled C kernels."""

    torch = pytest.importorskip("torch")

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
