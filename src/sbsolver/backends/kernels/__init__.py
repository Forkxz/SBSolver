"""Compiled kernels for the compute backends.

CPU kernels are Numba ``@njit(nogil=True)`` functions; the GPU sparse fused
kernel is optional and currently absent (see :mod:`sparse_gpu`).
"""

from __future__ import annotations

__all__ = ["dense_cpu", "sparse_cpu", "sparse_gpu"]
