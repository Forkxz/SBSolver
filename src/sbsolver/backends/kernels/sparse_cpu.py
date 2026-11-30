"""Numba CSR kernels for the sparse CPU backend.

Two specialisations of the same source are built:

* ``csr_block_parallel`` uses ``prange`` over rows (``B == 1`` and the batched
  SpMM fallback is not needed).
* ``csr_block_serial`` has no parallel loop and is called concurrently from a
  Python thread pool for small batched working sets (each call releases the
  GIL because ``nogil=True``).

The CSR matrix is never densified: activation is computed into a small
``(N,)`` buffer first, then each row performs its own SpMV accumulation and
``(x, y)`` update.  Rows are independent once the activation buffer is frozen,
so row-parallel updates preserve the unified skeleton exactly.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ..protocol import PUMP_GLOBAL
from .dense_cpu import activation_scalar


def _make_csr_block(parallel: bool):
    @njit(nogil=True, parallel=parallel)
    def csr_block(
        indptr,
        indices,
        data,
        h,
        x,
        y,
        p,
        u,
        bad,
        k_start,
        k_end,
        n_steps,
        dt,
        c0,
        delta,
        A,
        gamma,
        threshold,
        act_code,
        pump_code,
        heated,
        is32,
    ):
        n = x.shape[0]
        for k in range(k_start, k_end + 1):
            # Slot 1: freeze the coupling input before any position changes.
            for i in prange(n):
                u[i] = activation_scalar(x[i], k, n_steps, act_code, threshold)

            p_k = k / n_steps
            for i in prange(n):
                start = indptr[i]
                end = indptr[i + 1]
                acc = h[i] - h[i]  # dtype-generic zero
                for t in range(start, end):
                    acc += data[t] * u[indices[t]]
                field = acc + h[i]
                if not math.isfinite(field):
                    bad[i] = 1

                xi = x[i]
                y_prev = y[i]
                if pump_code == PUMP_GLOBAL:
                    pump = -(delta - p_k) * xi
                else:
                    pi = p[i] - (1.0 - A * xi * xi) * p[i] / (n_steps - k + 1)
                    p[i] = pi
                    pump = -pi * xi

                yi = y_prev + (pump + c0 * field) * dt
                x_new = xi + delta * yi * dt
                if heated:
                    yi = yi + (gamma * dt) * y_prev
                if is32:
                    yi = np.float32(yi)
                    x_new = np.float32(x_new)

                if not math.isfinite(x_new) or not math.isfinite(yi):
                    bad[i] = 1

                if x_new > 1.0:
                    x_new = 1.0
                    yi = 0.0
                elif x_new < -1.0:
                    x_new = -1.0
                    yi = 0.0
                x[i] = x_new
                y[i] = yi

    return csr_block


csr_block_parallel = _make_csr_block(True)
csr_block_serial = _make_csr_block(False)
