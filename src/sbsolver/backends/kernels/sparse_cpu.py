"""Numba CSR kernels for the sparse CPU backend.

Two specialisations of the same source are built:

* ``csr_block_parallel`` uses ``prange`` over rows (``B == 1`` and the batched
  SpMM fallback is not needed).
* ``csr_block_serial`` has no parallel loop and is called concurrently from a
  Python thread pool for small batched working sets (each call releases the
  GIL because ``nogil=True``).

The dSB option kernel keeps its coupling field and scratch arrays across
steps and applies sign changes in CSR source order after the state update.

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


def _make_dsb_options_block(incremental, freeze):
    @njit(nogil=True)
    def block(
        indptr, indices, data, h, x, y, signs, hold, skip, flip_ids, dirty_ids,
        dirty, pumps, one, c0, dt, delta, flip_counts, totals, progress,
    ):
        """Advance a bounded block, recording only fully propagated steps."""

        batch, n = x.shape
        zero = one - one
        diagnostics = flip_counts.size != 0

        for step in range(pumps.size):
            pump = pumps[step]
            flips = touched = rows = skipped = 0

            for b in range(batch):
                xb, yb, signs_b = x[b], y[b], signs[b]
                hold_b, skip_b = hold[b], skip[b]

                active_count = n
                if freeze:
                    # Pack the entry-active set in spin order without an
                    # unpredictable skip branch inside either state loop.
                    active_count = 0
                    for i in range(n):
                        flip_ids[active_count] = i
                        active_count += skip_b[i] == 0
                    if diagnostics:
                        skipped += n - active_count

                # Keep irregular flip-list writes out of the arithmetic loop.
                # A bitwise validity reduction allows SIMD without fastmath.
                bad = False
                for entry in range(active_count):
                    i = flip_ids[entry] if freeze else entry
                    field = hold_b[i]
                    if incremental:
                        field += h[i]
                    xi, yi = xb[i], yb[i]
                    next_y = yi + (pump * xi + c0 * field) * dt
                    next_x = xi + delta * next_y * dt
                    bad |= not (
                        math.isfinite(field)
                        & math.isfinite(next_y)
                        & math.isfinite(next_x)
                    )

                    outside = abs(next_x) > one
                    wall = one if next_x >= zero else -one
                    if freeze:
                        skip_b[i] = outside & (xi == wall) & (yi == zero)
                    xb[i] = wall if outside else next_x
                    yb[i] = zero if outside else next_y

                if bad:
                    progress[1] = 1
                    return

                flip_count = 0
                for entry in range(active_count):
                    i = flip_ids[entry] if freeze else entry
                    sign = one if xb[i] >= zero else -one
                    if sign != signs_b[i]:
                        signs_b[i] = sign
                        # At most one flip per active entry: the write never
                        # overwrites an unread active index.
                        flip_ids[flip_count] = i
                        flip_count += 1

                # All advances read the old field. Scatter changed sources
                # in index order, including when destinations overlap.
                dirty_count = 0
                check_total_field = False
                for f in range(flip_count):
                    source = flip_ids[f]
                    change = signs_b[source] + signs_b[source]
                    for edge in range(indptr[source], indptr[source + 1]):
                        weight = data[edge]
                        if weight == zero:
                            continue
                        destination = indices[edge]
                        if diagnostics:
                            touched += 1
                        if freeze:
                            skip_b[destination] = 0
                        if incremental:
                            coupling = hold_b[destination] + weight * change
                            hold_b[destination] = coupling
                            check_total_field |= not math.isfinite(coupling + h[destination])
                        elif not dirty[destination]:
                            dirty[destination] = 1
                            dirty_ids[dirty_count] = destination
                            dirty_count += 1

                # An intermediate biased sum can overflow and subsequently
                # cancel. Only the fully propagated total field is observable.
                if check_total_field:
                    for i in range(n):
                        if not math.isfinite(hold_b[i] + h[i]):
                            progress[1] = 1
                            return

                for d in range(dirty_count):
                    i = dirty_ids[d]
                    coupling = zero
                    for edge in range(indptr[i], indptr[i + 1]):
                        coupling += data[edge] * signs_b[indices[edge]]
                    field = coupling + h[i]
                    if not math.isfinite(field):
                        progress[1] = 1
                        return
                    hold_b[i] = field
                    dirty[i] = 0

                if diagnostics:
                    flips += flip_count
                    rows += dirty_count

            if diagnostics:
                flip_counts[step] = flips
                totals[0] += touched
                totals[1] += rows
                totals[2] += skipped
            progress[0] = step + 1

    return block


dsb_incremental_block = _make_dsb_options_block(incremental=True, freeze=False)
dsb_freeze_block = _make_dsb_options_block(incremental=False, freeze=True)
dsb_incremental_freeze_block = _make_dsb_options_block(incremental=True, freeze=True)
