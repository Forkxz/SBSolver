"""Sparse CPU backend: NumPy/SciPy path and Numba CSR kernels.

Operator selection (unchanged by the internal implementation choice):

* ``sparse_cpu_fused_csr`` for ``B == 1``;
* ``sparse_cpu_threadpool`` for ``B > 1`` with
  ``N * B * itemsize <= 8 MiB``;
* ``sparse_cpu_spmm`` otherwise.

The both-off operators retain two implementations:

* ``N < NUMBA_SPARSE_MIN_N`` (200,000): pure NumPy/SciPy per-step integrator
  with preallocated buffers and ``O(nnz)`` CSR matvec operations.  It never
  imports Numba, which keeps the ``N=100,000`` memory-wall gate under budget
  (importing Numba alone costs roughly 40 MiB RSS).  For ``B == 1`` a
  dedicated 1-D SpMV loop avoids ``(N, 1)`` temporaries and specialises the
  common sign/identity activations.
* ``N >= NUMBA_SPARSE_MIN_N``: fused Numba CSR kernels -- the row-parallel
  ``prange`` kernel for ``B == 1``, a thread pool of ``nogil`` per-trajectory
  kernels for small batches, and ``J @ U`` plus the fused epilogue for large
  batches.  This is the path intended for the 1M-spin multi-core target.

The enabled dSB operators use ordered compiled propagation with a lightweight
NumPy/SciPy specialization for short and memory-sensitive solves.

Every operation is ``O(nnz)``; an ``N x N`` dense array is never materialised.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .protocol import (
    ACT_IDENTITY,
    ACT_LOG,
    ACT_SIGN,
    ACT_TERNARY_EXP,
    ACT_TERNARY_LIN,
    ACT_TERNARY_LOG,
    PUMP_PER_SPIN,
    activation_code,
    canonical_energies,
    check_period,
    early_stop_due,
    early_stop_update,
    make_outcome,
    pump_code,
    raise_configuration,
    raise_nonfinite,
    require_operator,
    select_operator_name,
    spins_from_positions,
    validate_context,
)

#: Below this size the NumPy/SciPy path is used and Numba is never imported
#: (the 100k memory wall lives here); at and above it the compiled prange
#: kernels serve the 1M multi-core performance target.
NUMBA_SPARSE_MIN_N = 200_000


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy path (no Numba import)
# ---------------------------------------------------------------------------


def _numpy_sign(x, u):
    """Vectorized sign with no temporary mask and both zeros mapping to +1."""

    np.greater_equal(x, 0.0, out=u)
    np.add(u, u, out=u)
    np.subtract(u, 1.0, out=u)


def _numpy_activation(x, u, k, n_steps, act_code, threshold, scratch, mask, mask2):
    """In-place activation for every Tier-A/Tier-B activation."""

    if act_code == ACT_IDENTITY:
        np.copyto(u, x)
        return
    if act_code == ACT_SIGN:
        _numpy_sign(x, u)
        return
    if act_code in (ACT_TERNARY_LIN, ACT_TERNARY_EXP, ACT_TERNARY_LOG):
        frac = (k - 1) / n_steps
        if act_code == ACT_TERNARY_LIN:
            tau = 0.7 * frac
        elif act_code == ACT_TERNARY_EXP:
            tau = 0.7 * 2.0 ** (frac - 1.0)
        else:
            # Python float (not np.float64) keeps the comparison weak-scalar
            # so float32 buffers are not promoted to a float64 temporary.
            tau = 0.7 * math.log2(frac + 1.0)
        np.abs(x, out=scratch)
        np.less_equal(scratch, tau, out=mask)       # dead zone
        _numpy_sign(x, u)
        np.logical_not(mask, out=mask2)              # keep mask
        np.multiply(u, mask2, out=u)
        return
    if act_code == ACT_LOG:
        # LSB logarithmic quantisation:
        #   level = ceil(log2(|x|)) for |x| > 0, else 0
        #   active = (|x| > 0) and (level > -threshold)
        np.abs(x, out=scratch)
        with np.errstate(divide="ignore", over="ignore"):
            np.log2(scratch, out=scratch)
            np.ceil(scratch, out=scratch)
        np.greater(scratch, -float(threshold), out=mask)
        np.not_equal(x, 0.0, out=mask2)
        np.logical_and(mask, mask2, out=mask)        # active
        with np.errstate(over="ignore", under="ignore"):
            np.exp2(scratch, out=scratch)            # scale = 2**level
        np.multiply(scratch, mask, out=scratch)      # zero inactive scales
        _numpy_sign(x, u)
        np.multiply(u, scratch, out=u)
        return
    raise_configuration(
        "uniform quantization is a Tier-C reference activation",
        remedy="the core executes usb through reference_variants",
    )


def _both_off_diagnostics(ctx, flip_counts, steps_run, n):
    if not bool(getattr(ctx, "diagnostics", False)):
        return None
    return {
        "per_step_flips": tuple(int(v) for v in flip_counts[: int(steps_run)]),
        "touched_nnz": 0,
        "computed_field_rows": int(n * int(steps_run)),
        "skipped_spins": 0,
        "initial_full_field_computed": False,
        "elapsed_s": float(time.monotonic() - float(ctx.start_time)),
    }


def _track_flips(x, s_prev_diag):
    """Return (flip_count, updated spin-sign array) without extra syncs."""

    signs = np.where(x >= 0.0, np.int8(1), np.int8(-1)).astype(np.int8, copy=False)
    count = int(np.count_nonzero(signs != s_prev_diag))
    return count, signs


def _run_numpy_b1(ctx, dtype_name, n):
    """Single-trajectory NumPy/SciPy fast path (1-D views, no ``(N, 1)``)."""

    from scipy.sparse._sparsetools import csr_matvec

    work = np.float32 if dtype_name == "float32" else np.float64
    J = ctx.J
    variant = ctx.variant
    act = activation_code(variant.activation)
    pump = pump_code(variant.pump)
    per_spin = pump == PUMP_PER_SPIN
    heated = bool(variant.heating)
    delta = float(variant.delta)
    A = float(variant.A)
    gamma = float(variant.gamma)
    threshold = int(variant.threshold)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)

    x2 = np.array(ctx.x0, dtype=work, order="C", copy=True)   # (N, 1)
    y2 = np.array(ctx.y0, dtype=work, order="C", copy=True)
    if not np.isfinite(x2).all() or not np.isfinite(y2).all():
        raise_nonfinite("initial state contains NaN or Inf")
    x = x2[:, 0]
    y = y2[:, 0]
    h = ctx.h.astype(work, copy=False).reshape(n)

    early = ctx.early_stop
    period = check_period(early)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    start_time = float(ctx.start_time)
    e_prev = None
    streak = np.zeros(1, dtype=np.int64)

    u = np.empty(n, dtype=work)
    field = np.empty(n, dtype=work)
    pump_buf = np.empty(n, dtype=work)
    mask = np.empty(n, dtype=np.bool_)
    mask2 = np.empty(n, dtype=np.bool_)
    y_prev = np.empty(n, dtype=work) if heated else None
    p = np.ones(n, dtype=work) if per_spin else None

    sign_mode = act == ACT_SIGN
    identity_mode = act == ACT_IDENTITY
    unit_delta = delta == 1.0
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    flip_counts = (
        np.zeros(n_steps, dtype=np.int64)
        if diag_enabled
        else np.zeros(1, dtype=np.int64)
    )
    s_prev_diag = (
        np.where(x >= 0.0, np.int8(1), np.int8(-1)).astype(np.int8, copy=False)
        if diag_enabled
        else None
    )

    status = "max_steps"
    steps_run = 0
    try:
        with np.errstate(divide="ignore", over="ignore"):
            for kk in range(1, n_steps + 1):
                steps_run = kk - 1

                # Slot 1: activation.  Identity reads x directly; sign is
                # specialised to three passes; other activations are generic.
                if identity_mode:
                    matvec_in = x
                else:
                    if sign_mode:
                        _numpy_sign(x, u)
                    else:
                        _numpy_activation(
                            x, u, kk, n_steps, act, threshold,
                            pump_buf, mask, mask2,
                        )
                    matvec_in = u
                field.fill(0.0)
                csr_matvec(n, n, J.indptr, J.indices, J.data, matvec_in, field)
                field += h
                np.isfinite(field, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite coupling field at step {kk}; J/h or dt "
                        "produced NaN/Inf"
                    )

                if heated:
                    np.copyto(y_prev, y)

                # Slot 2: budget-aligned global pump or GBSB per-spin pump.
                p_k = kk / n_steps
                if per_spin:
                    np.multiply(x, x, out=pump_buf)
                    np.multiply(pump_buf, A, out=pump_buf)
                    np.subtract(1.0, pump_buf, out=pump_buf)
                    np.multiply(pump_buf, p, out=pump_buf)
                    np.divide(pump_buf, float(n_steps - kk + 1), out=pump_buf)
                    np.subtract(p, pump_buf, out=p)
                    np.multiply(p, x, out=pump_buf)
                    np.negative(pump_buf, out=pump_buf)
                else:
                    np.multiply(x, -(delta - p_k), out=pump_buf)

                # Symplectic Euler updates (exact reference association).
                np.multiply(field, c0, out=field)
                np.add(field, pump_buf, out=field)
                np.multiply(field, dt, out=field)
                np.add(y, field, out=y)

                if unit_delta:
                    np.multiply(y, dt, out=field)
                else:
                    np.multiply(y, delta, out=field)
                    np.multiply(field, dt, out=field)
                np.add(x, field, out=x)

                if heated:
                    np.multiply(y_prev, gamma * dt, out=field)
                    np.add(y, field, out=y)

                np.isfinite(x, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite position at step {kk}; reduce dt"
                    )
                np.isfinite(y, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite momentum at step {kk}; reduce dt"
                    )

                # Inelastic wall is last: |x| > 1 -> sgni(x), y = 0.
                np.abs(x, out=pump_buf)
                np.less_equal(pump_buf, 1.0, out=mask)
                np.multiply(y, mask, out=y)
                np.clip(x, -1.0, 1.0, out=x)

                steps_run = kk
                if diag_enabled:
                    count, s_prev_diag = _track_flips(x, s_prev_diag)
                    flip_counts[kk - 1] = count
                if trace is not None:
                    trace.record(kk - 1, x2, y2, h=None, skip=None)

                if (
                    timeout_s is not None
                    and kk < n_steps
                    and (kk % period) == 0
                    and (time.monotonic() - start_time) >= timeout_s
                ):
                    status = "timeout"
                    break

                if early_stop_due(early, kk):
                    spins = spins_from_positions(x2)
                    energies = canonical_energies(J, ctx.h, spins)
                    e_prev, streak, stop = early_stop_update(
                        energies, e_prev, streak, early
                    )
                    if stop and kk < n_steps:
                        # `converged` means stopped *before* the full budget.
                        status = "converged"
                        break
    except KeyboardInterrupt:
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise

    diagnostics = _both_off_diagnostics(ctx, flip_counts, steps_run, n)
    return make_outcome(ctx, x2, steps_run, status, (), diagnostics)


def _run_numpy_path(ctx, dtype_name, n, batch):
    """Unified skeleton with NumPy ufuncs, preallocated buffers, O(nnz) CSR."""

    work = np.float32 if dtype_name == "float32" else np.float64
    J = ctx.J
    variant = ctx.variant
    act = activation_code(variant.activation)
    pump = pump_code(variant.pump)
    per_spin = pump == PUMP_PER_SPIN
    heated = bool(variant.heating)
    delta = float(variant.delta)
    A = float(variant.A)
    gamma = float(variant.gamma)
    threshold = int(variant.threshold)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)

    x = np.array(ctx.x0, dtype=work, order="C", copy=True)
    y = np.array(ctx.y0, dtype=work, order="C", copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise_nonfinite("initial state contains NaN or Inf")

    early = ctx.early_stop
    period = check_period(early)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    start_time = float(ctx.start_time)
    e_prev = None
    streak = np.zeros(batch, dtype=np.int64)

    h_col = ctx.h.astype(work, copy=False).reshape(n, 1)
    u = np.empty((n, batch), dtype=work)
    field = np.empty((n, batch), dtype=work)
    pump_buf = np.empty((n, batch), dtype=work)
    mask = np.empty((n, batch), dtype=np.bool_)
    mask2 = np.empty((n, batch), dtype=np.bool_)
    y_prev = np.empty_like(y) if heated else None
    p = (
        np.ones((n, batch), dtype=work)
        if per_spin
        else np.zeros((1, 1), dtype=work)
    )

    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    flip_counts = (
        np.zeros(n_steps, dtype=np.int64)
        if diag_enabled
        else np.zeros(1, dtype=np.int64)
    )
    s_prev_diag = (
        np.where(x >= 0.0, np.int8(1), np.int8(-1)).astype(np.int8, copy=False)
        if diag_enabled
        else None
    )

    status = "max_steps"
    steps_run = 0
    try:
        with np.errstate(divide="ignore", over="ignore"):
            for kk in range(1, n_steps + 1):
                steps_run = kk - 1

                # Slot 1: activation from the pre-update position.
                _numpy_activation(
                    x, u, kk, n_steps, act, threshold, pump_buf, mask, mask2
                )

                # Native field: matvec(J, u) + h, no (N+1) augmentation.
                np.copyto(field, J.dot(u))
                field += h_col
                np.isfinite(field, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite coupling field at step {kk}; J/h or dt "
                        "produced NaN/Inf"
                    )

                if heated:
                    np.copyto(y_prev, y)

                # Slot 2: budget-aligned global pump or GBSB per-spin pump.
                p_k = kk / n_steps
                if per_spin:
                    np.multiply(x, x, out=pump_buf)
                    np.multiply(pump_buf, A, out=pump_buf)
                    np.subtract(1.0, pump_buf, out=pump_buf)
                    np.multiply(pump_buf, p, out=pump_buf)
                    np.divide(
                        pump_buf, float(n_steps - kk + 1), out=pump_buf
                    )
                    np.subtract(p, pump_buf, out=p)
                    np.multiply(p, x, out=pump_buf)
                    np.negative(pump_buf, out=pump_buf)
                else:
                    np.multiply(x, -(delta - p_k), out=pump_buf)

                # Momentum and position updates (symplectic Euler).
                np.multiply(field, c0, out=field)
                np.add(field, pump_buf, out=field)
                np.multiply(field, dt, out=field)
                np.add(y, field, out=y)

                # x += (delta * y) * dt, matching the reference association.
                np.multiply(y, delta, out=field)
                np.multiply(field, dt, out=field)
                np.add(x, field, out=x)

                # Slot 3: heating after position update, before the wall.
                if heated:
                    np.multiply(y_prev, gamma * dt, out=field)
                    np.add(y, field, out=y)

                np.isfinite(x, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite position at step {kk}; reduce dt"
                    )
                np.isfinite(y, out=mask)
                if not bool(mask.all()):
                    raise_nonfinite(
                        f"non-finite momentum at step {kk}; reduce dt"
                    )

                # Inelastic wall is the last operation: |x| > 1 -> sgni(x), y=0.
                np.abs(x, out=pump_buf)
                np.less_equal(pump_buf, 1.0, out=mask)
                np.multiply(y, mask, out=y)
                np.clip(x, -1.0, 1.0, out=x)

                steps_run = kk
                if diag_enabled:
                    count, s_prev_diag = _track_flips(x, s_prev_diag)
                    flip_counts[kk - 1] = count
                if trace is not None:
                    trace.record(kk - 1, x, y, h=None, skip=None)

                # Timeout shares the early-stop window cadence.
                if (
                    timeout_s is not None
                    and kk < n_steps
                    and (kk % period) == 0
                    and (time.monotonic() - start_time) >= timeout_s
                ):
                    status = "timeout"
                    break

                if early_stop_due(early, kk):
                    spins = spins_from_positions(x)
                    energies = canonical_energies(J, ctx.h, spins)
                    e_prev, streak, stop = early_stop_update(
                        energies, e_prev, streak, early
                    )
                    if stop and kk < n_steps:
                        # `converged` means stopped *before* the full budget.
                        status = "converged"
                        break
    except KeyboardInterrupt:
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise

    diagnostics = _both_off_diagnostics(ctx, flip_counts, steps_run, n)
    return make_outcome(ctx, x, steps_run, status, (), diagnostics)


# ---------------------------------------------------------------------------
# Numba CSR path (imported only for large problems)
# ---------------------------------------------------------------------------


def _thread_cap() -> int:
    """Worker cap honouring the Numba thread environment and the CPU count."""

    from numba import get_num_threads

    try:
        configured = int(get_num_threads())
    except Exception:  # pragma: no cover - defensive
        configured = os.cpu_count() or 1
    return max(1, min(configured, os.cpu_count() or 1))


def _run_numba_path(ctx, dtype_name, n, batch, operator):
    from .kernels.dense_cpu import activation_2d, batched_epilogue
    from .kernels.sparse_cpu import csr_block_parallel, csr_block_serial

    J = ctx.J
    work = np.float32 if dtype_name == "float32" else np.float64
    # Use SciPy's native index dtype (int32 or int64) to avoid extra O(nnz+N)
    # copies; canonical CSR validation guarantees these arrays are contiguous
    # and sorted.  They are read-only for the duration of the solve.
    indptr = J.indptr
    indices = J.indices
    data = J.data.astype(work, copy=False)
    hw = ctx.h.astype(work, copy=False)

    variant = ctx.variant
    act = activation_code(variant.activation)
    pump = pump_code(variant.pump)
    heated = bool(variant.heating)
    delta = float(variant.delta)
    A = float(variant.A)
    gamma = float(variant.gamma)
    threshold = int(variant.threshold)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)
    n_steps = int(ctx.n_steps)

    x = np.array(ctx.x0, dtype=work, order="C", copy=True)
    y = np.array(ctx.y0, dtype=work, order="C", copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise_nonfinite("initial state contains NaN or Inf")

    early = ctx.early_stop
    period = check_period(early)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    start_time = float(ctx.start_time)
    e_prev = None
    streak = np.zeros(batch, dtype=np.int64)

    fused = operator == "sparse_cpu_fused_csr"
    threaded = operator == "sparse_cpu_threadpool"
    trace = getattr(ctx, "trace_capture", None)
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    stepwise = trace is not None or diag_enabled
    flip_counts = (
        np.zeros(n_steps, dtype=np.int64)
        if diag_enabled
        else np.zeros(1, dtype=np.int64)
    )
    s_prev_diag = (
        np.where(x >= 0.0, np.int8(1), np.int8(-1)).astype(np.int8, copy=False)
        if diag_enabled
        else None
    )

    pool = None
    if fused:
        xf = x[:, 0]
        yf = y[:, 0]
        p = np.ones(n, dtype=work) if pump > 0 else np.zeros(1, dtype=work)
        u = np.empty(n, dtype=work)
        bad = np.zeros(n, dtype=np.int8)
    else:
        P = (
            np.ones((n, batch), dtype=work)
            if pump > 0
            else np.zeros((1, 1), dtype=work)
        )
        U = np.empty((n, batch), dtype=work)
        bad = np.zeros((n, batch), dtype=np.int8)
        if threaded:
            pool = ThreadPoolExecutor(max_workers=max(1, min(batch, _thread_cap())))
            xb = [np.array(x[:, b], dtype=work, copy=True) for b in range(batch)]
            yb = [np.array(y[:, b], dtype=work, copy=True) for b in range(batch)]
            pb = [
                np.array(P[:, b], dtype=work, copy=True) if pump > 0
                else np.zeros(1, dtype=work)
                for b in range(batch)
            ]
            ub = [np.empty(n, dtype=work) for _ in range(batch)]
            badb = [np.zeros(n, dtype=np.int8) for _ in range(batch)]

    def _trajectory_task(b, k_start, k_end):
        csr_block_serial(
            indptr, indices, data, hw, xb[b], yb[b], pb[b], ub[b], badb[b],
            k_start, k_end, n_steps, dt, c0, delta, A, gamma, threshold,
            act, pump, heated, dtype_name == "float32",
        )
        return bool(badb[b].any())

    status = "max_steps"
    steps_run = 0

    try:
        k = 1
        while k <= n_steps:
            step_period = 1 if stepwise else period
            k_end = min(k + step_period - 1, n_steps)
            if fused:
                try:
                    csr_block_parallel(
                        indptr, indices, data, hw, xf, yf, p, u, bad,
                        k, k_end, n_steps, dt, c0, delta, A, gamma, threshold,
                        act, pump, heated, dtype_name == "float32",
                    )
                except KeyboardInterrupt:
                    steps_run = k_end
                    raise
                steps_run = k_end
            elif threaded:
                steps_run = k - 1
                futures = [
                    pool.submit(_trajectory_task, b, k, k_end)
                    for b in range(batch)
                ]
                bad_any = False
                for future in futures:
                    if future.result():
                        bad_any = True
                for b in range(batch):
                    x[:, b] = xb[b]
                    y[:, b] = yb[b]
                    if pump > 0:
                        P[:, b] = pb[b]
                if bad_any:
                    raise_nonfinite(
                        f"non-finite field or state at step {k_end}; "
                        "reduce dt or rescale the problem"
                    )
                steps_run = k_end
            else:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    activation_2d(x, U, kk, n_steps, threshold, act)
                    field = J @ U  # CSR SpMM, O(nnz * B), dense (N, B) result
                    if not np.isfinite(field).all():
                        raise_nonfinite(
                            f"non-finite coupling field at step {kk}; J/h or dt "
                            "produced NaN/Inf"
                        )
                    batched_epilogue(
                        x, y, field, hw, P, bad, kk, n_steps, dt, c0, delta,
                        A, gamma, pump, heated, dtype_name == "float32",
                    )
                    steps_run = kk

            if bad.any():
                raise_nonfinite(
                    f"non-finite field or state at step {steps_run}; "
                    "reduce dt or rescale the problem"
                )
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise_nonfinite(
                    f"non-finite position/momentum at step {steps_run}"
                )
            if stepwise:
                if diag_enabled:
                    count, s_prev_diag = _track_flips(x, s_prev_diag)
                    flip_counts[steps_run - 1] = count
                if trace is not None:
                    trace.record(steps_run - 1, x, y, h=None, skip=None)

            if (
                timeout_s is not None
                and k_end < n_steps
                and (time.monotonic() - start_time) >= timeout_s
            ):
                status = "timeout"
                break

            if early_stop_due(early, k_end):
                spins = spins_from_positions(x)
                energies = canonical_energies(J, ctx.h, spins)
                e_prev, streak, stop = early_stop_update(
                    energies, e_prev, streak, early
                )
                if stop and k_end < n_steps:
                    # `converged` means stopped *before* the full budget.
                    status = "converged"
                    break

            k = k_end + 1
    except KeyboardInterrupt:
        if steps_run >= 1:
            status = "interrupted"
        else:
            raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if threaded:
            for b in range(batch):
                x[:, b] = xb[b]
                y[:, b] = yb[b]
                if pump > 0:
                    P[:, b] = pb[b]

    diagnostics = _both_off_diagnostics(ctx, flip_counts, steps_run, n)
    return make_outcome(ctx, x, steps_run, status, (), diagnostics)


# ---------------------------------------------------------------------------
# dsb option states (incremental / freeze / both); O(nnz), never densifies
# ---------------------------------------------------------------------------


# Cold LLVM import and compilation dominate short solves. Also keep the
# medium-sized sparse workload under its existing process-memory budget;
# the large-instance tier amortizes compilation over its bigger trajectory.
_SHORT_DSB_BUDGET = 128
_LOW_MEMORY_DSB_MIN_N = 65_536
_DSB_BLOCK_STEPS = 64


def _numpy_dsb_options_step(
    J, h, x, y, signs, hold, skip, dirty, one, incremental, freeze,
    diagnostics, cast_selected, prune_zeros, pump, c0, dt, delta,
):
    """Low-memory option step without importing Numba or LLVM."""

    n, batch = x.shape
    flips = touched = rows = skipped = 0

    for b in range(batch):
        if freeze:
            active = np.flatnonzero(skip[:, b] == 0)
            if diagnostics:
                skipped += n - active.size
        else:
            active = slice(None)

        xi = x[active, b]
        yi = y[active, b]
        field = hold[active, b]
        if incremental:
            field = field + (h[active] if freeze else h)
        if not np.isfinite(field).all():
            return False, 0, 0, 0, 0

        next_y = yi + (pump * xi + c0 * field) * dt
        next_x = xi + delta * next_y * dt
        if not np.isfinite(next_x).all() or not np.isfinite(next_y).all():
            return False, 0, 0, 0, 0

        positive = next_x > one
        negative = next_x < -one
        outside = positive | negative
        if freeze:
            skip[active, b] = (
                (positive & (xi == one) & (yi == 0.0))
                | (negative & (xi == -one) & (yi == 0.0))
            )
        next_y[outside] = 0.0
        np.clip(next_x, -one, one, out=next_x)
        flipped_local = np.flatnonzero((next_x < 0.0) != (xi < 0.0))
        x[active, b] = next_x
        y[active, b] = next_y

        flipped = active[flipped_local] if freeze else flipped_local
        if diagnostics:
            flips += flipped.size
        if not flipped.size:
            continue
        signs[flipped, b] *= -one

        # An advanced row selection copies just the incident CSR entries.
        # Its row-major storage follows the ascending order of flipped sources.
        incidents = J[flipped, :]
        if cast_selected:
            incidents = incidents.astype(x.dtype, copy=False)
        if prune_zeros:
            incidents.eliminate_zeros()
        destinations = incidents.indices
        if not destinations.size:
            continue
        if diagnostics:
            touched += destinations.size
        if freeze:
            skip[destinations, b] = 0

        if incremental:
            changes = signs[flipped, b]
            changes += changes
            contributions = np.repeat(changes, np.diff(incidents.indptr))
            contributions *= incidents.data
            # Unlike buffered advanced indexing, add.at applies every repeated
            # destination in input order, rounding each update in the work dtype.
            np.add.at(hold[:, b], destinations, contributions)
            if not np.isfinite(hold[destinations, b] + h[destinations]).all():
                return False, 0, 0, 0, 0
            del incidents, destinations, contributions
        else:
            dirty[destinations] = 1
            del incidents, destinations
            dirty_rows = np.flatnonzero(dirty)
            dirty_csr = J[dirty_rows, :]
            if cast_selected:
                dirty_csr = dirty_csr.astype(x.dtype, copy=False)
            fields = dirty_csr.dot(signs[:, b])
            fields += h[dirty_rows]
            if not np.isfinite(fields).all():
                return False, 0, 0, 0, 0
            hold[dirty_rows, b] = fields
            dirty[dirty_rows] = 0
            del dirty_csr
            if diagnostics:
                rows += dirty_rows.size

    return True, flips, touched, rows, skipped


def _run_dsb_options_sparse(ctx, dtype_name, n, batch):
    from ..options import accumulator_dtype, assert_pump_monotonic

    n_steps = int(ctx.n_steps)
    assert_pump_monotonic(n_steps)
    incremental = bool(getattr(ctx, "incremental", False))
    freeze = bool(getattr(ctx, "freeze_wall_spins", False))
    work = np.float32 if dtype_name == "float32" else np.float64
    acc_dtype = accumulator_dtype("sparse", "cpu", dtype_name)
    J = ctx.J
    h = ctx.h.astype(work, copy=False).reshape(n)
    delta = float(ctx.variant.delta)

    # Columns are independent, and each kernel visits one column at a time.
    x = np.array(ctx.x0, dtype=work, order="F", copy=True)
    y = np.array(ctx.y0, dtype=work, order="F", copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise_nonfinite("initial state contains NaN or Inf")

    one = work(1.0)
    signs = np.asfortranarray(np.where(x >= 0.0, one, -one))
    hold = np.asfortranarray(J.dot(signs), dtype=acc_dtype)
    if not incremental:
        hold += h[:, None]
    if not np.isfinite(hold).all():
        raise_nonfinite("non-finite initial local field")

    low_memory = (
        n_steps < _SHORT_DSB_BUDGET
        or _LOW_MEMORY_DSB_MIN_N <= n < NUMBA_SPARSE_MIN_N
    )
    skip = np.zeros((n if freeze else 0, batch), dtype=np.uint8, order="F")
    dirty = np.zeros(n if not incremental else 0, dtype=np.uint8)

    early = ctx.early_stop
    period = check_period(early)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    start_time = float(ctx.start_time)
    e_prev = None
    streak = np.zeros(batch, dtype=np.int64)
    trace = getattr(ctx, "trace_capture", None)
    diagnostics_enabled = bool(getattr(ctx, "diagnostics", False))
    flip_counts = np.empty(n_steps if diagnostics_enabled else 0, dtype=np.int64)
    totals = np.zeros(3, dtype=np.int64)  # touched edges, rows, skipped spins
    block_size = 1
    if low_memory:
        cast_selected = J.dtype != x.dtype
        prune_zeros = cast_selected or np.count_nonzero(J.data) != J.nnz
        numpy_workspace = (
            J, h, x, y, signs, hold, skip, dirty, one, incremental, freeze,
            diagnostics_enabled, cast_selected, prune_zeros,
        )
    else:
        from .kernels.sparse_cpu import (
            dsb_freeze_block,
            dsb_incremental_block,
            dsb_incremental_freeze_block,
        )

        if not incremental:
            block = dsb_freeze_block
        elif freeze:
            block = dsb_incremental_freeze_block
        else:
            block = dsb_incremental_block
        if trace is None and not diagnostics_enabled and early is None and timeout_s is None:
            block_size = _DSB_BLOCK_STEPS
        # Transposed views present each trajectory as one contiguous row.
        # Flip and dirty scratch is reused one trajectory at a time.
        block_workspace = (
            J.indptr, J.indices, J.data.astype(work, copy=False), h,
            x.T, y.T, signs.T, hold.T, skip.T,
            np.empty(n, dtype=J.indices.dtype),
            np.empty(n if not incremental else 0, dtype=J.indices.dtype),
            dirty,
        )
        progress = np.zeros(2, dtype=np.intp)  # completed steps; nonfinite flag
    status = "max_steps"
    steps_run = 0
    failed_at = None
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            c0 = work(ctx.c0)
            dt = work(ctx.dt)
            delta_work = work(delta)
            for first_step in range(1, n_steps + 1, block_size):
                kk = min(first_step + block_size - 1, n_steps)
                if low_memory:
                    pump = work(-(delta - kk / n_steps))
                    valid, flips, touched, rows, skipped = _numpy_dsb_options_step(
                        *numpy_workspace, pump, c0, dt, delta_work
                    )
                    if not valid:
                        failed_at = kk
                        break
                    if diagnostics_enabled:
                        flip_counts[kk - 1] = flips
                        totals[0] += touched
                        totals[1] += rows
                        totals[2] += skipped
                    steps_run = kk
                else:
                    pumps = np.fromiter(
                        (-(delta - k / n_steps) for k in range(first_step, kk + 1)),
                        dtype=work, count=kk - first_step + 1,
                    )
                    progress.fill(0)
                    try:
                        block(
                            *block_workspace, pumps, one, c0, dt, delta_work,
                            flip_counts[first_step - 1:kk], totals, progress,
                        )
                        steps_run = first_step - 1 + int(progress[0])
                    except KeyboardInterrupt:
                        # A signal can be delivered as the native call returns,
                        # before Python has read the completed step count.
                        steps_run = first_step - 1 + int(progress[0])
                        raise
                    if progress[1]:
                        failed_at = steps_run + 1
                        break

                if trace is not None:
                    trace.record(
                        kk - 1, x, y,
                        h=hold + h[:, None] if incremental else hold,
                        skip=skip if freeze else None,
                    )

                if (
                    timeout_s is not None
                    and kk < n_steps
                    and (kk % period) == 0
                    and (time.monotonic() - start_time) >= timeout_s
                ):
                    status = "timeout"
                    break
                if early_stop_due(early, kk):
                    spins = spins_from_positions(x)
                    energies = canonical_energies(J, ctx.h, spins)
                    e_prev, streak, stop = early_stop_update(
                        energies, e_prev, streak, early
                    )
                    if stop and kk < n_steps:
                        status = "converged"
                        break
    except KeyboardInterrupt:
        if not low_memory and progress[1]:
            failed_at = first_step + int(progress[0])
        elif steps_run >= 1:
            status = "interrupted"
        else:
            raise

    if failed_at is not None:
        raise_nonfinite(
            f"non-finite coupling field or state at step {failed_at}; "
            "reduce dt or rescale the problem"
        )

    diagnostics = None
    if diagnostics_enabled:
        diagnostics = {
            "per_step_flips": tuple(int(v) for v in flip_counts[:steps_run]),
            "touched_nnz": int(totals[0]),
            "computed_field_rows": int(totals[1]),
            "skipped_spins": int(totals[2]),
            "initial_full_field_computed": True,
            "elapsed_s": float(time.monotonic() - start_time),
        }
    return make_outcome(ctx, x, steps_run, status, (), diagnostics)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(ctx):
    """Execute one solve on ``(sparse, cpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "sparse", "cpu")
    J = ctx.J
    operator = require_operator(
        select_operator_name(
            "sparse",
            "cpu",
            ctx.variant.name,
            dtype_name,
            batch,
            n,
            int(J.nnz),
            incremental=bool(getattr(ctx, "incremental", False)),
            freeze_wall_spins=bool(getattr(ctx, "freeze_wall_spins", False)),
        ),
        "sparse",
        "cpu",
    )
    if dtype_name in ("float16", "int8"):
        from .low_precision_cpu import run_low_precision

        return run_low_precision(ctx, dtype_name, n, batch)

    if operator in {
        "sparse_cpu_dsb_inc",
        "sparse_cpu_freeze_only",
        "sparse_cpu_dsb_inc_freeze",
    }:
        return _run_dsb_options_sparse(ctx, dtype_name, n, batch)
    # Numba is imported only for large problems; everything below the
    # threshold stays in NumPy so the N=100,000 memory wall never pays Numba's
    # ~40 MiB import cost.
    if n < int(NUMBA_SPARSE_MIN_N):
        if batch == 1:
            return _run_numpy_b1(ctx, dtype_name, n)
        return _run_numpy_path(ctx, dtype_name, n, batch)
    return _run_numba_path(ctx, dtype_name, n, batch, operator)
