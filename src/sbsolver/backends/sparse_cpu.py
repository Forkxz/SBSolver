"""Sparse CPU backend: NumPy/SciPy path and Numba CSR kernels.

Operator selection (unchanged by the internal implementation choice):

* ``sparse_cpu_fused_csr`` for ``B == 1``;
* ``sparse_cpu_threadpool`` for ``B > 1`` with
  ``N * B * itemsize <= 8 MiB``;
* ``sparse_cpu_spmm`` otherwise.

Two implementations share the same dispatch names:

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


def _numpy_sign(x, u, mask):
    """``u = sgni(x)`` with ``sgni(0) = +1`` using a preallocated mask."""

    np.greater_equal(x, 0.0, out=mask)
    np.copyto(u, mask)
    np.multiply(u, 2.0, out=u)
    np.subtract(u, 1.0, out=u)


def _numpy_activation(x, u, k, n_steps, act_code, threshold, scratch, mask, mask2):
    """In-place activation for every Tier-A/Tier-B activation."""

    if act_code == ACT_IDENTITY:
        np.copyto(u, x)
        return
    if act_code == ACT_SIGN:
        _numpy_sign(x, u, mask)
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
        _numpy_sign(x, u, mask2)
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
        _numpy_sign(x, u, mask2)
        np.multiply(u, scratch, out=u)
        return
    raise_configuration(
        "uniform quantization is a Tier-C reference activation",
        remedy="the core executes usb through reference_variants",
    )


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
                        np.less(x, 0.0, out=mask)
                        u.fill(1.0)
                        np.negative(u, out=u, where=mask)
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

    return make_outcome(ctx, x2, steps_run, status, ())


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

    return make_outcome(ctx, x, steps_run, status, ())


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
            k_end = min(k + period - 1, n_steps)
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

    return make_outcome(ctx, x, steps_run, status, ())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(ctx):
    """Execute one solve on ``(sparse, cpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "sparse", "cpu")
    J = ctx.J
    operator = require_operator(
        select_operator_name(
            "sparse", "cpu", ctx.variant.name, dtype_name, batch, n, int(J.nnz)
        ),
        "sparse",
        "cpu",
    )
    # Numba is imported only for large problems; everything below the
    # threshold stays in NumPy so the N=100,000 memory wall never pays Numba's
    # ~40 MiB import cost.
    if n < int(NUMBA_SPARSE_MIN_N):
        if batch == 1:
            return _run_numpy_b1(ctx, dtype_name, n)
        return _run_numpy_path(ctx, dtype_name, n, batch)
    return _run_numba_path(ctx, dtype_name, n, batch, operator)
