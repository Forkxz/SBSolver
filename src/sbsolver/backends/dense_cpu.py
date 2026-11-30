"""Dense CPU backend: fused, incremental dSB, or BLAS batch path.

Operator selection:

* ``dense_cpu_dsb_inc`` for single-trajectory dSB with ``N > 256`` -- the
  incremental local-field update ``f = J @ sgni(x)`` maintained by sign-change
  rank-one updates;
* ``dense_cpu_fused`` for ``N <= 256 and B == 1``;
* ``dense_cpu_blas`` otherwise (``J @ U`` through NumPy/OpenBLAS followed by a
  fused Numba epilogue).

All three paths implement the same unified skeleton and share early-stop,
timeout, interrupt, and non-finite handling.
"""

from __future__ import annotations

import time

import numpy as np

from .kernels.dense_cpu import (
    activation_2d,
    batched_epilogue,
    dsb_inc_step_block,
    fused_step_block,
)
from .protocol import (
    PUMP_GLOBAL,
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


def run(ctx):
    """Execute one solve on ``(dense, cpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "dense", "cpu")
    operator = require_operator(
        select_operator_name(
            "dense", "cpu", ctx.variant.name, dtype_name, batch, n, 0
        ),
        "dense",
        "cpu",
    )

    work = np.float32 if dtype_name == "float32" else np.float64
    J = ctx.J
    Jw = J.astype(work, copy=False)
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

    # Backends copy caller state; ctx arrays are never mutated.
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
    warnings: tuple[str, ...] = ()

    fused = operator == "dense_cpu_fused"
    incremental = operator == "dense_cpu_dsb_inc"

    if incremental:
        if (
            variant.name != "dsb"
            or pump != PUMP_GLOBAL
            or heated
            or batch != 1
        ):
            raise_configuration(
                "dense_cpu_dsb_inc requires single-trajectory dSB with the "
                "global pump and no heating",
                remedy="use the dense_cpu_blas operator for this variant",
            )
        xf = x[:, 0]
        yf = y[:, 0]
        # s_prev = sgni(x0); f = J @ s_prev computed once with the same
        # (N, 1) GEMM shape as the BLAS path for numerical parity.
        s_prev = np.where(xf >= 0.0, np.float64(1.0), np.float64(-1.0))
        s_prev = s_prev.astype(work, copy=False)
        f = np.empty(n, dtype=work)
        np.matmul(Jw, s_prev.reshape(n, 1), out=f.reshape(n, 1))
        ds = np.empty(n, dtype=work)
        changed_idx = np.empty(n, dtype=np.int64)
        bad = np.zeros(n, dtype=np.int8)
        p = np.zeros(1, dtype=work)
        u = None
        field = None
        if not np.isfinite(f).all():
            raise_nonfinite("non-finite initial local field")
    elif fused:
        xf = x[:, 0]
        yf = y[:, 0]
        p = np.ones(n, dtype=work) if pump > 0 else np.zeros(1, dtype=work)
        u = np.empty(n, dtype=work)
        bad = np.zeros(n, dtype=np.int8)
        field = None
    else:
        p = (
            np.ones((n, batch), dtype=work)
            if pump > 0
            else np.zeros((1, 1), dtype=work)
        )
        u = np.empty((n, batch), dtype=work)
        field = np.empty((n, batch), dtype=work)
        bad = np.zeros((n, batch), dtype=np.int8)

    status = "max_steps"
    steps_run = 0

    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if incremental:
                try:
                    dsb_inc_step_block(
                        Jw, hw, xf, yf, f, s_prev, ds, changed_idx, bad,
                        k, k_end, n_steps, dt, c0, delta,
                        dtype_name == "float32",
                    )
                except KeyboardInterrupt:
                    steps_run = k_end
                    raise
                steps_run = k_end
            elif fused:
                try:
                    fused_step_block(
                        Jw, hw, xf, yf, p, u, bad,
                        k, k_end, n_steps, dt, c0, delta, A, gamma, threshold,
                        act, pump, heated, dtype_name == "float32",
                    )
                except KeyboardInterrupt:
                    # The nogil native kernel is not interrupted mid-call; the
                    # signal is delivered when it returns, so this block ran.
                    steps_run = k_end
                    raise
                steps_run = k_end
            else:
                for kk in range(k, k_end + 1):
                    steps_run = kk - 1
                    activation_2d(x, u, kk, n_steps, threshold, act)
                    np.matmul(Jw, u, out=field)
                    if not np.isfinite(field).all():
                        raise_nonfinite(
                            f"non-finite coupling field at step {kk}; J/h or dt "
                            "produced NaN/Inf"
                        )
                    batched_epilogue(
                        x, y, field, hw, p, bad, kk, n_steps, dt, c0, delta,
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

            # The wall-clock limit is a hard constraint and shares the early-stop
            # cadence.  A run that consumed the full budget is reported as
            # max_steps, not timeout.
            if (
                timeout_s is not None
                and k_end < n_steps
                and (time.monotonic() - start_time) >= timeout_s
            ):
                status = "timeout"
                break

            if early_stop_due(early, k_end):
                spins = spins_from_positions(x)
                energies = canonical_energies(ctx.J, ctx.h, spins)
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

    return make_outcome(ctx, x, steps_run, status, warnings)
