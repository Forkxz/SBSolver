"""Dense CPU backend: full fused/BLAS baseline or dSB option operators.

Operator selection is option-state first:

* both options off: ``dense_cpu_fused`` for ``N <= 256 and B == 1`` and
  ``dense_cpu_blas`` otherwise (the pre-feature automatic ``dense_cpu_dsb_inc``
  selection for ``dsb`` ``B=1`` ``N>256`` is removed);
* incremental: ``dense_cpu_dsb_inc`` (``B=1``) / ``dense_cpu_dsb_inc_batch``;
* freeze: ``dense_cpu_freeze_only`` / ``dense_cpu_freeze_only_batch``;
* both: ``dense_cpu_dsb_inc_freeze`` / ``dense_cpu_dsb_inc_freeze_batch``.

All paths implement the same unified skeleton and share early-stop, timeout,
interrupt, and non-finite handling.
"""

from __future__ import annotations

import time

import numpy as np

from .kernels.dense_cpu import (
    activation_2d,
    batched_epilogue,
    fused_step_block,
)
from .kernels.dsb_options import (
    MODE_BOTH,
    MODE_FREEZE,
    MODE_INCREMENTAL,
    dense_half_weights_exact,
    dense_initial_field_1d,
    dense_initial_field_2d,
    dsb_option_blocks,
    dsb_option_step_1d,
    dsb_option_step_2d,
    dsb_packed_freeze_block,
    pack_dense_uniform_weights,
)
from .protocol import (
    activation_code,
    canonical_energies,
    check_period,
    early_stop_due,
    early_stop_update,
    make_outcome,
    pump_code,
    raise_nonfinite,
    require_operator,
    select_operator_name,
    spins_from_positions,
    validate_context,
)


def _diagnostics_payload(
    ctx,
    flip_counts,
    steps_run,
    touched_nnz,
    skipped_spins,
    computed_field_rows,
    initial_full_field_computed,
):
    if not bool(getattr(ctx, "diagnostics", False)):
        return None
    return {
        "per_step_flips": tuple(int(v) for v in flip_counts[: int(steps_run)]),
        "touched_nnz": int(touched_nnz),
        "computed_field_rows": int(computed_field_rows),
        "skipped_spins": int(skipped_spins),
        "initial_full_field_computed": bool(initial_full_field_computed),
        "elapsed_s": float(time.monotonic() - float(ctx.start_time)),
    }


def _try_packed_freeze(J, n, batch, max_dense_bytes):
    if max_dense_bytes <= 0 or n > 1 << 24:
        return None

    from ..guardrails import dense_memory_estimate_bytes, effective_memory_limit

    words = (n + 63) // 64
    workspace = 8 * words * (2 * n + batch + 1) + 4 * n
    estimate = dense_memory_estimate_bytes(n, batch, J.itemsize)
    if estimate + workspace > effective_memory_limit(max_dense_bytes, "cpu"):
        return None

    try:
        nonzero = np.empty((n, words), dtype=np.uint64)
        positive = np.empty_like(nonzero)
        degree = np.empty(n, dtype=np.int32)
        # Every partial row sum is exactly representable: the magnitude is a
        # power of two, the signed count fits FP32, and the product is bounded.
        scale = pack_dense_uniform_weights(J, nonzero, positive, degree, float(np.finfo(J.dtype).max) / n)
        if scale == 0.0:
            return None
        spin_bits = np.empty((batch, words), dtype=np.uint64)
        dirty_words = np.empty(words, dtype=np.uint64)
    except MemoryError:
        return None
    return nonzero, positive, degree, spin_bits, dirty_words, J.dtype.type(scale)


def _run_dsb_options(ctx, dtype_name, n, batch):
    """Execute one dsb option-state solve on ``(dense, cpu)``."""

    from ..options import accumulator_dtype, assert_pump_monotonic

    n_steps = int(ctx.n_steps)
    assert_pump_monotonic(n_steps)
    inc = bool(ctx.incremental)
    frz = bool(ctx.freeze_wall_spins)
    mode = MODE_BOTH if inc and frz else MODE_INCREMENTAL if inc else MODE_FREEZE

    is32 = dtype_name == "float32"
    work = np.float32 if is32 else np.float64
    acc_name = accumulator_dtype("dense", "cpu", dtype_name)
    if acc_name not in ("float32", "float64"):
        acc_name = dtype_name
    acc_dtype = np.float32 if acc_name == "float32" else np.float64
    Jw = ctx.J.astype(work, copy=False)
    hw = ctx.h.astype(work, copy=False)
    delta = float(ctx.variant.delta)
    dt = float(ctx.dt)
    c0 = float(ctx.c0)

    x = np.array(ctx.x0, dtype=work, order="F", copy=True)
    y = np.array(ctx.y0, dtype=work, order="F", copy=True)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise_nonfinite("initial state contains NaN or Inf")

    early = ctx.early_stop
    period = check_period(early)
    timeout_s = None if ctx.timeout_s is None else float(ctx.timeout_s)
    trace = ctx.trace_capture
    diag_enabled = bool(ctx.diagnostics)
    blockwise = (
        n_steps >= 128 and trace is None and not diag_enabled
        and early is None and timeout_s is None
    )
    e_prev = None
    streak = np.zeros(batch, dtype=np.int64)
    flip_counts = np.zeros(n_steps if diag_enabled else 1, dtype=np.int64)
    totals = np.zeros(3, dtype=np.int64)  # touched, skipped, computed rows

    # Keep the original C-order BLAS operands/output for initialization; only
    # the resident state moves into a contiguous layout per trajectory.
    shape = (n, batch)
    hold = np.empty(shape, dtype=acc_dtype, order="C")
    s_prev = np.empty(shape, dtype=work, order="C")
    np.greater_equal(x, 0.0, out=s_prev)
    s_prev *= 2.0
    s_prev -= 1.0
    if inc:
        if acc_dtype == work:
            np.matmul(Jw, s_prev, out=hold)
        else:
            hold[:] = np.matmul(Jw, s_prev).astype(acc_dtype, copy=False)
    elif batch == 1:
        dense_initial_field_1d(Jw, hw, x[:, 0], hold[:, 0])
    else:
        dense_initial_field_2d(Jw, hw, x, hold)
    if not np.isfinite(hold).all():
        raise_nonfinite("non-finite initial local field")
    if inc:
        with np.errstate(over="ignore", invalid="ignore"):
            if not np.isfinite(hold + hw[:, None]).all():
                raise_nonfinite("non-finite initial local field")

    hold = np.asfortranarray(hold)
    s_prev = np.asfortranarray(s_prev)
    skip = np.zeros(shape, dtype=np.uint8, order="F")
    dirty = np.zeros(shape, dtype=np.uint8, order="F")
    ds = np.empty(shape, dtype=work, order="F")
    bad = np.zeros(shape, dtype=np.int8, order="F")
    changed_idx = np.empty((batch, n), dtype=np.int64)
    packed = _try_packed_freeze(Jw, n, batch, ctx.max_dense_bytes) if blockwise and not inc else None
    exact_half = blockwise and not inc and packed is None and dense_half_weights_exact(Jw)
    u_scratch = np.empty(n if exact_half else 1, dtype=work)

    progress = np.zeros(1, dtype=np.int64)
    if packed is not None:
        option_block = dsb_packed_freeze_block
        block_state = (
            hw, x.T, y.T, hold.T, s_prev.T, skip.T, ds.T, changed_idx, bad.T, progress, *packed,
        )
        block_extra = ()
    elif blockwise:
        option_block = dsb_option_blocks[mode]
        block_state = (
            Jw, hw, x.T, y.T, hold.T, s_prev.T, skip.T, dirty.T, u_scratch,
            ds.T, changed_idx, bad.T, progress,
        )
        block_extra = (exact_half,)
    elif batch == 1:
        step_state = (
            Jw, hw, x[:, 0], y[:, 0], hold[:, 0], s_prev[:, 0], skip[:, 0],
            dirty[:, 0], u_scratch, ds[:, 0], changed_idx[0], bad[:, 0],
            totals, flip_counts,
        )
    else:
        step_state = (
            Jw, hw, x, y, hold, s_prev, skip, dirty, u_scratch, ds, changed_idx,
            bad, totals, flip_counts,
        )

    def check_bad(kk):
        if bad.any():
            raise_nonfinite(
                f"non-finite field or state at step {kk}; "
                "reduce dt or rescale the problem"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise_nonfinite(f"non-finite position/momentum at step {kk}")

    status = "max_steps"
    steps_run = 0
    try:
        k = 1
        while k <= n_steps:
            k_end = min(k + period - 1, n_steps)
            if blockwise:
                option_block(*block_state, k, k_end, n_steps, dt, c0, delta, *block_extra)
                steps_run = int(progress[0])
            else:
                for kk in range(k, k_end + 1):
                    if batch == 1:
                        dsb_option_step_1d(
                            *step_state, kk, n_steps, dt, c0, delta, is32, mode, diag_enabled,
                        )
                    else:
                        dsb_option_step_2d(
                            *step_state, kk, n_steps, dt, c0, delta, is32, mode, diag_enabled,
                        )
                    steps_run = kk
                    if trace is not None:
                        field = hold + hw[:, None] if inc else hold
                        trace.record(kk - 1, x, y, h=field, skip=skip)
            check_bad(steps_run)
            if (
                timeout_s is not None
                and k_end < n_steps
                and (time.monotonic() - float(ctx.start_time)) >= timeout_s
            ):
                status = "timeout"
                break
            if early_stop_due(early, k_end):
                spins = spins_from_positions(x)
                energies = canonical_energies(ctx.J, ctx.h, spins)
                e_prev, streak, stop = early_stop_update(energies, e_prev, streak, early)
                if stop and k_end < n_steps:
                    status = "converged"
                    break
            k = k_end + 1
    except KeyboardInterrupt:
        if blockwise:
            steps_run = int(progress[0])
        if steps_run == 0:
            raise
        check_bad(steps_run)
        status = "interrupted"

    diagnostics = _diagnostics_payload(
        ctx, flip_counts, steps_run, int(totals[0]), int(totals[1]), int(totals[2]), True,
    )
    return make_outcome(ctx, x, steps_run, status, (), diagnostics)


def run(ctx):
    """Execute one solve on ``(dense, cpu)`` and return a ``BackendOutcome``."""

    dtype_name, n, batch = validate_context(ctx, "dense", "cpu")
    operator = require_operator(
        select_operator_name(
            "dense",
            "cpu",
            ctx.variant.name,
            dtype_name,
            batch,
            n,
            0,
            incremental=bool(getattr(ctx, "incremental", False)),
            freeze_wall_spins=bool(getattr(ctx, "freeze_wall_spins", False)),
        ),
        "dense",
        "cpu",
    )

    if dtype_name in ("float16", "int8"):
        from .low_precision_cpu import run_low_precision

        return run_low_precision(ctx, dtype_name, n, batch)

    if operator in {
        "dense_cpu_dsb_inc",
        "dense_cpu_dsb_inc_batch",
        "dense_cpu_freeze_only",
        "dense_cpu_freeze_only_batch",
        "dense_cpu_dsb_inc_freeze",
        "dense_cpu_dsb_inc_freeze_batch",
    }:
        return _run_dsb_options(ctx, dtype_name, n, batch)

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
    diag_enabled = bool(getattr(ctx, "diagnostics", False))
    trace = getattr(ctx, "trace_capture", None)
    stepwise = trace is not None or diag_enabled
    flip_counts = (
        np.zeros(n_steps, dtype=np.int64)
        if diag_enabled
        else np.zeros(1, dtype=np.int64)
    )
    s_prev_diag = spins_from_positions(x).astype(np.int8, copy=True) if diag_enabled else None

    def _count_flips(kk):
        if s_prev_diag is None:
            return
        spins_now = spins_from_positions(x)
        flip_counts[kk - 1] = int(np.count_nonzero(spins_now != s_prev_diag))
        np.copyto(s_prev_diag, spins_now)

    if fused:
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
            if fused:
                try:
                    if stepwise:
                        for kk in range(k, k_end + 1):
                            steps_run = kk - 1
                            fused_step_block(
                                Jw, hw, xf, yf, p, u, bad,
                                kk, kk, n_steps, dt, c0, delta, A, gamma,
                                threshold, act, pump, heated,
                                dtype_name == "float32",
                            )
                            steps_run = kk
                            _count_flips(kk)
                            if trace is not None:
                                trace.record(kk - 1, x, y, h=None, skip=None)
                    else:
                        fused_step_block(
                            Jw, hw, xf, yf, p, u, bad,
                            k, k_end, n_steps, dt, c0, delta, A, gamma,
                            threshold, act, pump, heated,
                            dtype_name == "float32",
                        )
                        steps_run = k_end
                except KeyboardInterrupt:
                    # The nogil native kernel is not interrupted mid-call; the
                    # signal is delivered when it returns, so this block ran.
                    steps_run = k_end
                    raise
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
                    _count_flips(kk)
                    if trace is not None:
                        trace.record(kk - 1, x, y, h=None, skip=None)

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

    diagnostics = (
        _diagnostics_payload(ctx, flip_counts, steps_run, 0, 0, n * steps_run, False)
        if diag_enabled
        else None
    )
    return make_outcome(ctx, x, steps_run, status, warnings, diagnostics)
