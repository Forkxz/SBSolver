"""Numba kernels shared by the dense and sparse CPU backends.

The integration skeleton is written once and parameterised by integer slot
codes (activation, pump) and a heating flag.  Nothing here is variant-specific,
so adding a catalogue variant does not require editing a kernel.

Both ``float32`` and ``float64`` work arrays are supported through Numba's
automatic dtype specialisation.  Accumulators inherit the coupling dtype
(``h[i] - h[i]`` is the dtype-generic zero) so that the fused kernels stay in
the requested precision.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..protocol import (
    ACT_IDENTITY,
    ACT_LOG,
    ACT_SIGN,
    ACT_TERNARY_EXP,
    ACT_TERNARY_LIN,
    ACT_TERNARY_LOG,
    PUMP_GLOBAL,
)


@njit(nogil=True, inline="always")
def sgni_scalar(xi):
    """Deterministic sign with ``sgni(0) = +1``."""

    return 1.0 if xi >= 0.0 else -1.0


@njit(nogil=True, inline="always")
def activation_scalar(xi, k, n_steps, act_code, threshold):
    """Evaluate the coupling activation of one variable at 1-based step ``k``."""

    if act_code == ACT_IDENTITY:
        return xi
    if act_code == ACT_SIGN:
        return sgni_scalar(xi)
    if act_code == ACT_TERNARY_LIN or act_code == ACT_TERNARY_EXP or act_code == ACT_TERNARY_LOG:
        frac = (k - 1) / n_steps
        if act_code == ACT_TERNARY_LIN:
            tau = 0.7 * frac
        elif act_code == ACT_TERNARY_EXP:
            tau = 0.7 * math.pow(2.0, frac - 1.0)
        else:
            tau = 0.7 * math.log2(frac + 1.0)
        if abs(xi) <= tau:
            return 0.0
        return sgni_scalar(xi)
    if act_code == ACT_LOG:
        # LSB logarithmic quantization.
        ax = abs(xi)
        if ax <= 0.0:
            return 0.0
        level = math.ceil(math.log2(ax))
        if level > -threshold:
            return sgni_scalar(xi) * math.pow(2.0, level)
        return 0.0
    # Uniform quantization is Tier-C and never reaches a compiled backend.
    return 0.0


@njit(nogil=True)
def activation_1d(X, U, k, n_steps, threshold, act_code):
    n = X.shape[0]
    for i in range(n):
        U[i] = activation_scalar(X[i], k, n_steps, act_code, threshold)


@njit(nogil=True)
def activation_2d(X, U, k, n_steps, threshold, act_code):
    n, b = X.shape
    for i in range(n):
        for j in range(b):
            U[i, j] = activation_scalar(X[i, j], k, n_steps, act_code, threshold)


@njit(nogil=True)
def fused_step_block(
    J,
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
    """Dense single-trajectory fused kernel, steps ``k_start..k_end`` inclusive.

    ``J``, ``h``, ``x``, ``y``, ``p`` and ``u`` share one float dtype.  ``p`` is
    a length-1 scratch array on the global-pump path and the per-spin pump
    state (initialised to 1.0) on the GBSB path.
    """

    n = x.shape[0]
    for k in range(k_start, k_end + 1):
        # Slot 1: activation from the pre-update position.
        for i in range(n):
            u[i] = activation_scalar(x[i], k, n_steps, act_code, threshold)

        p_k = k / n_steps
        for i in range(n):
            acc = h[i] - h[i]  # dtype-generic zero
            for j in range(n):
                acc += J[i, j] * u[j]
            field = acc + h[i]
            if not math.isfinite(field):
                bad[i] = 1

            xi = x[i]
            y_prev = y[i]
            if pump_code == PUMP_GLOBAL:
                pump = -(delta - p_k) * xi
            else:
                # GBSB per-spin pump update, strictly before the momentum update.
                pi = p[i] - (1.0 - A * xi * xi) * p[i] / (n_steps - k + 1)
                p[i] = pi
                pump = -pi * xi

            yi = y_prev + (pump + c0 * field) * dt
            x_new = xi + delta * yi * dt
            if heated:
                # Slot 3: heating after the position update, before the wall.
                yi = yi + (gamma * dt) * y_prev
            if is32:
                yi = np.float32(yi)
                x_new = np.float32(x_new)

            if not math.isfinite(x_new) or not math.isfinite(yi):
                bad[i] = 1

            # The inelastic wall is the last operation of the step.
            if x_new > 1.0:
                x_new = 1.0
                yi = 0.0
            elif x_new < -1.0:
                x_new = -1.0
                yi = 0.0
            x[i] = x_new
            y[i] = yi


@njit(nogil=True)
def dsb_inc_step_block(
    J,
    h,
    x,
    y,
    f,
    s_prev,
    ds,
    changed_idx,
    bad,
    k_start,
    k_end,
    n_steps,
    dt,
    c0,
    delta,
    is32,
):
    """Incremental dSB local field with contiguous changed-row updates."""
    n = x.shape[0]
    for k in range(k_start, k_end + 1):
        p_k = k / n_steps
        for i in range(n):
            field = f[i] + h[i]
            if not math.isfinite(field):
                bad[i] = 1
            xi = x[i]
            y_prev = y[i]
            pump = -(delta - p_k) * xi
            yi = y_prev + (pump + c0 * field) * dt
            x_new = xi + delta * yi * dt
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

        n_changed = 0
        for i in range(n):
            s_new = 1.0 if x[i] >= 0.0 else -1.0
            d = s_new - s_prev[i]
            if d != 0.0:
                changed_idx[n_changed] = i
                ds[i] = d
                n_changed += 1
            s_prev[i] = s_new

        if n_changed:
            for c in range(n_changed):
                j = changed_idx[c]
                dj = ds[j]
                for i in range(n):
                    f[i] += J[j, i] * dj
            for i in range(n):
                if not math.isfinite(f[i]):
                    bad[i] = 1


@njit(nogil=True)
def batched_epilogue(
    X,
    Y,
    field,
    h,
    p,
    bad,
    k,
    n_steps,
    dt,
    c0,
    delta,
    A,
    gamma,
    pump_code,
    heated,
    is32,
):
    """Fused per-element epilogue for the BLAS/SpMM batch paths.

    ``field`` holds ``matvec(J, u)`` only; the native ``+h`` is applied here.
    Activation of ``X`` into the coupling buffer happens before the matmul.
    """

    n, b = X.shape
    p_k = k / n_steps
    for i in range(n):
        hi = h[i]
        for j in range(b):
            f = field[i, j] + hi
            if not math.isfinite(f):
                bad[i, j] = 1

            xi = X[i, j]
            y_prev = Y[i, j]
            if pump_code == PUMP_GLOBAL:
                pump = -(delta - p_k) * xi
            else:
                pi = p[i, j] - (1.0 - A * xi * xi) * p[i, j] / (n_steps - k + 1)
                p[i, j] = pi
                pump = -pi * xi

            yi = y_prev + (pump + c0 * f) * dt
            x_new = xi + delta * yi * dt
            if heated:
                yi = yi + (gamma * dt) * y_prev
            if is32:
                yi = np.float32(yi)
                x_new = np.float32(x_new)

            if not math.isfinite(x_new) or not math.isfinite(yi):
                bad[i, j] = 1

            if x_new > 1.0:
                x_new = 1.0
                yi = 0.0
            elif x_new < -1.0:
                x_new = -1.0
                yi = 0.0
            X[i, j] = x_new
            Y[i, j] = yi


@njit(nogil=True)
def spins_1d(X, out):
    n = X.shape[0]
    for i in range(n):
        out[i] = 1 if X[i] >= 0.0 else -1


@njit(nogil=True)
def spins_2d(X, out):
    n, b = X.shape
    for i in range(n):
        for j in range(b):
            out[i, j] = 1 if X[i, j] >= 0.0 else -1
