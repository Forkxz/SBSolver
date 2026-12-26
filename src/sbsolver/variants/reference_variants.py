"""Tier-C reference interpreter for ``usb`` and ``asb``.

Tier-C variants use this generic integrator on both CPU storages. Low
precision replaces the ordinary matvec with a packed CPU coupling product.
GPU solves use the native dense/sparse GPU backends.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..early_stop import StopWindow
from ..energy import canonical_energies, matvec
from ..errors import NonFiniteError, SolveInterruptedError
from ..guardrails import assert_finite
from ..variants.base import sgni, uniform_activation, wall_reset

__all__ = ["ReferenceOutcome", "run_reference_variant", "TIER_C_VARIANTS"]

TIER_C_VARIANTS = ("usb", "asb")


@dataclass(frozen=True)
class ReferenceOutcome:
    """Backend-outcome-compatible result of a Tier-C reference solve."""

    spins: np.ndarray  # (N, B) int8
    energies: np.ndarray  # (B,) float64 canonical E_std
    steps_run: int
    status: str
    warnings: tuple[str, ...] = ()


def run_reference_variant(
    J,
    h,
    *,
    variant: str,
    n_steps: int,
    dt: float,
    c0: float,
    x0,
    y0,
    delta: float = 1.0,
    threshold: int = 10,
    K: float = 1.0,
    M: int = 4,
    early_stop=None,
    timeout_s: float | None = None,
    start_time: float | None = None,
    dtype=None,
    trace_capture=None,
) -> ReferenceOutcome:
    """Run a Tier-C variant with the frozen reference formulas."""
    if variant not in TIER_C_VARIANTS:
        raise ValueError(f"not a Tier-C reference variant: {variant!r}")
    if start_time is None:
        start_time = time.monotonic()

    low_precision = dtype is not None and np.dtype(dtype).name in ("float16", "int8")
    if low_precision:
        from ..backends.low_precision_cpu import half_array, packed_field
        from ..backends.protocol import canonical_energies as score
    try:
        if low_precision:
            x = half_array(x0, "initial position")
            y = half_array(y0, "initial momentum")
        else:
            x = np.array(x0, dtype=np.float64, copy=True)
            y = np.array(y0, dtype=np.float64, copy=True)
    except KeyboardInterrupt as exc:
        raise SolveInterruptedError(
            "solve was interrupted before the first completed step",
            remedy="retry the solve or increase the time budget",
        ) from exc
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    if x.shape != y.shape:
        raise ValueError("x0 and y0 must have the same shape")
    batch_size = int(x.shape[1])
    h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
    field_at = (
        packed_field(J, h, np.dtype(dtype).name, batch_size)
        if low_precision else lambda u: matvec(J, u) + h_vec[:, None]
    )

    def energies_at(spins):
        if low_precision:
            return score(J, h_vec, spins, bounded_cast=True)
        return canonical_energies(J, h_vec, spins)

    window = StopWindow(early_stop, batch_size) if early_stop is not None else None
    status = "max_steps"
    steps_run = 0
    warnings: tuple[str, ...] = ()
    field = np.zeros_like(x)
    dm = float(dt) / float(M)

    try:
        for k in range(1, int(n_steps) + 1):
            p_k = float(k) / float(n_steps)
            if variant == "usb":
                u = uniform_activation(x, threshold=int(threshold))
                field = field_at(u)
                work_x = x.astype(np.float32) if low_precision else x
                work_y = y.astype(np.float32) if low_precision else y
                pump = -(float(delta) - p_k) * work_x
                y = work_y + (pump + float(c0) * field.astype(work_x.dtype, copy=False)) * float(dt)
                if low_precision:
                    y = half_array(y, "momentum")
                x = work_x + (float(delta) * y.astype(work_x.dtype, copy=False)) * float(dt)
                if low_precision:
                    x = half_array(x, "position")
                wall_reset(x, y)
            else:  # asb: adiabatic update without an inelastic wall
                for _ in range(int(M)):
                    work_x = x.astype(np.float32) if low_precision else x
                    work_y = y.astype(np.float32) if low_precision else y
                    x = work_x + dm * work_y * float(delta)
                    if low_precision:
                        x = half_array(x, "position")
                        work_x = x.astype(np.float32)
                    else:
                        work_x = x
                    y = work_y - (float(K) * work_x ** 3 + (float(delta) - p_k) * work_x) * dm
                    if low_precision:
                        y = half_array(y, "momentum")
                field = field_at(x)
                if low_precision:
                    y = half_array(
                        y.astype(np.float32) + float(c0) * float(dt) * field.astype(np.float32),
                        "momentum",
                    )
                else:
                    y = y + float(c0) * float(dt) * field
            assert_finite("position", x, "reduce dt and retry")
            assert_finite("momentum", y, "reduce dt and retry")
            assert_finite("coupling field", field, "check the problem data")
            steps_run = k
            if low_precision and trace_capture is not None:
                trace_capture.record(k - 1, x, y, h=None, skip=None)

            period = window.sampling_period if window is not None else 1
            if (
                timeout_s is not None
                and k < int(n_steps)
                and k % period == 0
            ):
                if time.monotonic() - start_time > float(timeout_s):
                    status = "timeout"
                    break
            if window is not None and window.due(k):
                proxy = energies_at(sgni(x))
                if window.update(k, proxy) and k < int(n_steps):
                    status = "converged"
                    break
    except KeyboardInterrupt as exc:
        if steps_run == 0:
            raise SolveInterruptedError(
                "solve was interrupted before the first completed step",
                remedy="retry the solve or increase the time budget",
            ) from exc
        status = "interrupted"

    spins = sgni(x).astype(np.int8)
    energies = energies_at(spins)
    if not np.all(np.isfinite(energies)):
        raise NonFiniteError(
            "non-finite canonical energy in the Tier-C reference path",
            remedy="check the problem data and dt",
        )
    return ReferenceOutcome(
        spins=spins,
        energies=np.asarray(energies, dtype=np.float64),
        steps_run=int(steps_run),
        status=status,
        warnings=warnings,
    )
