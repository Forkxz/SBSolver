"""Tier-C reference interpreter for ``usb`` and ``asb``.

Tier-C variants run through this pure-NumPy path on ``(dense, cpu)`` and
``(sparse, cpu)``.  GPU solves use the native dense/sparse GPU backends (see
``README.md``).  Sparse coupling matrices use ``J.dot(...)`` and
are never densified.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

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
) -> ReferenceOutcome:
    """Run a Tier-C variant with the frozen reference formulas."""
    if variant not in TIER_C_VARIANTS:
        raise ValueError(f"not a Tier-C reference variant: {variant!r}")
    if start_time is None:
        start_time = time.monotonic()

    try:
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
                field = matvec(J, u) + h_vec[:, None]
                pump = -(float(delta) - p_k) * x
                y = y + (pump + float(c0) * field) * float(dt)
                x = x + (float(delta) * y) * float(dt)
                wall_reset(x, y)
            else:  # asb: adiabatic update without an inelastic wall
                for _ in range(int(M)):
                    x = x + dm * y * float(delta)
                    y = y - (float(K) * x ** 3 + (float(delta) - p_k) * x) * dm
                field = matvec(J, x) + h_vec[:, None]
                y = y + float(c0) * float(dt) * field
            assert_finite("position", x, "reduce dt and retry")
            assert_finite("momentum", y, "reduce dt and retry")
            assert_finite("coupling field", field, "check the problem data")
            steps_run = k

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
                proxy = canonical_energies(J, h_vec, sgni(x).astype(np.float64))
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
    energies = canonical_energies(J, h_vec, spins.astype(np.float64))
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
