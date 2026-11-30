"""Pure NumPy Tier-1 oracle (never a solver hot path).

``ReferenceSolver`` implements the exact unified skeleton for all Tier-A and
Tier-B variants (and the Tier-C ``usb``/``asb`` formulas for convenience) in
float64.  It is the semantic reference for cross-backend equivalence tests.

Usage::

    result = ReferenceSolver().solve(
        J, h, variant="tsb-log", n_steps=200, dt=0.1, x0=x0, y0=y0
    )
    result.spins        # (N, B) int8 spins in {-1, +1}
    result.energies     # (B,) canonical E_std
    result.steps_run    # actual completed steps
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .config import EarlyStopConfig, SolverConfig
from .early_stop import StopWindow
from .energy import canonical_energies, matvec
from .errors import NonFiniteError, SolveInterruptedError
from .guardrails import (
    assert_finite,
    compute_c0,
    critical_dt,
    gershgorin_lambda_min,
    resolve_dt,
    resolve_init_range,
    resolve_initial_states,
)
from .variants import VARIANT_SPECS, activation_values, resolve_variant_params
from .variants.base import sgni, wall_reset

__all__ = [
    "ReferenceResult",
    "ReferenceSolver",
    "reference_solve",
    "matvec",
    "soft_sign",
    "single_step_field",
]


@dataclass(frozen=True)
class ReferenceResult:
    """Result of a pure-NumPy oracle run (spins are ``(N, B)`` int8)."""

    spins: np.ndarray
    energies: np.ndarray
    steps_run: int
    status: str
    warnings: tuple[str, ...] = ()
    variant: str = ""
    dt: float = 0.0
    c0: float = 0.0
    final_x: np.ndarray | None = None
    final_y: np.ndarray | None = None

    @property
    def spins_1d(self) -> np.ndarray:
        return self.spins[:, 0]

    @property
    def best_index(self) -> int:
        return int(np.argmin(self.energies))


soft_sign = sgni


def single_step_field(
    J,
    h,
    u,
    *,
    activation: str = "identity",
    k: int = 1,
    n_steps: int = 1,
    threshold: int = 8,
    **params,
) -> np.ndarray:
    """Coupling field ``matvec(J, phi(u)) + h`` for a fixed input ``u``."""
    vec = np.asarray(u, dtype=np.float64)
    shape = vec.shape
    if vec.ndim == 1:
        vec2 = vec[:, None]
    else:
        vec2 = vec
    activated = activation_values(
        activation, vec2, k=k, n_steps=n_steps, threshold=threshold, **params
    )
    h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
    field = matvec(J, activated) + h_vec[:, None]
    if len(shape) == 1:
        return field[:, 0]
    return field


class ReferenceSolver:
    """Unoptimized NumPy implementation of the unified SB skeleton."""

    def __init__(
        self,
        variant: str = "dsb",
        n_steps: int = 1000,
        dt: float | None = None,
        init_range: float | None = None,
        seed: int = 0,
        batch_size: int = 1,
        variant_params=None,
        early_stop: EarlyStopConfig | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self._config = SolverConfig(
            variant=variant,
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=n_steps,
            dt=dt,
            init_range=init_range,
            batch_size=batch_size,
            seed=seed,
            early_stop=early_stop,
            timeout_s=timeout_s,
            variant_params={} if variant_params is None else variant_params,
        )

    @property
    def config(self) -> SolverConfig:
        return self._config

    def _effective_config(
        self,
        *,
        variant,
        n_steps,
        dt,
        init_range,
        seed,
        batch_size,
        variant_params,
        early_stop,
        timeout_s,
    ) -> SolverConfig:
        cfg = self._config
        if all(
            value is None
            for value in (
                variant,
                n_steps,
                dt,
                init_range,
                seed,
                batch_size,
                variant_params,
                early_stop,
                timeout_s,
            )
        ):
            return cfg
        return SolverConfig(
            variant=cfg.variant if variant is None else variant,
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=cfg.n_steps if n_steps is None else n_steps,
            dt=cfg.dt if dt is None else dt,
            init_range=cfg.init_range if init_range is None else init_range,
            batch_size=cfg.batch_size if batch_size is None else batch_size,
            seed=cfg.seed if seed is None else seed,
            early_stop=cfg.early_stop if early_stop is None else early_stop,
            timeout_s=cfg.timeout_s if timeout_s is None else timeout_s,
            variant_params=(
                dict(cfg.variant_params)
                if variant_params is None
                else dict(variant_params)
            ),
        )

    def solve(
        self,
        J,
        h=None,
        *,
        variant: str | None = None,
        n_steps: int | None = None,
        dt: float | None = None,
        x0=None,
        y0=None,
        init_range: float | None = None,
        seed: int | None = None,
        batch_size: int | None = None,
        variant_params=None,
        early_stop: EarlyStopConfig | None = None,
        timeout_s: float | None = None,
    ) -> ReferenceResult:
        """Run the oracle with optional per-call overrides."""
        if batch_size is None:
            if x0 is not None and np.asarray(x0).ndim == 2:
                batch_size = int(np.asarray(x0).shape[1])
            elif y0 is not None and np.asarray(y0).ndim == 2:
                batch_size = int(np.asarray(y0).shape[1])
        cfg = self._effective_config(
            variant=variant,
            n_steps=n_steps,
            dt=dt,
            init_range=init_range,
            seed=seed,
            batch_size=batch_size,
            variant_params=variant_params,
            early_stop=early_stop,
            timeout_s=timeout_s,
        )
        spec = VARIANT_SPECS[cfg.variant]
        params = resolve_variant_params(cfg.variant, dict(cfg.variant_params))

        n = int(J.shape[0])
        if h is None:
            h_vec = np.zeros(n, dtype=np.float64)
        else:
            h_vec = np.asarray(h, dtype=np.float64).reshape(-1)
        if h_vec.shape[0] != n:
            raise ValueError("h must have length N")

        c0 = compute_c0(J, h_vec)
        lam_min = gershgorin_lambda_min(J)
        if cfg.variant == "asb" and cfg.dt is None:
            dt_value, dt_warnings = 0.25, ()
        else:
            dt_value, dt_warnings = resolve_dt(
                cfg.dt, critical_dt(c0, lam_min)
            )
        r0 = resolve_init_range(cfg.init_range, spec)
        x, y = resolve_initial_states(
            x0, cfg.seed, n, cfg.batch_size, r0
        )
        if y0 is not None:
            arr = np.asarray(y0, dtype=np.float64)
            if arr.ndim == 1:
                y[:, :] = arr[:, None]
            else:
                y[:, :] = arr
            if not np.all(np.isfinite(y)):
                raise NonFiniteError(
                    "y0 contains NaN or inf",
                    remedy="supply a finite initial momentum",
                )

        window = StopWindow(cfg.early_stop, cfg.batch_size) if cfg.early_stop else None
        status = "max_steps"
        steps_run = 0
        start_time = time.monotonic()
        pump_state = (
            np.ones_like(x)
            if spec.pump == "per_spin"
            else None
        )
        delta = float(params.get("delta", 1.0))
        A = float(params.get("A", 0.2))
        gamma = float(params.get("gamma", 0.06))
        K = float(params.get("K", 1.0))
        M = int(params.get("M", 4))

        try:
            for k in range(1, int(cfg.n_steps) + 1):
                p_k = float(k) / float(cfg.n_steps)
                if cfg.variant == "asb":
                    dm = dt_value / float(M)
                    for _ in range(int(M)):
                        x = x + dm * y * delta
                        y = y - (K * x ** 3 + (delta - p_k) * x) * dm
                    field = matvec(J, x) + h_vec[:, None]
                    y = y + c0 * dt_value * field
                else:
                    y_prev = y.copy() if spec.heating else None
                    u = activation_values(
                        spec.activation, x, k=k, n_steps=cfg.n_steps, **params
                    )
                    field = matvec(J, u) + h_vec[:, None]
                    if pump_state is not None:
                        denom = float(int(cfg.n_steps) - k + 1)
                        if denom < 1.0:
                            denom = 1.0
                        pump_state -= (1.0 - A * x ** 2) * pump_state / denom
                        pump = -pump_state * x
                    else:
                        pump = -(delta - p_k) * x
                    y = y + (pump + c0 * field) * dt_value
                    x = x + delta * y * dt_value
                    if spec.heating:
                        y = y + (gamma * dt_value) * y_prev
                    wall_reset(x, y)
                assert_finite("position", x, "reduce dt and retry")
                assert_finite("momentum", y, "reduce dt and retry")
                assert_finite("coupling field", field, "check the problem data")
                steps_run = k

                period = window.sampling_period if window is not None else 1
                if (
                    cfg.timeout_s is not None
                    and k < int(cfg.n_steps)
                    and k % period == 0
                ):
                    if time.monotonic() - start_time > float(cfg.timeout_s):
                        status = "timeout"
                        break
                if window is not None and window.due(k):
                    proxy = canonical_energies(
                        J, h_vec, sgni(x).astype(np.float64)
                    )
                    if window.update(k, proxy) and k < int(cfg.n_steps):
                        status = "converged"
                        break
        except KeyboardInterrupt as exc:
            if steps_run == 0:
                raise SolveInterruptedError(
                    "oracle solve was interrupted before the first completed step",
                    remedy="retry the solve or increase the time budget",
                ) from exc
            status = "interrupted"

        spins = sgni(x).astype(np.int8)
        if sp.issparse(J):
            lengths = np.diff(J.indptr)
            isolated = lengths == 0
            if np.any(lengths):
                nonempty = lengths != 0
                starts = np.asarray(J.indptr[:-1], dtype=np.int64)[nonempty]
                counts = np.zeros(int(J.shape[0]), dtype=np.int64)
                counts[nonempty] = np.add.reduceat(
                    (J.data != 0).astype(np.int64, copy=False), starts
                )
                isolated = counts == 0
        else:
            isolated = np.all(np.asarray(J) == 0, axis=1)
        if np.any(isolated):
            spins[isolated, :] = np.where(h_vec[isolated] >= 0.0, 1, -1)[:, None]
        energies = canonical_energies(J, h_vec, spins.astype(np.float64))
        return ReferenceResult(
            spins=spins,
            energies=np.asarray(energies, dtype=np.float64),
            steps_run=int(steps_run),
            status=status,
            warnings=tuple(dt_warnings),
            variant=cfg.variant,
            dt=float(dt_value),
            c0=float(c0),
            final_x=np.array(x, copy=True),
            final_y=np.array(y, copy=True),
        )


def reference_solve(J, h=None, **kwargs) -> ReferenceResult:
    """Convenience wrapper: ``ReferenceSolver().solve(J, h, **kwargs)``."""
    return ReferenceSolver().solve(J, h, **kwargs)
