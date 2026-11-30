"""Ternary simulated bifurcation (``tsb-log``, ``tsb-lin``, ``tsb-exp``)."""

from __future__ import annotations

from .base import (
    final_spins,
    sgni,
    ternary_activation,
    ternary_tau,
    wall_reset,
)

ACTIVATION = "ternary"
PUMP = "global"
HEATING = False

SCHEDULES = ("ternary_lin", "ternary_log", "ternary_exp")
DEFAULT_R0 = {"tsb-log": 0.01, "tsb-lin": 0.01, "tsb-exp": 0.8}
TAU0 = {"tsb-log": 0.0, "tsb-lin": 0.0, "tsb-exp": 0.35}


def tau(k: int, n_steps: int, schedule: str) -> float:
    """Dead-zone threshold ``tau_k`` for the requested schedule."""
    return ternary_tau(k, n_steps, schedule)


def activation(x, k: int, n_steps: int, schedule: str = "ternary_lin"):
    """Ternary activation with a schedule-derived dead zone."""
    return ternary_activation(x, k, n_steps, schedule)


__all__ = [
    "ACTIVATION",
    "PUMP",
    "HEATING",
    "SCHEDULES",
    "DEFAULT_R0",
    "TAU0",
    "activation",
    "final_spins",
    "sgni",
    "tau",
    "wall_reset",
]
