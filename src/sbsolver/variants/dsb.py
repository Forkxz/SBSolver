"""Discrete simulated bifurcation (``dsb``).

``dsb`` uses the deterministic sign activation ``u_i = sgni(x_i)`` on the
shared wall-bounded symplectic-Euler skeleton.
"""

from __future__ import annotations

from .base import final_spins, sgni, sign_activation, wall_reset

ACTIVATION = "sign"
PUMP = "global"
HEATING = False
DEFAULT_R0 = 0.1


def activation(x, k=None, n_steps=None):
    """``u_i = sgni(x_i)``."""
    return sign_activation(x, k=k, n_steps=n_steps)


__all__ = [
    "ACTIVATION",
    "PUMP",
    "HEATING",
    "DEFAULT_R0",
    "activation",
    "final_spins",
    "sgni",
    "wall_reset",
]
