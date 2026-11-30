"""Ballistic simulated bifurcation (``bsb``): identity activation."""

from __future__ import annotations

from .base import final_spins, identity_activation, sgni, wall_reset

ACTIVATION = "identity"
PUMP = "global"
HEATING = False
DEFAULT_R0 = 0.01


def activation(x, k=None, n_steps=None):
    """``u_i = x_i``."""
    return identity_activation(x, k=k, n_steps=n_steps)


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
