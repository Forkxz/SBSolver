"""Heated variants (``hbsb``, ``hdsb``).

Heating snapshots ``y_prev`` before the momentum update and injects
``gamma * dt * y_prev`` after the position update but *before* the inelastic
wall reset, so the wall reset has final authority.
"""

from __future__ import annotations

from .base import final_spins, heating_injection, identity_activation, sgni, wall_reset

ACTIVATION = "identity"
PUMP = "global"
HEATING = True
DEFAULT_R0 = 1.0
DEFAULT_GAMMA = 0.06


def apply_heating(y, y_prev, gamma: float = DEFAULT_GAMMA, dt: float = 1.0):
    """Return the heated momentum ``y + gamma * dt * y_prev``."""
    return heating_injection(y, y_prev, gamma, dt)


magnetic_activation = identity_activation


__all__ = [
    "ACTIVATION",
    "PUMP",
    "HEATING",
    "DEFAULT_R0",
    "DEFAULT_GAMMA",
    "apply_heating",
    "final_spins",
    "sgni",
    "wall_reset",
]
