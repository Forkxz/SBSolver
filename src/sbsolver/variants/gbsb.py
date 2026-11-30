"""Generalized ballistic SB (``gbsb``) with a per-spin adaptive pump."""

from __future__ import annotations

import numpy as np

from .base import final_spins, identity_activation, sgni, wall_reset

ACTIVATION = "identity"
PUMP = "per_spin"
HEATING = False
DEFAULT_R0 = 0.01
DEFAULT_A = 0.2


class PerSpinPump:
    """Per-spin pump state ``p_i`` for ``gbsb``.

    ``p_i`` starts at 1.0 and is updated *before* the momentum update at step
    ``k`` (1-based):

    ``p_i <- p_i - (1 - A * x_i**2) * p_i / (n_steps - k + 1)``
    """

    def __init__(self, shape, dtype=np.float64):
        self.p = np.ones(shape, dtype=dtype)

    def update(self, x, k: int, n_steps: int, A: float = DEFAULT_A):
        """Advance ``p_i`` in place and return the restoring term ``-p_i x_i``."""
        denom = float(n_steps - int(k) + 1)
        if denom < 1.0:
            denom = 1.0
        self.p -= (1.0 - float(A) * np.asarray(x) ** 2) * self.p / denom
        return -self.p * np.asarray(x)


def activation(x, k=None, n_steps=None):
    """``u_i = x_i``."""
    return identity_activation(x, k=k, n_steps=n_steps)


__all__ = [
    "ACTIVATION",
    "PUMP",
    "HEATING",
    "DEFAULT_R0",
    "DEFAULT_A",
    "PerSpinPump",
    "activation",
    "final_spins",
    "sgni",
    "wall_reset",
]
