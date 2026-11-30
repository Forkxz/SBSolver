"""Vectorized early-stop window.

The predicate is evaluated after the wall reset at every step ``k`` with
``k >= min_steps`` and ``k % sampling_period == 0``.  For each trajectory the
canonical spin-energy proxy ``E_std(sgni(x))`` is compared with the previous
sample; ``patience`` consecutive samples within ``convergence_threshold``
terminate the solve with ``status="converged"``.

The energy proxy goes through the selected storage operator (sparse paths use
``J.dot(s)`` and never densify).
"""

from __future__ import annotations

import numpy as np

from .energy import canonical_energies
from .errors import ProblemValidationError
from .variants.base import sgni

__all__ = ["StopWindow", "energy_proxy"]


class StopWindow:
    """Reusable early-stop state tracker (one instance per solve)."""

    def __init__(self, config, batch_size: int) -> None:
        self.sampling_period = int(config.sampling_period)
        self.convergence_threshold = float(config.convergence_threshold)
        self.min_steps = int(config.min_steps)
        self.patience = int(config.patience)
        self.batch_size = int(batch_size)
        if self.sampling_period < 1:
            raise ProblemValidationError(
                "early_stop.sampling_period must be >= 1",
                remedy="choose a positive sampling period",
            )
        if self.batch_size < 1:
            raise ProblemValidationError(
                "batch_size must be >= 1",
                remedy="supply at least one trajectory",
            )
        self._previous: np.ndarray | None = None
        self._streak = np.zeros(self.batch_size, dtype=np.int64)
        self.samples = 0

    def due(self, k: int) -> bool:
        """True when the stop window should be evaluated after step ``k``."""
        return int(k) >= self.min_steps and int(k) % self.sampling_period == 0

    # Alias used by some call sites.
    def should_check(self, k: int) -> bool:
        return self.due(k)

    def update(self, k: int, energies) -> bool:
        """Feed the sampled per-trajectory energies; return True on convergence."""
        values = np.asarray(energies, dtype=np.float64).reshape(-1)
        if values.shape[0] != self.batch_size:
            raise ProblemValidationError(
                f"early-stop window received {values.shape[0]} energies for "
                f"batch_size={self.batch_size}",
                remedy="supply one canonical energy per trajectory",
            )
        if self._previous is None:
            self._previous = values.copy()
            self._streak[:] = 0
            self.samples = 1
            return False
        within = np.abs(values - self._previous) <= self.convergence_threshold
        self._streak = np.where(within, self._streak + 1, 0).astype(np.int64)
        self._previous = values.copy()
        self.samples += 1
        return bool(np.all(self._streak >= self.patience))

    def check(self, k: int, energies):
        """Return ``(due, should_stop)`` for step ``k``."""
        if not self.due(k):
            return False, False
        return True, self.update(k, energies)

    def reset(self) -> None:
        self._previous = None
        self._streak[:] = 0
        self.samples = 0


def energy_proxy(J, h, x) -> np.ndarray:
    """Canonical energy of ``sgni(x)`` for each trajectory (``(N, B) -> (B,)``)."""
    array = np.asarray(x)
    if array.ndim == 1:
        array = array[:, None]
    spins = sgni(array).astype(np.float64)
    return canonical_energies(J, h, spins)
