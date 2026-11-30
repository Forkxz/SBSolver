"""Lazily imported JIT initializer for large problems.

This module is imported only from :func:`sbsolver.rng.initial_states` when
``n_spins * batch_size`` reaches the large-problem threshold.  Keeping the
Numba import out of ``rng.py`` preserves the lightweight import and the
``N = 100,000`` sparse memory gate; the compiled path is used only where the
extra JIT memory is negligible relative to the problem state.

The kernel implements the *exact* frozen feedback stream:
``state = mix(state)`` with ``mix(z) = finalize(z + GAMMA)``, and it is
bit-identical to the pure-Python/scalar reference.
"""

from __future__ import annotations

import numpy as np
from numba import njit

MASK64 = 0xFFFFFFFFFFFFFFFF
GAMMA64 = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_TWO_POW_53 = 1.0 / 9007199254740992.0


@njit(nogil=True, inline="always")
def _mix_u64(state):
    z = state + np.uint64(GAMMA64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_C1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_C2)
    return z ^ (z >> np.uint64(31))


@njit(nogil=True, cache=True)
def initial_states_numba(seed, n_spins, batch_size, r0):
    """Compiled exact SplitMix64 feedback stream for ``(n_spins, batch_size)``."""
    x = np.empty((n_spins, batch_size), dtype=np.float64)
    y = np.empty((n_spins, batch_size), dtype=np.float64)
    base = np.uint64(seed)
    mask = np.uint64(MASK64)
    for b in range(batch_size):
        state = _mix_u64((base + np.uint64(b)) & mask)
        for i in range(n_spins):
            state = _mix_u64(state)
            u = np.float64(state >> np.uint64(11)) * _TWO_POW_53
            x[i, b] = r0 * (2.0 * u - 1.0)
            state = _mix_u64(state)
            u = np.float64(state >> np.uint64(11)) * _TWO_POW_53
            y[i, b] = r0 * (2.0 * u - 1.0)
    return x, y
