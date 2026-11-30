"""Deterministic SplitMix64 initialization shared by every backend.

Stream definition:

``state_0 = seed``; for trajectory ``t`` the per-trajectory seed is
``seed_t = splitmix64(seed + t)``; then for each variable two consecutive
``splitmix64_next`` draws produce ``x_i = r0 * (2u - 1)`` and
``y_i = r0 * (2u - 1)`` with ``u = (state >> 11) / 2**53``.

All randomness is CPU-generated once per solve; backend kernels never seed or
draw random numbers themselves.  Time-based seeding does not exist.

This module imports no JIT compiler at module load: ``import sbsolver`` must
stay lightweight for the sparse memory wall.  The state recurrence
``state <- mix(state + gamma)`` is sequential within a trajectory, so small
problems use a tight Python loop (vectorized across trajectories only when
the batch is large) and problems with ``n_spins * batch_size`` at or above
:data:`LARGE_INIT_ELEMENTS` use a lazily imported compiled kernel.  All paths
are bit-identical and preserve the frozen feedback stream.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "MASK64",
    "GAMMA64",
    "LARGE_INIT_ELEMENTS",
    "splitmix64",
    "splitmix64_next",
    "per_trajectory_seed",
    "derive_seed",
    "initial_states",
    "generate_initial_states",
    "warm_initial_states",
]

MASK64 = 0xFFFFFFFFFFFFFFFF
GAMMA64 = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_TWO_POW_53 = 1.0 / 9007199254740992.0  # 1 / 2**53

#: Above this batch size, vectorize the state recurrence across trajectories
#: (pure NumPy path).
_VECTORIZE_BATCH = 4

#: At or above this many initial values (``n_spins * batch_size``), use the
#: lazily imported compiled kernel.  Below it, the pure Python/NumPy path keeps
#: the sparse memory wall free of JIT import/compile overhead.
LARGE_INIT_ELEMENTS = 250_000


def splitmix64(seed: int) -> int:
    """Reference SplitMix64 mixing of ``seed`` (64-bit wraparound)."""
    z = (int(seed) + GAMMA64) & MASK64
    z = ((z ^ (z >> 30)) * _C1) & MASK64
    z = ((z ^ (z >> 27)) * _C2) & MASK64
    return (z ^ (z >> 31)) & MASK64


def splitmix64_next(state: int) -> int:
    """One SplitMix64 state transition; identical to :func:`splitmix64`."""
    return splitmix64(int(state))


def per_trajectory_seed(seed: int, trajectory_index: int) -> int:
    """``seed_t = splitmix64(seed + t)`` with 64-bit wraparound."""
    return splitmix64((int(seed) + int(trajectory_index)) & MASK64)


derive_seed = per_trajectory_seed


def _mix_array(states: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 mix with explicit uint64 wraparound."""
    z = states + np.uint64(GAMMA64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_C1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_C2)
    return z ^ (z >> np.uint64(31))


def _init_scalar(n_spins: int, batch_size: int, r0: float, seed: int):
    x = np.empty((n_spins, batch_size), dtype=np.float64)
    y = np.empty((n_spins, batch_size), dtype=np.float64)
    base = int(seed) & MASK64
    gamma = GAMMA64
    c1 = _C1
    c2 = _C2
    mask = MASK64
    two53 = _TWO_POW_53
    for b in range(batch_size):
        state = splitmix64((base + b) & mask)
        for i in range(n_spins):
            z = (state + gamma) & mask
            z = ((z ^ (z >> 30)) * c1) & mask
            z = ((z ^ (z >> 27)) * c2) & mask
            state = z ^ (z >> 31)
            u = (state >> 11) * two53
            x[i, b] = r0 * (2.0 * u - 1.0)
            z = (state + gamma) & mask
            z = ((z ^ (z >> 30)) * c1) & mask
            z = ((z ^ (z >> 27)) * c2) & mask
            state = z ^ (z >> 31)
            u = (state >> 11) * two53
            y[i, b] = r0 * (2.0 * u - 1.0)
    return x, y


def _init_vectorized(n_spins: int, batch_size: int, r0: float, seed: int):
    x = np.empty((n_spins, batch_size), dtype=np.float64)
    y = np.empty((n_spins, batch_size), dtype=np.float64)
    base = int(seed) & MASK64
    current = np.empty(batch_size, dtype=np.uint64)
    for b in range(batch_size):
        current[b] = np.uint64(splitmix64((base + b) & MASK64))
    shift = np.uint64(11)
    for i in range(n_spins):
        current = _mix_array(current)
        u = (current >> shift).astype(np.float64) * _TWO_POW_53
        x[i, :] = r0 * (2.0 * u - 1.0)
        current = _mix_array(current)
        u = (current >> shift).astype(np.float64) * _TWO_POW_53
        y[i, :] = r0 * (2.0 * u - 1.0)
    return x, y


def initial_states(seed: int, n_spins: int, batch_size: int = 1, r0: float = 1.0):
    """CPU-generated ``(x0, y0)`` arrays of shape ``(n_spins, batch_size)``.

    The same arrays are shared by all backends so that dense/sparse CPU and
    GPU trajectories start from bit-identical states.  No JIT compiler is
    imported or invoked.
    """
    if int(n_spins) < 1:
        raise ValueError("n_spins must be >= 1")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be >= 1")
    r0 = float(r0)
    if not np.isfinite(r0) or r0 <= 0.0:
        raise ValueError("r0 must be a finite positive number")
    n_spins = int(n_spins)
    batch_size = int(batch_size)
    if n_spins * batch_size >= LARGE_INIT_ELEMENTS:
        return _initial_states_compiled(int(seed), n_spins, batch_size, r0)
    if batch_size >= _VECTORIZE_BATCH:
        return _init_vectorized(n_spins, batch_size, r0, int(seed))
    return _init_scalar(n_spins, batch_size, r0, int(seed))


def _initial_states_compiled(seed: int, n_spins: int, batch_size: int, r0: float):
    """Lazy compiled path for large problems (imports Numba on first use)."""
    from ._rng_numba import initial_states_numba

    return initial_states_numba(
        np.uint64(seed & MASK64), n_spins, batch_size, r0
    )


def warm_initial_states(
    seed: int = 0, n_spins: int = 1, batch_size: int = 1, r0: float = 0.1
) -> None:
    """Compile/warm the large-problem initializer without a large allocation.

    Benchmark harnesses may call this before timing a large solve so that JIT
    compilation is not included in the reported solve time.  The compiled
    signature depends only on the argument types, so the default tiny shape is
    sufficient to warm the kernel used for ``N = 1,000,000``.
    """
    _initial_states_compiled(int(seed), int(n_spins), int(batch_size), float(r0))


generate_initial_states = initial_states
