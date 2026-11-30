"""Deterministic fixtures, markers, and GPU gating for the sbsolver test suite.

Fixtures are deterministic synthetic problems with fixed seeds.

``torch`` is never imported at collection time: availability of the optional
extra is probed with :func:`importlib.util.find_spec`, and CUDA availability is
checked lazily by :func:`require_cuda` only when a GPU test actually runs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import _sbhelpers as H  # noqa: E402  (path insertion must happen first)

HAS_TORCH = importlib.util.find_spec("torch") is not None

requires_torch = H.requires_torch
cuda_available = H.cuda_available
require_cuda = H.require_cuda


@pytest.fixture
def seed() -> int:
    return 7


@pytest.fixture
def ring_problem():
    """Small non-degenerate ferromagnetic ring (N = 6), seed-independent."""
    from sbsolver import Problem

    return Problem.from_ising(H.make_ring(6))


@pytest.fixture
def path_problem():
    """Small non-degenerate path graph (N = 7)."""
    from sbsolver import Problem

    return Problem.from_ising(H.make_path(7))


@pytest.fixture
def qubo_problem():
    """Two-variable QUBO worked example from the energy-convention contract."""
    from sbsolver import Problem

    return Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])


@pytest.fixture
def small_sparse_problem():
    """Deterministic symmetric CSR Ising problem (N = 16)."""
    from sbsolver import Problem

    return Problem.from_ising(H.small_sparse_ising(16, seed=3))


@pytest.fixture
def star_ising():
    """Star graph with a non-trivial dt_crit (N = 64)."""
    return H.make_star(64), np.zeros(64)


@pytest.fixture
def rng():
    """Fixed deterministic NumPy generator for test-local synthetic data."""
    return np.random.default_rng(20261127)
