"""Integration test: dense CPU ``dsb`` on a small Ising problem.

Validates ``the public API contract`` (explicit configuration, no silent fallback),
``the results contract`` (energy invariants, receipt matches request), and
``the verification contract`` (independent energy recomputation).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def test_dense_cpu_dsb_small_ising():
    J = H.make_random_symmetric(16, seed=7, scale=1.0)
    h = np.linspace(-0.5, 0.5, 16)
    problem = sb.Problem.from_ising(J, h)

    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=50,
        seed=7,
    )
    solution = sb.solve(problem, cfg)

    # Valid assignment in the original variable order/domain.
    assert solution.values.shape == (16,)
    assert solution.values.dtype == np.int8
    assert set(np.unique(solution.values)).issubset({-1, 1})
    np.testing.assert_array_equal(problem.to_spins(solution.values), solution.values)

    # Independent energy recomputation.
    spins = problem.to_spins(solution.values)
    independent = H.canonical_energy(J, h, spins)
    assert abs(solution.energy - independent) <= 1e-6
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-6
    )
    assert solution.energy_original == pytest.approx(
        solution.energy + problem.offset, abs=1e-6
    )

    # Status and receipt match the requested configuration; no device/storage
    # switching occurred.
    assert solution.status in {"max_steps", "converged"}
    receipt = solution.receipt
    assert receipt.variant == "dsb"
    assert receipt.storage == "dense"
    assert receipt.device == "cpu"
    assert receipt.dtype == "float64"
    assert receipt.seed == 7
    assert receipt.steps_requested == 50
    assert receipt.steps_run == solution.steps_run
    assert receipt.operator in {"dense_cpu_fused", "dense_cpu_dsb_inc"}
    assert receipt.input_conversion == "none"
    assert np.isfinite(receipt.dt) and receipt.dt > 0


def test_dense_cpu_dsb_respects_explicit_parameters_in_receipt():
    problem = sb.Problem.from_ising(H.make_ring(10))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=12,
            dt=0.2,
            init_range=0.3,
            seed=4,
        ),
    )
    assert solution.receipt.dt == 0.2
    assert solution.receipt.init_range == 0.3
    assert solution.steps_run == 12
