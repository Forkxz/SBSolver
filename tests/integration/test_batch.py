"""Integration tests for batch trajectories, best selection, and seed splitting.

Validates ``the results contract`` (``return_all``/``best_index`` semantics and
energy invariants), ``the configuration contract``
(per-trajectory seeds derived from ``(seed, trajectory_index)``), and
``the verification contract``.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

N = 32
B = 4
J = H.make_random_symmetric(N, seed=3, scale=1.0)
H_FIELD = np.zeros(N)


def _problem():
    return sb.Problem.from_ising(J, H_FIELD)


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=10,
        dt=0.1,
        init_range=0.5,
        seed=7,
        batch_size=B,
        return_all=True,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_batch_returns_all_trajectories_and_best_of_batch():
    problem = _problem()
    solution = sb.solve(problem, _cfg())

    assert solution.values.shape == (B, N)
    assert solution.batch_energies.shape == (B,)
    assert solution.best_index == int(np.argmin(solution.batch_energies))
    assert solution.energy == pytest.approx(
        float(solution.batch_energies[solution.best_index]), abs=1e-6
    )

    # Each row's energy is independently recomputed in canonical form.
    for b in range(B):
        row_spins = problem.to_spins(solution.values[b])
        assert solution.batch_energies[b] == pytest.approx(
            problem.canonical_energy(row_spins), abs=1e-6
        )

    best_spins = problem.to_spins(solution.values[solution.best_index])
    assert solution.energy == pytest.approx(
        problem.canonical_energy(best_spins), abs=1e-6
    )


def test_trajectory_zero_uses_the_same_derived_initial_state():
    # seed_t depends only on (seed, trajectory_index), so trajectory 0 starts
    # from the same initial tensor in a batch as in a single solve. With a tiny
    # dt the returned spins expose sgni(x_0), making this independent of any
    # batch-size-dependent operator arithmetic.
    readout = dict(n_steps=1, dt=1e-12, init_range=0.5)
    single = sb.solve(_problem(), _cfg(batch_size=1, return_all=False, **readout))
    batched = sb.solve(_problem(), _cfg(batch_size=B, return_all=True, **readout))
    np.testing.assert_array_equal(
        np.asarray(batched.values[0]), np.asarray(single.values)
    )


def test_batch_trajectories_use_distinct_derived_seeds():
    problem = _problem()
    solution = sb.solve(problem, _cfg(n_steps=2))
    rows = {tuple(np.asarray(row).tolist()) for row in solution.values}
    assert len(rows) > 1, "derived per-trajectory seeds must not all coincide"


def test_batch_is_reproducible_with_identical_config_and_seed():
    problem = _problem()
    first = sb.solve(problem, _cfg())
    second = sb.solve(problem, _cfg())
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    np.testing.assert_array_equal(
        np.asarray(first.batch_energies), np.asarray(second.batch_energies)
    )
    assert first.best_index == second.best_index
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash


def test_batch_without_return_all_reports_best_only():
    solution = sb.solve(_problem(), _cfg(return_all=False))
    assert solution.values.shape == (N,)
    assert solution.batch_energies is None
    assert solution.best_index is not None
    assert 0 <= solution.best_index < B
    problem = _problem()
    independent = problem.canonical_energy(problem.to_spins(solution.values))
    assert np.isfinite(independent)
    assert solution.energy == pytest.approx(independent, abs=1e-6)
