"""Integration tests for early stopping and actual step reporting.

Validates ``the configuration contract`` (sampled per-trajectory
convergence predicate, ``status="converged"``) and ``the results contract``
(``steps_run`` semantics).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

N = 8
# Strong fields dominate the weak couplings, so spin energies settle quickly.
J = 0.01 * H.make_ring(N)
H_FIELD = np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0, -10.0])
N_STEPS = 100
SAMPLING_PERIOD = 2
MIN_STEPS = 5
PATIENCE = 3


def _early_stop_config(**kwargs):
    params = dict(
        sampling_period=SAMPLING_PERIOD,
        convergence_threshold=1e-3,
        min_steps=MIN_STEPS,
        patience=PATIENCE,
    )
    params.update(kwargs)
    return sb.EarlyStopConfig(**params)


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=N_STEPS,
        seed=3,
        early_stop=_early_stop_config(),
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_early_stop_reaches_converged_status_and_reports_steps():
    problem = sb.Problem.from_ising(J, H_FIELD)
    solution = sb.solve(problem, _cfg())

    assert solution.status == "converged"
    assert 0 < solution.steps_run < N_STEPS
    assert solution.steps_run % SAMPLING_PERIOD == 0
    assert solution.steps_run >= MIN_STEPS
    assert solution.receipt.steps_run == solution.steps_run
    assert solution.receipt.steps_requested == N_STEPS
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_without_early_stop_the_budget_is_consumed():
    problem = sb.Problem.from_ising(J, H_FIELD)
    solution = sb.solve(problem, _cfg(early_stop=None))
    assert solution.status == "max_steps"
    assert solution.steps_run == N_STEPS
    assert solution.receipt.steps_run == N_STEPS


def test_early_stop_works_for_a_batch():
    problem = sb.Problem.from_ising(J, H_FIELD)
    solution = sb.solve(problem, _cfg(batch_size=3, return_all=True, seed=9))
    assert solution.status == "converged"
    assert solution.steps_run < N_STEPS
    assert solution.values.shape == (3, N)
    assert 0 <= solution.best_index < 3
    assert solution.batch_energies[solution.best_index] == pytest.approx(
        float(np.min(solution.batch_energies)), abs=1e-6
    )
    assert solution.receipt.steps_run == solution.steps_run


def test_early_stop_requires_all_trajectories_to_meet_patience():
    # An unreachable patience can never be satisfied, so the full budget runs
    # even though the energy proxy is constant.
    problem = sb.Problem.from_ising(J, H_FIELD)
    solution = sb.solve(
        problem,
        _cfg(early_stop=_early_stop_config(patience=10**9)),
    )
    assert solution.status == "max_steps"
    assert solution.steps_run == N_STEPS
