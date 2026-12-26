"""Integration tests for freeze-only dSB on dense and sparse CPU."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


def _wall_problem():
    J = np.array([[0.0, -1.0], [-1.0, 0.0]])
    h = np.array([5.0, 0.0])
    return sb.Problem.from_ising(J, h), np.array([1.0, 0.2])


def _all_skip_problem():
    J = np.array([[0.0, 1e-3], [1e-3, 0.0]])
    h = np.array([10.0, -10.0])
    return sb.Problem.from_ising(J, h), np.array([1.0, -1.0])


def _cfg(storage="dense", dtype="float64", **kwargs):
    params = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=6,
        dt=0.1,
        init_range=0.1,
        seed=1,
        freeze_wall_spins=True,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_freeze_only_cpu_paths(storage, dtype, batch_size):
    problem, x0 = _wall_problem()
    if batch_size == 2:
        x0 = np.stack([x0, x0 * 0.5], axis=1)
    solution = sb.solve(
        problem,
        _cfg(
            storage=storage,
            dtype=dtype,
            batch_size=batch_size,
            return_all=True,
            x0=x0,
        ),
    )
    receipt = solution.receipt
    assert receipt.incremental is False
    assert receipt.freeze_wall_spins is True
    if storage == "dense":
        expected = (
            "dense_cpu_freeze_only"
            if batch_size == 1
            else "dense_cpu_freeze_only_batch"
        )
    else:
        expected = "sparse_cpu_freeze_only"
    assert receipt.operator == expected
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_freeze_only_operator_receipt_and_wall_first_step(storage):
    problem, x0 = _wall_problem()
    trace = solve_with_trace(
        problem, _cfg(storage=storage, x0=x0, n_steps=4)
    )
    assert trace.solution.receipt.operator.endswith("freeze_only")
    # A spin already at the wall is always evaluated on step 1.
    assert trace.skip[0, 0, 0] == 0
    assert trace.skip[1, 0, 0] == 1
    assert np.any(trace.skip == 1)


@pytest.mark.parametrize(
    ("storage", "expected"),
    [
        ("dense", {"dense_cpu_freeze_only", "dense_cpu_freeze_only_batch"}),
        ("sparse", {"sparse_cpu_freeze_only"}),
    ],
)
@pytest.mark.parametrize("n", [16, 300])
def test_freeze_only_n_thresholds(storage, expected, n):
    J = H.make_ring(n)
    problem = sb.Problem.from_ising(J)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="cpu",
            dtype="float64",
            n_steps=2,
            seed=1,
            freeze_wall_spins=True,
        ),
    )
    assert solution.receipt.operator in expected


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_all_skipped_trajectory_progresses(storage, dtype):
    problem, x0 = _all_skip_problem()
    solution = sb.solve(
        problem,
        _cfg(
            storage=storage,
            dtype=dtype,
            x0=x0,
            n_steps=5,
            dt=0.1,
            c0=5.0,
            init_range=1e-9,
            seed=0,
            diagnostics=True,
        ),
    )
    assert solution.status == "max_steps"
    assert solution.steps_run == 5
    diag = solution.diagnostics
    assert diag.skipped_spins == 6  # 2 spins x steps 3,4,5
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_freeze_only_matches_full_trajectory_on_wall_problem(storage):
    problem, x0 = _wall_problem()
    base = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=6,
        dt=0.1,
        init_range=0.1,
        seed=1,
        x0=x0,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    freeze = solve_with_trace(
        problem, sb.SolverConfig(**base, freeze_wall_spins=True)
    )
    np.testing.assert_allclose(freeze.x, full.x, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(freeze.u, full.u)
    assert np.any(freeze.skip == 1)
