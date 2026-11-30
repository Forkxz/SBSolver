"""Unit tests for numerical guardrails and degenerate short-circuits.

Validates ``the configuration contract`` and
``the configuration contract``:
``c0``/``dt_crit`` defaults, the ``0.85 * dt_crit`` warning, memory guards,
dead-zone-aware initialization, and degenerate analytic solutions.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


def _solve_dense(J, h, **kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=1,
        seed=1,
    )
    params.update(kwargs)
    problem = sb.Problem.from_ising(J, h)
    return sb.solve(problem, sb.SolverConfig(**params))


# ---------------------------------------------------------------------------
# Default dt = min(0.5, 0.5 * dt_crit)
# ---------------------------------------------------------------------------


def test_default_dt_follows_gershgorin_stability_estimate():
    J = H.make_star(64)
    h = np.zeros(64)
    _, dt_crit = H.guardrail_constants(J, h)
    expected = min(0.5, 0.5 * dt_crit)
    assert expected == pytest.approx(0.20728, abs=1e-3)  # non-trivial, below 0.5
    solution = _solve_dense(J, h, dt=None, n_steps=1)
    assert solution.receipt.dt == pytest.approx(expected, rel=1e-9)


def test_default_dt_is_capped_at_one_half():
    J = H.make_ring(6)
    h = np.zeros(6)
    _, dt_crit = H.guardrail_constants(J, h)
    assert 0.5 * dt_crit > 0.5
    solution = _solve_dense(J, h, dt=None, n_steps=1)
    assert solution.receipt.dt == pytest.approx(0.5)


def test_user_dt_is_honored_exactly():
    J = H.make_ring(6)
    h = np.zeros(6)
    solution = _solve_dense(J, h, dt=0.123, n_steps=1)
    assert solution.receipt.dt == pytest.approx(0.123, abs=1e-15)


# ---------------------------------------------------------------------------
# Stability warning above 0.85 * dt_crit
# ---------------------------------------------------------------------------


def test_dt_above_85_percent_of_critical_emits_warning_and_is_honored():
    J = H.make_star(64)
    h = np.zeros(64)
    _, dt_crit = H.guardrail_constants(J, h)
    dt = 0.9 * dt_crit
    solution = _solve_dense(J, h, dt=dt, n_steps=1)
    assert solution.receipt.dt == pytest.approx(dt, rel=1e-12)
    assert len(solution.warnings) >= 1
    assert solution.receipt.warnings == solution.warnings


def test_dt_below_85_percent_of_critical_does_not_warn():
    J = H.make_star(64)
    h = np.zeros(64)
    _, dt_crit = H.guardrail_constants(J, h)
    dt = 0.5 * dt_crit
    solution = _solve_dense(J, h, dt=dt, n_steps=1)
    assert solution.receipt.dt == pytest.approx(dt, rel=1e-12)
    assert solution.warnings == ()


# ---------------------------------------------------------------------------
# Memory guard
# ---------------------------------------------------------------------------


def test_dense_budget_exceeded_raises_before_allocating():
    problem = sb.Problem.from_ising(H.make_ring(32))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        max_dense_bytes=1024,
        n_steps=1,
    )
    with pytest.raises(sb.MemoryGuardError) as exc:
        sb.solve(problem, cfg)
    assert "sparse" in (exc.value.remedy + " " + exc.value.message).lower()


def test_dense_budget_is_only_checked_for_dense_requests():
    problem = sb.Problem.from_ising(H.small_sparse_ising(32, seed=2))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        max_dense_bytes=1024,
        n_steps=1,
    )
    solution = sb.solve(problem, cfg)  # sparse request is not subject to it
    assert solution.receipt.storage == "sparse"


def test_sparse_problem_with_n_at_least_20000_requested_dense_is_refused():
    n = 20000
    J = sp.csr_array(
        (
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2] + [2] * (n - 2), dtype=np.int32),
        ),
        shape=(n, n),
    )
    problem = sb.Problem.from_ising(J)
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="cpu", n_steps=1
    )
    with pytest.raises(sb.MemoryGuardError) as exc:
        sb.solve(problem, cfg)
    assert "sparse" in (exc.value.remedy + " " + exc.value.message).lower()


# ---------------------------------------------------------------------------
# Degenerate short-circuits
# ---------------------------------------------------------------------------


def test_n_equals_one_degenerate_uses_field_sign():
    problem = sb.Problem.from_ising(np.zeros((1, 1)), h=np.array([-2.0]))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", n_steps=10, seed=3
        ),
    )
    assert solution.status == "degenerate"
    assert solution.steps_run == 0
    assert int(solution.values[0]) == -1
    # E_std = -h_0 * s_0 = -((-2.0) * (-1)) = -2.0.
    assert solution.energy == pytest.approx(-2.0, abs=1e-12)


def test_zero_coupling_matrix_with_zero_field_is_degenerate_all_plus_one():
    problem = sb.Problem.from_ising(np.zeros((4, 4)))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="tsb-log", storage="dense", device="cpu", n_steps=5
        ),
    )
    assert solution.status == "degenerate"
    np.testing.assert_array_equal(np.asarray(solution.values), np.ones(4, dtype=np.int8))
    assert solution.energy == pytest.approx(0.0, abs=1e-12)
    assert solution.receipt is not None


def test_sparse_zero_nnz_is_degenerate():
    problem = sb.Problem.from_ising(sp.csr_array((5, 5), dtype=np.float64))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb", storage="sparse", device="cpu", n_steps=5
        ),
    )
    assert solution.status == "degenerate"
    assert solution.steps_run == 0
    assert np.isfinite(solution.energy)
    assert np.isfinite(solution.energy_original)


def test_zero_coupling_with_nonzero_field_short_circuits():
    h = np.array([0.0, 1.0, -4.0, 2.0])
    problem = sb.Problem.from_ising(np.zeros((4, 4)), h=h)
    solution = sb.solve(
        problem,
        sb.SolverConfig(variant="bsb", storage="dense", device="cpu", n_steps=9),
    )
    assert solution.status == "degenerate"
    np.testing.assert_array_equal(np.asarray(solution.values), [1, 1, -1, 1])
    assert solution.energy == pytest.approx(-7.0, abs=1e-12)


def test_isolated_variable_receives_deterministic_field_value():
    J = np.zeros((5, 5))
    J[0, 1] = J[1, 0] = 1.0
    J[1, 2] = J[2, 1] = 1.0
    h = np.zeros(5)
    h[4] = -2.0  # variable 4 has an empty coupling row
    problem = sb.Problem.from_ising(J, h)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=25,
            dt=0.1,
            seed=4,
        ),
    )
    assert int(solution.values[4]) == -1


def test_isolated_variable_with_zero_field_is_plus_one():
    J = np.zeros((4, 4))
    J[0, 1] = J[1, 0] = 1.0
    h = np.zeros(4)
    # Variables 2 and 3 are isolated and have zero field: sgni(0) = +1.
    problem = sb.Problem.from_ising(J, h)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=10,
            dt=0.1,
            seed=5,
        ),
    )
    # the problem-format contract: isolated variables receive sgni(h_i), and
    # sgni(0) = +1, so this must be deterministic rather than init-dependent.
    assert int(solution.values[2]) == 1
    assert int(solution.values[3]) == 1



def test_degenerate_problem_preserves_user_dt_stability_warning():
    solution = _solve_dense(np.zeros((4, 4)), np.zeros(4), dt=10.0, n_steps=4)
    assert solution.status == "degenerate"
    assert solution.receipt.dt == pytest.approx(10.0)
    assert solution.warnings
    assert solution.receipt.warnings == solution.warnings
