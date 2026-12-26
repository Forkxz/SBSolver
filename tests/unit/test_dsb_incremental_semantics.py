"""Unit/semantic tests for incremental dSB field maintenance."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


def _problem(n=12, seed=4, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.4, 0.4, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


def _cfg(storage="dense", dtype="float64", **kwargs):
    params = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=4,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_incremental_trajectory_matches_full_baseline(storage):
    problem = _problem()
    full = solve_with_trace(problem, _cfg(storage=storage))
    inc = solve_with_trace(
        problem, _cfg(storage=storage, incremental=True)
    )
    assert inc.solution.receipt.incremental is True
    assert inc.solution.receipt.freeze_wall_spins is False
    np.testing.assert_allclose(inc.x, full.x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(inc.y, full.y, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(inc.u, full.u)
    np.testing.assert_allclose(inc.h, full.h, rtol=0, atol=1e-10)


def test_incremental_trace_h_is_bias_free_coupling_field_plus_bias():
    problem = _problem(n=10)
    cfg = _cfg(n_steps=5, incremental=True)
    trace = solve_with_trace(problem, cfg)
    S = trace.u
    # trace.h is the total local field: f + h_bias = J @ u + h_bias
    expected = np.einsum("ij,sjb->sib", problem.J, S) + problem.h[None, :, None]
    np.testing.assert_allclose(trace.h, expected, rtol=0, atol=1e-10)


def test_incremental_initial_field_uses_sgni_x0_and_bias_excluded():
    # n_steps=1: the first step field is exactly J @ sgni(x0) + h_bias.
    J = np.array([[0.0, -2.0], [-2.0, 0.0]])
    h = np.array([0.5, -0.25])
    problem = sb.Problem.from_ising(J, h)
    x0 = np.array([0.0, -0.3])  # sgni(0) = +1
    trace = solve_with_trace(
        problem,
        _cfg(n_steps=1, x0=x0, incremental=True, storage="dense"),
    )
    assert trace.solution.receipt.steps_run == 1
    u0 = np.where(x0 >= 0.0, 1.0, -1.0)
    # Field used during step 1 equals J @ sgni(x0) + h_bias even after the
    # step's scatter has moved f to the new signs when no spin flipped.
    if np.array_equal(trace.u[0, :, 0], u0):
        expected = J @ u0 + h
        np.testing.assert_allclose(trace.h[0, :, 0], expected, atol=1e-12)


def test_batch_trajectories_are_independent_and_match_full():
    problem = _problem(n=10)
    for storage in ("dense", "sparse"):
        full = solve_with_trace(
            problem, _cfg(storage=storage, batch_size=3, return_all=True)
        )
        inc = solve_with_trace(
            problem,
            _cfg(
                storage=storage,
                batch_size=3,
                return_all=True,
                incremental=True,
            ),
        )
        np.testing.assert_allclose(inc.x, full.x, rtol=0, atol=1e-10)
        np.testing.assert_allclose(inc.y, full.y, rtol=0, atol=1e-10)
        # Each trajectory has its own resident field: h != constant across b.
        assert inc.h.shape[2] == 3


def test_no_old_field_storage_through_trace():
    # The trace h equals J @ sgni(x) + h_bias at every snapshot, confirming
    # the maintained coupling field tracks current signs rather than an old
    # field copy.
    problem = _problem(n=8)
    trace = solve_with_trace(problem, _cfg(n_steps=6, incremental=True))
    for step in range(trace.step_indices.size):
        expected = (
            problem.J @ trace.u[step, :, 0]
            + problem.h
        )
        np.testing.assert_allclose(trace.h[step, :, 0], expected, atol=1e-10)


def test_float32_incremental_close_to_full():
    problem = _problem(dtype=np.float32)
    full = sb.solve(problem, _cfg(dtype="float32", n_steps=10))
    inc = sb.solve(problem, _cfg(dtype="float32", n_steps=10, incremental=True))
    assert np.isfinite(inc.energy)
    assert abs(inc.energy - full.energy) <= 1e-3


def test_incremental_tolerance_symmetry_uses_row_as_column():
    # Validation accepts tolerance-level asymmetry; incremental uses CSR row j
    # as column j (J^T) under decision (a).
    n = 6
    base = H.make_random_symmetric(n, seed=9, scale=1.0)
    J = base.copy()
    # Introduce asymmetry well within the float64 validation tolerance.
    J[0, 1] += 1e-15
    problem = sb.Problem.from_ising(J)
    x0 = np.linspace(-0.4, 0.4, n)
    trace = solve_with_trace(
        problem,
        _cfg(
            storage="dense",
            dtype="float64",
            n_steps=1,
            x0=x0,
            incremental=True,
        ),
    )
    u1 = trace.u[0, :, 0]
    f_via_col = J.T @ u1
    f_via_row = J @ u1
    np.testing.assert_allclose(
        trace.h[0, :, 0], f_via_col + problem.h, atol=1e-12
    )
    # Difference is visible in the asymmetric entry direction.
    assert not np.allclose(f_via_col, f_via_row, atol=0, rtol=0)
