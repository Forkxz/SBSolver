"""Unit/semantic tests for wall-spin freeze decisions and skip caches."""

from __future__ import annotations

import numpy as np
import pytest

import sbsolver as sb
from sbsolver._trace import solve_with_trace

# 6-spin deterministic fixture found to exercise skip-set, skip-clear on a
# nonzero adjacency entry, and mixed skip sets across a batch.
_J6 = [
    [0.0, 0.8546901686038514, -0.3793036310522639, -0.434335685449589, -1.0748638541235558, 0.6578120044876375],
    [0.8546901686038514, 0.0, -0.5883530171573126, -1.7834252967937883, -0.3258069801073713, 0.011461297688595384],
    [-0.3793036310522639, -0.5883530171573126, 0.0, -0.7457501179201891, -0.9639111224704713, -0.5255988575805712],
    [-0.434335685449589, -1.7834252967937883, -0.7457501179201891, 0.0, -1.1266609699977421, 0.28846430463770006],
    [-1.0748638541235558, -0.3258069801073713, -0.9639111224704713, -1.1266609699977421, 0.0, -1.166870119195307],
    [0.6578120044876375, 0.011461297688595384, -0.5255988575805712, 0.28846430463770006, -1.166870119195307, 0.0],
]
_H6 = [
    0.7613849524860185,
    2.328895827872294,
    -0.6724264409941019,
    2.0931645067284212,
    3.4413894134841296,
    3.1733645588409307,
]


def _wall_problem():
    J = np.array([[0.0, -1.0], [-1.0, 0.0]])
    h = np.array([5.0, 0.0])
    return sb.Problem.from_ising(J, h), np.array([1.0, 0.2])


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=6,
        dt=0.1,
        init_range=0.1,
        seed=1,
        freeze_wall_spins=True,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("incremental", [False, True])
def test_clamp_back_sets_skip_for_next_step(storage, incremental):
    problem, x0 = _wall_problem()
    trace = solve_with_trace(
        problem,
        _cfg(
            storage=storage,
            incremental=incremental,
            x0=x0,
            n_steps=4,
            diagnostics=True,
        ),
    )
    skip_spin0 = trace.skip[:, 0, 0].tolist()
    # Step 1 is evaluated normally; once the spin starts a step on the wall
    # with zero momentum and clamps back, skip is set for the following step.
    assert skip_spin0[0] == 0
    assert skip_spin0[1] == 1
    assert skip_spin0[2:] == [1, 1]
    # Skipped spin position and momentum stay exactly unchanged.
    for step in range(1, trace.step_indices.size):
        if skip_spin0[step - 1] == 1 and skip_spin0[step] == 1:
            assert trace.x[step, 0, 0] == trace.x[step - 1, 0, 0]
            assert trace.y[step, 0, 0] == trace.y[step - 1, 0, 0]


@pytest.mark.parametrize("incremental", [False, True])
def test_freeze_trace_matches_full_baseline(incremental):
    problem, x0 = _wall_problem()
    base = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=6,
        dt=0.1,
        init_range=0.1,
        seed=1,
        x0=x0,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    opt = solve_with_trace(
        problem,
        sb.SolverConfig(
            **base, freeze_wall_spins=True, incremental=incremental
        ),
    )
    np.testing.assert_allclose(opt.x, full.x, rtol=0, atol=1e-14)
    np.testing.assert_allclose(opt.y, full.y, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(opt.u, full.u)
    np.testing.assert_allclose(opt.h, full.h, rtol=0, atol=1e-12)
    assert np.any(opt.skip == 1)


def test_nonzero_dirty_clears_skip_and_changes_field():
    problem = sb.Problem.from_ising(np.array(_J6), np.array(_H6))
    trace = solve_with_trace(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=12,
            dt=0.1,
            seed=3,
            init_range=0.5,
            freeze_wall_spins=True,
            diagnostics=True,
        ),
    )
    skip_col = trace.skip[:, 4, 0].tolist()
    assert skip_col[9] == 1 and skip_col[10] == 0
    assert abs(trace.h[10, 4, 0] - trace.h[9, 4, 0]) > 1e-9


@pytest.mark.parametrize("mode", ["freeze", "both"])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_nonzero_only_clearing_invariant(mode, storage):
    problem = sb.Problem.from_ising(np.array(_J6), np.array(_H6))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=12,
        dt=0.1,
        seed=3,
        init_range=0.5,
        freeze_wall_spins=True,
        incremental=(mode == "both"),
    )
    trace = solve_with_trace(problem, cfg)
    n = problem.n_spins
    for s in range(trace.step_indices.size - 1):
        u_prev = trace.u[s, :, 0]
        u_next = trace.u[s + 1, :, 0]
        flipped = np.nonzero(u_prev != u_next)[0]
        for i in range(n):
            touched = any(
                abs(problem.J[j, i]) > 0.0 for j in flipped
            )
            if touched:
                # a skipped spin touched by a nonzero update MUST
                # clear its skip flag (same-step clear included).
                assert trace.skip[s + 1, i, 0] == 0
            elif trace.skip[s, i, 0] == 1:
                # Skipped spin with unchanged field stays skipped.
                assert trace.skip[s + 1, i, 0] == 1


def test_rounding_edge_without_clamp_does_not_skip():
    # At step 2 the spin starts at (1.0, 0.0), but x_ext = 1 + 6e-9 rounds
    # to exactly 1.0 in float32: strict wall |x| > 1 is not triggered, so no
    # clamp-back is observed and the spin is NOT skipped.
    J = np.array([[0.0, -1.0], [-1.0, 0.0]])
    h = np.array([1.6, 0.0])
    problem = sb.Problem.from_ising(J, h)
    x0 = np.array([1.0, 0.2])
    trace = solve_with_trace(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float32",
            n_steps=2,
            dt=1e-4,
            c0=1.0,
            seed=1,
            init_range=0.5,
            x0=x0,
            freeze_wall_spins=True,
        ),
    )
    assert trace.x[0, 0, 0] == 1.0 and trace.y[0, 0, 0] == 0.0
    assert trace.x[1, 0, 0] == 1.0
    assert trace.y[1, 0, 0] > 0.0
    assert trace.skip[1, 0, 0] == 0


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_batch_mixed_skip_sets(storage):
    problem = sb.Problem.from_ising(np.array(_J6), np.array(_H6))
    trace = solve_with_trace(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="cpu",
            dtype="float64",
            n_steps=12,
            dt=0.1,
            seed=2,
            init_range=0.5,
            batch_size=2,
            return_all=True,
            freeze_wall_spins=True,
            diagnostics=True,
        ),
    )
    assert np.any(trace.skip[:, :, 0] != trace.skip[:, :, 1])
    assert trace.solution.diagnostics.skipped_spins > 0
    # Every trajectory is independently tracked; no shared skip masks.
    assert trace.skip.shape[2] == 2
