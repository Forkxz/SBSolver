"""Integration tests for test-only trace-mode step-wise comparisons."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace

STATES = [
    (False, False, "off"),
    (True, False, "incremental"),
    (False, True, "freeze"),
    (True, True, "both"),
]


def _problem(n=12, seed=4, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.2, 0.2, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("inc,frz,state", STATES)
def test_stepwise_equivalence_against_both_off_full_operator(storage, inc, frz, state):
    problem = _problem()
    base = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=6,
        dt=0.1,
        init_range=0.5,
        seed=4,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    opt = solve_with_trace(
        problem,
        sb.SolverConfig(**base, incremental=inc, freeze_wall_spins=frz),
    )
    assert full.solution.receipt.operator in {
        "dense_cpu_fused",
        "dense_cpu_blas",
        "sparse_cpu_fused_csr",
        "sparse_cpu_threadpool",
    }
    np.testing.assert_array_equal(opt.step_indices, full.step_indices)
    np.testing.assert_array_equal(opt.spin_indices, full.spin_indices)
    np.testing.assert_allclose(opt.x, full.x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(opt.y, full.y, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(opt.u, full.u)
    np.testing.assert_allclose(opt.h, full.h, rtol=0, atol=1e-8)
    # Skip flags are zero unless freezing is enabled.
    if not frz:
        assert np.all(opt.skip == 0)
    else:
        assert set(np.unique(opt.skip)).issubset({0, 1})


def test_trace_snapshot_h_is_total_local_field():
    problem = _problem(n=10)
    for inc, frz, _ in STATES:
        trace = solve_with_trace(
            problem,
            sb.SolverConfig(
                variant="dsb",
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=5,
                dt=0.1,
                seed=4,
                incremental=inc,
                freeze_wall_spins=frz,
            ),
        )
        expected = (
            np.einsum("ij,sjb->sib", problem.J, trace.u)
            + problem.h[None, :, None]
        )
        np.testing.assert_allclose(trace.h, expected, rtol=0, atol=1e-9)


def test_integer_exact_freeze_and_both_have_identical_skip_trace():
    rng = np.random.default_rng(3)
    n = 8
    A = rng.integers(-2, 3, size=(n, n)).astype(np.float64)
    J = A + A.T
    np.fill_diagonal(J, 0.0)
    h = rng.integers(-2, 3, size=n).astype(np.float64)
    problem = sb.Problem.from_ising(J, h)
    base = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=10,
        dt=0.1,
        init_range=0.5,
        seed=2,
    )
    freeze = solve_with_trace(
        problem, sb.SolverConfig(**base, freeze_wall_spins=True)
    )
    both = solve_with_trace(
        problem,
        sb.SolverConfig(
            **base, incremental=True, freeze_wall_spins=True
        ),
    )
    np.testing.assert_array_equal(freeze.skip, both.skip)
    np.testing.assert_array_equal(freeze.x, both.x)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_trace_window_subset_across_option_states(storage):
    problem = _problem(n=10)
    for inc, frz, _ in STATES:
        trace = solve_with_trace(
            problem,
            sb.SolverConfig(
                variant="dsb",
                storage=storage,
                device="cpu",
                dtype="float64",
                n_steps=6,
                seed=1,
                incremental=inc,
                freeze_wall_spins=frz,
            ),
            step_window=(1, 4),
            spin_indices=[2, 5],
        )
        np.testing.assert_array_equal(trace.step_indices, [1, 2, 3])
        np.testing.assert_array_equal(trace.spin_indices, [2, 5])
        assert trace.x.shape == (3, 2, 1)


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("inc,frz,state", STATES)
def test_gpu_trace_stepwise_equivalence(storage, inc, frz, state):
    H.require_cuda()
    problem = _problem(n=10, dtype=np.float32)
    base = dict(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype="float32",
        tf32=False,
        n_steps=4,
        dt=0.1,
        init_range=0.5,
        seed=4,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    opt = solve_with_trace(
        problem,
        sb.SolverConfig(**base, incremental=inc, freeze_wall_spins=frz),
    )
    np.testing.assert_allclose(opt.x, full.x, rtol=0, atol=4e-4)
    np.testing.assert_allclose(opt.y, full.y, rtol=0, atol=4e-4)
    np.testing.assert_array_equal(opt.u, full.u)
