"""Integration tests for both-enabled dSB options on CPU."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


def _problem(n=16, seed=5, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.4, 0.4, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_both_enabled_cpu_paths(storage, dtype, batch_size):
    problem = _problem(dtype=np.float32 if dtype == "float32" else np.float64)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=10,
        dt=0.1,
        init_range=0.5,
        seed=5,
        batch_size=batch_size,
        return_all=True,
        incremental=True,
        freeze_wall_spins=True,
    )
    solution = sb.solve(problem, cfg)
    receipt = solution.receipt
    assert receipt.incremental is True
    assert receipt.freeze_wall_spins is True
    if storage == "dense":
        expected = (
            "dense_cpu_dsb_inc_freeze"
            if batch_size == 1
            else "dense_cpu_dsb_inc_freeze_batch"
        )
    else:
        expected = "sparse_cpu_dsb_inc_freeze"
    assert receipt.operator == expected
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_both_enabled_trace_equivalence_and_skip_clearing(storage):
    J = np.array(
        [
            [0.0, 0.8546901686038514, -0.3793036310522639, -0.434335685449589, -1.0748638541235558, 0.6578120044876375],
            [0.8546901686038514, 0.0, -0.5883530171573126, -1.7834252967937883, -0.3258069801073713, 0.011461297688595384],
            [-0.3793036310522639, -0.5883530171573126, 0.0, -0.7457501179201891, -0.9639111224704713, -0.5255988575805712],
            [-0.434335685449589, -1.7834252967937883, -0.7457501179201891, 0.0, -1.1266609699977421, 0.28846430463770006],
            [-1.0748638541235558, -0.3258069801073713, -0.9639111224704713, -1.1266609699977421, 0.0, -1.166870119195307],
            [0.6578120044876375, 0.011461297688595384, -0.5255988575805712, 0.28846430463770006, -1.166870119195307, 0.0],
        ]
    )
    h = np.array(
        [
            0.7613849524860185,
            2.328895827872294,
            -0.6724264409941019,
            2.0931645067284212,
            3.4413894134841296,
            3.1733645588409307,
        ]
    )
    problem = sb.Problem.from_ising(J, h)
    base = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=12,
        dt=0.1,
        seed=3,
        init_range=0.5,
    )
    off = solve_with_trace(problem, sb.SolverConfig(**base))
    both = solve_with_trace(
        problem,
        sb.SolverConfig(
            **base, incremental=True, freeze_wall_spins=True
        ),
    )
    assert off.solution.receipt.operator in {
        "dense_cpu_fused",
        "dense_cpu_blas",
        "sparse_cpu_fused_csr",
        "sparse_cpu_threadpool",
    }
    assert both.solution.receipt.operator.endswith("dsb_inc_freeze")
    np.testing.assert_allclose(both.x, off.x, rtol=0, atol=1e-10)
    np.testing.assert_allclose(both.y, off.y, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(both.u, off.u)
    # Nonzero-touched skip clearing MUST: whenever a skipped spin is touched
    # by a nonzero incremental scatter, skip must be cleared.
    n = problem.n_spins
    for s in range(both.step_indices.size - 1):
        flipped = np.nonzero(both.u[s, :, 0] != both.u[s + 1, :, 0])[0]
        for i in range(n):
            if any(abs(problem.J[j, i]) > 0 for j in flipped):
                assert both.skip[s + 1, i, 0] == 0


def test_options_independently_selectable_cpu():
    problem = _problem(n=8)
    combos = {
        (False, False): {"dense_cpu_fused", "dense_cpu_blas"},
        (True, False): {"dense_cpu_dsb_inc"},
        (False, True): {"dense_cpu_freeze_only"},
        (True, True): {"dense_cpu_dsb_inc_freeze"},
    }
    for (inc, frz), expected in combos.items():
        solution = sb.solve(
            problem,
            sb.SolverConfig(
                variant="dsb",
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=3,
                seed=1,
                incremental=inc,
                freeze_wall_spins=frz,
            ),
        )
        assert solution.receipt.operator in expected
