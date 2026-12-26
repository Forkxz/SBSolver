"""Freeze-only lifecycle: early stop, timeout, canonical energy."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


def _problem(n=16, seed=4, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.4, 0.4, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_freeze_only_early_stop_and_canonical_energy(storage):
    problem = _problem()
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=30,
        dt=0.1,
        init_range=0.5,
        seed=4,
        freeze_wall_spins=True,
        early_stop=sb.EarlyStopConfig(
            sampling_period=2,
            convergence_threshold=1e-2,
            min_steps=2,
            patience=2,
        ),
    )
    solution = sb.solve(problem, cfg)
    assert solution.status in {"converged", "max_steps"}
    assert 0 < solution.steps_run <= 30
    spins = problem.to_spins(solution.values).astype(np.float64)
    assert solution.energy == pytest.approx(
        H.canonical_energy(problem.J, problem.h, spins), abs=1e-9
    )
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-9
    )


def test_freeze_only_timeout():
    n = 100
    ones = np.ones(n - 1)
    problem = sb.Problem.from_ising(
        sp.csr_array(sp.diags([ones, ones], [1, -1], shape=(n, n), format="csr"))
    )
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            n_steps=100000,
            timeout_s=1e-9,
            seed=1,
            freeze_wall_spins=True,
        ),
    )
    assert solution.status == "timeout"
    assert 1 <= solution.steps_run < 100000
    assert np.isfinite(solution.energy)


def test_freeze_only_interrupt():
    import sbsolver.backends.dense_cpu as dense_cpu

    original = dense_cpu.dsb_option_step_1d
    state = {"count": 0}

    def interrupting(*args, **kwargs):
        state["count"] += 1
        if state["count"] >= 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    import pytest as _pytest

    mp = _pytest.MonkeyPatch()
    try:
        mp.setattr(dense_cpu, "dsb_option_step_1d", interrupting)
        solution = sb.solve(
            _problem(n=12),
            sb.SolverConfig(
                variant="dsb",
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=10,
                seed=3,
                freeze_wall_spins=True,
            ),
        )
    finally:
        mp.undo()
    assert solution.status == "interrupted"
    assert solution.steps_run >= 1


def test_freeze_only_bitwise_identical_dense_small_n():
    # for N<=256 dense CPU the full fused path and freeze-only use the
    # same row-wise floating expression; the result SHOULD be bitwise identical.
    problem = _problem(n=24, seed=8)
    base = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=15,
        dt=0.1,
        init_range=0.5,
        seed=8,
    )
    off = sb.solve(problem, sb.SolverConfig(**base))
    frz = sb.solve(problem, sb.SolverConfig(**base, freeze_wall_spins=True))
    assert off.receipt.operator == "dense_cpu_fused"
    assert frz.receipt.operator == "dense_cpu_freeze_only"
    assert np.array_equal(off.values, frz.values)
    assert off.energy == frz.energy
    assert off.receipt.receipt_hash != frz.receipt.receipt_hash


def test_freeze_only_trace_compared_against_full_operator():
    problem = _problem(n=20, seed=6)
    base = dict(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=6,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    frz = solve_with_trace(
        problem, sb.SolverConfig(**base, freeze_wall_spins=True)
    )
    assert full.solution.receipt.operator in {
        "sparse_cpu_fused_csr",
        "sparse_cpu_threadpool",
        "sparse_cpu_spmm",
    }
    assert frz.solution.receipt.operator == "sparse_cpu_freeze_only"
    np.testing.assert_allclose(frz.x, full.x, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(frz.u, full.u)
