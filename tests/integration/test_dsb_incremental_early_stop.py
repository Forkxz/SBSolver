"""Incremental early-stop, timeout, canonical energy, and regression baselines."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def _problem(n=16, seed=5):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8)
    h = np.linspace(-0.4, 0.4, n)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_incremental_early_stop_and_canonical_energy(storage):
    problem = _problem()
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=40,
        dt=0.1,
        init_range=0.5,
        seed=4,
        incremental=True,
        early_stop=sb.EarlyStopConfig(
            sampling_period=2,
            convergence_threshold=1e-2,
            min_steps=2,
            patience=2,
        ),
    )
    solution = sb.solve(problem, cfg)
    assert solution.status in {"converged", "max_steps"}
    assert 0 < solution.steps_run <= 40
    assert solution.receipt.steps_run == solution.steps_run
    spins = problem.to_spins(solution.values).astype(np.float64)
    independent = H.canonical_energy(problem.J, problem.h, spins)
    assert solution.energy == pytest.approx(independent, abs=1e-9)
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-9
    )
    assert solution.energy_original == pytest.approx(
        solution.energy + problem.offset, abs=1e-9
    )


def test_incremental_timeout_preserves_status_and_steps():
    n = 100
    ones = np.ones(n - 1, dtype=np.float64)
    import scipy.sparse as sp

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
            incremental=True,
        ),
    )
    assert solution.status == "timeout"
    assert 1 <= solution.steps_run < 100000
    assert np.isfinite(solution.energy)


def test_incremental_dense_cpu_dsb_inc_deterministic():
    # incremental-enabled dense_cpu_dsb_inc retains the pre-feature
    # path; repeated solves are bitwise identical (deterministic CPU kernel).
    J = H.make_random_symmetric(300, seed=13, scale=1.0)
    problem = sb.Problem.from_ising(J)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=13,
        incremental=True,
    )
    first = sb.solve(problem, cfg)
    second = sb.solve(problem, cfg)
    assert first.receipt.operator == "dense_cpu_dsb_inc"
    assert np.array_equal(first.values, second.values)
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash


def test_incremental_interrupt_semantic_preserved(monkeypatch):
    # Simulate an interrupt on the first kernel call; the backend converts a
    # completed-step interrupt into status="interrupted".
    import sbsolver.backends.dense_cpu as dense_cpu
    from sbsolver.backends.kernels import dsb_options

    original = dense_cpu.dsb_option_step_1d
    state = {"count": 0}

    def interrupting(*args, **kwargs):
        state["count"] += 1
        if state["count"] >= 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(dense_cpu, "dsb_option_step_1d", interrupting)
    problem = _problem(n=12, seed=3)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=10,
            seed=3,
            incremental=True,
        ),
    )
    assert solution.status == "interrupted"
    assert solution.steps_run >= 1
    assert np.isfinite(solution.energy)
