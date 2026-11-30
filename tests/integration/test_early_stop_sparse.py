"""Integration test: sparse early stopping without densification.

Validates ``the configuration contract`` (the stop window uses the
selected backend's operator) and ``the backend contract`` (no ``toarray`` /
``todense`` / O(N^2) allocation on sparse paths).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

N = 8
J = 0.01 * H.make_ring(N)
H_FIELD = np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0, -10.0])
N_STEPS = 100


def _problem():
    return sb.Problem.from_ising(H.to_csr(J), H_FIELD)


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=N_STEPS,
        seed=3,
        early_stop=sb.EarlyStopConfig(
            sampling_period=2,
            convergence_threshold=1e-3,
            min_steps=5,
            patience=3,
        ),
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_sparse_early_stop_converges(monkeypatch):
    problem = _problem()
    # Warm up kernel compilation before installing the densification traps.
    warmup = sb.solve(problem, _cfg(seed=4))
    assert warmup.status == "converged"

    H.forbid_densification(monkeypatch, N)
    solution = sb.solve(problem, _cfg(seed=3))

    assert solution.status == "converged"
    assert 0 < solution.steps_run < N_STEPS
    assert solution.receipt.steps_run == solution.steps_run
    assert solution.receipt.storage == "sparse"
    assert solution.receipt.operator.startswith("sparse_cpu")
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_sparse_batch_early_stop_uses_sparse_operator_without_densifying(monkeypatch):
    problem = _problem()
    cfg = _cfg(batch_size=2, return_all=True, seed=5)
    warmup = sb.solve(problem, cfg)
    assert warmup.status in {"converged", "max_steps"}

    H.forbid_densification(monkeypatch, N)
    solution = sb.solve(problem, cfg)
    assert solution.receipt.operator.startswith("sparse_cpu")
    assert solution.values.shape == (2, N)
    assert 0 <= solution.best_index < 2
    assert solution.batch_energies[solution.best_index] == pytest.approx(
        float(np.min(solution.batch_energies)), abs=1e-6
    )
    assert solution.steps_run <= N_STEPS
