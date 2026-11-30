"""Integration test: dense GPU ``bsb`` with CUDA skip gating.

Validates ``the backend contract`` (``dense_gpu_addmm``, no CPU fallback) and
``the results contract`` (energy invariants).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


@pytest.mark.gpu
@H.requires_torch
def test_dense_gpu_bsb_small_ising():
    H.require_cuda()
    n = 64
    J = H.make_random_symmetric(n, seed=5, scale=1.0).astype(np.float32)
    h = np.linspace(-0.5, 0.5, n).astype(np.float32)
    problem = sb.Problem.from_ising(J, h)

    cfg = sb.SolverConfig(
        variant="bsb",
        storage="dense",
        device="gpu",
        dtype="float32",
        n_steps=20,
        seed=3,
    )
    solution = sb.solve(problem, cfg)

    assert solution.values.shape == (n,)
    assert set(np.unique(solution.values)).issubset({-1, 1})
    spins = problem.to_spins(solution.values)
    independent = H.canonical_energy(J, h, spins)
    assert abs(solution.energy - independent) <= 1e-3
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-3
    )

    receipt = solution.receipt
    assert receipt.device == "gpu"
    assert receipt.storage == "dense"
    assert receipt.operator == "dense_gpu_addmm"
    assert receipt.padding_width == 0
    assert receipt.input_conversion == "none"
    assert receipt.seed == 3
    assert receipt.steps_requested == 20


@pytest.mark.gpu
@H.requires_torch
def test_dense_gpu_batch_best_of_batch():
    H.require_cuda()
    n = 32
    J = H.make_ring(n).astype(np.float32)
    problem = sb.Problem.from_ising(J)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="bsb",
            storage="dense",
            device="gpu",
            dtype="float32",
            n_steps=25,
            batch_size=8,
            seed=4,
            return_all=True,
        ),
    )
    assert solution.values.shape == (8, n)
    assert solution.batch_energies.shape == (8,)
    assert 0 <= solution.best_index < 8
    assert solution.batch_energies[solution.best_index] == pytest.approx(
        float(np.min(solution.batch_energies)), abs=1e-6
    )
    assert solution.receipt.operator == "dense_gpu_addmm"
    assert np.isfinite(solution.energy)
