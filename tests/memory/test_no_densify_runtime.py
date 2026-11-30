"""Runtime no-densification gate for sparse solves.

Validates ``the verification contract``
and the memory-wall requirement: during a sparse solve, validation, norms,
layout handling, the solve loop, early stopping, original-domain energy
re-evaluation, and receipt hashing must not call ``.toarray()``/``.todense()``,
``np.asarray`` on a sparse object, or allocate an O(N^2) dense array.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb

pytestmark = pytest.mark.memory

N = 192


def _problem():
    J = H.make_random_symmetric(N, seed=31, scale=1.0)
    # Explicit sparsity so the CSR path is unambiguous.
    mask = np.random.default_rng(32).random((N, N)) < 0.05
    mask = mask | mask.T
    J = np.where(mask, J, 0.0)
    np.fill_diagonal(J, 0.0)
    h = np.linspace(-0.5, 0.5, N)
    return sb.Problem.from_ising(sp.csr_array(J), h)


def _cfg(**kwargs):
    params = dict(
        variant="tsb-log",
        storage="sparse",
        device="cpu",
        dtype="float64",
        sparse_layout="rcm",
        n_steps=20,
        seed=3,
        batch_size=2,
        return_all=True,
        early_stop=sb.EarlyStopConfig(
            sampling_period=2,
            convergence_threshold=1e-3,
            min_steps=4,
            patience=2,
        ),
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_sparse_solve_never_densifies(monkeypatch):
    problem = _problem()
    cfg = _cfg()

    # Warm up every code path (solve loop, early stop, receipt hashing) before
    # installing the traps so JIT compilation is not misattributed.
    warmup = sb.solve(problem, cfg)
    assert warmup.values.shape == (2, N)

    H.forbid_densification(monkeypatch, N)

    solution = sb.solve(problem, cfg)
    assert solution.values.shape == (2, N)
    assert 0 <= solution.best_index < 2
    assert solution.batch_energies[solution.best_index] == pytest.approx(
        float(np.min(solution.batch_energies)), abs=1e-6
    )
    assert np.isfinite(solution.energy)
    assert solution.receipt.operator.startswith("sparse_cpu")

    # Energy evaluation helpers on the same sparse problem must stay O(nnz).
    spins = np.ones(N, dtype=np.int8)
    assert np.isfinite(problem.canonical_energy(spins))
    assert np.isfinite(problem.energy(np.ones(N, dtype=np.int8)))


def test_tier_c_sparse_reference_path_does_not_densify(monkeypatch):
    J = H.to_csr(H.make_ring(N))
    h = np.linspace(-0.2, 0.2, N)
    problem = sb.Problem.from_ising(J, h)
    # Tier-C reference interpreter on a sparse problem must use O(nnz) matvec.
    warmup = sb.solve(
        problem,
        sb.SolverConfig(
            variant="usb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            n_steps=2,
            dt=0.1,
            init_range=0.5,
            seed=1,
        ),
    )
    assert warmup.receipt.operator == "reference_interpreter"

    H.forbid_densification(monkeypatch, N)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="usb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            n_steps=2,
            dt=0.1,
            init_range=0.5,
            seed=1,
        ),
    )
    assert solution.receipt.operator == "reference_interpreter"
    assert np.isfinite(solution.energy)


def test_sparse_validation_and_normalization_paths_do_not_densify(monkeypatch):
    J = sp.csr_array(H.make_random_symmetric(N, seed=41, scale=0.5))
    # Problem construction (validation, norms, CSR canonicalization) happens
    # before the traps; exercise it again under the traps on the same CSR.
    H.forbid_densification(monkeypatch, N)
    problem = sb.Problem.from_ising(J)
    assert problem.n_spins == N
    assert np.isfinite(problem.canonical_energy(np.ones(N, dtype=np.int8)))
