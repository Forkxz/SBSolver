"""Integration test: sparse CPU ``tsb-log`` with CSR + RCM reordering.

Validates ``the public API contract`` (explicit storage/layout), ``the results contract``
(original-order output, energy invariants), and ``the backend contract``
(sparse CPU operator).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


def _make_problem(n=64, seed=11, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed, scale=1.0).astype(dtype)
    h = np.linspace(-0.5, 0.5, n).astype(dtype)
    return sb.Problem.from_ising(H.to_csr(J), h)


def test_sparse_cpu_tsb_log_rcm_original_order():
    problem = _make_problem(dtype=np.float32)
    cfg = sb.SolverConfig(
        variant="tsb-log",
        storage="sparse",
        device="cpu",
        dtype="float32",
        sparse_layout="rcm",
        n_steps=100,
        seed=11,
    )
    solution = sb.solve(problem, cfg)

    assert solution.values.shape == (problem.n_vars,)
    assert solution.values.dtype == np.int8
    assert set(np.unique(solution.values)).issubset({-1, 1})
    assert np.isfinite(solution.energy)
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-5
    )

    receipt = solution.receipt
    assert receipt.storage == "sparse"
    assert receipt.device == "cpu"
    assert receipt.dtype == "float32"
    assert receipt.sparse_layout == "rcm"
    assert receipt.operator.startswith("sparse_cpu")
    assert receipt.n_vars == problem.n_vars
    assert receipt.n_spins == problem.n_spins
    assert receipt.input_conversion == "none"
    assert receipt.seed == 11


def test_sparse_cpu_matches_dense_cpu_float32():
    # the verification contract: float32 dense vs sparse CPU must produce the
    # identical assignment and energies within 1e-5.
    n = 32
    J = H.make_random_symmetric(n, seed=13, scale=1.0).astype(np.float32)
    h = np.linspace(-0.5, 0.5, n).astype(np.float32)
    dense_problem = sb.Problem.from_ising(J, h)
    sparse_problem = sb.Problem.from_ising(H.to_csr(J), h)

    common = dict(
        variant="dsb",
        device="cpu",
        dtype="float32",
        n_steps=40,
        dt=0.1,
        init_range=0.5,
        seed=2,
    )
    dense = sb.solve(dense_problem, sb.SolverConfig(storage="dense", **common))
    sparse = sb.solve(sparse_problem, sb.SolverConfig(storage="sparse", **common))

    np.testing.assert_array_equal(np.asarray(dense.values), np.asarray(sparse.values))
    assert abs(dense.energy - sparse.energy) <= 1e-5


def test_sparse_problem_is_not_converted_on_sparse_storage():
    problem = _make_problem(n=24, seed=3)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            n_steps=5,
            seed=1,
        ),
    )
    assert solution.receipt.input_conversion == "none"
    assert sp.issparse(problem.J)
