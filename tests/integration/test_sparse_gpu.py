"""Integration test: sparse GPU ``dsb`` with CUDA skip gating.

Validates ``the backend contract`` (zero-copy CSR dispatch, no dense fallback)
and ``the results contract`` (original-order output, finite energy).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


@pytest.mark.gpu
@H.requires_torch
def test_sparse_gpu_dsb_small_ising():
    H.require_cuda()
    n = 64
    J_dense = H.make_random_symmetric(n, seed=9, scale=1.0).astype(np.float32)
    h = np.linspace(-0.5, 0.5, n).astype(np.float32)
    J = sp.csr_array(J_dense)
    problem = sb.Problem.from_ising(J, h)

    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=20,
        seed=6,
    )
    solution = sb.solve(problem, cfg)

    assert solution.values.shape == (n,)
    assert set(np.unique(solution.values)).issubset({-1, 1})
    independent = H.canonical_energy(J_dense, h, problem.to_spins(solution.values))
    assert abs(solution.energy - independent) <= 1e-3

    receipt = solution.receipt
    assert receipt.device == "gpu"
    assert receipt.storage == "sparse"
    assert receipt.operator in {"sparse_gpu_csr", "sparse_gpu_fused"}
    assert receipt.input_conversion == "none"
    assert receipt.n_vars == n
    assert receipt.n_spins == n


@pytest.mark.gpu
@H.requires_torch
def test_sparse_gpu_reordering_maps_back_to_original_order():
    H.require_cuda()
    n = 32
    J = H.make_random_symmetric(n, seed=12, scale=1.0).astype(np.float32)
    problem = sb.Problem.from_ising(sp.csr_array(J))
    common = dict(
        variant="dsb",
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=15,
        seed=2,
    )
    base = sb.solve(problem, sb.SolverConfig(sparse_layout="csr", **common))
    reordered = sb.solve(problem, sb.SolverConfig(sparse_layout="rcm", **common))
    assert reordered.receipt.sparse_layout == "rcm"
    # The exact csr-vs-rcm equality guarantee is float64 CPU-only; on the
    # float32 GPU path assert original-order shape/domain and quality sanity.
    assert reordered.values.shape == (n,)
    assert set(np.unique(reordered.values)).issubset({-1, 1})
    assert np.isfinite(reordered.energy)
    assert abs(reordered.energy - base.energy) <= 0.1 * max(1.0, abs(base.energy))
