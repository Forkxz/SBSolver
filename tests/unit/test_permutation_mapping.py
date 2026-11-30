"""Unit tests for inverse-permutation mapping after sparse reordering.

Validates ``the backend contract`` (permutation must not change results; the
returned assignment is always in the original variable order) and
``the verification contract`` (``csr`` vs ``rcm``/``community`` equivalence).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def _structured_problem(n=50, seed=7):
    """Random sparse graph with an index-dependent field so a missing inverse
    permutation changes the assignment element-wise."""
    J = H.make_random_symmetric(n, seed=seed, scale=1.0)
    # Keep it sparse: retain a unique edge list instead of a dense random graph.
    rng = np.random.default_rng(seed + 1)
    mask = rng.random((n, n)) < 0.08
    mask = np.triu(mask, 1)
    mask = mask | mask.T
    J = np.where(mask, J, 0.0)
    np.fill_diagonal(J, 0.0)
    if not np.any(J):
        J = H.make_path(n)
    h = np.linspace(-1.0, 1.0, n)
    return sb.Problem.from_ising(H.to_csr(J), h)


def _solve(problem, layout, seed=5):
    return sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            sparse_layout=layout,
            n_steps=20,
            dt=0.1,
            init_range=0.5,
            seed=seed,
        ),
    )


def test_rcm_maps_assignment_back_to_original_variable_order():
    problem = _structured_problem()
    csr_solution = _solve(problem, "csr")
    rcm_solution = _solve(problem, "rcm")
    assert rcm_solution.values.shape == (problem.n_vars,)
    np.testing.assert_array_equal(
        np.asarray(rcm_solution.values), np.asarray(csr_solution.values)
    )
    assert abs(rcm_solution.energy - csr_solution.energy) <= 1e-12
    # The original-domain energy must be reproducible from the mapped values.
    assert rcm_solution.energy_original == pytest.approx(
        problem.energy(rcm_solution.values), abs=1e-6
    )


def test_rcm_mapping_preserves_spin_count_and_never_zero():
    problem = _structured_problem(n=32, seed=11)
    solution = _solve(problem, "rcm")
    assert solution.values.shape == (32,)
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_community_mapping_matches_original_order_or_reports_missing_extra():
    problem = _structured_problem(n=30, seed=13)
    csr_solution = _solve(problem, "csr")
    try:
        community_solution = _solve(problem, "community")
    except (sb.ConfigurationError, ImportError) as exc:
        text = (
            str(exc)
            + " "
            + getattr(exc, "message", "")
            + " "
            + getattr(exc, "remedy", "")
        ).lower()
        if "community" in text or "igraph" in text:
            pytest.skip("community extra (igraph) is not installed")
        raise
    np.testing.assert_array_equal(
        np.asarray(community_solution.values), np.asarray(csr_solution.values)
    )
    assert abs(community_solution.energy - csr_solution.energy) <= 1e-12


def test_reordered_solve_is_reproducible():
    problem = _structured_problem(n=24, seed=17)
    first = _solve(problem, "rcm", seed=8)
    second = _solve(problem, "rcm", seed=8)
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash
