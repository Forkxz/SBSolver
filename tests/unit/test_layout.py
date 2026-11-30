"""Unit tests for sparse layout handling: CSR default, RCM/community, caching.

Validates ``the configuration contract`` (``sparse_layout`` defaults and rules),
``the backend contract`` (no reordering on the default CSR path, structural
cache) and ``the verification contract`` (csr vs rcm/community equivalence).
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


def _problem(n=40, seed=8):
    return sb.Problem.from_ising(H.to_csr(H.make_random_symmetric(n, seed=seed, scale=1.0)))


def _solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=15,
        dt=0.1,
        init_range=0.5,
        seed=9,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def test_default_csr_layout_matches_dense_original_order():
    dense_J = H.make_random_symmetric(24, seed=12, scale=1.0)
    sparse_problem = sb.Problem.from_ising(H.to_csr(dense_J))
    dense_problem = sb.Problem.from_ising(dense_J)

    sparse_solution = _solve(sparse_problem, sparse_layout="csr")
    dense_solution = _solve(dense_problem, storage="dense")

    assert sparse_solution.receipt.sparse_layout == "csr"
    assert dense_solution.receipt.sparse_layout == "csr"
    np.testing.assert_array_equal(
        np.asarray(sparse_solution.values), np.asarray(dense_solution.values)
    )
    assert abs(sparse_solution.energy - dense_solution.energy) <= 1e-12


def test_rcm_layout_preserves_original_order_and_matches_csr():
    problem = _problem(n=48, seed=21)
    base = _solve(problem, sparse_layout="csr")
    reordered = _solve(problem, sparse_layout="rcm")
    assert reordered.receipt.sparse_layout == "rcm"
    assert reordered.values.shape == (48,)
    np.testing.assert_array_equal(
        np.asarray(reordered.values), np.asarray(base.values)
    )
    assert abs(reordered.energy - base.energy) <= 1e-12


def test_rcm_is_repeatable_and_cached_structural_hash_is_stable():
    problem = _problem(n=32, seed=3)
    first = _solve(problem, sparse_layout="rcm")
    second = _solve(problem, sparse_layout="rcm")
    np.testing.assert_array_equal(
        np.asarray(first.values), np.asarray(second.values)
    )
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash
    assert first.receipt.j_hash == second.receipt.j_hash


def test_two_structurally_identical_problems_produce_identical_results():
    J = H.make_random_symmetric(20, seed=5)
    problem_a = sb.Problem.from_ising(H.to_csr(J))
    problem_b = sb.Problem.from_ising(H.to_csr(J.copy()))
    a = _solve(problem_a, sparse_layout="rcm")
    b = _solve(problem_b, sparse_layout="rcm")
    np.testing.assert_array_equal(np.asarray(a.values), np.asarray(b.values))
    assert a.receipt.j_hash == b.receipt.j_hash
    assert a.receipt.receipt_hash == b.receipt.receipt_hash


def test_community_layout_matches_csr_or_reports_missing_extra():
    problem = _problem(n=24, seed=17)
    base = _solve(problem, sparse_layout="csr")
    try:
        community = _solve(problem, sparse_layout="community")
    except (sb.ConfigurationError, ImportError) as exc:
        text = (str(exc) + " " + getattr(exc, "message", "") + " " + getattr(exc, "remedy", "")).lower()
        if "community" in text or "igraph" in text:
            pytest.skip("community extra (igraph) is not installed")
        raise
    assert community.receipt.sparse_layout == "community"
    np.testing.assert_array_equal(
        np.asarray(community.values), np.asarray(base.values)
    )
    assert abs(community.energy - base.energy) <= 1e-12


def test_sparse_layout_is_recorded_and_no_reorder_happens_for_csr():
    problem = _problem(n=16, seed=2)
    solution = _solve(problem, sparse_layout="csr")
    assert solution.receipt.sparse_layout == "csr"
    # No reordering on the default path; the canonical structural hash is
    # identical for repeated solves of the same problem.
    repeat = _solve(problem, sparse_layout="csr")
    assert solution.receipt.j_hash == repeat.receipt.j_hash
    assert solution.receipt.receipt_hash == repeat.receipt.receipt_hash



def _community_graph(cross_heavy: bool):
    n = 16
    J = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(J, 0.0)
    left = np.arange(n) < n // 2
    cross = left[:, None] != left[None, :]
    J[cross] = 4.0 if cross_heavy else 0.1
    J[~cross & (J != 0.0)] = 0.1 if cross_heavy else 4.0
    return J


def test_community_layout_cache_does_not_collide_on_edge_weights():
    problem_a = sb.Problem.from_ising(H.to_csr(_community_graph(False)))
    problem_b = sb.Problem.from_ising(H.to_csr(_community_graph(True)))
    try:
        _solve(problem_a, sparse_layout="community", n_steps=2)
        cached_b = _solve(problem_b, sparse_layout="community", n_steps=60, seed=71)
    except (sb.ConfigurationError, ImportError) as exc:
        text = (str(exc) + " " + getattr(exc, "message", "") + " " + getattr(exc, "remedy", "")).lower()
        if "community" in text or "igraph" in text:
            pytest.skip("community extra (igraph) is not installed")
        raise

    code = r"""
import json
import numpy as np
import scipy.sparse as sp
import sbsolver as sb

n = 16
J = np.ones((n, n), dtype=np.float64)
np.fill_diagonal(J, 0.0)
left = np.arange(n) < n // 2
cross = left[:, None] != left[None, :]
J[cross] = 4.0
J[~cross & (J != 0.0)] = 0.1
solution = sb.solve(
    sb.Problem.from_ising(sp.csr_array(J)),
    sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        sparse_layout="community",
        n_steps=60,
        dt=0.1,
        init_range=0.5,
        seed=71,
    ),
)
print(json.dumps({"values": solution.values.tolist(), "energy": solution.energy}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=H.subprocess_env(),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    fresh_b = json.loads(proc.stdout.strip().splitlines()[-1])
    np.testing.assert_array_equal(
        np.asarray(cached_b.values), np.asarray(fresh_b["values"])
    )
    assert cached_b.energy == pytest.approx(fresh_b["energy"], abs=1e-12)
