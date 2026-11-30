"""Contract tests for canonical energy, frontend conversions, and offsets.

Validates ``the energy-convention contract`` (canonical form, QUBO mapping,
dimod and Python-SB sign conventions, reporting rules).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


def _direct_canonical(J, h, s):
    J = np.asarray(J, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    return float(-0.5 * s @ J @ s - h @ s)


# ---------------------------------------------------------------------------
# Canonical form
# ---------------------------------------------------------------------------


def test_canonical_energy_matches_definition_on_random_problems():
    rng = np.random.default_rng(11)
    for n in (2, 5, 9):
        J = H.make_random_symmetric(n, seed=n, scale=1.0)
        h = rng.normal(size=n)
        problem = sb.Problem.from_ising(J, h)
        for _ in range(5):
            s = rng.choice([-1, 1], size=n).astype(np.int8)
            expected = _direct_canonical(J, h, s)
            assert problem.canonical_energy(s) == pytest.approx(expected, abs=1e-12)


def test_sparse_canonical_energy_matches_dense():
    J = H.make_random_symmetric(12, seed=5)
    h = np.linspace(-1.0, 1.0, 12)
    dense_problem = sb.Problem.from_ising(J, h)
    sparse_problem = sb.Problem.from_ising(sp.csr_array(J), h)
    rng = np.random.default_rng(2)
    for _ in range(5):
        s = rng.choice([-1, 1], size=12).astype(np.int8)
        assert dense_problem.canonical_energy(s) == pytest.approx(
            sparse_problem.canonical_energy(s), abs=1e-12
        )


# ---------------------------------------------------------------------------
# QUBO worked examples (the energy-convention contract)
# ---------------------------------------------------------------------------


def test_one_variable_qubo_worked_example():
    problem = sb.Problem.from_qubo([[2.0]])
    assert float(np.asarray(problem.h)[0]) == pytest.approx(-1.0)
    assert problem.offset == pytest.approx(1.0)
    # E_std(s) = s; E_std(s) + offset = s + 1 = 2z.
    for spin, z in ((-1, 0), (1, 1)):
        spins = np.array([spin], dtype=np.int8)
        assert problem.canonical_energy(spins) == pytest.approx(float(spin), abs=1e-12)
        assert problem.canonical_energy(spins) + problem.offset == pytest.approx(
            2.0 * z, abs=1e-12
        )
        assert problem.energy(np.array([z])) == pytest.approx(2.0 * z, abs=1e-12)


def test_two_variable_qubo_worked_example_formula():
    Q = np.array([[0.0, 1.0], [1.0, 0.0]])
    problem = sb.Problem.from_qubo(Q)
    # E_std(s) = 0.5 s1 s2 + 0.5 (s1 + s2) and E_std + offset = 0.5 (s1+1)(s2+1).
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            spins = np.array([s0, s1], dtype=np.int8)
            expected = 0.5 * s0 * s1 + 0.5 * (s0 + s1)
            assert problem.canonical_energy(spins) == pytest.approx(expected, abs=1e-12)
            assert problem.canonical_energy(spins) + problem.offset == pytest.approx(
                0.5 * (s0 + 1) * (s1 + 1), abs=1e-12
            )


def test_qubo_offset_relation_holds_for_every_assignment():
    Q = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, -0.5], [0.0, -0.5, 0.25]])
    problem = sb.Problem.from_qubo(Q)
    for z0 in (0, 1):
        for z1 in (0, 1):
            for z2 in (0, 1):
                z = np.array([z0, z1, z2], dtype=np.int8)
                direct = float(z.astype(np.float64) @ Q @ z.astype(np.float64))
                assert problem.energy(z) == pytest.approx(direct, abs=1e-9)
                spins = problem.to_spins(z)
                assert problem.canonical_energy(spins) + problem.offset == pytest.approx(
                    direct, abs=1e-9
                )


# ---------------------------------------------------------------------------
# dimod Ising worked example
# ---------------------------------------------------------------------------


def test_dimod_ising_worked_example():
    dimod = pytest.importorskip("dimod")
    J_d = np.array([[0.0, 1.0], [1.0, 0.0]])
    h_d = np.array([0.5, -0.5])
    bqm = dimod.BinaryQuadraticModel(
        {"v0": 0.5, "v1": -0.5}, {("v0", "v1"): 1.0}, 0.0, dimod.SPIN
    )
    problem = sb.Problem.from_dimod(bqm)
    # E_d(s) = 0.5 s^T J_d s + h_d^T s; canonical mapping must reproduce it.
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            s = np.array([s0, s1], dtype=np.float64)
            expected = 0.5 * s @ J_d @ s + h_d @ s
            by_label = {"v0": s0, "v1": s1}
            spins = np.array([by_label[label] for label in problem.labels], dtype=np.int8)
            assert problem.canonical_energy(spins) == pytest.approx(expected, abs=1e-12)
            assert problem.energy(spins) == pytest.approx(expected, abs=1e-12)


def test_python_sb_convention_is_negated_field():
    # simulated-bifurcation-algorithm: E_p = -0.5 s^T J_p s + h_p^T s.
    J_p = np.array([[0.0, 1.0], [1.0, 0.0]])
    h_p = np.array([0.5, -0.5])
    problem = sb.Problem.from_ising(J_p, h=-h_p)
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            s = np.array([s0, s1], dtype=np.int8)
            expected = -0.5 * np.asarray(s, float) @ J_p @ np.asarray(s, float) + h_p @ s
            assert problem.canonical_energy(s) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# Reporting rules: Solution.energy, Solution.energy_original, offsets
# ---------------------------------------------------------------------------


def _solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=25,
        dt=0.1,
        init_range=0.5,
        seed=13,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def test_solution_energy_agrees_with_canonical_energy():
    problem = sb.Problem.from_ising(H.make_ring(6))
    solution = _solve(problem)
    spins = problem.to_spins(solution.values)
    assert solution.energy == pytest.approx(
        problem.canonical_energy(spins), abs=1e-6
    )


def test_solution_energy_original_is_canonical_plus_offset():
    problem = sb.Problem.from_ising(H.make_ring(6), offset=2.5)
    solution = _solve(problem)
    assert solution.energy_original == pytest.approx(
        solution.energy + problem.offset, abs=1e-6
    )
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-6
    )


def test_qubo_solution_reports_both_conventions():
    Q = [[0.0, 1.0], [1.0, 0.0]]
    problem = sb.Problem.from_qubo(Q)
    solution = _solve(problem, n_steps=20, seed=5)
    z = solution.values
    qubo_energy = sum(
        Q[i][j] * int(z[i]) * int(z[j]) for i in range(2) for j in range(2)
    )
    assert solution.energy_original == pytest.approx(qubo_energy, abs=1e-6)
    assert solution.energy + problem.offset == pytest.approx(qubo_energy, abs=1e-6)
    assert solution.energy == pytest.approx(
        problem.canonical_energy(problem.to_spins(z)), abs=1e-6
    )


def test_sign_and_domain_mapping_rules():
    problem = sb.Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_array_equal(np.asarray(problem.to_spins([1, 0])), [1, -1])
    np.testing.assert_array_equal(np.asarray(problem.from_spins([1, -1])), [1, 0])
