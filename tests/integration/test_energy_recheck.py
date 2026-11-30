"""Pointwise original-domain energy re-evaluation for every frontend.

Validates ``the energy-convention contract`` and
``the verification contract``: for Ising, QUBO,
binary/integer polynomial, and dimod models, the solution's canonical energy,
original-domain energy, and an independently evaluated objective must agree
within 1e-6 up to the documented offset.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def _solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=15,
        dt=0.1,
        init_range=0.5,
        seed=2,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def _assert_invariants(problem, solution, tolerance=1e-6):
    independent_original = problem.energy(solution.values)
    spins = problem.to_spins(solution.values)
    independent_canonical = problem.canonical_energy(spins)

    assert solution.energy_original == pytest.approx(
        independent_original, abs=tolerance
    )
    assert solution.energy == pytest.approx(
        independent_canonical, abs=tolerance
    )
    assert solution.energy_original == pytest.approx(
        solution.energy + problem.offset, abs=tolerance
    )


def test_ising_original_domain_recheck_with_offset():
    J = H.make_random_symmetric(10, seed=4, scale=0.5)
    h = np.linspace(-0.4, 0.4, 10)
    problem = sb.Problem.from_ising(J, h, offset=1.5)
    solution = _solve(problem)
    _assert_invariants(problem, solution)


def test_qubo_original_domain_recheck_against_direct_objective():
    Q = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, -0.5], [0.0, -0.5, 0.25]])
    problem = sb.Problem.from_qubo(Q)
    solution = _solve(problem)
    z = solution.values.astype(np.float64)
    direct = float(z @ Q @ z)
    assert problem.energy(solution.values) == pytest.approx(direct, abs=1e-9)
    assert solution.energy_original == pytest.approx(direct, abs=1e-6)
    _assert_invariants(problem, solution)


def test_binary_polynomial_original_domain_recheck():
    coefficients = {(): 0.5, (0,): -1.0, (1,): 0.75, (0, 1): 2.0}
    problem = sb.Problem.from_polynomial(coefficients, n_vars=2)
    solution = _solve(problem)
    z = [int(v) for v in solution.values]

    def direct(z_values):
        total = 0.0
        for monomial, coefficient in coefficients.items():
            term = coefficient
            for index in monomial:
                term *= z_values[index]
            total += term
        return float(total)

    assert problem.energy(solution.values) == pytest.approx(direct(z), abs=1e-9)
    _assert_invariants(problem, solution)


def test_integer_polynomial_original_domain_recheck():
    coefficients = {(): 0.25, (0,): 1.0, (1,): -2.0, (0, 1): 0.5}
    problem = sb.Problem.from_polynomial(
        coefficients,
        n_vars=2,
        domain="integer",
        bit_widths={0: 2, 1: 2},
    )
    solution = _solve(problem, n_steps=5)
    assert solution.values.dtype == np.int64
    x = [int(v) for v in solution.values]
    assert all(0 <= x[i] <= 3 for i in range(2))

    def direct(x_values):
        total = 0.0
        for monomial, coefficient in coefficients.items():
            term = coefficient
            for index in monomial:
                term *= x_values[index]
            total += term
        return float(total)

    assert problem.energy(solution.values) == pytest.approx(direct(x), abs=1e-9)
    _assert_invariants(problem, solution)
    receipt = solution.receipt
    assert receipt.n_vars == 2
    assert receipt.n_spins == 4
    assert receipt.bit_encoding == "unsigned_le"


def test_dimod_binary_recheck():
    dimod = pytest.importorskip("dimod")
    bqm = dimod.BinaryQuadraticModel(
        {"a": 1.0, "b": -2.0}, {("a", "b"): 3.0}, 0.25, dimod.BINARY
    )
    problem = sb.Problem.from_dimod(bqm)
    solution = _solve(problem, n_steps=10)
    labels = problem.labels
    sample = {label: int(value) for label, value in zip(labels, solution.values)}
    assert solution.energy_original == pytest.approx(
        bqm.energy(sample), abs=1e-6
    )
    _assert_invariants(problem, solution)


def test_dimod_spin_recheck():
    dimod = pytest.importorskip("dimod")
    bqm = dimod.BinaryQuadraticModel(
        {"a": 0.5, "b": -0.5}, {("a", "b"): 1.0}, 0.75, dimod.SPIN
    )
    problem = sb.Problem.from_dimod(bqm)
    solution = _solve(problem, n_steps=10)
    labels = problem.labels
    sample = {label: int(value) for label, value in zip(labels, solution.values)}
    assert solution.energy_original == pytest.approx(
        bqm.energy(sample), abs=1e-6
    )
    _assert_invariants(problem, solution)
