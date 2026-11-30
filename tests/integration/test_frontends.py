"""Integration tests for polynomial and dimod frontends.

Validates ``the problem-format contract`` (binary/integer polynomial expansion,
little-endian integer decode, dimod BINARY/SPIN sign conventions and offsets,
``to_sampleset``).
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
        n_steps=50,
        seed=2,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


# ---------------------------------------------------------------------------
# Binary polynomial: brute-force optimum on a tiny instance
# ---------------------------------------------------------------------------


def test_binary_polynomial_matches_brute_force_on_dominant_linear_model():
    coefficients = {(0,): -10.0, (1,): 10.0, (0, 1): 0.1}
    problem = sb.Problem.from_polynomial(coefficients, n_vars=2)
    assert problem.domain == "binary"
    assert problem.n_vars == 2

    assignments = [(0, 0), (0, 1), (1, 0), (1, 1)]
    direct = {
        z: sum(
            coefficient * np.prod([z[i] for i in monomial]) if monomial else coefficient
            for monomial, coefficient in coefficients.items()
        )
        for z in assignments
    }
    brute_min = min(direct.values())
    brute_argmin = min(direct, key=direct.get)

    solution = _solve(problem, n_steps=100)
    assert tuple(int(v) for v in solution.values) == brute_argmin
    assert solution.energy_original == pytest.approx(brute_min, abs=1e-6)
    assert solution.energy == pytest.approx(
        problem.canonical_energy(problem.to_spins(solution.values)), abs=1e-6
    )


def test_binary_polynomial_energy_accounting_on_solution():
    coefficients = {(): 0.5, (0,): -1.0, (1,): 0.75, (0, 1): 2.0}
    problem = sb.Problem.from_polynomial(coefficients, n_vars=2)
    solution = _solve(problem, n_steps=20)
    z = [int(v) for v in solution.values]
    expected = 0.5 - 1.0 * z[0] + 0.75 * z[1] + 2.0 * z[0] * z[1]
    assert solution.energy_original == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# Integer polynomial: unsigned little-endian encoding
# ---------------------------------------------------------------------------


def test_integer_polynomial_little_endian_round_trip_and_solve():
    coefficients = {(): 0.25, (0,): 1.0, (1,): -2.0, (0, 1): 0.5}
    problem = sb.Problem.from_polynomial(
        coefficients,
        n_vars=2,
        domain="integer",
        bit_widths={0: 2, 1: 1},
    )
    assert problem.n_vars == 2
    assert problem.n_spins == 3

    # Little-endian bit expansion: var0 uses bits 0,1; var1 uses bit 2.
    spins = np.array([1, 1, 1], dtype=np.int8)  # x0 = 3, x1 = 1
    np.testing.assert_array_equal(np.asarray(problem.from_spins(spins)), [3, 1])
    np.testing.assert_array_equal(np.asarray(problem.to_spins([3, 1])), spins)

    solution = _solve(problem, n_steps=10)
    assert solution.values.dtype == np.int64
    assert solution.values.shape == (2,)
    x = [int(v) for v in solution.values]
    assert 0 <= x[0] <= 3 and 0 <= x[1] <= 1
    expected = 0.25 + x[0] - 2.0 * x[1] + 0.5 * x[0] * x[1]
    assert solution.energy_original == pytest.approx(expected, abs=1e-6)
    assert solution.receipt.n_vars == 2
    assert solution.receipt.n_spins == 3
    assert solution.receipt.bit_encoding == "unsigned_le"
    assert solution.receipt.frontend == "polynomial"


# ---------------------------------------------------------------------------
# dimod frontend
# ---------------------------------------------------------------------------


def _bqm_binary():
    dimod = pytest.importorskip("dimod")
    return dimod, dimod.BinaryQuadraticModel(
        {"a": 1.0, "b": -2.0}, {("a", "b"): 3.0}, 0.25, dimod.BINARY
    )


def test_dimod_binary_solve_energy_and_labels():
    dimod, bqm = _bqm_binary()
    problem = sb.Problem.from_dimod(bqm)
    assert problem.domain == "binary"
    assert problem.labels == ("a", "b")
    solution = _solve(problem, n_steps=20)
    sample = {
        label: int(value) for label, value in zip(problem.labels, solution.values)
    }
    assert solution.energy_original == pytest.approx(bqm.energy(sample), abs=1e-6)
    assert solution.energy + problem.offset == pytest.approx(
        solution.energy_original, abs=1e-6
    )


def test_dimod_spin_solve_energy_and_sign_negation():
    dimod = pytest.importorskip("dimod")
    bqm = dimod.BinaryQuadraticModel(
        {"a": 0.5, "b": -0.5}, {("a", "b"): 1.0}, 0.75, dimod.SPIN
    )
    problem = sb.Problem.from_dimod(bqm)
    assert problem.domain == "spin"
    assert problem.offset == pytest.approx(0.75)
    solution = _solve(problem, n_steps=20)
    sample = {
        label: int(value) for label, value in zip(problem.labels, solution.values)
    }
    assert solution.energy_original == pytest.approx(bqm.energy(sample), abs=1e-6)


def test_to_sampleset_returns_dimod_sampleset_with_labels_and_energies():
    dimod = pytest.importorskip("dimod")
    problem = sb.Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])
    solution = _solve(problem, n_steps=20)
    sampleset = sb.to_sampleset(problem, solution)
    assert isinstance(sampleset, dimod.SampleSet)
    assert len(sampleset) == 1
    assert set(sampleset.variables) == set(problem.labels)
    assert sampleset.record["energy"][0] == pytest.approx(
        solution.energy_original, abs=1e-6
    )
    first = sampleset.first.sample
    for label, value in zip(problem.labels, solution.values):
        assert first[label] == int(value)


def test_to_sampleset_is_the_only_dimod_export_path():
    dimod = pytest.importorskip("dimod")
    # A SampleSet is not accepted as a problem definition.
    sampleset = dimod.SampleSet.from_samples(
        [{"a": 0, "b": 1}], vartype=dimod.BINARY, energy=[0.0]
    )
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_dimod(sampleset)
