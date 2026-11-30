"""Contract tests for ``Problem`` construction, validation, and domains.

Validates ``the problem-format contract`` and the ``Problem Model`` entity in
``the data model``: dense/CSR acceptance, the validation table (error types and
remedies), labels, offsets, immutability, QUBO conversion, polynomial models,
and domain conversions.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


def _valid_dense(n=4, dtype=np.float64):
    J = np.zeros((n, n), dtype=dtype)
    for i in range(n):
        j = (i + 1) % n
        J[i, j] = 1.0
        J[j, i] = 1.0
    return J


def _valid_csr(n=4):
    return sp.csr_array(_valid_dense(n))


# ---------------------------------------------------------------------------
# Acceptance and basic model properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_dense_ising_accepts_float_arrays(dtype):
    J = _valid_dense(5, dtype)
    h = np.zeros(5, dtype=dtype)
    problem = sb.Problem.from_ising(J, h)
    assert problem.domain == "spin"
    assert problem.n_vars == 5
    assert problem.n_spins == 5
    assert problem.J.shape == (5, 5)
    assert np.asarray(problem.h).shape == (5,)
    assert problem.n_spins == problem.J.shape[0]
    assert problem.labels == tuple(range(5))
    assert problem.offset == 0.0
    assert problem.nnz == 5 * 5  # dense counts n_spins * n_spins


def test_nested_lists_are_coerced_to_float64():
    J = [[0.0, 1.0], [1.0, 0.0]]
    problem = sb.Problem.from_ising(J, h=[0.5, -0.5])
    assert np.asarray(problem.J).dtype == np.float64
    assert np.asarray(problem.J).shape == (2, 2)


def test_h_none_means_zero_field():
    problem = sb.Problem.from_ising(_valid_dense(4))
    assert np.array_equal(np.asarray(problem.h), np.zeros(4))


@pytest.mark.parametrize("factory", [sp.csr_array, sp.csr_matrix])
def test_sparse_ising_accepts_csr_container(factory):
    dense = _valid_dense(6)
    problem = sb.Problem.from_ising(factory(dense))
    assert sp.issparse(problem.J)
    assert problem.J.shape == (6, 6)
    assert problem.nnz == int(np.count_nonzero(dense))


def test_labels_and_offset_are_preserved():
    labels = ("a", "b", "c")
    problem = sb.Problem.from_ising(
        _valid_dense(3), labels=labels, offset=1.25
    )
    assert problem.labels == labels
    assert problem.offset == pytest.approx(1.25)
    assert problem.domain == "spin"


def test_non_contiguous_dense_input_is_accepted_and_copied():
    J = np.asfortranarray(_valid_dense(4))
    problem = sb.Problem.from_ising(J)
    assert np.asarray(problem.J).shape == (4, 4)
    J[0, 1] = 123.0
    assert np.asarray(problem.J)[0, 1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Immutability and no mutation of caller arrays
# ---------------------------------------------------------------------------


def test_problem_arrays_are_read_only():
    J = _valid_dense(4)
    h = np.zeros(4)
    problem = sb.Problem.from_ising(J, h)
    with pytest.raises(ValueError):
        np.asarray(problem.J)[0, 1] = 5.0
    with pytest.raises(ValueError):
        np.asarray(problem.h)[0] = 5.0


def test_problem_is_immutable():
    problem = sb.Problem.from_ising(_valid_dense(3))
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        problem.offset = 1.0
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        problem.domain = "binary"


def test_caller_arrays_are_not_mutated_by_construction():
    J = _valid_dense(4)
    h = np.arange(4, dtype=np.float64)
    J_copy = J.copy()
    h_copy = h.copy()
    sb.Problem.from_ising(J, h)
    assert np.array_equal(J, J_copy)
    assert np.array_equal(h, h_copy)


def test_failed_validation_does_not_mutate_caller_arrays():
    J = _valid_dense(4)
    J[0, 1] = 5.0  # breaks symmetry
    J_copy = J.copy()
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_ising(J)
    assert np.array_equal(J, J_copy)


def test_sparse_input_data_is_not_mutated():
    dense = _valid_dense(4)
    csr = sp.csr_array(dense)
    data_copy = csr.data.copy()
    indices_copy = csr.indices.copy()
    sb.Problem.from_ising(csr)
    assert np.array_equal(csr.data, data_copy)
    assert np.array_equal(csr.indices, indices_copy)


# ---------------------------------------------------------------------------
# Validation table: error type and remedy
# ---------------------------------------------------------------------------


def _assert_error(exc_info, expected_type, hint):
    err = exc_info.value
    assert isinstance(err, expected_type)
    assert isinstance(err.message, str) and err.message
    assert isinstance(err.remedy, str) and err.remedy
    assert hint.lower() in (err.remedy + " " + err.message).lower()


def test_non_2d_coupling_is_rejected():
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(np.zeros(4))
    _assert_error(exc, sb.ProblemValidationError, "N")


def test_non_square_coupling_is_rejected():
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(np.zeros((3, 4)))
    _assert_error(exc, sb.ProblemValidationError, "N")


def test_h_length_mismatch_is_rejected():
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(_valid_dense(4), h=np.zeros(3))
    _assert_error(exc, sb.ProblemValidationError, "h")


def test_unsupported_dtype_is_rejected():
    J = np.zeros((3, 3), dtype=np.int64)
    J[0, 1] = J[1, 0] = 1
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(J)
    _assert_error(exc, sb.ProblemValidationError, "float")


def test_field_dtype_must_match_coupling_dtype():
    # the problem-format contract: h must share J's dtype.
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_ising(_valid_dense(3, np.float64), h=np.zeros(3, dtype=np.float32))
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_ising(_valid_dense(3, np.float32), h=np.zeros(3, dtype=np.float64))


def test_complex_coupling_is_rejected():
    J = np.zeros((3, 3), dtype=np.complex128)
    J[0, 1] = J[1, 0] = 1.0
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_ising(J)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_coupling_raises_non_finite_error(bad):
    J = _valid_dense(3)
    J[0, 2] = bad
    with pytest.raises(sb.NonFiniteError) as exc:
        sb.Problem.from_ising(J)
    _assert_error(exc, sb.NonFiniteError, "nan")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_field_raises_non_finite_error(bad):
    h = np.zeros(3)
    h[1] = bad
    with pytest.raises(sb.NonFiniteError):
        sb.Problem.from_ising(_valid_dense(3), h)


def test_non_finite_offset_raises_non_finite_error():
    with pytest.raises(sb.NonFiniteError):
        sb.Problem.from_ising(_valid_dense(3), offset=np.inf)


def test_non_symmetric_coupling_is_rejected_without_repair():
    J = _valid_dense(3)
    J[0, 1] = 2.0  # J[1, 0] remains 1.0
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(J)
    _assert_error(exc, sb.ProblemValidationError, "symmetr")


def test_non_zero_diagonal_is_rejected_without_repair():
    J = _valid_dense(3)
    J[1, 1] = 0.5
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(J)
    _assert_error(exc, sb.ProblemValidationError, "diagonal")


def test_duplicate_labels_are_rejected():
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(_valid_dense(3), labels=("a", "a", "b"))
    _assert_error(exc, sb.ProblemValidationError, "label")


def test_label_count_mismatch_is_rejected():
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_ising(_valid_dense(3), labels=("a", "b"))


# ---------------------------------------------------------------------------
# CSR canonical-form rules
# ---------------------------------------------------------------------------


def _csr_from_arrays(data, indices, indptr, shape):
    return sp.csr_array(
        (np.asarray(data, dtype=np.float64), np.asarray(indices), np.asarray(indptr)),
        shape=shape,
    )


def test_unsorted_csr_indices_are_rejected_with_remedy():
    # Symmetric path 0-2, 1-2 with row 2 stored as columns [1, 0] (unsorted).
    data = np.array([1.0, 1.0, 1.0, 1.0])
    indices = np.array([2, 2, 1, 0])
    indptr = np.array([0, 1, 2, 4])
    unsorted = sp.csr_array((data, indices, indptr), shape=(3, 3))
    assert unsorted.has_sorted_indices is False
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(unsorted)
    _assert_error(exc, sb.ProblemValidationError, "sort")


def test_duplicate_csr_entries_are_rejected_with_remedy():
    # Duplicate entries that sum to a symmetric zero-diagonal matrix.
    data = np.array([0.5, 0.5, 0.5, 0.5])
    indices = np.array([1, 1, 0, 0])
    indptr = np.array([0, 2, 4])
    duplicate = sp.csr_array((data, indices, indptr), shape=(2, 2))
    assert duplicate.has_canonical_format is False
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(duplicate)
    _assert_error(exc, sb.ProblemValidationError, "duplicate")


def test_upper_triangular_only_csr_is_rejected_with_remedy():
    data = np.array([1.0, 1.0])
    indices = np.array([1, 2])
    indptr = np.array([0, 1, 2, 2])
    upper = sp.csr_array((data, indices, indptr), shape=(3, 3))
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(upper)
    # The contract states both applicable remedies (store both triangles /
    # symmetrize explicitly); either is acceptable for a triangular input.
    text = (exc.value.remedy + " " + exc.value.message).lower()
    assert "triangle" in text or "symmetr" in text


def test_explicit_zero_diagonal_in_csr_is_allowed():
    dense = _valid_dense(3)
    dense[1, 1] = 0.0
    csr = sp.csr_array(dense)
    problem = sb.Problem.from_ising(csr)
    assert problem.n_spins == 3


def test_csr_float32_is_accepted():
    dense = _valid_dense(3, np.float32)
    problem = sb.Problem.from_ising(sp.csr_array(dense))
    assert problem.J.dtype == np.float32


# ---------------------------------------------------------------------------
# Domain conversions
# ---------------------------------------------------------------------------


def test_spin_domain_round_trip():
    problem = sb.Problem.from_ising(_valid_dense(4))
    spins = np.array([1, -1, 1, -1], dtype=np.int8)
    np.testing.assert_array_equal(np.asarray(problem.to_spins(spins)), spins)
    out = problem.from_spins(spins)
    assert out.dtype == np.int8
    np.testing.assert_array_equal(np.asarray(out), spins)


def test_spin_domain_rejects_values_outside_minus_one_plus_one():
    problem = sb.Problem.from_ising(_valid_dense(3))
    with pytest.raises(sb.ProblemValidationError):
        problem.to_spins([0, 1, -1])


def test_binary_domain_conversion():
    problem = sb.Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])
    assert problem.domain == "binary"
    np.testing.assert_array_equal(np.asarray(problem.to_spins([0, 1])), [-1, 1])
    out = problem.from_spins([-1, 1])
    assert out.dtype == np.int8
    np.testing.assert_array_equal(np.asarray(out), [0, 1])


def test_integer_domain_counts_and_little_endian_decode():
    coefficients = {(0,): 1.0, (0, 0): 0.5}
    problem = sb.Problem.from_polynomial(
        coefficients, n_vars=1, domain="integer", bit_widths={0: 3}
    )
    assert problem.domain == "integer"
    assert problem.n_vars == 1
    assert problem.n_spins == 3 == problem.J.shape[0]

    spins = np.array([1, -1, 1], dtype=np.int8)  # 1*1 + 2*0 + 4*1 = 5
    values = problem.from_spins(spins)
    assert values.dtype == np.int64
    np.testing.assert_array_equal(np.asarray(values), [5])
    np.testing.assert_array_equal(
        np.asarray(problem.to_spins([5])), spins
    )


def test_integer_domain_requires_bit_widths():
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_polynomial({(0,): 1.0}, n_vars=1, domain="integer")


@pytest.mark.parametrize("widths", [{0: 0}, {0: -2}])
def test_integer_domain_rejects_invalid_bit_widths(widths):
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_polynomial(
            {(0,): 1.0}, n_vars=1, domain="integer", bit_widths=widths
        )


def test_integer_domain_two_variables_n_spins_is_sum_of_widths():
    problem = sb.Problem.from_polynomial(
        {(0,): 1.0, (1,): 1.0},
        n_vars=2,
        domain="integer",
        bit_widths={0: 2, 1: 3},
    )
    assert problem.n_vars == 2
    assert problem.n_spins == 5


def test_from_spins_wrong_length_is_rejected():
    problem = sb.Problem.from_polynomial(
        {(0,): 1.0}, n_vars=1, domain="integer", bit_widths={0: 3}
    )
    with pytest.raises(sb.ProblemValidationError):
        problem.from_spins([1, -1])


# ---------------------------------------------------------------------------
# QUBO conversion (the energy-convention contract worked examples)
# ---------------------------------------------------------------------------


def test_one_variable_qubo_worked_example():
    problem = sb.Problem.from_qubo([[2.0]])
    assert problem.domain == "binary"
    assert problem.n_vars == 1
    assert np.asarray(problem.J).shape == (1, 1)
    assert float(np.asarray(problem.J)[0, 0]) == pytest.approx(0.0)
    assert float(np.asarray(problem.h)[0]) == pytest.approx(-1.0)
    assert problem.offset == pytest.approx(1.0)
    for z in (0, 1):
        expected = 2.0 * z
        assert problem.energy(np.array([z])) == pytest.approx(expected, abs=1e-12)


def test_two_variable_qubo_worked_example():
    Q = np.array([[0.0, 1.0], [1.0, 0.0]])
    problem = sb.Problem.from_qubo(Q)
    np.testing.assert_allclose(
        np.asarray(problem.J), np.array([[0.0, -0.5], [-0.5, 0.0]]), atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(problem.h), [-0.5, -0.5], atol=1e-12)
    assert problem.offset == pytest.approx(0.5)
    for z0 in (0, 1):
        for z1 in (0, 1):
            z = np.array([z0, z1])
            expected = float(z @ Q @ z)
            assert problem.energy(z) == pytest.approx(expected, abs=1e-12)
            spins = problem.to_spins(z)
            assert H.canonical_energy(problem.J, problem.h, spins) + problem.offset == pytest.approx(
                expected, abs=1e-12
            )


def test_asymmetric_qubo_uses_only_the_symmetric_part():
    Q = np.array([[0.0, 1.0], [0.0, 0.0]])
    problem = sb.Problem.from_qubo(Q)
    np.testing.assert_allclose(
        np.asarray(problem.J), np.array([[0.0, -0.25], [-0.25, 0.0]]), atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(problem.h), [-0.25, -0.25], atol=1e-12)
    assert problem.offset == pytest.approx(0.25)
    for z0 in (0, 1):
        for z1 in (0, 1):
            z = np.array([z0, z1])
            assert problem.energy(z) == pytest.approx(float(z @ Q @ z), abs=1e-12)


def test_diagonal_qubo_worked_example():
    Q = np.diag([2.0, 3.0])
    problem = sb.Problem.from_qubo(Q)
    np.testing.assert_allclose(np.asarray(problem.J), np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(np.asarray(problem.h), [-1.0, -1.5], atol=1e-12)
    assert problem.offset == pytest.approx(2.5)
    for z0 in (0, 1):
        for z1 in (0, 1):
            z = np.array([z0, z1])
            assert problem.energy(z) == pytest.approx(2.0 * z0 + 3.0 * z1, abs=1e-12)


def test_sparse_qubo_is_accepted():
    Q = sp.csr_array(np.array([[0.0, 1.0], [1.0, 0.0]]))
    problem = sb.Problem.from_qubo(Q)
    assert problem.energy(np.array([1, 1])) == pytest.approx(2.0, abs=1e-12)


def test_ising_offset_is_applied_to_energy():
    problem = sb.Problem.from_ising(_valid_dense(3), offset=1.5)
    spins = np.array([1, -1, 1], dtype=np.int8)
    canonical = H.canonical_energy(problem.J, problem.h, spins)
    assert problem.canonical_energy(spins) == pytest.approx(canonical, abs=1e-12)
    assert problem.energy(spins) == pytest.approx(canonical + 1.5, abs=1e-12)


# ---------------------------------------------------------------------------
# Polynomial frontend
# ---------------------------------------------------------------------------


def test_binary_polynomial_energy_matches_direct_evaluation():
    coefficients = {(): 0.5, (0,): -1.0, (0, 1): 2.0}
    problem = sb.Problem.from_polynomial(coefficients, n_vars=2)
    assert problem.domain == "binary"
    assert problem.n_vars == 2
    for z0 in (0, 1):
        for z1 in (0, 1):
            expected = 0.5 - 1.0 * z0 + 2.0 * z0 * z1
            assert problem.energy(np.array([z0, z1])) == pytest.approx(
                expected, abs=1e-12
            )


def test_binary_polynomial_constant_offset_relation():
    coefficients = {(): 0.5, (0,): -1.0, (0, 1): 2.0}
    problem = sb.Problem.from_polynomial(coefficients, n_vars=2)
    for z0 in (0, 1):
        for z1 in (0, 1):
            z = np.array([z0, z1])
            spins = problem.to_spins(z)
            assert problem.energy(z) == pytest.approx(
                H.canonical_energy(problem.J, problem.h, spins) + problem.offset,
                abs=1e-12,
            )


def test_polynomial_rejects_degrees_above_two():
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_polynomial({(0, 1, 2): 1.0}, n_vars=3)


def test_polynomial_rejects_variable_index_out_of_range():
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_polynomial({(0, 5): 1.0}, n_vars=2)


def test_integer_polynomial_energy_matches_direct_evaluation():
    # E(x) = x + 0.5 * x**2 with x in [0, 7].
    coefficients = {(0,): 1.0, (0, 0): 0.5}
    problem = sb.Problem.from_polynomial(
        coefficients, n_vars=1, domain="integer", bit_widths={0: 3}
    )
    for value in range(8):
        expected = value + 0.5 * value * value
        assert problem.energy(np.array([value], dtype=np.int64)) == pytest.approx(
            expected, abs=1e-9
        )


def test_integer_polynomial_two_variable_energy():
    coefficients = {(): 0.25, (0,): 1.0, (1,): -2.0, (0, 1): 0.5}
    problem = sb.Problem.from_polynomial(
        coefficients,
        n_vars=2,
        domain="integer",
        bit_widths={0: 2, 1: 2},
    )
    for x0 in range(4):
        for x1 in range(4):
            expected = 0.25 + x0 - 2.0 * x1 + 0.5 * x0 * x1
            assert problem.energy(np.array([x0, x1], dtype=np.int64)) == pytest.approx(
                expected, abs=1e-9
            )


# ---------------------------------------------------------------------------
# dimod frontend (optional extra)
# ---------------------------------------------------------------------------


def test_dimod_binary_model_sign_convention_and_offset():
    dimod = pytest.importorskip("dimod")
    bqm = dimod.BinaryQuadraticModel(
        {"a": 1.0, "b": -2.0}, {("a", "b"): 3.0}, 0.25, dimod.BINARY
    )
    problem = sb.Problem.from_dimod(bqm)
    assert problem.domain == "binary"
    assert problem.labels == ("a", "b")
    assert sp.issparse(problem.J), "from_dimod must build canonical CSR J"
    # BINARY maps through the QUBO conversion: offset_Q = 0.25 here, and the
    # BQM constant offset 0.25 is added on top -> 0.5.
    assert problem.offset == pytest.approx(0.5)
    for za in (0, 1):
        for zb in (0, 1):
            values = np.array([za, zb], dtype=np.int8)
            expected = bqm.energy({"a": za, "b": zb})
            assert problem.energy(values) == pytest.approx(expected, abs=1e-9)
            spins = problem.to_spins(values)
            assert problem.canonical_energy(spins) + problem.offset == pytest.approx(
                expected, abs=1e-9
            )


def test_dimod_spin_model_sign_negation_and_offset():
    dimod = pytest.importorskip("dimod")
    bqm = dimod.BinaryQuadraticModel(
        {"a": 0.5, "b": -0.5}, {("a", "b"): 1.0}, 0.75, dimod.SPIN
    )
    problem = sb.Problem.from_dimod(bqm)
    assert problem.domain == "spin"
    assert problem.labels == ("a", "b")
    assert problem.offset == pytest.approx(0.75)
    np.testing.assert_allclose(
        np.asarray(problem.J.toarray()) if sp.issparse(problem.J) else np.asarray(problem.J),
        np.array([[0.0, -1.0], [-1.0, 0.0]]),
        atol=1e-12,
    )
    for sa in (-1, 1):
        for sb_ in (-1, 1):
            spins = np.array([sa, sb_], dtype=np.int8)
            expected = bqm.energy({"a": sa, "b": sb_})
            assert problem.energy(spins) == pytest.approx(expected, abs=1e-9)
            assert problem.canonical_energy(spins) + problem.offset == pytest.approx(
                expected, abs=1e-9
            )


def test_dimod_sample_set_is_not_a_problem_definition():
    dimod = pytest.importorskip("dimod")
    sampleset = dimod.SampleSet.from_samples(
        [{"a": 0, "b": 1}], vartype=dimod.BINARY, energy=[0.0]
    )
    with pytest.raises(sb.ProblemValidationError):
        sb.Problem.from_dimod(sampleset)
