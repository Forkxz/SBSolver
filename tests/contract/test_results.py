"""Contract tests for ``Solution`` and ``RunReceipt`` semantics.

Validates ``the results contract``: status semantics, value domains/ordering,
energy invariants, best-of-batch selection, receipt fields, canonical JSON, and
receipt-hash stability.
"""

from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


def _solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=5,
        seed=0,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def make_problem():
    return sb.Problem.from_ising(H.make_path(6))


# ---------------------------------------------------------------------------
# Solution fields and status semantics
# ---------------------------------------------------------------------------


def test_solution_field_shapes_and_types():
    problem = make_problem()
    solution = _solve(problem)
    assert isinstance(solution, sb.Solution)
    assert solution.values.shape == (problem.n_vars,)
    assert solution.values.dtype == np.int8
    assert set(np.unique(solution.values)).issubset({-1, 1})
    assert isinstance(solution.energy, (float, np.floating))
    assert np.isfinite(solution.energy)
    assert isinstance(solution.energy_original, (float, np.floating))
    assert np.isfinite(solution.energy_original)
    assert solution.status in {"converged", "max_steps", "timeout", "interrupted", "degenerate"}
    assert isinstance(solution.steps_run, (int, np.integer))
    assert 0 <= solution.steps_run <= 5
    assert solution.best_index is None
    assert solution.batch_energies is None
    assert isinstance(solution.warnings, tuple)
    assert all(isinstance(w, str) for w in solution.warnings)
    assert isinstance(solution.receipt, sb.RunReceipt)


def test_full_budget_without_early_stop_is_max_steps():
    solution = _solve(make_problem(), n_steps=7)
    assert solution.status == "max_steps"
    assert solution.steps_run == 7


def test_solution_is_frozen_and_values_read_only():
    solution = _solve(make_problem())
    with pytest.raises(dataclasses.FrozenInstanceError):
        solution.status = "converged"
    with pytest.raises(ValueError):
        solution.values[0] = -solution.values[0]


def test_degenerate_problem_status_and_energy():
    problem = sb.Problem.from_ising(np.zeros((1, 1)), h=np.array([-1.0]))
    solution = _solve(problem)
    assert solution.status == "degenerate"
    assert solution.steps_run == 0
    assert solution.values.shape == (1,)
    assert int(solution.values[0]) == -1
    assert np.isfinite(solution.energy)
    assert np.isfinite(solution.energy_original)
    assert solution.receipt.steps_run == 0
    assert solution.receipt.n_spins == 1


def test_zero_coupling_problem_is_degenerate_and_uses_field_sign():
    problem = sb.Problem.from_ising(
        np.zeros((3, 3)), h=np.array([0.0, 2.0, -3.0])
    )
    solution = _solve(problem)
    assert solution.status == "degenerate"
    np.testing.assert_array_equal(np.asarray(solution.values), [1, 1, -1])
    assert solution.energy == pytest.approx(-5.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Energy invariants
# ---------------------------------------------------------------------------


def test_energy_invariants_hold():
    problem = make_problem()
    solution = _solve(problem, n_steps=30, seed=4)
    spins = problem.to_spins(solution.values)
    assert solution.energy == pytest.approx(
        problem.canonical_energy(spins), abs=1e-6
    )
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-6
    )
    assert solution.energy_original == pytest.approx(
        solution.energy + problem.offset, abs=1e-6
    )


# ---------------------------------------------------------------------------
# Batch results
# ---------------------------------------------------------------------------


def test_return_all_populates_batch_energies_and_best_index():
    problem = make_problem()
    solution = _solve(
        problem, batch_size=4, n_steps=10, seed=21, return_all=True
    )
    assert solution.values.shape == (4, problem.n_vars)
    assert solution.batch_energies.shape == (4,)
    assert solution.best_index == int(np.argmin(solution.batch_energies))
    assert solution.energy == pytest.approx(
        float(solution.batch_energies[solution.best_index]), abs=1e-6
    )
    best_values = solution.values[solution.best_index]
    assert solution.energy == pytest.approx(
        problem.canonical_energy(problem.to_spins(best_values)), abs=1e-6
    )


def test_batch_without_return_all_still_reports_best_index():
    problem = make_problem()
    solution = _solve(problem, batch_size=3, n_steps=8, seed=2, return_all=False)
    assert solution.values.shape == (problem.n_vars,)
    assert solution.batch_energies is None
    assert solution.best_index is not None
    assert 0 <= solution.best_index < 3


# ---------------------------------------------------------------------------
# RunReceipt required flat fields
# ---------------------------------------------------------------------------

REQUIRED_RECEIPT_FIELDS = (
    "library_version",
    "variant",
    "variant_params",
    "storage",
    "device",
    "dtype",
    "compute_dtype",
    "padding_width",
    "tf32",
    "sparse_layout",
    "input_conversion",
    "operator",
    "batch_size",
    "seed",
    "steps_requested",
    "steps_run",
    "dt",
    "init_range",
    "n_vars",
    "n_spins",
    "nnz",
    "j_hash",
    "h_hash",
    "energy_convention",
    "offset",
    "frontend",
    "bit_encoding",
    "warnings",
    "receipt_hash",
)


def test_receipt_has_all_required_flat_fields():
    problem = make_problem()
    solution = _solve(problem, n_steps=6, seed=9)
    receipt = solution.receipt
    for field in REQUIRED_RECEIPT_FIELDS:
        assert hasattr(receipt, field), f"missing receipt field {field}"
    assert not hasattr(receipt, "resolved_config"), "receipt fields must be flat"
    assert receipt.library_version == sb.__version__
    assert receipt.variant == "dsb"
    assert receipt.storage == "dense"
    assert receipt.device == "cpu"
    assert receipt.dtype == "float64"
    assert receipt.compute_dtype == "float64"
    assert receipt.padding_width == 0
    assert receipt.tf32 is False
    assert receipt.sparse_layout == "csr"
    assert receipt.input_conversion == "none"
    assert isinstance(receipt.operator, str) and receipt.operator
    assert receipt.batch_size == 1
    assert receipt.seed == 9
    assert receipt.steps_requested == 6
    assert receipt.steps_run == solution.steps_run
    assert np.isfinite(receipt.dt) and receipt.dt > 0
    assert np.isfinite(receipt.init_range) and receipt.init_range > 0
    assert receipt.n_vars == problem.n_vars
    assert receipt.n_spins == problem.n_spins
    assert receipt.nnz == problem.nnz
    assert HEX64.match(receipt.j_hash)
    assert HEX64.match(receipt.h_hash)
    assert HEX64.match(receipt.receipt_hash)
    assert receipt.energy_convention == "-0.5*s^T*J*s - h^T*s"
    assert receipt.offset == pytest.approx(problem.offset)
    assert receipt.frontend == "ising"
    assert receipt.bit_encoding is None
    assert receipt.warnings == solution.warnings


def test_receipt_is_frozen():
    receipt = _solve(make_problem()).receipt
    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.seed = 123


def test_receipt_json_round_trip_preserves_fields_and_hash():
    receipt = _solve(make_problem(), n_steps=5, seed=1).receipt
    payload = receipt.to_json()
    assert isinstance(payload, str)
    parsed = json.loads(payload)
    assert parsed["receipt_hash"] == receipt.receipt_hash
    # Canonical JSON uses sorted top-level keys.
    assert list(parsed.keys()) == sorted(parsed.keys())
    # variant_params keys are sorted in canonical form.
    assert list(parsed["variant_params"].keys()) == sorted(
        parsed["variant_params"].keys()
    )

    rebuilt = sb.RunReceipt.from_json(payload)
    assert rebuilt.receipt_hash == receipt.receipt_hash
    assert rebuilt.to_json() == payload
    for field in REQUIRED_RECEIPT_FIELDS:
        assert getattr(rebuilt, field) == getattr(receipt, field), field


def test_receipt_hash_is_stable_for_identical_solves():
    problem = make_problem()
    first = _solve(problem, n_steps=5, seed=17)
    second = _solve(problem, n_steps=5, seed=17)
    assert first.receipt.receipt_hash == second.receipt.receipt_hash
    np.testing.assert_array_equal(
        np.asarray(first.values), np.asarray(second.values)
    )
    assert first.energy == second.energy


def test_receipt_records_request_matching_configuration():
    problem = make_problem()
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="tsb-lin",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=9,
            batch_size=2,
            seed=31,
            return_all=True,
        ),
    )
    receipt = solution.receipt
    assert receipt.variant == "tsb-lin"
    assert receipt.steps_requested == 9
    assert receipt.batch_size == 2
    assert receipt.seed == 31
    assert receipt.dtype == "float64"
    assert receipt.energy_convention == "-0.5*s^T*J*s - h^T*s"
