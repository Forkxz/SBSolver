"""Contract tests for the flat ``RunReceipt`` schema and canonical JSON.

Validates ``the results contract`` (flat top-level fields, resolved
variant parameters, ``tf32``/``padding_width``/``input_conversion``/
``n_spins``/``bit_encoding``).
"""

from __future__ import annotations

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
        n_steps=4,
        seed=2,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def test_receipt_flat_ising_fields():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    assert receipt.variant_params is not None
    assert receipt.tf32 is False
    assert receipt.padding_width == 0
    assert receipt.input_conversion == "none"
    assert receipt.n_vars == problem.n_vars == 6
    assert receipt.n_spins == problem.n_spins == 6
    assert receipt.bit_encoding is None
    assert receipt.frontend == "ising"
    assert receipt.storage == "dense"
    assert receipt.device == "cpu"
    assert receipt.operator
    assert receipt.energy_convention == "-0.5*s^T*J*s - h^T*s"
    assert HEX64.match(receipt.j_hash)
    assert HEX64.match(receipt.h_hash)
    assert HEX64.match(receipt.receipt_hash)


def test_receipt_records_explicit_c0():
    problem = sb.Problem.from_ising(H.make_path(6))
    receipt = _solve(problem, c0=2.5).receipt
    assert receipt.c0 == 2.5
    assert json.loads(receipt.to_json())["c0"] == 2.5
    assert receipt.from_json(receipt.to_json()).c0 == 2.5


def test_receipt_qubo_frontend_and_offset():
    problem = sb.Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])
    receipt = _solve(problem).receipt
    assert receipt.frontend == "qubo"
    assert receipt.offset == pytest.approx(0.5)
    assert receipt.bit_encoding is None
    assert receipt.n_vars == receipt.n_spins == 2


def test_receipt_integer_polynomial_bit_encoding_and_n_spins():
    problem = sb.Problem.from_polynomial(
        {(0,): 1.0, (0, 0): 0.5},
        n_vars=1,
        domain="integer",
        bit_widths={0: 3},
    )
    receipt = _solve(problem, n_steps=2).receipt
    assert receipt.frontend == "polynomial"
    assert receipt.bit_encoding == "unsigned_le"
    assert receipt.n_vars == 1
    assert receipt.n_spins == 3
    assert receipt.n_spins == problem.n_spins == problem.J.shape[0]


def test_receipt_resolved_variant_params_record_user_values():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(
        problem,
        variant="gbsb",
        variant_params={"A": 0.0, "delta": 0.5},
        init_range=0.5,
        dt=0.1,
    ).receipt
    assert receipt.variant_params["A"] == pytest.approx(0.0)
    assert receipt.variant_params["delta"] == pytest.approx(0.5)
    assert set(receipt.variant_params).issubset({"delta", "A"})


def test_receipt_input_conversion_values_are_documented():
    sparse_problem = sb.Problem.from_ising(H.small_sparse_ising(8, seed=1))
    reconstructed = _solve(sparse_problem, storage="dense", n_steps=1).receipt
    assert reconstructed.input_conversion == "sparse_to_dense"

    dense_problem = sb.Problem.from_ising(H.make_ring(8))
    converted = _solve(dense_problem, storage="sparse", n_steps=1).receipt
    assert converted.input_conversion == "dense_to_sparse"

    matching = _solve(dense_problem, storage="dense", n_steps=1).receipt
    assert matching.input_conversion == "none"


def test_receipt_json_has_flat_sorted_schema_and_round_trips():
    problem = sb.Problem.from_qubo([[0.0, 1.0], [1.0, 0.0]])
    receipt = _solve(problem, batch_size=2, return_all=True).receipt
    payload = receipt.to_json()
    parsed = json.loads(payload)
    assert list(parsed.keys()) == sorted(parsed.keys())
    assert "resolved_config" not in parsed
    for field in (
        "variant_params",
        "tf32",
        "padding_width",
        "input_conversion",
        "n_spins",
        "bit_encoding",
        "receipt_hash",
    ):
        assert field in parsed

    rebuilt = sb.RunReceipt.from_json(payload)
    assert rebuilt.receipt_hash == receipt.receipt_hash
    assert rebuilt.variant_params == receipt.variant_params
    assert rebuilt.tf32 == receipt.tf32
    assert rebuilt.padding_width == receipt.padding_width
    assert rebuilt.input_conversion == receipt.input_conversion
    assert rebuilt.n_spins == receipt.n_spins
    assert rebuilt.bit_encoding == receipt.bit_encoding
    assert rebuilt.warnings == receipt.warnings
    assert rebuilt.to_json() == payload


def test_receipt_hash_is_stable_across_repeat_solves_and_round_trip():
    problem = sb.Problem.from_ising(H.make_path(7))
    first = _solve(problem, n_steps=6, seed=8, return_all=True, batch_size=3)
    second = _solve(problem, n_steps=6, seed=8, return_all=True, batch_size=3)
    assert first.receipt.receipt_hash == second.receipt.receipt_hash
    payload = first.receipt.to_json()
    rebuilt = sb.RunReceipt.from_json(payload)
    assert rebuilt.receipt_hash == first.receipt.receipt_hash
    assert rebuilt.to_json() == payload


def test_receipt_warnings_match_solution_warnings():
    problem = sb.Problem.from_ising(H.make_ring(6))
    solution = _solve(problem)
    assert solution.receipt.warnings == solution.warnings


@pytest.mark.gpu
@H.requires_torch
def test_receipt_records_tf32_on_gpu_float32():
    H.require_cuda()
    problem = sb.Problem.from_ising(H.make_ring(8).astype(np.float32))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype="float32",
            tf32=True,
            n_steps=2,
            seed=1,
        ),
    )
    receipt = solution.receipt
    assert receipt.device == "gpu"
    assert receipt.dtype == "float32"
    assert receipt.compute_dtype == "float32"
    assert receipt.tf32 is True
    assert receipt.padding_width == 0
    assert receipt.operator == "dense_gpu_addmm"



def test_receipt_variant_params_are_immutable():
    receipt = _solve(sb.Problem.from_ising(H.make_ring(6))).receipt
    with pytest.raises(TypeError):
        receipt.variant_params["delta"] = 999.0
