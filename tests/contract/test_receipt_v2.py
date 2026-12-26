"""Contract tests for RunReceipt schema v2 and option/digest hashing."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

import _sbhelpers as H
import sbsolver as sb

HEX64 = re.compile(r"^[0-9a-f]{64}$")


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


def test_receipt_schema_v2_fields_always_present():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    payload = json.loads(receipt.to_json())
    assert receipt.receipt_schema_version == 2
    assert payload["receipt_schema_version"] == 2
    assert payload["incremental"] is False
    assert payload["freeze_wall_spins"] is False
    assert payload["operator"] == receipt.operator
    assert HEX64.match(receipt.config_execution_hash)
    assert HEX64.match(receipt.receipt_hash)
    assert payload["config_execution_hash"] == receipt.config_execution_hash


def test_receipt_v2_round_trip_preserves_options_and_hashes():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem, incremental=True, freeze_wall_spins=False).receipt
    text = receipt.to_json()
    parsed = sb.RunReceipt.from_json(text)
    assert parsed.receipt_schema_version == 2
    assert parsed.incremental is True
    assert parsed.freeze_wall_spins is False
    assert parsed.receipt_hash == receipt.receipt_hash
    assert parsed.config_execution_hash == receipt.config_execution_hash
    assert parsed.to_json() == text


def test_option_flags_participate_in_both_hashes():
    problem = sb.Problem.from_ising(H.make_ring(6))
    off = _solve(problem).receipt
    inc = _solve(problem, incremental=True).receipt
    frz = _solve(problem, freeze_wall_spins=True).receipt
    both = _solve(problem, incremental=True, freeze_wall_spins=True).receipt
    config_hashes = {
        off.config_execution_hash,
        inc.config_execution_hash,
        frz.config_execution_hash,
        both.config_execution_hash,
    }
    assert len(config_hashes) == 4
    receipt_hashes = {
        off.receipt_hash,
        inc.receipt_hash,
        frz.receipt_hash,
        both.receipt_hash,
    }
    assert len(receipt_hashes) == 4


def test_operator_changes_config_execution_hash():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    changed = dataclasses.replace(receipt, operator="some_other_operator")
    assert changed.config_execution_hash != receipt.config_execution_hash
    assert changed.receipt_hash != receipt.receipt_hash


def test_config_execution_hash_excludes_result_fields():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    changed = dataclasses.replace(
        receipt,
        energy=receipt.energy + 1.0,
        energy_original=receipt.energy_original + 1.0,
        steps_run=receipt.steps_run + 1,
        warnings=("changed",),
    )
    assert changed.config_execution_hash == receipt.config_execution_hash
    assert changed.receipt_hash != receipt.receipt_hash


def test_receipt_hash_includes_config_execution_hash():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    changed = dataclasses.replace(
        receipt, incremental=not receipt.incremental
    )
    assert changed.config_execution_hash != receipt.config_execution_hash
    assert changed.receipt_hash != receipt.receipt_hash


def test_from_json_rejects_schema_v1():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    payload = json.loads(receipt.to_json())
    payload["receipt_schema_version"] = 1
    with pytest.raises(sb.ProblemValidationError) as excinfo:
        sb.RunReceipt.from_json(json.dumps(payload))
    assert "schema" in (excinfo.value.message + excinfo.value.remedy).lower()
    assert "rebuild" in excinfo.value.remedy.lower()


def test_from_json_rejects_missing_v2_fields_and_unknown_fields():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    payload = json.loads(receipt.to_json())

    for field in ("receipt_schema_version", "incremental", "freeze_wall_spins", "config_execution_hash"):
        trimmed = dict(payload)
        trimmed.pop(field)
        with pytest.raises(sb.ProblemValidationError) as excinfo:
            sb.RunReceipt.from_json(json.dumps(trimmed))
        assert "rebuild" in excinfo.value.remedy.lower()

    extra = dict(payload)
    extra["diagnostics"] = {"skipped": 1}
    with pytest.raises(sb.ProblemValidationError) as excinfo:
        sb.RunReceipt.from_json(json.dumps(extra))
    assert "unknown" in excinfo.value.message.lower()
    assert "rebuild" in excinfo.value.remedy.lower()


def test_from_json_rejects_tampered_hashes():
    problem = sb.Problem.from_ising(H.make_ring(6))
    receipt = _solve(problem).receipt
    payload = json.loads(receipt.to_json())

    bad_config = dict(payload)
    bad_config["config_execution_hash"] = "0" * 64
    with pytest.raises(sb.ProblemValidationError):
        sb.RunReceipt.from_json(json.dumps(bad_config))

    bad_receipt = dict(payload)
    bad_receipt["energy"] = float(payload["energy"]) + 1.0
    with pytest.raises(sb.ProblemValidationError):
        sb.RunReceipt.from_json(json.dumps(bad_receipt))


def test_config_execution_hash_stable_across_diagnostics_switch():
    problem = sb.Problem.from_ising(H.make_ring(6))
    plain = _solve(problem, diagnostics=False).receipt
    diag = _solve(problem, diagnostics=True).receipt
    assert "diagnostics" not in json.loads(diag.to_json())
    assert diag.config_execution_hash == plain.config_execution_hash
    assert diag.receipt_hash == plain.receipt_hash


def test_degenerate_solve_carries_options_and_schema_v2():
    problem = sb.Problem.from_ising([[0.0, 0.0], [0.0, 0.0]], h=[1.0, -1.0])
    receipt = _solve(
        problem, incremental=True, freeze_wall_spins=True
    ).receipt
    assert receipt.receipt_schema_version == 2
    assert receipt.incremental is True
    assert receipt.freeze_wall_spins is True
    assert receipt.operator == "dense_cpu_dsb_inc_freeze"
    assert receipt.steps_run == 0
    assert sb.RunReceipt.from_json(receipt.to_json()).receipt_hash == receipt.receipt_hash
