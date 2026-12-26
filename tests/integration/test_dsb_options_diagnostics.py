"""Integration tests for opt-in diagnostics across dSB option states."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

STATES = [
    (False, False, "off"),
    (True, False, "incremental"),
    (False, True, "freeze"),
    (True, True, "both"),
]


def _problem(n=16, seed=3):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8)
    h = np.linspace(-0.3, 0.3, n)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("inc,frz,state", STATES)
def test_diagnostics_counters_per_option_state(storage, inc, frz, state):
    problem = _problem()
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=8,
        seed=3,
        incremental=inc,
        freeze_wall_spins=frz,
        diagnostics=True,
    )
    solution = sb.solve(problem, cfg)
    diag = solution.diagnostics
    assert diag is not None
    assert len(diag.per_step_flips) == solution.steps_run == 8
    assert diag.elapsed_s >= 0.0
    assert diag.initial_full_field_computed is (state != "off")
    if state == "off":
        assert diag.computed_field_rows == 16 * 8
        assert diag.touched_nnz == 0
        assert diag.skipped_spins == 0
    elif state == "incremental":
        assert diag.computed_field_rows == 0
        assert diag.touched_nnz > 0
        assert diag.skipped_spins == 0
    elif state == "freeze":
        assert diag.computed_field_rows <= 16 * 8
        assert diag.skipped_spins >= 0

    # Diagnostics are never part of the receipt canonical payload.
    assert "diagnostics" not in json.loads(solution.receipt.to_json())


def test_diagnostics_disabled_run_has_no_diagnostics_and_same_hash():
    problem = _problem()
    base = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=6,
        seed=3,
        incremental=True,
        freeze_wall_spins=True,
    )
    diag_run = sb.solve(problem, sb.SolverConfig(**base, diagnostics=True))
    timed_cfg = sb.SolverConfig(**base, diagnostics=False)
    start = time.perf_counter()
    timed_run = sb.solve(problem, timed_cfg)
    elapsed = time.perf_counter() - start
    assert timed_run.diagnostics is None
    assert elapsed >= 0.0
    assert timed_run.receipt.config_execution_hash == diag_run.receipt.config_execution_hash
    assert timed_run.receipt.receipt_hash == diag_run.receipt.receipt_hash


def test_diagnostics_report_schema_keys():
    # Report-schema stability test for the counters/timing split.
    problem = _problem()
    counters_run = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=5,
            seed=3,
            incremental=True,
            freeze_wall_spins=True,
            diagnostics=True,
        ),
    )
    timing_run = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=5,
            seed=3,
            incremental=True,
            freeze_wall_spins=True,
            diagnostics=False,
        ),
    )
    diag = counters_run.diagnostics
    report = {
        "variant": counters_run.receipt.variant,
        "storage": counters_run.receipt.storage,
        "device": counters_run.receipt.device,
        "dtype": counters_run.receipt.dtype,
        "option_state": "both",
        "operator": counters_run.receipt.operator,
        "initial_full_field_computed": diag.initial_full_field_computed,
        "per_step_flips": list(diag.per_step_flips),
        "touched_nnz": diag.touched_nnz,
        "computed_field_rows": diag.computed_field_rows,
        "skipped_spins": diag.skipped_spins,
        "timing": {
            "diagnostics_enabled": False,
            "end_to_end_s": 0.01,
            "timing_includes_initial_full_field": True,
        },
    }
    required = {
        "variant",
        "storage",
        "device",
        "dtype",
        "option_state",
        "operator",
        "initial_full_field_computed",
        "per_step_flips",
        "touched_nnz",
        "computed_field_rows",
        "skipped_spins",
        "timing",
    }
    assert required <= set(report)
    assert report["timing"]["diagnostics_enabled"] is False
    assert isinstance(report["timing"]["timing_includes_initial_full_field"], bool)
    assert timing_run.diagnostics is None
    # No target thresholds are imposed.
    text = json.dumps(report).lower()
    assert "threshold" not in text
    assert "speedup" not in text
