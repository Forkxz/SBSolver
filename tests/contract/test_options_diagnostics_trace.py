"""Contract tests for SolveDiagnostics and the test-only trace API."""

from __future__ import annotations

import json

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import TraceResult, solve_with_trace
from sbsolver.results import SolveDiagnostics


def _problem(n=16, seed=3):
    J = H.make_random_symmetric(n, seed=seed, scale=1.0)
    h = np.linspace(-0.3, 0.3, n)
    return sb.Problem.from_ising(J, h)


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=12,
        seed=3,
        diagnostics=True,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_diagnostics_absent_when_disabled():
    solution = sb.solve(_problem(), _cfg(diagnostics=False))
    assert solution.diagnostics is None
    assert "diagnostics" not in json.loads(solution.receipt.to_json())


@pytest.mark.parametrize(
    ("inc", "frz"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_diagnostics_shape_and_receipt_exclusion(inc, frz):
    solution = sb.solve(
        _problem(), _cfg(incremental=inc, freeze_wall_spins=frz)
    )
    diag = solution.diagnostics
    assert isinstance(diag, SolveDiagnostics)
    assert len(diag.per_step_flips) == solution.steps_run
    assert all(isinstance(v, int) and v >= 0 for v in diag.per_step_flips)
    assert isinstance(diag.touched_nnz, int)
    assert isinstance(diag.computed_field_rows, int)
    assert isinstance(diag.skipped_spins, int)
    assert isinstance(diag.initial_full_field_computed, bool)
    assert isinstance(diag.elapsed_s, float) and diag.elapsed_s >= 0.0
    assert "diagnostics" not in json.loads(solution.receipt.to_json())


def test_counter_semantics_both_off():
    problem = _problem(n=12)
    solution = sb.solve(problem, _cfg(n_steps=9))
    diag = solution.diagnostics
    assert diag.computed_field_rows == 12 * 9
    assert diag.touched_nnz == 0
    assert diag.skipped_spins == 0
    assert diag.initial_full_field_computed is False


def test_counter_semantics_incremental():
    problem = _problem(n=12)
    solution = sb.solve(problem, _cfg(n_steps=9, incremental=True))
    diag = solution.diagnostics
    assert diag.computed_field_rows == 0
    assert diag.touched_nnz > 0
    assert diag.skipped_spins == 0
    assert diag.initial_full_field_computed is True


def test_counter_semantics_freeze_and_both():
    # Wall-pinned spin fixture so skipping actually occurs.
    J = np.array([[0.0, -1.0], [-1.0, 0.0]])
    h = np.array([5.0, 0.0])
    problem = sb.Problem.from_ising(J, h)
    x0 = np.array([1.0, 0.2])
    for inc in (False, True):
        solution = sb.solve(
            problem,
            _cfg(
                n_steps=4,
                dt=0.1,
                x0=x0,
                init_range=0.1,
                seed=1,
                incremental=inc,
                freeze_wall_spins=True,
            ),
        )
        diag = solution.diagnostics
        assert diag.initial_full_field_computed is True
        if inc:
            assert diag.computed_field_rows == 0
        else:
            assert diag.computed_field_rows < 2 * 4
        assert diag.skipped_spins > 0


def test_diagnostics_excluded_from_receipt_hash():
    problem = _problem(n=10)
    plain = sb.solve(problem, _cfg(n_steps=6, diagnostics=False))
    diag = sb.solve(problem, _cfg(n_steps=6, diagnostics=True))
    assert diag.receipt.config_execution_hash == plain.receipt.config_execution_hash
    assert diag.receipt.receipt_hash == plain.receipt.receipt_hash


def test_trace_api_not_publicly_exported():
    assert not hasattr(sb, "solve_with_trace")
    assert "solve_with_trace" not in sb.__all__
    assert "_trace" not in sb.__all__


def test_trace_shapes_dtypes_and_metadata():
    problem = _problem(n=10)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=6,
        batch_size=2,
        seed=5,
    )
    trace = solve_with_trace(problem, cfg)
    assert isinstance(trace, TraceResult)
    assert trace.step_indices.dtype == np.int64
    assert trace.spin_indices.dtype == np.int64
    np.testing.assert_array_equal(trace.step_indices, np.arange(6))
    np.testing.assert_array_equal(trace.spin_indices, np.arange(10))
    assert trace.x.shape == (6, 10, 2)
    assert trace.y.shape == (6, 10, 2)
    assert trace.u.shape == (6, 10, 2)
    assert trace.h.shape == (6, 10, 2)
    assert trace.skip.shape == (6, 10, 2)
    for arr in (trace.x, trace.y, trace.u, trace.h):
        assert arr.dtype == np.float64
    assert trace.skip.dtype == np.uint8
    assert trace.solution.receipt.operator == "dense_cpu_blas"


def test_trace_step_window_and_spin_subset_order():
    problem = _problem(n=10)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=6,
        seed=5,
    )
    subset = np.array([7, 1, 4], dtype=np.int64)
    trace = solve_with_trace(
        problem, cfg, step_window=(2, 5), spin_indices=subset
    )
    np.testing.assert_array_equal(trace.step_indices, np.array([2, 3, 4]))
    np.testing.assert_array_equal(trace.spin_indices, subset)
    assert trace.x.shape == (3, 3, 1)
    full = solve_with_trace(problem, cfg)
    np.testing.assert_allclose(trace.x[:, :, 0], full.x[2:5][:, subset, 0])
    np.testing.assert_allclose(trace.h[:, :, 0], full.h[2:5][:, subset, 0])


def test_trace_window_validation_errors():
    problem = _problem(n=6)
    cfg = _cfg(n_steps=4)
    for bad in (
        (-1, 2),
        (3, 2),
        (0, 5),
        (0,),
        "bad",
        (0, 1.5),
    ):
        with pytest.raises(sb.ProblemValidationError):
            solve_with_trace(problem, cfg, step_window=bad)


def test_trace_spin_subset_validation_errors():
    problem = _problem(n=6)
    cfg = _cfg(n_steps=4)
    for bad in ([-1], [6], [1, 1], [0.5]):
        with pytest.raises(sb.ProblemValidationError):
            solve_with_trace(problem, cfg, spin_indices=bad)


def test_trace_full_spin_cap_requires_subset():
    n = 4097
    ones = np.ones(n - 1, dtype=np.float64)
    import scipy.sparse as sp

    csr = sp.csr_array(sp.diags([ones, ones], [1, -1], shape=(n, n), format="csr"))
    problem = sb.Problem.from_ising(csr)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=2,
        seed=1,
    )
    with pytest.raises(sb.ProblemValidationError) as excinfo:
        solve_with_trace(problem, cfg)
    assert "spin_indices" in excinfo.value.remedy
    trace = solve_with_trace(problem, cfg, spin_indices=[0, 2, 4])
    assert trace.x.shape == (2, 3, 1)


def test_trace_degenerate_problem_empty_steps():
    problem = sb.Problem.from_ising([[0.0, 0.0], [0.0, 0.0]], h=[1.0, -1.0])
    cfg = _cfg(n_steps=3, x0=[0.1, 0.2])
    trace = solve_with_trace(problem, cfg)
    assert trace.x.shape == (0, 2, 1)
    assert trace.step_indices.shape == (0,)
    assert trace.solution.receipt.steps_run == 0
