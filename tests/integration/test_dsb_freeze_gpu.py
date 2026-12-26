"""Integration tests for freeze-only dSB on dense and sparse GPU."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver import options as opt
from sbsolver._trace import solve_with_trace

pytestmark = [pytest.mark.gpu, H.requires_torch]


def _wall_problem():
    J = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float32)
    h = np.array([5.0, 0.0], dtype=np.float32)
    return sb.Problem.from_ising(J, h), np.array([1.0, 0.2])


DENSE_DTYPES = ["float32", "float64", "float16", "int8"]
SPARSE_DTYPES = ["float32", "float64"]


@pytest.mark.parametrize("dtype", DENSE_DTYPES)
def test_dense_gpu_freeze_only_all_dtypes(dtype):
    H.require_cuda()
    problem, x0 = _wall_problem()
    trace = solve_with_trace(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype=dtype,
            n_steps=8,
            dt=0.1,
            c0=0.5,
            x0=x0,
            seed=1,
            init_range=0.1,
            freeze_wall_spins=True,
            diagnostics=True,
        ),
    )
    assert trace.solution.receipt.operator == "dense_gpu_freeze_only"
    assert trace.skip[0, 0, 0] == 0
    # A flag observed after the final step cannot skip any work. The stronger
    # field lets this fixture clamp and skip on earlier steps in both low modes.
    expected_skipped = np.count_nonzero(trace.skip[:-1])
    assert expected_skipped > 0
    assert trace.solution.diagnostics.skipped_spins == expected_skipped


@pytest.mark.parametrize("dtype", SPARSE_DTYPES)
def test_sparse_gpu_freeze_only_all_dtypes(dtype):
    H.require_cuda()
    problem, x0 = _wall_problem()
    problem = sb.Problem.from_ising(
        problem.J.astype(np.float32 if dtype == "float32" else np.float64),
        problem.h.astype(np.float32 if dtype == "float32" else np.float64),
    )
    trace = solve_with_trace(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="gpu",
            dtype=dtype,
            n_steps=4,
            dt=0.1,
            x0=x0,
            seed=1,
            init_range=0.1,
            freeze_wall_spins=True,
            diagnostics=True,
        ),
    )
    assert trace.solution.receipt.operator == "sparse_gpu_freeze_only"
    assert trace.skip[0, 0, 0] == 0
    assert trace.skip.max() == 1
    assert trace.solution.diagnostics.skipped_spins > 0


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_gpu_freeze_only_trace_matches_full(storage):
    H.require_cuda()
    problem, x0 = _wall_problem()
    base = dict(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype="float32",
        tf32=False,
        n_steps=6,
        dt=0.1,
        x0=x0,
        seed=1,
        init_range=0.1,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    freeze = solve_with_trace(
        problem, sb.SolverConfig(**base, freeze_wall_spins=True)
    )
    np.testing.assert_allclose(freeze.x, full.x, rtol=0, atol=2e-4)
    np.testing.assert_allclose(freeze.y, full.y, rtol=0, atol=2e-4)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_gpu_freeze_only_batch(storage):
    H.require_cuda()
    problem, x0 = _wall_problem()
    x0b = np.stack([x0, x0], axis=1)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="gpu",
            dtype="float32",
            n_steps=5,
            batch_size=2,
            return_all=True,
            x0=x0b,
            seed=1,
            init_range=0.1,
            freeze_wall_spins=True,
        ),
    )
    assert solution.steps_run == 5
    assert np.isfinite(solution.energy)


def test_exclusion_error_gpu_freeze(monkeypatch):
    H.require_cuda()
    key = ("dense", "gpu", "float16", "freeze_wall_spins")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "fp16 frozen field drift"
    )
    with pytest.raises(sb.ConfigurationError) as excinfo:
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype="float16",
            freeze_wall_spins=True,
        )
    assert "fp16 frozen field drift" in excinfo.value.message
    assert "freeze_wall_spins=True" in excinfo.value.message
