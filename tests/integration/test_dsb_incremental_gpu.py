"""Integration tests for incremental-only dSB on dense and sparse GPU."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver import options as opt
from sbsolver._trace import solve_with_trace

pytestmark = [pytest.mark.gpu, H.requires_torch]


def _problem(n=13, dtype=np.float32):
    J = H.make_random_symmetric(n, seed=4, scale=0.8).astype(dtype)
    h = np.linspace(-0.3, 0.3, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


DENSE_DTYPES = ["float32", "float64", "float16", "int8"]
SPARSE_DTYPES = ["float32", "float64"]


@pytest.mark.parametrize("dtype", DENSE_DTYPES)
def test_dense_gpu_incremental_only_all_dtypes(dtype):
    H.require_cuda()
    problem = _problem(n=13, dtype=np.float32)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="gpu",
        dtype=dtype,
        n_steps=6,
        seed=3,
        incremental=True,
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.operator == "dense_gpu_dsb_inc"
    assert solution.receipt.incremental is True
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


@pytest.mark.parametrize("dtype", SPARSE_DTYPES)
def test_sparse_gpu_incremental_only_all_dtypes(dtype):
    H.require_cuda()
    problem = _problem(n=13, dtype=np.float32 if dtype == "float32" else np.float64)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="gpu",
        dtype=dtype,
        n_steps=6,
        seed=3,
        incremental=True,
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.operator == "sparse_gpu_dsb_inc"
    assert solution.receipt.incremental is True
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gpu_incremental_trace_matches_full_short(storage, dtype):
    H.require_cuda()
    problem = _problem(n=10, dtype=np.float32 if dtype == "float32" else np.float64)
    base = dict(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype=dtype,
        tf32=False,
        n_steps=5,
        dt=0.1,
        init_range=0.5,
        seed=3,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    inc = solve_with_trace(
        problem, sb.SolverConfig(**base, incremental=True)
    )
    tol = 2e-4 if dtype == "float32" else 1e-6
    np.testing.assert_allclose(inc.x, full.x, rtol=0, atol=tol)
    np.testing.assert_allclose(inc.y, full.y, rtol=0, atol=tol)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_gpu_incremental_batch(storage):
    H.require_cuda()
    problem = _problem(n=13, dtype=np.float32)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype="float32",
        n_steps=4,
        batch_size=2,
        return_all=True,
        seed=4,
        incremental=True,
    )
    solution = sb.solve(problem, cfg)
    assert solution.steps_run == 4
    assert np.isfinite(solution.energy)


def test_exclusion_error_on_gpu_combination(monkeypatch):
    H.require_cuda()
    key = ("dense", "gpu", "float16", "incremental")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "fp16 accumulator loss"
    )
    with pytest.raises(sb.ConfigurationError) as excinfo:
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype="float16",
            incremental=True,
        )
    assert "fp16 accumulator loss" in excinfo.value.message
    assert "(variant='dsb', storage='dense', device='gpu', dtype='float16'" in excinfo.value.message
    # No silent fallback: construct with option disabled remains possible.
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="gpu", dtype="float16"
    )
    assert cfg.incremental is False
