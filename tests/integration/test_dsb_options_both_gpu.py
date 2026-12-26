"""Integration tests for both-enabled dSB options on GPU."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver import options as opt
from sbsolver._trace import solve_with_trace

pytestmark = [pytest.mark.gpu, H.requires_torch]


def _problem(n=13, dtype=np.float32):
    J = H.make_random_symmetric(n, seed=5, scale=0.8).astype(dtype)
    h = np.linspace(-0.3, 0.3, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "int8"])
def test_dense_gpu_both_enabled_all_dtypes(dtype):
    H.require_cuda()
    problem = _problem()
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype=dtype,
            n_steps=6,
            seed=3,
            incremental=True,
            freeze_wall_spins=True,
        ),
    )
    assert solution.receipt.operator == "dense_gpu_dsb_inc_freeze"
    assert solution.receipt.incremental is True
    assert solution.receipt.freeze_wall_spins is True
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sparse_gpu_both_enabled_all_dtypes(dtype):
    H.require_cuda()
    problem = _problem(dtype=np.float32 if dtype == "float32" else np.float64)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="gpu",
            dtype=dtype,
            n_steps=6,
            seed=3,
            incremental=True,
            freeze_wall_spins=True,
        ),
    )
    assert solution.receipt.operator == "sparse_gpu_dsb_inc_freeze"
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_gpu_both_trace_equivalence(storage):
    H.require_cuda()
    problem = _problem(n=10)
    base = dict(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype="float32",
        n_steps=5,
        dt=0.1,
        init_range=0.5,
        seed=3,
    )
    off = solve_with_trace(problem, sb.SolverConfig(**base))
    both = solve_with_trace(
        problem,
        sb.SolverConfig(
            **base, incremental=True, freeze_wall_spins=True
        ),
    )
    np.testing.assert_allclose(both.x, off.x, rtol=0, atol=3e-4)
    np.testing.assert_allclose(both.y, off.y, rtol=0, atol=3e-4)
    np.testing.assert_array_equal(both.u, off.u)


def test_exclusion_error_both_gpu(monkeypatch):
    H.require_cuda()
    key = ("dense", "gpu", "float16", "incremental")
    monkeypatch.setitem(
        opt.UNSUPPORTED_OPTION_COMBINATIONS, key, "fp16 incremental drift"
    )
    with pytest.raises(sb.ConfigurationError):
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="gpu",
            dtype="float16",
            incremental=True,
            freeze_wall_spins=True,
        )
