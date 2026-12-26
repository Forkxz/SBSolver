"""Integration tests for incremental-only dSB on dense and sparse CPU."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


def _problem(n=16, seed=5, dtype=np.float64, sparse=False):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.4, 0.4, n).astype(dtype)
    if sparse:
        mask = np.random.default_rng(seed + 100).random((n, n)) < min(0.2, 8.0 / n)
        mask = mask | mask.T
        J = np.where(mask, J, 0.0)
        np.fill_diagonal(J, 0.0)
        return sb.Problem.from_ising(sp.csr_array(J), h)
    return sb.Problem.from_ising(J, h)


def _cfg(storage="dense", dtype="float64", **kwargs):
    params = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=10,
        dt=0.1,
        init_range=0.5,
        seed=5,
        incremental=True,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_incremental_only_cpu_paths(storage, dtype, batch_size):
    problem = _problem(dtype=np.float32 if dtype == "float32" else np.float64, sparse=storage == "sparse")
    cfg = _cfg(storage=storage, dtype=dtype, batch_size=batch_size, return_all=True)
    solution = sb.solve(problem, cfg)
    receipt = solution.receipt
    assert receipt.incremental is True
    assert receipt.freeze_wall_spins is False
    if storage == "dense":
        expected = "dense_cpu_dsb_inc" if batch_size == 1 else "dense_cpu_dsb_inc_batch"
    else:
        expected = "sparse_cpu_dsb_inc"
    assert receipt.operator == expected
    assert solution.status in {"max_steps", "converged"}
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


@pytest.mark.parametrize("n", [8, 256, 300])
def test_incremental_dense_cpu_any_n_selects_extended_dsb_inc(n):
    problem = _problem(n=n, seed=7)
    solution = sb.solve(problem, _cfg(storage="dense", n_steps=2))
    assert solution.receipt.operator == "dense_cpu_dsb_inc"
    assert solution.receipt.incremental is True


@pytest.mark.parametrize("layout", ["csr", "rcm"])
def test_sparse_cpu_layouts_support_incremental(layout):
    problem = _problem(n=24, seed=6, sparse=True)
    cfg = _cfg(storage="sparse", sparse_layout=layout, n_steps=6)
    solution = sb.solve(problem, cfg)
    assert solution.receipt.operator == "sparse_cpu_dsb_inc"
    assert solution.receipt.sparse_layout == layout
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_incremental_matches_full_baseline_short_trajectory(storage):
    problem = _problem(n=20, seed=8, sparse=storage == "sparse")
    base = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=6,
        dt=0.1,
        init_range=0.5,
        seed=8,
    )
    full = solve_with_trace(problem, sb.SolverConfig(**base))
    inc = solve_with_trace(
        problem, sb.SolverConfig(**base, incremental=True)
    )
    np.testing.assert_allclose(inc.x, full.x, rtol=0, atol=1e-9)
    np.testing.assert_allclose(inc.y, full.y, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(inc.u, full.u)


def test_incremental_symmetric_integer_bitwise_identical():
    rng = np.random.default_rng(12)
    n = 12
    A = rng.integers(-2, 3, size=(n, n)).astype(np.float64)
    J = A + A.T
    np.fill_diagonal(J, 0.0)
    h = rng.integers(-2, 3, size=n).astype(np.float64)
    problem = sb.Problem.from_ising(J, h)
    for dtype in ("float32", "float64"):
        base = dict(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype=dtype,
            n_steps=12,
            seed=2,
        )
        off = sb.solve(problem, sb.SolverConfig(**base))
        inc = sb.solve(
            problem, sb.SolverConfig(**base, incremental=True)
        )
        assert np.array_equal(off.values, inc.values)
        assert off.energy == inc.energy


def test_incremental_cpu_works_with_all_existing_dsb_settings():
    problem = _problem(n=12, seed=9)
    cfg = _cfg(
        batch_size=2,
        return_all=True,
        tf32=False,
        variant_params={"delta": 0.9},
        early_stop=sb.EarlyStopConfig(
            sampling_period=2, convergence_threshold=1e-3, min_steps=2, patience=2
        ),
        timeout_s=10.0,
        seed=11,
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.incremental is True
    assert solution.receipt.variant_params["delta"] == pytest.approx(0.9)
    assert solution.batch_energies is not None
    assert solution.steps_run > 0
