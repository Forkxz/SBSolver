"""Integration tests for Tier-C ``asb`` on GPU.

Validates ``the variant contract`` (ASB ``M``-substep adiabatic loop with
``K = 1``, ``dt = 0.25``, ``M = 4``, no inelastic wall) and
``the backend contract``/``the verification contract`` (native GPU operators,
per-dtype tolerances against the CPU reference interpreter).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

TIER_C_TOLERANCE = {
    "float64": 1e-6,
    "float32": 1e-3,
    "float16": 1e-2,
    "int8": 5e-2,
}

N = 13
SEED = 21
N_STEPS = 4
DT = 0.25
INIT_RANGE = 0.5


def _arrays(dtype=np.float64):
    J = 0.5 * H.make_random_symmetric(N, seed=17, scale=1.0)
    h = np.linspace(-0.4, 0.4, N)
    return J.astype(dtype), h.astype(dtype)


def _problem(storage, dtype=np.float64):
    J, h = _arrays(dtype)
    if storage == "dense":
        return sb.Problem.from_ising(J, h)
    return sb.Problem.from_ising(H.to_csr(J), h)


def _cpu_reference(storage="dense", dtype="float64", batch_size=1):
    cfg = sb.SolverConfig(
        variant="asb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=N_STEPS,
        dt=DT,
        init_range=INIT_RANGE,
        seed=SEED,
        batch_size=batch_size,
    )
    return sb.solve(_problem(storage, np.float32 if dtype == "float32" else np.float64), cfg)


def _gpu_solve(storage, dtype, batch_size=1, n_steps=N_STEPS, dt=DT,
               return_all=False):
    cfg = sb.SolverConfig(
        variant="asb",
        storage=storage,
        device="gpu",
        dtype=dtype,
        tf32=False,
        n_steps=n_steps,
        dt=dt,
        init_range=INIT_RANGE,
        seed=SEED,
        batch_size=batch_size,
        return_all=return_all,
    )
    return sb.solve(_problem(storage), cfg)


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "int8"])
def test_asb_dense_gpu_all_dtypes_match_reference_quality(dtype):
    H.require_cuda()
    reference = _cpu_reference("dense", "float64")
    solution = _gpu_solve("dense", dtype)

    assert solution.values.shape == (N,)
    assert set(np.unique(solution.values)).issubset({-1, 1})
    assert np.isfinite(solution.energy)
    assert solution.energy <= reference.energy + TIER_C_TOLERANCE[dtype]

    receipt = solution.receipt
    assert receipt.device == "gpu"
    assert receipt.storage == "dense"
    assert receipt.dtype == dtype
    assert receipt.operator == (
        "dense_gpu_tensorcore" if dtype in ("float16", "int8") else "dense_gpu_addmm"
    )
    assert receipt.padding_width == {
        "float16": 3,
        "int8": 11,
    }.get(dtype, 0)


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_asb_sparse_gpu_all_dtypes_match_reference_quality(dtype):
    H.require_cuda()
    reference = _cpu_reference("sparse", "float64")
    solution = _gpu_solve("sparse", dtype)

    assert solution.values.shape == (N,)
    assert np.isfinite(solution.energy)
    assert solution.energy <= reference.energy + TIER_C_TOLERANCE[dtype]
    # ASB has no wall and is never routed through the fused skeleton kernel.
    assert solution.receipt.operator == "sparse_gpu_csr"
    assert solution.receipt.device == "gpu"
    assert solution.receipt.storage == "sparse"


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_asb_gpu_batch_best_of_batch(storage, dtype):
    H.require_cuda()
    reference = _cpu_reference(storage, "float64", batch_size=3)
    solution = _gpu_solve(storage, dtype, batch_size=3, return_all=True)

    assert solution.values.shape == (3, N)
    assert solution.batch_energies.shape == (3,)
    assert 0 <= solution.best_index < 3
    assert solution.batch_energies[solution.best_index] == pytest.approx(
        float(np.min(solution.batch_energies)), abs=1e-6
    )
    assert solution.energy <= reference.energy + TIER_C_TOLERANCE[dtype]
    assert solution.receipt.batch_size == 3


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_asb_gpu_default_dt_is_025(storage):
    H.require_cuda()
    problem = _problem(storage)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="asb",
            storage=storage,
            device="gpu",
            dtype="float32",
            n_steps=2,
            seed=SEED,
        ),
    )
    assert solution.receipt.dt == pytest.approx(0.25)
    assert solution.receipt.init_range == pytest.approx(0.01)


@pytest.mark.gpu
@H.requires_torch
def test_asb_dense_gpu_float16_overflow_raises_non_finite():
    H.require_cuda()
    J = 1e9 * H.make_ring(6)
    problem = sb.Problem.from_ising(J)
    cfg = sb.SolverConfig(
        variant="asb",
        storage="dense",
        device="gpu",
        dtype="float16",
        n_steps=1,
        dt=0.25,
        init_range=0.5,
        seed=1,
    )
    with pytest.raises(sb.NonFiniteError):
        sb.solve(problem, cfg)


@pytest.mark.gpu
@H.requires_torch
def test_asb_gpu_is_deterministic():
    H.require_cuda()
    first = _gpu_solve("dense", "float32")
    second = _gpu_solve("dense", "float32")
    np.testing.assert_array_equal(
        np.asarray(first.values), np.asarray(second.values)
    )
    assert first.energy == pytest.approx(second.energy, abs=1e-9)
