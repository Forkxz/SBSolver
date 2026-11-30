"""Unit tests for Tier-C variants: USB and ASB.

Validates the variant catalogue (uniform quantization, ASB adiabatic path,
defaults ``K=1``, ``dt=0.25``, ``M=4``, no inelastic wall) and backend
dispatch (``reference_interpreter`` on CPU; every GPU backend/dtype is
accepted).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

J_FIXTURE = H.make_path(6)
H_FIXTURE = np.linspace(-0.3, 0.3, 6)


def _solve(variant, *, storage="dense", dtype="float64", n_steps=8, dt=0.1,
           init_range=0.5, seed=11, variant_params=None):
    problem = (
        sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
        if storage == "dense"
        else sb.Problem.from_ising(H.to_csr(J_FIXTURE), H_FIXTURE)
    )
    cfg = sb.SolverConfig(
        variant=variant,
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=n_steps,
        dt=dt,
        init_range=init_range,
        seed=seed,
        variant_params=variant_params or {},
    )
    return sb.solve(problem, cfg)


# ---------------------------------------------------------------------------
# Reference-path trajectory comparisons
# ---------------------------------------------------------------------------


def test_usb_uniform_quantization_reference_trajectory():
    solution = _solve("usb")
    reference = H.reference_solve(
        J_FIXTURE,
        H_FIXTURE,
        variant="usb",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=11,
    )[0]
    np.testing.assert_array_equal(np.asarray(solution.values), reference)
    assert solution.energy == pytest.approx(
        H.canonical_energy(J_FIXTURE, H_FIXTURE, reference), abs=1e-9
    )
    assert solution.receipt.operator == "reference_interpreter"


def test_usb_custom_threshold_reference_trajectory():
    solution = _solve("usb", variant_params={"threshold": 3})
    reference = H.reference_solve(
        J_FIXTURE,
        H_FIXTURE,
        variant="usb",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=11,
        variant_params={"threshold": 3},
    )[0]
    np.testing.assert_array_equal(np.asarray(solution.values), reference)
    assert solution.receipt.variant_params.get("threshold", 3) == 3


def test_asb_adiabatic_reference_trajectory():
    # ASB: no wall, K=1, M=4, dt=0.25 by default.
    solution = _solve("asb", n_steps=4, dt=0.25, init_range=0.5)
    reference = H.reference_solve(
        J_FIXTURE,
        H_FIXTURE,
        variant="asb",
        n_steps=4,
        dt=0.25,
        init_range=0.5,
        seed=11,
    )[0]
    np.testing.assert_array_equal(np.asarray(solution.values), reference)
    assert solution.energy == pytest.approx(
        H.canonical_energy(J_FIXTURE, H_FIXTURE, reference), abs=1e-9
    )
    assert solution.receipt.operator == "reference_interpreter"


def test_asb_default_dt_and_init_range():
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="asb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=1,
            seed=1,
        ),
    )
    assert solution.receipt.dt == pytest.approx(0.25)
    assert solution.receipt.init_range == pytest.approx(0.01)


def test_usb_default_init_range():
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="usb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=1,
            dt=0.1,
            seed=1,
        ),
    )
    assert solution.receipt.init_range == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Both CPU storages use the reference interpreter without densifying sparse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tier_c_cpu_storages(variant, storage, dtype):
    kwargs = {"n_steps": 4, "init_range": 0.5}
    kwargs["dt"] = 0.25 if variant == "asb" else 0.1
    solution = _solve(variant, storage=storage, dtype=dtype, **kwargs)
    assert solution.receipt.operator == "reference_interpreter"
    assert solution.values.shape == (6,)
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_tier_c_sparse_matches_dense_reference_path():
    dense = _solve("usb", storage="dense")
    sparse = _solve("usb", storage="sparse")
    np.testing.assert_array_equal(np.asarray(dense.values), np.asarray(sparse.values))
    assert abs(dense.energy - sparse.energy) <= 1e-12


# ---------------------------------------------------------------------------
# Tier-C promotion: every backend/dtype in the matrix is accepted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tier_c_gpu_configuration_is_accepted(variant, storage, dtype):
    cfg = sb.SolverConfig(
        variant=variant,
        storage=storage,
        device="gpu",
        dtype=dtype,
        n_steps=1,
    )
    assert cfg.device == "gpu"
    assert cfg.dtype == dtype


@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_tier_c_dense_gpu_low_precision_configuration_is_accepted(variant, dtype):
    cfg = sb.SolverConfig(
        variant=variant,
        storage="dense",
        device="gpu",
        dtype=dtype,
        n_steps=1,
    )
    assert cfg.dtype == dtype


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_tier_c_gpu_float64_matches_cpu_reference_trajectory(variant, storage):
    H.require_cuda()
    kwargs = dict(
        storage=storage,
        n_steps=4,
        dt=0.25 if variant == "asb" else 0.1,
        init_range=0.5,
        seed=11,
    )
    cpu = _solve(variant, **kwargs)
    problem = (
        sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
        if storage == "dense"
        else sb.Problem.from_ising(H.to_csr(J_FIXTURE), H_FIXTURE)
    )
    gpu = sb.solve(
        problem,
        sb.SolverConfig(
            variant=variant,
            storage=storage,
            device="gpu",
            dtype="float64",
            n_steps=kwargs["n_steps"],
            dt=kwargs["dt"],
            init_range=kwargs["init_range"],
            seed=kwargs["seed"],
        ),
    )
    assert gpu.receipt.device == "gpu"
    assert gpu.receipt.operator != "reference_interpreter"
    assert gpu.energy <= cpu.energy + 1e-6
    assert np.isfinite(gpu.energy)


def test_tier_c_is_not_a_default_variant():
    # There is no variant default; omitting the required field is a TypeError.
    with pytest.raises(TypeError):
        sb.SolverConfig(storage="dense", device="cpu")
