"""Cross-backend numerical equivalence tests.

* dense CPU vs sparse CPU float64: identical assignment, energy within 1e-12;
* dense CPU vs sparse CPU float32: identical assignment, energy within 1e-5;
* csr vs rcm: identical assignment after inverse permutation;
* CPU vs GPU float32: a single-step agreement proxy using an independently
  computed field margin (the 1e-5 field tolerance is not directly observable
  through the public API);
* every CPU backend agrees with the independent NumPy oracle.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
from sbsolver.reference import ReferenceSolver


def _random_problem(n=16, seed=9):
    J = H.make_random_symmetric(n, seed=seed, scale=1.0)
    h = np.linspace(-0.5, 0.5, n)
    return J, h


def _solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=20,
        dt=0.1,
        init_range=0.5,
        seed=9,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def _reference_solve(problem, **kwargs):
    params = dict(
        variant="dsb",
        n_steps=20,
        dt=0.1,
        x0=None,
        init_range=0.5,
        seed=9,
        batch_size=1,
        variant_params=None,
    )
    params.update({key: kwargs[key] for key in params if key in kwargs})
    result = ReferenceSolver().solve(problem.J, problem.h, **params)
    return SimpleNamespace(values=result.spins[:, 0], energy=result.energies[0])


# ---------------------------------------------------------------------------
# Dense vs sparse CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "energy_tol"),
    [("float64", 1e-12), ("float32", 1e-5)],
)
def test_dense_vs_sparse_cpu_identical_assignment(dtype, energy_tol):
    J, h = _random_problem()
    J = J.astype(dtype)
    h = h.astype(dtype)
    dense_problem = sb.Problem.from_ising(J, h)
    sparse_problem = sb.Problem.from_ising(H.to_csr(J), h)
    common = dict(
        dtype=dtype, n_steps=40, dt=0.1, init_range=0.5, seed=9
    )
    dense = _solve(dense_problem, storage="dense", **common)
    sparse = _solve(sparse_problem, storage="sparse", **common)
    np.testing.assert_array_equal(np.asarray(dense.values), np.asarray(sparse.values))
    assert abs(dense.energy - sparse.energy) <= energy_tol


def test_dense_dsb_incremental_matches_sparse_cpu_float64():
    # the pre-feature automatic dense_cpu_dsb_inc selection
    # is preserved as an explicit incremental-enabled comparison.
    J, h = _random_problem(n=300, seed=13)
    dense_problem = sb.Problem.from_ising(J, h)
    sparse_problem = sb.Problem.from_ising(H.to_csr(J), h)
    common = dict(
        variant="dsb",
        dtype="float64",
        n_steps=12,
        dt=0.1,
        init_range=0.5,
        seed=13,
        incremental=True,
    )
    dense = _solve(dense_problem, storage="dense", **common)
    sparse = _solve(sparse_problem, storage="sparse", **common)
    assert dense.receipt.operator == "dense_cpu_dsb_inc"
    assert sparse.receipt.operator == "sparse_cpu_dsb_inc"
    np.testing.assert_array_equal(np.asarray(dense.values), np.asarray(sparse.values))
    assert abs(dense.energy - sparse.energy) <= 1e-12


def test_dense_dsb_both_off_uses_full_baseline_operator():
    # both-off must never select dense_cpu_dsb_inc.
    J, h = _random_problem(n=300, seed=13)
    dense = _solve(
        sb.Problem.from_ising(J, h),
        storage="dense",
        variant="dsb",
        dtype="float64",
        n_steps=4,
        dt=0.1,
        init_range=0.5,
        seed=13,
    )
    assert dense.receipt.operator == "dense_cpu_blas"
    assert dense.receipt.incremental is False
    assert dense.receipt.freeze_wall_spins is False


@pytest.mark.parametrize("variant", H.TIER_A + H.TIER_B)
def test_all_tier_a_b_variants_dense_sparse_cpu_float64_agree(variant):
    J, h = _random_problem(n=20, seed=23)
    J *= 0.4
    common = dict(
        variant=variant,
        dtype="float64",
        n_steps=8,
        dt=0.05,
        init_range=H.DEFAULT_INIT_RANGE[variant],
        seed=23,
    )
    dense = _solve(sb.Problem.from_ising(J, h), storage="dense", **common)
    sparse = _solve(
        sb.Problem.from_ising(H.to_csr(J), h), storage="sparse", **common
    )
    np.testing.assert_array_equal(np.asarray(dense.values), np.asarray(sparse.values))
    assert abs(dense.energy - sparse.energy) <= 1e-12


def test_csr_vs_rcm_float64_identical_after_inverse_permutation():
    J, h = _random_problem(n=24, seed=4)
    problem = sb.Problem.from_ising(H.to_csr(J), h)
    common = dict(dtype="float64", n_steps=25, dt=0.1, init_range=0.5, seed=4)
    csr = _solve(problem, storage="sparse", sparse_layout="csr", **common)
    rcm = _solve(problem, storage="sparse", sparse_layout="rcm", **common)
    np.testing.assert_array_equal(np.asarray(csr.values), np.asarray(rcm.values))
    assert abs(csr.energy - rcm.energy) <= 1e-12


# ---------------------------------------------------------------------------
# Oracle agreement (contract-derived NumPy implementation)
# ---------------------------------------------------------------------------


def test_cpu_backends_agree_with_contract_derived_oracle():
    J = H.make_path(6)
    h = np.linspace(-0.3, 0.3, 6)
    reference = H.reference_solve(
        J, h, variant="dsb", n_steps=8, dt=0.1, init_range=0.5, seed=11
    )[0]
    expected_energy = H.canonical_energy(J, h, reference)
    for storage, problem in (
        ("dense", sb.Problem.from_ising(J, h)),
        ("sparse", sb.Problem.from_ising(H.to_csr(J), h)),
    ):
        solution = _solve(
            problem,
            storage=storage,
            dtype="float64",
            n_steps=8,
            dt=0.1,
            init_range=0.5,
            seed=11,
        )
        np.testing.assert_array_equal(np.asarray(solution.values), reference)
        assert solution.energy == pytest.approx(expected_energy, abs=1e-9)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("variant", H.TIER_A + H.TIER_B)
def test_cpu_backends_agree_with_reference_solver_short_fixed_state_trajectory(
    storage, variant
):
    J = 0.35 * H.make_random_symmetric(18, seed=31, scale=1.0)
    h = np.linspace(-0.2, 0.2, 18)
    x0 = np.linspace(-0.37, 0.41, 18)
    problem = sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J), h)
    common = dict(
        variant=variant,
        storage=storage,
        device="cpu",
        dtype="float64",
        n_steps=4,
        dt=0.05,
        init_range=H.DEFAULT_INIT_RANGE[variant],
        x0=x0,
        seed=31,
    )
    reference = _reference_solve(problem, **common)
    candidate = _solve(problem, **common)
    np.testing.assert_array_equal(
        np.asarray(candidate.values), np.asarray(reference.values)
    )
    assert abs(candidate.energy - reference.energy) <= 1e-12


# ---------------------------------------------------------------------------
# CPU vs GPU single-step agreement proxy (float32)
# ---------------------------------------------------------------------------


def _one_step_positions(J, h, seed, dt=0.1, init_range=0.5):
    """Invert the documented first dsb step to recover final positions."""
    c0, _ = H.guardrail_constants(J, h)
    x, y = H.reference_initial_state(seed, 0, len(h), init_range)
    field = J @ H.sgni(x).astype(np.float64) + h
    # n_steps = 1 -> p_1 = 1 -> pump = 0.
    y = y + c0 * field * dt
    x = x + y * dt
    outside = np.abs(x) > 1.0
    if np.any(outside):
        x[outside] = H.sgni(x[outside]).astype(np.float64)
    return x


def _seed_with_margin(J, h, minimum=1e-2):
    for seed in range(64):
        positions = _one_step_positions(J, h, seed)
        if np.min(np.abs(positions)) > minimum:
            return seed, positions
    pytest.skip("no deterministic seed with a safe one-step margin")


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_cpu_vs_gpu_float32_single_step_assignment_agrees(storage):
    H.require_cuda()
    n = 32
    J = H.make_random_symmetric(n, seed=9, scale=0.5).astype(np.float32)
    h = np.zeros(n, dtype=np.float32)
    seed, positions = _seed_with_margin(J, h)
    expected = H.sgni(positions).astype(np.int8)

    problem = (
        sb.Problem.from_ising(J, h)
        if storage == "dense"
        else sb.Problem.from_ising(H.to_csr(J), h)
    )
    common = dict(
        variant="dsb",
        storage=storage,
        dtype="float32",
        tf32=False,
        n_steps=1,
        dt=0.1,
        init_range=0.5,
        seed=seed,
    )
    cpu = sb.solve(problem, sb.SolverConfig(device="cpu", **common))
    gpu = sb.solve(problem, sb.SolverConfig(device="gpu", **common))
    np.testing.assert_array_equal(np.asarray(cpu.values), expected)
    np.testing.assert_array_equal(np.asarray(gpu.values), expected)
    assert abs(cpu.energy - gpu.energy) <= 1e-3



@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("variant", H.TIER_A + H.TIER_B)
def test_gpu_backends_agree_with_reference_solver_short_float64_trajectory(
    storage, variant
):
    H.require_cuda()
    J = 0.3 * H.make_random_symmetric(16, seed=37, scale=1.0)
    h = np.linspace(-0.2, 0.2, 16)
    x0 = np.linspace(-0.35, 0.4, 16)
    problem = sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J), h)
    common = dict(
        variant=variant,
        storage=storage,
        dtype="float64",
        n_steps=3,
        dt=0.05,
        init_range=H.DEFAULT_INIT_RANGE[variant],
        x0=x0,
        seed=37,
    )
    reference = _reference_solve(problem, device="cpu", **common)
    candidate = _solve(problem, device="gpu", **common)
    np.testing.assert_array_equal(
        np.asarray(candidate.values), np.asarray(reference.values)
    )
    assert abs(candidate.energy - reference.energy) <= 1e-10


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_cpu_gpu_float32_solution_quality_is_consistent_across_instances(storage):
    H.require_cuda()
    cpu_energies = []
    gpu_energies = []
    for seed in range(6):
        J = H.make_random_symmetric(28, seed=seed + 50, scale=0.3).astype(np.float32)
        h = np.linspace(-0.2, 0.2, 28, dtype=np.float32)
        problem = sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J), h)
        common = dict(
            variant="bsb",
            storage=storage,
            dtype="float32",
            tf32=False,
            n_steps=35,
            dt=0.08,
            init_range=0.5,
            seed=100 + seed,
        )
        cpu = _solve(problem, device="cpu", **common)
        gpu = _solve(problem, device="gpu", **common)
        cpu_energies.append(cpu.energy)
        gpu_energies.append(gpu.energy)

    cpu_mean = float(np.mean(cpu_energies))
    gpu_mean = float(np.mean(gpu_energies))
    assert gpu_mean == pytest.approx(cpu_mean, abs=1e-2)
    assert gpu_mean <= cpu_mean + 1e-2


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_isolated_zero_field_is_plus_one_in_solver_and_reference(storage):
    J = np.zeros((6, 6), dtype=np.float64)
    J[0, 1] = J[1, 0] = -0.8
    J[1, 2] = J[2, 1] = 0.6
    h = np.zeros(6, dtype=np.float64)
    problem = sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J), h)
    common = dict(
        variant="dsb",
        storage=storage,
        dtype="float64",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=41,
    )
    candidate = _solve(problem, **common)
    reference = _reference_solve(problem, **common)
    for result in (candidate, reference):
        np.testing.assert_array_equal(np.asarray(result.values[3:]), np.ones(3))


# ---------------------------------------------------------------------------
# Tier-C cross-backend equivalence
# ---------------------------------------------------------------------------

TIER_C_TOLERANCE = {
    "float64": 1e-6,
    "float32": 1e-3,
    "float16": 1e-2,
    "int8": 5e-2,
}


def _tier_c_problem(storage, dtype=np.float64, n=16, seed=41):
    J = 0.3 * H.make_random_symmetric(n, seed=seed, scale=1.0)
    h = np.linspace(-0.2, 0.2, n)
    J = J.astype(dtype)
    h = h.astype(dtype)
    return sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J), h)


def _tier_c_solve(problem, variant, storage, device, dtype, **overrides):
    params = dict(
        variant=variant,
        storage=storage,
        device=device,
        dtype=dtype,
        n_steps=3,
        dt=0.05 if variant == "usb" else 0.25,
        init_range=H.DEFAULT_INIT_RANGE[variant],
        seed=37,
    )
    params.update(overrides)
    return sb.solve(problem, sb.SolverConfig(**params))


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tier_c_gpu_matches_cpu_reference_within_dtype_tolerance(
    variant, storage, dtype
):
    H.require_cuda()
    cpu_problem = _tier_c_problem(storage)
    gpu_problem = _tier_c_problem(
        storage, np.float32 if dtype == "float32" else np.float64
    )
    reference = _tier_c_solve(cpu_problem, variant, storage, "cpu", "float64")
    candidate = _tier_c_solve(gpu_problem, variant, storage, "gpu", dtype, tf32=False)

    assert candidate.receipt.device == "gpu"
    assert candidate.receipt.operator != "reference_interpreter"
    assert np.isfinite(candidate.energy)
    assert candidate.energy <= reference.energy + TIER_C_TOLERANCE[dtype]


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("variant", H.TIER_C)
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_tier_c_dense_gpu_low_precision_matches_cpu_reference_quality(
    variant, dtype
):
    H.require_cuda()
    reference = _tier_c_solve(
        _tier_c_problem("dense"), variant, "dense", "cpu", "float64"
    )
    candidate = _tier_c_solve(
        _tier_c_problem("dense", np.float32), variant, "dense", "gpu", dtype
    )
    assert candidate.receipt.operator == "dense_gpu_tensorcore"
    assert np.isfinite(candidate.energy)
    assert candidate.energy <= reference.energy + TIER_C_TOLERANCE[dtype]
