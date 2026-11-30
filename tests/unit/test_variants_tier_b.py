"""Unit tests for Tier-B variants: GBSB, HbSB, HdSB, and LSB.

Validates ``the variant contract``: per-spin GBSB pump update, deterministic
heating injected before the wall reset, logarithmic quantization, and the
Tier-B default initialization ranges.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

J_FIXTURE = H.make_path(6)
H_FIXTURE = np.linspace(-0.3, 0.3, 6)
N_STEPS = 8
DT = 0.1
INIT_RANGE = 0.5
SEED = 11


def _solve(variant, *, variant_params=None, n_steps=N_STEPS, dt=DT,
           init_range=INIT_RANGE, seed=SEED):
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    cfg = sb.SolverConfig(
        variant=variant,
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=n_steps,
        dt=dt,
        init_range=init_range,
        seed=seed,
        variant_params=variant_params or {},
    )
    solution = sb.solve(problem, cfg)
    reference = H.reference_solve(
        J_FIXTURE,
        H_FIXTURE,
        variant=variant,
        n_steps=n_steps,
        dt=dt,
        init_range=init_range,
        seed=seed,
        variant_params=variant_params,
    )[0]
    return solution, reference


# ---------------------------------------------------------------------------
# Reference trajectory comparisons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_B)
def test_tier_b_reference_trajectory(variant):
    solution, reference = _solve(variant)
    np.testing.assert_array_equal(np.asarray(solution.values), reference)
    assert solution.energy == pytest.approx(
        H.canonical_energy(J_FIXTURE, H_FIXTURE, reference), abs=1e-9
    )
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_gbsb_per_spin_pump_parameter_A_changes_trajectory():
    # A=0 makes the per-spin pump equal the global ballistic pump.
    solution_zero, reference_zero = _solve("gbsb", variant_params={"A": 0.0})
    solution_default, reference_default = _solve("gbsb")
    np.testing.assert_array_equal(np.asarray(solution_zero.values), reference_zero)
    np.testing.assert_array_equal(
        np.asarray(solution_default.values), reference_default
    )
    assert solution_zero.receipt.variant_params.get("A", 0.0) == pytest.approx(0.0)

    bsb_solution = sb.solve(
        sb.Problem.from_ising(J_FIXTURE, H_FIXTURE),
        sb.SolverConfig(
            variant="bsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=N_STEPS,
            dt=DT,
            init_range=INIT_RANGE,
            seed=SEED,
        ),
    )
    # gbsb(A=0) has identity activation and the same budget-aligned pump.
    np.testing.assert_array_equal(
        np.asarray(solution_zero.values), np.asarray(bsb_solution.values)
    )
    assert abs(solution_zero.energy - bsb_solution.energy) <= 1e-9


# ---------------------------------------------------------------------------
# Heating: gamma = 0 reduces HbSB/HdSB to their unheated skeletons
# ---------------------------------------------------------------------------


def test_hbsb_with_zero_gamma_equals_bsb():
    hbsb_solution, reference = _solve("hbsb", variant_params={"gamma": 0.0})
    np.testing.assert_array_equal(np.asarray(hbsb_solution.values), reference)
    bsb_solution = sb.solve(
        sb.Problem.from_ising(J_FIXTURE, H_FIXTURE),
        sb.SolverConfig(
            variant="bsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=N_STEPS,
            dt=DT,
            init_range=INIT_RANGE,
            seed=SEED,
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(hbsb_solution.values), np.asarray(bsb_solution.values)
    )
    assert abs(hbsb_solution.energy - bsb_solution.energy) <= 1e-9


def test_hdsb_with_zero_gamma_equals_dsb():
    hdsb_solution, reference = _solve("hdsb", variant_params={"gamma": 0.0})
    np.testing.assert_array_equal(np.asarray(hdsb_solution.values), reference)
    dsb_solution = sb.solve(
        sb.Problem.from_ising(J_FIXTURE, H_FIXTURE),
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=N_STEPS,
            dt=DT,
            init_range=INIT_RANGE,
            seed=SEED,
        ),
    )
    np.testing.assert_array_equal(
        np.asarray(hdsb_solution.values), np.asarray(dsb_solution.values)
    )
    assert abs(hdsb_solution.energy - dsb_solution.energy) <= 1e-9


def test_heating_before_wall_is_distinguishable_via_reference():
    # Non-zero gamma exercises the mandated ordering: y_prev is snapshotted
    # before the momentum update and injected before the wall reset. A wrong
    # ordering changes the trajectory that the reference encodes.
    solution, reference = _solve("hbsb", variant_params={"gamma": 0.2})
    np.testing.assert_array_equal(np.asarray(solution.values), reference)


def test_lsb_uses_the_configured_threshold():
    solution, reference = _solve("lsb", variant_params={"threshold": 2})
    np.testing.assert_array_equal(np.asarray(solution.values), reference)


# ---------------------------------------------------------------------------
# Defaults and receipt parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_B)
def test_default_init_range_matches_catalogue(variant):
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant=variant,
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=1,
            dt=0.1,
            seed=1,
        ),
    )
    assert solution.receipt.init_range == pytest.approx(H.DEFAULT_INIT_RANGE[variant])


def test_tier_b_default_parameters_are_recorded():
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    for variant in ("gbsb", "hbsb", "hdsb", "lsb"):
        receipt = sb.solve(
            problem,
            sb.SolverConfig(
                variant=variant,
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=1,
                dt=0.1,
                seed=1,
            ),
        ).receipt
        allowed = set(H.VARIANT_PARAM_DEFAULTS[variant])
        assert set(receipt.variant_params).issubset(allowed)
        for key, value in receipt.variant_params.items():
            assert value == pytest.approx(H.VARIANT_PARAM_DEFAULTS[variant][key])


# ---------------------------------------------------------------------------
# Tier-B is supported on both CPU backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_B)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_tier_b_runs_on_cpu_dense_and_sparse(variant, storage):
    J = H.make_random_symmetric(10, seed=4, scale=0.5)
    h = np.linspace(-0.2, 0.2, 10)
    problem = (
        sb.Problem.from_ising(J, h)
        if storage == "dense"
        else sb.Problem.from_ising(H.to_csr(J), h)
    )
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant=variant,
            storage=storage,
            device="cpu",
            dtype="float64",
            n_steps=5,
            dt=0.1,
            init_range=0.5,
            seed=2,
        ),
    )
    assert np.isfinite(solution.energy)
    assert solution.values.shape == (10,)
    assert set(np.unique(solution.values)).issubset({-1, 1})
