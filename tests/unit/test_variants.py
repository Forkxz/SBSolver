"""Unit tests for the Tier-A activation, pump, and wall-reset dynamics.

Validates ``the variant contract``: the shared wall-bounded skeleton, the
``dsb``/``tsb-*``/``bsb`` activation slots, budget-aligned pump, default
initialization ranges, and ``sgni``/wall semantics by comparing against an
independent NumPy transcription of the frozen update order.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

J_FIXTURE = H.make_path(6)
H_FIXTURE = np.linspace(-0.3, 0.3, 6)


def _solve(variant, *, J=J_FIXTURE, h=H_FIXTURE, n_steps=8, dt=0.1,
           init_range=0.5, seed=11, variant_params=None, energy_tol=1e-9):
    problem = sb.Problem.from_ising(J, h)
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
        J,
        h,
        variant=variant,
        n_steps=n_steps,
        dt=dt,
        init_range=init_range,
        seed=seed,
        variant_params=variant_params,
    )[0]
    np.testing.assert_array_equal(np.asarray(solution.values), reference)
    expected_energy = H.canonical_energy(J, h, reference)
    assert solution.energy == pytest.approx(expected_energy, abs=energy_tol)
    return solution


# ---------------------------------------------------------------------------
# Full-skeleton reference comparisons for every Tier-A variant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_A)
def test_tier_a_reference_trajectory(variant):
    init_range = 0.8 if variant == "tsb-exp" else 0.5
    solution = _solve(variant, init_range=init_range)
    assert solution.status == "max_steps"
    assert solution.receipt.variant == variant
    assert solution.values.dtype == np.int8
    assert set(np.unique(solution.values)).issubset({-1, 1})


def test_tsb_log_and_linear_activation_at_step_one_equals_dsb():
    # tau_1 = 0 for tsb-log and tsb-lin, so the step-1 coupling activation is
    # exactly sgni(x), identical to dsb.
    for variant in ("tsb-log", "tsb-lin"):
        reference = H.reference_solve(
            J_FIXTURE,
            H_FIXTURE,
            variant=variant,
            n_steps=1,
            dt=0.1,
            init_range=0.5,
            seed=11,
        )[0]
        dsb_reference = H.reference_solve(
            J_FIXTURE,
            H_FIXTURE,
            variant="dsb",
            n_steps=1,
            dt=0.1,
            init_range=0.5,
            seed=11,
        )[0]
        np.testing.assert_array_equal(reference, dsb_reference)
        _solve(variant, n_steps=1)


def test_delta_variant_parameter_changes_the_documented_dynamics():
    # The reference simulator uses delta in both the pump and position update;
    # an implementation that ignores it cannot match this trajectory.
    solution_delta = _solve("dsb", variant_params={"delta": 0.5})
    assert solution_delta.receipt.variant_params.get("delta", 0.5) == pytest.approx(0.5)
    reference = H.reference_solve(
        J_FIXTURE,
        H_FIXTURE,
        variant="dsb",
        n_steps=8,
        dt=0.1,
        init_range=0.5,
        seed=11,
        variant_params={"delta": 0.5},
    )[0]
    np.testing.assert_array_equal(np.asarray(solution_delta.values), reference)


# ---------------------------------------------------------------------------
# Default initialization ranges (dead-zone-aware where applicable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", H.TIER_A)
def test_default_init_range_matches_variant_catalogue(variant):
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    cfg = sb.SolverConfig(
        variant=variant,
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=1,
        dt=0.1,
        seed=3,
    )
    solution = sb.solve(problem, cfg)
    assert solution.receipt.init_range == pytest.approx(H.DEFAULT_INIT_RANGE[variant])


def test_tsb_exp_default_initialization_clears_dead_zone():
    problem = sb.Problem.from_ising(J_FIXTURE, H_FIXTURE)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="tsb-exp",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=1,
            dt=0.1,
        ),
    )
    assert solution.receipt.init_range >= 2 * 0.35


# ---------------------------------------------------------------------------
# Wall and sgni semantics
# ---------------------------------------------------------------------------


def test_wall_variants_never_return_zero_spins():
    # Strong fields drive positions through the wall immediately.
    J = H.make_path(8)
    h = np.array([5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, -5.0])
    problem = sb.Problem.from_ising(J, h)
    for variant in H.TIER_A:
        solution = sb.solve(
            problem,
            sb.SolverConfig(
                variant=variant,
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=20,
                dt=0.1,
                init_range=0.8 if variant == "tsb-exp" else 0.5,
                seed=2,
            ),
        )
        assert set(np.unique(solution.values)).issubset({-1, 1})
        assert np.isfinite(solution.energy)


def test_zero_activation_threshold_never_produces_zero_spin():
    # tsb-* quantize u to 0 inside the dead zone, but the returned spin is
    # always sgni(x), which is never zero.
    problem = sb.Problem.from_ising(J_FIXTURE, np.zeros(6))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="tsb-log",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=5,
            dt=0.1,
            seed=1,
        ),
    )
    assert set(np.unique(solution.values)).issubset({-1, 1})
