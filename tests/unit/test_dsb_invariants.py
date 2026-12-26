"""Unit tests for internal dSB option invariants."""

from __future__ import annotations

import numpy as np
import pytest

import sbsolver as sb
from sbsolver.options import assert_pump_monotonic, option_state


@pytest.mark.parametrize(
    ("inc", "frz", "expected"),
    [
        (False, False, "off"),
        (True, False, "incremental"),
        (False, True, "freeze"),
        (True, True, "both"),
    ],
)
def test_option_state_mapping(inc, frz, expected):
    assert option_state(inc, frz) == expected


@pytest.mark.parametrize("n_steps", [1, 2, 3, 7, 10, 100, 1000, 10000])
def test_pump_schedule_is_monotonic(n_steps):
    assert assert_pump_monotonic(n_steps) is None
    values = [k / n_steps for k in range(1, n_steps + 1)]
    assert all(b >= a for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("bad", [0, -1, -100])
def test_pump_monotonic_rejects_invalid_step_counts(bad):
    with pytest.raises(AssertionError):
        assert_pump_monotonic(bad)


def test_update_expression_consistency_one_step_idempotent_wall():
    """The skipped wall state equals the full update under the same expression.

    A spin that starts at (x, y) = (+1, 0) and clamps back under the full
    update must not change when skipped; the freeze-only path evaluates it on
    step 1 and skips it on step 2 with the same maintained field.
    """
    J = np.array([[0.0, -1.0], [-1.0, 0.0]])
    h = np.array([5.0, 0.0])
    problem = sb.Problem.from_ising(J, h)
    x0 = np.array([1.0, 0.2])
    base = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        dt=0.1,
        x0=x0,
        seed=1,
    )
    full = sb.solve(problem, sb.SolverConfig(**base, n_steps=5))
    freeze = sb.solve(
        problem,
        sb.SolverConfig(**base, n_steps=5, freeze_wall_spins=True),
    )
    assert np.array_equal(full.values, freeze.values)
    assert full.energy == freeze.energy
