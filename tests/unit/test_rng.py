"""Unit tests for SplitMix64, master-seed splitting, and trajectory seeds.

Validates ``the variant contract`` (reference mix function, seed
splitting ``seed_t = splitmix64(seed + t)``, per-variable draw order, and
per-trajectory reproducibility).
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb
import sbsolver.rng as sb_rng

# Independently computed from the contract's reference mix function.
MIX_KAT = {
    0x0000000000000000: 0xE220A8397B1DCDAF,
    0x0000000000000001: 0x910A2DEC89025CC1,
    0x0000000000000002: 0x975835DE1C9756CE,
    0x9E3779B97F4A7C15: 0x6E789E6AA1B965F4,
    0xFFFFFFFFFFFFFFFF: 0xE4D971771B652C20,
}

# Two successive applications starting from state 0.
MIX_CHAIN_0 = [0xE220A8397B1DCDAF, 0xA706DD2F4D197E6F, 0x238275BC38FCBE91]


def _splitmix64_next():
    fn = getattr(sb_rng, "splitmix64_next", None)
    assert callable(fn), "the variant contract names splitmix64_next"
    return fn


# ---------------------------------------------------------------------------
# Known-answer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state, expected", MIX_KAT.items())
def test_splitmix64_known_answers(state, expected):
    assert _splitmix64_next()(state) == expected


def test_splitmix64_successive_outputs_and_wraparound():
    fn = _splitmix64_next()
    state = 0
    got = []
    for _ in range(3):
        state = fn(state)
        got.append(state)
    assert got == MIX_CHAIN_0
    for value in got:
        assert 0 <= value <= 0xFFFFFFFFFFFFFFFF


def test_splitmix64_matches_independent_reference_on_many_states():
    fn = _splitmix64_next()
    for state in (3, 17, 123456789, 1 << 40, (1 << 64) - 2):
        assert fn(state) == H.splitmix64_next(state)


# ---------------------------------------------------------------------------
# Master-seed splitting through the public API
# ---------------------------------------------------------------------------


def _initial_sign_solve(seed, batch_size=1, n=64, r0=0.5):
    """Recover the signs of the generated initial positions via a tiny dt.

    With ``dt = 1e-12`` the position update is far smaller than any draw's
    distance from zero, so the returned spins equal ``sgni(x_0)``.
    """
    J = H.make_path(n)
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=1,
        dt=1e-12,
        init_range=r0,
        batch_size=batch_size,
        seed=seed,
        return_all=batch_size > 1,
    )
    solution = sb.solve(sb.Problem.from_ising(J), cfg)
    values = np.asarray(solution.values)
    return values if batch_size > 1 else values[None, :]


def test_literal_splitmix_stream_produces_the_documented_initial_signs():
    signs = _initial_sign_solve(seed=7, batch_size=1)
    expected = H.reference_initial_signs(7, 0, 64, 0.5)
    np.testing.assert_array_equal(signs[0], expected)


@pytest.mark.parametrize("trajectory", [0, 1, 2])
def test_per_trajectory_seed_derivation_matches_seed_plus_index(trajectory):
    signs = _initial_sign_solve(seed=7, batch_size=3)
    expected = H.reference_initial_signs(7, trajectory, 64, 0.5)
    np.testing.assert_array_equal(signs[trajectory], expected)


def test_different_master_seeds_produce_different_streams():
    signs_7 = _initial_sign_solve(seed=7, batch_size=1)[0]
    signs_8 = _initial_sign_solve(seed=8, batch_size=1)[0]
    assert np.any(signs_7 != signs_8)
    assert H.reference_initial_signs(8, 0, 64, 0.5).tolist() == signs_8.tolist()


def test_same_seed_is_reproducible_and_has_no_time_based_component():
    first = _initial_sign_solve(seed=123, batch_size=2)
    second = _initial_sign_solve(seed=123, batch_size=2)
    np.testing.assert_array_equal(first, second)


def test_batch_generation_is_independent_of_batch_size():
    # seed_t depends only on (seed, trajectory_index); trajectory 0 must match
    # a B=1 solve with the same master seed.
    single = _initial_sign_solve(seed=7, batch_size=1)[0]
    batched = _initial_sign_solve(seed=7, batch_size=3)
    np.testing.assert_array_equal(batched[0], single)
