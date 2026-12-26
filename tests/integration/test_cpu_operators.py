"""Independent CPU dSB checks at fixed-budget and observation boundaries."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


STORAGES = ["dense", "sparse"]
ENABLED = [
    pytest.param(True, False, id="incremental"),
    pytest.param(False, True, id="freeze"),
    pytest.param(True, True, id="both"),
]


def _config(storage, incremental, freeze, **overrides):
    fields = dict(
        variant="dsb", storage=storage, device="cpu", dtype="float64", c0=1.0,
        dt=0.25, n_steps=129, seed=7, return_all=True,
        incremental=incremental, freeze_wall_spins=freeze,
    )
    fields.update(overrides)
    return sb.SolverConfig(**fields)


def _problem(J, bias, storage):
    return sb.Problem.from_ising(J if storage == "dense" else sparse.csr_array(J), bias, offset=0.375)


def _assert_trace(trace, J, bias, cfg):
    """Check each snapshot against an independent synchronous one-step update."""
    initial = np.array([
        H.reference_initial_state(cfg.seed, b, len(bias), cfg.init_range)
        for b in range(cfg.batch_size)
    ])
    x_before = np.concatenate([initial[:, 0, :].T[None], trace.x[:-1]])
    y_before = np.concatenate([initial[:, 1, :].T[None], trace.y[:-1]])
    skip_before = np.concatenate([np.zeros_like(trace.skip[:1]), trace.skip[:-1]]).astype(bool)
    signs_before = H.sgni(x_before)
    fields = np.einsum("ij,sjb->sib", J, signs_before) + bias[None, :, None]
    pump = np.arange(1, cfg.n_steps + 1)[:, None, None] / cfg.n_steps
    y_next = y_before + (-(1 - pump) * x_before + cfg.c0 * fields) * cfg.dt
    x_raw = x_before + y_next * cfg.dt
    x_expected = np.where(skip_before, x_before, np.clip(x_raw, -1, 1))
    y_expected = np.where(skip_before, y_before, np.where(np.abs(x_raw) > 1, 0.0, y_next))
    tolerance = 8e-6 if cfg.dtype == "float32" else 1e-12
    np.testing.assert_array_equal(trace.step_indices, np.arange(cfg.n_steps))
    np.testing.assert_allclose(trace.x, x_expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(trace.y, y_expected, rtol=0, atol=tolerance)
    np.testing.assert_array_equal(trace.u, H.sgni(trace.x))
    np.testing.assert_allclose(
        trace.h, np.einsum("ij,sjb->sib", J, trace.u) + bias[None, :, None], rtol=0, atol=tolerance,
    )

    flipped = trace.u != signs_before
    incidents = np.einsum("ji,sjb->sib", (J != 0).astype(int), flipped.astype(int))
    dirty = incidents != 0
    diag = trace.solution.diagnostics
    np.testing.assert_array_equal(diag.per_step_flips, flipped.sum(axis=(1, 2)))
    assert diag.touched_nnz == incidents.sum()
    assert diag.computed_field_rows == (dirty.sum() if not cfg.incremental else 0)
    assert diag.skipped_spins == skip_before.sum()
    assert not trace.skip[dirty].any()


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("incremental,freeze", ENABLED)
@pytest.mark.parametrize(
    "steps,dtype,batch_size",
    [(127, "float32", 1), (128, "float64", 3), (129, "float32", 2), (257, "float64", 1)],
)
def test_cpu_operator_trajectory_and_tail(storage, incremental, freeze, steps, dtype, batch_size):
    # A signed ring with half-integer and non-half-integer weights, plus an
    # isolated biased spin. Reverse the edge weights in the intervening solve.
    J = np.zeros((8, 8))
    rows = np.arange(7)
    cols = (rows + 1) % 7
    J[rows, cols] = J[cols, rows] = [0.375, -0.5, 0.7, -1.0, 1.125, -0.8, 0.5]
    bias = np.array([0.75, -1.3, 0.1, 0.5, -0.4, 0.6, -0.25, 0.2])
    inputs = [(J, bias), (-J, bias - 0.125)]
    problems = [_problem(matrix, field, storage) for matrix, field in inputs]
    cfg = _config(
        storage, incremental, freeze, n_steps=steps, dtype=dtype, batch_size=batch_size,
        init_range=0.3, c0=1 / 8,
    )
    ordinary = [sb.solve(problem, cfg) for problem in problems]
    repeat = sb.solve(problems[0], cfg)
    for (matrix, field), problem, result in zip(inputs, problems, ordinary):
        trace = solve_with_trace(problem, replace(cfg, diagnostics=True))
        _assert_trace(trace, matrix, field, cfg)
        assert result.status == "max_steps" and result.steps_run == steps
        assert result.diagnostics is None
        linked = np.any(matrix != 0, axis=1)
        np.testing.assert_array_equal(result.values[:, linked], trace.u[-1, linked, :].T)
        # Finalization solves isolated variables analytically; the raw trace
        # still shows their simulated positions before that correction.
        expected_isolated = np.broadcast_to(H.sgni(field[~linked]), (batch_size, (~linked).sum()))
        np.testing.assert_array_equal(result.values[:, ~linked], expected_isolated)
        np.testing.assert_array_equal(result.values, trace.solution.values)
        energies = [H.canonical_energy(matrix, field, spins) for spins in result.values]
        np.testing.assert_allclose(result.batch_energies, energies, rtol=0, atol=1e-6)
        assert result.energy_original == pytest.approx(min(energies) + 0.375, abs=1e-6, rel=0)
        assert result.receipt.receipt_hash == trace.solution.receipt.receipt_hash
    np.testing.assert_array_equal(repeat.values, ordinary[0].values)
    assert repeat.receipt.receipt_hash == ordinary[0].receipt.receipt_hash


@pytest.mark.parametrize("n,dtype,batch_size", [(65, "float32", 1), (129, "float64", 3)])
def test_dense_cpu_freeze_partial_bit_words_and_memory_budget(n, dtype, batch_size):
    J = np.zeros((n, n))
    rows = np.arange(n)
    signs = np.where(rows % 4 < 2, 1, -1)
    for distance in (1, 3, 11):
        cols = (rows + distance) % n
        J[rows, cols] = J[cols, rows] = signs * 0.5
    bias = (rows % 7 - 3) * 0.25
    mixed_weights = J.copy()
    cols = (rows + 3) % n
    mixed_weights[rows, cols] = mixed_weights[cols, rows] = signs * 0.625
    cfg = _config(
        "dense", False, True, dtype=dtype, n_steps=257, batch_size=batch_size,
        c0=0.5, init_range=0.3,
    )
    # Base dense estimate fits exactly, but the two additional bit planes
    # cannot fit. No valid solve should require this optional specialization.
    base_bytes = (n * n + n + 4 * n * batch_size) * np.dtype(dtype).itemsize
    tight = replace(cfg, max_dense_bytes=base_bytes)
    for matrix in (J, mixed_weights):
        problem = _problem(matrix, bias, "dense")
        loose_result = sb.solve(problem, cfg)
        tight_result = sb.solve(problem, tight)
        trace = solve_with_trace(problem, replace(cfg, diagnostics=True))
        _assert_trace(trace, matrix, bias, cfg)
        assert trace.solution.diagnostics.skipped_spins > 0
        assert trace.solution.diagnostics.computed_field_rows > 0
        for result in (loose_result, tight_result):
            assert result.status == "max_steps" and result.steps_run == cfg.n_steps
            np.testing.assert_array_equal(result.values, trace.u[-1].T)
            np.testing.assert_array_equal(result.batch_energies, trace.solution.batch_energies)
            assert result.energy_original == trace.solution.energy_original
        assert loose_result.receipt.receipt_hash == trace.solution.receipt.receipt_hash


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("connected_bias", [0.0, 0.25], ids=["corrected-tie", "corrected-winner"])
def test_cpu_batched_winner_is_selected_after_isolated_spin_correction(storage, connected_bias):
    J = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    bias = [connected_bias, connected_bias, 2.0]
    problem = _problem(J, bias, storage)
    cfg = _config(
        storage, True, True, dt=0.001, batch_size=2, init_range=2.0**-60,
        x0=[[0.75, -0.75], [0.75, -0.75], [-0.75, 0.75]],
    )
    trace = solve_with_trace(problem, cfg, step_window=(cfg.n_steps - 1, cfg.n_steps))
    np.testing.assert_array_equal(trace.u[-1].T, [[1, 1, -1], [-1, -1, 1]])
    before = [H.canonical_energy(J, bias, spins) for spins in trace.u[-1].T]
    assert before[0] > before[1]  # The backend's raw batch would choose the second row.

    batch = sb.solve(problem, cfg)
    np.testing.assert_array_equal(batch.values, [[1, 1, 1], [-1, -1, 1]])
    np.testing.assert_array_equal(batch.batch_energies, [-3 - 2 * connected_bias, -3 + 2 * connected_bias])
    assert batch.best_index == 0
    assert batch.receipt.receipt_hash == trace.solution.receipt.receipt_hash

    best = sb.solve(problem, replace(cfg, return_all=False))
    assert best.best_index == 0
    np.testing.assert_array_equal(best.values, [1, 1, 1])
    assert best.energy_original == batch.batch_energies[0] + 0.375


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("incremental,freeze", [pytest.param(False, False, id="off"), *ENABLED])
def test_cpu_operator_signed_zeros_and_strict_wall(storage, incremental, freeze):
    # Either zero sign being negative would change the force on spins 2 and 3.
    J = np.zeros((5, 5))
    J[2:4, :2] = [[0.5, 0.5], [-0.5, -0.5]]
    J[:2, 2:4] = J[2:4, :2].T
    problem = _problem(J, [0.0, 0.0, 0.0, 0.0, 1.0], storage)
    cfg = _config(
        storage, incremental, freeze, dtype="float32", n_steps=1, dt=0.5,
        x0=[-0.0, 0.0, 0.75, -0.75, 0.875], init_range=2.0**-60,
    )
    trace = solve_with_trace(problem, cfg)
    np.testing.assert_array_equal(trace.x[0, :, 0], [0.25, 0.25, 1.0, -1.0, 1.0])
    np.testing.assert_array_equal(trace.y[0, :, 0], [0.5, 0.5, 0.5, -0.5, 0.0])
    np.testing.assert_array_equal(trace.u[0, :, 0], [1, 1, 1, -1, 1])
    np.testing.assert_array_equal(trace.skip[0, :, 0], 0)
    np.testing.assert_array_equal(sb.solve(problem, cfg).values, trace.u[-1].T)


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("incremental", [False, True])
def test_cpu_operator_cancellation_with_early_stop(storage, incremental):
    # Simultaneous flips wake two skipped rows: row 0's contributions cancel,
    # row 3's do not. Freeze-only recomputes both dirty rows just once.
    J = np.array([
        [0.0, 0.5, -0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.5, 0.0],
        [-0.5, 0.0, 0.0, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    problem = _problem(J, [3.0, -2.0, -1.0, 3.0, 4.0], storage)
    cfg = _config(
        storage, incremental, True, n_steps=257, x0=[0.9375, 0.875, 0.875, 0.9375, 0.9375],
        init_range=2.0**-60, early_stop=sb.EarlyStopConfig(sampling_period=3, patience=1),
    )
    normal = sb.solve(problem, cfg)
    trace = solve_with_trace(problem, replace(cfg, diagnostics=True))
    assert normal.status == trace.solution.status == "converged"
    assert normal.steps_run == trace.solution.steps_run == 9
    assert normal.receipt.receipt_hash == trace.solution.receipt.receipt_hash
    diag = trace.solution.diagnostics
    assert diag.per_step_flips == (0, 0, 0, 2, 0, 0, 0, 0, 0)
    assert diag.touched_nnz == 4
    assert diag.computed_field_rows == (0 if incremental else 2)
    np.testing.assert_array_equal(trace.h[2:4, 0, 0], [3.0, 3.0])
    np.testing.assert_array_equal(trace.h[2:4, 3, 0], [4.0, 2.0])
    np.testing.assert_array_equal(trace.skip[2:5, [0, 3], 0], [[1, 1], [0, 0], [1, 1]])
    np.testing.assert_array_equal(normal.values, [[1, -1, -1, 1, 1]])


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("incremental,freeze", ENABLED)
def test_cpu_operator_compiled_budget_nonfinite_before_clamp(storage, incremental, freeze):
    problem = _problem([[0.0, 0.5], [0.5, 0.0]], [1.0, 1.0], storage)
    cfg = _config(storage, incremental, freeze, dtype="float32", dt=1e20, x0=[0.5, 0.5])
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(sb.NonFiniteError):
        sb.solve(problem, cfg)


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("incremental,freeze", ENABLED)
def test_cpu_operator_compiled_budget_nonfinite_after_last_flip(storage, incremental, freeze):
    # Spin 0 remains positive for 128 steps. At step 129 it flips; the other
    # spin's field goes from -2**127 to -2**128 and must fail, even without
    # another integration step to read that field.
    weight = 2.0**126
    problem = _problem([[0.0, weight], [weight, 0.0]], [0.0, -3 * weight], storage)
    cfg = _config(
        storage, incremental, freeze, dtype="float32", dt=0.0068, c0=1 / weight,
        x0=[0.5, -1.0], init_range=2.0**-60,
    )
    stop = sb.EarlyStopConfig(sampling_period=64, patience=1)
    prior = solve_with_trace(problem, replace(cfg, early_stop=stop), step_window=(127, 128))
    assert prior.solution.status == "converged" and prior.solution.steps_run == 128
    assert 0 < prior.x[-1, 0, 0] < 0.01
    next_position = prior.x[-1, 0, 0] + (prior.y[-1, 0, 0] - cfg.dt) * cfg.dt
    assert next_position < 0
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(sb.NonFiniteError):
        sb.solve(problem, cfg)
