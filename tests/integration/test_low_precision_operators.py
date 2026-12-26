"""Black-box checks of the precision and dSB contracts."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


LOW_DTYPES = ("float16", "int8")
OPTION_STATES = (
    pytest.param(False, False, id="off"),
    pytest.param(True, False, id="incremental"),
    pytest.param(False, True, id="freeze"),
    pytest.param(True, True, id="both"),
)


@pytest.fixture(params=[
    pytest.param(("dense", "cpu"), id="dense-cpu"),
    pytest.param(("sparse", "cpu"), id="sparse-cpu"),
    pytest.param(("dense", "gpu"), id="dense-gpu", marks=[pytest.mark.gpu, H.requires_torch]),
    pytest.param(("sparse", "gpu"), id="sparse-gpu", marks=[pytest.mark.gpu, H.requires_torch]),
])
def backend(request):
    storage, device = request.param
    if device == "gpu":
        H.require_cuda()
    return storage, device


def _problem(backend, J, h=None, *, offset=0.0):
    storage, _ = backend
    matrix = sp.csr_array(J) if storage == "sparse" else J
    return sb.Problem.from_ising(matrix, h, offset=offset)


def _config(backend, dtype, **overrides):
    storage, device = backend
    params = dict(
        variant="dsb", storage=storage, device=device, dtype=dtype,
        n_steps=4, dt=0.125, c0=0.75, init_range=0.8, seed=17,
        return_all=True,
    )
    params.update(overrides)
    return sb.SolverConfig(**params)


def _half(values):
    """Round exactly once to binary16, returning float64 for oracle arithmetic."""
    return np.asarray(values, dtype=np.float16).astype(np.float64)


def _quantize(values, scale):
    return np.clip(np.rint(values / scale), -127, 127).astype(np.int64)


def _coefficients(J, dtype):
    if dtype == "float16":
        return _half(J), 1.0
    maximum = np.max(np.abs(J))
    scale = maximum / 127 if maximum else 1.0
    return _quantize(J, scale), scale


def _sign_field(packed, scale, h, u, dtype):
    # Sign operands are exact. The oracle accumulates in int64 to avoid
    # adopting a backend's accumulator width or event order.
    if dtype == "int8":
        coupling = (packed @ np.asarray(u, dtype=np.int64)) * scale
    else:
        coupling = _half(packed @ u)
    return _half(coupling + _half(h)[:, None])


def _assert_ising_batch(solution, J, h, offset=0.0):
    assert solution.values.dtype == np.int8
    assert np.all(np.isin(solution.values, (-1, 1)))
    expected = np.array([H.canonical_energy(J, h, row) for row in solution.values])
    np.testing.assert_allclose(solution.batch_energies, expected, atol=1e-6, rtol=0)
    best_energy = expected.min()
    best_index = solution.best_index if len(expected) > 1 else 0
    assert expected[best_index] == pytest.approx(best_energy, abs=1e-6, rel=0)
    assert solution.energy == pytest.approx(best_energy, abs=1e-6, rel=0)
    assert solution.energy_original == pytest.approx(best_energy + offset, abs=1e-6, rel=0)


def _assert_receipt(solution, config, n):
    receipt = solution.receipt
    assert (receipt.variant, receipt.storage, receipt.device, receipt.dtype) == (
        config.variant, config.storage, config.device, config.dtype,
    )
    assert receipt.compute_dtype == config.dtype
    assert not receipt.tf32
    assert (receipt.n_spins, receipt.batch_size, receipt.seed) == (n, config.batch_size, config.seed)
    assert receipt.steps_run == solution.steps_run
    assert receipt.steps_requested == config.n_steps
    assert receipt.incremental is config.incremental
    assert receipt.freeze_wall_spins is config.freeze_wall_spins
    assert receipt.input_conversion == "none"


def _assert_replay(a, b):
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.batch_energies, b.batch_energies)
    assert a.best_index == b.best_index
    assert (a.status, a.steps_run, a.energy, a.energy_original) == (
        b.status, b.steps_run, b.energy, b.energy_original,
    )
    assert a.receipt.to_json() == b.receipt.to_json()
    assert sb.RunReceipt.from_json(a.receipt.to_json()).receipt_hash == a.receipt.receipt_hash


def _weighted_path(n):
    J = np.zeros((n, n))
    edge = np.arange(n - 2)
    weights = np.resize([0.5313, -0.3197, 0.2471, -0.7719], n - 2)
    J[edge, edge + 1] = J[edge + 1, edge] = weights
    h = np.linspace(-0.237, 0.426, n)
    h[-1] = 0.0  # a structurally isolated, zero-field spin
    return J, h


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("variant", H.ALL_VARIANTS)
@pytest.mark.parametrize("batch_size", [1, 3])
def test_odd_sized_catalogue_matches_short_reference_and_replays(backend, dtype, variant, batch_size):
    n = 13
    J, h = _weighted_path(n)
    problem = _problem(backend, J, h, offset=0.613)
    # A short, well-conditioned trajectory is common across admissible
    # activation scales. Dedicated tests below distinguish packed arithmetic
    # and half state from a renamed full-precision implementation.
    cfg = _config(backend, dtype, variant=variant, batch_size=batch_size, c0="auto", dt=0.0625)
    want = H.reference_solve(
        J, h, variant=variant, n_steps=cfg.n_steps, dt=cfg.dt,
        init_range=cfg.init_range, seed=cfg.seed, batch_size=batch_size,
    )
    want[:, -1] = 1
    answer = sb.solve(problem, cfg)
    assert answer.status == "max_steps"
    assert answer.steps_run == cfg.n_steps
    assert answer.values.shape == (batch_size, n)
    np.testing.assert_array_equal(answer.values, want)
    _assert_ising_batch(answer, J, h, offset=0.613)
    _assert_receipt(answer, cfg, n)
    _assert_replay(answer, sb.solve(problem, cfg))


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize(("incremental", "freeze"), OPTION_STATES)
def test_dsb_packed_fields_and_half_state(backend, dtype, incremental, freeze):
    J, h = _weighted_path(13)
    cfg = _config(
        backend, dtype, batch_size=3, n_steps=8, dt=0.125,
        incremental=incremental, freeze_wall_spins=freeze, diagnostics=True,
        sparse_layout="rcm" if backend[0] == "sparse" else "csr",
    )
    problem = _problem(backend, J, h)
    trace = solve_with_trace(problem, cfg)
    _assert_receipt(trace.solution, cfg, 13)
    _assert_ising_batch(trace.solution, J, h)
    np.testing.assert_array_equal(trace.step_indices, np.arange(cfg.n_steps))
    np.testing.assert_array_equal(trace.spin_indices, np.arange(13))
    assert trace.x.shape == trace.y.shape == trace.h.shape == (cfg.n_steps, 13, 3)
    for values in (trace.x, trace.y, trace.h):
        assert np.isfinite(values).all()
        np.testing.assert_array_equal(values, _half(values))
        assert np.any(values != 0)
    np.testing.assert_array_equal(trace.u, H.sgni(trace.x))
    assert np.max(np.abs(trace.x)) <= 1.0

    packed, scale = _coefficients(J, dtype)
    post_step_field = np.stack([_sign_field(packed, scale, h, u, dtype) for u in trace.u])
    uncompressed = _half(np.einsum("ij,sjb->sib", J, trace.u) + h[None, :, None])
    assert np.max(np.abs(post_step_field - uncompressed)) > (0.001 if dtype == "int8" else 0)
    if dtype == "int8":
        np.testing.assert_array_equal(trace.h, post_step_field)
    else:
        # FP16 resident fields can accumulate error when adding flip deltas;
        # the contract's row-scaled tolerance is not based on the total field
        # (which can be small due to cancellation).
        row_scale = np.maximum(1, np.sum(np.abs(J), axis=1) + np.abs(h))
        assert np.max(np.abs(trace.h - post_step_field) / row_scale[None, :, None]) <= 0.002

    initial = [H.reference_initial_state(cfg.seed, t, 13, cfg.init_range) for t in range(3)]
    x0 = _half(np.column_stack([x for x, _ in initial]))
    y0 = _half(np.column_stack([y for _, y in initial]))
    first_field = _sign_field(packed, scale, h, H.sgni(x0), dtype)
    first_y = y0 + (-(1 - 1 / cfg.n_steps) * x0 + cfg.c0 * first_field) * cfg.dt
    first_x = x0 + cfg.dt * first_y
    assert np.max(np.abs(first_x)) < 1.0
    # Allow a final half-ULP layout difference from rounding a fused field or
    # intermediate. The separate first-step witness below has exact operands.
    np.testing.assert_allclose(trace.y[0], _half(first_y), atol=0.0005, rtol=0)
    x_with_committed_y = x0 + cfg.dt * _half(first_y)
    x_error = np.minimum(abs(trace.x[0] - _half(first_x)), abs(trace.x[0] - _half(x_with_committed_y)))
    assert np.max(x_error) <= 0.0005

    diag = trace.solution.diagnostics
    assert diag.initial_full_field_computed is (incremental or freeze)
    previous_u = np.concatenate([H.sgni(x0)[None, :, :], trace.u[:-1]], axis=0)
    flips = trace.u != previous_u
    np.testing.assert_array_equal(diag.per_step_flips, flips.sum(axis=(1, 2)))
    assert sum(diag.per_step_flips) > 0
    if incremental:
        assert diag.computed_field_rows == 0
    if incremental or freeze:
        degrees = np.count_nonzero(packed, axis=1)
        assert diag.touched_nnz == np.sum(flips * degrees[None, :, None])
    else:
        assert diag.touched_nnz == 0
        assert diag.computed_field_rows == 13 * cfg.n_steps
    if not freeze:
        assert diag.skipped_spins == 0
        assert not trace.skip.any()
    else:
        # End-of-step flags skip entries on the next step, not on the step
        # that produced them. Each (spin, trajectory) entry counts separately.
        assert diag.skipped_spins == np.count_nonzero(trace.skip[:-1])

    replay = solve_with_trace(problem, cfg)
    _assert_replay(trace.solution, replay.solution)
    for field in ("x", "y", "u", "h", "skip"):
        np.testing.assert_array_equal(getattr(trace, field), getattr(replay, field))
    _assert_replay(trace.solution, sb.solve(problem, dataclasses.replace(cfg, diagnostics=False)))


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("n_steps", [1, 2])
def test_steps_use_rounded_x_and_y_not_a_rounded_view_of_wide_state(backend, dtype, n_steps):
    J = H.make_path(5)
    h = np.array([0.125, 0.0, 0.0, 0.0, 0.0])
    cfg = _config(backend, dtype, n_steps=n_steps, c0=1.0, dt=0.125, seed=3, init_range=0.75)
    x0, y0 = H.reference_initial_state(cfg.seed, 0, len(h), cfg.init_range)
    field = float(H.sgni(x0[1]) + h[0])  # one unit-weight edge, exact in both modes
    x, y = float(_half(x0[0])), float(_half(y0[0]))
    x_shadow, y_shadow = (float(x0[0]), float(y0[0])) if n_steps == 1 else (x, y)
    expected = []
    shadow = []
    for step in range(1, n_steps + 1):
        restoring = 1 - step / n_steps
        y_shadow += (field - restoring * x_shadow) * cfg.dt
        x_shadow += y_shadow * cfg.dt
        y_raw = y + (field - restoring * x) * cfg.dt
        y = float(_half(y_raw))
        # This witness is independent of keeping the unrounded register
        # momentum for the subsequent position update within the same step.
        assert _half(x + y * cfg.dt) == _half(x + y_raw * cfg.dt)
        x = float(_half(x + y * cfg.dt))
        expected.append((x, y))
        shadow.append((_half(x_shadow), _half(y_shadow)))
    assert expected[-1] != shadow[-1]

    trace = solve_with_trace(_problem(backend, J, h), cfg, spin_indices=[0, 1])
    assert np.all(trace.u[:, 1, 0] == 1)  # the tracked row's only neighbor stays positive
    np.testing.assert_array_equal(np.column_stack((trace.x[:, 0, 0], trace.y[:, 0, 0])), expected)


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("incremental", [False, True])
def test_cancelling_flips_wake_frozen_neighbor_but_packed_zero_does_not(backend, dtype, incremental):
    J = np.zeros((7, 7))
    J[0, 1:3] = J[1:3, 0] = 0.5313
    J[1, 3] = J[3, 1] = 2**-30  # real edge, zero packed weight in both modes
    J[4, 5] = J[5, 4] = -0.3197
    h = np.array([2.0, 8.0, -8.0, 2.0, 0.1, -0.1, 0.0])
    x0 = np.array([1.0, -0.125, 0.125, 1.0, 0.25, -0.25, -0.3])
    cfg = _config(
        backend, dtype, batch_size=3, x0=np.repeat(x0[:, None], 3, axis=1),
        init_range=2**-30, c0=1.0, dt=0.25,
        incremental=incremental, freeze_wall_spins=True, diagnostics=True,
    )
    trace = solve_with_trace(_problem(backend, J, h), cfg)
    np.testing.assert_array_equal(trace.u[0, 1:3, 0], [1, -1])
    assert trace.h[0, 0, 0] == 2.0  # +2w and -2w cancel exactly
    assert trace.x[0, 0, 0] == trace.x[0, 3, 0] == 1.0
    assert trace.y[0, 0, 0] == trace.y[0, 3, 0] == 0.0
    assert trace.skip[0, 0, 0] == 0  # real incident flips must clear the skip flag
    assert trace.skip[0, 3, 0] == 1  # packed-zero edge must not dirty or wake this row
    assert trace.skip[1, 0, 0] == 1  # can skip again after observing a new clamp
    diag = trace.solution.diagnostics
    assert diag.per_step_flips == (2 * cfg.batch_size, 0, 0, 0)
    assert diag.touched_nnz == 2 * cfg.batch_size
    previous_skips = trace.skip[:-1]
    assert diag.skipped_spins == np.count_nonzero(previous_skips)
    assert diag.skipped_spins > np.count_nonzero(np.any(previous_skips, axis=2)) > 0


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_original_energy_breaks_a_tie_created_by_packing(backend, dtype):
    J = np.zeros((5, 5))
    J[0, 1] = J[1, 0] = 0.5001
    J[0, 2] = J[2, 0] = 0.5002
    J[3, 4] = J[4, 3] = -1.2
    h = np.zeros(5)
    spins = np.array([[1, 1, -1, 1, -1], [1, -1, 1, 1, -1]], dtype=np.int8)
    packed, _ = _coefficients(J, dtype)
    assert packed[0, 1] == packed[0, 2]
    cfg = _config(backend, dtype, batch_size=2, x0=spins.T * 0.5, dt=2**-8, n_steps=1)
    source_storage = "sparse" if backend[0] == "dense" else "dense"
    problem = _problem((source_storage, backend[1]), J, h, offset=0.23)
    result = sb.solve(problem, cfg)
    assert result.receipt.input_conversion == f"{source_storage}_to_{backend[0]}"
    np.testing.assert_array_equal(result.values, spins)
    _assert_ising_batch(result, J, h, offset=0.23)
    assert result.best_index == 1
    best_only = sb.solve(problem, dataclasses.replace(cfg, return_all=False))
    np.testing.assert_array_equal(best_only.values, spins[1])
    assert best_only.energy == result.energy


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_dense_gpu_large_batch_rescores_changed_fractional_inputs(dtype):
    H.require_cuda()
    n, batch_size = 257, 33
    J = H.make_path(n, weight=0.25)
    J[:5, :5] = 0.0
    J[0, 1] = J[1, 0] = 0.5001
    J[0, 2] = J[2, 0] = 0.5002
    J[3, 4] = J[4, 3] = -1.2
    changed_J = J.copy()
    changed_J[0, 1] = changed_J[1, 0] = 0.5002
    changed_J[0, 2] = changed_J[2, 0] = 0.5001
    h = np.zeros(n)
    h[5] = 0.12671
    changed_h = h.copy()
    changed_h[5] = 0.12672

    # Only the first and last trajectories satisfy the antiferromagnetic edge.
    # They trade one favored fractional edge and therefore trade the exact
    # winner, even though packing makes both coupling and bias inputs identical.
    spins = np.ones((batch_size, n), dtype=np.int8)
    spins[0, [2, 4]] = -1
    spins[-1, [1, 4]] = -1
    packed, scale = _coefficients(J, dtype)
    changed_packed, changed_scale = _coefficients(changed_J, dtype)
    np.testing.assert_array_equal(packed, changed_packed)
    np.testing.assert_array_equal(_half(h), _half(changed_h))
    assert scale == changed_scale

    backend = "dense", "gpu"
    cfg = _config(backend, dtype, batch_size=batch_size, x0=spins.T * 0.5, dt=2**-8, n_steps=1)
    problem = _problem(backend, J, h)
    first = sb.solve(problem, cfg)
    second = sb.solve(_problem(backend, changed_J, changed_h), cfg)
    for result in (first, second):
        np.testing.assert_array_equal(result.values, spins)
        _assert_receipt(result, cfg, n)
    _assert_ising_batch(first, J, h)
    _assert_ising_batch(second, changed_J, changed_h)
    assert first.best_index == batch_size - 1
    assert second.best_index == 0
    assert first.receipt.j_hash != second.receipt.j_hash
    assert first.receipt.h_hash != second.receipt.h_hash
    _assert_replay(first, sb.solve(problem, cfg))


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_asb_neither_clamps_state_nor_saturates_large_activation(backend, dtype):
    J = H.make_path(3)
    cfg = _config(
        backend, dtype, variant="asb", n_steps=2, dt=0.5, c0=1.0,
        init_range=2**-30, x0=[0.35, -2.0, 0.35], variant_params={"K": 0.01, "M": 1},
    )
    # At step 2, x[0] = 0.35 + 0.5*(-1.0 - 0.0877) < 0. Replacing
    # the -2.0 coupling operand with a wall/saturation value of -1 gives
    # x[0] > 0; this is therefore stronger than a mere ASB completion test.
    result = sb.solve(_problem(backend, J), cfg)
    np.testing.assert_array_equal(result.values, [[-1, -1, -1]])


@pytest.mark.parametrize("variant", ["asb", "bsb"])
def test_int8_activation_scale_is_independent_of_other_columns(backend, variant):
    n = 13
    J, _ = _weighted_path(n)
    small = np.linspace(-0.035, 0.035, n)
    peer = np.linspace(0.5, 1.0, n)
    x0 = np.column_stack((small, peer))
    changed_x0 = np.column_stack((small, 10 * peer))
    cfg = _config(
        backend, "int8", variant=variant, batch_size=2, x0=x0,
        init_range=2**-30, n_steps=4,
    )
    problem = _problem(backend, J)

    ordinary = solve_with_trace(problem, cfg)
    changed = solve_with_trace(problem, dataclasses.replace(cfg, x0=changed_x0))
    np.testing.assert_array_equal(ordinary.step_indices, np.arange(cfg.n_steps))
    np.testing.assert_array_equal(changed.step_indices, ordinary.step_indices)
    np.testing.assert_array_equal(changed.x[:, :, 0], ordinary.x[:, :, 0])
    np.testing.assert_array_equal(changed.y[:, :, 0], ordinary.y[:, :, 0])
    assert np.any(changed.x[:, :, 1] != ordinary.x[:, :, 1])
    assert np.any(ordinary.y[0, :, 0] != 0)  # the small column still participates in coupling
    np.testing.assert_array_equal(changed.solution.values[0], ordinary.solution.values[0])


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_very_long_pump_does_not_underflow_and_honors_early_stop(backend, dtype):
    J = np.zeros((5, 5))
    J[0, 1] = J[1, 0] = 0.5
    J[0, 2] = J[2, 0] = -0.5
    n_steps = 2**26
    cfg = _config(
        backend, dtype, n_steps=n_steps, c0=1 / n_steps, dt=256,
        init_range=2**-30, x0=np.full(5, 0.5), variant_params={"delta": 1 / n_steps},
        early_stop=sb.EarlyStopConfig(sampling_period=1, patience=1, min_steps=2),
        timeout_s=30,
    )
    trace = solve_with_trace(_problem(backend, J), cfg, step_window=(0, 2), spin_indices=[0])
    assert trace.solution.status == "converged"
    assert 2 <= trace.solution.steps_run < n_steps
    np.testing.assert_array_equal(trace.step_indices, [0, 1])
    # Couplings cancel and y0 rounds to zero. Pump at k=1 equals delta;
    # k=2 contributes (1/n_steps) * 0.5 * dt, which is representable.
    np.testing.assert_array_equal(trace.y[:, 0, 0], [0.0, 2**-19])


def test_int8_sign_field_accumulates_beyond_signed_int16(backend):
    n = 277
    J = H.make_star(n)
    cfg = _config(backend, "int8", n_steps=1, x0=np.full(n, 0.5), c0=2**-10)
    trace = solve_with_trace(_problem(backend, J), cfg, spin_indices=[0, n - 1])
    assert (n - 1) * 127 > np.iinfo(np.int16).max
    np.testing.assert_array_equal(trace.h[0, :, 0], [n - 1, 1.0])


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_zero_and_tiny_negative_initial_positions_have_positive_sign(backend, dtype):
    J = H.make_path(5)
    cfg = _config(
        backend, dtype, n_steps=1, x0=[0.0, -0.0, -(2**-26), 0.25, -0.25],
        init_range=2**-30, c0=2**-30, dt=2**-8,
    )
    trace = solve_with_trace(_problem(backend, J), cfg)
    np.testing.assert_array_equal(trace.x[0, :3, 0], np.zeros(3))
    np.testing.assert_array_equal(trace.u[0, :, 0], [1, 1, 1, 1, -1])


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("variant", ["tsb-lin", "tsb-log"])
def test_ternary_zero_is_not_promoted_to_the_positive_sign(backend, dtype, variant):
    J = np.zeros((5, 5))
    J[0, 1] = J[1, 0] = J[2, 3] = J[3, 2] = 0.5
    h = np.array([-0.25, 0.0, 0.0, 0.0, 0.0])
    cfg = _config(
        backend, dtype, variant=variant, n_steps=1, dt=0.5, c0=1.0,
        init_range=2**-30, x0=[0.03125, 0.0, -0.03125, 0.125, 0.5],
    )
    result = sb.solve(_problem(backend, J, h), cfg)
    # Spin 0 changes sign only if the zero neighbor remains inactive. Spin 2
    # changes sign only if its positive neighbor is mapped to +1, not +0.125.
    np.testing.assert_array_equal(result.values[0, [0, 2]], [-1, 1])


@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("source", ["bias", "position", "field", "momentum"])
def test_nonfinite_half_state_is_not_hidden_by_wall_or_returned_as_spins(backend, dtype, source):
    J = H.make_path(5)
    h = np.zeros(5)
    x0 = np.full(5, 0.5)
    dt = 0.125
    if source == "bias":
        h[2] = 1e6
    elif source == "position":
        x0[2] = 1e6
    elif source == "field":
        J *= 40000  # coefficients fit in half but a two-edge field does not
    else:
        dt = 2**20  # momentum overflows while the input and coupling field fit
    cfg = _config(backend, dtype, n_steps=1, dt=dt, c0=1.0, x0=x0)
    with pytest.raises(sb.NonFiniteError) as exc:
        sb.solve(_problem(backend, J, h), cfg)
    assert exc.value.message.strip()
    assert exc.value.remedy.strip()


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_low_precision_timeout_with_both_options_commits_only_valid_steps(backend, dtype):
    J, h = _weighted_path(13)
    cfg = _config(
        backend, dtype, n_steps=1000, batch_size=3, timeout_s=1e-9,
        incremental=True, freeze_wall_spins=True, diagnostics=True,
    )
    try:
        result = sb.solve(_problem(backend, J, h), cfg)
    except sb.SolveInterruptedError as exc:
        assert exc.message.strip()
        assert exc.remedy.strip()
    else:
        assert result.status == "timeout"
        assert 1 <= result.steps_run < cfg.n_steps
        _assert_receipt(result, cfg, 13)
        _assert_ising_batch(result, J, h)
        assert len(result.diagnostics.per_step_flips) == result.steps_run


@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_qubo_batch_rechecks_asymmetric_original_matrix_and_offset(backend, dtype):
    Q = np.array([
        [0.271, -0.438, 0.27, 0.0, 0.0],
        [0.119, 0.318, 0.0, -0.512, 0.0],
        [0.0, -0.654, 0.13, 0.625, 0.0],
        [0.0, 0.3, 0.0, -0.217, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.43],
    ])
    problem = sb.Problem.from_qubo(sp.csr_array(Q) if backend[0] == "sparse" else Q)
    cfg = _config(
        backend, dtype, batch_size=3, incremental=True, freeze_wall_spins=True,
        sparse_layout="rcm" if backend[0] == "sparse" else "csr",
    )
    result = sb.solve(problem, cfg)
    assert result.values.shape == (3, 5)
    assert np.all(np.isin(result.values, (0, 1)))
    assert np.all(result.values[:, 4] == 1)  # isolated variable's negative diagonal
    original = np.einsum("bi,ij,bj->b", result.values, Q, result.values)
    offset = 0.25 * (np.trace(Q) + Q.sum())
    assert result.receipt.offset == pytest.approx(offset, abs=1e-12, rel=0)
    np.testing.assert_allclose(result.batch_energies, original - offset, atol=1e-6, rtol=0)
    assert result.energy_original == pytest.approx(original.min(), abs=1e-6, rel=0)
    assert original[result.best_index] == pytest.approx(original.min(), abs=1e-6, rel=0)


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("options", [False, True], ids=["full", "incremental-freeze"])
def test_gpu_fixed_budget_replay_refreshes_graph_workspace_and_matches_trace(storage, dtype, options):
    H.require_cuda()
    backend = storage, "gpu"
    n = 257
    J, h = _weighted_path(n)
    changed_J = -2.3 * np.roll(J, (19, 19), axis=(0, 1))
    changed_h = 0.137 - 1.6 * h
    first = _problem(backend, J, h)
    second = _problem(backend, changed_J, changed_h)
    cfg = _config(
        backend, dtype, batch_size=17, n_steps=133,
        incremental=options, freeze_wall_spins=options,
    )
    changed_cfg = dataclasses.replace(cfg, seed=31)
    # Interleave the fixed-budget runs before tracing, so a traced execution
    # cannot invalidate and hide stale packed data or a stale graph workspace.
    first_result = sb.solve(first, cfg)
    second_result = sb.solve(second, changed_cfg)
    _assert_replay(first_result, sb.solve(first, cfg))
    _assert_replay(second_result, sb.solve(second, changed_cfg))
    assert not np.array_equal(first_result.values, second_result.values)
    cases = ((first, cfg, first_result, J, h), (second, changed_cfg, second_result, changed_J, changed_h))
    for problem, config, result, coupling, bias in cases:
        trace = solve_with_trace(problem, config, step_window=(cfg.n_steps - 1, cfg.n_steps))
        _assert_replay(result, trace.solution)
        active = np.any(coupling != 0, axis=1) | (bias != 0)
        np.testing.assert_array_equal(result.values[:, active], trace.u[-1, active, :].T)
        np.testing.assert_array_equal(trace.step_indices, [cfg.n_steps - 1])
        assert result.steps_run == cfg.n_steps
    _assert_ising_batch(first_result, J, h)
    _assert_ising_batch(second_result, changed_J, changed_h)


@pytest.mark.memory
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=[pytest.mark.gpu, H.requires_torch])])
@pytest.mark.parametrize("dtype", LOW_DTYPES)
@pytest.mark.parametrize("variant", ["dsb", "asb"])
def test_sparse_low_precision_never_densifies_on_batched_path(monkeypatch, device, dtype, variant):
    if device == "gpu":
        H.require_cuda()
    n = 257
    J, h = _weighted_path(n)
    backend = "sparse", device
    cfg = _config(
        backend, dtype, variant=variant, batch_size=17, sparse_layout="rcm",
        incremental=variant == "dsb", freeze_wall_spins=variant == "dsb",
    )
    initial = sb.solve(_problem(backend, J, h), cfg)
    H.forbid_densification(monkeypatch, n)
    if device == "gpu":
        def forbid_to_dense(*args, **kwargs):
            raise AssertionError("sparse low-precision solve attempted to call Tensor.to_dense")

        monkeypatch.setattr(H.torch_module().Tensor, "to_dense", forbid_to_dense)
    result = sb.solve(_problem(backend, J, h), cfg)
    _assert_replay(initial, result)
    _assert_ising_batch(result, J, h)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=[pytest.mark.gpu, H.requires_torch])])
@pytest.mark.parametrize("dtype", LOW_DTYPES)
def test_dense_budget_rejects_csr_before_materializing_matrix(monkeypatch, device, dtype):
    if device == "gpu":
        H.require_cuda()
    n = 257
    J = sp.csr_array(H.make_path(n))
    problem = sb.Problem.from_ising(J)
    cfg = _config(("dense", device), dtype, max_dense_bytes=1024, batch_size=3)
    H.forbid_densification(monkeypatch, n)
    with pytest.raises(sb.MemoryGuardError) as exc:
        sb.solve(problem, cfg)
    assert "sparse" in exc.value.remedy.lower()
