"""Black-box trajectory and boundary regressions for enabled sparse dSB modes."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


DEVICES = ["cpu", pytest.param("gpu", marks=[pytest.mark.gpu, H.requires_torch])]
MODES = [
    pytest.param(True, False, id="incremental"),
    pytest.param(False, True, id="freeze"),
    pytest.param(True, True, id="both"),
]


def _config(device, incremental, freeze, **overrides):
    fields = dict(
        variant="dsb",
        storage="sparse",
        device=device,
        dtype="float64",
        c0=1.0,
        dt=0.25,
        init_range=2.0**-60,
        n_steps=8,
        incremental=incremental,
        freeze_wall_spins=freeze,
    )
    fields.update(overrides)
    return sb.SolverConfig(**fields)


@pytest.fixture
def cancellation_problem():
    # In column 0, sources 1 and 2 both flip at step 3 with opposing
    # contributions to sink 0. The sink was asleep but must wake anyway.
    # Column 1 has no flips. Sink 3 has an empty row; sink 4 stores a zero
    # edge from source 1, which must not count as an incident or wake it.
    J = sparse.csr_array(
        (
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
            ([0, 0, 1, 1, 2, 4], [1, 2, 0, 4, 0, 1]),
        ),
        shape=(5, 5),
    )
    h = np.array([4.0, -3.0, 1.0, 4.0, 4.0])
    x0 = np.array([[15, 15], [13, -13], [-13, 13], [15, 15], [15, 15]]) / 16
    return sb.Problem.from_ising(J, h, offset=1.25), J.toarray(), h, x0


def _assert_trajectory(trace, J, bias, x0, cfg):
    # Recompute the entire field each step (test data only) rather than using
    # either option's field maintenance. Compute observations independently
    # of the numerical advancement and check every batch column separately.
    x = x0.copy()
    y = np.column_stack(
        [H.reference_initial_state(cfg.seed, b, len(x), cfg.init_range)[1] for b in range(cfg.batch_size)]
    )
    signs = H.sgni(x)
    skips = np.zeros(x.shape, dtype=bool)
    connections = J != 0
    tolerance = 8e-6 if cfg.dtype == "float32" else 1e-12
    flip_counts = []
    touched = computed = skipped = 0
    np.testing.assert_array_equal(trace.step_indices, np.arange(cfg.n_steps))
    for index in range(cfg.n_steps):
        field = J @ signs + bias[:, None]
        pump = (index + 1) / cfg.n_steps
        y_next = y + (-(1.0 - pump) * x + field) * cfg.dt
        x_next = x + y_next * cfg.dt
        outside = np.abs(x_next) > 1
        clamped = np.clip(x_next, -1, 1)
        signs_next = H.sgni(clamped)
        flips = signs_next != signs
        incidents = connections.T @ flips.astype(int)
        dirty = incidents != 0

        flip_counts.append(int(flips.sum()))
        touched += int(incidents.sum())
        if cfg.freeze_wall_spins:
            skipped += int(skips.sum())
            reclamped = outside & (x == clamped) & (y == 0)
            skips = (skips | reclamped) & ~dirty
            if not cfg.incremental:
                computed += int(dirty.sum())

        x, y, signs = clamped, np.where(outside, 0.0, y_next), signs_next
        np.testing.assert_allclose(trace.x[index], x, atol=tolerance, rtol=0)
        np.testing.assert_allclose(trace.y[index], y, atol=tolerance, rtol=0)
        np.testing.assert_allclose(trace.h[index], J @ signs + bias[:, None], atol=tolerance, rtol=0)
        np.testing.assert_array_equal(trace.u[index], signs)
        np.testing.assert_array_equal(trace.skip[index], skips)

    diag = trace.solution.diagnostics
    assert diag.initial_full_field_computed
    assert diag.per_step_flips == tuple(flip_counts)
    assert diag.touched_nnz == touched
    assert diag.computed_field_rows == computed
    assert diag.skipped_spins == skipped
    np.testing.assert_array_equal(trace.solution.values, signs.T)


@pytest.mark.parametrize(
    "device,n_steps",
    [("cpu", 8), ("cpu", 128), pytest.param("gpu", 8, marks=[pytest.mark.gpu, H.requires_torch])],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("incremental,freeze", MODES)
def test_sparse_operator_trajectory(
    cancellation_problem, device, n_steps, dtype, incremental, freeze
):
    if device == "gpu":
        H.require_cuda()
    problem, J, bias, x0 = cancellation_problem
    cfg = _config(
        device, incremental, freeze, dtype=dtype, n_steps=n_steps, x0=x0, batch_size=2,
        return_all=True, diagnostics=True,
    )
    trace = solve_with_trace(problem, cfg)
    _assert_trajectory(trace, J, bias, x0, cfg)
    assert trace.solution.diagnostics.per_step_flips[:3] == (0, 0, 2)
    assert trace.solution.diagnostics.touched_nnz == 2
    if freeze:
        np.testing.assert_array_equal(trace.skip[1:4, 0, :], [[1, 1], [0, 1], [1, 1]])
        np.testing.assert_array_equal(trace.skip[2, 3:, :], 1)
        np.testing.assert_array_equal(trace.h[1:3, 0, 0], 4.0)
        assert trace.solution.diagnostics.computed_field_rows == (0 if incremental else 1)

    cfg = replace(cfg, diagnostics=False)
    first = sb.solve(problem, cfg)
    assert first.status == "max_steps" and first.steps_run == n_steps
    assert first.diagnostics is None
    np.testing.assert_array_equal(first.values, trace.solution.values)
    energies = [H.canonical_energy(J, bias, spins) for spins in first.values]
    np.testing.assert_allclose(first.batch_energies, energies, atol=1e-6, rtol=0)
    assert first.energy == pytest.approx(min(energies), abs=1e-6, rel=0)
    assert first.energy_original == pytest.approx(min(energies) + 1.25, abs=1e-6, rel=0)
    assert first.receipt.receipt_hash == trace.solution.receipt.receipt_hash
    if device == "gpu":
        repeat = sb.solve(problem, cfg)
        np.testing.assert_array_equal(repeat.values, first.values)
        assert repeat.receipt.receipt_hash == first.receipt.receipt_hash


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("incremental,freeze", MODES)
def test_sparse_operator_gpu_fixed_budget_matches_stepwise_tail(dtype, incremental, freeze):
    H.require_cuda()
    # A signed ring with mixed biases keeps the three trajectories moving
    # through the replay budget. A sign changes on the final, odd tail step.
    J = sparse.csr_array([
        [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    ])
    bias = np.array([1.0, -2.0, 0.0, 1.0, 0.0, -1.0])
    x0 = np.array([[1, 12, -9], [-5, 9, 7], [9, 5, -1], [-11, -6, 9], [13, 8, -7], [12, -3, 10]]) / 16
    problem = sb.Problem.from_ising(J, bias, offset=1.25)
    cfg = _config(
        "gpu", incremental, freeze, dtype=dtype, n_steps=133, dt=0.5, c0=1 / 32,
        x0=x0, batch_size=3, return_all=True,
    )

    first = sb.solve(problem, cfg)
    repeat = sb.solve(problem, cfg)
    trace = solve_with_trace(
        problem, replace(cfg, diagnostics=True), step_window=(cfg.n_steps - 2, cfg.n_steps),
    )
    np.testing.assert_array_equal(trace.step_indices, [131, 132])
    assert np.any(trace.u[-2] != trace.u[-1])
    diag = trace.solution.diagnostics
    assert all(np.any(flips) for flips in np.array_split(diag.per_step_flips, 4))
    if freeze:
        assert diag.skipped_spins > 0

    for result in (first, repeat):
        assert result.status == "max_steps" and result.steps_run == cfg.n_steps
        assert result.diagnostics is None
        np.testing.assert_array_equal(result.values, trace.u[-1].T)
        np.testing.assert_array_equal(result.batch_energies, trace.solution.batch_energies)
        assert result.energy_original == trace.solution.energy_original
        assert result.receipt.receipt_hash == trace.solution.receipt.receipt_hash


@pytest.mark.gpu
@H.requires_torch
def test_sparse_operator_gpu_without_triton(cancellation_problem, monkeypatch):
    H.require_cuda()
    from sbsolver.backends import sparse_gpu

    monkeypatch.setattr(sparse_gpu, "fused_available", lambda: False)
    problem, J, bias, x0 = cancellation_problem
    cfg = _config(
        "gpu", True, True, dtype="float32", x0=x0, batch_size=2, return_all=True, diagnostics=True,
    )
    trace = solve_with_trace(problem, cfg)
    _assert_trajectory(trace, J, bias, x0, cfg)
    solution = sb.solve(problem, replace(cfg, diagnostics=False))
    np.testing.assert_array_equal(solution.values, trace.solution.values)
    assert solution.receipt.device == "gpu"
    assert solution.receipt.receipt_hash == trace.solution.receipt.receipt_hash


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("incremental,freeze", MODES)
def test_sparse_operator_exact_wall_and_zero_sign(device, incremental, freeze):
    if device == "gpu":
        H.require_cuda()
    problem = sb.Problem.from_ising(sparse.csr_array([[0.0, 1.0], [1.0, 0.0]]), [0.0, -2.0])
    cfg = _config(device, incremental, freeze, dt=0.5, n_steps=1, x0=[0.75, 0.25], diagnostics=True)
    trace = solve_with_trace(problem, cfg)
    # Positions are exactly +1 and 0; neither is a wall hit or a sign change.
    np.testing.assert_array_equal(trace.x[0, :, 0], [1.0, 0.0])
    np.testing.assert_array_equal(trace.y[0, :, 0], [0.5, -0.5])
    np.testing.assert_array_equal(trace.u[0, :, 0], [1, 1])
    np.testing.assert_array_equal(trace.skip[0, :, 0], [0, 0])
    assert trace.solution.diagnostics.per_step_flips == (0,)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("freeze", [False, True])
def test_sparse_operator_tolerance_symmetric_source_weight(device, freeze):
    if device == "gpu":
        H.require_cuda()
    perturbation = 2.0**-50
    J = sparse.csr_array([[0.0, 1.0], [1.0 + perturbation, 0.0]])
    problem = sb.Problem.from_ising(J, [0.25, -2.0])
    cfg = _config(device, True, freeze, n_steps=1, dt=0.5, x0=[0.5, 0.125])
    trace = solve_with_trace(problem, cfg)
    np.testing.assert_array_equal(trace.u[0, :, 0], [1, -1])
    # Incoming field starts with weight 1.0, but propagation uses the
    # flipped source's slightly different weight. These sums are binary exact.
    assert trace.h[0, 0, 0] == 1.25 - 2 * (1 + perturbation)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("incremental,freeze", MODES)
@pytest.mark.parametrize("failure", ["position_before_clamp", "field_after_final_step"])
def test_sparse_operator_nonfinite(cancellation_problem, device, incremental, freeze, failure):
    if device == "gpu":
        H.require_cuda()
    if failure == "position_before_clamp":
        problem, _, _, x0 = cancellation_problem
        overrides = dict(dt=1e20, x0=x0, batch_size=2)
    else:
        # Every initial field is representable; the last flip makes the second
        # spin's field -2**128, which cannot be returned as finite float32.
        weight = 2.0**126
        J = sparse.csr_array([[0.0, weight], [weight, 0.0]])
        problem = sb.Problem.from_ising(J, [0.0, -3 * weight])
        overrides = dict(c0=1 / weight, x0=[0.0, -0.5])
    cfg = _config(device, incremental, freeze, dtype="float32", n_steps=1, **overrides)
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(sb.NonFiniteError):
        sb.solve(problem, cfg)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("incremental,freeze", MODES)
def test_sparse_operator_stopping(cancellation_problem, device, incremental, freeze):
    if device == "gpu":
        H.require_cuda()
    problem, _, _, x0 = cancellation_problem
    cfg = _config(device, incremental, freeze, n_steps=8, x0=x0, batch_size=2, diagnostics=True)
    stop = sb.EarlyStopConfig(sampling_period=2, min_steps=2, patience=1)
    trace = solve_with_trace(problem, replace(cfg, early_stop=stop))
    assert trace.solution.status == "converged"
    # The flip changes one trajectory's energy between steps 2 and 4;
    # the other trajectory must not cause premature stopping at step 4.
    assert trace.solution.steps_run == 6
    assert trace.solution.receipt.steps_run == 6
    np.testing.assert_array_equal(trace.step_indices, np.arange(6))
    assert trace.solution.diagnostics.per_step_flips == (0, 0, 2, 0, 0, 0)

    try:
        timed = sb.solve(problem, replace(cfg, n_steps=10_000, timeout_s=1e-9))
    except sb.SolveInterruptedError:
        return  # The time budget may expire before the first completed step.
    assert timed.status == "timeout"
    assert 1 <= timed.steps_run < 10_000
    assert timed.receipt.steps_run == timed.steps_run
    assert len(timed.diagnostics.per_step_flips) == timed.steps_run
    assert np.isfinite(timed.energy_original)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("incremental,freeze", MODES)
def test_sparse_operator_degenerate_bias(device, incremental, freeze):
    if device == "gpu":
        H.require_cuda()
    problem = sb.Problem.from_ising(sparse.csr_array((3, 3)), [2.0, -3.0, 0.0], offset=0.5)
    solution = sb.solve(problem, _config(device, incremental, freeze))
    assert solution.status == "degenerate"
    np.testing.assert_array_equal(solution.values, [1, -1, 1])
    assert solution.energy_original == -4.5
    assert solution.receipt.incremental == incremental
    assert solution.receipt.freeze_wall_spins == freeze
