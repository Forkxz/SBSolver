"""Black-box parity and isolation checks for fixed-budget sparse GPU dSB."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


pytestmark = [pytest.mark.gpu, H.requires_torch]

MODES = [
    pytest.param(True, False, id="incremental"),
    pytest.param(False, True, id="freeze"),
    pytest.param(True, True, id="both"),
]


def _config(incremental, freeze, **overrides):
    fields = dict(
        variant="dsb", storage="sparse", device="gpu", dtype="float32",
        n_steps=133, dt=0.25, seed=8, return_all=True,
        incremental=incremental, freeze_wall_spins=freeze,
    )
    fields.update(overrides)
    return sb.SolverConfig(**fields)


def _assert_terminal(actual, trace, problem, cfg):
    observed = trace.solution
    assert actual.status == observed.status == "max_steps"
    assert actual.steps_run == observed.steps_run == cfg.n_steps
    assert actual.diagnostics is None
    np.testing.assert_array_equal(actual.values, trace.u[-1].T)
    np.testing.assert_array_equal(actual.values, observed.values)
    np.testing.assert_allclose(actual.batch_energies, observed.batch_energies, rtol=0, atol=1e-6)
    spins = problem.to_spins(actual.values[actual.best_index or 0])
    expected = H.canonical_energy(problem.J, problem.h, spins)
    assert actual.energy == pytest.approx(expected, abs=1e-6, rel=0)
    assert actual.energy_original == pytest.approx(expected + problem.offset, abs=1e-6, rel=0)
    assert actual.receipt.receipt_hash == observed.receipt.receipt_hash
    assert actual.receipt.device == "gpu"


def _discrete_graph(offsets, bias_shift):
    # 37 spins and 148 directed entries: equal-size regular CSR graphs with
    # different neighborhoods and all four Gset-style signed weights.
    n = 37
    rows = np.tile(np.arange(n), len(offsets))
    cols = np.concatenate([(np.arange(n) + offset) % n for offset in offsets])
    weights = np.resize([0.5, -1.0, -0.5, 1.0], rows.size)
    J = sparse.csr_array(
        (np.tile(weights, 2), (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n),
    )
    bias = (np.arange(n) % 7 - 3) * 0.5 + bias_shift
    return sb.Problem.from_ising(J, bias, offset=1.25)


@pytest.mark.parametrize("incremental,freeze", MODES)
@pytest.mark.parametrize(
    "dtype,n_steps,batch_size",
    [("float32", 133, 3), ("float64", 134, 3), ("float32", 134, 1), ("float64", 133, 1)],
)
def test_gpu_events_alternating_inputs(incremental, freeze, dtype, n_steps, batch_size):
    H.require_cuda()
    first = _discrete_graph((1, 3), 0.0)
    second = _discrete_graph((2, 7), 0.5)
    cfg = _config(incremental, freeze, dtype=dtype, n_steps=n_steps, batch_size=batch_size)
    other_cfg = replace(cfg, seed=29)

    # Interleave ordinary calls without traced calls in between, so if the
    # execution workspace is reused it has to accept a changed graph and seed.
    results = [sb.solve(problem, config) for problem, config in (
        (first, cfg), (second, other_cfg), (first, cfg), (second, other_cfg),
    )]
    assert not np.array_equal(results[0].values, results[1].values)
    for index, problem, config in [(0, first, cfg), (1, second, other_cfg)]:
        trace = solve_with_trace(
            problem, replace(config, diagnostics=True), step_window=(n_steps - 1, n_steps),
        )
        assert sum(trace.solution.diagnostics.per_step_flips) > 0
        _assert_terminal(results[index], trace, problem, config)
        _assert_terminal(results[index + 2], trace, problem, config)


@pytest.mark.parametrize("incremental,freeze", MODES)
def test_gpu_events_nonuniform_high_degree_csr_reuse(incremental, freeze):
    H.require_cuda()
    n = 2049
    vertices = np.arange(n)
    # 50 neighbors per vertex, plus selectively placed longer edges. Both
    # traversal and cached reads must handle incomplete tiles on many rows.
    sources = [vertices] * 25 + [vertices[::stride] for stride in range(2, 9)]
    rows = np.concatenate(sources)
    cols = np.concatenate([(source + step) % n for step, source in enumerate(sources, start=1)])
    weights = np.resize([0.5, -1.0, -0.5, 1.0], rows.size)
    J = sparse.csr_array(
        (np.tile(weights, 2), (np.r_[rows, cols], np.r_[cols, rows])), shape=(n, n),
    )
    degree = np.diff(J.indptr)
    assert J.nnz > 100_000 and 32 <= degree.min() < degree.max() <= 64
    bias = (vertices % 7 - 3) / 2
    original = sb.Problem.from_ising(J, bias)
    same_csr_new_bias = sb.Problem.from_ising(J.copy(), bias + 2.0)
    changed_weights = sb.Problem.from_ising(-J, bias)
    cfg = _config(incremental, freeze, c0=1 / 32)

    # The matching CSR is a distinct object. Reusing its encoding must not
    # reuse the old bias or field. Changing only the edge signs must also
    # replace the previously encoded weights.
    initial = sb.solve(original, cfg)
    bias_result = sb.solve(same_csr_new_bias, cfg)
    weight_result = sb.solve(changed_weights, cfg)
    repeat = sb.solve(original, cfg)
    for problem, actual in [
        (original, initial), (same_csr_new_bias, bias_result), (changed_weights, weight_result),
    ]:
        trace = solve_with_trace(
            problem, replace(cfg, diagnostics=True), step_window=(cfg.n_steps - 1, cfg.n_steps),
        )
        assert trace.solution.diagnostics.touched_nnz > degree.max()
        _assert_terminal(actual, trace, problem, cfg)
    assert not np.array_equal(initial.values, bias_result.values)
    assert not np.array_equal(initial.values, weight_result.values)
    np.testing.assert_array_equal(initial.values, repeat.values)
    assert initial.receipt.receipt_hash == repeat.receipt.receipt_hash


@pytest.mark.parametrize("incremental", [False, True])
def test_gpu_events_cancellation_and_wake_are_batch_local(incremental):
    H.require_cuda()
    # Source spins 1 and 2 simultaneously flip in opposite directions in
    # column 0. Sink 0 must wake despite no net field change. In column 1 the
    # field really changes, so failing to wake would leave the wrong spin.
    # Spin 3 has an empty row; spin 4 is connected by a stored zero only.
    J = sparse.csr_array(
        ([1.0, 1.0, 1.0, 0.0, 1.0, 0.0], ([0, 0, 1, 1, 2, 4], [1, 2, 0, 4, 0, 1])),
        shape=(5, 5),
    )
    problem = sb.Problem.from_ising(J, [-0.5, -1.0, 3.0, 4.0, 4.0])
    x0 = [[-1.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    cfg = _config(incremental, True, c0=2.0, init_range=2.0**-60, batch_size=2, x0=x0)
    fast = sb.solve(problem, cfg)
    trace = solve_with_trace(problem, replace(cfg, diagnostics=True))
    _assert_terminal(fast, trace, problem, cfg)
    np.testing.assert_array_equal(trace.u[1:3, 1:3, 0], [[1, -1], [-1, 1]])
    np.testing.assert_array_equal(trace.h[1:3, 0, 0], [-0.5, -0.5])
    np.testing.assert_array_equal(trace.skip[1:3, 0, 0], [1, 0])
    assert np.any(trace.u[:, 0, 1] < 0)
    np.testing.assert_array_equal(trace.skip[2, 3:, :], 1)


@pytest.mark.parametrize("incremental,freeze", MODES)
@pytest.mark.parametrize("edge_case", ["continuous", "near_symmetric", "packed_limit", "packed_overflow"])
def test_gpu_events_preserve_weight_and_range_boundaries(incremental, freeze, edge_case):
    H.require_cuda()
    if edge_case in {"continuous", "near_symmetric"}:
        # Source 1 flips to positive; rounding its continuous weight to
        # the nearest half changes the subsequent field's sign at spin 0.
        incoming, outgoing = (0.46, 0.46) if edge_case == "continuous" else (0.5, 0.5 + 2**-50)
        J = sparse.csr_array([[0.0, incoming], [outgoing, 0.0]])
        problem = sb.Problem.from_ising(J, [-0.47, 4.0])
        cfg = _config(incremental, freeze, dtype="float64", dt=0.3125, c0=1.0,
                      init_range=2.0**-60, x0=[0.0, -0.4])
    else:
        # The two flips send same-direction messages to the center on the
        # same step. Twice the sum of the incident weights is 32767 or 32768.
        left, right = 8192.0, 8191.5 if edge_case == "packed_limit" else 8192.0
        J = sparse.csr_array([[0.0, left, right], [left, 0.0, 0.0], [right, 0.0, 0.0]])
        problem = sb.Problem.from_ising(J, [0.0, 3 * left, 3 * right])
        cfg = _config(incremental, freeze, dt=0.5, c0=1 / 8192,
                      init_range=2.0**-60, x0=[0.0, -0.25, -0.25])
    fast = sb.solve(problem, cfg)
    trace = solve_with_trace(problem, replace(cfg, diagnostics=True))
    _assert_terminal(fast, trace, problem, cfg)
    if edge_case == "continuous":
        np.testing.assert_array_equal(trace.u[-1, :, 0], [-1, 1])
    elif edge_case == "near_symmetric" and incremental:
        flipped = np.flatnonzero(trace.u[:, 1, 0] > 0)[0]
        assert trace.h[flipped, 0, 0] == -incoming + 2 * outgoing - 0.47
    elif edge_case.startswith("packed"):
        np.testing.assert_array_equal(trace.u[0, :, 0], [-1, 1, 1])
        np.testing.assert_array_equal(trace.u[-1, :, 0], [1, 1, 1])


@pytest.mark.parametrize("incremental,freeze", MODES)
def test_gpu_events_nonfinite_before_wall_mask(incremental, freeze):
    H.require_cuda()
    J = sparse.csr_array([[0.0, 0.5], [0.5, 0.0]])
    problem = sb.Problem.from_ising(J, [1.0, 1.0])
    cfg = _config(incremental, freeze, dt=1e20, c0=1.0, x0=[0.5, 0.5])
    with pytest.raises(sb.NonFiniteError):
        sb.solve(problem, cfg)
    with pytest.raises(sb.NonFiniteError):
        solve_with_trace(problem, cfg)
