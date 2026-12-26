"""CUDA FP32 defaults, numerical policy, and odd-shaped execution paths."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb
from sbsolver._trace import solve_with_trace


pytestmark = [pytest.mark.gpu, H.requires_torch]


def _weighted_graph(n):
    J = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)
    cols = (rows + 1) % n
    J[rows, cols] = J[cols, rows] = np.resize([0.53131, -0.31979, 0.24713, -0.77191], n)
    rows = np.arange(0, n, 3)
    cols = (rows + 7) % n
    J[rows, cols] = J[cols, rows] = -0.12917
    h = np.linspace(-0.337, 0.426, n, dtype=np.float32)
    return J, h


def _problem(storage, J, h):
    return sb.Problem.from_ising(H.to_csr(J) if storage == "sparse" else J, h)


def _assert_scores(result, J, h):
    assert result.values.shape[1] == J.shape[0]
    assert np.all(np.isin(result.values, (-1, 1)))
    expected = np.array([H.canonical_energy(J, h, row) for row in result.values])
    np.testing.assert_allclose(result.batch_energies, expected, rtol=0, atol=1e-6)
    assert result.energy == pytest.approx(expected.min(), rel=0, abs=1e-6)
    assert expected[result.best_index] == pytest.approx(expected.min(), rel=0, abs=1e-6)


def _assert_replay(actual, expected):
    np.testing.assert_array_equal(actual.values, expected.values)
    np.testing.assert_array_equal(actual.batch_energies, expected.batch_energies)
    assert (actual.status, actual.steps_run, actual.best_index) == (
        expected.status, expected.steps_run, expected.best_index,
    )
    assert actual.receipt.to_json() == expected.receipt.to_json()


def _matmul_policy(torch):
    backend = torch.backends.cuda.matmul
    if hasattr(backend, "fp32_precision"):
        return backend, "fp32_precision", "ieee", "tf32"
    return backend, "allow_tf32", False, True


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_strict_fp32_one_step_field_and_state_not_affected_by_pytorch_policy(storage):
    H.require_cuda()
    J, h = _weighted_graph(67)
    problem = _problem(storage, J, h)
    cfg = sb.SolverConfig(
        "dsb", storage, "gpu", tf32=False, batch_size=3, n_steps=1,
        dt=0.25, c0=0.75, init_range=0.75, seed=23, return_all=True,
    )
    initial = [H.reference_initial_state(cfg.seed, b, len(h), cfg.init_range) for b in range(3)]
    x0 = np.column_stack([x for x, _ in initial]).astype(np.float32).astype(np.float64)
    y0 = np.column_stack([y for _, y in initial]).astype(np.float32).astype(np.float64)
    field = J.astype(np.float64) @ H.sgni(x0) + h[:, None]
    y = y0 + cfg.c0 * cfg.dt * field  # n_steps=1 -> pump equals delta
    x = x0 + cfg.dt * y
    outside = np.abs(x) > 1
    x[outside] = H.sgni(x[outside])
    y[outside] = 0
    field_after = J.astype(np.float64) @ H.sgni(x) + h[:, None]

    math_policy, attr, _, allow = _matmul_policy(H.torch_module())
    previous = getattr(math_policy, attr)
    try:
        setattr(math_policy, attr, allow)
        trace = solve_with_trace(problem, cfg)
        assert getattr(math_policy, attr) == allow
    finally:
        setattr(math_policy, attr, previous)

    assert trace.solution.receipt.tf32 is False
    np.testing.assert_allclose(trace.h[0], field_after, rtol=0, atol=1e-5)
    np.testing.assert_allclose(trace.x[0], x, rtol=0, atol=1e-5)
    np.testing.assert_allclose(trace.y[0], y, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(trace.solution.values, H.sgni(x).T)
    _assert_scores(trace.solution, J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_default_and_strict_graph_replay_preserve_final_tail_and_policy(storage):
    H.require_cuda()
    n, batch_size, n_steps = 67, 5, 133
    J, h = _weighted_graph(n)
    # A nearly decoupled marker with this bias crosses zero only on the final
    # step. A graph that drops its tail can report 133 but return the wrong spin.
    J[-1] = J[:, -1] = 0.0
    J[-1, 0] = J[0, -1] = 2**-12
    h[-1] = -1.3046
    x0 = np.linspace(-0.5, 0.5, n)[:, None] * np.linspace(0.5, 1.0, batch_size)
    x0[-1] = 0.25
    problem = _problem(storage, J, h)
    default = sb.SolverConfig(
        "bsb", storage, "gpu", batch_size=batch_size, x0=x0, init_range=2**-20,
        n_steps=n_steps, c0=0.75, dt=0.005, seed=17, return_all=True,
    )
    strict = dataclasses.replace(default, tf32=False)
    explicit = dataclasses.replace(default, tf32=True)
    math_policy, attr, ieee, allow = _matmul_policy(H.torch_module())
    previous = getattr(math_policy, attr)
    try:
        # Keep the ambient setting opposite to the requested setting. Check
        # graph capture and replay without allowing a trace to reset a cache.
        setattr(math_policy, attr, ieee)
        default_run = sb.solve(problem, default)
        assert getattr(math_policy, attr) == ieee
        setattr(math_policy, attr, allow)
        strict_run = sb.solve(problem, strict)
        assert getattr(math_policy, attr) == allow
        setattr(math_policy, attr, ieee)
        _assert_replay(sb.solve(problem, explicit), default_run)
        assert getattr(math_policy, attr) == ieee
        setattr(math_policy, attr, allow)
        _assert_replay(sb.solve(problem, strict), strict_run)
        assert getattr(math_policy, attr) == allow
    finally:
        setattr(math_policy, attr, previous)

    assert default_run.receipt.config_execution_hash != strict_run.receipt.config_execution_hash
    assert default_run.receipt.receipt_hash != strict_run.receipt.receipt_hash
    for cfg, result in ((default, default_run), (strict, strict_run)):
        trace = solve_with_trace(problem, cfg, step_window=(n_steps - 2, n_steps))
        _assert_replay(trace.solution, result)
        assert (result.status, result.steps_run) == ("max_steps", n_steps)
        assert result.receipt.tf32 is cfg.tf32
        assert result.receipt.compute_dtype == "float32"
        assert result.receipt.padding_width == 0
        assert result.receipt.operator in (
            {"dense_gpu_addmm"} if storage == "dense" else {"sparse_gpu_csr", "sparse_gpu_fused"}
        )
        np.testing.assert_array_equal(trace.step_indices, [n_steps - 2, n_steps - 1])
        assert np.all(trace.x[0, -1] > 0) and np.all(trace.x[1, -1] < 0)
        np.testing.assert_array_equal(result.values, H.sgni(trace.x[-1]).T)
        _assert_scores(result, J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("variant", H.ALL_VARIANTS)
def test_odd_batch_strict_gpu_variants_match_independent_reference(storage, variant):
    H.require_cuda()
    J, h = _weighted_graph(67)
    cfg = sb.SolverConfig(
        variant, storage, "gpu", tf32=False, batch_size=3, n_steps=4,
        dt=0.0625, seed=23, init_range=0.8, return_all=True,
    )
    result = sb.solve(_problem(storage, J, h), cfg)
    expected = H.reference_solve(
        J, h, variant=variant, n_steps=cfg.n_steps, dt=cfg.dt,
        init_range=cfg.init_range, seed=cfg.seed, batch_size=cfg.batch_size,
    )
    np.testing.assert_array_equal(result.values, expected)
    _assert_scores(result, J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("tf32", [False, True], ids=["strict", "tf32"])
def test_odd_batched_sampled_run_honors_early_stop(storage, tf32):
    H.require_cuda()
    J, _ = _weighted_graph(67)
    h = np.resize([3.0, -2.5], len(J)).astype(np.float32)
    target = H.sgni(h)
    cfg = sb.SolverConfig(
        "hbsb", storage, "gpu", tf32=tf32, batch_size=5, n_steps=133,
        x0=target.astype(np.float64), init_range=2**-20, c0=1.0, dt=0.125,
        return_all=True, early_stop=sb.EarlyStopConfig(sampling_period=7, min_steps=7, patience=2),
    )
    problem = _problem(storage, J, h)
    result = sb.solve(problem, cfg)
    trace = solve_with_trace(problem, cfg)
    _assert_replay(result, trace.solution)
    assert result.status == "converged"
    assert 7 <= result.steps_run < cfg.n_steps
    assert result.steps_run % 7 == 0
    assert result.receipt.steps_run == result.steps_run
    np.testing.assert_array_equal(trace.step_indices, np.arange(result.steps_run))
    np.testing.assert_array_equal(result.values, np.broadcast_to(target, (cfg.batch_size, len(h))))
    _assert_scores(result, J, h)


@pytest.mark.parametrize("policy", [{}, {"tf32": False}], ids=["default-tf32", "strict-fp32"])
def test_dense_gpu_rescores_large_batch_on_original_fractional_inputs(policy):
    H.require_cuda()
    n, batch_size = 257, 33
    J = H.make_path(n, weight=0.315173, dtype=np.float32)
    J[:5, :5] = 0.0
    J[0, 1] = J[1, 0] = 0.5001
    J[0, 2] = J[2, 0] = 0.5002
    J[3, 4] = J[4, 3] = -1.242973
    h = np.linspace(-0.137231, 0.238191, n, dtype=np.float32)
    h[:5] = [0.0, 1e-5, 0.0, 0.0, 0.0]
    offset = 0.413721

    spins = np.ones((batch_size, n), dtype=np.int8)
    spins[np.arange(1, batch_size - 1), np.arange(6, batch_size + 4)] = -1
    spins[0, [2, 4]] = -1
    spins[-1, [1, 4]] = -1
    # The leading contenders trade two nearby couplings. Coarsening those
    # coefficients to 0.5 erases the original preference and lets the small
    # positive bias on spin 1 select the wrong winner instead.
    cfg = sb.SolverConfig(
        "bsb", "dense", "gpu", batch_size=batch_size, n_steps=1, dt=2**-8,
        x0=spins.T * 0.5, seed=19, return_all=True, **policy,
    )
    result = sb.solve(sb.Problem.from_ising(J, h, offset=offset), cfg)
    assert result.receipt.tf32 is policy.get("tf32", True)
    np.testing.assert_array_equal(result.values, spins)
    _assert_scores(result, J, h)
    assert result.best_index == batch_size - 1
    expected = H.canonical_energy(J, h, spins[-1])
    assert result.energy_original == pytest.approx(expected + offset, rel=0, abs=1e-6)


@pytest.mark.parametrize("isolated", [False, True], ids=["connected", "isolated-tail"])
def test_sparse_gpu_large_single_trajectory_refreshes_original_fractional_inputs(isolated):
    H.require_cuda()
    n = 100_003
    weights = np.resize(np.array([0.315173, -0.428137, 0.193711], dtype=np.float32), n - 1)
    changed_weights = np.resize(np.array([-0.231719, 0.401113, 0.273517], dtype=np.float32), n - 1)
    h = np.linspace(-0.219713, 0.307531, n, dtype=np.float32)
    probe = slice(n // 2, n // 2 + 32)
    h[probe] = 1.327159
    changed_h = h.copy()
    changed_h[probe] = -1.419731
    x0 = np.full(n, 0.5)
    x0[probe] = 0.025
    if isolated:
        weights[-2:] = changed_weights[-2:] = 0.0
        h[-2:] = changed_h[-2:] = [0.0, -0.0001377]
        # With this short time horizon the uncorrected positions retain their
        # initial signs. The isolated-vertex rule must explicitly fix both.
        x0[-2:] = [-0.55, 0.55]

    cfg = sb.SolverConfig(
        "bsb", "sparse", "gpu", dtype="float32", batch_size=1, n_steps=43,
        x0=x0, init_range=2**-20, c0=0.75, dt=0.015625, seed=17, return_all=True,
    )
    offset = 0.413721

    def make_problem(edge, bias):
        matrix = sp.csr_array(sp.diags([edge, edge], [-1, 1], shape=(n, n), format="csr"))
        matrix.eliminate_zeros()
        assert np.count_nonzero(np.diff(matrix.indptr) == 0) == (2 if isolated else 0)
        return sb.Problem.from_ising(matrix, bias, offset=offset)

    original = make_problem(weights, h)
    first = sb.solve(original, cfg)
    bias_changed = sb.solve(make_problem(weights, changed_h), cfg)
    both_changed = sb.solve(make_problem(changed_weights, changed_h), cfg)
    np.testing.assert_array_equal(first.values[0, probe], 1)
    np.testing.assert_array_equal(bias_changed.values[0, probe], -1)
    np.testing.assert_array_equal(both_changed.values[0, probe], -1)
    assert first.receipt.j_hash == bias_changed.receipt.j_hash != both_changed.receipt.j_hash
    assert first.receipt.h_hash != bias_changed.receipt.h_hash == both_changed.receipt.h_hash

    for result, edge, bias in (
        (first, weights, h), (bias_changed, weights, changed_h),
        (both_changed, changed_weights, changed_h),
    ):
        assert result.values.shape == (1, n)
        assert np.all(np.isin(result.values, (-1, 1)))
        assert (result.status, result.steps_run) == ("max_steps", cfg.n_steps)
        assert result.receipt.input_conversion == "none"
        assert result.receipt.operator in {"sparse_gpu_fused", "sparse_gpu_csr"}
        if isolated:
            np.testing.assert_array_equal(result.values[0, -2:], [1, -1])
        # Each undirected path edge contributes once. No sparse matvec or
        # backend scoring helper is shared with this original-coefficient oracle.
        s = result.values[0].astype(np.float64)
        expected = -np.dot(edge.astype(np.float64), s[:-1] * s[1:]) - np.dot(bias.astype(np.float64), s)
        assert result.energy == pytest.approx(expected, rel=0, abs=1e-6)
        assert result.energy_original == pytest.approx(expected + offset, rel=0, abs=1e-6)
        np.testing.assert_allclose(result.batch_energies, [expected], rtol=0, atol=1e-6)
    _assert_replay(sb.solve(original, cfg), first)
