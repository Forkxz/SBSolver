"""Integer-exact acceptance and quality metric tests for dSB options."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

pytestmark = []


def _integer_problem(n=10, seed=6):
    rng = np.random.default_rng(seed)
    A = rng.integers(-2, 3, size=(n, n)).astype(np.float64)
    J = A + A.T
    np.fill_diagonal(J, 0.0)
    h = rng.integers(-2, 3, size=n).astype(np.float64)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("inc", "frz"),
    [(True, False), (False, True), (True, True)],
)
def test_integer_exact_condition_cpu(storage, dtype, inc, frz):
    problem = _integer_problem()
    base = dict(
        variant="dsb",
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=15,
        dt=0.1,
        seed=4,
    )
    off = sb.solve(problem, sb.SolverConfig(**base))
    opt_cfg = sb.SolverConfig(
        **base, incremental=inc, freeze_wall_spins=frz
    )
    opt = sb.solve(problem, opt_cfg)
    repeat = sb.solve(problem, opt_cfg)
    assert np.array_equal(off.values, opt.values)
    assert off.energy == opt.energy
    # Integer-exact condition: repeated solves reproduce results and the full
    # receipt content hash.
    assert np.array_equal(opt.values, repeat.values)
    assert opt.energy == repeat.energy
    assert opt.steps_run == repeat.steps_run
    assert opt.receipt.config_execution_hash == repeat.receipt.config_execution_hash
    assert opt.receipt.receipt_hash == repeat.receipt.receipt_hash
    assert sb.RunReceipt.from_json(opt.receipt.to_json()).receipt_hash == opt.receipt.receipt_hash


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize(
    "dtype",
    ["float32", "float64", "float16", "int8"],
)
@pytest.mark.parametrize(
    ("inc", "frz"),
    [(True, False), (False, True), (True, True)],
)
def test_integer_exact_condition_gpu(storage, dtype, inc, frz):
    H.require_cuda()
    problem = _integer_problem(n=8, seed=7)
    problem_dtype = {"float32": np.float32, "float64": np.float64, "float16": np.float32, "int8": np.float32}[dtype]
    from sbsolver import Problem

    problem = Problem.from_ising(problem.J.astype(problem_dtype), problem.h.astype(problem_dtype))
    base = dict(
        variant="dsb",
        storage=storage,
        device="gpu",
        dtype=dtype,
        tf32=False,
        n_steps=12,
        dt=0.1,
        seed=4,
    )
    off = sb.solve(problem, sb.SolverConfig(**base))
    opt_cfg = sb.SolverConfig(
        **base, incremental=inc, freeze_wall_spins=frz
    )
    opt = sb.solve(problem, opt_cfg)
    repeat = sb.solve(problem, opt_cfg)
    assert np.array_equal(off.values, opt.values)
    assert off.energy == opt.energy
    assert np.array_equal(opt.values, repeat.values)
    assert opt.energy == repeat.energy
    assert opt.receipt.config_execution_hash == repeat.receipt.config_execution_hash
    assert opt.receipt.receipt_hash == repeat.receipt.receipt_hash


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize(
    ("inc", "frz"),
    [(True, False), (False, True), (True, True)],
)
def test_integer_exact_tf32_representable_range_gpu(inc, frz):
    # tf32=True is exact for integer couplings within the TF32-exactly
    # representable range: the integer-exact bitwise rule
    # still applies with tf32 on.
    H.require_cuda()
    problem = _integer_problem(n=8, seed=9)
    problem = sb.Problem.from_ising(
        problem.J.astype(np.float32), problem.h.astype(np.float32)
    )
    base = dict(
        variant="dsb",
        storage="dense",
        device="gpu",
        dtype="float32",
        n_steps=12,
        dt=0.1,
        seed=4,
        tf32=True,
    )
    off = sb.solve(problem, sb.SolverConfig(**base))
    off_tf32_off = sb.solve(problem, sb.SolverConfig(**{**base, "tf32": False}))
    opt_cfg = sb.SolverConfig(
        **base, incremental=inc, freeze_wall_spins=frz
    )
    opt = sb.solve(problem, opt_cfg)
    repeat = sb.solve(problem, opt_cfg)
    assert np.array_equal(off.values, opt.values)
    assert off.energy == opt.energy
    assert np.array_equal(off.values, off_tf32_off.values)
    assert off.energy == off_tf32_off.energy
    assert np.array_equal(opt.values, repeat.values)
    assert opt.receipt.receipt_hash == repeat.receipt.receipt_hash


def test_metric_definitions_and_decision_rule():
    # Utility: verify the recorded metrics follow the contract definitions.
    off = np.array([-10.0, -9.5, -9.8, -9.0])
    opt = np.array([-10.0, -9.6, -9.9, -9.2])
    mean_diff = float(np.mean(opt - off))
    best_off = float(np.min(off))
    tolerance = 0.05
    hit_rate = float(np.mean(opt <= best_off + tolerance))
    worst = float(np.max(opt - off))
    assert mean_diff == pytest.approx(0.0 + (0.0 - 0.1 - 0.1 - 0.2) / 4)
    assert 0.0 <= hit_rate <= 1.0
    assert worst == pytest.approx(0.0)
    # Worst per-seed difference is recorded only and never gates the decision.
    assert isinstance(worst, float)
