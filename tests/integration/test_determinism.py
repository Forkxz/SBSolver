"""Determinism tests: identical version/config/backend/seed reproduce results.

Validates ``the results contract`` and
``the verification contract``: identical assignments,
energies, receipts, and cross-process receipt hashes.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def _ring_problem(n=16):
    return sb.Problem.from_ising(H.make_ring(n))


def _cfg(**kwargs):
    params = dict(
        variant="dsb",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=3,
        seed=7,
    )
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_same_config_and_seed_reproduce_identical_solution_and_receipt():
    problem = _ring_problem()
    first = sb.solve(problem, _cfg())
    second = sb.solve(problem, _cfg())
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    assert first.energy == second.energy
    assert first.energy_original == second.energy_original
    assert first.status == second.status
    assert first.steps_run == second.steps_run
    assert first.receipt.receipt_hash == second.receipt.receipt_hash


def test_sparse_determinism_including_receipt_round_trip():
    problem = sb.Problem.from_ising(H.to_csr(H.make_random_symmetric(20, seed=2)))
    cfg = _cfg(storage="sparse", sparse_layout="rcm", n_steps=5)
    first = sb.solve(problem, cfg)
    second = sb.solve(problem, cfg)
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash
    rebuilt = sb.RunReceipt.from_json(first.receipt.to_json())
    assert rebuilt.receipt_hash == first.receipt.receipt_hash


def test_batch_determinism():
    problem = _ring_problem()
    cfg = _cfg(batch_size=4, return_all=True, n_steps=6)
    first = sb.solve(problem, cfg)
    second = sb.solve(problem, cfg)
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    np.testing.assert_array_equal(
        np.asarray(first.batch_energies), np.asarray(second.batch_energies)
    )
    assert first.best_index == second.best_index
    assert first.receipt.receipt_hash == second.receipt.receipt_hash


def test_receipt_hash_is_stable_across_processes():
    code = r"""
import json
import numpy as np
import sbsolver

n = 16
J = np.zeros((n, n), dtype=np.float64)
for i in range(n):
    j = (i + 1) % n
    J[i, j] = 1.0
    J[j, i] = 1.0
problem = sbsolver.Problem.from_ising(J)
solution = sbsolver.solve(
    problem,
    sbsolver.SolverConfig(
        variant="dsb", storage="dense", device="cpu", dtype="float64",
        n_steps=3, seed=7,
    ),
)
print(json.dumps({
    "receipt_hash": solution.receipt.receipt_hash,
    "energy": float(solution.energy),
    "values": [int(v) for v in solution.values],
}))
"""
    outputs = []
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=H.subprocess_env(),
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert outputs[0]["receipt_hash"] == outputs[1]["receipt_hash"]
    assert outputs[0]["energy"] == outputs[1]["energy"]
    assert outputs[0]["values"] == outputs[1]["values"]

    in_process = sb.solve(_ring_problem(), _cfg())
    assert in_process.receipt.receipt_hash == outputs[0]["receipt_hash"]
    assert in_process.energy == outputs[0]["energy"]


def test_receipt_hash_changes_with_seed():
    problem = _ring_problem()
    a = sb.solve(problem, _cfg(seed=7))
    b = sb.solve(problem, _cfg(seed=8))
    assert a.receipt.receipt_hash != b.receipt.receipt_hash
    assert a.receipt.seed == 7
    assert b.receipt.seed == 8



@pytest.mark.gpu
@H.requires_torch
def test_large_sparse_gpu_determinism_preserves_early_stop_state():
    H.require_cuda()
    n = 12_000
    J = 0.05 * H.make_ring(n, dtype=np.float32)
    h = np.full(n, 10.0, dtype=np.float32)
    problem = sb.Problem.from_ising(H.to_csr(J), h)
    cfg = _cfg(
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=50,
        seed=17,
    )
    first = sb.solve(problem, cfg)
    second = sb.solve(problem, cfg)
    np.testing.assert_array_equal(np.asarray(first.values), np.asarray(second.values))
    assert first.energy == second.energy
    assert first.receipt.receipt_hash == second.receipt.receipt_hash

    stopped = sb.solve(
        problem,
        _cfg(
            storage="sparse",
            device="gpu",
            dtype="float32",
            n_steps=50,
            seed=17,
            early_stop=sb.EarlyStopConfig(
                sampling_period=2,
                convergence_threshold=1e-2,
                min_steps=2,
                patience=1,
            ),
        ),
    )
    assert stopped.status == "converged" or stopped.steps_run < 50


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("dtype", ["float16", "int8"])
def test_dense_gpu_low_precision_repeated_batch_determinism(dtype):
    H.require_cuda()
    problem = sb.Problem.from_ising(
        H.make_random_symmetric(64, seed=8, scale=0.4).astype(np.float32)
    )
    cfg = _cfg(
        variant="bsb",
        storage="dense",
        device="gpu",
        dtype=dtype,
        n_steps=30,
        batch_size=16,
        return_all=True,
        seed=5,
    )
    runs = []
    for _ in range(3):
        try:
            runs.append(sb.solve(problem, cfg))
        except sb.ConfigurationError as exc:
            text = (exc.message + " " + exc.remedy).lower()
            if dtype == "int8" and "int_mm" in text:
                pytest.skip(f"int8 GPU path unavailable: {exc.message}")
            raise

    for run in runs[1:]:
        np.testing.assert_array_equal(np.asarray(runs[0].values), np.asarray(run.values))
        assert runs[0].energy == run.energy
        assert runs[0].receipt.receipt_hash == run.receipt.receipt_hash
