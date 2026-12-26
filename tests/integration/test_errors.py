"""Integration tests for actionable error paths and guard failures.

Validates ``the verification contract``: unavailable backend,
memory guard before allocation, dense refusal for large sparse problems,
unsupported dtype, non-finite input, and stability warnings.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


# ---------------------------------------------------------------------------
# BackendUnavailableError when no CUDA device is visible
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_gpu_request_without_visible_device_raises_backend_unavailable(storage, dtype):
    code = r"""
import sys
import numpy as np
import sbsolver
from sbsolver import Problem, SolverConfig, BackendUnavailableError

storage, dtype = sys.argv[1:]
J = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float32)
problem = Problem.from_ising(J)
try:
    solution = sbsolver.solve(
        problem,
        SolverConfig(variant="dsb", storage=storage, device="gpu", dtype=dtype, n_steps=2),
    )
except BackendUnavailableError as exc:
    remedy = getattr(exc, "remedy", "")
    assert isinstance(remedy, str) and remedy.strip()
    print("BACKEND_UNAVAILABLE_OK")
else:
    print("NO_ERROR device=" + str(solution.receipt.device))
"""
    env = H.subprocess_env()
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code, storage, dtype],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BACKEND_UNAVAILABLE_OK" in proc.stdout, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Memory guard
# ---------------------------------------------------------------------------


def test_dense_budget_error_before_allocation():
    problem = sb.Problem.from_ising(H.make_ring(32))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        max_dense_bytes=1024,
        n_steps=1,
    )
    with pytest.raises(sb.MemoryGuardError) as exc:
        sb.solve(problem, cfg)
    assert "sparse" in (exc.value.remedy + " " + exc.value.message).lower()


def test_large_sparse_problem_requested_dense_is_refused():
    n = 20000
    J = sp.csr_array(
        (
            np.array([1.0, 1.0]),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2] + [2] * (n - 2), dtype=np.int32),
        ),
        shape=(n, n),
    )
    problem = sb.Problem.from_ising(J)
    with pytest.raises(sb.MemoryGuardError):
        sb.solve(
            problem,
            sb.SolverConfig(variant="dsb", storage="dense", device="cpu", n_steps=1),
        )


# ---------------------------------------------------------------------------
# Unsupported dtype and non-finite inputs
# ---------------------------------------------------------------------------


def test_unsupported_dtype_is_actionable():
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", dtype="uint8"
        )
    assert isinstance(exc.value.remedy, str) and exc.value.remedy.strip()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_fails_fast(bad):
    J = H.make_ring(5)
    J[0, 2] = bad
    with pytest.raises(sb.NonFiniteError):
        sb.Problem.from_ising(J)


# ---------------------------------------------------------------------------
# Stability warning
# ---------------------------------------------------------------------------


def test_dt_above_stability_limit_warns_but_solves():
    J = H.make_star(64)
    h = np.zeros(64)
    _, dt_crit = H.guardrail_constants(J, h)
    dt = 0.9 * dt_crit
    problem = sb.Problem.from_ising(J, h)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            dt=dt,
            n_steps=5,
            seed=1,
        ),
    )
    assert solution.receipt.dt == pytest.approx(dt)
    assert solution.warnings
    assert solution.receipt.warnings == solution.warnings
    assert np.isfinite(solution.energy)
    assert set(np.unique(solution.values)).issubset({-1, 1})


@pytest.mark.parametrize("coupling", [1e15, -1e15])
@pytest.mark.parametrize(
    ("storage", "device"),
    [
        ("dense", "cpu"),
        ("sparse", "cpu"),
        pytest.param("dense", "gpu", marks=[pytest.mark.gpu, H.requires_torch]),
        pytest.param("sparse", "gpu", marks=[pytest.mark.gpu, H.requires_torch]),
    ],
)
def test_float32_nonfinite_state_fails_fast_before_wall_reset(
    storage, device, coupling
):
    if device == "gpu":
        H.require_cuda()
    J = np.array([[0.0, coupling], [coupling, 0.0]], dtype=np.float32)
    problem = sb.Problem.from_ising(J if storage == "dense" else H.to_csr(J))
    with pytest.raises(sb.NonFiniteError):
        sb.solve(
            problem,
            sb.SolverConfig(
                variant="bsb",
                storage=storage,
                device=device,
                dtype="float32",
                dt=1e30,
                n_steps=20,
                seed=3,
            ),
        )


@pytest.mark.gpu
@H.requires_torch
def test_dense_gpu_float16_overflow_fails_fast():
    H.require_cuda()
    problem = sb.Problem.from_ising(
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    )
    with pytest.raises(sb.NonFiniteError):
        sb.solve(
            problem,
            sb.SolverConfig(
                variant="bsb",
                storage="dense",
                device="gpu",
                dtype="float16",
                dt=1e5,
                n_steps=20,
                seed=3,
            ),
        )
