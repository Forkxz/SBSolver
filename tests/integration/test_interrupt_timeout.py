"""Timeout and user-interrupt behavior: best-so-far or explicit error.

Validates ``the results contract`` and
``the backend contract``: a timeout or
interrupt after at least one valid step returns a finite best-so-far solution
with status ``timeout``/``interrupted``; before any valid step the library
raises ``SolveInterruptedError``.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


def _path_csr(n):
    return sp.csr_array(
        sp.diags(
            [np.ones(n - 1), np.ones(n - 1)],
            [1, -1],
            shape=(n, n),
            format="csr",
        )
    )


def test_timeout_returns_best_so_far_with_timeout_status():
    n = 8192
    problem = sb.Problem.from_ising(_path_csr(n))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=10**6,
        seed=0,
        timeout_s=1e-6,
        early_stop=sb.EarlyStopConfig(
            sampling_period=1,
            convergence_threshold=1e-12,
            min_steps=0,
            patience=10**9,  # never converges; only the timeout can stop it
        ),
    )
    solution = sb.solve(problem, cfg)
    assert solution.status == "timeout"
    assert 1 <= solution.steps_run < 10**6
    assert solution.receipt.steps_run == solution.steps_run
    assert solution.values.shape == (n,)
    assert set(np.unique(solution.values)).issubset({-1, 1})
    assert np.isfinite(solution.energy)
    assert np.isfinite(solution.energy_original)


def test_timeout_status_carries_a_valid_receipt():
    n = 4096
    problem = sb.Problem.from_ising(_path_csr(n))
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="sparse",
            device="cpu",
            dtype="float64",
            n_steps=10**6,
            seed=3,
            timeout_s=1e-6,
            early_stop=sb.EarlyStopConfig(sampling_period=1, patience=10**9),
        ),
    )
    if solution.status == "timeout":
        assert solution.receipt.energy_convention == "-0.5*s^T*J*s - h^T*s"
        assert solution.receipt.receipt_hash
        assert np.isfinite(solution.receipt.dt)
    else:
        # A pre-step interrupt is the documented alternative for a timeout
        # that fires before the first valid assignment.
        assert solution.status == "interrupted"


# ---------------------------------------------------------------------------
# User interrupt (SIGINT)
# ---------------------------------------------------------------------------


def test_sigint_during_solve_returns_interrupted_best_so_far_or_explicit_error():
    code = r"""
import numpy as np
import scipy.sparse as sp
import sbsolver
from sbsolver import Problem, SolverConfig, SolveInterruptedError, solve

def path_csr(n):
    return sp.csr_array(
        sp.diags([np.ones(n - 1), np.ones(n - 1)], [1, -1], shape=(n, n), format="csr")
    )

# Warm up kernel/JIT paths before the interruptible solve starts.
warmup = Problem.from_ising(path_csr(64))
solve(warmup, SolverConfig(variant="dsb", storage="sparse", device="cpu", n_steps=2, seed=0))

n = 20000
problem = Problem.from_ising(path_csr(n))
print("READY", flush=True)
try:
    solution = solve(
        problem,
        SolverConfig(
            variant="dsb", storage="sparse", device="cpu", dtype="float64",
            n_steps=10**9, seed=1,
        ),
    )
except SolveInterruptedError:
    print("INTERRUPTED_ERROR", flush=True)
except KeyboardInterrupt:
    print("RAW_KEYBOARD_INTERRUPT", flush=True)
else:
    print(
        "RESULT", solution.status, int(solution.steps_run),
        float(solution.energy), flush=True,
    )
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=H.subprocess_env(),
    )
    try:
        ready = proc.stdout.readline()
        assert "READY" in ready, f"child did not start: {ready!r}"
        time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=180)
    except Exception:
        proc.kill()
        proc.communicate()
        raise

    combined = (stdout or "") + (stderr or "")
    assert "RAW_KEYBOARD_INTERRUPT" not in combined, combined
    assert "INTERRUPTED_ERROR" in combined or "RESULT interrupted" in combined, combined

    if "RESULT interrupted" in combined:
        line = [line for line in combined.splitlines() if "RESULT interrupted" in line][0]
        parts = line.split()
        steps = int(parts[2])
        energy = float(parts[3])
        assert steps >= 1
        assert np.isfinite(energy)
    else:
        # Pre-first-step interruption: the contract reserves this error path.
        assert issubclass(sb.SolveInterruptedError, sb.SBSolverError)
