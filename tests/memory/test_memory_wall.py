"""Memory-wall gate: sparse N = 100,000 end-to-end below 100 MB peak RSS.

Validates ``the verification contract``
and the memory-wall requirement: a sparse solve must not materialize an N x N
dense array. Peak RSS is measured with
``resource.getrusage(RUSAGE_SELF).ru_maxrss`` in an isolated subprocess.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

import _sbhelpers as H

pytestmark = pytest.mark.memory

N = 100_000
LIMIT_MB = 100


def test_sparse_100k_solve_peak_rss_below_100mb():
    code = r"""
import json
import resource

import numpy as np
import scipy.sparse as sp

import sbsolver
from sbsolver import Problem, SolverConfig, solve


def peak_rss_kib():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


N = 100_000
ones = np.ones(N - 1, dtype=np.float64)
J = sp.csr_array(
    sp.diags([ones, ones], [1, -1], shape=(N, N), format="csr")
)
problem = Problem.from_ising(J)
solution = solve(
    problem,
    SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=100,
        seed=0,
    ),
)
rss_kib = peak_rss_kib()
print(json.dumps({
    "rss_kib": rss_kib,
    "energy": float(solution.energy),
    "status": solution.status,
    "steps_run": int(solution.steps_run),
    "shape": list(solution.values.shape),
    "operator": solution.receipt.operator,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=H.subprocess_env(),
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["rss_kib"] < LIMIT_MB * 1024, (
        f"peak RSS {payload['rss_kib'] / 1024.0:.1f} MB exceeds {LIMIT_MB} MB"
    )
    assert payload["steps_run"] == 100
    assert payload["shape"] == [N]
    assert payload["operator"].startswith("sparse_cpu")
    assert math.isfinite(payload["energy"])
