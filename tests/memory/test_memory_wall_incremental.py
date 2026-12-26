"""Memory-wall gate: 100,000-variable sparse solve with incremental enabled.

Peak RSS must stay below 100 MB; the sparse option path is O(nnz) and never
densifies.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import _sbhelpers as H

pytestmark = pytest.mark.memory

N = 100_000
LIMIT_MB = 100


CODE = r"""
import json
import resource

import numpy as np
import scipy.sparse as sp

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
J = sp.csr_array(sp.diags([ones, ones], [1, -1], shape=(N, N), format="csr"))
problem = Problem.from_ising(J)
solution = solve(
    problem,
    SolverConfig(
        variant="dsb",
        storage="sparse",
        device="cpu",
        dtype="float64",
        n_steps=20,
        seed=0,
        incremental=True,
        freeze_wall_spins=%(freeze)s,
        diagnostics=True,
    ),
)
rss_kib = peak_rss_kib()
diag = solution.diagnostics
print(json.dumps({
    "rss_kib": rss_kib,
    "energy": float(solution.energy),
    "status": str(solution.status),
    "steps_run": int(solution.steps_run),
    "operator": solution.receipt.operator,
    "incremental": solution.receipt.incremental,
    "freeze": solution.receipt.freeze_wall_spins,
    "computed_rows": int(diag.computed_field_rows) if diag else None,
    "touched": int(diag.touched_nnz) if diag else None,
}))
"""


@pytest.mark.parametrize("freeze", [False, True])
def test_sparse_100k_incremental_peak_rss_below_100mb(freeze):
    proc = subprocess.run(
        [sys.executable, "-c", CODE % {"freeze": "True" if freeze else "False"}],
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
    assert payload["steps_run"] == 20
    assert payload["incremental"] is True
    assert payload["freeze"] is freeze
    assert payload["operator"] == (
        "sparse_cpu_dsb_inc_freeze" if freeze else "sparse_cpu_dsb_inc"
    )
    assert payload["computed_rows"] == 0
    assert payload["touched"] >= 0
