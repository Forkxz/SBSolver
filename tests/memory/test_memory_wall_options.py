"""Memory-wall gate across all four dSB option states (sparse N=100,000)."""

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
        incremental=%(inc)s,
        freeze_wall_spins=%(frz)s,
        diagnostics=True,
    ),
)
diag = solution.diagnostics
print(json.dumps({
    "rss_kib": peak_rss_kib(),
    "steps_run": int(solution.steps_run),
    "operator": solution.receipt.operator,
    "energy": float(solution.energy),
    "computed_rows": int(diag.computed_field_rows),
    "skipped": int(diag.skipped_spins),
    "touched": int(diag.touched_nnz),
}))
"""


@pytest.mark.parametrize(
    ("inc", "frz", "operator"),
    [
        (False, False, "sparse_cpu_fused_csr"),
        (True, False, "sparse_cpu_dsb_inc"),
        (False, True, "sparse_cpu_freeze_only"),
        (True, True, "sparse_cpu_dsb_inc_freeze"),
    ],
)
def test_sparse_100k_all_option_states_peak_rss_below_100mb(inc, frz, operator):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            CODE % {"inc": "True" if inc else "False", "frz": "True" if frz else "False"},
        ],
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
    assert payload["operator"] == operator
    assert payload["computed_rows"] >= 0
    assert payload["skipped"] >= 0
    assert payload["touched"] >= 0
    if inc:
        assert payload["computed_rows"] == 0
    else:
        assert payload["computed_rows"] <= N * 20
