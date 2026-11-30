"""Contract tests for the public API surface and explicit dispatch behavior.

Validates ``the public API contract`` (import surface, ``solve``/``SBSolver``
equivalence, immutability, no auto/no fallback) and ``the configuration contract``
(explicit input conversion recording).
"""

from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb

SEMVER = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.\-+]+)?$")

PUBLIC_NAMES = (
    "Problem",
    "SolverConfig",
    "EarlyStopConfig",
    "Solution",
    "RunReceipt",
    "SBSolver",
    "solve",
    "to_sampleset",
)


# ---------------------------------------------------------------------------
# Import surface
# ---------------------------------------------------------------------------


def test_public_import_surface():
    for name in PUBLIC_NAMES:
        assert hasattr(sb, name), f"sbsolver must export {name}"


def test_version_is_semver():
    assert isinstance(sb.__version__, str)
    assert SEMVER.match(sb.__version__), sb.__version__


def test_package_imports_and_solves_without_torch_or_dimod():
    """A CPU-only installation must work with the GPU/frontend extras absent."""
    code = r"""
import re
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "dimod", "igraph"}:
            raise ImportError("blocked optional dependency: " + name)
        return None

sys.meta_path.insert(0, Blocker())

import numpy as np
import sbsolver
from sbsolver import (
    Problem, SolverConfig, EarlyStopConfig, Solution, RunReceipt,
    SBSolver, solve, to_sampleset,
)

assert re.match(r"^[0-9]+\.[0-9]+\.[0-9]+", sbsolver.__version__)
J = np.array([[0.0, -1.0], [-1.0, 0.0]])
problem = Problem.from_ising(J)
solution = solve(
    problem,
    SolverConfig(variant="dsb", storage="dense", device="cpu", n_steps=3, seed=1),
)
assert solution.values.shape == (2,)
assert float(solution.energy) == float(solution.energy)
print("CPU_ONLY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=H.subprocess_env(),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CPU_ONLY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# solve() and SBSolver equivalence / reuse
# ---------------------------------------------------------------------------


def _cfg(**kwargs):
    params = dict(variant="dsb", storage="dense", device="cpu", n_steps=6, seed=5)
    params.update(kwargs)
    return sb.SolverConfig(**params)


def test_solve_is_equivalent_to_sbsolver():
    problem = sb.Problem.from_ising(H.make_path(6))
    cfg = _cfg()
    direct = sb.solve(problem, cfg)
    via_object = sb.SBSolver(cfg).solve(problem)
    np.testing.assert_array_equal(np.asarray(direct.values), np.asarray(via_object.values))
    assert direct.energy == via_object.energy
    assert direct.receipt.receipt_hash == via_object.receipt.receipt_hash


def test_solver_is_reusable_for_multiple_problems():
    cfg = _cfg()
    solver = sb.SBSolver(cfg)
    p1 = sb.Problem.from_ising(H.make_ring(5))
    p2 = sb.Problem.from_ising(H.make_path(8))
    s1 = solver.solve(p1)
    s2 = solver.solve(p2)
    assert s1.values.shape == (5,) == (p1.n_vars,)
    assert s2.values.shape == (8,) == (p2.n_vars,)
    assert s1.receipt.n_vars == 5
    assert s2.receipt.n_vars == 8


def test_solver_holds_no_global_state_across_instances():
    problem = sb.Problem.from_ising(H.make_ring(6))
    independent = sb.solve(problem, _cfg(variant="bsb", seed=3))
    solver_a = sb.SBSolver(_cfg(variant="dsb", seed=3))
    solver_b = sb.SBSolver(_cfg(variant="bsb", seed=3))
    _ = solver_a.solve(problem)
    interleaved = solver_b.solve(problem)
    np.testing.assert_array_equal(
        np.asarray(interleaved.values), np.asarray(independent.values)
    )
    assert interleaved.energy == independent.energy


# ---------------------------------------------------------------------------
# Explicit input conversion (the configuration contract)
# ---------------------------------------------------------------------------


def test_matching_storage_records_no_conversion():
    problem = sb.Problem.from_ising(H.make_ring(6))
    solution = sb.solve(problem, _cfg())
    assert solution.receipt.storage == "dense"
    assert solution.receipt.input_conversion == "none"


def test_sparse_problem_requested_dense_records_sparse_to_dense():
    problem = sb.Problem.from_ising(H.small_sparse_ising(8, seed=4))
    solution = sb.solve(problem, _cfg(storage="dense", n_steps=2))
    assert solution.receipt.storage == "dense"
    assert solution.receipt.input_conversion == "sparse_to_dense"


def test_dense_problem_requested_sparse_records_dense_to_sparse():
    problem = sb.Problem.from_ising(H.make_ring(8))
    solution = sb.solve(problem, _cfg(storage="sparse", n_steps=2))
    assert solution.receipt.storage == "sparse"
    assert solution.receipt.input_conversion == "dense_to_sparse"


# ---------------------------------------------------------------------------
# Receipt matches the requested configuration; no silent switching
# ---------------------------------------------------------------------------


def test_receipt_matches_requested_sparse_configuration():
    problem = sb.Problem.from_ising(
        H.small_sparse_ising(12, seed=6).astype(np.float32)
    )
    cfg = sb.SolverConfig(
        variant="tsb-log",
        storage="sparse",
        device="cpu",
        dtype="float32",
        sparse_layout="rcm",
        n_steps=7,
        batch_size=2,
        seed=99,
        return_all=True,
    )
    solution = sb.solve(problem, cfg)
    receipt = solution.receipt
    assert receipt.variant == "tsb-log"
    assert receipt.storage == "sparse"
    assert receipt.device == "cpu"
    assert receipt.dtype == "float32"
    assert receipt.sparse_layout == "rcm"
    assert receipt.batch_size == 2
    assert receipt.seed == 99
    assert receipt.steps_requested == 7
    assert receipt.operator.startswith("sparse_cpu")
    assert solution.values.shape == (2, problem.n_vars)


def test_gpu_request_never_silently_returns_cpu():
    problem = sb.Problem.from_ising(H.make_ring(6).astype(np.float32))
    cfg = _cfg(device="gpu", n_steps=2)
    if not H.cuda_available():
        with pytest.raises(sb.BackendUnavailableError):
            sb.solve(problem, cfg)
    else:
        solution = sb.solve(problem, cfg)
        assert solution.receipt.device == "gpu"
        assert solution.receipt.operator.startswith("dense_gpu")


def test_no_auto_storage_or_device_values_exist():
    for kwargs in ({"storage": "auto"}, {"device": "auto"}):
        base = {"variant": "dsb", "storage": "dense", "device": "cpu"}
        base.update(kwargs)
        with pytest.raises(sb.ConfigurationError):
            sb.SolverConfig(**base)
