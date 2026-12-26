"""Golden quality-floor and multi-seed statistical tests for dSB options."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb

MANIFEST_PATH = Path(__file__).resolve().parent / "data" / "manifest.json"

if not MANIFEST_PATH.exists():
    pytest.skip("golden manifest not found", allow_module_level=True)

MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

# Quality thresholds for the multi-seed comparison.
MEAN_ENERGY_DIFF_THRESHOLD = 10.0
BEST_ENERGY_HIT_RATE_THRESHOLD = 0.60


def _load_instance(entry):
    path = MANIFEST_PATH.parent / entry["path"]
    with np.load(path) as archive:
        files = set(archive.files)
        if {"J_data", "J_indices", "J_indptr"}.issubset(files):
            data = archive["J_data"]
            if "shape" in files:
                shape = tuple(int(v) for v in np.asarray(archive["shape"]).ravel())
            else:
                shape = (int(archive["J_indptr"].shape[0]) - 1,) * 2
            J = sp.csr_array(
                (data, archive["J_indices"], archive["J_indptr"]), shape=shape
            )
            h = (
                np.asarray(archive["h"], dtype=data.dtype)
                if "h" in files
                else np.zeros(shape[0], dtype=data.dtype)
            )
        else:
            J = np.asarray(archive["J"])
            h = (
                np.asarray(archive["h"], dtype=J.dtype)
                if "h" in files
                else np.zeros(J.shape[0], dtype=J.dtype)
            )
    return J, h


def _problem(entry):
    J, h = _load_instance(entry)
    return sb.Problem.from_ising(J, h)


def _solve_option(problem, entry, inc, frz, seed=None, storage="dense", n_steps=1000):
    settings = entry["baseline_settings"]
    return sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="cpu",
            dtype="float64",
            n_steps=int(n_steps),
            seed=int(settings.get("seed", 0) if seed is None else seed),
            batch_size=1,
            incremental=inc,
            freeze_wall_spins=frz,
        ),
    )


@pytest.mark.parametrize("entry", MANIFEST, ids=[e["id"] for e in MANIFEST])
@pytest.mark.parametrize(
    ("inc", "frz"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_golden_quality_floor_dsb_option_states(entry, inc, frz):
    if entry.get("non_certifying_reason"):
        pytest.skip(str(entry["non_certifying_reason"]))
    problem = _problem(entry)
    solution = _solve_option(problem, entry, inc, frz)
    assert np.isfinite(solution.energy)
    assert solution.receipt.incremental is inc
    assert solution.receipt.freeze_wall_spins is frz
    baseline = float(entry["baseline_energy"])
    tolerance = float(entry.get("comparison_tolerance", 0.0))
    # Quality floor is no worse than baseline + documented tolerance. Small
    # instances may find a different but equally good or better optimum.
    assert solution.energy <= baseline + max(tolerance, 0.05) + 1e-9


def test_golden_option_states_meet_statistics_summary():
    # Multi-seed summary over all golden instances for the incremental option
    # against the full dSB run, using eight seeds to limit CPU test time.
    seeds = list(range(8))
    differences = []
    hits = 0
    total = 0
    for entry in MANIFEST:
        if entry.get("non_certifying_reason"):
            continue
        problem = _problem(entry)
        off_energies = []
        opt_energies = []
        for seed in seeds:
            off_energies.append(
                _solve_option(problem, entry, False, False, seed=seed, n_steps=300).energy
            )
            opt_energies.append(
                _solve_option(problem, entry, True, False, seed=seed, n_steps=300).energy
            )
        best_off = min(off_energies)
        tol = max(1e-3, 5e-3 * abs(best_off))
        differences.append(float(np.mean(opt_energies) - np.mean(off_energies)))
        hits += sum(1 for e in opt_energies if e <= best_off + tol)
        total += len(opt_energies)
    assert all(d <= MEAN_ENERGY_DIFF_THRESHOLD for d in differences)
    assert hits / total >= BEST_ENERGY_HIT_RATE_THRESHOLD
