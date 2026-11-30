"""Golden-baseline quality-floor test.

Golden instances carry a canonical baseline energy recorded under documented
settings, and the library must return
``Solution.energy <= baseline_energy + comparison_tolerance``. Exact numerical
equality is not required. Instances with a ``non_certifying_reason`` are
excluded from the quality-floor assertion but still run energy and receipt
invariants.

The manifest and instances are checked in under ``tests/golden/data``.
When it is absent this module skips with an explicit reason.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb

MANIFEST_PATH = Path(__file__).resolve().parent / "data" / "manifest.json"
HEX64 = re.compile(r"^[0-9a-f]{64}$")

if not MANIFEST_PATH.exists():
    pytest.skip(
        f"golden manifest not found at {MANIFEST_PATH}; "
        "restore it from the repository",
        allow_module_level=True,
    )

with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
    MANIFEST = json.load(handle)
assert isinstance(MANIFEST, list), "manifest.json must be a JSON array"


def _load_instance(entry):
    path = MANIFEST_PATH.parent / entry["path"]
    assert path.exists(), f"golden instance file is missing: {path}"
    payload = path.read_bytes()
    if entry.get("sha256"):
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]

    with np.load(path) as archive:
        files = set(archive.files)
        if {"J_data", "J_indices", "J_indptr"}.issubset(files):
            data = archive["J_data"]
            if "shape" in files:
                shape = tuple(int(v) for v in np.asarray(archive["shape"]).ravel())
            elif "h" in files:
                shape = (len(archive["h"]), len(archive["h"]))
            else:
                shape = (int(archive["J_indptr"].shape[0]) - 1,) * 2
            J = sp.csr_array(
                (data, archive["J_indices"], archive["J_indptr"]),
                shape=shape,
            )
            # the problem-format contract: h must share J's dtype.
            h = (
                np.asarray(archive["h"], dtype=data.dtype)
                if "h" in files
                else np.zeros(shape[0], dtype=data.dtype)
            )
        elif "J" in files:
            J = np.asarray(archive["J"])
            h = (
                np.asarray(archive["h"], dtype=J.dtype)
                if "h" in files
                else np.zeros(J.shape[0], dtype=J.dtype)
            )
        else:
            raise AssertionError(f"golden instance {path} has no J representation")
    return J, h


def _baseline_settings(entry):
    settings = dict(entry.get("baseline_settings") or {})
    variant = settings.get("variant", entry.get("variant", "bsb"))
    n_steps = int(settings.get("n_steps", entry.get("n_steps", 1000)))
    dt = settings.get("dt", None)
    seed = int(settings.get("seed", 0))
    dtype = settings.get("dtype", "float32")
    variant_params = settings.get("variant_params") or entry.get("variant_params") or {}
    init_range = settings.get("init_range", None)
    return variant, n_steps, dt, seed, dtype, variant_params, init_range


@pytest.mark.parametrize(
    "entry", MANIFEST, ids=[str(item.get("id", i)) for i, item in enumerate(MANIFEST)]
)
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_golden_quality_floor(entry, storage):
    J, h = _load_instance(entry)
    problem = sb.Problem.from_ising(J, h)
    assert problem.n_vars == int(entry["n_vars"])
    assert problem.n_spins == int(entry.get("n_spins", entry["n_vars"]))
    assert problem.nnz == int(entry["nnz"])

    if storage == "dense" and sp.issparse(J) and problem.n_vars >= 20000:
        pytest.skip("dense storage is forbidden for N >= 20,000 by contract")

    variant, n_steps, dt, seed, dtype, variant_params, init_range = _baseline_settings(
        entry
    )
    cfg = sb.SolverConfig(
        variant=variant,
        storage=storage,
        device="cpu",
        dtype=dtype,
        n_steps=n_steps,
        dt=dt,
        seed=seed,
        batch_size=1,
        init_range=init_range,
        variant_params=variant_params,
    )
    solution = sb.solve(problem, cfg)

    receipt = solution.receipt
    assert receipt.steps_requested == n_steps
    assert receipt.steps_run == solution.steps_run
    assert np.isfinite(receipt.dt)
    assert HEX64.match(receipt.receipt_hash)
    assert receipt.energy_convention == "-0.5*s^T*J*s - h^T*s"
    assert receipt.variant == variant
    assert receipt.storage == storage
    assert receipt.device == "cpu"
    assert receipt.n_vars == problem.n_vars
    assert receipt.n_spins == problem.n_spins

    # Original-domain objective must be reproducible from the returned values.
    assert solution.energy_original == pytest.approx(
        problem.energy(solution.values), abs=1e-6
    )
    assert np.isfinite(solution.energy)

    baseline = float(entry["baseline_energy"])
    tolerance = float(entry.get("comparison_tolerance", 0.0))
    if entry.get("non_certifying_reason"):
        return
    assert solution.energy <= baseline + tolerance, (
        f"golden regression on {entry.get('id')} ({storage}): "
        f"candidate={solution.energy!r} baseline={baseline!r} "
        f"tolerance={tolerance!r}"
    )
