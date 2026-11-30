"""GPU batch throughput smoke/acceptance test.

Performance tests are ``slow`` + ``gpu`` and run only when
``SBSOLVER_RUN_PERF=1``; they are never part of the default fast suite. The
quickstart's dense GPU batch scenario is exercised end-to-end. No wall-clock
threshold is asserted here; the throughput gates live in the other
performance test modules.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

pytestmark = [
    pytest.mark.slow,
    pytest.mark.gpu,
    H.requires_torch,
    H.requires_perf,
]


def test_dense_gpu_batch_b256_quickstart_scenario():
    H.require_cuda()
    n, batch = 512, 256
    J = H.make_random_symmetric(n, seed=1, scale=1.0).astype(np.float32)
    problem = sb.Problem.from_ising(J)
    start = time.perf_counter()
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="bsb",
            storage="dense",
            device="gpu",
            dtype="float32",
            batch_size=batch,
            n_steps=500,
            seed=3,
            return_all=True,
        ),
    )
    elapsed = time.perf_counter() - start

    assert solution.values.shape == (batch, n)
    assert solution.batch_energies.shape == (batch,)
    assert solution.best_index == int(np.argmin(solution.batch_energies))
    assert np.isfinite(solution.energy)
    assert solution.receipt.operator == "dense_gpu_addmm"
    assert solution.receipt.steps_run == 500
    assert elapsed > 0.0
