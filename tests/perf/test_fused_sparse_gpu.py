"""Fused sparse GPU acceptance gate.

Runs only with ``SBSOLVER_RUN_PERF=1`` on a CUDA machine. Asserts the documented
thresholds for a 1,000,000-variable sparse instance: 1,000 steps in under 0.08 s, the fused
``sparse_gpu_fused`` operator, and peak VRAM below 100 MB. This is an explicit
opt-in acceptance measurement, not a default-suite timing assertion.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import scipy.sparse as sp

import _sbhelpers as H
import sbsolver as sb

pytestmark = [
    pytest.mark.slow,
    pytest.mark.gpu,
    H.requires_torch,
    H.requires_perf,
]

N = 1_000_000
STEPS = 1000


def test_fused_sparse_gpu_1m_1000_steps():
    H.require_cuda()
    torch = H.torch_module()

    ones = np.ones(N - 1, dtype=np.float32)
    J = sp.csr_array(sp.diags([ones, ones], [1, -1], shape=(N, N), format="csr"))
    problem = sb.Problem.from_ising(J)
    cfg = sb.SolverConfig(
        variant="bsb",
        storage="sparse",
        device="gpu",
        dtype="float32",
        n_steps=STEPS,
        seed=0,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    solution = sb.solve(problem, cfg)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_vram = torch.cuda.max_memory_allocated()

    assert solution.receipt.operator == "sparse_gpu_fused"
    assert solution.receipt.steps_run == STEPS
    assert solution.values.shape == (N,)
    assert np.isfinite(solution.energy)
    assert peak_vram < 100 * 1024 * 1024, (
        f"peak VRAM {peak_vram / 1024.0 / 1024.0:.1f} MB exceeds 100 MB"
    )
    assert elapsed < 0.08, f"1M-sparse 1000-step GPU solve took {elapsed:.4f}s (> 0.08s)"
