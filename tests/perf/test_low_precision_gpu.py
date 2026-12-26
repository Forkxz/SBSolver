"""Low-precision GPU throughput gate.

Runs only with ``SBSOLVER_RUN_PERF=1`` on a CUDA machine and asserts the
documented threshold: the FP16/INT8 path
at batch size 256 delivers at least 1.8x the FP32 throughput on a Gset/G1-like
dense instance. Timings are lower-precision path acceptance measurements, not
part of the flaky-free default suite.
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

N = 800  # Gset/G1 size
BATCH = 256
STEPS = 200


def _timed_solve(problem, dtype, torch):
    cfg = sb.SolverConfig(
        variant="bsb",
        storage="dense",
        device="gpu",
        dtype=dtype,
        tf32=False,
        batch_size=BATCH,
        n_steps=STEPS,
        seed=3,
        return_all=True,
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    solution = sb.solve(problem, cfg)
    torch.cuda.synchronize()
    return time.perf_counter() - start, solution


def test_low_precision_gpu_at_least_1p8x_fp32_throughput():
    H.require_cuda()
    torch = H.torch_module()
    J = H.make_random_symmetric(N, seed=1, scale=1.0).astype(np.float32)
    problem = sb.Problem.from_ising(J)

    # Warm up graph capture/compilation for each precision.
    _timed_solve(problem, "float32", torch)

    fp32_times = []
    fp16_times = []
    int8_times = []
    for _ in range(3):
        elapsed, solution = _timed_solve(problem, "float32", torch)
        fp32_times.append(elapsed)
        assert solution.receipt.operator == "dense_gpu_addmm"
        assert solution.receipt.tf32 is False

    for _ in range(3):
        elapsed, solution = _timed_solve(problem, "float16", torch)
        fp16_times.append(elapsed)
        assert solution.receipt.operator == "dense_gpu_tensorcore"
        assert solution.receipt.padding_width >= 0
        assert np.isfinite(solution.energy)

    try:
        for _ in range(3):
            elapsed, solution = _timed_solve(problem, "int8", torch)
            int8_times.append(elapsed)
            assert np.isfinite(solution.energy)
    except sb.ConfigurationError:
        int8_times = []

    fp32 = min(fp32_times)
    speedups = [fp32 / min(fp16_times)]
    if int8_times:
        speedups.append(fp32 / min(int8_times))
    best_speedup = max(speedups)
    assert best_speedup >= 1.8, (
        f"low-precision speedup {best_speedup:.2f}x is below the 1.8x gate "
        f"(fp32={fp32:.4f}s, fp16={min(fp16_times):.4f}s)"
    )
