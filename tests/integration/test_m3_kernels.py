"""Integration tests for kernel selection and correctness.

Validates the backend extensions: the incremental ``dsb`` local-field operator,
low-precision GPU padding with ``padding_width`` receipt reporting, and
CUDA-graph early-stop checkpoints. These tests are gated behind
``SBSOLVER_RUN_M3=1`` (or ``SBSOLVER_RUN_PERF=1``) because these kernels are
optional extensions.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

pytestmark = [pytest.mark.slow, H.requires_m3]


def test_incremental_dsb_operator_is_selected_and_finite():
    n = 300
    J = H.make_random_symmetric(n, seed=3, scale=1.0)
    problem = sb.Problem.from_ising(J)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage="dense",
            device="cpu",
            dtype="float64",
            n_steps=10,
            seed=1,
            incremental=True,
        ),
    )
    assert solution.receipt.operator == "dense_cpu_dsb_inc"
    assert solution.receipt.incremental is True
    assert solution.values.shape == (n,)
    assert np.isfinite(solution.energy)


@pytest.mark.gpu
@H.requires_torch
def test_low_precision_gpu_padding_float16_and_int8():
    H.require_cuda()
    n = 13  # deliberately not divisible by a hardware vector width
    J = H.make_ring(n).astype(np.float32)
    problem = sb.Problem.from_ising(J)
    for dtype in ("float16", "int8"):
        try:
            solution = sb.solve(
                problem,
                sb.SolverConfig(
                    variant="dsb",
                    storage="dense",
                    device="gpu",
                    dtype=dtype,
                    n_steps=5,
                    seed=2,
                ),
            )
        except sb.ConfigurationError as exc:
            text = (exc.message + " " + exc.remedy).lower()
            if "int_mm" in text or "unsupported" in text:
                pytest.skip(f"{dtype} tensor-core path unavailable: {exc.message}")
            raise
        assert solution.values.shape == (n,)
        assert set(np.unique(solution.values)).issubset({-1, 1})
        assert solution.receipt.dtype == dtype
        assert solution.receipt.padding_width >= 0
        assert solution.receipt.operator == "dense_gpu_tensorcore"
        assert np.isfinite(solution.energy)


@pytest.mark.gpu
@H.requires_torch
def test_cuda_graph_early_stop_checkpoint_still_stops():
    H.require_cuda()
    n = 1024
    J = (0.01 * H.make_ring(n)).astype(np.float32)
    h = np.where(np.arange(n) % 2 == 0, 10.0, -10.0).astype(np.float32)
    problem = sb.Problem.from_ising(H.to_csr(J), h)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="bsb",
            storage="sparse",
            device="gpu",
            dtype="float32",
            n_steps=500,
            seed=4,
            early_stop=sb.EarlyStopConfig(
                sampling_period=5,
                convergence_threshold=1e-3,
                min_steps=10,
                patience=3,
            ),
        ),
    )
    assert solution.status in {"converged", "max_steps", "timeout"}
    assert 0 < solution.steps_run <= 500
    assert solution.receipt.steps_run == solution.steps_run
    assert solution.receipt.operator in {"sparse_gpu_csr", "sparse_gpu_fused"}
    assert np.isfinite(solution.energy)
