"""GPU option-matrix tests across all 24 GPU dsb configurations."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

pytestmark = [pytest.mark.gpu, H.requires_torch]

GPU_COMBOS = [
    ("dense", "float32"),
    ("dense", "float64"),
    ("dense", "float16"),
    ("dense", "int8"),
    ("sparse", "float32"),
    ("sparse", "float64"),
]
STATES = [
    (False, False, "off"),
    (True, False, "incremental"),
    (False, True, "freeze"),
    (True, True, "both"),
]


def _problem(n=13, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=4, scale=0.8).astype(dtype)
    h = np.linspace(-0.2, 0.2, n).astype(dtype)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage,dtype", GPU_COMBOS)
@pytest.mark.parametrize("inc,frz,state", STATES)
def test_gpu_option_matrix_all_configurations(storage, dtype, inc, frz, state):
    H.require_cuda()
    problem = _problem(dtype=np.float32 if dtype in ("float32", "float16", "int8") else np.float64)
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="gpu",
            dtype=dtype,
            n_steps=4,
            seed=2,
            incremental=inc,
            freeze_wall_spins=frz,
        ),
    )
    receipt = solution.receipt
    assert receipt.incremental is inc
    assert receipt.freeze_wall_spins is frz
    if storage == "dense":
        if state == "off":
            assert receipt.operator in {"dense_gpu_addmm", "dense_gpu_tensorcore"}
        elif state == "incremental":
            assert receipt.operator == "dense_gpu_dsb_inc"
        elif state == "freeze":
            assert receipt.operator == "dense_gpu_freeze_only"
        else:
            assert receipt.operator == "dense_gpu_dsb_inc_freeze"
    else:
        if state == "off":
            assert receipt.operator in {"sparse_gpu_fused", "sparse_gpu_csr"}
        elif state == "incremental":
            assert receipt.operator == "sparse_gpu_dsb_inc"
        elif state == "freeze":
            assert receipt.operator == "sparse_gpu_freeze_only"
        else:
            assert receipt.operator == "sparse_gpu_dsb_inc_freeze"
    assert np.isfinite(solution.energy)
    assert solution.status in {"max_steps", "converged"}


@pytest.mark.parametrize("storage,dtype", GPU_COMBOS)
def test_gpu_operator_branch_batch(storage, dtype):
    H.require_cuda()
    problem = _problem(dtype=np.float32 if dtype in ("float32", "float16", "int8") else np.float64)
    for inc, frz in ((True, False), (True, True)):
        solution = sb.solve(
            problem,
            sb.SolverConfig(
                variant="dsb",
                storage=storage,
                device="gpu",
                dtype=dtype,
                n_steps=2,
                batch_size=2,
                return_all=True,
                seed=2,
                incremental=inc,
                freeze_wall_spins=frz,
            ),
        )
        assert np.isfinite(solution.energy)
