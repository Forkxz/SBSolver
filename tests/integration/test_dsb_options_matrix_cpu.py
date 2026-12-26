"""CPU option-matrix and operator-branch coverage tests."""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb

STATES = [
    (False, False, "off"),
    (True, False, "incremental"),
    (False, True, "freeze"),
    (True, True, "both"),
]


def _problem(n, seed=3, dtype=np.float64, sparse=False):
    J = H.make_random_symmetric(n, seed=seed, scale=0.8).astype(dtype)
    h = np.linspace(-0.2, 0.2, n).astype(dtype)
    if sparse:
        import scipy.sparse as sp

        return sb.Problem.from_ising(sp.csr_array(J), h)
    return sb.Problem.from_ising(J, h)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("inc,frz,state", STATES)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_option_matrix_cpu(storage, dtype, inc, frz, state, batch_size):
    problem = _problem(12, dtype=np.float32 if dtype == "float32" else np.float64, sparse=storage == "sparse")
    solution = sb.solve(
        problem,
        sb.SolverConfig(
            variant="dsb",
            storage=storage,
            device="cpu",
            dtype=dtype,
            n_steps=4,
            seed=2,
            batch_size=batch_size,
            return_all=True,
            incremental=inc,
            freeze_wall_spins=frz,
        ),
    )
    receipt = solution.receipt
    assert receipt.incremental is inc
    assert receipt.freeze_wall_spins is frz
    if storage == "dense":
        if state == "off":
            assert receipt.operator in {"dense_cpu_fused", "dense_cpu_blas"}
        elif state == "incremental":
            assert receipt.operator in {"dense_cpu_dsb_inc", "dense_cpu_dsb_inc_batch"}
        elif state == "freeze":
            assert receipt.operator in {"dense_cpu_freeze_only", "dense_cpu_freeze_only_batch"}
        else:
            assert receipt.operator in {
                "dense_cpu_dsb_inc_freeze",
                "dense_cpu_dsb_inc_freeze_batch",
            }
        if batch_size == 1 and state == "incremental":
            assert receipt.operator == "dense_cpu_dsb_inc"
    else:
        if state == "off":
            expected = (
                "sparse_cpu_fused_csr"
                if batch_size == 1
                else "sparse_cpu_threadpool"
            )
        else:
            expected = {
                "incremental": "sparse_cpu_dsb_inc",
                "freeze": "sparse_cpu_freeze_only",
                "both": "sparse_cpu_dsb_inc_freeze",
            }[state]
        assert receipt.operator == expected
    assert np.isfinite(solution.energy)


@pytest.mark.parametrize("state", STATES)
def test_operator_branch_coverage_cpu_concrete_operators(state):
    inc, frz, _ = state
    # dense_cpu_fused (B=1, N<=256) and dense_cpu_blas (B=1, N>256 / B>1)
    small = _problem(16)
    large = _problem(300)
    ops = set()
    for problem, batch in ((small, 1), (large, 1), (small, 2)):
        solution = sb.solve(
            problem,
            sb.SolverConfig(
                variant="dsb",
                storage="dense",
                device="cpu",
                dtype="float64",
                n_steps=1,
                seed=1,
                batch_size=batch,
                incremental=inc,
                freeze_wall_spins=frz,
            ),
        )
        ops.add(solution.receipt.operator)
    if not inc and not frz:
        assert {"dense_cpu_fused", "dense_cpu_blas"} <= ops
    elif inc and not frz:
        assert {"dense_cpu_dsb_inc", "dense_cpu_dsb_inc_batch"} <= ops
    elif frz and not inc:
        assert {"dense_cpu_freeze_only", "dense_cpu_freeze_only_batch"} <= ops
    else:
        assert {
            "dense_cpu_dsb_inc_freeze",
            "dense_cpu_dsb_inc_freeze_batch",
        } <= ops


@pytest.mark.parametrize("inc,frz", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_non_dsb_option_requests_error_without_silent_fallback(storage, inc, frz):
    problem = _problem(8, sparse=storage == "sparse")
    with pytest.raises(sb.ConfigurationError) as excinfo:
        sb.solve(
            problem,
            sb.SolverConfig(
                variant="bsb",
                storage=storage,
                device="cpu",
                dtype="float64",
                incremental=inc,
                freeze_wall_spins=frz,
            ),
        )
    assert "dsb" in excinfo.value.message.lower()
