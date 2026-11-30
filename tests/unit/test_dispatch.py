"""Unit tests for static backend dispatch and deterministic specialization.

Validates ``the backend contract``: the canonical ``RunReceipt.operator``
names for documented ``(variant, storage, device, dtype, N, B)`` cases and the
8 MiB sparse-CPU thread-pool threshold. The public solve path is
used deliberately; no private dispatch module is imported.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


def _solve(problem, **kwargs):
    params = dict(
        variant="tsb-log",
        storage="dense",
        device="cpu",
        dtype="float64",
        n_steps=1,
        seed=1,
    )
    params.update(kwargs)
    return sb.solve(problem, sb.SolverConfig(**params))


def _dense_problem(n, dtype=np.float64):
    return sb.Problem.from_ising(H.make_ring(n).astype(dtype))


def _sparse_problem(n, seed=1, density=0.05, dtype=np.float64):
    J = H.make_random_symmetric(n, seed=seed)
    if n > 32:
        rng = np.random.default_rng(seed + 1000)
        mask = np.triu(rng.random((n, n)) < density, k=1)
        mask = mask | mask.T
        J = np.where(mask, J, 0.0)
        np.fill_diagonal(J, 0.0)
    return sb.Problem.from_ising(H.to_csr(J.astype(dtype)))


# ---------------------------------------------------------------------------
# Dense CPU specialization
# ---------------------------------------------------------------------------


def test_dense_cpu_small_single_trajectory_selects_fused_kernel():
    solution = _solve(_dense_problem(8))
    assert solution.receipt.operator == "dense_cpu_fused"


def test_dense_cpu_large_single_trajectory_selects_blas():
    solution = _solve(_dense_problem(300), n_steps=1)
    assert solution.receipt.operator == "dense_cpu_blas"


def test_dense_cpu_batch_selects_blas():
    solution = _solve(_dense_problem(8), batch_size=2, return_all=True)
    assert solution.receipt.operator == "dense_cpu_blas"


def test_dense_cpu_dsb_uses_a_documented_operator():
    solution = _solve(_dense_problem(8), variant="dsb")
    assert solution.receipt.operator in {
        "dense_cpu_fused",
        "dense_cpu_dsb_inc",
    }
    large = _solve(_dense_problem(300), variant="dsb", n_steps=1)
    assert large.receipt.operator in {"dense_cpu_blas", "dense_cpu_dsb_inc"}


# ---------------------------------------------------------------------------
# Sparse CPU specialization
# ---------------------------------------------------------------------------


def test_sparse_cpu_single_trajectory_selects_fused_csr():
    solution = _solve(_sparse_problem(64), storage="sparse")
    assert solution.receipt.operator == "sparse_cpu_fused_csr"


def test_sparse_cpu_small_batch_selects_threadpool():
    solution = _solve(
        _sparse_problem(64), storage="sparse", batch_size=2, return_all=True
    )
    assert solution.receipt.operator == "sparse_cpu_threadpool"


def test_sparse_cpu_large_batch_selects_spmm():
    # N * B * itemsize = 1024 * 1025 * 8 = 8,396,800 > 8 MiB threshold.
    problem = _sparse_problem(1024, seed=4, density=0.002)
    solution = _solve(
        problem,
        storage="sparse",
        batch_size=1025,
        return_all=False,
        n_steps=1,
    )
    assert solution.receipt.operator == "sparse_cpu_spmm"
    assert solution.receipt.batch_size == 1025


def test_operator_selection_is_deterministic_across_repeats():
    problem = _sparse_problem(32, seed=2)
    first = _solve(problem, storage="sparse", sparse_layout="rcm")
    second = _solve(problem, storage="sparse", sparse_layout="rcm")
    assert first.receipt.operator == second.receipt.operator


# ---------------------------------------------------------------------------
# Tier-C reference dispatch (dense/sparse CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["usb", "asb"])
@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_tier_c_variants_use_reference_interpreter_on_cpu(variant, storage):
    problem = (
        _dense_problem(6) if storage == "dense" else _sparse_problem(6, seed=3)
    )
    solution = _solve(
        problem,
        variant=variant,
        storage=storage,
        n_steps=2,
        dt=0.1 if variant == "usb" else 0.25,
        init_range=0.5,
    )
    assert solution.receipt.operator == "reference_interpreter"


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("variant", ["usb", "asb"])
@pytest.mark.parametrize(
    ("dtype", "operator"),
    [
        ("float32", "dense_gpu_addmm"),
        ("float64", "dense_gpu_addmm"),
        ("float16", "dense_gpu_tensorcore"),
        ("int8", "dense_gpu_tensorcore"),
    ],
)
def test_tier_c_dense_gpu_operator_selection(variant, dtype, operator):
    H.require_cuda()
    problem_dtype = np.float32 if dtype in ("float32", "float16", "int8") else np.float64
    solution = _solve(
        _dense_problem(13, problem_dtype),
        variant=variant,
        device="gpu",
        dtype=dtype,
        n_steps=1,
        dt=0.1 if variant == "usb" else 0.25,
    )
    assert solution.receipt.operator == operator
    assert solution.receipt.device == "gpu"


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize(
    ("variant", "storage", "dtype", "operator"),
    [
        ("usb", "dense", "float32", "dense_gpu_addmm"),
        ("usb", "dense", "float16", "dense_gpu_tensorcore"),
        ("asb", "dense", "int8", "dense_gpu_tensorcore"),
        ("asb", "sparse", "float32", "sparse_gpu_csr"),
    ],
)
def test_tier_c_gpu_degenerate_problem_records_native_operator(
    variant, storage, dtype, operator
):
    H.require_cuda()
    problem = sb.Problem.from_ising(
        np.zeros((6, 6), dtype=np.float32)
    )
    solution = _solve(
        problem,
        variant=variant,
        storage=storage,
        device="gpu",
        dtype=dtype,
        n_steps=1,
        dt=0.1 if variant == "usb" else 0.25,
    )
    assert solution.status == "degenerate"
    assert solution.receipt.operator == operator


@pytest.mark.gpu
@H.requires_torch
@pytest.mark.parametrize("variant", ["usb", "asb"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tier_c_sparse_gpu_operator_selection(variant, dtype):
    H.require_cuda()
    solution = _solve(
        _sparse_problem(13, seed=6, dtype=np.float32 if dtype == "float32" else np.float64),
        variant=variant,
        device="gpu",
        storage="sparse",
        dtype=dtype,
        n_steps=1,
        dt=0.1 if variant == "usb" else 0.25,
    )
    if variant == "asb":
        assert solution.receipt.operator == "sparse_gpu_csr"
    else:
        assert solution.receipt.operator in {"sparse_gpu_csr", "sparse_gpu_fused"}


# ---------------------------------------------------------------------------
# GPU specialization (requires CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@H.requires_torch
def test_dense_gpu_float32_selects_addmm():
    H.require_cuda()
    solution = _solve(
        _dense_problem(8, np.float32), device="gpu", dtype="float32", n_steps=1
    )
    assert solution.receipt.operator == "dense_gpu_addmm"


@pytest.mark.gpu
@H.requires_torch
def test_dense_gpu_float64_selects_addmm():
    H.require_cuda()
    solution = _solve(
        _dense_problem(8), device="gpu", dtype="float64", n_steps=1
    )
    assert solution.receipt.operator == "dense_gpu_addmm"


@pytest.mark.gpu
@H.requires_torch
def test_sparse_gpu_selects_documented_operator():
    H.require_cuda()
    solution = _solve(
        _sparse_problem(8, seed=5, dtype=np.float32),
        device="gpu",
        storage="sparse",
        dtype="float32",
        n_steps=1,
    )
    assert solution.receipt.operator in {"sparse_gpu_csr", "sparse_gpu_fused"}
