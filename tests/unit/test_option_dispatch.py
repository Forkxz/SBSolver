"""Unit tests for option-state operator dispatch."""

from __future__ import annotations

import pytest

import sbsolver as sb
from sbsolver.backends import select_operator
from sbsolver.backends.protocol import operator_profile, select_operator_name


def _sel(storage, device, variant, dtype, batch, n, inc=False, frz=False, nnz=0):
    return select_operator_name(
        storage,
        device,
        variant,
        dtype,
        batch,
        n,
        nnz,
        incremental=inc,
        freeze_wall_spins=frz,
    )


def test_option_state_table_all_operator_classes():
    # dense / cpu B=1
    assert _sel("dense", "cpu", "dsb", "float64", 1, 256) == "dense_cpu_fused"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 257) == "dense_cpu_blas"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 300) != "dense_cpu_dsb_inc"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 8, inc=True) == "dense_cpu_dsb_inc"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 300, inc=True) == "dense_cpu_dsb_inc"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 8, frz=True) == "dense_cpu_freeze_only"
    assert _sel("dense", "cpu", "dsb", "float64", 1, 8, inc=True, frz=True) == "dense_cpu_dsb_inc_freeze"
    # dense / cpu B>1
    assert _sel("dense", "cpu", "dsb", "float64", 2, 8) == "dense_cpu_blas"
    assert _sel("dense", "cpu", "dsb", "float64", 2, 8, inc=True) == "dense_cpu_dsb_inc_batch"
    assert _sel("dense", "cpu", "dsb", "float64", 2, 8, frz=True) == "dense_cpu_freeze_only_batch"
    assert _sel("dense", "cpu", "dsb", "float64", 2, 8, inc=True, frz=True) == "dense_cpu_dsb_inc_freeze_batch"
    # sparse / cpu
    assert _sel("sparse", "cpu", "dsb", "float64", 1, 8) == "sparse_cpu_fused_csr"
    assert _sel("sparse", "cpu", "dsb", "float64", 1, 8, inc=True) == "sparse_cpu_dsb_inc"
    assert _sel("sparse", "cpu", "dsb", "float64", 1, 8, frz=True) == "sparse_cpu_freeze_only"
    assert _sel("sparse", "cpu", "dsb", "float64", 1, 8, inc=True, frz=True) == "sparse_cpu_dsb_inc_freeze"
    # dense / gpu
    assert _sel("dense", "gpu", "dsb", "float32", 1, 8) == "dense_gpu_addmm"
    assert _sel("dense", "gpu", "dsb", "float32", 1, 8, inc=True) == "dense_gpu_dsb_inc"
    assert _sel("dense", "gpu", "dsb", "float32", 1, 8, frz=True) == "dense_gpu_freeze_only"
    assert _sel("dense", "gpu", "dsb", "float32", 1, 8, inc=True, frz=True) == "dense_gpu_dsb_inc_freeze"
    # sparse / gpu
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8) in {"sparse_gpu_fused", "sparse_gpu_csr"}
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8, inc=True) == "sparse_gpu_dsb_inc"
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8, frz=True) == "sparse_gpu_freeze_only"
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8, inc=True, frz=True) == "sparse_gpu_dsb_inc_freeze"


@pytest.mark.parametrize("batch", [1, 2, 10])
@pytest.mark.parametrize("n", [8, 256, 257, 1024])
def test_both_off_never_selects_dense_cpu_dsb_inc(batch, n):
    op = _sel("dense", "cpu", "dsb", "float64", batch, n)
    assert op in {"dense_cpu_fused", "dense_cpu_blas"}
    assert op != "dense_cpu_dsb_inc"


def test_option_dispatch_requires_kwargs_and_public_wrapper():
    assert select_operator(
        "dense", "cpu", "dsb", "float64", 1, 8, incremental=True
    ) == "dense_cpu_dsb_inc"
    assert select_operator(
        "dense", "cpu", "dsb", "float64", 1, 8, freeze_wall_spins=True
    ) == "dense_cpu_freeze_only"


@pytest.mark.parametrize(
    "variant",
    ["tsb-log", "tsb-lin", "tsb-exp", "bsb", "gbsb", "hbsb", "hdsb", "lsb", "usb", "asb"],
)
def test_dispatch_rejects_options_for_non_dsb(variant):
    with pytest.raises(sb.ConfigurationError) as excinfo:
        _sel("dense", "cpu", variant, "float64", 1, 8, inc=True)
    assert "dsb" in excinfo.value.message.lower()
    assert "only supported" in excinfo.value.message.lower()


def test_selected_operators_are_in_profile_membership():
    for storage, device in (
        ("dense", "cpu"),
        ("sparse", "cpu"),
        ("dense", "gpu"),
        ("sparse", "gpu"),
    ):
        members = operator_profile(storage, device).operators
        dtype = "float64" if device == "cpu" else "float32"
        for inc, frz in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            op = _sel(storage, device, "dsb", dtype, 1, 8, inc, frz)
            assert op in members


def test_dense_gpu_new_operator_ids_in_profile():
    members = operator_profile("dense", "gpu").operators
    for op in (
        "dense_gpu_dsb_inc",
        "dense_gpu_freeze_only",
        "dense_gpu_dsb_inc_freeze",
    ):
        assert op in members


def test_sparse_gpu_triton_available_branch(monkeypatch):
    from sbsolver.backends.kernels import sparse_gpu

    monkeypatch.setattr(sparse_gpu, "fused_available", lambda: True)
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8) == "sparse_gpu_fused"
    monkeypatch.setattr(sparse_gpu, "fused_available", lambda: False)
    assert _sel("sparse", "gpu", "dsb", "float32", 1, 8) == "sparse_gpu_csr"


def test_public_receipt_operator_matches_dispatch_cpu_branches():
    import _sbhelpers as H

    small = sb.Problem.from_ising(H.make_ring(8))
    large = sb.Problem.from_ising(H.make_ring(300))
    base = dict(
        variant="dsb", storage="dense", device="cpu", dtype="float64", n_steps=1
    )
    assert sb.solve(small, sb.SolverConfig(**base)).receipt.operator == "dense_cpu_fused"
    assert sb.solve(large, sb.SolverConfig(**base)).receipt.operator == "dense_cpu_blas"
    inc = sb.SolverConfig(**base, incremental=True)
    assert sb.solve(small, inc).receipt.operator == "dense_cpu_dsb_inc"
    assert sb.solve(large, inc).receipt.operator == "dense_cpu_dsb_inc"
    batch = sb.SolverConfig(**base, batch_size=2, return_all=True, incremental=True)
    assert sb.solve(small, batch).receipt.operator == "dense_cpu_dsb_inc_batch"
