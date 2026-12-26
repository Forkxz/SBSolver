"""Contract tests for the public error hierarchy and its triggers.

Validates ``the public API contract`` (error hierarchy and minimal trigger table) and
the ``Error Taxonomy`` entity in ``the data model``.
"""

from __future__ import annotations

import numpy as np
import pytest

import _sbhelpers as H
import sbsolver as sb


# ---------------------------------------------------------------------------
# Hierarchy and built-in bases
# ---------------------------------------------------------------------------


def test_all_errors_inherit_from_sbsolver_error():
    for name in (
        "ConfigurationError",
        "BackendUnavailableError",
        "MemoryGuardError",
        "ProblemValidationError",
        "NonFiniteError",
        "SolveInterruptedError",
    ):
        cls = getattr(sb, name)
        assert issubclass(cls, sb.SBSolverError), name


def test_builtin_bases_match_contract():
    assert issubclass(sb.ConfigurationError, RuntimeError)
    assert issubclass(sb.BackendUnavailableError, RuntimeError)
    assert issubclass(sb.MemoryGuardError, MemoryError)
    assert issubclass(sb.ProblemValidationError, Exception)
    assert issubclass(sb.NonFiniteError, Exception)
    assert issubclass(sb.SolveInterruptedError, Exception)


def test_configuration_error_is_not_a_memory_error_and_vice_versa():
    assert not issubclass(sb.ConfigurationError, MemoryError)
    assert not issubclass(sb.MemoryGuardError, RuntimeError)


# ---------------------------------------------------------------------------
# Triggered errors expose message and remedy
# ---------------------------------------------------------------------------


def _assert_actionable(err):
    assert isinstance(err, sb.SBSolverError)
    assert isinstance(err.message, str) and err.message.strip()
    assert isinstance(err.remedy, str) and err.remedy.strip()


def test_configuration_error_from_unknown_variant():
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(variant="not-a-variant", storage="dense", device="cpu")
    _assert_actionable(exc.value)


def test_configuration_error_from_invalid_range():
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(variant="dsb", storage="dense", device="cpu", n_steps=0)
    _assert_actionable(exc.value)


@pytest.mark.parametrize("storage", ["dense", "sparse"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_configuration_error_from_unsupported_dtype_matrix(storage, device):
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(variant="dsb", storage=storage, device=device, dtype="uint8")
    _assert_actionable(exc.value)
    text = (exc.value.remedy + " " + exc.value.message).lower()
    assert any(token in text for token in ("float32", "float64", "dtype", "backend"))


def test_configuration_error_from_sparse_layout_with_dense_storage():
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", sparse_layout="rcm"
        )
    _assert_actionable(exc.value)


def test_configuration_error_from_tf32_misuse():
    with pytest.raises(sb.ConfigurationError) as exc:
        sb.SolverConfig(
            variant="dsb", storage="dense", device="cpu", tf32=True
        )
    _assert_actionable(exc.value)


def test_problem_validation_error_from_non_symmetric_coupling():
    J = H.make_ring(4)
    J[0, 1] += 0.5
    with pytest.raises(sb.ProblemValidationError) as exc:
        sb.Problem.from_ising(J)
    _assert_actionable(exc.value)


def test_non_finite_error_from_nan_coupling():
    J = H.make_ring(4)
    J[0, 2] = np.nan
    with pytest.raises(sb.NonFiniteError) as exc:
        sb.Problem.from_ising(J)
    _assert_actionable(exc.value)


def test_memory_guard_error_is_a_memory_error():
    problem = sb.Problem.from_ising(H.make_ring(32))
    cfg = sb.SolverConfig(
        variant="dsb",
        storage="dense",
        device="cpu",
        max_dense_bytes=1024,
        n_steps=1,
    )
    with pytest.raises(sb.MemoryGuardError) as exc:
        sb.solve(problem, cfg)
    _assert_actionable(exc.value)
    assert isinstance(exc.value, MemoryError)
    assert "sparse" in (exc.value.remedy + " " + exc.value.message).lower()


def test_tier_c_gpu_is_no_longer_a_configuration_error():
    # Tier-C variants are supported on all four
    # backends; a GPU request must be accepted at construction time. On a
    # machine without CUDA the solve raises BackendUnavailableError instead.
    for variant in ("usb", "asb"):
        for storage in ("dense", "sparse"):
            cfg = sb.SolverConfig(
                variant=variant, storage=storage, device="gpu", n_steps=2
            )
            assert cfg.device == "gpu"


def test_solve_interrupted_error_is_reserved_for_pre_step_interrupts():
    # The type must exist and share the SBSolverError surface; the integration
    # suite exercises the post-step "interrupted" status path.
    assert issubclass(sb.SolveInterruptedError, sb.SBSolverError)


# ---------------------------------------------------------------------------
# No silent fallback in the error paths
# ---------------------------------------------------------------------------


def test_failed_gpu_request_never_returns_cpu_solution():
    # On a CPU-only machine this raises BackendUnavailableError; on a GPU
    # machine the request is honored (device == "gpu"). It must never report
    # device="cpu" for a GPU request.
    problem = sb.Problem.from_ising(H.make_ring(6).astype(np.float32))
    cfg = sb.SolverConfig(
        variant="dsb", storage="dense", device="gpu", n_steps=2
    )
    if not H.cuda_available():
        with pytest.raises(sb.BackendUnavailableError):
            sb.solve(problem, cfg)
    else:
        solution = sb.solve(problem, cfg)
        assert solution.receipt.device == "gpu"
