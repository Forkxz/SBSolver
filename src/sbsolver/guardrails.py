"""Numerical guardrails: spectral step size, initialization, memory, degeneracy.

All sparse computations here are ``O(nnz)``: the Frobenius norm uses
``J.data`` directly and the Gershgorin bound uses row absolute sums of the
CSR structure.  No ``N x N`` dense allocation is made for a sparse problem.
"""

from __future__ import annotations

import math
import os

import numpy as np
import scipy.sparse as sp

from .energy import frobenius_sq
from .errors import ConfigurationError, MemoryGuardError, NonFiniteError
from .rng import initial_states as _initial_states
from .variants.base import sgni

__all__ = [
    "gershgorin_lambda_min",
    "compute_c0",
    "critical_dt",
    "resolve_dt",
    "resolve_init_range",
    "resolve_initial_states",
    "dense_memory_estimate_bytes",
    "available_memory_bytes",
    "effective_memory_limit",
    "check_memory_guard",
    "is_degenerate",
    "degenerate_spins",
    "assert_finite",
    "SPARSE_DENSE_REFUSAL_N",
]

#: Sparse problems at or above this size are never routed to a dense backend.
SPARSE_DENSE_REFUSAL_N = 20_000


def _n_of(J) -> int:
    return int(J.shape[0])


def gershgorin_lambda_min(J) -> float:
    """Deterministic ``O(nnz)`` lower bound on ``lambda_min(J)``.

    With ``diag(J) == 0``:
    ``lambda_min >= min_i(-sum_{j != i} |J_ij|) = -max_i(row_abs_i)``.
    """
    if sp.issparse(J):
        row_abs = np.asarray(abs(J).sum(axis=1)).ravel()
    else:
        row_abs = np.sum(np.abs(np.asarray(J)), axis=1)
    if row_abs.size == 0:
        return 0.0
    return -float(np.max(row_abs))


def compute_c0(J, h) -> float:
    """``c0 = 0.5 * sqrt(N - 1) / sqrt(||J||_F^2 + 0.5 * ||h||_2^2)``."""
    n = _n_of(J)
    if n <= 1:
        return 0.0
    h64 = np.asarray(h, dtype=np.float64).reshape(-1)
    denom_sq = frobenius_sq(J) + 0.5 * float(np.dot(h64, h64))
    if not np.isfinite(denom_sq):
        raise NonFiniteError(
            "non-finite norm while computing c0",
            remedy="remove non-finite coupling/field entries",
        )
    if denom_sq <= 0.0:
        return 0.0
    return 0.5 * math.sqrt(n - 1) / math.sqrt(denom_sq)


def critical_dt(c0: float, lambda_min: float) -> float:
    """``dt_crit = 2 / sqrt(max(1e-12, 1 - c0 * lambda_min(J)))``."""
    inner = 1.0 - float(c0) * float(lambda_min)
    return 2.0 / math.sqrt(max(1e-12, inner))


def resolve_dt(user_dt: float | None, dt_crit: float) -> tuple[float, tuple[str, ...]]:
    """Resolve the time step and emit the 0.85-stability warning if needed."""
    if user_dt is None:
        return float(min(0.5, 0.5 * float(dt_crit))), ()
    dt = float(user_dt)
    warnings: list[str] = []
    threshold = 0.85 * float(dt_crit)
    if dt > threshold:
        warnings.append(
            f"stability warning: dt={dt:.6g} exceeds 0.85 * dt_crit "
            f"({threshold:.6g}); the requested dt is honored"
        )
    return dt, tuple(warnings)


def resolve_init_range(user_init_range: float | None, spec) -> float:
    """Resolve the initialization half-width and enforce ``r0 >= 2 * tau0``."""
    tau0 = float(getattr(spec, "tau0", 0.0))
    if user_init_range is None:
        return float(max(float(spec.default_r0), 2.0 * tau0))
    r0 = float(user_init_range)
    if tau0 > 0.0 and r0 < 2.0 * tau0:
        raise ConfigurationError(
            f"init_range={r0!r} is inside the step-1 dead zone; variant "
            f"{getattr(spec, 'name', '?')!r} requires r0 >= 2 * tau0 = {2.0 * tau0}",
            remedy=f"choose init_range >= {2.0 * tau0}",
        )
    return r0


def resolve_initial_states(x0, seed: int, n_spins: int, batch_size: int, r0: float):
    """Generate ``(x0, y0)`` of shape ``(N, B)``; a user ``x0`` overrides draws.

    The deterministic SplitMix64 stream is always consumed for the full
    ``(x, y)`` tensor so that supplying ``x0`` does not perturb later seeds.
    """
    x, y = _initial_states(int(seed), int(n_spins), int(batch_size), float(r0))
    if x0 is not None:
        arr = np.asarray(x0, dtype=np.float64)
        if arr.ndim == 1:
            x[:, :] = arr[:, None]
        else:
            x[:, :] = arr
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise NonFiniteError(
            "initial state contains NaN or inf",
            remedy="supply a finite x0 or check the seed/init_range",
        )
    return x, y


def dense_memory_estimate_bytes(
    n_spins: int, batch_size: int, itemsize: int, *, includes_matrix: bool = True
) -> int:
    """Dense memory estimate.

    ``J: N*N*itemsize`` (+ ``N*itemsize`` for h) plus
    ``4*N*batch_size*itemsize`` state buffers.
    """
    n = int(n_spins)
    b = int(batch_size)
    state = 4 * n * b * int(itemsize)
    matrix = n * n * int(itemsize) + n * int(itemsize) if includes_matrix else 0
    return int(matrix + state)


def available_memory_bytes(device: str) -> int | None:
    """Available memory in bytes (free VRAM for GPU, available RAM for CPU).

    Returns ``None`` when the value cannot be determined; callers then fall
    back to ``max_dense_bytes`` alone.
    """
    if device == "gpu":
        try:
            import torch  # lazy: CPU-only installs have no torch

            if not torch.cuda.is_available():
                return None
            free, _total = torch.cuda.mem_get_info()
            return int(free)
        except Exception:
            return None
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, ValueError, OSError):
        return None
    return None


def effective_memory_limit(max_dense_bytes: int, device: str) -> int:
    """``min(max_dense_bytes, 0.5 * available_memory)``."""
    limit = int(max_dense_bytes)
    available = available_memory_bytes(device)
    if available is not None and available > 0:
        limit = min(limit, int(0.5 * available))
    return limit


def check_memory_guard(
    *,
    storage: str,
    source_is_sparse: bool,
    n_spins: int,
    batch_size: int,
    itemsize: int,
    max_dense_bytes: int,
    device: str,
) -> None:
    """Raise :class:`MemoryGuardError` before any large dense allocation."""
    if storage != "dense":
        return
    n = int(n_spins)
    if source_is_sparse and n >= SPARSE_DENSE_REFUSAL_N:
        raise MemoryGuardError(
            f"sparse problem with N={n} cannot be routed to storage='dense' "
            f"(limit {SPARSE_DENSE_REFUSAL_N})",
            remedy='use storage="sparse" for large sparse problems',
        )
    estimate = dense_memory_estimate_bytes(n, int(batch_size), int(itemsize))
    limit = effective_memory_limit(int(max_dense_bytes), device)
    if estimate > limit:
        raise MemoryGuardError(
            f"dense solve would allocate about {estimate} bytes but the effective "
            f"memory limit is {limit} bytes",
            remedy='reduce batch_size or max_dense_bytes, or use storage="sparse"',
        )


def is_degenerate(J, n_spins: int) -> bool:
    """``N == 1`` or ``||J||_F == 0`` (covers sparse nnz == 0 and all-zero dense J)."""
    if int(n_spins) == 1:
        return True
    return frobenius_sq(J) == 0.0


def degenerate_spins(h, n_spins: int) -> np.ndarray:
    """Analytic optimum ``s_i = sgni(h_i)`` with ``sgni(0) = +1``."""
    values = sgni(np.asarray(h, dtype=np.float64).reshape(int(n_spins)))
    return values.astype(np.int8)


def assert_finite(name: str, array, remedy: str = "") -> None:
    """Fail fast on non-finite state/field values."""
    arr = np.asarray(array)
    if arr.size and not np.all(np.isfinite(arr)):
        raise NonFiniteError(
            f"non-finite values detected in {name}",
            remedy=remedy or "reduce dt, check the problem data, and retry",
        )
