"""Reference helpers shared by the test suite.

Every formula in this module is a transcription of the reference dynamics:

* SplitMix64 stream, activation/pump/heating formulas, wall-reset order, and
  the ASB reference path.
* ``c0``, ``dt_crit``, default ``dt``, and the memory model.
* Canonical energy and offsets.

The module imports only NumPy/SciPy at import time. ``sbsolver`` is imported
lazily by helpers that need it, so test collection does not depend on the
implementation being present yet.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

# ---------------------------------------------------------------------------
# Repository paths and optional-dependency probing
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "data"

RUN_PERF = os.environ.get("SBSOLVER_RUN_PERF") == "1"
RUN_M3 = os.environ.get("SBSOLVER_RUN_M3") == "1" or RUN_PERF

HAS_TORCH = importlib.util.find_spec("torch") is not None


def subprocess_env() -> dict:
    """Environment for subprocesses that must import ``sbsolver`` from src/."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + existing if existing else "")
    return env


def cuda_available() -> bool:
    """Lazily import torch and report CUDA availability (never at collection)."""
    if not HAS_TORCH:
        return False
    try:
        import torch  # noqa: PLC0415 - intentionally lazy

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - broken torch install
        return False


def require_cuda() -> None:
    """Skip the calling GPU test unless CUDA is actually usable."""
    if not HAS_TORCH:
        pytest.skip("PyTorch (the 'gpu' extra) is not installed")
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        pytest.skip("no CUDA-capable GPU is visible")


# Collection-time gating uses find_spec only; CUDA is probed lazily above.
requires_torch = pytest.mark.skipif(
    not HAS_TORCH, reason="PyTorch (the 'gpu' extra) is not installed"
)
requires_perf = pytest.mark.skipif(
    not RUN_PERF,
    reason="performance acceptance tests run only with SBSOLVER_RUN_PERF=1",
)
requires_m3 = pytest.mark.skipif(
    not RUN_M3,
    reason="Kernel acceptance tests run only with SBSOLVER_RUN_M3=1 (or SBSOLVER_RUN_PERF=1)",
)


# ---------------------------------------------------------------------------
# SplitMix64 reference stream (the variant contract)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15
_MUL1 = 0xBF58476D1CE4E5B9
_MUL2 = 0x94D049BB133111EB


def splitmix64_next(state: int) -> int:
    """Reference SplitMix64 mix function with 64-bit wraparound."""
    z = (int(state) + _GOLDEN_GAMMA) & _MASK64
    z = ((z ^ (z >> 30)) * _MUL1) & _MASK64
    z = ((z ^ (z >> 27)) * _MUL2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def splitmix64(value: int) -> int:
    """The contract's ``splitmix64(v)`` seed-splitting call."""
    return splitmix64_next(value)


def trajectory_seed(master_seed: int, trajectory: int) -> int:
    """``seed_t = splitmix64(seed + t)`` from the contract."""
    return splitmix64((int(master_seed) + int(trajectory)) & _MASK64)


def reference_initial_state(master_seed: int, trajectory: int, n: int, r0: float):
    """Contract stream: ``state = seed_t`` then alternating x_i, y_i draws.

    ``u = (state >> 11) * 2**-53``; ``x_i = r0 * (2u - 1)``;
    ``y_i = r0 * (2u - 1)``.
    """
    state = trajectory_seed(master_seed, trajectory)
    inv = 1.0 / float(1 << 53)
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        state = splitmix64_next(state)
        x[i] = r0 * (2.0 * ((state >> 11) * inv) - 1.0)
        state = splitmix64_next(state)
        y[i] = r0 * (2.0 * ((state >> 11) * inv) - 1.0)
    return x, y


def reference_initial_signs(master_seed: int, trajectory: int, n: int, r0: float):
    """Signs of the contract's initial positions (``sgni(0) = +1``)."""
    x, _ = reference_initial_state(master_seed, trajectory, n, r0)
    return sgni(x).astype(np.int8)


def sgni(values):
    """``sgni(x) = +1 if x >= 0 else -1``; never returns zero."""
    arr = np.asarray(values)
    return np.where(arr >= 0, 1, -1)


# ---------------------------------------------------------------------------
# Energies and guardrails
# ---------------------------------------------------------------------------


def canonical_energy(J, h, spins) -> float:
    """``E_std = -0.5 * s^T J s - h^T s`` in the canonical convention."""
    s = np.asarray(spins, dtype=np.float64)
    if sp.issparse(J):
        Js = np.asarray(J.dot(s))
    else:
        Js = np.asarray(J, dtype=np.float64).dot(s)
    return float(-0.5 * np.dot(s, Js) - np.dot(np.asarray(h, dtype=np.float64), s))


def guardrail_constants(J, h):
    """Return ``(c0, dt_crit)`` from the configuration contract.

    ``lambda_min`` is the Gershgorin lower bound ``min_i(-sum_{j != i} |J_ij|)``
    evaluated with the zero diagonal.
    """
    J = sp.csr_array(J) if sp.issparse(J) else np.asarray(J, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    n = J.shape[0]
    if sp.issparse(J):
        fro2 = float(np.sum(J.data.astype(np.float64) ** 2))
        abs_row_sums = np.asarray(abs(J).sum(axis=1)).ravel()
    else:
        fro2 = float(np.sum(J * J))
        abs_row_sums = np.sum(np.abs(J), axis=1)
    lam_min = float(np.min(-abs_row_sums))
    denom = math.sqrt(fro2 + 0.5 * float(np.dot(h, h)))
    if denom == 0.0:
        raise ZeroDivisionError("degenerate problem has no defined c0")
    c0 = 0.5 * math.sqrt(n - 1) / denom
    dt_crit = 2.0 / math.sqrt(max(1e-12, 1.0 - c0 * lam_min))
    return c0, dt_crit


DEFAULT_DT_ASB = 0.25


def default_dt(J, h, variant: str) -> float:
    """Resolved default step size for a non-degenerate problem."""
    if variant == "asb":
        return DEFAULT_DT_ASB
    _, dt_crit = guardrail_constants(J, h)
    return min(0.5, 0.5 * dt_crit)


# ---------------------------------------------------------------------------
# Variant catalogue constants (the variant contract)
# ---------------------------------------------------------------------------

TIER_A = ("dsb", "tsb-log", "tsb-lin", "tsb-exp", "bsb")
TIER_B = ("gbsb", "hbsb", "hdsb", "lsb")
TIER_C = ("usb", "asb")
ALL_VARIANTS = TIER_A + TIER_B + TIER_C

DEFAULT_INIT_RANGE = {
    "dsb": 0.1,
    "tsb-log": 0.01,
    "tsb-lin": 0.01,
    "tsb-exp": 0.8,
    "bsb": 0.01,
    "gbsb": 0.01,
    "hbsb": 1.0,
    "hdsb": 1.0,
    "lsb": 0.01,
    "usb": 0.1,
    "asb": 0.01,
}

# variant_params defaults (the variant contract schema table).
VARIANT_PARAM_DEFAULTS = {
    "dsb": {"delta": 1.0},
    "tsb-log": {"delta": 1.0},
    "tsb-lin": {"delta": 1.0},
    "tsb-exp": {"delta": 1.0},
    "bsb": {"delta": 1.0},
    "gbsb": {"delta": 1.0, "A": 0.2},
    "hbsb": {"delta": 1.0, "gamma": 0.06},
    "hdsb": {"delta": 1.0, "gamma": 0.06},
    "lsb": {"delta": 1.0, "threshold": 8},
    "usb": {"delta": 1.0, "threshold": 10},
    "asb": {"delta": 1.0, "K": 1.0, "M": 4},
}


def resolved_params(variant: str, overrides=None) -> dict:
    params = dict(VARIANT_PARAM_DEFAULTS[variant])
    if overrides:
        params.update(overrides)
    return params


# ---------------------------------------------------------------------------
# Independent model simulator (test-side Tier-1 oracle)
# ---------------------------------------------------------------------------


def _activation(x, k, n_steps, variant, params):
    if variant in ("bsb", "gbsb", "hbsb", "asb"):
        return x.copy()
    if variant in ("dsb", "hdsb"):
        return sgni(x).astype(np.float64)
    if variant in ("tsb-log", "tsb-lin", "tsb-exp"):
        i = k - 1
        frac = i / float(n_steps)
        if variant == "tsb-log":
            tau = 0.7 * math.log2(frac + 1.0)
        elif variant == "tsb-lin":
            tau = 0.7 * frac
        else:
            tau = 0.7 * (2.0 ** (frac - 1.0))
        return np.where(np.abs(x) <= tau, 0.0, sgni(x).astype(np.float64))
    if variant == "usb":
        tau = int(params["threshold"])
        p = np.round((2 * tau + 1) * np.abs(x) / 2.0)
        quantized = sgni(x).astype(np.float64) * 2.0 * p / (2 * tau + 1)
        return np.where(p <= tau - 1, quantized, sgni(x).astype(np.float64))
    if variant == "lsb":
        threshold = int(params["threshold"])
        ax = np.abs(x)
        log2_abs = np.zeros_like(ax)
        positive = ax > 0
        log2_abs[positive] = np.log2(ax[positive])
        levels = np.ceil(log2_abs)
        active = positive & (levels > -threshold)
        scale = np.where(active, np.power(2.0, levels), 0.0)
        return sgni(x).astype(np.float64) * scale
    raise ValueError(f"unsupported variant {variant!r}")


def reference_solve(
    J,
    h,
    *,
    variant: str,
    n_steps: int,
    dt: float | None = None,
    init_range: float | None = None,
    seed: int = 0,
    batch_size: int = 1,
    variant_params=None,
):
    """Independent NumPy implementation of the frozen SB skeleton.

    Returns final spin values with shape ``(batch_size, n)`` and dtype int8.
    Sparse inputs are densified *in the test oracle only*; tests that compare
    trajectories against this oracle use dense fixtures.
    """
    if sp.issparse(J):
        J = np.asarray(J.toarray(), dtype=np.float64)
    else:
        J = np.asarray(J, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    n = J.shape[0]
    params = resolved_params(variant, variant_params)
    delta = float(params["delta"])
    r0 = float(init_range) if init_range is not None else DEFAULT_INIT_RANGE[variant]
    dt_eff = float(dt) if dt is not None else default_dt(J, h, variant)
    c0, _ = guardrail_constants(J, h)

    if variant == "asb":
        spins = _reference_solve_asb(J, h, params, n_steps, dt_eff, r0, seed, batch_size, c0)
        return spins

    heated = variant in ("hbsb", "hdsb")
    gamma = float(params["gamma"]) if heated else 0.0
    spins = np.empty((batch_size, n), dtype=np.int8)
    for t in range(batch_size):
        x, y = reference_initial_state(seed, t, n, r0)
        p_per_spin = np.ones(n, dtype=np.float64)
        for k in range(1, n_steps + 1):
            if heated:
                y_prev = y.copy()
            u = _activation(x, k, n_steps, variant, params)
            field = J.dot(u) + h
            p_k = k / float(n_steps)
            if variant == "gbsb":
                a_coeff = float(params["A"])
                p_per_spin = p_per_spin - (1.0 - a_coeff * x * x) * p_per_spin / float(
                    n_steps - k + 1
                )
                pump = -p_per_spin * x
            else:
                pump = -(delta - p_k) * x
            y = y + (pump + c0 * field) * dt_eff
            x = x + (delta * y) * dt_eff
            if heated:
                y = y + (gamma * dt_eff) * y_prev
            outside = np.abs(x) > 1.0
            if np.any(outside):
                x[outside] = sgni(x[outside]).astype(np.float64)
                y[outside] = 0.0
        spins[t] = sgni(x).astype(np.int8)
    return spins


def _reference_solve_asb(J, h, params, n_steps, dt_eff, r0, seed, batch_size, c0):
    n = J.shape[0]
    delta = float(params["delta"])
    K = float(params["K"])
    M = int(params["M"])
    dm = dt_eff / float(M)
    spins = np.empty((batch_size, n), dtype=np.int8)
    for t in range(batch_size):
        x, y = reference_initial_state(seed, t, n, r0)
        for k in range(1, n_steps + 1):
            p_k = k / float(n_steps)
            for _ in range(M):
                x = x + dm * y * delta
                y = y - (K * np.power(x, 3) + (delta - p_k) * x) * dm
            y = y + c0 * dt_eff * (J.dot(x) + h)
        spins[t] = sgni(x).astype(np.int8)
    return spins


# ---------------------------------------------------------------------------
# Deterministic fixtures
# ---------------------------------------------------------------------------


def make_ring(n: int, weight: float = 1.0, dtype=np.float64) -> np.ndarray:
    """Antiferromagnetic/ferromagnetic ring; ``J_ij > 0`` favors equal spins."""
    J = np.zeros((n, n), dtype=dtype)
    for i in range(n):
        j = (i + 1) % n
        if i != j:
            J[i, j] = weight
            J[j, i] = weight
    return J


def make_path(n: int, weight: float = 1.0, dtype=np.float64) -> np.ndarray:
    J = np.zeros((n, n), dtype=dtype)
    for i in range(n - 1):
        J[i, i + 1] = weight
        J[i + 1, i] = weight
    return J


def make_star(n: int, weight: float = 1.0, dtype=np.float64) -> np.ndarray:
    """Star graph: a dense-ish Gershgorin spectrum without a dense matrix."""
    J = np.zeros((n, n), dtype=dtype)
    for j in range(1, n):
        J[0, j] = weight
        J[j, 0] = weight
    return J


def make_random_symmetric(n: int, seed: int = 0, scale: float = 1.0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    W = rng.normal(scale=scale, size=(n, n))
    J = (W + W.T) / 2.0
    np.fill_diagonal(J, 0.0)
    return J.astype(dtype)


def to_csr(J) -> sp.csr_array:
    """Canonical CSR form (both triangles stored, zero diagonal omitted)."""
    return sp.csr_array(J)


def small_sparse_ising(n: int = 16, seed: int = 3) -> sp.csr_array:
    return to_csr(make_random_symmetric(n, seed=seed, scale=1.0))


# ---------------------------------------------------------------------------
# Densification trap used by the sparse-path runtime gate
# ---------------------------------------------------------------------------


def forbid_densification(monkeypatch, n: int) -> None:
    """Patch densifying APIs so any sparse-path densification fails loudly."""

    def boom(*args, **kwargs):
        raise AssertionError("sparse path attempted to densify the coupling matrix")

    for cls in (sp.csr_array, sp.csr_matrix):
        for name in ("toarray", "todense"):
            if hasattr(cls, name):
                monkeypatch.setattr(cls, name, boom, raising=True)

    def make_array_guard(real_func, name):
        def guarded(obj, *args, **kwargs):
            if sp.issparse(obj):
                raise AssertionError(
                    f"np.{name}() called on a sparse object on a sparse path"
                )
            return real_func(obj, *args, **kwargs)

        return guarded

    for name in ("asarray", "asanyarray", "array"):
        real_func = getattr(np, name)
        monkeypatch.setattr(np, name, make_array_guard(real_func, name))

    for name in ("zeros", "empty", "ones", "full"):
        real_alloc = getattr(np, name)

        def make_guard(alloc):
            def guard(shape, *args, **kwargs):
                if isinstance(shape, tuple) and len(shape) >= 2:
                    total = 1
                    for dim in shape:
                        total *= int(dim)
                    if total >= n * n:
                        raise AssertionError(
                            f"np.{alloc.__name__}{shape} would materialise an O(N^2) dense array"
                        )
                return alloc(shape, *args, **kwargs)

            return guard

        monkeypatch.setattr(np, name, make_guard(real_alloc))


# ---------------------------------------------------------------------------
# Optional torch helpers (never imported at collection time)
# ---------------------------------------------------------------------------


def torch_module():
    import torch  # noqa: PLC0415

    return torch


def python_executable() -> str:
    return sys.executable
