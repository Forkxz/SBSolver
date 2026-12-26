"""Frozen internal protocol shared by the solver core and the four backends.

This module deliberately imports nothing from other ``sbsolver`` modules so
that it can be used by the backends without creating import cycles.  The
public shapes and the dispatch table are frozen by this module.

Everything in this module is stateless.  No global mutable state is kept;
the GPU availability probe imports :mod:`torch` lazily on every call.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Mapping, NoReturn

import numpy as np

try:  # scipy is a hard runtime dependency, but keep import failures explicit.
    import scipy.sparse as _sp
except Exception:  # pragma: no cover - scipy is required by the project
    _sp = None


# ---------------------------------------------------------------------------
# Frozen data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedVariant:
    """Fully resolved variant description passed to the backends."""

    name: str            # catalogue name, e.g. "dsb"
    activation: str      # "identity" | "sign" | "ternary_lin" | "ternary_log"
                         # | "ternary_exp" | "uniform" | "log"
    pump: str            # "global" | "per_spin"
    heating: bool
    delta: float
    A: float             # GBSB only, default 0.2
    gamma: float         # heated variants, default 0.06
    threshold: int       # usb/lsb
    K: float             # asb
    M: int               # asb
    tau0: float          # step-1 dead-zone threshold (0.35 for tsb-exp, else 0.0)
    r0: float            # resolved initialization half-width


@dataclass(frozen=True)
class SolveContext:
    """Everything a backend needs for one solve.

    ``J``/``h`` are already permuted into the internal order. Low-precision
    requests stage real coefficients in float32 for backend-local packing;
    otherwise they have the requested dtype. ``x0``/``y0`` are CPU-generated
    float64. Backends never seed or draw random numbers and never mutate any
    array reachable through this context.
    """

    J: object            # numpy ndarray (N,N) or scipy.sparse.csr_array (N,N)
    h: np.ndarray        # (N,), internal order, same dtype as J
    storage: str         # "dense" | "sparse"
    device: str          # "cpu" | "gpu"
    dtype: np.dtype      # requested compute dtype
    batch_size: int
    n_steps: int
    dt: float
    c0: float
    x0: np.ndarray       # (N, B) float64, internal order, CPU-generated
    y0: np.ndarray       # (N, B) float64, internal order, CPU-generated
    variant: ResolvedVariant
    early_stop: object | None   # attributes: sampling_period, convergence_threshold,
                                # min_steps, patience
    timeout_s: float | None
    tf32: bool
    seed: int
    start_time: float    # time.monotonic() at solve start
    incremental: bool = False
    freeze_wall_spins: bool = False
    diagnostics: bool = False
    trace_capture: object | None = None   # test-only trace hook; None in production
    max_dense_bytes: int = 0              # zero disables optional dense packing


@dataclass(frozen=True)
class BackendOutcome:
    """Backend result in internal order; the caller re-permutes and decodes."""

    spins: np.ndarray    # (N, B) int8, internal order, values in {-1, +1}
    energies: np.ndarray # (B,) float64 canonical E_std per trajectory
    steps_run: int
    status: str          # "converged" | "max_steps" | "timeout" | "interrupted"
    warnings: tuple[str, ...] = ()
    diagnostics: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class OperatorProfile:
    """Static backend profile for a ``(storage, device)`` dispatch key."""

    storage: str
    device: str
    profile: str                 # "dense_cpu" | "sparse_cpu" | "dense_gpu" | "sparse_gpu"
    operators: tuple[str, ...]   # concrete operators this profile may select
    supported_dtypes: tuple[str, ...]


# ---------------------------------------------------------------------------
# Slot codes shared with the compiled kernels
# ---------------------------------------------------------------------------

ACT_IDENTITY = 0
ACT_SIGN = 1
ACT_TERNARY_LIN = 2
ACT_TERNARY_EXP = 3
ACT_TERNARY_LOG = 4
ACT_UNIFORM = 5
ACT_LOG = 6

PUMP_GLOBAL = 0
PUMP_PER_SPIN = 1

ACTIVATION_CODES = {
    "identity": ACT_IDENTITY,
    "sign": ACT_SIGN,
    "ternary_lin": ACT_TERNARY_LIN,
    "ternary_exp": ACT_TERNARY_EXP,
    "ternary_log": ACT_TERNARY_LOG,
    "uniform": ACT_UNIFORM,
    "log": ACT_LOG,
}

PUMP_CODES = {"global": PUMP_GLOBAL, "per_spin": PUMP_PER_SPIN}

TIER_C_VARIANTS = frozenset({"usb", "asb"})
TF32_LOCK = threading.Lock()

_SUPPORTED_DTYPES = ("float32", "float64", "float16", "int8")

_PROFILE_BY_KEY = {
    ("dense", "cpu"): OperatorProfile(
        storage="dense",
        device="cpu",
        profile="dense_cpu",
        operators=(
            "dense_cpu_dsb_inc",
            "dense_cpu_dsb_inc_batch",
            "dense_cpu_freeze_only",
            "dense_cpu_freeze_only_batch",
            "dense_cpu_dsb_inc_freeze",
            "dense_cpu_dsb_inc_freeze_batch",
            "dense_cpu_fused",
            "dense_cpu_blas",
            "reference_interpreter",
        ),
        supported_dtypes=_SUPPORTED_DTYPES,
    ),
    ("sparse", "cpu"): OperatorProfile(
        storage="sparse",
        device="cpu",
        profile="sparse_cpu",
        operators=(
            "sparse_cpu_fused_csr",
            "sparse_cpu_threadpool",
            "sparse_cpu_spmm",
            "sparse_cpu_dsb_inc",
            "sparse_cpu_freeze_only",
            "sparse_cpu_dsb_inc_freeze",
            "reference_interpreter",
        ),
        supported_dtypes=_SUPPORTED_DTYPES,
    ),
    ("dense", "gpu"): OperatorProfile(
        storage="dense",
        device="gpu",
        profile="dense_gpu",
        operators=(
            "dense_gpu_addmm",
            "dense_gpu_tensorcore",
            "dense_gpu_dsb_inc",
            "dense_gpu_freeze_only",
            "dense_gpu_dsb_inc_freeze",
        ),
        supported_dtypes=_SUPPORTED_DTYPES,
    ),
    ("sparse", "gpu"): OperatorProfile(
        storage="sparse",
        device="gpu",
        profile="sparse_gpu",
        operators=(
            "sparse_gpu_csr",
            "sparse_gpu_fused",
            "sparse_gpu_dsb_inc",
            "sparse_gpu_freeze_only",
            "sparse_gpu_dsb_inc_freeze",
        ),
        supported_dtypes=_SUPPORTED_DTYPES,
    ),
}


# ---------------------------------------------------------------------------
# Lazy error construction
#
# The error hierarchy lives in ``sbsolver.errors``.
# It is imported lazily so that ``backends.protocol`` stays importable before
# the rest of the package is initialised and so that no import cycle exists.
# ---------------------------------------------------------------------------


def raise_configuration(message: str, remedy: str) -> NoReturn:
    from ..errors import ConfigurationError

    raise ConfigurationError(message, remedy=remedy)


def raise_nonfinite(message: str) -> NoReturn:
    from ..errors import NonFiniteError

    raise NonFiniteError(
        message,
        remedy=(
            "rescale J/h, reduce dt, or request dtype='float64' so the state "
            "stays finite"
        ),
    )


def raise_backend_unavailable(remedy: str) -> NoReturn:
    from ..errors import BackendUnavailableError

    raise BackendUnavailableError("the requested backend is unavailable", remedy=remedy)


# ---------------------------------------------------------------------------
# Small normalisation helpers
# ---------------------------------------------------------------------------


def normalize_dtype_name(dtype: Any) -> str:
    """Return one of ``float32``/``float64``/``float16``/``int8``."""

    name: str
    if isinstance(dtype, str):
        name = dtype
        if name.startswith("torch."):
            name = name.split(".", 1)[1]
    else:
        try:
            name = np.dtype(dtype).name
        except (TypeError, ValueError):
            name = str(dtype)
    aliases = {
        "single": "float32",
        "double": "float64",
        "half": "float16",
    }
    name = aliases.get(name, name)
    if name.startswith("torch."):
        name = name.split(".", 1)[1]
    if name not in _SUPPORTED_DTYPES:
        raise_configuration(
            f"unsupported dtype {dtype!r}",
            remedy='use dtype one of "float32", "float64", "float16", "int8"',
        )
    return name


def dtype_itemsize(dtype: Any) -> int:
    return int(np.dtype(normalize_dtype_name(dtype)).itemsize)


def operator_profile(storage: str, device: str) -> OperatorProfile:
    key = (str(storage).lower(), str(device).lower())
    profile = _PROFILE_BY_KEY.get(key)
    if profile is None:
        raise_configuration(
            f"unsupported (storage, device) combination {key!r}",
            remedy='use storage="dense"|"sparse" and device="cpu"|"gpu"',
        )
    return profile


def supported_dtypes(storage: str, device: str) -> tuple[str, ...]:
    return operator_profile(storage, device).supported_dtypes


def activation_code(activation: str) -> int:
    code = ACTIVATION_CODES.get(activation)
    if code is None:
        raise_configuration(
            f"unsupported activation {activation!r}",
            remedy="use a catalogued variant (see README.md)",
        )
    return code


def pump_code(pump: str) -> int:
    code = PUMP_CODES.get(pump)
    if code is None:
        raise_configuration(
            f"unsupported pump {pump!r}",
            remedy='use pump "global" or "per_spin"',
        )
    return code


def backend_operator_names(storage: str, device: str) -> frozenset[str]:
    return frozenset(operator_profile(storage, device).operators)


# ---------------------------------------------------------------------------
# Low-precision padding
# ---------------------------------------------------------------------------

# ``torch._int_mm`` on the verified CUDA build requires
#   * rows (M) strictly greater than 16,
#   * K (the reduction dimension) a multiple of 8,
#   * mat2 columns (B) a multiple of 8.
# fp16 Tensor Core paths prefer a 128-bit vector width, i.e. 8 halfs.
INT8_PAD_WIDTH = 8
INT8_MIN_ROWS = 24          # smallest multiple of 8 strictly greater than 16
FP16_PAD_WIDTH = 8


def padded_size(n: int, dtype_name: Any) -> int:
    """Return the zero-padded vector width used by a low-precision path."""

    n = int(n)
    if n < 1:
        raise_configuration(
            f"invalid problem dimension n={n}",
            remedy="provide a problem with at least one spin",
        )
    name = normalize_dtype_name(dtype_name)
    if name == "int8":
        width = INT8_PAD_WIDTH
        padded = ((n + width - 1) // width) * width
        return max(padded, INT8_MIN_ROWS)
    if name == "float16":
        width = FP16_PAD_WIDTH
        return ((n + width - 1) // width) * width
    return n


def padding_width(storage: str, device: str, dtype: Any, n: int) -> int:
    """Padded-width delta recorded in ``RunReceipt.padding_width``.

    ``float16``/``int8`` on ``(dense, gpu)`` are the only padded combinations;
    every other backend uses the original variable width.
    """

    name = normalize_dtype_name(dtype)
    if str(storage).lower() == "dense" and str(device).lower() == "gpu":
        if name in ("float16", "int8"):
            return padded_size(int(n), name) - int(n)
    return 0


def int8_batch_size(batch_size: int) -> int:
    """Column padding required by ``torch._int_mm`` (not receipt-visible)."""

    b = int(batch_size)
    return ((b + INT8_PAD_WIDTH - 1) // INT8_PAD_WIDTH) * INT8_PAD_WIDTH


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def select_operator_name(
    storage: str,
    device: str,
    variant_name: str,
    dtype_name: Any,
    batch_size: int,
    n: int,
    nnz: int = 0,
    *,
    incremental: bool = False,
    freeze_wall_spins: bool = False,
) -> str:
    """Deterministic option-state-first operator selection.

    The both-off state always selects full baseline operators; the pre-feature
    automatic ``dense_cpu_dsb_inc`` branch is removed.  Option-enabled states
    select their dedicated operators.
    """

    profile = operator_profile(storage, device)
    name = normalize_dtype_name(dtype_name)
    if name not in profile.supported_dtypes:
        raise_configuration(
            f"dtype {name!r} is not supported for ({profile.storage}, {profile.device})",
            remedy=(
                'use dtype="float32" or "float64" on this backend'
                if "float16" not in profile.supported_dtypes
                else 'use dtype="float32", "float64", "float16", or "int8"'
            ),
        )

    batch_size = int(batch_size)
    n = int(n)
    if batch_size < 1:
        raise_configuration(
            f"invalid batch_size={batch_size}",
            remedy="batch_size must be >= 1",
        )
    if n < 1:
        raise_configuration(
            f"invalid problem dimension n={n}",
            remedy="provide a problem with at least one spin",
        )

    variant = str(variant_name)
    inc = bool(incremental)
    frz = bool(freeze_wall_spins)
    if inc or frz:
        from ..options import validate_option_request

        validate_option_request(
            variant,
            profile.storage,
            profile.device,
            name,
            incremental=inc,
            freeze_wall_spins=frz,
        )
        if variant == "dsb":
            if profile.profile == "dense_cpu":
                if inc and frz:
                    return (
                        "dense_cpu_dsb_inc_freeze"
                        if batch_size == 1
                        else "dense_cpu_dsb_inc_freeze_batch"
                    )
                if inc:
                    return (
                        "dense_cpu_dsb_inc"
                        if batch_size == 1
                        else "dense_cpu_dsb_inc_batch"
                    )
                return (
                    "dense_cpu_freeze_only"
                    if batch_size == 1
                    else "dense_cpu_freeze_only_batch"
                )
            if profile.profile == "sparse_cpu":
                if inc and frz:
                    return "sparse_cpu_dsb_inc_freeze"
                if inc:
                    return "sparse_cpu_dsb_inc"
                return "sparse_cpu_freeze_only"
            if profile.profile == "dense_gpu":
                if inc and frz:
                    return "dense_gpu_dsb_inc_freeze"
                if inc:
                    return "dense_gpu_dsb_inc"
                return "dense_gpu_freeze_only"
            if inc and frz:
                return "sparse_gpu_dsb_inc_freeze"
            if inc:
                return "sparse_gpu_dsb_inc"
            return "sparse_gpu_freeze_only"

    if variant in TIER_C_VARIANTS:
        if profile.device == "cpu":
            return "reference_interpreter"
        # Tier-C runs on GPU with the ordinary GPU
        # operators. ASB has no wall and is never routed through the fused
        # wall-bounded sparse kernel.
        if profile.profile == "dense_gpu":
            if name in ("float16", "int8"):
                return "dense_gpu_tensorcore"
            return "dense_gpu_addmm"
        if variant == "asb":
            return "sparse_gpu_csr"
        if batch_size == 1:
            from .kernels.sparse_gpu import fused_available

            if fused_available():
                return "sparse_gpu_fused"
        return "sparse_gpu_csr"

    if profile.profile == "dense_cpu":
        # Both-off full baseline: the pre-feature automatic dense_cpu_dsb_inc
        # branch for dsb B=1 N>256 is removed.
        if n <= 256 and batch_size == 1:
            return "dense_cpu_fused"
        return "dense_cpu_blas"

    if profile.profile == "sparse_cpu":
        if batch_size == 1:
            return "sparse_cpu_fused_csr"
        itemsize = dtype_itemsize(name)
        if n * batch_size * itemsize <= 8 * 1024 * 1024:
            return "sparse_cpu_threadpool"
        return "sparse_cpu_spmm"

    if profile.profile == "dense_gpu":
        if name in ("float16", "int8"):
            return "dense_gpu_tensorcore"
        return "dense_gpu_addmm"

    if profile.profile == "sparse_gpu" and batch_size == 1:
        from .kernels.sparse_gpu import fused_available

        if fused_available():
            return "sparse_gpu_fused"
    return "sparse_gpu_csr"


# ---------------------------------------------------------------------------
# GPU availability
# ---------------------------------------------------------------------------


def gpu_availability() -> tuple[bool, str]:
    """Return ``(available, remedy)`` for the GPU backend."""

    try:
        import torch  # noqa: F401  (lazy, CPU-only installs must import)
    except Exception as exc:  # ImportError, OSError from broken drivers, ...
        return False, (
            "install the GPU extra with `pip install \"sbsolver[gpu]\"` "
            f"and a working NVIDIA driver (torch import failed: {exc})"
        )
    try:
        if not torch.cuda.is_available():
            return False, (
                "no CUDA device is visible; run on a machine with a CUDA-capable "
                'GPU and driver, or use device="cpu"'
            )
        if int(torch.cuda.device_count()) < 1:
            return False, (
                "torch reports zero CUDA devices; check the driver and "
                'CUDA_VISIBLE_DEVICES, or use device="cpu"'
            )
    except Exception as exc:  # pragma: no cover - defensive driver failure
        return False, (
            f"CUDA initialisation failed ({exc}); verify the driver and GPU "
            'visibility, or use device="cpu"'
        )
    return True, ""


# ---------------------------------------------------------------------------
# Context validation
# ---------------------------------------------------------------------------


def _is_sparse(matrix: Any) -> bool:
    return _sp is not None and _sp.issparse(matrix)


def validate_context(ctx: SolveContext, storage: str, device: str) -> tuple[str, int, int]:
    """Validate a context for one backend and return ``(dtype, N, B)``."""

    if not isinstance(ctx, SolveContext):
        raise_configuration(
            "backends.run expects a SolveContext instance",
            remedy="call the backend through sbsolver.backends.run",
        )
    if ctx.storage != storage or ctx.device != device:
        raise_configuration(
            f"context routes ({ctx.storage}, {ctx.device}) but the "
            f"({storage}, {device}) backend was invoked",
            remedy="dispatch through sbsolver.backends.run; cross-backend "
                   "fallback is prohibited",
        )
    dtype_name = normalize_dtype_name(ctx.dtype)
    profile = operator_profile(storage, device)
    if dtype_name not in profile.supported_dtypes:
        raise_configuration(
            f"dtype {dtype_name!r} is not supported for ({storage}, {device})",
            remedy=f"choose one of {profile.supported_dtypes} for this backend",
        )
    activation_code(ctx.variant.activation)
    pump_code(ctx.variant.pump)

    J = ctx.J
    is_sparse = _is_sparse(J)
    if storage == "sparse":
        if not is_sparse:
            raise_configuration(
                "storage='sparse' requires a scipy.sparse CSR matrix",
                remedy="convert the problem to CSR or request storage='dense' "
                       "explicitly",
            )
        if getattr(J, "format", None) != "csr":
            raise_configuration(
                f"sparse matrix format {getattr(J, 'format', None)!r} is not CSR",
                remedy="convert the matrix with J.tocsr() before solving",
            )
    else:
        if is_sparse:
            raise_configuration(
                "storage='dense' received a scipy.sparse matrix",
                remedy="convert explicitly to a dense array or request "
                       "storage='sparse'",
            )
        if not isinstance(J, np.ndarray) or J.ndim != 2 or J.shape[0] != J.shape[1]:
            raise_configuration(
                "dense J must be a square 2-D numpy array",
                remedy="provide J with shape (N, N)",
            )

    n = int(J.shape[0])
    h = ctx.h
    if not isinstance(h, np.ndarray) or h.ndim != 1 or h.shape[0] != n:
        raise_configuration(
            f"h must have shape ({n},)",
            remedy="provide the field vector matching J",
        )
    batch = int(ctx.batch_size)
    if batch < 1:
        raise_configuration(
            f"invalid batch_size={batch}",
            remedy="batch_size must be >= 1",
        )
    x0 = ctx.x0
    y0 = ctx.y0
    if (
        not isinstance(x0, np.ndarray)
        or x0.ndim != 2
        or x0.shape != (n, batch)
        or not isinstance(y0, np.ndarray)
        or y0.ndim != 2
        or y0.shape != (n, batch)
    ):
        raise_configuration(
            f"x0/y0 must both have shape ({n}, {batch})",
            remedy="call the solver through the public API so initial states "
                   "are generated consistently",
        )
    if not np.isfinite(x0).all() or not np.isfinite(y0).all():
        raise_nonfinite("initial state x0/y0 contains NaN or Inf")
    if int(ctx.n_steps) < 1:
        raise_configuration(
            f"invalid n_steps={ctx.n_steps}",
            remedy="n_steps must be >= 1",
        )
    return dtype_name, n, batch


def require_operator(operator: str, storage: str, device: str) -> str:
    allowed = backend_operator_names(storage, device)
    if operator not in allowed:
        raise_configuration(
            f"operator {operator!r} does not belong to ({storage}, {device})",
            remedy="the dispatch table is static; "
                   "cross-backend operator selection is prohibited",
        )
    if operator == "reference_interpreter":
        raise_configuration(
            "Tier-C variants must be executed by the reference interpreter",
            remedy="the core executes usb/asb through reference_variants",
        )
    return operator


# ---------------------------------------------------------------------------
# Energy / spin helpers (storage-native, O(nnz) for sparse)
# ---------------------------------------------------------------------------


def spins_from_positions(x: np.ndarray) -> np.ndarray:
    """``sgni(x)`` with ``sgni(0) = +1`` as an ``int8`` ``(N, B)`` array."""

    return np.where(x >= 0.0, np.int8(1), np.int8(-1)).astype(np.int8, copy=False)


def canonical_energies(
    J: Any, h: np.ndarray, spins: np.ndarray, *, bounded_cast: bool = False,
) -> np.ndarray:
    """Canonical ``E = -0.5 * s.J.s - h.s`` per trajectory, ``float64``.

    Sparse storage is evaluated with a CSR matvec (``O(nnz)``); no dense
    ``N x N`` intermediate is ever formed.
    """

    if not isinstance(spins, np.ndarray):
        spins = np.array(spins)
    if spins.ndim == 1:
        spins = spins.reshape(-1, 1)
    S = spins.astype(np.float64, copy=False)
    h64 = np.array(h, dtype=np.float64, copy=True).reshape(-1)
    if _is_sparse(J):
        Jd = J.astype(np.float64)  # O(nnz) copy, sparse result
        JS = Jd.dot(S)             # CSR matvec, O(nnz)
    elif bounded_cast and J.dtype != np.float64:
        # Do not allocate a full float64 copy of a low-precision solve's
        # float32 staging matrix merely to record objective values.
        rows = max(1, (4 * 1024 * 1024) // (8 * J.shape[1]))
        JS = np.empty_like(S)
        for start in range(0, J.shape[0], rows):
            stop = min(start + rows, J.shape[0])
            JS[start:stop] = J[start:stop].astype(np.float64).dot(S)
    else:
        Jd = J.astype(np.float64, copy=False)
        JS = Jd.dot(S)
    energies = -0.5 * np.sum(S * JS, axis=0) - h64.reshape(1, -1).dot(S).reshape(-1)
    return np.array(energies, dtype=np.float64, order="C", copy=True)


def finalize_spins(
    ctx: SolveContext,
    spins: np.ndarray,
    steps_run: int,
    status: str,
    warnings: tuple[str, ...] = (),
    diagnostics: Mapping[str, Any] | None = None,
) -> BackendOutcome:
    spins = np.array(spins, dtype=np.int8, order="C", copy=True)
    if spins.ndim != 2 or spins.shape[1] != int(ctx.batch_size):
        raise_configuration(
            "backend produced a spin assignment with the wrong shape",
            remedy="report this as an internal backend error",
        )
    if not np.isin(spins, (-1, 1)).all():
        raise_nonfinite("backend produced an indeterminate spin value")
    energies = canonical_energies(
        ctx.J, ctx.h, spins,
        bounded_cast=normalize_dtype_name(ctx.dtype) in ("float16", "int8"),
    )
    if not np.isfinite(energies).all():
        raise_nonfinite("non-finite canonical energy at backend termination")
    return BackendOutcome(
        spins=spins,
        energies=energies,
        steps_run=int(steps_run),
        status=str(status),
        warnings=tuple(warnings),
        diagnostics=dict(diagnostics) if diagnostics is not None else None,
    )


def make_outcome(
    ctx: SolveContext,
    x: np.ndarray,
    steps_run: int,
    status: str,
    warnings: tuple[str, ...] = (),
    diagnostics: Mapping[str, Any] | None = None,
) -> BackendOutcome:
    if not np.isfinite(x).all():
        raise_nonfinite(
            "non-finite position state at backend termination; refusing to "
            "return a partially written assignment"
        )
    return finalize_spins(
        ctx, spins_from_positions(x), steps_run, status, warnings, diagnostics
    )


# ---------------------------------------------------------------------------
# Early-stop window (backend independent)
# ---------------------------------------------------------------------------


def guard_update_scalars(
    dtype_name: str,
    dt: float,
    c0: float,
    delta: float,
    gamma: float,
) -> None:
    """Fail fast when a step coefficient is unrepresentable in the work dtype.

    GPU elementwise kernels receive Python-float ``alpha`` coefficients that
    are converted to the tensor scalar type; an overflowing coefficient would
    otherwise raise an opaque ``RuntimeError`` inside PyTorch instead of the
    contractual ``NonFiniteError``.
    """

    name = normalize_dtype_name(dtype_name)
    work = np.float16 if name == "float16" else (
        np.float32 if name == "int8" else np.dtype(name)
    )
    info = np.finfo(work)
    candidates = {
        "dt": float(dt),
        "pump*dt": max(1.0, abs(float(delta))) * float(dt),
        "c0*dt": abs(float(c0)) * float(dt),
        "delta*dt": abs(float(delta)) * float(dt),
        "gamma*dt": abs(float(gamma)) * float(dt),
    }
    for label, value in candidates.items():
        with np.errstate(over="ignore", invalid="ignore"):
            cast = np.array(value, dtype=work)
        if not np.isfinite(cast) or abs(float(cast)) > float(info.max):
            raise_nonfinite(
                f"step coefficient {label}={value!r} is not representable in "
                f"{name}; the requested dt is too large for this precision"
            )


def check_period(early_stop: object | None) -> int:
    """Step cadence for early-stop/timeout/finiteness checks."""

    if early_stop is None:
        return 10
    period = int(getattr(early_stop, "sampling_period", 10))
    return period if period >= 1 else 10


def early_stop_due(early_stop: object | None, k: int) -> bool:
    if early_stop is None:
        return False
    if int(k) < int(getattr(early_stop, "min_steps", 0)):
        return False
    period = int(getattr(early_stop, "sampling_period", 10))
    return period >= 1 and (int(k) % period) == 0


def early_stop_update(
    energies: np.ndarray,
    e_prev: np.ndarray | None,
    streak: np.ndarray,
    early_stop: object,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Apply one sampled energy window and return ``(E_prev, streak, stop)``."""

    energies = np.array(energies, dtype=np.float64, order="C", copy=False).reshape(-1)
    if e_prev is None:
        return energies.copy(), streak, False
    threshold = float(getattr(early_stop, "convergence_threshold", 1e-5))
    patience = int(getattr(early_stop, "patience", 3))
    stable = np.abs(energies - e_prev) <= threshold
    streak = np.where(stable, streak + 1, 0).astype(np.int64, copy=False)
    stop = bool(np.all(streak >= patience))
    return energies.copy(), streak, stop
