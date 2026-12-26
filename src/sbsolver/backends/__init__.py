"""Static backend dispatch for the unified simulated-bifurcation library.

Public surface::

    select_operator(storage, device, variant_name, dtype_name,
                    batch_size, n, nnz) -> str
    run(ctx: SolveContext) -> BackendOutcome
    backend_available(device) -> (available: bool, remedy: str)

Dispatch is a static lookup on ``(storage, device)``; there is no ``"auto"``
mode and no cross-backend fallback.  For ``dsb``, disabling both options
selects full baseline operators only (never ``dense_cpu_dsb_inc``);
``incremental``/``freeze_wall_spins`` select their dedicated operators.

Tier-C ``usb``/``asb`` solves use the core reference interpreter on CPU and
the native dense/sparse GPU backends on GPU.
"""

from __future__ import annotations

from .protocol import (
    BackendOutcome,
    OperatorProfile,
    ResolvedVariant,
    SolveContext,
    TIER_C_VARIANTS,
    backend_operator_names,
    gpu_availability,
    operator_profile,
    padding_width,
    raise_backend_unavailable,
    raise_configuration,
    select_operator_name,
    supported_dtypes,
)

__all__ = [
    "BackendOutcome",
    "OperatorProfile",
    "ResolvedVariant",
    "SolveContext",
    "backend_available",
    "operator_profile",
    "padding_width",
    "run",
    "select_operator",
    "supported_dtypes",
]


def select_operator(
    storage,
    device,
    variant_name,
    dtype_name,
    batch_size,
    n,
    nnz=0,
    *,
    incremental: bool = False,
    freeze_wall_spins: bool = False,
) -> str:
    """Deterministic operator identifier for the resolved dispatch key."""

    return select_operator_name(
        storage,
        device,
        variant_name,
        dtype_name,
        batch_size,
        n,
        nnz,
        incremental=incremental,
        freeze_wall_spins=freeze_wall_spins,
    )


def backend_available(device: str) -> tuple[bool, str]:
    """Return ``(available, remedy)`` without importing GPU libraries for CPU."""

    name = str(device).lower()
    if name == "cpu":
        return True, ""
    if name == "gpu":
        return gpu_availability()
    raise_configuration(
        f"unknown device {device!r}",
        remedy='use device="cpu" or device="gpu"',
    )


def run(ctx: SolveContext) -> BackendOutcome:
    """Execute ``ctx`` on its declared backend and return a ``BackendOutcome``.

    Raises ``BackendUnavailableError`` when a GPU backend is requested without
    torch/CUDA.  There is never a CPU fallback.
    """

    if not isinstance(ctx, SolveContext):
        raise_configuration(
            "backends.run expects a SolveContext instance",
            remedy="call solve() through the public API",
        )
    storage = str(ctx.storage).lower()
    device = str(ctx.device).lower()
    if storage not in ("dense", "sparse"):
        raise_configuration(
            f"unknown storage {ctx.storage!r}",
            remedy='use storage="dense" or storage="sparse"',
        )
    if device not in ("cpu", "gpu"):
        raise_configuration(
            f"unknown device {ctx.device!r}",
            remedy='use device="cpu" or device="gpu"',
        )
    if ctx.variant.name in TIER_C_VARIANTS and device == "cpu":
        raise_configuration(
            f"Tier-C variant {ctx.variant.name!r} on CPU is executed by the "
            "reference interpreter, not through backends.run",
            remedy="the core dispatches usb/asb CPU solves through "
                   "reference_variants; GPU solves use the native backends",
        )

    # Validate the static table (dtype matrix and operator selection) before
    # loading any backend module.
    batch = int(ctx.batch_size)
    n = int(ctx.J.shape[0])
    nnz = int(ctx.J.nnz) if storage == "sparse" else 0
    select_operator_name(
        storage,
        device,
        ctx.variant.name,
        ctx.dtype,
        batch,
        n,
        nnz,
        incremental=bool(getattr(ctx, "incremental", False)),
        freeze_wall_spins=bool(getattr(ctx, "freeze_wall_spins", False)),
    )

    if device == "gpu":
        available, remedy = gpu_availability()
        if not available:
            raise_backend_unavailable(remedy)

    if storage == "dense" and device == "cpu":
        from .dense_cpu import run as backend_run
    elif storage == "sparse" and device == "cpu":
        from .sparse_cpu import run as backend_run
    elif storage == "dense" and device == "gpu":
        from .dense_gpu import run as backend_run
    else:
        from .sparse_gpu import run as backend_run
    return backend_run(ctx)
