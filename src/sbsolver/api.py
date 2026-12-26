"""Public solve entry points and the end-to-end solve lifecycle.

Flow: validate config/problem -> backend availability -> guardrails (including
degenerate short-circuit) -> memory guard -> explicit storage conversion ->
optional sparse layout permutation -> dispatch (Tier-C CPU uses the reference
interpreter; every GPU solve, including Tier-C, uses the native backend) ->
finalize (inverse permutation, user domain, original-domain energy re-check)
-> receipt.
"""

from __future__ import annotations

import threading
import time
import warnings
import weakref

import numpy as np
import scipy.sparse as sp

from ._version import __version__
from .config import SolverConfig
from .energy import canonical_energies
from .errors import (
    BackendUnavailableError,
    MemoryGuardError,
    NonFiniteError,
    ProblemValidationError,
    SolveInterruptedError,
)
from . import guardrails
from .layout import prepare_permutation
from .problem import Problem
from .results import (
    ENERGY_CONVENTION,
    RunReceipt,
    Solution,
    SolutionStatus,
    SolveDiagnostics,
)
from .variants import VARIANT_SPECS, resolve_variant, resolve_variant_params

__all__ = ["solve", "SBSolver"]

_COMPUTE_CACHE = {}
_GUARD_CACHE = {}
_INITIAL_CACHE = {}
_CUDA_SCORE_CACHE = threading.local()


def _csr_as_dtype(J, dtype) -> sp.csr_array:
    data = np.array(J.data, dtype=dtype, copy=True)
    indices = np.array(J.indices, dtype=np.int64, copy=True)
    indptr = np.array(J.indptr, dtype=np.int64, copy=True)
    return sp.csr_array((data, indices, indptr), shape=J.shape)


def _explicit_sparse_to_dense(J, dtype) -> np.ndarray:
    """Explicit sparse->dense conversion, called only after the memory guard.

    Uses an O(nnz) scatter instead of a densifying helper; the caller has
    already verified that the ``N x N`` allocation fits the budget.
    """
    n = int(J.shape[0])
    out = np.zeros((n, n), dtype=dtype)
    coo = J.tocoo()
    with np.errstate(over="ignore", invalid="ignore"):
        out[coo.row, coo.col] = coo.data
    _check_staging_range("couplings", out)
    return out


def _check_staging_range(name, values):
    # Reductions avoid a matrix-sized temporary boolean mask.
    if not (np.isfinite(values.min(initial=0)) and np.isfinite(values.max(initial=0))):
        raise NonFiniteError(
            f"casting {name} to {values.dtype.name} overflowed",
            remedy="use float64 or rescale the problem",
        )


def _dense_as_dtype(J, dtype) -> np.ndarray:
    if sp.issparse(J):
        raise ProblemValidationError(
            "internal error: sparse input passed to the dense conversion path",
            remedy="convert the matrix explicitly before calling",
        )
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(J, dtype=dtype, order="C")
    if out is not J:
        _check_staging_range("couplings", out)
    return out


def _prepare_compute_arrays(problem: Problem, config: SolverConfig):
    """Return immutable ``(J_compute, h_compute, conversion)`` arrays."""
    key = (
        problem.j_hash, problem.h_hash, config.storage, config.dtype,
        problem.nnz, problem.n_spins,
    )
    cached = _COMPUTE_CACHE.get(key)
    if cached is not None:
        return cached
    low_precision = config.dtype in ("float16", "int8")
    storage_dtype = np.dtype("float32" if low_precision else config.dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        if config.storage == "dense":
            if problem.is_sparse:
                J = _explicit_sparse_to_dense(problem.J, storage_dtype)
                conversion = "sparse_to_dense"
            else:
                J = _dense_as_dtype(problem.J, storage_dtype)
                conversion = "none"
        elif problem.is_sparse:
            source = problem.J
            J = source if storage_dtype == source.dtype else _csr_as_dtype(source, storage_dtype)
            conversion = "none"
        else:
            J = sp.csr_array(problem.J, dtype=storage_dtype)
            J.sum_duplicates()
            J.sort_indices()
            conversion = "dense_to_sparse"
        h = np.asarray(problem.h, dtype=storage_dtype, order="C")
    if h is not problem.h:
        _check_staging_range("the field", h)
    h.setflags(write=False)
    if sp.issparse(J):
        if J is not problem.J:
            _check_staging_range("couplings", J.data)
            J.data.setflags(write=False)
            J.indices.setflags(write=False)
            J.indptr.setflags(write=False)
    else:
        J.setflags(write=False)
    out = (J, h, conversion)
    _COMPUTE_CACHE.clear()
    _COMPUTE_CACHE[key] = out
    return out


def _resolve_dt_for_variant(variant: str, user_dt, dt_critical: float):
    """Resolve dt; ``asb`` defaults to its published ``dt = 0.25``."""
    if variant == "asb" and user_dt is None:
        return 0.25, ()
    return guardrails.resolve_dt(user_dt, dt_critical)


def _receipt_padding_width(config: SolverConfig, n_spins: int) -> int:
    try:
        from .backends.protocol import padding_width as _padding_width

        return int(
            _padding_width(
                config.storage, config.device, config.dtype, int(n_spins)
            )
        )
    except Exception:  # pragma: no cover - defensive
        return 0


def _isolated_rows(J) -> np.ndarray:
    """Boolean mask of rows whose stored coupling entries are all zero."""
    if sp.issparse(J):
        lengths = np.diff(J.indptr)
        counts = np.zeros(int(J.shape[0]), dtype=np.int64)
        nonempty = lengths != 0
        if np.any(nonempty):
            starts = np.asarray(J.indptr[:-1], dtype=np.int64)[nonempty]
            counts[nonempty] = np.add.reduceat(
                (J.data != 0).astype(np.int64, copy=False), starts
            )
        return counts == 0
    return ~np.any(J, axis=1)


def _rescore_dense_cuda(problem: Problem, spins: np.ndarray, rows: int) -> np.ndarray:
    """Score original coefficients on the requested CUDA device in FP64."""
    import torch  # Keep CPU-only installs independent of PyTorch.

    n = int(spins.shape[0])
    stream = torch.cuda.current_stream()
    device = stream.device
    J = problem.J
    cacheable = rows == n and not J.flags.writeable
    cached = getattr(_CUDA_SCORE_CACHE, "original", None)
    if cached is not None and not (cacheable and cached[0]() is J and cached[1] == stream):
        _CUDA_SCORE_CACHE.original = cached = None

    try:
        with torch.no_grad(), warnings.catch_warnings():
            # The NumPy alias is used solely as a read-only transfer source.
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable", category=UserWarning,
            )
            S = torch.as_tensor(spins, device=device).to(torch.float64)
            h = torch.as_tensor(np.array(problem.h, dtype=np.float64), device=device)
            if cached is not None:
                fields = cached[2] @ S
            elif cacheable:
                original = torch.from_numpy(J).to(device, non_blocking=True).to(torch.float64)
                fields = original @ S
                _CUDA_SCORE_CACHE.original = (weakref.ref(J), stream, original)
            else:
                fields = torch.empty_like(S)
                for start in range(0, n, rows):
                    stop = min(start + rows, n)
                    source = torch.from_numpy(J[start:stop])
                    block = source.to(device, non_blocking=True).to(torch.float64)
                    torch.mm(block, S, out=fields[start:stop])
                    del block
            fields.mul_(S)
            return (-0.5 * fields.sum(dim=0) - (h @ S)).cpu().numpy()
    except torch.cuda.OutOfMemoryError as exc:
        raise MemoryGuardError(
            "CUDA ran out of memory while rescoring the original dense problem",
            remedy='reduce batch_size or use storage="sparse"',
        ) from exc


def _finalize(
    problem: Problem,
    config: SolverConfig,
    *,
    spins_internal: np.ndarray,
    energies: np.ndarray,
    steps_run: int,
    status: str,
    operator: str,
    input_conversion: str,
    dt: float,
    c0: float,
    r0: float,
    resolved_params: dict,
    warnings: tuple[str, ...],
    permutation=None,
    diagnostics: SolveDiagnostics | None = None,
    cuda_score_rows: int | None = None,
    isolated_rows: np.ndarray | None = None,
) -> Solution:
    spins_internal = np.asarray(spins_internal)
    if spins_internal.ndim != 2:
        raise ProblemValidationError(
            "backend returned an invalid spin array",
            remedy="report this backend contract violation",
        )
    if permutation is not None:
        spins_orig = np.empty_like(spins_internal)
        spins_orig[permutation.permutation, :] = spins_internal
    else:
        spins_orig = spins_internal

    # Isolated variables (empty coupling rows) receive the deterministic
    # field-optimal value sgni(h_i) for every trajectory.
    batch_size = int(spins_orig.shape[1])
    batch_changed = False
    isolated = _isolated_rows(problem.J) if isolated_rows is None else isolated_rows
    has_isolated = np.any(isolated)
    if has_isolated:
        analytic = guardrails.degenerate_spins(
            problem.h[isolated], int(np.count_nonzero(isolated))
        )[:, None]
        batch_changed = batch_size > 1 and np.any(spins_orig[isolated, :] != analytic)
        spins_orig = np.array(spins_orig, copy=True)
        spins_orig[isolated, :] = analytic

    supplied = np.asarray(energies, dtype=np.float64).reshape(-1)
    low_precision = config.dtype in ("float16", "int8")
    fp32_gpu = config.device == "gpu" and config.dtype == "float32"
    # The dense FP32 proxy uses the integration matmul policy, including
    # TF32 when enabled. Compare batch trajectories on the original J/h.
    fp32_batch = (
        fp32_gpu and config.storage == "dense" and steps_run > 0 and batch_size > 1
    )
    rescore_batch = low_precision or fp32_batch
    rescore_cuda = cuda_score_rows is not None and steps_run > 0
    use_supplied = (
        not rescore_batch and not batch_changed
        and supplied.shape == (batch_size,) and np.all(np.isfinite(supplied))
    )
    if use_supplied:
        recomputed = supplied
    elif rescore_cuda:
        recomputed = _rescore_dense_cuda(problem, spins_orig, cuda_score_rows)
    else:
        recomputed = canonical_energies(
            problem.J, problem.h, spins_orig.astype(np.float64)
        )
    if not np.all(np.isfinite(recomputed)):
        raise NonFiniteError(
            "non-finite canonical energy in the returned solution",
            remedy="reduce dt or check the problem data",
        )
    best = int(np.argmin(recomputed))
    best_spins = spins_orig[:, best]
    best_values = problem.from_spins(best_spins)
    # Sparse GPU returns FP64 canonical scores from its actual coefficients.
    # They are the original coefficients and assignment only on this route.
    exact_sparse_single = (
        use_supplied and fp32_gpu and config.storage == "sparse"
        and config.batch_size == batch_size == 1 and steps_run > 0
        and input_conversion == "none" and permutation is None and not has_isolated
        and problem.is_sparse and problem.J.dtype == problem.h.dtype == np.float32
    )
    if rescore_batch or exact_sparse_single or (fp32_gpu and not use_supplied):
        canonical_energy = float(recomputed[best])
    else:
        canonical_energy = float(canonical_energies(
            problem.J, problem.h, best_spins.astype(np.float64)[:, None]
        )[0])
    recomputed = np.array(recomputed, dtype=np.float64, copy=True)
    recomputed[best] = canonical_energy
    if (
        problem.frontend == "ising" and problem.domain == "spin"
        and (fp32_gpu or (rescore_cuda and problem.offset == 0.0))
    ):
        # Native Ising has no domain conversion: the original objective is
        # the canonical energy of these same signed values plus the offset.
        energy_original = canonical_energy
        if problem.offset != 0.0:
            energy_original += problem.offset
    else:
        energy_original = float(problem.energy(best_values))
    if not np.isfinite(energy_original):
        raise NonFiniteError(
            "original-domain energy is not finite",
            remedy="check the problem data and energy offset",
        )
    mismatch = abs(energy_original - (canonical_energy + problem.offset))
    if mismatch > 1e-6:
        raise ProblemValidationError(
            "original-domain energy disagrees with canonical energy + offset "
            f"(difference {mismatch:g} > 1e-6)",
            remedy="check the frontend conversion and the documented offset",
        )

    if config.return_all:
        values = problem.from_spins(spins_orig.T)
        batch_energies = np.asarray(recomputed, dtype=np.float64).copy()
    else:
        values = best_values
        batch_energies = None
    if config.batch_size == 1:
        best_index = None
    else:
        best_index = best

    receipt = RunReceipt(
        library_version=__version__,
        variant=config.variant,
        variant_params=dict(resolved_params),
        storage=config.storage,
        device=config.device,
        dtype=config.dtype,
        compute_dtype=config.dtype,
        padding_width=_receipt_padding_width(config, problem.n_spins),
        tf32=bool(config.tf32),
        sparse_layout=config.sparse_layout,
        input_conversion=input_conversion,
        operator=operator,
        batch_size=int(config.batch_size),
        seed=int(config.seed),
        steps_requested=int(config.n_steps),
        steps_run=int(steps_run),
        dt=float(dt),
        c0=float(c0),
        init_range=float(r0),
        n_vars=int(problem.n_vars),
        n_spins=int(problem.n_spins),
        nnz=int(problem.nnz),
        j_hash=problem.j_hash,
        h_hash=problem.h_hash,
        energy_convention=ENERGY_CONVENTION,
        offset=float(problem.offset),
        frontend=problem.frontend,
        bit_encoding=problem.bit_encoding,
        warnings=tuple(warnings),
        receipt_hash="",
        energy=canonical_energy,
        energy_original=energy_original,
        incremental=bool(config.incremental),
        freeze_wall_spins=bool(config.freeze_wall_spins),
    )
    return Solution(
        values=values,
        energy=canonical_energy,
        energy_original=energy_original,
        status=SolutionStatus(status),
        steps_run=int(steps_run),
        best_index=best_index,
        batch_energies=batch_energies,
        warnings=tuple(warnings),
        receipt=receipt,
        diagnostics=diagnostics,
    )


def _degenerate_solve(
    problem: Problem,
    config: SolverConfig,
    *,
    r0: float,
    resolved_params: dict,
    dt: float,
    start_time: float,
    dt_warnings: tuple[str, ...] = (),
) -> Solution:
    n = problem.n_spins
    base = guardrails.degenerate_spins(problem.h, n)
    spins = np.repeat(base[:, None], int(config.batch_size), axis=1)
    energies = canonical_energies(
        problem.J, problem.h, spins.astype(np.float64)
    )
    if config.is_reference_variant and config.device == "cpu":
        operator = "reference_interpreter"
    else:
        from .backends import select_operator

        nnz = int(problem.nnz)
        operator = select_operator(
            config.storage,
            config.device,
            config.variant,
            config.dtype,
            int(config.batch_size),
            int(n),
            nnz,
            incremental=bool(config.incremental),
            freeze_wall_spins=bool(config.freeze_wall_spins),
        )
    warnings = tuple(dt_warnings) + (
        "degenerate problem: analytic solution s_i = sgni(h_i) "
        "(sgni(0) = +1); the integrator was not run",
    )
    diagnostics = None
    if bool(config.diagnostics):
        diagnostics = SolveDiagnostics(
            per_step_flips=(),
            touched_nnz=0,
            computed_field_rows=0,
            skipped_spins=0,
            initial_full_field_computed=False,
            elapsed_s=float(time.monotonic() - float(start_time)),
        )
    return _finalize(
        problem,
        config,
        spins_internal=spins,
        energies=energies,
        steps_run=0,
        status="degenerate",
        operator=operator,
        input_conversion="none",
        dt=dt,
        c0=(0.0 if isinstance(config.c0, str) else float(config.c0)),
        r0=r0,
        resolved_params=resolved_params,
        warnings=warnings,
        diagnostics=diagnostics,
    )


class SBSolver:
    """Immutable solver facade; safe to reuse across problems and threads."""

    __slots__ = ("_config",)

    def __init__(self, config: SolverConfig) -> None:
        if not isinstance(config, SolverConfig):
            raise TypeError(
                "SBSolver expects a SolverConfig instance, got "
                f"{type(config).__name__}"
            )
        self._config = config

    @property
    def config(self) -> SolverConfig:
        return self._config

    def solve(self, problem: Problem) -> Solution:
        return self._solve(problem)

    def _solve(self, problem: Problem, *, trace_capture=None) -> Solution:
        if not isinstance(problem, Problem):
            raise ProblemValidationError(
                f"solve expects a Problem instance, got {type(problem).__name__}",
                remedy="construct the problem with Problem.from_ising/from_qubo/"
                "from_polynomial/from_dimod",
            )
        config = self._config
        config.validate_for_problem(problem.n_spins)
        start_time = time.monotonic()

        # Backend availability is checked before touching problem data. Tier-C
        # GPU solves use the native GPU backends, so they are checked too.
        from .backends import backend_available

        available, remedy = backend_available(config.device)
        if not available:
            raise BackendUnavailableError(
                f"device={config.device!r} is not available for the requested "
                "backend",
                remedy=remedy
                or 'install the GPU extra and a CUDA device, or use device="cpu"',
            )

        spec = VARIANT_SPECS[config.variant]
        resolved_params = resolve_variant_params(
            config.variant, dict(config.variant_params)
        )
        r0 = guardrails.resolve_init_range(config.init_range, spec)

        # Guardrails and the degenerate short-circuit happen before the
        # memory guard and before any format conversion. Cached statistics
        # were built only for nondegenerate problems in their original layout.
        guard_key = (
            problem.j_hash,
            problem.h_hash,
            int(problem.n_spins),
            problem.is_sparse,
            config.c0 if isinstance(config.c0, str) else float(config.c0),
        )
        guarded = _GUARD_CACHE.get(guard_key)
        if guarded is None and guardrails.is_degenerate(problem.J, problem.n_spins):
            if trace_capture is not None:
                trace_capture.bind(problem)
                trace_capture.set_batch_size(int(config.batch_size))
            lambda_min = 0.0
            dt_value, dt_warnings = _resolve_dt_for_variant(
                config.variant,
                config.dt,
                guardrails.critical_dt(0.0, lambda_min),
            )
            return _degenerate_solve(
                problem,
                config,
                r0=r0,
                resolved_params=resolved_params,
                dt=dt_value,
                start_time=start_time,
                dt_warnings=tuple(dt_warnings),
            )

        if guarded is None:
            c0_value = (
                guardrails.compute_c0(problem.J, problem.h)
                if config.c0 == "auto"
                else float(config.c0)
            )
            isolated_rows = _isolated_rows(problem.J)
            isolated_rows.setflags(write=False)
            guarded = (
                c0_value,
                guardrails.gershgorin_lambda_min(problem.J),
                isolated_rows,
            )
            _GUARD_CACHE.clear()
            _GUARD_CACHE[guard_key] = guarded
        c0, lambda_min, isolated_rows = guarded
        dt_value, dt_warnings = _resolve_dt_for_variant(
            config.variant,
            config.dt,
            guardrails.critical_dt(c0, lambda_min),
        )

        itemsize = np.dtype(config.dtype).itemsize
        cuda_score_rows = guardrails.check_memory_guard(
            storage=config.storage,
            source_is_sparse=problem.is_sparse,
            n_spins=problem.n_spins,
            batch_size=config.batch_size,
            itemsize=itemsize,
            max_dense_bytes=config.max_dense_bytes,
            device=config.device,
            dtype=config.dtype,
            dsb_options=config.incremental or config.freeze_wall_spins,
        )

        J_compute, h_compute, input_conversion = _prepare_compute_arrays(
            problem, config
        )
        initial_key = (
            None if config.x0 is None else getattr(config.x0, "tobytes", lambda: None)(),
            int(config.seed), int(problem.n_spins), int(config.batch_size),
            float(r0),
        )
        initial = _INITIAL_CACHE.get(initial_key)
        if initial is None:
            initial = guardrails.resolve_initial_states(
                config.x0, config.seed, problem.n_spins, config.batch_size, r0
            )
            for array in initial:
                array.setflags(write=False)
            _INITIAL_CACHE.clear()
            _INITIAL_CACHE[initial_key] = initial
        x0, y0 = initial

        permutation = None
        if config.storage == "sparse" and config.sparse_layout != "csr":
            permutation = prepare_permutation(
                J_compute, config.sparse_layout, seed=config.seed
            )
            J_compute = permutation.apply_matrix(J_compute)
            h_compute = permutation.apply_vector(h_compute)
            x0 = permutation.apply_batch(x0)
            y0 = permutation.apply_batch(y0)

        if trace_capture is not None:
            trace_capture.bind(
                problem, J=J_compute, h=h_compute, permutation=permutation
            )
            trace_capture.set_batch_size(int(config.batch_size))

        if config.is_reference_variant and config.device == "cpu":
            from .variants.reference_variants import run_reference_variant

            operator = "reference_interpreter"
            outcome = run_reference_variant(
                J_compute,
                h_compute,
                variant=config.variant,
                n_steps=config.n_steps,
                dt=dt_value,
                c0=c0,
                x0=x0,
                y0=y0,
                delta=float(resolved_params.get("delta", 1.0)),
                threshold=int(resolved_params.get("threshold", 10)),
                K=float(resolved_params.get("K", 1.0)),
                M=int(resolved_params.get("M", 4)),
                early_stop=config.early_stop,
                timeout_s=config.timeout_s,
                start_time=start_time,
                dtype=config.dtype,
                trace_capture=trace_capture,
            )
        else:
            from .backends import run as run_backend
            from .backends import select_operator
            from .backends.protocol import SolveContext

            nnz = (
                int(J_compute.nnz)
                if sp.issparse(J_compute)
                else int(problem.n_spins) * int(problem.n_spins)
            )
            operator = select_operator(
                config.storage,
                config.device,
                config.variant,
                config.dtype,
                int(config.batch_size),
                int(problem.n_spins),
                nnz,
                incremental=bool(config.incremental),
                freeze_wall_spins=bool(config.freeze_wall_spins),
            )
            context = SolveContext(
                J=J_compute,
                h=h_compute,
                storage=config.storage,
                device=config.device,
                dtype=np.dtype(config.dtype),
                batch_size=int(config.batch_size),
                n_steps=int(config.n_steps),
                dt=float(dt_value),
                c0=float(c0),
                x0=x0,
                y0=y0,
                variant=resolve_variant(
                    config.variant, dict(config.variant_params), r0
                ),
                early_stop=config.early_stop,
                timeout_s=config.timeout_s,
                tf32=bool(config.tf32),
                seed=int(config.seed),
                start_time=start_time,
                incremental=bool(config.incremental),
                freeze_wall_spins=bool(config.freeze_wall_spins),
                diagnostics=bool(config.diagnostics),
                trace_capture=trace_capture,
                max_dense_bytes=int(config.max_dense_bytes),
            )
            try:
                outcome = run_backend(context)
            except KeyboardInterrupt as exc:
                raise SolveInterruptedError(
                    "solve was interrupted before the backend completed a step",
                    remedy="retry with a longer time budget",
                ) from exc

        warnings = tuple(dt_warnings) + tuple(getattr(outcome, "warnings", ()))
        status = str(outcome.status)
        if isinstance(outcome.status, SolutionStatus):
            status = outcome.status.value
        diagnostics = None
        raw_diagnostics = getattr(outcome, "diagnostics", None)
        if config.diagnostics and raw_diagnostics is not None:
            if isinstance(raw_diagnostics, SolveDiagnostics):
                diagnostics = raw_diagnostics
            else:
                diagnostics = SolveDiagnostics(**dict(raw_diagnostics))
        return _finalize(
            problem,
            config,
            spins_internal=outcome.spins,
            energies=np.asarray(outcome.energies, dtype=np.float64),
            steps_run=int(outcome.steps_run),
            status=status,
            operator=operator,
            input_conversion=input_conversion,
            dt=dt_value,
            c0=float(c0),
            r0=r0,
            resolved_params=resolved_params,
            warnings=warnings,
            permutation=permutation,
            diagnostics=diagnostics,
            cuda_score_rows=cuda_score_rows,
            isolated_rows=isolated_rows,
        )


def solve(problem: Problem, config: SolverConfig) -> Solution:
    """Solve one problem with one explicit configuration."""
    return SBSolver(config).solve(problem)
