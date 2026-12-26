"""Test-only step-wise trace capture.

``solve_with_trace`` runs the ordinary public solve path with a private trace
capture object attached to ``SolveContext.trace_capture``.  Backends record the
state at the end of each captured step after position/wall, field updates, and
skip-flag updates; no shadow full computation is added to an optimized path.

This module is intentionally NOT exported from :mod:`sbsolver.__init__`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .errors import ProblemValidationError

__all__ = ["TraceResult", "solve_with_trace"]

#: Full-spin trace capture without an explicit subset is capped at N=4096.
TRACE_FULL_SPIN_CAP = 4096


@dataclass(frozen=True, slots=True)
class TraceResult:
    """Per-step snapshots in original ``Problem`` spin order (test-only)."""

    solution: object
    step_indices: np.ndarray   # (S,) int64, 0-based completed step indices
    spin_indices: np.ndarray   # (K,) int64, original Problem spin indices
    x: np.ndarray              # (S, K, B) float64
    y: np.ndarray              # (S, K, B) float64
    u: np.ndarray              # (S, K, B) float64, sgni(x) at snapshot
    h: np.ndarray              # (S, K, B) float64, total local field
    skip: np.ndarray           # (S, K, B) uint8

    def __post_init__(self) -> None:
        for name in ("step_indices", "spin_indices"):
            arr = np.asarray(getattr(self, name), dtype=np.int64)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        for name in ("x", "y", "u", "h"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        skip = np.asarray(self.skip, dtype=np.uint8)
        skip.setflags(write=False)
        object.__setattr__(self, "skip", skip)


@dataclass(frozen=True, slots=True)
class _TraceRequest:
    step_window: tuple[int, int] | None
    spin_indices: np.ndarray | None


class TraceCapture:
    """Internal recorder passed through ``SolveContext.trace_capture``."""

    def __init__(
        self,
        *,
        step_window: tuple[int, int] | None,
        spin_indices: np.ndarray | None,
        n_steps: int,
    ) -> None:
        self._step_window = step_window
        self._spin_indices_orig = spin_indices
        self._n_steps = int(n_steps)
        self._n_spins = 0
        self._batch = 0
        self._J = None
        self._h = None
        self._permutation = None
        self._internal_indices = None
        self._out_spin_indices = None
        self._records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._bound = False

    # -- binding ---------------------------------------------------------
    def bind(
        self,
        problem,
        *,
        J=None,
        h=None,
        permutation=None,
    ) -> None:
        """Bind problem metadata, internal-order couplings, and permutation."""

        self._n_spins = int(problem.n_spins)
        self._batch = 0
        self._J = J
        self._h = h
        self._permutation = permutation
        if self._spin_indices_orig is None:
            if self._n_spins > TRACE_FULL_SPIN_CAP:
                raise ProblemValidationError(
                    f"full-spin trace capture is limited to N <= {TRACE_FULL_SPIN_CAP} "
                    f"(problem has N={self._n_spins})",
                    remedy="pass step_window and/or spin_indices to select a subset "
                            "of spins for trace capture",
                )
            orig = np.arange(self._n_spins, dtype=np.int64)
        else:
            orig = np.asarray(self._spin_indices_orig, dtype=np.int64)
        if permutation is not None:
            internal = np.asarray(permutation.inverse, dtype=np.int64)[orig]
        else:
            internal = orig.copy()
        internal.setflags(write=False)
        orig = np.array(orig, dtype=np.int64, copy=True)
        orig.setflags(write=False)
        self._internal_indices = internal
        self._out_spin_indices = orig
        self._bound = True

    def set_batch_size(self, batch_size: int) -> None:
        self._batch = int(batch_size)

    # -- recording -------------------------------------------------------
    def wants(self, step_index: int) -> bool:
        """Whether the 0-based completed step index is in the capture window."""

        if not self._bound:
            return False
        idx = int(step_index)
        if self._step_window is None:
            return 0 <= idx < self._n_steps
        start, stop = self._step_window
        return start <= idx < stop

    def record(self, step_index, x, y, h=None, skip=None) -> None:
        """Record one completed step (arrays are internal-order N x B)."""

        if not self._bound:
            return
        idx = int(step_index)
        if not self.wants(idx):
            return
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        internal = self._internal_indices
        x_sel = np.array(x_arr[internal, :], dtype=np.float64, order="C", copy=True)
        y_sel = np.array(y_arr[internal, :], dtype=np.float64, order="C", copy=True)
        if h is None:
            h_full = self._compute_total_field(x_arr, y_arr.shape[1])
            h_sel = np.array(h_full[internal, :], dtype=np.float64, copy=True)
        else:
            h_arr = np.asarray(h, dtype=np.float64)
            if h_arr.ndim == 1:
                h_arr = h_arr.reshape(-1, 1)
            h_sel = np.array(h_arr[internal, :], dtype=np.float64, order="C", copy=True)
        if skip is None:
            skip_sel = np.zeros_like(x_sel, dtype=np.uint8)
        else:
            skip_arr = np.asarray(skip)
            if skip_arr.ndim == 1:
                skip_arr = skip_arr.reshape(-1, 1)
            skip_sel = np.array(
                skip_arr[internal, :], dtype=np.uint8, order="C", copy=True
            )
        self._records.append((idx, x_sel, y_sel, h_sel, skip_sel))

    def _compute_total_field(self, x_arr: np.ndarray, batch: int) -> np.ndarray:
        J = self._J
        h_bias = self._h
        if J is None or h_bias is None:
            return np.zeros((self._n_spins, batch), dtype=np.float64)
        u = np.where(x_arr >= 0.0, 1.0, -1.0).astype(np.float64)
        h64 = np.asarray(h_bias, dtype=np.float64).reshape(-1, 1)
        if sp.issparse(J):
            Jd = J.astype(np.float64, copy=False)
            return np.asarray(Jd.dot(u), dtype=np.float64) + h64
        J64 = np.asarray(J, dtype=np.float64)
        out = np.empty((self._n_spins, batch), dtype=np.float64)
        chunk = 256
        for start in range(0, self._n_spins, chunk):
            stop = min(start + chunk, self._n_spins)
            out[start:stop] = J64[start:stop].dot(u) + h64[start:stop]
        return out

    # -- finalisation ----------------------------------------------------
    def finalize(self, solution) -> TraceResult:
        k = int(self._out_spin_indices.shape[0]) if self._out_spin_indices is not None else 0
        b = int(self._batch) if self._batch > 0 else 1
        if self._out_spin_indices is None:
            self._out_spin_indices = np.zeros((0,), dtype=np.int64)
        if not self._records:
            empty = np.zeros((0, k, b), dtype=np.float64)
            return TraceResult(
                solution=solution,
                step_indices=np.zeros((0,), dtype=np.int64),
                spin_indices=self._out_spin_indices,
                x=empty,
                y=empty.copy(),
                u=empty.copy(),
                h=empty.copy(),
                skip=np.zeros((0, k, b), dtype=np.uint8),
            )
        steps = np.array([r[0] for r in self._records], dtype=np.int64)
        x = np.stack([r[1] for r in self._records], axis=0)
        y = np.stack([r[2] for r in self._records], axis=0)
        h = np.stack([r[3] for r in self._records], axis=0)
        skip = np.stack([r[4] for r in self._records], axis=0).astype(np.uint8)
        u = np.where(x >= 0.0, 1.0, -1.0).astype(np.float64)
        return TraceResult(
            solution=solution,
            step_indices=steps,
            spin_indices=self._out_spin_indices,
            x=x,
            y=y,
            u=u,
            h=h,
            skip=skip,
        )


def _validate_trace_arguments(config, problem, step_window, spin_indices):
    from .problem import Problem

    if not isinstance(problem, Problem):
        raise ProblemValidationError(
            f"problem must be a Problem instance, got {type(problem).__name__}",
            remedy="construct the problem with Problem.from_ising/from_qubo",
        )
    n = int(problem.n_spins)
    window = None
    if step_window is not None:
        if (
            not isinstance(step_window, tuple)
            or len(step_window) != 2
            or any(
                not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                for v in step_window
            )
        ):
            raise ProblemValidationError(
                "step_window must be a (start, stop) tuple of integers",
                remedy="pass step_window=(0, n_steps) or leave step_window=None",
            )
        start, stop = int(step_window[0]), int(step_window[1])
        if start < 0 or stop < start or stop > int(config.n_steps):
            raise ProblemValidationError(
                f"invalid step_window={step_window!r} for n_steps={config.n_steps}",
                remedy="use 0 <= start <= stop <= n_steps",
            )
        window = (start, stop)
    subset = None
    if spin_indices is not None:
        arr = np.asarray(spin_indices)
        if arr.ndim != 1:
            raise ProblemValidationError(
                "spin_indices must be a 1-D sequence of Problem spin indices",
                remedy="pass spin_indices as a 1-D integer array",
            )
        if arr.size and not np.issubdtype(arr.dtype, np.integer):
            if not np.all(np.mod(arr, 1) == 0):
                raise ProblemValidationError(
                    "spin_indices must contain integer indices",
                    remedy="pass spin_indices as a 1-D integer array",
                )
        arr = arr.astype(np.int64)
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= n):
            raise ProblemValidationError(
                f"spin_indices must lie in [0, {n - 1}]",
                remedy="select original Problem spin indices within range",
            )
        if np.unique(arr).size != arr.size:
            raise ProblemValidationError(
                "spin_indices contains duplicate indices",
                remedy="pass a subset without duplicates",
            )
        subset = arr
    elif n > TRACE_FULL_SPIN_CAP:
        raise ProblemValidationError(
            f"full-spin trace capture is limited to N <= {TRACE_FULL_SPIN_CAP} "
            f"(problem has N={n})",
            remedy="pass spin_indices to select an explicit subset of spins",
        )
    return window, subset


def solve_with_trace(
    problem,
    config,
    *,
    step_window: tuple[int, int] | None = None,
    spin_indices=None,
) -> TraceResult:
    """Run one solve with test-only per-step trace capture (not public)."""

    from .api import SBSolver
    from .config import SolverConfig

    if not isinstance(config, SolverConfig):
        raise TypeError(
            "solve_with_trace expects a SolverConfig instance, got "
            f"{type(config).__name__}"
        )
    window, subset = _validate_trace_arguments(
        config, problem, step_window, spin_indices
    )
    capture = TraceCapture(
        step_window=window,
        spin_indices=subset,
        n_steps=int(config.n_steps),
    )
    solver = SBSolver(config)
    solution = solver._solve(problem, trace_capture=capture)
    if not capture._bound:
        capture.bind(problem)
    capture.set_batch_size(int(config.batch_size))
    return capture.finalize(solution)
